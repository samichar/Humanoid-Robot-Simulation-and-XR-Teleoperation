"""Pose sources for the live loop. All return the same thing as xr_data/src/devices.py:

    poll() -> {device_name: (pos_xyz [m, SteamVR axes], quat_wxyz [SteamVR axes], valid, confidence)}
    sample_time() -> time (s, source clock) the returned poses were measured
    now() -> current time on the source clock

  OpenVRSource / MockSource : xr_data/src/devices.py (live hardware / synthetic motion)
  FileReplaySource          : streams a recorded <id>.npz in real time through the SAME pipeline,
                              with optional fault injection for testing the safety layer.

Fault injection spec (repeatable --inject):
  dropout:<device>:<start_s>:<len_s>     device reports invalid (tracking loss)
  freeze:<start_s>:<len_s>               every device keeps returning the same old sample (stale stream)
  delay:<start_s>:<len_s>:<delay_s>      samples arrive delay_s late (excessive latency)
  jump:<device>:<start_s>:<offset_m>     one-tick position glitch of offset_m on a device
  push:<start_s>:<vel_mps>               (handled by live.py) pelvis velocity kick in the simulator
  estop:<start_s>[:<clear_s>]            (handled by live.py) emergency stop, optionally cleared later
"""
import json, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "xr_data" / "src"))


def load_device_table(path=ROOT / "xr_data" / "configs" / "devices.json"):
    return json.loads(Path(path).read_text())["devices"]


def parse_injections(specs):
    out = []
    for s in specs or []:
        kind, *args = s.split(":")
        out.append((kind, args))
    return out


class FileReplaySource:
    def __init__(self, path, injections=(), speed=1.0, loop=False):
        base = Path(path).with_suffix("")
        z = np.load(f"{base}.npz"); meta = json.loads(Path(f"{base}.json").read_text())
        self.names = list(meta["devices"])
        self.devs = meta["device_table"]
        self.t = z["t_system"] - z["t_system"][0]
        self.p = {n: z[f"{n}__position"] for n in self.names}
        self.q = {n: z[f"{n}__quat_wxyz"] for n in self.names}
        self.v = {n: z[f"{n}__valid"].astype(bool) for n in self.names}
        self.c = {n: z[f"{n}__confidence"] if f"{n}__confidence" in z.files else np.full(len(self.t), 200)
                  for n in self.names}
        self.inj = [(k, a) for k, a in injections if k in ("dropout", "freeze", "delay", "jump")]
        self.speed, self.loop = speed, loop
        self.duration = float(self.t[-1])
        self.t0 = time.perf_counter()
        self._sample_t = 0.0
        self._jumped = set()

    def now(self):
        t = (time.perf_counter() - self.t0) * self.speed
        return t % self.duration if self.loop else t

    def finished(self):
        return not self.loop and self.now() >= self.duration

    def sample_time(self):
        return self._sample_t

    def poll(self):
        now = self.now()
        want = now
        for kind, a in self.inj:
            if kind == "delay" and float(a[0]) <= now < float(a[0]) + float(a[1]):
                want = now - float(a[2])
            if kind == "freeze" and float(a[0]) <= now < float(a[0]) + float(a[1]):
                want = min(want, float(a[0]))
        k = int(np.clip(np.searchsorted(self.t, want, side="right") - 1, 0, len(self.t) - 1))
        self._sample_t = float(self.t[k])
        out = {}
        for n in self.names:
            p, q, ok = self.p[n][k].copy(), self.q[n][k].copy(), bool(self.v[n][k])
            for kind, a in self.inj:
                if kind == "dropout" and a[0] == n and float(a[1]) <= now < float(a[1]) + float(a[2]):
                    ok = False
                if kind == "jump" and a[0] == n and now >= float(a[1]) and (n, a[1]) not in self._jumped:
                    p = p + np.array([float(a[2]), 0.0, 0.0]); self._jumped.add((n, a[1]))
            if not ok or not np.isfinite(p).all() or not np.isfinite(q).all():
                out[n] = (np.full(3, np.nan), np.full(4, np.nan), False, 0)
            else:
                out[n] = (p, q, True, int(self.c[n][k]))
        return out

    def close(self):
        pass


class LiveClockSource:
    """Wraps a devices.py source (OpenVR or mock): poses are measured 'now'."""
    def __init__(self, src):
        self.src, self.names = src, src.names
        self.t0 = time.perf_counter()
        self._sample_t = 0.0

    def now(self):
        return time.perf_counter() - self.t0

    def finished(self):
        return False

    def sample_time(self):
        return self._sample_t

    def poll(self):
        out = self.src.poll()
        self._sample_t = self.now()
        return out

    def close(self):
        if hasattr(self.src, "close"):
            self.src.close()

    def button_pressed(self):
        """Best effort: True while the menu (B/Y) button is held on either controller. NOT tested on hardware."""
        s = self.src
        if not hasattr(s, "vr"):
            return False
        try:
            mask = 1 << s.ov.k_EButton_ApplicationMenu
            for n, i in s.index.items():
                if s.vr.getTrackedDeviceClass(i) == s.ov.TrackedDeviceClass_Controller:
                    ok, st = s.vr.getControllerState(i)
                    if ok and (st.ulButtonPressed & mask):
                        return True
        except Exception:
            return False
        return False


def make_source(kind, devices_json=None, recording=None, sequence="neutral", injections=(), speed=1.0, loop=False):
    if kind == "file":
        return FileReplaySource(recording, injections, speed, loop)
    import devices as dv                                  # xr_data/src/devices.py
    table = load_device_table(devices_json) if devices_json else load_device_table()
    if kind == "openvr":
        src = dv.OpenVRSource(table)
    else:
        src = dv.MockSource(table, sequence=sequence)
    src.devs = table
    return LiveClockSource(src)
