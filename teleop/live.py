r"""Live XR teleoperation of the G1 in MuJoCo, with a safety layer (Milestone 2, Task 3).

    python live.py --source openvr                                   # live: SteamVR (Windows PC only)
    python live.py --source file --recording ..\xr_data\data\raw\squat_04.npz   # recorded input, same pipeline
    python live.py --source file --recording ... --inject dropout:tracker_1:8:1.0  # test the safety layer
    python live.py --source mock --sequence arm_raise                # synthetic motion, no hardware
    python live.py --source openvr --upper-body                      # headset + controllers only, no trackers
    (macOS: use mjpython instead of python whenever the viewer is open)

Pipeline, every 20 ms (50 Hz):
    poll poses -> input checks (valid / stale / jump / latency) -> SteamVR->MuJoCo axes (common/frames.py)
    -> calibration (neutral pose, first 1.5 s) -> causal low-pass filter -> whole-body IK (retarget.ik_step)
    -> balance correction (balance_controller, one frame at a time) -> command limits -> MuJoCo, 10 x 2 ms

Safety state machine:
    WAIT       (live) robot stands until key C is pressed       -> COUNTDOWN
    COUNTDOWN  3 s to get into the neutral pose                 -> CALIBRATE
    CALIBRATE  hold still 1.5 s; neutral pose captured (retries if anyone moved) -> ACTIVE
    ACTIVE     robot follows the operator                       -> HOLD / FALLEN / ESTOP
    HOLD       input stale, invalid, jumping or too late: reference frozen at the last good pose, robot
               keeps balancing; after 0.5 s of good input it blends back over 0.5 s -> ACTIVE
    FALLEN     pelvis too low / tilted / body on floor: 1 s pause, robot reset to standing -> HOLD
    ESTOP      key E in the viewer (or controller menu button, live): command frozen, stays until key R -> HOLD
Keys (viewer window focused): E = e-stop, R = clear e-stop, C = recalibrate, P = push (test), Q/Esc = quit

Add --save-raw <id> to also save the live input as a normal recording (xr_data/data/raw/<id>.npz/.json).
Outputs logs/live_<time>.csv (one row per tick), logs/live_<time>_events.jsonl (state changes and reasons),
logs/live_<time>_summary.json. Summarize with: python analyze_log.py logs/live_<time>.csv
"""
import argparse, csv, json, sys, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation as R

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (ROOT, ROOT / "simulation", ROOT / "training"):
    sys.path.insert(0, str(p))
import retarget as rt                                       # simulation/retarget.py
import replay as rp                                         # simulation/replay.py
from config import KEYFRAME, CONTROL_HZ                     # simulation/config.py
from common.frames import steam_pos_to_mj, steam_quat_to_mj
from balance_controller import BalanceController, _feedforward_frame
from sources import make_source, parse_injections

DT = 1.0 / CONTROL_HZ
SEGMENTS = ["head", "left_foot", "left_hand", "pelvis", "right_foot", "right_hand"]
# safety thresholds (report these)
STALE_S = 0.10          # a segment with no valid sample for this long is stale
MAX_JUMP_M = 0.25       # position change in one 20 ms tick that is treated as a glitch (12.5 m/s)
MAX_LATENCY_S = 0.15    # pose age at command time above this -> HOLD
RECOVER_S = 0.5         # healthy input needed before leaving HOLD
BLEND_S = 0.5           # blend from the frozen pose back to live
COUNTDOWN_S = 3.0       # after pressing C: time to get into the neutral pose before capture starts
STILL_M = 0.03          # max position spread (std) of any device during the 1.5 s neutral capture
FALL_Z, FALL_TILT_DEG = 0.40, 60.0
RESET_PAUSE_S = 1.0
FILTER_HZ = 5.0         # causal first-order low-pass on targets (adds ~1/(2*pi*fc) = 32 ms of lag)
MAX_JOINT_SPEED = 10.0  # rad/s limit on the commanded joint targets
MAX_HAND_REACH = 0.85   # m, hand targets are kept within this distance of the pelvis target
LIFT_M = 0.03           # a reference foot this much above the other foot is treated as lifted


class LiveTeleop:
    def __init__(self, a):
        self.a = a
        self.src = make_source(a.source, a.devices, a.recording, a.sequence, parse_injections(a.inject),
                               a.speed, a.loop)
        self.role = {d["name"]: d["role"] for d in self.src.src.devs} if hasattr(self.src, "src") else \
                    {d["name"]: d["role"] for d in self.src.devs}
        self.injections = parse_injections(a.inject)
        # --upper-body: headset + controllers only; pelvis and feet are pinned to the standing pose
        self.active = ["head", "left_hand", "right_hand"] if a.upper_body else list(SEGMENTS)
        if a.pin_feet and not a.upper_body:              # track pelvis (squats) but keep the feet planted
            self.active = [s for s in self.active if s not in ("left_foot", "right_foot")]
        # live: wait for the operator to press C before calibrating; recordings start in neutral already
        self.wait_for_key = a.source == "openvr" if a.wait is None else a.wait == "yes"
        M = rt.build_model(SEGMENTS)                         # G1 + IK sites + target markers
        self.M = M
        self.sim, self.ik, self.scratch = mujoco.MjData(M), mujoco.MjData(M), mujoco.MjData(M)
        key = mujoco.mj_name2id(M, mujoco.mjtObj.mjOBJ_KEY, KEYFRAME)
        mujoco.mj_resetDataKeyframe(M, self.ik, key)
        self.q_key = self.ik.qpos.copy()
        rt.soft_knee_stand(M, self.ik)
        self.q_stand = self.ik.qpos.copy()
        self.sites = {s: mujoco.mj_name2id(M, mujoco.mjtObj.mjOBJ_SITE, f"ik_{s}") for s in SEGMENTS}
        self.fixed = {}                                      # standing-pose targets for segments not tracked
        for s in SEGMENTS:
            p, Rm = rt.site_pose(M, self.ik, self.sites[s])
            self.fixed[s] = (p, R.from_matrix(Rm))
        self.mocap = {s: M.body_mocapid[mujoco.mj_name2id(M, mujoco.mjtObj.mjOBJ_BODY, f"target_{s}")]
                      for s in SEGMENTS}
        jids = M.actuator_trnid[:, 0]
        self.lo, self.hi = M.jnt_range[jids, 0], M.jnt_range[jids, 1]
        self.sub = int(round(DT / M.opt.timestep))
        self.pelvis = mujoco.mj_name2id(M, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self.floor = mujoco.mj_name2id(M, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        self.feet_ids = [mujoco.mj_name2id(M, mujoco.mjtObj.mjOBJ_BODY, b)
                         for b in ("left_ankle_roll_link", "right_ankle_roll_link")]
        # balance controller, used one frame at a time (no look-ahead is possible live)
        shim = SimpleNamespace(model=M, data=self.sim, metadata={"render_fps": CONTROL_HZ},
                               action_scale=a.max_correction, q_stand_full=self.q_key, clip=None)
        shim.unwrapped = shim
        self.bal = BalanceController(shim, max_correction=a.max_correction)
        self.bal.planted_z = self.bal._stand_foot_z()
        self.corr = np.zeros(len(self.bal.bal_act))
        self.reset_robot()
        # state
        self.state, self.state_since, self.reason = ("WAIT" if self.wait_for_key else "CALIBRATE"), 0.0, "start"
        self.cal_buf = {s: [] for s in self.active}
        self.cal = None; self.off = None
        self.last_good = {}; self.last_valid_t = {}; self.filt = {}
        self.healthy_since = None; self.blend_from = None; self.blend_t0 = None
        self.q_ref = self.q_stand.copy(); self.q_frozen = None
        self.cmd = self.q_stand[7:].copy()
        self.keys = []; self.estop_button_prev = False
        self.events = []; self.rows = []; self.tick = 0; self.overruns = 0; self.fired = set()
        self.raw_log = []

    # ------------------------------------------------------------------ robot
    def reset_robot(self):
        self.sim.qpos[:] = self.q_stand; self.sim.qvel[:] = 0
        self.sim.ctrl[:] = self.q_stand[7:]
        mujoco.mj_forward(self.M, self.sim)
        self.ik.qpos[:] = self.q_stand
        self.corr[:] = 0

    def fallen(self):
        d = self.sim
        tilt = np.degrees(np.arccos(np.clip(d.xmat[self.pelvis][8], -1, 1)))
        if d.qpos[2] < FALL_Z or tilt > FALL_TILT_DEG:
            return f"pelvis z {d.qpos[2]:.2f} m, tilt {tilt:.0f} deg"
        for i in range(d.ncon):
            g1, g2 = d.contact[i].geom1, d.contact[i].geom2
            if self.floor in (g1, g2):
                b = self.M.geom_bodyid[g2 if g1 == self.floor else g1]
                if b not in self.feet_ids and self.M.body_mocapid[b] < 0:
                    return f"{mujoco.mj_id2name(self.M, mujoco.mjtObj.mjOBJ_BODY, b)} touched the floor"
        return None

    # ------------------------------------------------------------------ state machine
    def set_state(self, new, reason, now):
        if new == self.state:
            return
        self.events.append({"t": round(now, 3), "from": self.state, "to": new, "reason": reason})
        print(f"[{now:7.2f}s] {self.state} -> {new}: {reason}")
        self.state, self.state_since, self.reason = new, now, reason
        if new == "HOLD":
            self.q_frozen = self.q_ref.copy(); self.healthy_since = None
        if new == "CALIBRATE":
            self.cal_buf = {s: [] for s in self.active}

    # ------------------------------------------------------------------ input
    def read_inputs(self, now):
        raw = self.src.poll()
        age = now - self.src.sample_time()
        self.raw_log.append((now, raw))                     # saved as a record.py-format recording
        seg = {}
        problems = []
        for name, (p, q, ok, conf) in raw.items():
            s = self.role.get(name)
            if s not in self.active:
                continue
            if ok:
                pm = steam_pos_to_mj(p); qm = steam_quat_to_mj(np.asarray(q)[[1, 2, 3, 0]])
                prev = self.last_good.get(s)
                if prev is not None and np.linalg.norm(pm - prev[0]) > MAX_JUMP_M:
                    problems.append(f"{s} jumped {np.linalg.norm(pm - prev[0]):.2f} m")
                    ok = False
                else:
                    seg[s] = (pm, qm)
                    self.last_good[s] = (pm, qm); self.last_valid_t[s] = now
        for s in self.active:
            if now - self.last_valid_t.get(s, -1e9) > STALE_S:
                problems.append(f"{s} lost ({'never seen' if s not in self.last_valid_t else 'stale'})")
        if age > MAX_LATENCY_S:
            problems.append(f"input latency {age * 1000:.0f} ms")
        return seg, problems, age

    def calibrate(self):
        """Same math as the offline pipeline: replay.calibrate (yaw, origin, scale) + retarget.neutral_offsets."""
        rec = {}
        for s, buf in self.cal_buf.items():
            P = np.array([b[0] for b in buf]); Q = np.array([b[1] for b in buf])
            rec[s] = {"t": np.zeros(len(P)), "p": P, "q": Q, "valid": np.ones(len(P), bool)}
        d = mujoco.MjData(self.M); d.qpos[:] = self.q_stand; mujoco.mj_kinematics(self.M, d)
        if "pelvis" in rec:
            self.cal = rp.calibrate(rec, robot_pelvis_z=float(self.q_stand[2]))
        else:                                                # upper body only: origin and scale from the head
            fwd = R.from_quat(rec["head"]["q"]).apply([1, 0, 0]).mean(axis=0)
            ph = rec["head"]["p"]
            head_robot_z = rt.site_pose(self.M, d, self.sites["head"])[0][2]
            self.cal = {"yaw_rad": float(np.arctan2(fwd[1], fwd[0])),
                        "origin_m": [float(ph[:, 0].mean()), float(ph[:, 1].mean()), 0.0], "floor_m": 0.0,
                        "scale": float(head_robot_z / ph[:, 2].mean()), "mode": "upper_body (head-based)"}
        rp.apply_calibration(rec, self.cal)
        self.off = {}
        for s in rec:
            p_r, R_r = rt.site_pose(self.M, d, self.sites[s])
            q_h = R.from_quat(rec[s]["q"]).mean()
            self.off[s] = {"dp": p_r - rec[s]["p"].mean(axis=0), "dR": q_h.inv() * R.from_matrix(R_r)}

    def to_targets(self, s, p, q):
        """Calibrated, offset, filtered IK target for one segment."""
        Rinv = R.from_euler("z", -self.cal["yaw_rad"]); o = np.array(self.cal["origin_m"])
        pc = self.cal["scale"] * Rinv.apply(p - o) + self.off[s]["dp"]
        Rc = Rinv * R.from_quat(q) * self.off[s]["dR"]
        alpha = 1 - np.exp(-2 * np.pi * FILTER_HZ * DT)
        if s in self.filt:                                   # causal low-pass (exponential)
            fp, fR = self.filt[s]
            pc = fp + alpha * (pc - fp)
            Rc = fR * R.from_rotvec(alpha * (fR.inv() * Rc).as_rotvec())
        self.filt[s] = (pc, Rc)
        return pc, Rc

    # ------------------------------------------------------------------ one control tick
    def step(self, now):
        t_start = time.perf_counter()
        seg, problems, age = self.read_inputs(now)
        healthy = not problems
        for k in self.keys:
            if k == "E": self.set_state("ESTOP", "e-stop key", now)
            elif k == "R" and self.state == "ESTOP": self.set_state("HOLD", "e-stop cleared", now)
            elif k == "C": self.cal = None; self.set_state("COUNTDOWN", "calibrate key", now)
            elif k == "P": self.sim.qvel[0] += 0.5; self.events.append({"t": round(now, 3), "event": "push 0.5 m/s"})
        self.keys = []
        btn = self.src.button_pressed() if hasattr(self.src, "button_pressed") else False
        if btn and not self.estop_button_prev:
            self.set_state("ESTOP", "controller menu button", now)
        self.estop_button_prev = btn
        for kind, args in self.injections:                  # scripted tests (estop / push; the rest are in sources.py)
            if kind == "calib" and now >= float(args[0]) and ("calib", args[0]) not in self.fired:
                self.fired.add(("calib", args[0])); self.keys.append("C")
            if kind not in ("estop", "push"):
                continue
            t0 = float(args[0])
            if kind == "estop" and now >= t0 and ("estop", t0) not in self.fired:
                self.fired.add(("estop", t0)); self.set_state("ESTOP", "injected e-stop", now)
            if kind == "estop" and len(args) > 1 and now >= float(args[1]) and ("clear", t0) not in self.fired \
                    and self.state == "ESTOP":
                self.fired.add(("clear", t0)); self.set_state("HOLD", "injected e-stop clear", now)
            if kind == "push" and now >= t0 and ("push", t0) not in self.fired:
                self.fired.add(("push", t0))
                self.sim.qvel[0] += float(args[1]); self.events.append({"t": round(now, 3), "event": f"push {args[1]} m/s"})

        # --- states
        if self.state == "WAIT":
            if self.tick % (3 * CONTROL_HZ) == 0:
                print("  ready: stand in a neutral pose (arms down, look forward) and press C in the viewer")
        elif self.state == "COUNTDOWN":
            left = COUNTDOWN_S - (now - self.state_since)
            if abs(left - round(left)) < DT / 2 and left > 0.1:
                print(f"  calibrating in {round(left)}...")
            if left <= 0:
                self.set_state("CALIBRATE", "countdown done, hold still", now)
        elif self.state == "CALIBRATE":
            for s, v in seg.items():
                self.cal_buf[s].append(v)
            # same window as the offline pipeline: the first NEUTRAL_S seconds, needing >= 0.5 s of
            # valid samples per device (extends while a device is missing)
            missing = [s for s, b in self.cal_buf.items() if len(b) < 0.5 * CONTROL_HZ]
            if now - self.state_since >= rp.NEUTRAL_S and not missing:
                moving = {s: float(np.linalg.norm(np.std([b[0] for b in buf], axis=0)))
                          for s, buf in self.cal_buf.items()}
                moving = {s: v for s, v in moving.items() if v > STILL_M}
                if moving:                                   # operator moved: neutral pose would be wrong
                    print("  moved during calibration (" + ", ".join(f"{s} {v * 100:.1f} cm" for s, v in moving.items())
                          + "), retrying - hold still")
                    self.set_state("COUNTDOWN", "moved during calibration", now)
                    return self._finish_tick(now, problems, age, t_start)
                self.calibrate(); self.filt = {}
                self.blend_from, self.blend_t0 = self.q_stand.copy(), now     # ease in from standing
                self.set_state("ACTIVE", "calibrated", now)
            elif missing and self.tick % (2 * CONTROL_HZ) == 0 and now - self.state_since > rp.NEUTRAL_S:
                print(f"  calibrating... waiting for valid poses from: {missing}")
        elif self.state == "FALLEN":
            if now - self.state_since >= RESET_PAUSE_S:
                self.reset_robot(); self.q_ref = self.q_stand.copy(); self.filt = {}
                self.set_state("HOLD", "reset to standing after fall", now)
        elif self.state in ("ACTIVE", "HOLD"):
            if self.state == "ACTIVE" and not healthy:
                self.set_state("HOLD", "; ".join(problems), now)
            elif self.state == "HOLD":
                if healthy:
                    self.healthy_since = now if self.healthy_since is None else self.healthy_since
                    if now - self.healthy_since >= RECOVER_S:
                        self.blend_from, self.blend_t0 = self.q_frozen.copy(), now
                        self.set_state("ACTIVE", "input healthy again", now)
                else:
                    self.healthy_since = None

        # --- reference pose
        if self.state == "ACTIVE" and self.cal is not None:
            targets = {}
            for s in SEGMENTS:
                if s not in self.active:
                    targets[s] = self.fixed[s]               # not tracked: pinned to the standing pose
                elif s in seg:
                    p, Rc = self.to_targets(s, *seg[s])
                    targets[s] = (p, Rc)
                elif s in self.filt:
                    targets[s] = self.filt[s]                # momentary gap: hold last filtered target
            pel = targets["pelvis"][0]
            for h in ("left_hand", "right_hand"):            # workspace limit on hand targets
                v = targets[h][0] - pel; n = np.linalg.norm(v)
                if n > MAX_HAND_REACH:
                    targets[h] = (pel + v * MAX_HAND_REACH / n, targets[h][1])
            ik_t = {s: (p, Rc.as_matrix() if rt.TASKS[s][2] else None) for s, (p, Rc) in targets.items()}
            for s, (p, Rc) in targets.items():
                self.sim.mocap_pos[self.mocap[s]] = p
            q_prev = self.ik.qpos.copy()
            rt.ik_step(self.M, self.ik, ik_t, self.sites, self.q_stand, self.lo, self.hi, q_prev)
            q_live = self.ik.qpos.copy()
            if self.blend_from is not None:                  # smooth return from HOLD
                w = min(1.0, (now - self.blend_t0) / BLEND_S)
                q_live[7:] = (1 - w) * self.blend_from[7:] + w * q_live[7:]
                if w >= 1.0: self.blend_from = None
            self.q_ref = q_live
        elif self.state == "HOLD" and self.q_frozen is not None:
            self.q_ref = self.q_frozen
        elif self.state in ("WAIT", "COUNTDOWN", "CALIBRATE", "FALLEN"):
            self.q_ref = self.q_stand.copy()

        # --- balance correction + command limits (not in ESTOP: command frozen)
        if self.state != "ESTOP":
            fz = self._ref_foot_z(self.q_ref)
            lifted = (fz - fz[::-1]) > LIFT_M
            w = np.array([0.5, 0.5]) if lifted.all() or not lifted.any() else np.where(lifted, 0.0, 1.0)
            if not self.a.no_balance:
                self.corr = np.clip(_feedforward_frame(self.bal, self.M, self.scratch, self.q_ref, w, self.corr, 3, 0.05),
                                    -self.a.max_correction, self.a.max_correction)
            target = self.q_ref[7:].copy()
            if not self.a.no_balance:
                target[self.bal.bal_act] += self.corr
            target = np.clip(target, self.lo, self.hi)
            step = MAX_JOINT_SPEED * DT
            self.cmd = self.cmd + np.clip(target - self.cmd, -step, step)
        self.sim.ctrl[:] = self.cmd
        t_cmd = time.perf_counter()
        for _ in range(self.sub):
            mujoco.mj_step(self.M, self.sim)

        if self.state in ("ACTIVE", "HOLD", "ESTOP"):
            why = self.fallen()
            if why:
                self.set_state("FALLEN", why, now)
        self._finish_tick(now, problems, age, t_start, t_cmd)

    def _finish_tick(self, now, problems, age, t_start, t_cmd=None):
        if t_cmd is None:
            self.sim.ctrl[:] = self.cmd
            t_cmd = time.perf_counter()
            for _ in range(self.sub):
                mujoco.mj_step(self.M, self.sim)
        compute_ms = (t_cmd - t_start) * 1000
        self.rows.append([round(now, 4), self.state, round(age * 1000, 1), round(compute_ms, 2),
                          round(age * 1000 + compute_ms, 1), len(problems), round(float(self.sim.qpos[2]), 4),
                          round(float(np.degrees(np.arccos(np.clip(self.sim.xmat[self.pelvis][8], -1, 1)))), 2),
                          round(float(np.abs(self.corr).max()), 3), "; ".join(problems)])
        self.tick += 1

    def _ref_foot_z(self, q):
        self.scratch.qpos[:] = q
        mujoco.mj_kinematics(self.M, self.scratch)
        return self.scratch.xpos[self.feet_ids, 2].copy()

    # ------------------------------------------------------------------ main loop
    def run(self):
        viewer = None
        if not self.a.headless:
            from mujoco import viewer as mjviewer
            names = {69: "E", 82: "R", 67: "C", 80: "P", 81: "Q", 256: "Q"}
            viewer = mjviewer.launch_passive(self.M, self.sim, key_callback=lambda k: self.keys.append(names.get(k, "")))
        if self.wait_for_key:
            print("Put the headset on. When standing in a neutral pose (arms down, looking forward), press C in the "
                  "MuJoCo window (or have a teammate press it). 3 s countdown, then hold still for 1.5 s.")
        else:
            print("Calibrating from the first 1.5 s (neutral pose)...")
        t_next = time.perf_counter()
        try:
            while True:
                now = self.src.now()
                if self.src.finished() or (self.a.duration and now >= self.a.duration) or "Q" in self.keys:
                    break
                if viewer is not None and not viewer.is_running():
                    break
                self.step(now)
                if viewer is not None:
                    viewer.sync()
                t_next += DT
                slack = t_next - time.perf_counter()
                if slack > 0:
                    time.sleep(slack)
                else:
                    self.overruns += 1
                    if slack < -0.2: t_next = time.perf_counter()   # far behind: resync, don't burst
        finally:
            if viewer is not None:
                viewer.close()
            self.src.close()
            self.save()

    def save_recording(self):
        """Write the live input stream in the same format as xr_data/src/record.py, so a live session can be
        retargeted (simulation/retarget.py), replayed (live.py --source file) or added to the dataset."""
        a = self.a
        out = ROOT / "xr_data" / "data" / "raw"
        rid = a.save_raw
        names = list(self.raw_log[0][1].keys())
        data = {"t_system": np.array([t for t, _ in self.raw_log])}
        for n in names:
            data[f"{n}__position"] = np.array([r[n][0] for _, r in self.raw_log], float)
            data[f"{n}__quat_wxyz"] = np.array([r[n][1] for _, r in self.raw_log], float)
            data[f"{n}__valid"] = np.array([r[n][2] for _, r in self.raw_log], bool)
            data[f"{n}__confidence"] = np.array([r[n][3] for _, r in self.raw_log], int)
        np.savez(out / f"{rid}.npz", **data)
        table = self.src.src.devs if hasattr(self.src, "src") else self.src.devs
        meta = {"id": rid, "sequence": a.sequence_label or "live", "operator": a.operator, "source": a.source,
                "recorded_by": "teleop/live.py", "rate_hz": CONTROL_HZ, "devices": names, "device_table": table,
                "date": time.strftime("%Y-%m-%d %H:%M:%S"), "neutral_window_s": rp.NEUTRAL_S,
                "units": "meters", "axes": "OpenVR tracking space (+Y up, -Z forward)",
                "orientation": "unit quaternion, order w,x,y,z, rotation of device frame in tracking frame"}
        (out / f"{rid}.json").write_text(json.dumps(meta, indent=2))
        print(f"recording: {out / rid}.npz (+ .json)  ->  retarget with: "
              f"python ../simulation/retarget.py --recording ../xr_data/data/raw/{rid}.npz --view")

    def save(self):
        out = HERE / "logs"; out.mkdir(exist_ok=True)
        stem = out / f"live_{time.strftime('%Y%m%d_%H%M%S')}"
        with open(f"{stem}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["t", "state", "input_age_ms", "compute_ms", "latency_ms", "n_problems",
                        "pelvis_z", "pelvis_tilt_deg", "max_correction_rad", "problems"])
            w.writerows(self.rows)
        with open(f"{stem}_events.jsonl", "w") as f:
            for e in self.events:
                f.write(json.dumps(e) + "\n")
        rows = self.rows
        dur = rows[-1][0] - rows[0][0] if len(rows) > 1 else 0.0
        states = {}
        for r in rows:
            states[r[1]] = states.get(r[1], 0) + DT
        lat = np.array([r[4] for r in rows if r[1] == "ACTIVE"]) if rows else np.array([])
        summary = {"source": self.a.source, "recording": self.a.recording, "inject": self.a.inject,
                   "duration_s": round(dur, 2), "ticks": len(rows),
                   "command_rate_hz": round(len(rows) / dur, 1) if dur else None, "overruns": self.overruns,
                   "time_in_state_s": {k: round(v, 2) for k, v in states.items()},
                   "falls": sum(1 for e in self.events if e.get("to") == "FALLEN"),
                   "holds": sum(1 for e in self.events if e.get("to") == "HOLD"),
                   "estops": sum(1 for e in self.events if e.get("to") == "ESTOP"),
                   "latency_ms_active": {"p50": float(np.percentile(lat, 50)), "p95": float(np.percentile(lat, 95)),
                                         "max": float(lat.max())} if len(lat) else None,
                   "thresholds": {"stale_s": STALE_S, "max_jump_m": MAX_JUMP_M, "max_latency_s": MAX_LATENCY_S,
                                  "recover_s": RECOVER_S, "blend_s": BLEND_S, "fall_z_m": FALL_Z,
                                  "fall_tilt_deg": FALL_TILT_DEG, "filter_hz": FILTER_HZ,
                                  "max_joint_speed_rad_s": MAX_JOINT_SPEED, "max_hand_reach_m": MAX_HAND_REACH,
                                  "max_correction_rad": self.a.max_correction},
                   "calibration": self.cal}
        Path(f"{stem}_summary.json").write_text(json.dumps(summary, indent=2))
        if self.a.save_raw and self.raw_log:
            self.save_recording()
        print(f"\nlog: {stem}.csv\n{json.dumps({k: summary[k] for k in ('duration_s', 'command_rate_hz', 'time_in_state_s', 'falls', 'holds', 'estops', 'latency_ms_active')}, indent=1)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=["openvr", "file", "mock"], required=True)
    ap.add_argument("--recording", help="xr_data/data/raw/<id>.npz (with --source file)")
    ap.add_argument("--sequence", default="arm_raise", help="mock motion: neutral | arm_raise | squat | step")
    ap.add_argument("--devices", default=None, help="devices.json (default xr_data/configs/devices.json)")
    ap.add_argument("--inject", action="append", help="fault injection, see sources.py (repeatable)")
    ap.add_argument("--speed", type=float, default=1.0, help="replay speed (file source)")
    ap.add_argument("--loop", action="store_true", help="loop the recording")
    ap.add_argument("--duration", type=float, default=None, help="stop after this many seconds")
    ap.add_argument("--headless", action="store_true", help="no viewer (for scripted tests)")
    ap.add_argument("--no-balance", action="store_true", help="send the IK pose straight to the servos")
    ap.add_argument("--max-correction", type=float, default=0.5, help="balance correction limit (rad)")
    ap.add_argument("--pin-feet", action="store_true",
                    help="ignore the foot trackers: feet stay planted, pelvis/head/hands are tracked (more stable)")
    ap.add_argument("--wait", choices=["yes", "no"], default=None,
                    help="wait for key C before calibrating (default: yes for openvr, no for file/mock)")
    ap.add_argument("--upper-body", action="store_true",
                    help="headset + controllers only (no trackers): legs and pelvis stay in the standing pose")
    ap.add_argument("--save-raw", metavar="ID", help="also save the input stream as xr_data/data/raw/<ID>.npz/.json")
    ap.add_argument("--sequence-label", help="motion label stored with --save-raw (e.g. squat)")
    ap.add_argument("--operator", default="unknown", help="operator name stored with --save-raw")
    a = ap.parse_args()
    if a.source == "file" and not a.recording:
        ap.error("--source file needs --recording")
    LiveTeleop(a).run()
