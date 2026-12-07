r"""Summarize a live.py log for the report: latency, command rate, time per state, every state change,
and a timeline figure (state, pelvis height/tilt, latency).

    python analyze_log.py logs/live_20261207_113152.csv
    python analyze_log.py              (newest log)
Writes <log>_timeline.png next to the log.
"""
import argparse, glob, json, os
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

STATES = ["CALIBRATE", "ACTIVE", "HOLD", "ESTOP", "FALLEN"]
COLORS = {"CALIBRATE": "#9e9e9e", "ACTIVE": "#2e7d32", "HOLD": "#f9a825", "ESTOP": "#c62828", "FALLEN": "#6a1b9a"}


def main(a):
    path = a.log or max(glob.glob(str(Path(__file__).parent / "logs" / "live_*[0-9].csv")), key=os.path.getmtime)
    d = pd.read_csv(path)
    stem = path[:-4]
    ev = [json.loads(l) for l in open(f"{stem}_events.jsonl")] if os.path.exists(f"{stem}_events.jsonl") else []
    act = d[d.state == "ACTIVE"]
    dur = d.t.iloc[-1] - d.t.iloc[0]
    print(f"log: {path}\nduration {dur:.1f} s, {len(d)} ticks, command rate {len(d) / dur:.1f} Hz (target 50)")
    print("time in state:", {s: f"{(d.state == s).sum() / 50:.1f} s" for s in STATES if (d.state == s).any()})
    if len(act):
        for c, name in (("latency_ms", "end-to-end (pose age + compute)"), ("input_age_ms", "pose age"),
                        ("compute_ms", "compute")):
            v = act[c]
            print(f"{name:32s} p50 {v.median():6.1f} ms  p95 {v.quantile(.95):6.1f} ms  max {v.max():6.1f} ms")
    print("\nstate changes:")
    for e in ev:
        print(f"  {e['t']:7.2f} s  " + (f"{e['from']} -> {e['to']}: {e['reason']}" if "to" in e else e.get("event", "")))

    fig, ax = plt.subplots(3, 1, figsize=(10, 6.5), sharex=True, gridspec_kw={"height_ratios": [0.6, 1, 1]})
    for s in STATES:
        ax[0].fill_between(d.t, 0, 1, where=(d.state == s), color=COLORS[s], step="post", label=s, linewidth=0)
    ax[0].set_yticks([]); ax[0].set_ylabel("state")
    ax[0].legend(ncol=5, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False, fontsize=8)
    ax[1].plot(d.t, d.pelvis_z, color="#1565c0", lw=1.2); ax[1].set_ylabel("pelvis height (m)", color="#1565c0")
    t2 = ax[1].twinx(); t2.plot(d.t, d.pelvis_tilt_deg, color="#ef6c00", lw=1); t2.set_ylabel("tilt (deg)", color="#ef6c00")
    ax[2].plot(d.t, d.latency_ms, color="#424242", lw=1); ax[2].set_ylabel("latency (ms)")
    ax[2].axhline(150, color="#c62828", ls="--", lw=0.8)
    ax[2].text(d.t.iloc[0], 155, "HOLD threshold (150 ms)", fontsize=7, color="#c62828")
    ax[2].set_xlabel("time (s)")
    for x in ax:
        x.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(f"{stem}_timeline.png", dpi=150)
    print(f"\nfigure: {stem}_timeline.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("log", nargs="?")
    main(ap.parse_args())
