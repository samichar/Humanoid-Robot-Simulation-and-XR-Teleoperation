"""Mean +/- std across seeds of validation metrics vs environment steps -> plots/training_curves.png
and runs/summary.json (best-checkpoint validation metrics per seed + the selected seed).
Run from training/:  python plot_training.py            (or --runs-dir runs_smoke)"""
import glob, json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import argparse, sys
HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser(); ap.add_argument("--runs-dir", default="runs"); RUNS = HERE / ap.parse_args().runs_dir
runs = {Path(p).parent.name.split("seed_")[1]: pd.read_csv(p) for p in sorted(glob.glob(str(RUNS / "seed_*" / "metrics.csv")))}
if not runs:
    sys.exit(f"no {RUNS}/seed_*/metrics.csv found")
(HERE / "plots").mkdir(exist_ok=True)
cols = [("val_return", "Validation return"), ("val_success_rate", "Success rate"),
        ("val_fall_rate", "Fall rate"), ("val_tracking_error", "Keypoint tracking error (m)")]
fig, ax = plt.subplots(1, 4, figsize=(16, 3.5))
for a, (c, title) in zip(ax, cols):
    steps = runs[next(iter(runs))]["env_steps"].values
    n = min(len(r) for r in runs.values())
    M = np.stack([r[c].values[:n] for r in runs.values()])
    a.plot(steps[:n], M.mean(0)); a.fill_between(steps[:n], M.mean(0) - M.std(0), M.mean(0) + M.std(0), alpha=0.25)
    a.set_title(f"{title} (n={len(runs)} seeds)"); a.set_xlabel("Environment steps"); a.grid(alpha=0.3)
plt.tight_layout(); plt.savefig(HERE / "plots" / "training_curves.png", dpi=150)
best = {}
for s, r in runs.items():
    b = r[r.is_best == 1].iloc[-1]
    best[s] = {k: float(b[k]) for k in ["env_steps", "val_success_rate", "val_fall_rate", "val_tracking_error"]}
sel = max(best, key=lambda s: (best[s]["val_success_rate"], -best[s]["val_tracking_error"]))
json.dump(dict(per_seed_best=best, selected_seed=sel, rule="max val success, tie -> min val tracking error"),
          open(RUNS / "summary.json", "w"), indent=2)
print("selected seed:", sel)
