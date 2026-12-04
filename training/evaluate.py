r"""Task 4 test harness: every policy x every condition x 20 seeded trials on the frozen test split.

    python evaluate.py                       # everything in eval.yaml
    python evaluate.py --policies zero balance --conditions nominal pushes

Outputs (results/):
    eval_trials.csv     one row per trial (machine-readable, every metric)
    eval_summary.csv    per policy x condition: mean and 95% CI of each metric, n trials
    failures/<policy>_<condition>_seed<k>.npz   per-step logs of every failed trial
                        (t, qpos, q_ref, ctrl, action, pelvis_z, z_ref, fell, track_fail) for failure analysis

A trial = one episode from a seeded random start frame of a seeded random test clip, up to
episode_steps (10 s). Metrics: success, fell, duration_s, tracking_error_m (keypoints),
joint_rms_rad, effort, action_rate, gap_steps, pushes, policy_ms (mean inference time per step,
the compute part of end-to-end latency) and command_rate_hz (control steps per simulated second).
"""
import argparse, json, time
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecNormalize, DummyVecEnv

from env_factory import make_env

HERE = Path(__file__).resolve().parent
METRICS = ["success", "fell", "duration_s", "tracking_error_m", "joint_rms_rad", "effort",
           "action_rate", "gap_steps", "pushes", "policy_ms", "command_rate_hz"]


def parse_balance(spec):
    """'balance' or 'balance:use_com=True,kp_com=0.3' -> controller keyword arguments."""
    kw = {}
    if ":" in spec:
        for item in spec.split(":", 1)[1].split(","):
            k, v = item.split("=")
            kw[k.strip()] = yaml.safe_load(v)
    return kw


def load_policy(spec, train_cfg, env=None):
    if spec == "zero":
        return lambda obs: np.zeros(29, np.float32)
    if spec.startswith("balance"):                      # model-based controller, bound to this env
        from balance_controller import BalanceController
        return BalanceController(env, **parse_balance(spec))
    path = HERE / spec
    model = PPO.load(str(path) + ".zip", device="cpu")
    dummy = DummyVecEnv([lambda: make_env("val", 0, train_cfg)])
    vn = VecNormalize.load(str(path) + "_vecnormalize.pkl", dummy)
    vn.training = False
    return lambda obs: model.predict(vn.normalize_obs(obs), deterministic=True)[0]


def run_trial(policy, env, seed, log):
    obs, info0 = env.reset(seed=seed)
    if hasattr(policy, "reset"):                         # controller: start in its balanced pose
        policy.reset()
    u = env.unwrapped
    rows, t_pol, done = [], [], False
    while not done:
        t0 = time.perf_counter(); a = policy(obs); t_pol.append(time.perf_counter() - t0)
        obs, r, term, trunc, info = env.step(a)
        done = term or trunc
        if log:
            rows.append((u.steps * u.dt, u.data.qpos.copy(), u.clip["q"][u.k].copy(), u.data.ctrl.copy(),
                         np.asarray(a, float).copy(), u.data.qpos[2], u.clip["z"][u.k]))
    res = dict(clip=info0["clip"], start_frame=info0["start_frame"], success=int(info["success"]),
               fell=int(info["fell"]), track_fail=int(info["track_fail"]),
               duration_s=info["ep_duration_s"], tracking_error_m=info["tracking_error"],
               joint_rms_rad=info["joint_rms_rad"], effort=info["effort"], action_rate=info["ep_action_rate"],
               gap_steps=info["ep_gap_steps"], pushes=info["ep_pushes"],
               policy_ms=1000 * float(np.mean(t_pol)), command_rate_hz=1.0 / u.dt)
    return res, rows


def ci95(x):
    x = np.asarray(x, float)
    return 1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan


def main(a):
    ev = yaml.safe_load(open(HERE / a.config))
    train_cfg = yaml.safe_load(open(HERE / a.train_config))
    out = HERE / "results"; (out / "failures").mkdir(parents=True, exist_ok=True)
    policies = {k: v for k, v in ev["policies"].items() if not a.policies or k in a.policies}
    conditions = {k: v for k, v in ev["conditions"].items() if not a.conditions or k in a.conditions}
    seeds = ev["test_seeds"][: a.trials] if a.trials else ev["test_seeds"]
    trials = []
    for pname, spec in policies.items():
        if spec != "zero" and not spec.startswith("balance") and not (HERE / (spec + ".zip")).exists():
            print(f"[skip] {pname}: {spec}.zip not found"); continue
        policy = None if spec.startswith("balance") else load_policy(spec, train_cfg)
        for cname, perturb in conditions.items():
            env = make_env(ev["split"], 0, train_cfg, perturb=perturb or None)
            if spec.startswith("balance"):
                policy = load_policy(spec, train_cfg, env)
            for s in seeds:
                res, rows = run_trial(policy, env, s, log=True)
                trials.append(dict(policy=pname, condition=cname, seed=s, **res))
                if not res["success"]:
                    t, q, qr, c, act, z, zr = map(np.array, zip(*rows))
                    np.savez(out / "failures" / f"{pname}_{cname}_seed{s}.npz", t=t, qpos=q, q_ref=qr, ctrl=c,
                             action=act, pelvis_z=z, z_ref=zr, fell=res["fell"], track_fail=res["track_fail"],
                             clip=res["clip"], start_frame=res["start_frame"])
            done = [r for r in trials if r["policy"] == pname and r["condition"] == cname]
            print(f"{pname:10s} {cname:14s} success {np.mean([r['success'] for r in done]):.2f}  "
                  f"fall {np.mean([r['fell'] for r in done]):.2f}  "
                  f"track err {np.mean([r['tracking_error_m'] for r in done]) * 1000:.1f} mm  (n={len(done)})")
    df = pd.DataFrame(trials)
    df.to_csv(out / "eval_trials.csv", index=False)
    summ = []
    for (p, c), g in df.groupby(["policy", "condition"], sort=False):
        row = dict(policy=p, condition=c, n_trials=len(g))
        for m in METRICS:
            row[f"{m}_mean"] = g[m].mean(); row[f"{m}_ci95"] = ci95(g[m])
        summ.append(row)
    pd.DataFrame(summ).to_csv(out / "eval_summary.csv", index=False)
    (out / "eval_protocol.json").write_text(json.dumps(dict(eval_config=ev, seeds=seeds), indent=2))
    print(f"wrote {out / 'eval_trials.csv'} and {out / 'eval_summary.csv'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="eval.yaml")
    ap.add_argument("--train-config", default="train.yaml")
    ap.add_argument("--policies", nargs="*")
    ap.add_argument("--conditions", nargs="*")
    ap.add_argument("--trials", type=int, default=None, help="use only the first N seeds (smoke test)")
    main(ap.parse_args())
