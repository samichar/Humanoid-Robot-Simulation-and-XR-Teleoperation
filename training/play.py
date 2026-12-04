r"""Watch the G1 track a clip in the MuJoCo viewer, with physics, with or without a trained policy.

Run from training\ with the venv active:
    python play.py --clip arm_wave_raise                          # no policy: reference straight to the servos
    python play.py --clip arm_wave_raise --policy balance         # model-based balance controller
    python play.py --clip arm_wave_raise --policy runs/seed_0/best # trained policy
    python play.py --clip arm_wave_raise --policy runs/seed_0/best --condition pushes   # a condition from eval.yaml

--clip accepts a recording id (makes the reference with retarget.py if needed), a retarget .npz
path, or "stand". The episode restarts after a fall or at the end of the clip; close the window to quit.
"""
import argparse, sys, time
from argparse import Namespace
from pathlib import Path
import numpy as np
import yaml

from g1_imitation_env import G1ImitationEnv

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def find_clip(clip):
    if clip == "stand" or clip.endswith(".npz"):
        return clip
    for p in sorted((HERE / "data").glob(f"*/{clip}.npz")) + [ROOT / "results" / f"retarget_{clip}.npz"]:
        if p.exists():
            return str(p)
    raw = ROOT / "xr_data" / "data" / "raw" / f"{clip}.npz"       # not retargeted yet: do it now
    if not raw.exists():
        sys.exit(f"no clip or raw recording named '{clip}'")
    sys.path.insert(0, str(ROOT / "simulation"))
    import retarget
    retarget.main(Namespace(recording=str(raw), mode="kinematic", view=False, no_filter=False))
    return str(ROOT / "results" / f"retarget_{clip}.npz")


def main(a):
    perturb = yaml.safe_load(open(HERE / "eval.yaml"))["conditions"][a.condition] if a.condition else None
    env = G1ImitationEnv([find_clip(a.clip)], perturb=perturb or None, random_start=False,
                         max_episode_steps=10**6, action_mode=a.action_mode)
    ctrl = None
    if a.policy == "zero":
        act = lambda obs: np.zeros(env.nu)
    elif a.policy.startswith("balance"):
        from balance_controller import BalanceController
        from evaluate import parse_balance
        ctrl = BalanceController(env, **parse_balance(a.policy))
        act = ctrl
    else:
        from stable_baselines3 import PPO
        from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
        model = PPO.load(str(HERE / a.policy) + ".zip", device="cpu")
        vn = VecNormalize.load(str(HERE / a.policy) + "_vecnormalize.pkl", DummyVecEnv([lambda: env]))
        vn.training = False
        act = lambda obs: model.predict(vn.normalize_obs(obs), deterministic=True)[0]

    from mujoco import viewer
    obs, _ = env.reset(seed=a.seed, options={"start_frame": a.start})
    if ctrl: ctrl.reset()
    with viewer.launch_passive(env.model, env.data) as v:
        while v.is_running():
            t0 = time.perf_counter()
            obs, r, term, trunc, info = env.step(act(obs))
            v.sync()
            if term or trunc:
                why = "FELL" if info["fell"] else "TRACKING FAIL" if info["track_fail"] else "end of clip"
                print(f"{why} after {info['ep_duration_s']:.1f} s | joint RMS {info['ep_joint_rms_rad']:.3f} rad"
                      f" | keypoint err {info['ep_keypoint_err_m'] * 1000:.0f} mm | restarting")
                time.sleep(1.5)
                obs, _ = env.reset(seed=a.seed, options={"start_frame": a.start})
                if ctrl: ctrl.reset()
            time.sleep(max(0.0, env.dt / a.speed - (time.perf_counter() - t0)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", default="arm_wave_raise")
    ap.add_argument("--policy", default="zero", help='"zero", "balance", or a model path without .zip, e.g. runs/seed_0/best')
    ap.add_argument("--condition", default=None, help="a condition name from eval.yaml, e.g. pushes")
    ap.add_argument("--action-mode", default="residual", choices=["residual", "absolute"])
    ap.add_argument("--start", type=int, default=0, help="start frame (50 Hz)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--speed", type=float, default=1.0, help="playback speed, 0.5 = slow motion")
    main(ap.parse_args())
