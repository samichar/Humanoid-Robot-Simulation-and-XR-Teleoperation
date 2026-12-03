"""Environment contract used by train.py and evaluate.py.

make_env(split, seed, cfg) returns the G1 imitation env (g1_imitation_env.py) for one split:
  * clips come from the frozen splits file (data/splits.json) and data/<dataset_version>/<id>.npz
  * "train" gets domain randomization; every other split runs nominal unless cfg["perturb"] is set
  * on episode end, info contains: fell, success, tracking_error (m, keypoint error),
    joint_rms_rad, effort, ep_len, plus all ep_* fields from the env
"""
import json
from pathlib import Path
import gymnasium as gym
from g1_imitation_env import G1ImitationEnv

HERE = Path(__file__).resolve().parent


class InfoAdapter(gym.Wrapper):
    def step(self, action):
        obs, r, term, trunc, info = self.env.step(action)
        if "ep_steps" in info:
            info.update(success=info["is_success"], tracking_error=info["ep_keypoint_err_m"],
                        joint_rms_rad=info["ep_joint_rms_rad"], effort=info["ep_effort"],
                        ep_len=info["ep_steps"])
        return obs, r, term, trunc, info


def split_clips(split, cfg):
    s = json.loads((HERE / cfg["splits_file"]).read_text())
    data = HERE / cfg["dataset_dir"] / s["dataset_version"]
    return [c if c == "stand" else str(data / f"{c}.npz") for c in s["splits"][split]]


def make_env(split, seed, cfg, perturb=None):
    env = G1ImitationEnv(split_clips(split, cfg),
                         randomize=(split == "train" and cfg.get("randomize", True)),
                         perturb=perturb,
                         action_mode=cfg.get("action_mode", "residual"),
                         action_scale=cfg.get("action_scale", 0.25),
                         max_episode_steps=cfg.get("episode_steps", 500))
    env = InfoAdapter(env)
    env.reset(seed=seed)
    return env
