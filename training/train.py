"""PPO training across seeds with validation-based checkpoint selection.

  python train.py              # all seeds in train.yaml
  python train.py --seed 0     # one seed

Per seed writes runs/seed_<k>/{metrics.csv, best.zip, best_vecnormalize.pkl, last.zip,
last_vecnormalize.pkl, config.yaml}. A model must always be loaded with its vecnormalize file.
metrics.csv rows (every eval_freq_steps): env_steps, train_return, val_return, val_success_rate,
val_fall_rate, val_tracking_error, is_best. The final test split is NEVER touched here.
"""
import argparse, csv, importlib, shutil
from pathlib import Path
import numpy as np
import yaml
import torch
import torch.nn as nn
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv, VecNormalize
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

HERE = Path(__file__).resolve().parent


def load_factory(spec):
    mod, fn = spec.split(":")
    return getattr(importlib.import_module(mod), fn)


def validate(model, make_env, cfg, seed, n_episodes, vecnorm):
    env = make_env("val", seed + 10_000, cfg)          # fixed validation seeds
    rets, fell, succ, err = [], [], [], []
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed + 10_000 + ep)
        done, R, info = False, 0.0, {}
        while not done:
            a, _ = model.predict(vecnorm.normalize_obs(obs), deterministic=True)  # frozen train stats
            obs, r, term, trunc, info = env.step(a)
            R += r
            done = term or trunc
        rets.append(R); fell.append(info["fell"]); succ.append(info["success"]); err.append(info["tracking_error"])
    return dict(val_return=float(np.mean(rets)), val_success_rate=float(np.mean(succ)),
                val_fall_rate=float(np.mean(fell)), val_tracking_error=float(np.mean(err)))


class ValCallback(BaseCallback):
    def __init__(self, make_env, cfg, seed, out):
        super().__init__()
        self.make_env_, self.cfg, self.seed, self.out = make_env, cfg, seed, out
        self.next_eval, self.best = cfg["eval_freq_steps"], (-1.0, np.inf)
        self.f = open(out / "metrics.csv", "w", newline="")
        self.w = csv.DictWriter(self.f, ["env_steps", "train_return", "val_return", "val_success_rate",
                                         "val_fall_rate", "val_tracking_error", "is_best"])
        self.w.writeheader()

    def _on_step(self):
        if self.num_timesteps >= self.next_eval:
            self.next_eval += self.cfg["eval_freq_steps"]
            vn = self.model.get_vec_normalize_env()
            m = validate(self.model, self.make_env_, self.cfg, self.seed, self.cfg["n_val_episodes"], vn)
            key = (m["val_success_rate"], -m["val_tracking_error"])
            is_best = key > (self.best[0], -self.best[1])
            if is_best:
                self.best = (m["val_success_rate"], m["val_tracking_error"])
                self.model.save(self.out / "best")
                vn.save(str(self.out / "best_vecnormalize.pkl"))
            tr = np.mean([e["r"] for e in self.model.ep_info_buffer]) if len(self.model.ep_info_buffer) else np.nan
            self.w.writerow(dict(env_steps=self.num_timesteps, train_return=tr, is_best=int(is_best), **m))
            self.f.flush()
        return True

    def _on_training_end(self):
        self.f.close()


def train_seed(cfg, seed):
    make_env = load_factory(cfg["env_factory"])
    out = HERE / cfg["out_dir"] / f"seed_{seed}"
    torch.set_num_threads(1)
    out.mkdir(parents=True, exist_ok=True)
    yaml.safe_dump({**cfg, "seed": seed}, open(out / "config.yaml", "w"))

    def thunk(i):
        return lambda: Monitor(make_env("train", seed * 1000 + i, cfg))
    VecCls = SubprocVecEnv if cfg["n_envs"] > 1 else DummyVecEnv
    venv = VecCls([thunk(i) for i in range(cfg["n_envs"])])
    venv = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=10.0, gamma=cfg["gamma"])
    lr = cfg["learning_rate"]
    lr_fn = (lambda p: lr * p) if cfg["lr_schedule"] == "linear" else lr
    act = dict(elu=nn.ELU, relu=nn.ReLU, tanh=nn.Tanh)[cfg["activation"]]
    model = PPO("MlpPolicy", venv, seed=seed, learning_rate=lr_fn, n_steps=cfg["n_steps"],
                batch_size=cfg["batch_size"], n_epochs=cfg["n_epochs"], gamma=cfg["gamma"],
                gae_lambda=cfg["gae_lambda"], clip_range=cfg["clip_range"], ent_coef=cfg["ent_coef"],
                max_grad_norm=cfg["max_grad_norm"], target_kl=cfg["target_kl"],
                policy_kwargs=dict(net_arch=dict(pi=cfg["net_arch"], vf=cfg["net_arch"]), activation_fn=act,
                                   log_std_init=cfg["log_std_init"]),
                device=cfg["device"], verbose=1)
    model.learn(cfg["total_timesteps"], callback=ValCallback(make_env, cfg, seed, out))
    model.save(out / "last")
    venv.save(str(out / "last_vecnormalize.pkl"))
    venv.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(HERE / "train.yaml"))
    ap.add_argument("--total-timesteps", type=int, default=None, help="override, e.g. for a smoke test")
    ap.add_argument("--out-dir", default=None, help="override, e.g. runs_ablation")
    ap.add_argument("--seed", type=int, default=None)
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    if a.total_timesteps: cfg["total_timesteps"] = a.total_timesteps
    if a.out_dir: cfg["out_dir"] = a.out_dir
    for s in ([a.seed] if a.seed is not None else cfg["seeds"]):
        train_seed(cfg, s)


if __name__ == "__main__":
    main()
