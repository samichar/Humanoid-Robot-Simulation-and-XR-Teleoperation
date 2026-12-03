# Training and testing (Milestone 2)

Everything for final Tasks 1, 2 and 4 lives in this folder. Run every command from `training\` with the venv active. Paths in the yaml files are relative to this folder.

| File | Task | Purpose |
|---|---|---|
| `pipeline.yaml`, `prepare_dataset.py` | 1 | Runs `simulation/retarget.py` on each recording and versions the clips in `data/<version>/` with a manifest (raw-file hashes, config hash, git commit, IK quality). `--freeze` writes `data/splits.json` once, then refuses to overwrite it. |
| `learning_problem.md` | 1 | Formulation table for the report. Fill in the two TODOs. |
| `g1_imitation_env.py` | 1, 2, 4 | Gymnasium environment: the G1 tracks a reference clip while staying balanced. Defines the observation, action, reward, falls and perturbations. |
| `env_factory.py` | 2, 4 | `make_env(split, seed, cfg)`: builds the environment for a split. |
| `train.yaml`, `train.py` | 2 | PPO (Stable-Baselines3) over 3 seeds, validating every 500k steps and keeping the best checkpoint by validation success. |
| `plot_training.py` | 2 | Curves showing mean ± std across seeds, plus the best checkpoint per seed |
| `eval.yaml`, `evaluate.py` | 4 | 20 seeded trials per policy × condition on the frozen test split. Writes CSVs and logs of every failed trial. |

## 0. Install (once, from the repo root)

```bat
python -m pip install -r training\requirements-training.txt
```

## 1. Data: Task 1 (Persons A + C)

1. **Record the v2 clips.** Use the existing recorder, and set `--sequence` correctly: every current recording is labeled `neutral`, including `arm_wave_raise` and `leg_raise`. Record about 5–10 takes per motion: neutral, squat, arm raise, plus one more motion. Start every take with 2–3 s of standing still.
   ```bat
   cd xr_data
   python src\record.py --source openvr --sequence squat --duration 30 --operator SAM --out data/raw/squat_01.npz
   ```
2. **List the recordings** in `pipeline.yaml` under `recordings:`, then process them:
   ```bat
   cd ..\training
   python prepare_dataset.py
   ```
   Check the summary printed at the end and `data\v2\manifest.json`. Look for failed recordings, large `ik_error_mm`, or many `joint_limit_hits`. Watch every clip once:
   ```bat
   cd ..\simulation
   python retarget.py --recording ..\xr_data\data\raw\squat_01.npz --view
   ```
   Known issues: `neutral_20` and `neutral_21` retarget badly, and `foottest_01` has no pelvis tracker.
3. **Fill in `splits:`** in `pipeline.yaml`. Rules: every motion type in train, val and test_nominal; no take in two splits; `stand` in train only. Then freeze:
   ```bat
   python prepare_dataset.py --freeze
   ```
   Commit `data/splits.json`, `data/v2/manifest.json` and `pipeline.yaml`. To change the data later, bump `dataset_version` instead of editing the frozen splits.
4. Fill in the two TODOs in `learning_problem.md` and commit it **before** training.

## 2. Training: Task 2 (Person B)

1. **Smoke test** (a few minutes, checks that everything runs):
   ```bat
   python train.py --seed 0 --total-timesteps 100000 --out-dir runs_smoke
   ```
   `runs_smoke\seed_0\metrics.csv` should contain rows, and `best.zip` + `best_vecnormalize.pkl` should exist.
2. **Real runs** (set `n_envs` in `train.yaml` to about your CPU core count first):
   ```bat
   python train.py --seed 0
   python train.py --seed 1
   python train.py --seed 2
   ```
   Seeds can run on different teammates' laptops at the same time. Copy each `runs\seed_<k>\` folder back into one machine afterwards. Speed is about 1,300 environment steps/s per core; time per seed has not been measured.
3. **Watch progress:** in `runs\seed_<k>\metrics.csv`, `val_success_rate` should go up and `val_fall_rate` should go down. If success stays at 0 after a few million steps, tune the reward and record the change for the report.
4. **Plots:**
   ```bat
   python plot_training.py
   ```
   Writes `plots\training_curves.png` and `runs\summary.json`.

A model **must** be loaded together with its `*_vecnormalize.pkl` file. `evaluate.py` does this for you.

## 3. Testing: Task 4 (Person D)

1. Set up the conditions in `eval.yaml`: nominal plus at least 2 perturbations (gaps, pushes, delay and noise are already set up). `zero` is the no-policy baseline, i.e. the reference sent straight to the motors. **Comparing it with PPO is your matched comparison.**
2. Smoke test, available immediately with only the baseline:
   ```bat
   python evaluate.py --policies zero --trials 3
   ```
3. Full run, after training:
   ```bat
   python evaluate.py
   ```
   This writes:
   - `results\eval_trials.csv` (every trial)
   - `results\eval_summary.csv` (mean ± 95% CI per policy × condition; with 3 seeds this also gives uncertainty across seeds)
   - `results\failures\*.npz` (per-step logs of failed trials)
4. **Failure analysis:** pick 3 files from `results\failures\`. Plot `pelvis_z` vs `z_ref` and `qpos[:, 7:]` vs `q_ref` over `t` to show when and why each trial failed.
5. Optional second ablation: train with `randomize: false` and `--out-dir runs_norand`, add those runs to `eval.yaml`, and compare.

## Task 3 (Person A): not in this folder

The live loop (SteamVR → causal filter → per-frame IK → policy → simulation) and the safety state machine (HOLD on stale or invalid poses and latency, FALLEN → reset, E-STOP) still need to be built. Reuse:

- `retarget.ik_step` for per-frame IK
- the env's `step()` logic for applying `q_cmd + 0.25·a` to the servos
- `load_policy()` in `evaluate.py` for loading the model with its normalization

The training environment already simulates hold-last-pose during tracking gaps, so HOLD should behave the same way.
