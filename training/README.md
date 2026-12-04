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
| `balance_controller.py` | 2 (alternative) | Model-based balance controller, no training. Same interface as the policy. See "No-training path" below. |
| `play.py` | 3, 4, video | Watch a clip in the viewer with physics, with or without a trained policy, optionally under a test condition |
| `eval.yaml`, `evaluate.py` | 4 | 20 seeded trials per policy × condition on the frozen test split. Writes CSVs and logs of every failed trial. |

## No-training path: model-based balance controller

`balance_controller.py` keeps the robot balanced without a neural network. It plugs into the same slot as the policy, so `evaluate.py`, `play.py`, the perturbations and the metrics all work unchanged.

**How it works.** For every reference frame it solves a small kinematic problem: the pelvis floats, each foot on the floor stays pinned flat at its reference pose, and the leg joints (plus a little waist) are adjusted so the center of mass (CoM) sits over the **center of the foot**. On the G1 that center is 35 mm *ahead* of the ankle, because the foot extends 50 mm behind the ankle and 120 mm in front of it. Those per-frame corrections are added to the retargeted joint targets (the same `q_ref + correction` the policy would output), limited to ±0.25 rad. Arms still follow the operator. When the reference lifts a foot, the CoM target moves over the other foot, starting 0.6 s early.

**What we found while building it (useful for the report):**
- The retargeted reference falls even when it looks balanced. Standing, the CoM is only about 5 cm from the G1's heel edge, and a slight waist lean during `arm_wave_raise` tips it backward at 8 s. Speed-limiting the reference did not help. Fixing where the CoM sits did.
- Reactive CoM / uprightness feedback (`use_com=True`, `use_ori=True`) was tried and did **not** improve on feedforward alone: it oscillated or was too slow. It is kept as an ablation, off by default.
- `leg_raise` is physically infeasible after retargeting (feet tilted up to 42°, hip limits hit). Every method fails on it, which makes it a good failure case.

**Results on `arm_wave_raise`** (10 random 10 s windows per condition, during development; your final numbers come from `evaluate.py` on the frozen test split):

| Condition | Reference only: fail rate | Balance controller: fail rate |
|---|---|---|
| Nominal | 70 % | 10 % |
| Tracking gaps (300 ms) | 70 % | 10 % |
| Input delay (100 ms) | 70 % | 10 % |
| Input noise (0.02 rad) | 90 % | 40 % |
| Pushes (0.2 m/s) | 80 % | 30 % |

Standing (`neutral_final`) does not fail under any of these conditions. The tradeoff is tracking error: about 20 mm keypoint error vs about 6 mm, because the controller deliberately changes the leg pose to stay balanced. Pushes of 0.5 m/s knock over every configuration.

**Use it:**
```bat
python play.py --clip arm_wave_raise --policy balance        :: watch it (compare with --policy zero)
python play.py --clip arm_wave_raise --policy balance --condition pushes
python evaluate.py --policies zero balance balance_com_fb    :: Task 4 tables: baseline vs controller vs ablation
```
Options are passed as `balance:key=value,...`, e.g. `balance:use_ff=False,use_com=True`. All options are listed at the top of `balance_controller.py`.

If you also try PPO, report it honestly (the steps, the curves, and why it was stopped), and add `ppo_seed0: runs/seed_0/best` in `eval.yaml` to compare all three. Because Task 2 is defined as policy *training*, confirm with the instructor that the controller is acceptable in its place.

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
   Seeds can run on different teammates' laptops at the same time. Copy each `runs\seed_<k>\` folder back into one machine afterwards. Measured here: about 365 training steps/s per core, including PPO updates. That suggests roughly 2 hours per 20M-step seed on 8 cores; it is an estimate. If that's too slow, lower `total_timesteps` and say so in the report.
3. **Watch progress:** in `runs\seed_<k>\metrics.csv`, `val_success_rate` should go up and `val_fall_rate` should go down. If success stays at 0 after a few million steps, tune the reward and record the change for the report.
4. **Plots:**
   ```bat
   python plot_training.py
   ```
   Writes `plots\training_curves.png` and `runs\summary.json` (use `--runs-dir runs_smoke` for the smoke test).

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
