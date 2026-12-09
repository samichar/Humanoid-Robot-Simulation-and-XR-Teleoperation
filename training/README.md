# Training and testing

| File | Task | Purpose |
|---|---|---|
| `pipeline.yaml`, `prepare_dataset.py` | 1 | Runs `simulation/retarget.py` on each recording and versions the clips in `data/<version>/` with a manifest (raw-file hashes, config hash, git commit, IK quality). `--freeze` writes `data/splits.json` once, then refuses to overwrite it. |
| `learning_problem.md` | 1 | Formulation table for the report. |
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

**What we found while building it**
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

## 0. Install (once, from the repo root)

```bat
python -m pip install -r training\requirements-training.txt
```
