# Learning problem (Milestone 2, Task 1)

Freeze this file together with `data/splits.json`, `train.yaml` and `eval.yaml` before the final training runs. The values below match `g1_imitation_env.py`. If you change one, change the other.

| Item | Definition |
|---|---|
| Task | Stand stably and imitate retargeted XR motions while staying balanced: one upper-body motion (arm raise/wave) and one lower-body motion (squat). TODO: list the final motion set once the v2 recordings exist. |
| Robot | Unitree G1, 29 actuated joints, MuJoCo Menagerie `unitree_g1` @ `f054586`, MuJoCo 3.15.0 |
| Rates | Policy and control at 50 Hz; physics at 500 Hz (0.002 s step, 10 substeps per control step) |
| Reference input | Retargeted joint trajectory from `simulation/retarget.py` (whole-body IK on head, hands, pelvis and feet targets), 50 Hz. The policy is commanded `q_cmd[k+1]`, the reference after input perturbations. |
| Observation (130) | Joint position − stand pose (29); joint velocity × 0.05 (29); pelvis angular velocity, local × 0.25 (3); gravity in pelvis frame (3); pelvis linear velocity, local × 0.5 (3); pelvis height (1); previous action (29); `q_cmd[k+1] − q` (29); reference pelvis height − height (1); reference gravity in pelvis frame (3). Normalized online with running mean/std (`VecNormalize`, statistics frozen at evaluation). |
| Action (29) | Residual: motor target = `q_cmd[k+1]` + 0.25 rad × a, with a ∈ [−1, 1]. Clipped to joint limits and tracked by position servos (kp = 500 N·m/rad, critically damped), with torque limits enforced per joint (25–139 N·m). Ablation option: `action_mode: absolute` (target = stand pose + 0.25 × a). |
| Reward | 0.45·exp(−2·Σ(q−q_ref)²) + 0.10·exp(−0.01·Σ(q̇−q̇_ref)²) + 0.25·exp(−40·Σ‖p_kp−p_kp_ref‖²) + 0.20·exp(−20·(z−z_ref)² − 2·θ²) − 0.005·Σ(a_k−a_{k−1})². Keypoints are feet, wrists and torso, in the pelvis frame. θ is the pelvis orientation error (rad). |
| Termination (fall) | Pelvis height < 0.40 m (stand height 0.79 m), pelvis tilt > 60°, or any non-foot body touching the floor |
| Termination (tracking failure) | Pelvis height error > 0.30 m |
| Truncation | End of the clip, or 500 steps (10 s) |
| Initialization | Random clip (weighted by length) and random start frame. The robot is placed exactly on the reference pose and velocity (reference state initialization). |
| Command limits | Joint-position limits from the model (actuator `ctrlrange`); joint-velocity clamp of 10 rad/s on the reference (in `retarget.py`); joint torque limits enforced by MuJoCo |
| Randomization (train only) | Floor friction × U(0.6, 1.2); pelvis and torso mass × U(0.9, 1.1); observation noise σ = 0.01; reference noise σ = 0.01 rad; pelvis velocity kick of 0.3 m/s every 4–8 s |
| Success | Episode reaches truncation with no fall or tracking failure, and joint RMS error < 0.15 rad |
| Quantitative target | TODO (set before training), e.g. ≥ 90 % success on nominal test, and better than the zero-policy baseline on every perturbed condition |
| Metrics | Success rate, fall rate, episode duration (s), keypoint tracking error (m), joint RMS error (rad), effort (relative squared torque, for comparing runs), action rate, gap steps, pushes, policy inference time (ms), command rate (Hz) |
| Splits | `data/splits.json`, written once by `prepare_dataset.py --freeze`; split by whole recording. Validation seeds = seed + 10000 + episode. Final test seeds 100–119 (`eval.yaml`). `test_perturbed` = the `test_nominal` clips under the perturbation conditions in `eval.yaml`. |
| Algorithm | PPO (Stable-Baselines3); all hyperparameters are in `train.yaml`; 3 seeds |
| Checkpoint rule | Highest validation success rate, ties broken by lowest validation tracking error. The test split is never used for selection. |
