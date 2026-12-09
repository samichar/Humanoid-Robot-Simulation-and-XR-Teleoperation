# Humanoid Robot Simulation and Extended Reality (XR) Teleoperation

ELEG 4870V/5870V Introduction to Robotics, University of Arkansas (Cognitive Robotics Lab).

## Team

Samantha Jackson, Mary-Claire Ridgeway, Katelynn Adair, Lillian Morris

## System Overview

```
Quest 3 + controllers + 3 Vive trackers
        │  SteamVR / OpenVR (pyopenvr)
        ▼
xr_data/   record.py ──► data/raw/<id>.npz + .json      (raw, never modified)
           process.py ─► data/processed/<id>_50hz.npz   (resampled, filtered)
           plot_quality.py ─► plots/                    (quality diagnostics)
        │
        ▼
common/frames.py   SteamVR (Y-up, xyzw) ──► MuJoCo (Z-up, wxyz)
        │
        ▼
simulation/
   replay.py    calibrate, resample to 50 Hz, show tracked targets around the G1
   retarget.py  whole-body IK: targets ──► 29 G1 joint angles
        │
        ▼
training/
   prepare_dataset.py   retarget all takes ──► versioned dataset + frozen splits
   train.py             PPO policy: joint corrections that keep the G1 balanced
   balance_controller.py  model-based balance corrections (no training)
   evaluate.py          20 seeded trials per controller and condition
        │
        ▼
MuJoCo 3.15 + Unitree G1 (MuJoCo Menagerie)
        ▲
teleop/live.py   live SteamVR input (or a recording) ──► same pipeline at 50 Hz, with a safety layer
```

## Repository layout

| Folder                          | Contents                                                       | README                                       |
| ------------------------------- | -------------------------------------------------------------- | -------------------------------------------- |
| `simulation/`                   | MuJoCo environment, smoke tests, replay, retargeting           | [simulation/README.md](simulation/README.md) |
| `training/`                     | Dataset preparation, PPO training, balance controller, evaluation (Milestone 2) | [training/README.md](training/README.md) |
| `teleop/`                       | Live XR teleoperation with safety layer, log analysis (Milestone 2) | [teleop/README.md](teleop/README.md) |
| `xr_data/`                      | XR capture, processing, quality plots, recorded dataset        | [xr_data/README.md](xr_data/README.md)       |
| `tools/`                        | Mock XR data generator with ground truth                       | [tools/README.md](tools/README.md)           |
| `common/`                       | Shared frame and quaternion conversions                        | [common/README.md](common/README.md)         |
| `data/mock/`                    | Generated mock session (from `tools/mock_xr.py`)               | [tools/README.md](tools/README.md)           |
| `third_party/mujoco_menagerie/` | Unitree G1 model (git submodule, pinned)                       | [simulation/README.md](simulation/README.md) |
| `results/`                      | Script outputs (smoke tests, replay, retargeting); git-ignored |                                              |

## Setup (Windows)

Full details and troubleshooting are in [simulation/README.md](simulation/README.md#setup).

Prerequisites:

- Git for Windows
- **64-bit Python 3.13** from python.org
- For real hardware: SteamVR, the Quest 3 connected through Steam Link or Quest Link, and the Vive trackers paired

```bat
cd C:\dev
git clone https://github.com/samichar/Humanoid-Robot-Simulation-and-XR-Teleoperation.git
cd Humanoid-Robot-Simulation-and-XR-Teleoperation
git submodule update --init
py -3.13 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt -r xr_data\requirements.txt -r training\requirements-training.txt
```

Clone outside OneDrive or any other synced folder. Create the venv once; **activate it in every new terminal** (`.venv\Scripts\activate`). The prompt should show `(.venv)`.


### XR Hardware Setup

#### First time set up:

1. Through Steam, download Steam VR on the designated computer,

2. On the Meta Quest 3, download Steam Link through the Meta Quest Store.
   1. Once downloaded, open Steam Link on the Meta Quest and follow the given directions to connect the headset to the computer running Steam VR.
      1. Ensure the computer and the headset are connected to the same WiFi network.
   2. In the Steam Link app on the Meta Quest 3, if given the option, select the VR headset icon rather than the controller icon when connecting the meta quest to the computer. The headset icon launches the SteamVR connection, while the controller icon is for standard 2D Remote Play.

3. Download Vive Hub on the same designated computer.

4. Turn all trackers on by holding the power button, and plug in the tracker USB to the computer.

5. On Vive Hub, access settings, go to VIVE Ultimate Tracker, and under setup click "Pair New".
   1. Follow directions to connect each tracker.

6. Once all trackers are connected, under setup complete the tracker setup with the "Start Setup" option.

7. Ensure that the steam link application on the computer shows all devices connected (headset, hand controllers, and all three vive trackers)
   1. If there is trouble connecting the trackers to Steam Link, there is an option to calibrate the trackers on the Steam Link application via the Meta Quest.
      1. Accurate calibration is not important at this stage. This just helps with linking the hardware.

8. So long as the steam link shows all devices connected you are ready to continue on the computer to record movements.

#### In later recording sessions, the set up is as follows:

1. Turn on the Meta Quest 3 and all three VIVE Ultimate Trackers.

2. Connect the Vive USB to the designated computer.

3. Open VIVE Hub on the computer, and continue to Settings.
   1. If the trackers do not appear, click the "Pair New" option, and connect the trackers like before.
   2. You do not need to recalibrate through "Start Setup" again unless the tracker calibration seems poor, or the setup/location of the recording has changed.

4. Open SteamVR through Steam on the designated computer, and ensure the computer and headset are on the same WiFi network.

5. Open the Steam Link application on the Quest 3 and connect to the designated computer.
   1. When connecting to the computer, select the VR headset icon rather than the controller icon. The headset icon launches the SteamVR connection; the controller icon is for standard 2D Remote Play.

6. Verify that the headset, both controllers, and all three trackers are connected and tracking on SteamVR.

7. Confirm that each tracker is still assigned to the correct body location before recording.

#### Troubleshooting Hardware:

- If there is trouble connecting the Vive trackers to SteamVR, and you do not see the trackers on the SteamVR display on the designated computer, you can calibrate the trackers through the Steam Link to gain connection.
  - To do this, go to Steam Link in the Meta Quest 3.
    - On the bottom toolbar, find and click a button labeled "Vive Space Calibrator"
    - Follow directions to calibrate the trackers.
    - At the end of the calibration process there will be a pop-up screen showing icons representing all of the trackers. If the trackers are connected correctly, their icons will move if the trackers are moved.
  - Accurate/successful calibration is not needed for a successful recording. In this case, using the Steam Link calibration is only useful in connecting the trackers to the SteamVR application.

- If there is trouble connecting the headset to the computer via Steam Link (if the setup only allows connection through the controller icon and not the headset icon) check the network connection.
  - The Meta Quest and Computer must be connected to the same WiFi network.
    - The University network is not recommended, as it may not allow the two devices to connect. In the recordings for this project we used our personal cellular hotspots.

- If the Steam Link environment is slow and/or lagging, check the network quality.
  - In the runs completed for this project, there were issues when using the robotics lab network. For this reason, we opted to use our personal cellular hotspots.



## Quick start

```bat
cd simulation
python smoke_tests.py
python view.py
python ..\tools\mock_xr.py
python replay.py --view
python retarget.py --view
python retarget.py --recording ..\xr_data\data\raw\arm_wave_raise.npz --view
```

- `smoke_tests.py` verifies the simulator and should end with `ALL PASSED`.
- `view.py` shows the G1 standing.
- `mock_xr.py` generates mock XR data with known ground truth.
- `replay.py --view` shows the tracked targets around the robot.
- `retarget.py --view` makes the robot follow the mock motion.
- The last command does the same with a real recording.

## Full pipeline: record → process → retarget

Records real motion and plays it on the G1. Data flows Task 2 (hardware) → Task 3 (data) → Task 1 (simulation).

Pick one recording ID and use it in every command. Here it is `arm_raise_01`.

**1. Record (from `xr_data\`)**

Before starting: SteamVR running, Quest 3 connected, all three trackers green.

```bat
cd xr_data
python src\list_devices.py
python src\record.py --source openvr --sequence arm_raise --duration 30 --operator SAM --out data/raw/arm_raise_01.npz
python src\process.py data/raw/arm_raise_01.npz data/processed/arm_raise_01_50hz.npz --rate 50
python src\plot_quality.py data/raw/arm_raise_01.npz --outdir plots
```

- `list_devices.py` confirms all six devices are visible.
- Start every recording with 2–3 s of standing still in the neutral pose.
- `process.py` resamples and filters the recording.
- `plot_quality.py` writes the quality plots; check them before moving on.

**2. Retarget onto the robot (from `simulation\`)**

```bat
cd ..\simulation
python replay.py --recording ..\xr_data\data\raw\arm_raise_01.npz --view
python retarget.py --recording ..\xr_data\data\raw\arm_raise_01.npz --view
```

- `replay.py` is optional: it shows the tracked targets as dots.
- `retarget.py` makes the robot follow the motion.

| Step | Script | Output |
|---|---|---|
| Device check | `xr_data/src/list_devices.py` | Device list with serials |
| Record | `xr_data/src/record.py` | `xr_data/data/raw/<id>.npz` + `.json` |
| Process | `xr_data/src/process.py` | `xr_data/data/processed/<id>_50hz.npz` |
| Quality check | `xr_data/src/plot_quality.py` | `xr_data/plots/<id>_*.png`, `<id>_quality.json` |
| Replay (optional) | `simulation/replay.py` | `results/replay_report.json` |
| Retarget | `simulation/retarget.py` | `results/retarget_<id>.npz` + `.json` |

Retargeting reads the **raw** file because it does its own 50 Hz resampling and filtering. The processed file is for quality checks and the dataset submission.

## Milestone 2: training, evaluation and live teleoperation

The final milestone adds `training/` and `teleop/`. Each folder's README has the full commands; the main ones are below.

**Dataset, training and evaluation (from `training\`)**

```bat
cd training
type data\splits.json
python train.py
python plot_training.py
python evaluate.py
python play.py --clip squat_04 --policy balance
```

- The v2 dataset (22 takes) and its splits are already frozen in `data/`; do not rebuild them for normal use. `prepare_dataset.py` built them from the recordings listed in `pipeline.yaml`.
- `train.py` trains the PPO policy for seeds 0, 1 and 2 (`--seed N` runs one seed); `plot_training.py` plots the curves across seeds.
- `evaluate.py` runs 20 seeded trials per controller and test condition and writes `results/eval_summary.csv`.
- `play.py` shows a take in the viewer with physics, with no correction (`--policy zero`), the balance controller (`--policy balance`), or a trained policy (`--policy runs/seed_0/best`).

**Live teleoperation (from `teleop\`)**

```bat
cd ..\teleop
python live.py --source file --recording ..\xr_data\data\raw\both_arms_01.npz
python live.py --source openvr --pin-feet
python analyze_log.py
```

- `--source file` streams a recording through the live pipeline; `--source openvr` uses the headset and trackers (Windows with SteamVR).
- In the viewer: stand in the neutral pose and press **C** to calibrate, **E** for emergency stop, **R** to clear it.
- `analyze_log.py` summarizes a run's latency and safety-state changes.

On macOS, use `mjpython` instead of `python` for any command that opens the viewer. Live control needs Windows with SteamVR.

## Citations and licenses

| Component                                                                                        | Use                                      | License                         |
| ------------------------------------------------------------------------------------------------ | ---------------------------------------- | ------------------------------- |
| [MuJoCo](https://github.com/google-deepmind/mujoco) 3.15.0                                       | Physics simulator                        | Apache-2.0                      |
| [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) `unitree_g1` @ `f054586` | G1 robot model                           | BSD-3-Clause (Unitree Robotics) |
| [pyopenvr](https://github.com/cmbruns/pyopenvr) / SteamVR                                        | XR pose access                           | BSD-3-Clause                    |
| NumPy, SciPy, pandas, Matplotlib                                                                 | Numerics, rotations, filtering, plotting | BSD / PSF-compatible            |
| [Gymnasium](https://github.com/Farama-Foundation/Gymnasium)                                      | Training environment interface           | MIT                             |
| [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3)                                 | PPO implementation                       | MIT                             |
| [PyTorch](https://github.com/pytorch/pytorch)                                                    | Neural networks                          | BSD-3-Clause                    |
