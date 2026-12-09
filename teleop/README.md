# Live XR teleoperation

The operator moves with the headset, controllers and trackers, and the G1 in MuJoCo follows in real time, with physics on, the balance controller running, and a safety layer. The same script also replays recordings through the identical pipeline, which covers the "recorded and live input" requirement, and it can save a live session as a normal recording.

| File | Purpose |
|---|---|
| `live.py` | The live loop: poses → calibration → filter → IK → balance → safety → MuJoCo |
| `sources.py` | Input sources: `openvr` (SteamVR), `file` (replay a recording, with fault injection), `mock` (synthetic) |
| `analyze_log.py` | Turns a run's log into latency numbers, a list of state changes and a timeline figure for the report |
| `logs/` | Written by each run: `live_<time>.csv` (every tick), `_events.jsonl` (state changes), `_summary.json` |

## Pipeline (every 20 ms, 50 Hz)

```
SteamVR poses (devices.py) -> input checks -> SteamVR->MuJoCo axes (common/frames.py)
  -> calibration (neutral pose, first 1.5 s; same math as replay.calibrate) -> causal low-pass, 5 Hz
  -> whole-body IK (retarget.ik_step) -> hand reach limit
  -> balance correction (balance_controller, one frame at a time)
  -> joint limits + 10 rad/s target-speed limit -> MuJoCo position servos, 10 x 2 ms steps
```

The offline pipeline smooths with a zero-phase filter, which uses future samples. Live has no future samples, so it uses a causal filter, which adds about 30 ms of lag. The balance controller cannot look ahead live, so use double-support motions (arms, squats); leg raises are not planned for.

## Safety layer

| State | Entered when | Robot does |
|---|---|---|
| CALIBRATE | start, or key C | stands; operator holds a neutral pose for 1.5 s |
| ACTIVE | calibrated and input healthy | follows the operator |
| HOLD | any device has had no valid pose for >100 ms, a position jumps >0.25 m in one tick, or pose age >150 ms | reference frozen at the last good pose, robot keeps balancing; after 0.5 s of good input it eases back over 0.5 s |
| FALLEN | pelvis <0.40 m, tilt >60°, or a non-foot body touches the floor | pauses 1 s, resets to standing → HOLD |
| ESTOP | key **E** in the viewer, or the controller menu (B/Y) button (live) | command frozen; stays until key **R** |

Keys (click the viewer window first): **E** e-stop, **R** clear e-stop, **C** recalibrate, **P** push the robot (for testing), **Q** quit. Thresholds are at the top of `live.py` and are written into every `_summary.json`.

## Commands

Run from `teleop/` with the venv active. **On a Mac use `mjpython` instead of `python`** whenever the viewer opens. Live (`--source openvr`) works only on the Windows PC with SteamVR.

```bat
:: 1. Replay a recording through the live pipeline (no headset needed, any computer)
python live.py --source file --recording ..\xr_data\data\raw\both_arms_01.npz

:: 2. Live with the headset (Windows + SteamVR running, all 6 devices green)
python live.py --source openvr

:: 3. Live, and save the session as a normal recording (retarget / replay / add to the dataset)
python live.py --source openvr --save-raw live_arms_01 --sequence-label both_arms --operator SAM
python ..\simulation\retarget.py --recording ..\xr_data\data\raw\live_arms_01.npz --view

:: 4. After any run: numbers + timeline figure for the report
python analyze_log.py
```

Useful flags: `--headless` (no viewer), `--duration 30` (stop after 30 s), `--loop` (repeat a recording), `--no-balance` (send the IK pose straight to the servos, for comparison), `--max-correction 0.25` (smaller balance range).

## Fault injection (testing the safety layer without the headset)

```bat
python live.py --source file --recording ..\xr_data\data\raw\both_arms_01.npz --duration 26 ^
  --inject dropout:tracker_1:5:1.0 --inject freeze:8:0.6 --inject delay:11:1.0:0.3 ^
  --inject jump:ctrl_right:14:0.5 --inject estop:17:19 --inject push:22:1.5
```

| Injection | Simulates | Expected |
|---|---|---|
| `dropout:<device>:<start>:<len>` | tracking loss on one device | HOLD ("pelvis lost"), then back to ACTIVE |
| `freeze:<start>:<len>` | stream stops updating | HOLD ("input latency") |
| `delay:<start>:<len>:<delay>` | late poses | HOLD ("input latency 300 ms") |
| `jump:<device>:<start>:<offset_m>` | one-tick position glitch | HOLD ("jumped 0.50 m") |
| `estop:<start>[:<clear>]` | e-stop press (and clear) | ESTOP, then HOLD |
| `push:<start>:<m/s>` | shove the robot | FALLEN, then reset |

Device names come from `xr_data/configs/devices.json`: `hmd`, `ctrl_left`, `ctrl_right`, `tracker_1` (pelvis), `tracker_2` (right foot), `tracker_3` (left foot).
