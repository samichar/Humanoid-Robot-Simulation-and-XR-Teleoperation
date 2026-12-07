# Live XR teleoperation (Milestone 2, Task 3)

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

Tested here by replaying your recordings: every row above triggered and recovered as expected; standing and arm motions run without falls; `squat_04` held five squats and fell on the sixth; the loop holds 50 Hz with about 14 ms median end-to-end latency. **Not tested:** the SteamVR connection itself and the controller e-stop button, because there is no headset here.

## Test plan for the team

**Anyone, any computer (about 20 min)**
1. `python live.py --source file --recording ..\xr_data\data\raw\both_arms_01.npz`: watch the robot follow the recording, then press **E** (it freezes), **R** (it recovers), and **P** (it gets pushed).
2. Run the fault-injection command above and then `python analyze_log.py`. That figure and printout are your Task 3 safety evidence.
3. Replay one recording per motion (standing, both arms, a squat) and keep the logs. That covers "recorded input" for standing plus 3 motions.

**Person A, on the Windows PC with the headset (about 30 min)**
1. Start SteamVR and confirm all 6 devices are green (`python ..\xr_data\src\list_devices.py`).
2. `python live.py --source openvr`. Stand still with your arms down, looking forward, until the terminal prints `CALIBRATE -> ACTIVE`.
3. Check directions: raise your right hand and the robot's right hand should rise; step forward and the robot should face and move forward. If a hand or direction is mirrored, stop and send the log; don't change code by guessing.
4. Move slowly at first: arm raises, a torso turn, half squats.
5. Test the safety layer live, and **film it for the video**: cover the pelvis tracker with your hand (expect HOLD, then recovery), press **E** then **R**, press the controller menu button (expect ESTOP; if nothing happens, use **E** and note it), press **P** (expect a fall and reset).
6. Record one or more live sequences for the report with `--save-raw live_<motion>_01 --sequence-label <motion>`, then run `python analyze_log.py` for the latency numbers.

## For the report (Task 3)

- **Interface:** the XR data are a reference motion, converted to joint targets by IK. Rates: SteamVR polled at 50 Hz, policy/controller at 50 Hz, physics at 500 Hz.
- **Transforms:** `common/frames.py` and the calibration (yaw, origin, scale, per-segment neutral offsets).
- **Filtering:** causal 5 Hz low-pass live vs zero-phase 4 Hz offline, and the lag the causal filter adds.
- **Interpolation:** hold-last-valid during short gaps, and the 0.5 s blend out of HOLD.
- **Thresholds and evidence:** the safety thresholds (from `_summary.json`), the state-change list, and the timeline figure from `analyze_log.py`.
- **Latency:** p50/p95/max end-to-end from `analyze_log.py`. It measures from when a pose is read to when the command reaches the simulator; it does not include headset tracking latency inside SteamVR.
