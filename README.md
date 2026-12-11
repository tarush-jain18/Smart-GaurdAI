# SmartGuard AI — Real-Time Posture Coaching & Injury-Risk Detection

SmartGuard AI uses a webcam (or an uploaded video) to watch an athlete sprint, measures their knee and hip angles in real time, gives plain-language coaching cues, and flags injury risk. An optional ESP32 wearable band adds heart-rate and motion data to produce a single **SmartGuard Safety Index**.

The project is built in eight incremental phases, each a runnable script that adds one capability on top of the last.

> Looking for the newer version? See [SmartGaurd-V2](https://github.com/tarush-jain18/SmartGaurd-V2) — LSTM action recognition, cricket bowling and football header analyzers, and a full coaching report.

> **Not a medical device.** Risk scores come from hand-set biomechanical thresholds (see `utils/risk_engine.py`). They have not been validated against injury outcomes and must not be used as a diagnosis. Treat them as coaching prompts.

## Phases

| # | Script | What it adds |
|---|---|---|
| 1 | `phase1_camera_setup.py` | Live webcam feed with OpenCV |
| 2 | `phase2_pose_detection.py` | MediaPipe Pose — 33 body landmarks + skeleton |
| 3 | `phase3_landmark_extraction.py` | Coordinates of 8 key joints (shoulders, hips, knees, ankles) |
| 4 | `phase4_angle_calculation.py` | Left/right knee and hip angles via vector dot product |
| 5 | `phase5_coaching_feedback.py` | Real-time sprint coaching cues, no jargon |
| 6 | `phase6_injury_risk.py` | SmartGuard Risk Score 0–100 → Safe / Warning / High Risk, risky joints in red |
| 7 | `phase7_wearable_integration.py` | ESP32-C3 BLE wearable (MPU6050 + MAX30102) fused with the CV score → Safety Index |
| 8 | `phase8_visual_feedback.py` | Colour-coded custom skeleton and correction arrows |

From Phase 4 onward you're asked whether to use the **webcam** or pick a **video file** (`.mp4 .mov .avi .mkv`). Video controls: `SPACE` pause/resume · `←/→` seek 5 s · `Q` quit.

## Tech stack

Python · OpenCV · MediaPipe Pose · NumPy · Tkinter (file picker) · Bleak (BLE) · ESP32-C3 with MPU6050 and MAX30102

## Getting started

```bash
git clone https://github.com/tarush-jain18/Smart-GaurdAI.git
cd Smart-GaurdAI
python3.12 -m venv venv && source venv/bin/activate   # Python 3.9–3.12 (see below)
pip install -r requirements.txt

python phase6_injury_risk.py      # or any phase
```

On some Linux distros the file picker needs `sudo apt-get install python3-tk`; without it you'll be asked to type the path instead.

**Python version:** `mediapipe==0.10.21` is the last release with the `mp.solutions` API this project uses, and it has wheels only for Python 3.9–3.12. On Python 3.13 `pip` cannot install it.

## Running tests

```bash
pip install -r requirements-dev.txt     # only NumPy + pytest; no camera or MediaPipe needed
ruff check .
pytest --cov=utils
```

The 50 tests cover the pure logic: joint-angle geometry (known angles, invariance, degenerate input), each injury-risk factor and the status buckets, coaching cues, BLE packet parsing (bad sizes, impossible values) and sensor fusion (weights, clamping, fatigue window). GitHub Actions runs them on Python 3.11 and 3.12.

**Missing or bad data:** if two landmarks coincide or a coordinate isn't finite, `calculate_angle` returns `None` and every rule that needs that angle is skipped, so no risk is invented. Malformed or out-of-range wearable packets are rejected and logged.

## Wearable (Phase 7)

`SIMULATION_MODE = True` by default, so Phase 7 runs with realistic fake sensor data — no hardware needed. To use a real band, set it to `False` and flash an ESP32-C3 with a BLE GATT server that sends 28-byte notifications:

| Field | Type |
|---|---|
| `ax, ay, az, gx, gy, gz` | 6 × little-endian float32 (MPU6050) |
| `heart_rate` | little-endian int32 (MAX30102) |

(`struct` format `"<6fi"`.) Readings are logged to `data/phase7_sensor_log.jsonl`.

## Project structure

```
├── phase1_…phase8_*.py         # runnable phases
├── input_source_selector.py    # webcam vs video file prompt
├── utils/
│   ├── geometry_utils.py       # joint-angle math
│   ├── landmark_utils.py
│   ├── coaching_engine.py      # coaching rules and thresholds
│   ├── risk_engine.py          # injury-risk scoring
│   ├── sensor_fusion.py        # CV + wearable → Safety Index
│   ├── visual_feedback.py
│   ├── session_analytics.py, report_generator.py
│   └── phase_runner.py, video_source.py
└── data/phase7_sensor_log.jsonl
```

## Authors

- [Tarush Jain](https://github.com/tarush-jain18)
- [Tanishka Singh](https://github.com/Tanscode24)

## License

[MIT](LICENSE)
