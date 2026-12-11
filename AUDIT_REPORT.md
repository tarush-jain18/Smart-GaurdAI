# Audit Report — Smart-GaurdAI

Audit date: 2026-12-11 · Commit audited: `e258091`

**Verified (executed)** = reproduced by running the code. **Verified** = confirmed by reading the code. **Potential** = not reproduced.

## 1. Project overview

This is a real-time posture-coaching and injury-risk prototype, built as eight incremental "phase" scripts. It uses OpenCV and MediaPipe Pose to get landmarks, computes knee and hip angles, applies rule-based coaching and risk scoring, can fuse data from an optional ESP32 BLE wearable (accelerometer, gyroscope, heart rate) into a "Safety Index", and draws visual feedback.

## 2. Existing architecture

```
phase*.py  ─► utils/phase_runner.py (video loop, I/O) ─► utils/video_source.py (webcam / file)
              utils/landmark_utils.py   (MediaPipe → dict of landmarks, visibility filter)
              utils/geometry_utils.py   (pure: angles, midpoints)          ◄─ business logic
              utils/coaching_engine.py  (pure: rules → cues)               ◄─ business logic
              utils/risk_engine.py      (pure: rules → 0–100 score)        ◄─ business logic
              utils/sensor_fusion.py    (pure: wearable + CV → index)      ◄─ business logic
              utils/visual_feedback.py  (OpenCV drawing)
```

## 3. Current strengths

- **Computer vision is already separated from business logic.** Geometry, coaching, risk and fusion are pure Python and NumPy with no OpenCV or MediaPipe imports, so they are directly unit-testable.
- The risk engine documents honestly that its thresholds are heuristics, not clinically validated.
- Missing landmarks are represented as `None` (via a visibility threshold) and mostly guarded against.
- The wearable has a simulation mode, and BLE packet parsing catches `struct.error`.

## 4. Critical bugs

| ID | Priority | Status | Finding |
|---|---|---|---|
| SG-1 | **P1** | Verified (executed) | **Degenerate geometry returns a plausible angle.** `calculate_angle` with coincident points (for example a missing or collapsed landmark) returns **90.0°** instead of signalling "undefined". In `assess_injury_risk`, if the shoulder and hip midpoints coincide, the torso angle is 90°, so "forward lean" fires and adds 25 risk points from bad input. |
| SG-2 | P1 | Verified (executed) | **The epsilon biases every angle.** Adding `1e-6` to the magnitude product means a straight line measures 179.92° instead of 180° for unit-length vectors. The error shrinks with pixel distances but is incorrect by construction. |
| SG-3 | P1 | Verified | **Mislabelled risk factor.** The torso-lean-from-vertical check reports "Excessive hip flexion detected", which is a different quantity. |
| SG-4 | P1 | Verified (executed) | **The pinned dependency can't be installed on current Python.** `mediapipe==0.10.21` has no wheels for Python 3.13 (`pip` finds only 0.10.30+). It installs and provides `mp.solutions` on Python 3.11 and 3.12. The required Python version was not documented. |

## 5. Code quality issues

- The phase scripts' docstrings say `python src/phaseN.py`, but the files live in the repo root.
- Thresholds are module constants, which is good, but nothing validates their ordering (for example that the "Fair" gyro threshold is below the "Poor" one).
- `sensor_fusion.fuse` assumes the reading has `accel`, `gyro` and `heart_rate` keys and raises `KeyError` on a partial packet.

## 6. Testing gaps

There are no tests. The pure modules (geometry, risk, coaching, fusion) are ideal candidates and need no camera or MediaPipe.

## 7. Security concerns

None significant. The app is local and has no network services. Session reports are written to local JSON.

## 8. Performance and scalability

Real-time performance is dominated by MediaPipe inference. The Python logic per frame is negligible.

## 9. Reproducibility problems

- The Python version is undocumented (SG-4).
- The risk weights and thresholds have not been calibrated against any labelled footage. Nothing in the repository shows that the score correlates with injury. It must be presented as experimental and **not a medical diagnosis**.

## 10. Prioritized improvement plan

| Priority | Item |
|---|---|
| P1 | Make `calculate_angle` return `None` for degenerate input and remove the epsilon bias (SG-1, SG-2). Callers skip `None`. Fix the factor label (SG-3). Document the Python 3.11/3.12 requirement (SG-4). |
| P1 | Add a pytest suite for geometry (known angles, degenerate and invalid input), risk scoring (each factor, caps, status buckets, missing landmarks), coaching and fusion (thresholds, fatigue window, partial packets). |
| P2 | GitHub Actions on Python 3.12 (ruff + pytest; the pure modules need only NumPy). Add a medical disclaimer to the README. |
| P3 | Collect a small labelled clip set to calibrate the thresholds; record per-session metrics. |

## Status after fixes

SG-1 to SG-4 are fixed with regression tests (50 tests; geometry and coaching at 100% coverage, risk engine 99%). Wearable packets are now validated before fusion. Calibrating the risk thresholds against labelled footage is still open.
