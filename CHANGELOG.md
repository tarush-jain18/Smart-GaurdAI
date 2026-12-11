# Changelog

## Unreleased

### Fixed
- `calculate_angle` returned 90° for degenerate input (coincident landmarks), which could add a false 25-point "forward lean" risk. It now returns `None`, and the coaching and risk rules skip undefined angles.
- Removed the `+1e-6` epsilon that biased every angle (a straight line measured 179.92° instead of 180°).
- The torso-lean risk factor said "Excessive hip flexion detected"; it now says "Excessive forward trunk lean detected".
- Phase docstrings pointed to `python src/phaseN.py`; the scripts are in the repo root.

### Added
- `utils/wearable_protocol.py`: BLE packet parsing with size and range checks (heart rate 25–250 BPM, sensor limits). Malformed packets are skipped instead of skewing the Safety Index; `SensorFusionEngine.fuse` validates its input and clamps the CV score to 0–100.
- 50 pytest tests, ruff config, GitHub Actions (Python 3.11 and 3.12), documented Python 3.9–3.12 requirement, medical disclaimer.
