"""
utils/sensor_fusion.py
=========================
Combines wearable sensor data (accelerometer, gyroscope, heart rate)
from the ESP32-C3 band with the Computer-Vision-based posture risk
score from Phase 6 into one unified "SmartGuard Safety Index".

EXPECTED SENSOR READING FORMAT
----------------------------------
This module expects each wearable reading as a dict:
    {
        "accel": (ax, ay, az),   # m/s^2, from the MPU6050
        "gyro":  (gx, gy, gz),   # deg/s, from the MPU6050
        "heart_rate": int,        # BPM, from the MAX30102
        "timestamp": float,       # seconds, e.g. time.time()
    }
How that dict gets built from raw BLE bytes lives in
phase7_wearable_integration.py -- this module only works with already-
parsed readings, so the fusion logic can be tested and tuned without
any real hardware connected (see SIMULATION_MODE in that file).
"""

import math
import time
from collections import deque

from .wearable_protocol import validate_reading

# --- Tunable thresholds (calibrate against real recordings) ---
IMPACT_ACCEL_THRESHOLD = 25.0        # m/s^2 magnitude; above this = sudden impact
ABNORMAL_ACCEL_THRESHOLD = 15.0      # m/s^2 magnitude; above this (but below
                                       # impact) = abnormal/jerky movement
HIGH_HEART_RATE_THRESHOLD = 175      # BPM; above this = high cardiovascular
                                       # stress (rough zone for young athletes --
                                       # tune to the individual athlete's max HR)
GYRO_POOR_STABILITY_THRESHOLD = 250  # deg/s magnitude; above this = erratic
                                       # rotation (e.g. a stumble or bad plant)
GYRO_FAIR_STABILITY_THRESHOLD = 120  # deg/s magnitude; above this = somewhat
                                       # unsteady, below POOR threshold
FATIGUE_WINDOW_SECONDS = 60           # how far back we look to judge fatigue trend
FATIGUE_HR_RISE_THRESHOLD = 15        # BPM; if heart rate has climbed at least
                                       # this much across the window while
                                       # motion intensity hasn't risen to
                                       # match, that suggests fatigue (working
                                       # harder for the same physical output)


def vector_magnitude(xyz):
    """
    Converts a 3-axis reading into a single magnitude value -- the
    length of the 3D vector -- using the same idea as a dot-product
    norm: sqrt(x^2 + y^2 + z^2). Works for both acceleration (m/s^2)
    and gyroscope (deg/s) readings.
    """
    x, y, z = xyz
    return math.sqrt(x ** 2 + y ** 2 + z ** 2)


class SensorFusionEngine:
    """
    Keeps a short rolling history of wearable readings so we can judge
    TRENDS (like fatigue) instead of just single-instant values, and
    fuses the latest reading with the current CV-based risk score.
    """

    def __init__(self, history_seconds=FATIGUE_WINDOW_SECONDS):
        self.history_seconds = history_seconds
        # Each item: (timestamp, heart_rate, motion_intensity)
        self.readings = deque()

    def _record(self, heart_rate, motion_intensity, timestamp=None):
        timestamp = timestamp if timestamp is not None else time.time()
        self.readings.append((timestamp, heart_rate, motion_intensity))

        # Drop anything older than our history window -- fatigue
        # detection only cares about the recent trend.
        cutoff = timestamp - self.history_seconds
        while self.readings and self.readings[0][0] < cutoff:
            self.readings.popleft()

    def _detect_fatigue(self):
        """
        Heuristic: if heart rate has risen noticeably over the recent
        window while motion intensity stayed flat or dropped, the
        athlete is working harder for the same (or less) physical
        output -- a classic, simple fatigue signal.
        """
        if len(self.readings) < 2:
            return False

        oldest_hr = self.readings[0][1]
        newest_hr = self.readings[-1][1]
        oldest_motion = self.readings[0][2]
        newest_motion = self.readings[-1][2]

        hr_rise = newest_hr - oldest_hr
        motion_change = newest_motion - oldest_motion

        return hr_rise > FATIGUE_HR_RISE_THRESHOLD and motion_change <= 0

    def _classify_impact(self, accel_xyz):
        magnitude = vector_magnitude(accel_xyz)
        if magnitude > IMPACT_ACCEL_THRESHOLD:
            return "High"
        elif magnitude > ABNORMAL_ACCEL_THRESHOLD:
            return "Abnormal"
        return "Low"

    def _classify_motion_stability(self, gyro_xyz):
        """
        Fast, erratic rotation (a stumble, an off-balance plant/cut)
        tends to spike gyroscope readings well above normal
        running/jogging rotation speeds.
        """
        magnitude = vector_magnitude(gyro_xyz)
        if magnitude > GYRO_POOR_STABILITY_THRESHOLD:
            return "Poor"
        elif magnitude > GYRO_FAIR_STABILITY_THRESHOLD:
            return "Fair"
        return "Good"

    def fuse(self, wearable_reading, cv_risk_score):
        """
        Combines the latest wearable reading with the Phase 6 CV-based
        posture risk score (0-100) into a single SmartGuard Safety
        Index (0-100, higher = more concerning).

        wearable_reading : dict with 'accel', 'gyro', 'heart_rate', 'timestamp'
        cv_risk_score : int, 0-100, from utils/risk_engine.py (Phase 6)
        """
        # Raises MalformedPacketError for incomplete or physically impossible
        # readings, so a faulty sensor cannot silently skew the index.
        validate_reading(wearable_reading)
        cv_risk_score = max(0, min(int(cv_risk_score), 100))

        accel = wearable_reading["accel"]
        gyro = wearable_reading["gyro"]
        heart_rate = wearable_reading["heart_rate"]

        impact_level = self._classify_impact(accel)
        motion_stability = self._classify_motion_stability(gyro)

        motion_intensity = vector_magnitude(accel)
        self._record(heart_rate, motion_intensity, wearable_reading.get("timestamp"))
        fatigue_detected = self._detect_fatigue()

        # --- Wearable-side contribution to the safety index ---
        wearable_score = 0
        if impact_level == "High":
            wearable_score += 30
        elif impact_level == "Abnormal":
            wearable_score += 15

        if motion_stability == "Poor":
            wearable_score += 20
        elif motion_stability == "Fair":
            wearable_score += 10

        if heart_rate > HIGH_HEART_RATE_THRESHOLD:
            wearable_score += 20

        if fatigue_detected:
            wearable_score += 15

        wearable_score = min(wearable_score, 100)

        # SmartGuard Safety Index: a weighted blend of the CV posture
        # risk (Phase 6) and the wearable-derived risk above. Posture
        # is weighted slightly higher since it's the more direct
        # signal of technique-related injury risk; the wearable side
        # adds what a camera alone can't see -- impact force,
        # heart-rate stress, and fatigue trend.
        safety_index = round(0.55 * cv_risk_score + 0.45 * wearable_score)
        safety_index = min(safety_index, 100)

        if safety_index <= 30:
            status = "Safe"
        elif safety_index <= 60:
            status = "Warning"
        else:
            status = "High Risk"

        return {
            "heart_rate": heart_rate,
            "impact_level": impact_level,
            "motion_stability": motion_stability,
            "fatigue_detected": fatigue_detected,
            "wearable_score": wearable_score,
            "cv_score": cv_risk_score,
            "safety_index": safety_index,
            "status": status,
        }
