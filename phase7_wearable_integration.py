"""
PHASE 7: Smart Wearable Integration
=======================================
Goal: Receive live sensor data from an ESP32-C3 wearable band over
Bluetooth Low Energy (BLE), fuse it with the Phase 6 posture risk
score, and display a single real-time "SmartGuard Safety Index".

Now supports BOTH a live webcam and an uploaded video file -- you'll
be asked to choose when you run this file. (The wearable data source
-- simulated or real BLE -- is independent of this choice; it keeps
streaming on its own background thread either way.)

HARDWARE THIS EXPECTS
------------------------
    ESP32-C3 Super Mini  -- runs a BLE GATT server (firmware not
                             included here -- see the data format
                             note below for what it needs to send)
    MPU6050              -- accelerometer + gyroscope
    MAX30102             -- heart rate sensor

EXPECTED BLE DATA FORMAT (build your ESP32 firmware to match this)
------------------------------------------------------------------
This script expects one GATT characteristic that sends BLE
*notifications* of 28 bytes each, packed as:

    6 little-endian floats : ax, ay, az, gx, gy, gz
    1 little-endian int32  : heart_rate (BPM)

In Python's `struct` module that's format string "<6fi". On the
ESP32/Arduino side you'd build a matching byte buffer (28 bytes, same
field order) and call something like characteristic.notify(buffer, 28)
once per sensor reading.

NO HARDWARE YET? USE SIMULATION MODE
----------------------------------------
Set SIMULATION_MODE = True (the default below) and this script
generates believable fake sensor data instead of connecting over BLE
-- so you can test the fusion logic, thresholds, and on-screen display
right now, and simply flip the flag once your band is built and
flashed with matching firmware.

Run this file directly:
    python src/phase7_wearable_integration.py
Controls: SPACE = pause/resume | LEFT/RIGHT arrows = seek 5s | Q = quit

Dependencies: if you turn SIMULATION_MODE off, you'll also need:
    pip install bleak
"""

import asyncio
import json
import os
import random
import struct
import threading
import time
from datetime import datetime

import cv2
import mediapipe as mp

from utils.landmark_utils import BASE_LANDMARKS, extract_landmarks, landmarks_norm_to_px
from utils.risk_engine import assess_injury_risk
from utils.sensor_fusion import SensorFusionEngine
from utils.phase_runner import run_phase_pipeline
from phase4_angle_calculation import compute_angles

mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

# ---------------------------------------------------------------------
# Flip this to False once your ESP32-C3 band is built and flashed with
# firmware matching the data format described above.
# ---------------------------------------------------------------------
SIMULATION_MODE = True

# Replace with your actual ESP32 firmware's device name + GATT
# characteristic UUID once you define them -- these are placeholders.
ESP32_DEVICE_NAME = "SmartGuard-Band"
SENSOR_CHARACTERISTIC_UUID = "0000ffe1-0000-1000-8000-00805f9b34fb"

LOG_FILE_PATH = os.path.join("data", "phase7_sensor_log.jsonl")


class WearableDataStore:
    """
    Thread-safe holder for the most recent wearable reading. BLE
    notifications (or simulated readings) arrive on a background
    thread; the main OpenCV loop reads from here once per frame. The
    lock stops the two threads from reading/writing at the exact same
    instant and corrupting the value.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._latest = None

    def update(self, reading):
        with self._lock:
            self._latest = reading

    def get_latest(self):
        with self._lock:
            return self._latest


def parse_sensor_packet(raw_bytes):
    """Unpacks a 28-byte BLE notification, matching the "<6fi" format above."""
    ax, ay, az, gx, gy, gz, heart_rate = struct.unpack("<6fi", raw_bytes)
    return {
        "accel": (ax, ay, az),
        "gyro": (gx, gy, gz),
        "heart_rate": heart_rate,
        "timestamp": time.time(),
    }


def generate_simulated_reading():
    """
    Produces a plausible fake sensor reading for testing without real
    hardware: gentle running-style acceleration/rotation noise around
    a 1g gravity baseline, plus a heart rate in a realistic training range.
    """
    accel = (
        random.uniform(-3, 3),
        random.uniform(-3, 3),
        9.8 + random.uniform(-2, 2),  # gravity baseline (~9.8 m/s^2) + noise
    )
    gyro = (
        random.uniform(-60, 60),
        random.uniform(-60, 60),
        random.uniform(-60, 60),
    )
    heart_rate = random.randint(95, 150)
    return {
        "accel": accel,
        "gyro": gyro,
        "heart_rate": heart_rate,
        "timestamp": time.time(),
    }


async def ble_listener_async(store):
    """
    Connects to the ESP32-C3 over BLE and forwards every notification
    into the shared WearableDataStore. Requires `pip install bleak`.
    """
    from bleak import BleakClient, BleakScanner  # imported here so
    # SIMULATION_MODE users never need `bleak` installed at all.

    print(f"Scanning for BLE device named '{ESP32_DEVICE_NAME}'...")
    device = await BleakScanner.find_device_by_name(ESP32_DEVICE_NAME, timeout=15.0)

    if device is None:
        print(
            f"Could not find a device named '{ESP32_DEVICE_NAME}'. "
            "Check that the band is powered on and advertising, or set "
            "SIMULATION_MODE = True at the top of this file to test "
            "without hardware."
        )
        return

    async with BleakClient(device) as client:
        print(f"Connected to {ESP32_DEVICE_NAME}.")

        def handle_notification(_, raw_bytes):
            try:
                reading = parse_sensor_packet(raw_bytes)
                store.update(reading)
            except struct.error:
                print("Received a malformed sensor packet -- skipping.")

        await client.start_notify(SENSOR_CHARACTERISTIC_UUID, handle_notification)

        # Stay alive for as long as the program runs; notifications
        # keep arriving via the callback above without blocking this loop.
        while True:
            await asyncio.sleep(1)


def ble_listener_thread(store):
    """Runs the async BLE listener inside its own event loop, on its own thread."""
    asyncio.run(ble_listener_async(store))


def simulation_thread(store):
    """Pushes a new simulated reading into the store roughly 10 times a second."""
    while True:
        store.update(generate_simulated_reading())
        time.sleep(0.1)


def log_reading(fused_result):
    """
    Appends one fused reading to a JSON Lines file (one JSON object
    per line) -- simple and append-friendly, and easy to load later
    for analysis or to train a future ML model, per the requirement
    to "log all data for future model training."
    """
    os.makedirs(os.path.dirname(LOG_FILE_PATH), exist_ok=True)
    record = {**fused_result, "logged_at": datetime.now().isoformat()}
    with open(LOG_FILE_PATH, "a") as f:
        f.write(json.dumps(record) + "\n")


def draw_safety_panel(frame, fused_result):
    h, w = frame.shape[:2]
    panel_width, panel_height = 340, 190
    x0, y0 = w - panel_width - 10, 10

    overlay = frame.copy()
    cv2.rectangle(overlay, (x0, y0), (x0 + panel_width, y0 + panel_height), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    status_colors = {"Safe": (0, 200, 0), "Warning": (0, 165, 255), "High Risk": (0, 0, 255)}
    color = status_colors.get(fused_result["status"], (255, 255, 255))

    lines = [
        (f"Heart Rate: {fused_result['heart_rate']} BPM", (255, 255, 255)),
        (f"Impact Level: {fused_result['impact_level']}", (255, 255, 255)),
        (f"Motion Stability: {fused_result['motion_stability']}", (255, 255, 255)),
        (f"Fatigue: {'Yes' if fused_result['fatigue_detected'] else 'No'}", (255, 255, 255)),
        (f"Safety Index: {fused_result['safety_index']}/100", (255, 255, 255)),
        (f"Status: {fused_result['status']}", color),
    ]

    for i, (text, text_color) in enumerate(lines):
        cv2.putText(frame, text, (x0 + 10, y0 + 30 + i * 27),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, text_color, 2)


def run_wearable_integration():
    store = WearableDataStore()

    # Start the wearable data source (real BLE or simulated) on a
    # background thread so it never blocks the camera/pose loop below.
    # This thread is independent of which input source (camera/video)
    # gets chosen inside run_phase_pipeline() -- the band keeps
    # streaming either way.
    if SIMULATION_MODE:
        print(
            "SIMULATION_MODE is ON -- generating fake sensor data. "
            "Set SIMULATION_MODE = False once your ESP32-C3 band is ready."
        )
        thread = threading.Thread(target=simulation_thread, args=(store,), daemon=True)
    else:
        thread = threading.Thread(target=ble_listener_thread, args=(store,), daemon=True)
    thread.start()

    fusion_engine = SensorFusionEngine()

    with mp_pose.Pose(
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
        model_complexity=1,
    ) as pose:

        frame_count = 0

        def process_frame(frame, frame_width, frame_height):
            nonlocal frame_count

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = pose.process(rgb_frame)

            cv_risk_score = 0  # default if no person is detected this frame

            if results.pose_landmarks:
                mp_drawing.draw_landmarks(
                    frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS,
                    landmark_drawing_spec=mp_drawing_styles.get_default_pose_landmarks_style(),
                )

                landmarks_norm = extract_landmarks(results.pose_landmarks.landmark, BASE_LANDMARKS)
                landmarks_px = landmarks_norm_to_px(landmarks_norm, frame_width, frame_height)

                all_angles = compute_angles(landmarks_px)
                knee_angles = {k: v for k, v in all_angles.items() if "KNEE" in k}
                hip_angles = {k: v for k, v in all_angles.items() if "HIP" in k}

                risk_result = assess_injury_risk(landmarks_px, knee_angles, hip_angles)
                cv_risk_score = risk_result["score"]

                for name, point_px in landmarks_px.items():
                    if point_px is None:
                        continue
                    color = (0, 0, 255) if name in risk_result["flagged_joints"] else (0, 255, 0)
                    cv2.circle(frame, point_px, 8, color, -1)
            else:
                cv2.putText(
                    frame, "No person detected", (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2,
                )

            wearable_reading = store.get_latest()
            metrics = {}

            if wearable_reading is not None:
                fused_result = fusion_engine.fuse(wearable_reading, cv_risk_score)
                draw_safety_panel(frame, fused_result)

                frame_count += 1
                if frame_count % 30 == 0:
                    print(
                        f"HR: {fused_result['heart_rate']} BPM | "
                        f"Impact: {fused_result['impact_level']} | "
                        f"Stability: {fused_result['motion_stability']} | "
                        f"Safety Index: {fused_result['safety_index']} ({fused_result['status']})"
                    )
                    log_reading(fused_result)

                # Feeds utils/session_analytics.py for the end-of-session report.
                metrics = {"safety_index": fused_result["safety_index"], "status": fused_result["status"]}
            else:
                cv2.putText(
                    frame, "Waiting for wearable data...", (20, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2,
                )

            return frame, metrics

        run_phase_pipeline("SmartGuard AI - Wearable Integration", process_frame)


if __name__ == "__main__":
    run_wearable_integration()
