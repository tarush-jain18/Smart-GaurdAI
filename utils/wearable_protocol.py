"""
utils/wearable_protocol.py
=============================
Parsing and validation of ESP32 BLE sensor packets. Kept free of BLE and
OpenCV imports so it can be unit-tested without hardware.

Packet: 28 bytes, little-endian, struct format "<6fi"
    ax, ay, az   accelerometer (m/s^2)
    gx, gy, gz   gyroscope (deg/s)
    heart_rate   BPM (int32)
"""

import math
import struct
import time

PACKET_FORMAT = "<6fi"
PACKET_SIZE = struct.calcsize(PACKET_FORMAT)  # 28

# Readings outside these ranges are treated as sensor faults, not data.
HEART_RATE_RANGE = (25, 250)  # BPM
MAX_ABS_ACCEL = 16 * 9.81  # MPU6050 maximum range is +/-16 g
MAX_ABS_GYRO = 2000.0  # MPU6050 maximum range is +/-2000 deg/s


class MalformedPacketError(ValueError):
    """Raised for packets of the wrong size or with physically impossible values."""


def parse_sensor_packet(raw_bytes, timestamp=None):
    if len(raw_bytes) != PACKET_SIZE:
        raise MalformedPacketError(f"Expected {PACKET_SIZE} bytes, got {len(raw_bytes)}")

    ax, ay, az, gx, gy, gz, heart_rate = struct.unpack(PACKET_FORMAT, bytes(raw_bytes))
    reading = {
        "accel": (ax, ay, az),
        "gyro": (gx, gy, gz),
        "heart_rate": heart_rate,
        "timestamp": time.time() if timestamp is None else timestamp,
    }
    validate_reading(reading)
    return reading


def validate_reading(reading):
    """Raise MalformedPacketError if a reading is incomplete or out of range."""
    for key in ("accel", "gyro", "heart_rate"):
        if key not in reading or reading[key] is None:
            raise MalformedPacketError(f"Reading is missing '{key}'")

    accel, gyro, heart_rate = reading["accel"], reading["gyro"], reading["heart_rate"]
    if len(accel) != 3 or len(gyro) != 3:
        raise MalformedPacketError("accel and gyro must have 3 axes")
    if not all(math.isfinite(v) for v in (*accel, *gyro)):
        raise MalformedPacketError("Non-finite accelerometer or gyroscope value")
    if any(abs(v) > MAX_ABS_ACCEL for v in accel):
        raise MalformedPacketError("Accelerometer value outside sensor range")
    if any(abs(v) > MAX_ABS_GYRO for v in gyro):
        raise MalformedPacketError("Gyroscope value outside sensor range")
    low, high = HEART_RATE_RANGE
    if not low <= heart_rate <= high:
        raise MalformedPacketError(f"Heart rate {heart_rate} outside {low}-{high} BPM")
