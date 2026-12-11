import struct

import pytest

from utils.coaching_engine import analyze_posture
from utils.sensor_fusion import SensorFusionEngine
from utils.wearable_protocol import PACKET_SIZE, MalformedPacketError, parse_sensor_packet, validate_reading

# ---------------------------------------------------------------- coaching


def messages(feedback):
    return [item["message"] for item in feedback]


def test_straight_leg_and_upright_torso_get_cues():
    pose = {
        "LEFT_SHOULDER": (200, 100),
        "LEFT_HIP": (200, 250),
        "LEFT_KNEE": (200, 350),
        "RIGHT_SHOULDER": (240, 100),
        "RIGHT_HIP": (240, 250),
    }
    cues = messages(analyze_posture(pose))
    assert "Raise your knee higher." in cues
    assert "Lean slightly forward." in cues


def test_good_sprint_pose_has_no_knee_or_lean_cue():
    pose = {
        "LEFT_SHOULDER": (260, 100),
        "RIGHT_SHOULDER": (300, 100),
        "LEFT_HIP": (200, 250),
        "RIGHT_HIP": (240, 250),
        "LEFT_KNEE": (300, 260),  # thigh lifted forward
    }
    cues = messages(analyze_posture(pose))
    assert "Raise your knee higher." not in cues
    assert "Lean slightly forward." not in cues


def test_straight_arm_gets_arm_drive_cue():
    pose = {"LEFT_SHOULDER": (200, 100), "LEFT_ELBOW": (200, 160), "LEFT_WRIST": (200, 220)}
    assert "Increase arm drive." in messages(analyze_posture(pose))


def test_degenerate_landmarks_do_not_crash():
    pose = {"LEFT_SHOULDER": (200, 100), "LEFT_ELBOW": (200, 100), "LEFT_WRIST": (200, 100)}
    assert analyze_posture(pose) == []
    assert analyze_posture({}) == []


# ---------------------------------------------------------------- wearable packets


def pack(ax=0.0, ay=0.0, az=9.8, gx=0.0, gy=0.0, gz=0.0, hr=120):
    return struct.pack("<6fi", ax, ay, az, gx, gy, gz, hr)


def test_parse_valid_packet():
    reading = parse_sensor_packet(pack(1.0, 2.0, 9.8, 10.0, 20.0, 30.0, 130), timestamp=5.0)
    assert reading["accel"] == pytest.approx((1.0, 2.0, 9.8))
    assert reading["gyro"] == pytest.approx((10.0, 20.0, 30.0))
    assert reading["heart_rate"] == 130
    assert reading["timestamp"] == 5.0
    assert PACKET_SIZE == 28


@pytest.mark.parametrize(
    "raw",
    [
        b"",
        b"\x00" * 27,
        b"\x00" * 29,
        pack(hr=0),
        pack(hr=400),
        pack(ax=float("nan")),
        pack(ax=500.0),
        pack(gx=5000.0),
    ],
)
def test_malformed_packets_rejected(raw):
    with pytest.raises(MalformedPacketError):
        parse_sensor_packet(raw)


def test_partial_reading_rejected():
    with pytest.raises(MalformedPacketError):
        validate_reading({"accel": (0, 0, 9.8), "heart_rate": 100})


# ---------------------------------------------------------------- fusion


def reading(t, hr=120, accel=(0.0, 0.0, 9.8), gyro=(0.0, 0.0, 0.0)):
    return {"accel": accel, "gyro": gyro, "heart_rate": hr, "timestamp": t}


def test_calm_reading_is_safe():
    result = SensorFusionEngine().fuse(reading(0), cv_risk_score=0)
    assert result["safety_index"] == 0
    assert result["status"] == "Safe"


def test_impact_and_unstable_motion_raise_index():
    engine = SensorFusionEngine()
    result = engine.fuse(reading(0, accel=(20.0, 20.0, 9.8), gyro=(250.0, 150.0, 0.0)), cv_risk_score=0)
    assert result["impact_level"] == "High"
    assert result["motion_stability"] == "Poor"
    assert result["safety_index"] == round(0.45 * 50)


def test_cv_score_weighting_and_clamping():
    assert SensorFusionEngine().fuse(reading(0), cv_risk_score=100)["safety_index"] == 55
    assert SensorFusionEngine().fuse(reading(0), cv_risk_score=999)["safety_index"] == 55
    assert SensorFusionEngine().fuse(reading(0), cv_risk_score=-5)["safety_index"] == 0


def test_fatigue_detected_when_hr_rises_without_more_motion():
    engine = SensorFusionEngine(history_seconds=60)
    engine.fuse(reading(0, hr=110), cv_risk_score=0)
    result = engine.fuse(reading(30, hr=140), cv_risk_score=0)
    assert result["fatigue_detected"] is True


def test_old_readings_leave_the_fatigue_window():
    engine = SensorFusionEngine(history_seconds=60)
    engine.fuse(reading(0, hr=100), cv_risk_score=0)
    result = engine.fuse(reading(120, hr=140), cv_risk_score=0)
    assert result["fatigue_detected"] is False  # the t=0 reading is older than the window


def test_fusion_rejects_incomplete_reading():
    with pytest.raises(MalformedPacketError):
        SensorFusionEngine().fuse({"accel": (0, 0, 9.8), "heart_rate": 100}, cv_risk_score=10)
