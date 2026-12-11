import pytest

from utils.risk_engine import (
    RISK_WEIGHTS,
    assess_injury_risk,
    knee_alignment_signed_deviation,
)

# A neutral, upright standing pose in pixel coordinates (y grows downward).
UPRIGHT = {
    "LEFT_SHOULDER": (180, 100),
    "RIGHT_SHOULDER": (220, 100),
    "LEFT_HIP": (185, 250),
    "RIGHT_HIP": (215, 250),
    "LEFT_KNEE": (185, 350),
    "RIGHT_KNEE": (215, 350),
    "LEFT_ANKLE": (185, 450),
    "RIGHT_ANKLE": (215, 450),
}
STRAIGHT_KNEES = {"LEFT_KNEE_ANGLE": 175.0, "RIGHT_KNEE_ANGLE": 176.0}
LEVEL_HIPS = {"LEFT_HIP_ANGLE": 170.0, "RIGHT_HIP_ANGLE": 171.0}


def test_upright_pose_is_safe():
    result = assess_injury_risk(UPRIGHT, STRAIGHT_KNEES, LEVEL_HIPS)
    assert result["score"] == 0
    assert result["status"] == "Safe"
    assert result["factors"] == []
    assert result["flagged_joints"] == set()


def test_deep_knee_flexion_flagged():
    result = assess_injury_risk(UPRIGHT, {"LEFT_KNEE_ANGLE": 80.0, "RIGHT_KNEE_ANGLE": 85.0}, LEVEL_HIPS)
    assert result["score"] == RISK_WEIGHTS["knee_flexion"]
    assert {"LEFT_KNEE", "RIGHT_KNEE"} <= result["flagged_joints"]


def test_knee_asymmetry_flagged():
    result = assess_injury_risk(UPRIGHT, {"LEFT_KNEE_ANGLE": 170.0, "RIGHT_KNEE_ANGLE": 150.0}, LEVEL_HIPS)
    assert result["score"] == RISK_WEIGHTS["knee_asymmetry"]


def test_hip_asymmetry_flagged():
    result = assess_injury_risk(UPRIGHT, STRAIGHT_KNEES, {"LEFT_HIP_ANGLE": 170.0, "RIGHT_HIP_ANGLE": 140.0})
    assert result["score"] == RISK_WEIGHTS["hip_asymmetry"]


def test_forward_lean_flagged_with_correct_label():
    leaning = dict(UPRIGHT, LEFT_SHOULDER=(300, 160), RIGHT_SHOULDER=(340, 160))
    result = assess_injury_risk(leaning, STRAIGHT_KNEES, LEVEL_HIPS)
    assert result["score"] == RISK_WEIGHTS["forward_lean"]
    assert result["factors"] == [{"message": "Excessive forward trunk lean detected"}]


def test_collapsed_torso_does_not_create_false_lean():
    """Regression (SG-1): coincident shoulder and hip midpoints used to add 25 risk points."""
    collapsed = dict(UPRIGHT, LEFT_SHOULDER=(185, 250), RIGHT_SHOULDER=(215, 250))
    result = assess_injury_risk(collapsed, STRAIGHT_KNEES, LEVEL_HIPS)
    assert result["score"] == 0


def test_knee_valgus_flagged():
    valgus = dict(UPRIGHT, LEFT_KNEE=(215, 350))  # knee drifts 30 px sideways over a 200 px leg
    result = assess_injury_risk(valgus, STRAIGHT_KNEES, LEVEL_HIPS)
    assert result["score"] == RISK_WEIGHTS["instability"]
    assert "LEFT_KNEE" in result["flagged_joints"]


def test_missing_landmarks_and_angles_are_skipped():
    result = assess_injury_risk({}, {"LEFT_KNEE_ANGLE": None}, {})
    assert result["score"] == 0
    partial = {"LEFT_HIP": (185, 250), "LEFT_KNEE": None, "LEFT_ANKLE": (185, 450)}
    assert assess_injury_risk(partial, {}, {})["score"] == 0


def test_all_factors_capped_and_high_risk():
    bad = dict(UPRIGHT, LEFT_SHOULDER=(300, 160), RIGHT_SHOULDER=(340, 160), LEFT_KNEE=(215, 350))
    result = assess_injury_risk(
        bad,
        {"LEFT_KNEE_ANGLE": 60.0, "RIGHT_KNEE_ANGLE": 100.0},
        {"LEFT_HIP_ANGLE": 170.0, "RIGHT_HIP_ANGLE": 130.0},
    )
    assert result["score"] == min(sum(RISK_WEIGHTS.values()), 100)
    assert result["status"] == "High Risk"


@pytest.mark.parametrize("score,status", [(30, "Safe"), (31, "Warning"), (60, "Warning"), (61, "High Risk")])
def test_status_buckets(score, status, monkeypatch):
    import utils.risk_engine as engine

    monkeypatch.setitem(engine.RISK_WEIGHTS, "knee_flexion", score)
    result = engine.assess_injury_risk(UPRIGHT, {"LEFT_KNEE_ANGLE": 10.0}, {})
    assert result["status"] == status


def test_knee_alignment_sign_and_degenerate_cases():
    assert knee_alignment_signed_deviation((0, 0), (10, 50), (0, 100)) > 0
    assert knee_alignment_signed_deviation((0, 0), (-10, 50), (0, 100)) < 0
    assert knee_alignment_signed_deviation((0, 0), (0, 50), (0, 100)) == 0
    assert knee_alignment_signed_deviation((0, 100), (5, 100), (10, 100)) == 0.0
