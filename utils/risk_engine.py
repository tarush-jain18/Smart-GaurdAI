"""
utils/risk_engine.py
=======================
Turns the knee/hip angles from Phase 4 plus a couple of new lower-body
alignment checks into a single 0-100 "SmartGuard Risk Score" and a
list of plain-language risk factors.

HOW THE SCORE WORKS
----------------------
Each risk factor that fires adds a fixed number of points (see
RISK_WEIGHTS below). The total is capped at 100, then bucketed:

    0-30   -> Safe
    31-60  -> Warning
    61-100 -> High Risk

IMPORTANT HONESTY NOTE FOR YOUR APPLICATION
----------------------------------------------
These weights and thresholds are a transparent, explainable starting
heuristic -- NOT a clinically validated injury-prediction model. There
is no universal "this exact knee angle causes this exact injury"
formula in sports medicine; real risk depends on the individual
athlete, fatigue state, training history, and more. Frame this in
your application as an explainable rules-based prototype you plan to
calibrate against real footage and (eventually) real injury outcomes
-- that's a stronger, more credible pitch than implying it's already
medically proven.
"""

from .geometry_utils import calculate_angle, get_midpoint, vertical_reference_point

# --- Tunable thresholds (calibrate against real recordings) ---
KNEE_FLEXION_RISK_ANGLE = 90        # degrees; BELOW this = deep knee flexion,
                                      # which adds joint-stress risk
KNEE_ASYMMETRY_THRESHOLD = 15        # degrees difference, left vs right knee
HIP_ASYMMETRY_THRESHOLD = 15         # degrees difference, left vs right hip
FORWARD_LEAN_RISK_ANGLE = 35         # degrees from vertical; ABOVE this = too
                                      # much forward lean (the opposite extreme
                                      # from Phase 5's "too upright" check)
KNEE_ALIGNMENT_RISK_RATIO = 0.12     # sideways knee drift from the hip-ankle
                                      # line, as a fraction of leg length

RISK_WEIGHTS = {
    "knee_flexion": 20,
    "knee_asymmetry": 15,
    "hip_asymmetry": 15,
    "forward_lean": 25,
    "instability": 20,
}


def knee_alignment_signed_deviation(hip, knee, ankle):
    """
    A simple 2D stand-in for "knee valgus" / lower-body instability:
    how far does the knee drift sideways from the straight line
    between the hip and ankle, instead of tracking directly over the
    foot -- and in WHICH direction?

    We find where the knee WOULD be if hip and ankle were perfectly
    aligned, at the same height (y) as the actual knee -- by linearly
    interpolating along the hip-ankle line -- then measure the signed
    sideways gap between that ideal point and the real knee position.

    Returns a signed ratio (sideways deviation / leg length): positive
    means the knee sits to the right of the hip-ankle line, negative
    means it sits to the left. Phase 8 uses the SIGN to decide which
    way a correction arrow should point; Phase 6 (below) only cares
    about the magnitude.
    """
    if ankle[1] == hip[1]:
        return 0.0  # hip and ankle at same height -- avoid divide-by-zero

    t = (knee[1] - hip[1]) / (ankle[1] - hip[1])
    expected_knee_x = hip[0] + t * (ankle[0] - hip[0])

    signed_deviation = knee[0] - expected_knee_x
    leg_length = ((ankle[0] - hip[0]) ** 2 + (ankle[1] - hip[1]) ** 2) ** 0.5

    if leg_length == 0:
        return 0.0

    return signed_deviation / leg_length


def _knee_alignment_deviation(hip, knee, ankle):
    """Magnitude-only version of the function above, used for risk scoring."""
    return abs(knee_alignment_signed_deviation(hip, knee, ankle))


def assess_injury_risk(landmarks_px, knee_angles, hip_angles):
    """
    Parameters
    ----------
    landmarks_px : dict of landmark_name -> (x_px, y_px) or None
    knee_angles : dict with "LEFT_KNEE_ANGLE" / "RIGHT_KNEE_ANGLE" -> float or None
    hip_angles : dict with "LEFT_HIP_ANGLE" / "RIGHT_HIP_ANGLE" -> float or None

    Returns
    -------
    dict: {
        "score": int (0-100),
        "status": "Safe" | "Warning" | "High Risk",
        "factors": [{"message": str}, ...],
        "flagged_joints": set of landmark names to highlight in red,
    }
    """
    raw_score = 0
    factors = []
    flagged_joints = set()

    left_knee = knee_angles.get("LEFT_KNEE_ANGLE")
    right_knee = knee_angles.get("RIGHT_KNEE_ANGLE")
    left_hip = hip_angles.get("LEFT_HIP_ANGLE")
    right_hip = hip_angles.get("RIGHT_HIP_ANGLE")

    # --- Excessive knee flexion ---
    knee_flexion_flagged = False
    for side, angle in (("LEFT", left_knee), ("RIGHT", right_knee)):
        if angle is not None and angle < KNEE_FLEXION_RISK_ANGLE:
            knee_flexion_flagged = True
            flagged_joints.add(f"{side}_KNEE")
    if knee_flexion_flagged:
        raw_score += RISK_WEIGHTS["knee_flexion"]
        factors.append({"message": "High knee injury risk detected"})

    # --- Knee asymmetry ---
    if left_knee is not None and right_knee is not None:
        if abs(left_knee - right_knee) > KNEE_ASYMMETRY_THRESHOLD:
            raw_score += RISK_WEIGHTS["knee_asymmetry"]
            factors.append({"message": "Uneven knee angles detected"})
            flagged_joints.update({"LEFT_KNEE", "RIGHT_KNEE"})

    # --- Hip asymmetry ---
    if left_hip is not None and right_hip is not None:
        if abs(left_hip - right_hip) > HIP_ASYMMETRY_THRESHOLD:
            raw_score += RISK_WEIGHTS["hip_asymmetry"]
            factors.append({"message": "Uneven hip position detected"})
            flagged_joints.update({"LEFT_HIP", "RIGHT_HIP"})

    # --- Excessive forward lean ---
    left_shoulder = landmarks_px.get("LEFT_SHOULDER")
    right_shoulder = landmarks_px.get("RIGHT_SHOULDER")
    left_hip_pt = landmarks_px.get("LEFT_HIP")
    right_hip_pt = landmarks_px.get("RIGHT_HIP")
    if left_shoulder and right_shoulder and left_hip_pt and right_hip_pt:
        shoulder_mid = get_midpoint(left_shoulder, right_shoulder)
        hip_mid = get_midpoint(left_hip_pt, right_hip_pt)
        vertical_point = vertical_reference_point(hip_mid)
        torso_angle = calculate_angle(vertical_point, hip_mid, shoulder_mid)

        if torso_angle is not None and torso_angle > FORWARD_LEAN_RISK_ANGLE:
            raw_score += RISK_WEIGHTS["forward_lean"]
            factors.append({"message": "Excessive forward trunk lean detected"})

    # --- Unstable lower-body posture (knee alignment) ---
    instability_flagged = False
    for side in ("LEFT", "RIGHT"):
        hip_pt = landmarks_px.get(f"{side}_HIP")
        knee_pt = landmarks_px.get(f"{side}_KNEE")
        ankle_pt = landmarks_px.get(f"{side}_ANKLE")
        if hip_pt and knee_pt and ankle_pt:
            deviation_ratio = _knee_alignment_deviation(hip_pt, knee_pt, ankle_pt)
            if deviation_ratio > KNEE_ALIGNMENT_RISK_RATIO:
                instability_flagged = True
                flagged_joints.add(f"{side}_KNEE")
    if instability_flagged:
        raw_score += RISK_WEIGHTS["instability"]
        factors.append({"message": "Unstable lower-body posture"})

    score = min(raw_score, 100)

    if score <= 30:
        status = "Safe"
    elif score <= 60:
        status = "Warning"
    else:
        status = "High Risk"

    return {
        "score": score,
        "status": status,
        "factors": factors,
        "flagged_joints": flagged_joints,
    }
