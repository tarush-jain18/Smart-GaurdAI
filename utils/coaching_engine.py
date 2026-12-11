"""
utils/coaching_engine.py
===========================
Converts raw joint angles into plain, athlete-friendly coaching
feedback -- no degrees, no biomechanical jargon, just short
instructions a young grassroots player can immediately understand
and act on.

A NOTE ON THE THRESHOLDS BELOW
---------------------------------
These angle thresholds (e.g. "110 degrees") are starting points, not
medically validated values. Real coaching thresholds vary by athlete
age, sport, and individual flexibility. Treat these as tunable
constants you should calibrate by testing against real sprint footage
-- watch what the numbers look like for genuinely good vs. poor form,
then adjust. This is exactly the kind of calibration step worth
mentioning in your competition application as a "next step," since it
shows you understand the difference between a working prototype and a
clinically validated tool.

A NOTE ON THE "KNEE LIFT" METRIC
-----------------------------------
We approximate knee lift using the HIP angle (shoulder-hip-knee),
not the knee joint angle itself. Here's why: "lifting your knee"
during a sprint stride is really about raising the THIGH toward the
torso (hip flexion) -- the hip angle captures that directly. The knee
joint's own angle (hip-knee-ankle) mostly reflects how folded the
lower leg is, which can stay similar whether the thigh is high or low.
We still display the feedback as "knee," since that's the cue an
athlete intuitively understands, even though the underlying math is
measured at the hip.
"""

from .geometry_utils import calculate_angle, get_midpoint, vertical_reference_point

# --- Tunable thresholds (see note above) ---
KNEE_LIFT_HIP_ANGLE_THRESHOLD = 160   # degrees; ABOVE this, the thigh is too
                                       # straight/low -> "raise knee higher"
TORSO_UPRIGHT_THRESHOLD = 12          # degrees from vertical; BELOW this,
                                       # the torso is too upright -> "lean forward"
ARM_DRIVE_ANGLE_THRESHOLD = 160       # degrees; ABOVE this, the elbow is too
                                       # straight (not driving) -> "increase arm drive"


def analyze_posture(landmarks_px):
    """
    Looks at the athlete's current pixel-coordinate landmarks and
    returns a list of feedback items, each one a dict:
        {
            "message": "Raise your knee higher.",   # plain language
            "joint": "LEFT_KNEE",                     # which joint to
                                                       # visually highlight,
                                                       # or None
            "angle": 168.3,                           # raw angle, for
                                                       # on-screen debug
                                                       # display only --
                                                       # never shown to
                                                       # the athlete
        }
    landmarks_px : dict of landmark_name -> (x_px, y_px) or None
    """
    feedback_items = []

    # ---- Knee lift (measured via hip angle -- see module docstring) ----
    for side in ("LEFT", "RIGHT"):
        shoulder = landmarks_px.get(f"{side}_SHOULDER")
        hip = landmarks_px.get(f"{side}_HIP")
        knee = landmarks_px.get(f"{side}_KNEE")

        if shoulder and hip and knee:
            hip_angle = calculate_angle(shoulder, hip, knee)
            if hip_angle is not None and hip_angle > KNEE_LIFT_HIP_ANGLE_THRESHOLD:
                feedback_items.append({
                    "message": "Raise your knee higher.",
                    "joint": f"{side}_KNEE",
                    "angle": hip_angle,
                })

    # ---- Torso lean ----
    left_shoulder = landmarks_px.get("LEFT_SHOULDER")
    right_shoulder = landmarks_px.get("RIGHT_SHOULDER")
    left_hip = landmarks_px.get("LEFT_HIP")
    right_hip = landmarks_px.get("RIGHT_HIP")

    if left_shoulder and right_shoulder and left_hip and right_hip:
        shoulder_mid = get_midpoint(left_shoulder, right_shoulder)
        hip_mid = get_midpoint(left_hip, right_hip)
        vertical_point = vertical_reference_point(hip_mid)

        # Angle between "straight up" and the hip->shoulder line.
        # Near 0 degrees = torso is bolt upright (no lean at all).
        torso_angle = calculate_angle(vertical_point, hip_mid, shoulder_mid)

        if torso_angle is not None and torso_angle < TORSO_UPRIGHT_THRESHOLD:
            feedback_items.append({
                "message": "Lean slightly forward.",
                "joint": None,  # whole-torso cue, not one specific joint
                "angle": torso_angle,
            })

    # ---- Arm drive ----
    for side in ("LEFT", "RIGHT"):
        shoulder = landmarks_px.get(f"{side}_SHOULDER")
        elbow = landmarks_px.get(f"{side}_ELBOW")
        wrist = landmarks_px.get(f"{side}_WRIST")

        if shoulder and elbow and wrist:
            elbow_angle = calculate_angle(shoulder, elbow, wrist)
            if elbow_angle is not None and elbow_angle > ARM_DRIVE_ANGLE_THRESHOLD:
                feedback_items.append({
                    "message": "Increase arm drive.",
                    "joint": f"{side}_ELBOW",
                    "angle": elbow_angle,
                })

    return feedback_items
