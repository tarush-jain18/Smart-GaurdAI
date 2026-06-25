"""
PHASE 8: Visual Feedback Interface
======================================
Goal: Combine Phase 5's coaching feedback and Phase 6's injury risk
factors into a richer visual layer:
    - a green/red color-coded skeleton (custom-drawn, not MediaPipe's
      default), so problem joints clearly stand out
    - correction arrows showing which direction to adjust
    - a side-by-side comparison against a reference "ideal posture"
      stick figure

Now supports BOTH a live webcam and an uploaded video file -- you'll
be asked to choose when you run this file.

Run this file directly:
    python src/phase8_visual_feedback.py
Controls: SPACE = pause/resume | LEFT/RIGHT arrows = seek 5s | Q = quit
"""

import cv2
import mediapipe as mp

from utils.landmark_utils import EXTENDED_LANDMARKS, extract_landmarks, landmarks_norm_to_px
from utils.coaching_engine import analyze_posture
from utils.risk_engine import assess_injury_risk
from utils.visual_feedback import (
    draw_colored_skeleton,
    determine_correction_arrows,
    draw_correction_arrow,
    combine_side_by_side,
)
from utils.phase_runner import run_phase_pipeline
from phase4_angle_calculation import compute_angles

mp_pose = mp.solutions.pose


def run_visual_feedback():
    with mp_pose.Pose(
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
        model_complexity=1,
    ) as pose:

        def process_frame(frame, frame_width, frame_height):
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = pose.process(rgb_frame)

            metrics = {}

            if results.pose_landmarks:
                # EXTENDED_LANDMARKS includes elbows/wrists, needed by
                # the Phase 5 coaching engine's arm-drive check.
                landmarks_norm = extract_landmarks(results.pose_landmarks.landmark, EXTENDED_LANDMARKS)
                landmarks_px = landmarks_norm_to_px(landmarks_norm, frame_width, frame_height)

                all_angles = compute_angles(landmarks_px)
                knee_angles = {k: v for k, v in all_angles.items() if "KNEE" in k}
                hip_angles = {k: v for k, v in all_angles.items() if "HIP" in k}

                coaching_feedback = analyze_posture(landmarks_px)
                risk_result = assess_injury_risk(landmarks_px, knee_angles, hip_angles)

                # Union of joints flagged by either engine -- this
                # drives the green/red skeleton coloring below.
                flagged_joints = set(risk_result["flagged_joints"])
                flagged_joints.update(item["joint"] for item in coaching_feedback if item["joint"])

                # Our own custom skeleton drawing (not MediaPipe's
                # default), so every joint/line can be colored
                # individually based on flagged_joints.
                draw_colored_skeleton(frame, landmarks_px, flagged_joints)

                # Correction arrows -- where to draw them and which
                # way they point comes from utils/visual_feedback.py.
                arrows = determine_correction_arrows(landmarks_px, coaching_feedback, risk_result["factors"])
                for origin, direction in arrows:
                    draw_correction_arrow(frame, origin, direction)

                # Small running text summary, top-left -- combines
                # both coaching cues and risk factors in one list.
                messages = [item["message"] for item in coaching_feedback]
                messages += [factor["message"] for factor in risk_result["factors"]]
                for i, message in enumerate(messages[:5]):
                    cv2.putText(frame, message, (15, 25 + i * 22),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

                # Feeds utils/session_analytics.py for the end-of-session report.
                metrics = {"risk_score": risk_result["score"], "status": risk_result["status"]}

            else:
                cv2.putText(
                    frame, "No person detected", (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2,
                )

            # Side-by-side: live (annotated) feed on the left, ideal
            # posture reference on the right.
            combined = combine_side_by_side(frame)
            return combined, metrics

        run_phase_pipeline("SmartGuard AI - Visual Feedback (Live | Ideal)", process_frame)


if __name__ == "__main__":
    run_visual_feedback()
