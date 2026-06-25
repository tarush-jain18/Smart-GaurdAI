"""
PHASE 6: Injury Risk Detection
===================================
Goal: Combine the knee/hip angles from Phase 4 with the lower-body
alignment checks in utils/risk_engine.py into a single real-time
"SmartGuard Risk Score" (0-100), bucketed into Safe / Warning /
High Risk, with risky joints highlighted in red.

Now supports BOTH a live webcam and an uploaded video file -- you'll
be asked to choose when you run this file. The risk score from every
frame also feeds utils/session_analytics.py, so an automatic session
report is generated when the video ends (or you press Q).

Run this file directly:
    python src/phase6_injury_risk.py
Controls: SPACE = pause/resume | LEFT/RIGHT arrows = seek 5s | Q = quit
"""

import cv2
import mediapipe as mp

from utils.landmark_utils import BASE_LANDMARKS, extract_landmarks, landmarks_norm_to_px
from utils.risk_engine import assess_injury_risk
from utils.phase_runner import run_phase_pipeline
from phase4_angle_calculation import compute_angles

mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles


def status_color(status):
    """Maps a risk status string to a BGR color for on-screen display."""
    return {
        "Safe": (0, 200, 0),
        "Warning": (0, 165, 255),
        "High Risk": (0, 0, 255),
    }.get(status, (255, 255, 255))


def draw_risk_panel(frame, risk_result):
    """Draws a panel in the top-right corner: score, status, factors."""
    h, w = frame.shape[:2]
    panel_width = 320
    panel_height = 80 + 24 * len(risk_result["factors"])
    x0, y0 = w - panel_width - 10, 10

    # Semi-transparent dark background so the panel doesn't fully
    # block the video feed behind it.
    overlay = frame.copy()
    cv2.rectangle(overlay, (x0, y0), (x0 + panel_width, y0 + panel_height), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    color = status_color(risk_result["status"])

    cv2.putText(frame, f"Risk Score: {risk_result['score']}/100", (x0 + 10, y0 + 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(frame, f"Status: {risk_result['status']}", (x0 + 10, y0 + 54),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    for i, factor in enumerate(risk_result["factors"]):
        y = y0 + 78 + i * 24
        cv2.putText(frame, f"- {factor['message']}", (x0 + 10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)


def run_injury_risk_detection():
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

            metrics = {}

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

                for name, point_px in landmarks_px.items():
                    if point_px is None:
                        continue
                    color = (0, 0, 255) if name in risk_result["flagged_joints"] else (0, 255, 0)
                    cv2.circle(frame, point_px, 8, color, -1)

                draw_risk_panel(frame, risk_result)

                frame_count += 1
                if frame_count % 30 == 0:
                    print(f"Risk Score: {risk_result['score']}/100 | Status: {risk_result['status']}")
                    if risk_result["factors"]:
                        for factor in risk_result["factors"]:
                            print(f"  - {factor['message']}")
                    else:
                        print("  No risk factors detected.")
                    print("-" * 30)

                # Feeds utils/session_analytics.py for the end-of-session report.
                metrics = {"risk_score": risk_result["score"], "status": risk_result["status"]}

            else:
                cv2.putText(
                    frame, "No person detected", (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2,
                )

            return frame, metrics

        run_phase_pipeline("SmartGuard AI - Injury Risk Detection", process_frame)


if __name__ == "__main__":
    run_injury_risk_detection()
