"""
PHASE 5: Sprint Coaching Feedback
=====================================
Goal: Convert the joint angles from Phase 4 into real-time, plain-
language coaching feedback an athlete can actually use -- no jargon,
no raw degree numbers shown to the player.

See utils/coaching_engine.py for the full reasoning behind each rule
and its threshold.

Now supports BOTH a live webcam and an uploaded video file -- you'll
be asked to choose when you run this file.

Run this file directly:
    python src/phase5_coaching_feedback.py
Controls: SPACE = pause/resume | LEFT/RIGHT arrows = seek 5s | Q = quit
          D = toggle a debug overlay showing raw angles (for YOU, the
          developer, while tuning thresholds -- not meant for the athlete)
"""

import cv2
import mediapipe as mp

from utils.landmark_utils import (
    EXTENDED_LANDMARKS,
    extract_landmarks,
    landmarks_norm_to_px,
)
from utils.coaching_engine import analyze_posture
from utils.phase_runner import run_phase_pipeline

mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles


def draw_feedback_overlay(frame, messages):
    """
    Draws a semi-transparent dark banner across the bottom of the
    frame and lists each athlete-friendly feedback message inside it.
    """
    if not messages:
        return

    h, w = frame.shape[:2]
    banner_height = 30 + 28 * len(messages)

    # To make the banner semi-transparent instead of solidly covering
    # the video, we draw it on a COPY of the frame, then blend that
    # copy back into the real frame using cv2.addWeighted(). 0.55
    # opacity for the black banner, 0.45 for the original video
    # showing through underneath.
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, h - banner_height), (w, h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    for i, message in enumerate(messages):
        y = h - banner_height + 30 + i * 28
        cv2.putText(
            frame, message, (15, y),
            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2,
        )


def draw_debug_angles(frame, feedback_items):
    """
    Developer-only overlay (toggle with 'd') showing the raw angle
    behind each piece of feedback, so YOU can see the numbers while
    tuning thresholds. Never shown to the athlete by default.
    """
    for i, item in enumerate(feedback_items):
        text = f"[debug] {item['message']} ({item['angle']:.0f} deg)"
        cv2.putText(
            frame, text, (15, 30 + i * 22),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 1,
        )


def run_coaching_feedback():
    with mp_pose.Pose(
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
        model_complexity=1,
    ) as pose:

        debug_mode = False

        def process_frame(frame, frame_width, frame_height):
            nonlocal debug_mode

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = pose.process(rgb_frame)

            if results.pose_landmarks:
                mp_drawing.draw_landmarks(
                    frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS,
                    landmark_drawing_spec=mp_drawing_styles.get_default_pose_landmarks_style(),
                )

                # EXTENDED_LANDMARKS includes elbows and wrists too,
                # which Phase 5 needs for the arm-drive check.
                landmarks_norm = extract_landmarks(results.pose_landmarks.landmark, EXTENDED_LANDMARKS)
                landmarks_px = landmarks_norm_to_px(landmarks_norm, frame_width, frame_height)

                # This is the core of Phase 5: run every coaching rule
                # and get back a list of plain-language feedback items.
                feedback_items = analyze_posture(landmarks_px)

                # Figure out which specific joints to highlight in red
                # (flagged) vs. green (fine), as a visual indicator.
                flagged_joints = {
                    item["joint"] for item in feedback_items if item["joint"] is not None
                }

                for name, point_px in landmarks_px.items():
                    if point_px is None:
                        continue
                    color = (0, 0, 255) if name in flagged_joints else (0, 255, 0)
                    cv2.circle(frame, point_px, 8, color, -1)

                # Show only the plain messages to the athlete -- no
                # angle numbers, no joint names, no jargon.
                messages = [item["message"] for item in feedback_items]
                draw_feedback_overlay(frame, messages)

                if debug_mode:
                    draw_debug_angles(frame, feedback_items)

            else:
                cv2.putText(
                    frame, "No person detected", (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2,
                )

            # Phase 5 doesn't compute a numeric risk/safety score, so
            # there's nothing for session analytics to track here.
            return frame, {}

        def handle_extra_keys(key_low):
            nonlocal debug_mode
            if key_low == ord('d'):
                debug_mode = not debug_mode
                print(f"Debug overlay {'ON' if debug_mode else 'OFF'}")

        run_phase_pipeline(
            "SmartGuard AI - Coaching Feedback",
            process_frame,
            on_key=handle_extra_keys,
        )


if __name__ == "__main__":
    run_coaching_feedback()
