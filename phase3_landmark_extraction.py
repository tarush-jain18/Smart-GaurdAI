"""
PHASE 3: Landmark Extraction
===============================
Goal: Extract and display the (x, y) coordinates of 8 key joints --
shoulders, hips, knees, and ankles -- on screen and in the terminal.

Run this file directly:
    python src/phase3_landmark_extraction.py
Press 'q' in the video window to quit.
"""

import cv2
import mediapipe as mp

from utils.landmark_utils import (
    BASE_LANDMARKS,
    extract_landmarks,
    normalized_to_pixel,
    draw_landmark_point,
    display_landmark_text,
    print_landmarks_to_terminal,
)

mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles


def run_landmark_extraction():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)

    with mp_pose.Pose(
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
        model_complexity=1,
    ) as pose:

        print("Landmark extraction started. Press 'q' to quit.")
        frame_count = 0

        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                print("Failed to read frame. Exiting.")
                break

            frame = cv2.flip(frame, 1)

            # We need the real pixel dimensions to convert MediaPipe's
            # normalized (0.0-1.0) coordinates into actual screen
            # positions for drawing.
            frame_height, frame_width = frame.shape[:2]

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = pose.process(rgb_frame)

            if results.pose_landmarks:
                # Draw the full skeleton, same as Phase 2.
                mp_drawing.draw_landmarks(
                    frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS,
                    landmark_drawing_spec=mp_drawing_styles.get_default_pose_landmarks_style(),
                )

                # extract_landmarks() returns a dict: friendly joint
                # name -> {'x', 'y', 'z', 'visibility'} in normalized
                # coordinates, or None for any joint MediaPipe wasn't
                # confident about (handles "not detected" gracefully).
                landmarks_norm = extract_landmarks(results.pose_landmarks.landmark, BASE_LANDMARKS)

                for name, data in landmarks_norm.items():
                    if data is None:
                        # Landmark wasn't reliably detected -- skip
                        # drawing/labeling it rather than guessing.
                        continue

                    point_px = normalized_to_pixel(data["x"], data["y"], frame_width, frame_height)

                    # Draw a green dot directly on the joint.
                    draw_landmark_point(frame, point_px, color=(0, 255, 0))

                    # Label it with its name and normalized coordinates.
                    display_landmark_text(frame, name, data, point_px)

                # Printing every single frame would flood the terminal
                # (30+ times per second). We print roughly once a
                # second instead, assuming ~30 fps.
                frame_count += 1
                if frame_count % 30 == 0:
                    print_landmarks_to_terminal(landmarks_norm)

            else:
                cv2.putText(
                    frame, "No person detected", (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2,
                )

            cv2.imshow("SmartGuard AI - Landmark Extraction", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("Quit key pressed. Closing.")
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run_landmark_extraction()
