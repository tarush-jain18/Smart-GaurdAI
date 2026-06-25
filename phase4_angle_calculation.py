"""
PHASE 4: Angle Calculation
=============================
Goal: Turn raw joint coordinates into the 4 biomechanical angles
SmartGuard AI cares about most -- left/right knee angle, and
left/right hip angle -- and display them live on screen.

See utils/geometry_utils.py for the full explanation of the vector
math and the dot product method used to calculate each angle.

Now supports BOTH a live webcam and an uploaded video file -- you'll
be asked to choose when you run this file. See utils/phase_runner.py
for how input source selection, playback controls, and the session
report all work.

Run this file directly:
    python src/phase4_angle_calculation.py
Controls: SPACE = pause/resume | LEFT/RIGHT arrows = seek 5s | Q = quit
"""

import cv2
import mediapipe as mp

from utils.landmark_utils import (
    BASE_LANDMARKS,
    extract_landmarks,
    landmarks_norm_to_px,
    draw_landmark_point,
)
from utils.geometry_utils import calculate_angle
from utils.phase_runner import run_phase_pipeline

mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles


# Each angle is defined by three landmark names: (point_a, vertex, point_c).
# The angle gets measured AT the vertex (the middle name), between the
# lines vertex->point_a and vertex->point_c.
#
#   Knee angle: hip -> KNEE (vertex) -> ankle
#   Hip angle:  shoulder -> HIP (vertex) -> knee
ANGLE_DEFINITIONS = {
    "LEFT_KNEE_ANGLE":  ("LEFT_HIP", "LEFT_KNEE", "LEFT_ANKLE"),
    "RIGHT_KNEE_ANGLE": ("RIGHT_HIP", "RIGHT_KNEE", "RIGHT_ANKLE"),
    "LEFT_HIP_ANGLE":   ("LEFT_SHOULDER", "LEFT_HIP", "LEFT_KNEE"),
    "RIGHT_HIP_ANGLE":  ("RIGHT_SHOULDER", "RIGHT_HIP", "RIGHT_KNEE"),
}


def compute_angles(landmarks_px):
    """
    landmarks_px : dict of landmark_name -> (x_px, y_px) or None

    Returns
    -------
    dict
        angle_name -> angle in degrees, or None if any of the 3 joints
        needed for that angle wasn't detected this frame.
    """
    angles = {}
    for angle_name, (name_a, name_b, name_c) in ANGLE_DEFINITIONS.items():
        point_a = landmarks_px.get(name_a)
        point_b = landmarks_px.get(name_b)  # vertex
        point_c = landmarks_px.get(name_c)

        if point_a and point_b and point_c:
            angles[angle_name] = calculate_angle(point_a, point_b, point_c)
        else:
            angles[angle_name] = None

    return angles


def draw_angle_text(frame, vertex_px, angle_value, color=(255, 255, 0)):
    """Writes the angle, in degrees, right next to its joint on screen."""
    if vertex_px is None or angle_value is None:
        return
    text = f"{int(angle_value)} deg"
    cv2.putText(
        frame, text, (vertex_px[0] + 10, vertex_px[1] - 10),
        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2,
    )


def run_angle_calculation():
    with mp_pose.Pose(
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
        model_complexity=1,
    ) as pose:

        frame_count = 0

        def process_frame(frame, frame_width, frame_height):
            """
            Called once per analyzed frame by run_phase_pipeline().
            `frame` already has the mirror-flip applied (camera only)
            and is safe to draw on. Must return (annotated_frame, metrics).
            """
            nonlocal frame_count

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = pose.process(rgb_frame)

            if results.pose_landmarks:
                mp_drawing.draw_landmarks(
                    frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS,
                    landmark_drawing_spec=mp_drawing_styles.get_default_pose_landmarks_style(),
                )

                landmarks_norm = extract_landmarks(results.pose_landmarks.landmark, BASE_LANDMARKS)
                landmarks_px = landmarks_norm_to_px(landmarks_norm, frame_width, frame_height)

                angles = compute_angles(landmarks_px)

                for name, point_px in landmarks_px.items():
                    draw_landmark_point(frame, point_px, color=(0, 255, 0))

                for angle_name, (_, vertex_name, _) in ANGLE_DEFINITIONS.items():
                    vertex_px = landmarks_px.get(vertex_name)
                    draw_angle_text(frame, vertex_px, angles[angle_name])

                # Print once a second (~30 frames), not every frame.
                frame_count += 1
                if frame_count % 30 == 0:
                    for angle_name, value in angles.items():
                        label = angle_name.replace("_", " ").title()
                        if value is not None:
                            print(f"{label}: {value:.0f} deg")
                        else:
                            print(f"{label}: N/A")
                    print("-" * 30)

            else:
                cv2.putText(
                    frame, "No person detected", (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2,
                )

            # Phase 4 doesn't compute a risk/safety score, so there's
            # nothing for session analytics to track here.
            return frame, {}

        run_phase_pipeline("SmartGuard AI - Angle Calculation", process_frame)


if __name__ == "__main__":
    run_angle_calculation()
