"""
utils/landmark_utils.py
==========================
Shared helper functions for pulling landmark data out of MediaPipe's
results, converting coordinates, and drawing/printing them. Phases 3,
4, and 5 all import from here instead of duplicating this logic.
"""

import cv2
import mediapipe as mp

mp_pose = mp.solutions.pose

# ---------------------------------------------------------------------
# Two landmark sets, used by different phases:
#
# BASE_LANDMARKS (8 joints) -- enough for knee/hip angle work
# (Phases 3 and 4): shoulders, hips, knees, ankles.
#
# EXTENDED_LANDMARKS (12 joints) -- BASE_LANDMARKS plus elbows and
# wrists, needed from Phase 5 onward for arm-swing analysis.
# ---------------------------------------------------------------------

BASE_LANDMARKS = {
    "LEFT_SHOULDER": mp_pose.PoseLandmark.LEFT_SHOULDER,
    "RIGHT_SHOULDER": mp_pose.PoseLandmark.RIGHT_SHOULDER,
    "LEFT_HIP": mp_pose.PoseLandmark.LEFT_HIP,
    "RIGHT_HIP": mp_pose.PoseLandmark.RIGHT_HIP,
    "LEFT_KNEE": mp_pose.PoseLandmark.LEFT_KNEE,
    "RIGHT_KNEE": mp_pose.PoseLandmark.RIGHT_KNEE,
    "LEFT_ANKLE": mp_pose.PoseLandmark.LEFT_ANKLE,
    "RIGHT_ANKLE": mp_pose.PoseLandmark.RIGHT_ANKLE,
}

EXTENDED_LANDMARKS = {
    **BASE_LANDMARKS,
    "LEFT_ELBOW": mp_pose.PoseLandmark.LEFT_ELBOW,
    "RIGHT_ELBOW": mp_pose.PoseLandmark.RIGHT_ELBOW,
    "LEFT_WRIST": mp_pose.PoseLandmark.LEFT_WRIST,
    "RIGHT_WRIST": mp_pose.PoseLandmark.RIGHT_WRIST,
}

VISIBILITY_THRESHOLD = 0.5


def extract_landmark(pose_landmarks, landmark_enum, visibility_threshold=VISIBILITY_THRESHOLD):
    """
    Pulls one landmark's data out of MediaPipe's results.

    Parameters
    ----------
    pose_landmarks : the `results.pose_landmarks.landmark` list MediaPipe
        gives us -- a flat list of 33 landmark objects.
    landmark_enum : which landmark to grab, e.g. mp_pose.PoseLandmark.LEFT_KNEE
    visibility_threshold : float
        MediaPipe scores every landmark with a 'visibility' value (0-1) --
        its own confidence that this point is genuinely visible (not
        occluded by another body part, out of frame, blurred by motion,
        etc.). If visibility falls below this threshold, we treat the
        landmark as "not detected" rather than trusting a low-confidence
        guess -- this is what makes the pipeline handle missed detections
        gracefully instead of drawing/printing garbage coordinates.

    Returns
    -------
    dict or None
        {'x': float, 'y': float, 'z': float, 'visibility': float} in
        MediaPipe's normalized coordinates (0.0-1.0, relative to image
        width/height), or None if not reliably visible.
    """
    landmark = pose_landmarks[landmark_enum.value]

    if landmark.visibility < visibility_threshold:
        return None

    return {
        "x": landmark.x,
        "y": landmark.y,
        "z": landmark.z,
        "visibility": landmark.visibility,
    }


def extract_landmarks(pose_landmarks, landmark_map, visibility_threshold=VISIBILITY_THRESHOLD):
    """
    Runs extract_landmark() for every entry in a landmark_map (e.g.
    BASE_LANDMARKS or EXTENDED_LANDMARKS).

    Returns
    -------
    dict
        friendly_name -> landmark dict (or None if not detected).
    """
    return {
        name: extract_landmark(pose_landmarks, enum_value, visibility_threshold)
        for name, enum_value in landmark_map.items()
    }


def normalized_to_pixel(x_norm, y_norm, frame_width, frame_height):
    """
    MediaPipe gives coordinates normalized to 0.0-1.0 so they work
    regardless of actual image resolution. To draw on the image, or do
    pixel-based geometry, we scale by the real width/height.
    """
    return int(x_norm * frame_width), int(y_norm * frame_height)


def landmarks_norm_to_px(landmarks_norm, frame_width, frame_height):
    """
    Converts a whole dict of normalized landmarks (from extract_landmarks)
    into a dict of pixel-coordinate tuples, preserving None for anything
    that wasn't detected.
    """
    landmarks_px = {}
    for name, data in landmarks_norm.items():
        if data is None:
            landmarks_px[name] = None
        else:
            landmarks_px[name] = normalized_to_pixel(data["x"], data["y"], frame_width, frame_height)
    return landmarks_px


def draw_landmark_point(frame, point_px, color=(0, 255, 0), radius=8):
    """
    Draws a filled circle at a landmark's pixel position. Does nothing
    if the landmark wasn't detected (point_px is None) -- this is the
    "handle missing landmarks gracefully" behavior in practice.
    """
    if point_px is None:
        return
    cv2.circle(frame, point_px, radius, color, -1)  # thickness=-1 means filled


def display_landmark_text(frame, name, landmark_norm, point_px):
    """
    Writes a landmark's name and normalized x,y coordinates near its
    position on screen. Shows "not detected" text near the top-left
    corner if the landmark is missing, instead of crashing or guessing.
    """
    if landmark_norm is None or point_px is None:
        return

    text = f"{name.replace('_', ' ')}: ({landmark_norm['x']:.2f}, {landmark_norm['y']:.2f})"
    cv2.putText(
        frame, text, (point_px[0] + 10, point_px[1]),
        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1,
    )


def print_landmarks_to_terminal(landmarks_norm):
    """
    Prints every landmark's normalized coordinates to the terminal as:
        LEFT KNEE:
        x = 0.54
        y = 0.71
    Landmarks that weren't detected print "not detected" instead.
    """
    for name, data in landmarks_norm.items():
        display_name = name.replace("_", " ")
        if data is None:
            print(f"{display_name}: not detected")
        else:
            print(f"{display_name}:")
            print(f"  x = {data['x']:.2f}")
            print(f"  y = {data['y']:.2f}")
    print("-" * 30)
