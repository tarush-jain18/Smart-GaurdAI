"""
PHASE 2: Pose Detection
=========================
Goal: Use MediaPipe Pose to detect all 33 body landmarks on a live
video feed, and draw the skeleton on screen.

MediaPipe Pose is a pre-trained machine learning model (built by
Google) that takes a single image and outputs the (x, y, z, visibility)
position of 33 key points on a human body -- nose, shoulders, elbows,
wrists, hips, knees, ankles, etc. We don't train anything ourselves;
we just feed it frames and read its output.

Run this file directly:
    python src/phase2_pose_detection.py
Press 'q' in the video window to quit.
"""
import mediapipe as mp

print("MediaPipe Version:", mp.__version__)
print("Pose Module:", mp.solutions.pose)


import cv2
import mediapipe as mp

# mp.solutions.pose contains the Pose detection model itself.
mp_pose = mp.solutions.pose

# mp.solutions.drawing_utils has helper functions that draw the
# detected landmark dots and the skeleton lines ("connections", e.g.
# shoulder-to-elbow) directly onto an image for us.
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles


# ---------------------------------------------------------------------
# LANDMARK REFERENCE: MediaPipe Pose detects 33 landmarks, numbered
# 0 through 32. Landmarks 0-10 cover the face (nose, eyes, ears,
# mouth) -- not very useful for football biomechanics, so SmartGuard
# AI mostly ignores those. The landmarks we actually care about:
#
#   11 - LEFT_SHOULDER          12 - RIGHT_SHOULDER
#   13 - LEFT_ELBOW              14 - RIGHT_ELBOW
#   15 - LEFT_WRIST              16 - RIGHT_WRIST
#   23 - LEFT_HIP                24 - RIGHT_HIP
#   25 - LEFT_KNEE                26 - RIGHT_KNEE
#   27 - LEFT_ANKLE               28 - RIGHT_ANKLE
#   29 - LEFT_HEEL                30 - RIGHT_HEEL
#   31 - LEFT_FOOT_INDEX          32 - RIGHT_FOOT_INDEX
#
# You never have to memorize these numbers -- MediaPipe gives you a
# named enum, mp_pose.PoseLandmark, so you can write readable code
# like mp_pose.PoseLandmark.LEFT_KNEE instead of the raw number 25.
# We'll use this directly in Phase 3 when we extract coordinates.
# ---------------------------------------------------------------------


def run_pose_detection():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)

    # mp_pose.Pose(...) creates and configures the pose detection
    # model. Key parameters:
    #
    #   min_detection_confidence (0-1): how confident the model must
    #       be that it has found a person before it reports anything.
    #       Higher = fewer false detections, but might miss the
    #       athlete in poor lighting or partial occlusion.
    #
    #   min_tracking_confidence (0-1): once a person is found, how
    #       confident the model must stay to keep tracking them
    #       smoothly frame-to-frame, instead of re-detecting from
    #       scratch every single frame (which is slower and jitterier).
    #
    #   model_complexity (0, 1, or 2): trades speed for accuracy.
    #       0 = fastest, least accurate. 2 = slowest, most accurate.
    #       1 is a good default for live sports video on a laptop.
    #
    # 0.5 is MediaPipe's own recommended default for both confidence
    # values, and works well for fast sports movement like sprinting.
    with mp_pose.Pose(
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
        model_complexity=1,
    ) as pose:

        print("Pose detection started. Press 'q' to quit.")

        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                print("Failed to read frame. Exiting.")
                break

            frame = cv2.flip(frame, 1)

            # MediaPipe's model expects images in RGB color order, but
            # OpenCV gives us frames in BGR order. cv2.cvtColor()
            # converts between color formats -- here, BGR2RGB means
            # "convert FROM BGR TO RGB".
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # This line runs the actual pose-detection model on the
            # current frame. The returned `results` object has a
            # `.pose_landmarks` attribute: it will hold all 33
            # landmarks if a person was found, or be None if not.
            results = pose.process(rgb_frame)

            if results.pose_landmarks:
                # draw_landmarks() draws both the 33 landmark dots AND
                # the connecting lines between them (e.g. hip-to-knee,
                # knee-to-ankle) directly onto `frame`, in-place.
                #
                #   frame                    -> image to draw on
                #   results.pose_landmarks    -> the 33 detected points
                #   mp_pose.POSE_CONNECTIONS  -> which points to
                #                                connect with lines
                #                                (this defines the
                #                                "skeleton" shape)
                #   landmark_drawing_spec     -> controls dot/line
                #                                color and thickness;
                #                                we use MediaPipe's
                #                                built-in default style
                mp_drawing.draw_landmarks(
                    frame,
                    results.pose_landmarks,
                    mp_pose.POSE_CONNECTIONS,
                    landmark_drawing_spec=mp_drawing_styles
                        .get_default_pose_landmarks_style(),
                )
            else:
                # No person detected in this frame -- show a visible
                # warning so the athlete/coach knows to reposition.
                cv2.putText(
                    frame,
                    "No person detected",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),  # red, in BGR order
                    2,
                )

            cv2.imshow("SmartGuard AI - Pose Detection", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run_pose_detection()
