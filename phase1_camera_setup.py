"""
PHASE 1: Camera Setup
=======================
Goal: Open the webcam using OpenCV and display a live video feed.

This is the foundation of the entire SmartGuard AI pipeline.
Every later phase (pose detection, angle calculation, coaching
feedback) works on top of the video frames we capture right here.

Run this file directly:
    python src/phase1_camera_setup.py
Press 'q' in the video window to quit.
"""

import cv2
# cv2 is OpenCV's Python module. OpenCV is a computer vision library
# that lets Python talk to cameras, decode video frames into images,
# and draw shapes/text on those images.


def open_camera(camera_index: int = 0) -> cv2.VideoCapture:
    """
    Opens a connection to a webcam.

    Parameters
    ----------
    camera_index : int
        0 is almost always your laptop's built-in webcam.
        If you plug in a USB webcam and 0 doesn't work, try 1, 2, etc.
        OpenCV doesn't know camera names -- only numeric indexes in the
        order your operating system detected them.

    Returns
    -------
    cv2.VideoCapture
        An object representing the open camera connection. We call
        .read() on this object repeatedly to pull new frames (images).
    """
    cap = cv2.VideoCapture(camera_index)

    # isOpened() checks whether the connection actually succeeded.
    # This fails commonly when: another app is already using the
    # webcam, the camera_index is wrong, or camera permissions are
    # denied by the OS.
    if not cap.isOpened():
        raise IOError(
            f"Cannot open camera at index {camera_index}. "
            "Check that no other app is using the webcam, "
            "or try a different camera_index (1, 2, ...)."
        )

    return cap


def run_camera_feed():
    """
    Main loop: continuously reads frames from the webcam and displays
    them in a window until the user presses 'q'.
    """
    cap = open_camera(camera_index=0)

    # cap.set() lets us request a specific resolution. We use a modest
    # 960x540 instead of full HD -- lower resolution means OpenCV (and
    # later, MediaPipe) has fewer pixels to process per frame, which
    # keeps the feed running smoothly in real time. This matters a lot
    # once we add pose detection in Phase 2.
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)

    print("Camera started. Press 'q' in the video window to quit.")

    while True:
        # cap.read() grabs the next available frame from the camera.
        # It returns a tuple of two things:
        #   success -> True if a frame was captured correctly, else False
        #   frame   -> the image itself, as a NumPy array of shape
        #              (height, width, 3) -- the 3 is for Blue, Green,
        #              Red color channels (note: OpenCV's default order
        #              is BGR, not the more familiar RGB).
        success, frame = cap.read()

        if not success:
            print("Failed to read frame from camera. Exiting.")
            break

        # cv2.flip(frame, 1) flips the image horizontally (a mirror
        # flip). The "1" means flip around the vertical axis.
        # We do this because watching yourself in a mirror-style feed
        # feels far more natural to an athlete than a feed that moves
        # opposite to their real-world motion.
        frame = cv2.flip(frame, 1)

        # cv2.imshow(window_name, image) opens (or updates) a window
        # with the given title and displays the image inside it.
        cv2.imshow("SmartGuard AI - Camera Feed", frame)

        # cv2.waitKey(1) pauses execution for 1 millisecond, waiting to
        # see if a key was pressed, and returns the key's code (or -1
        # if no key was pressed in that time). Without this call,
        # OpenCV windows won't actually refresh/render.
        #
        # "& 0xFF" keeps only the last 8 bits of the returned code.
        # This is a standard OpenCV safety trick: on some systems the
        # key code includes extra high-order bits we don't care about,
        # and masking with 0xFF (255) guarantees a clean comparison.
        #
        # ord('q') converts the character 'q' into its numeric ASCII
        # code, so we can compare it against the key code.
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("Quit key pressed. Closing camera feed.")
            break

    # Always release the camera when you're done with it. If you skip
    # this, the webcam can stay "locked," and other programs (or even
    # re-running this script) may fail to open it again.
    cap.release()

    # Closes every OpenCV window that was opened with imshow().
    cv2.destroyAllWindows()


if __name__ == "__main__":
    # This guard means: "only run this code if this file is executed
    # directly (python phase1_camera_setup.py), not if it's imported
    # as a module from another file." Good practice for reusable code.
    run_camera_feed()
