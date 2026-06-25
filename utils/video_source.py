"""
utils/video_source.py
=========================
A single class that wraps cv2.VideoCapture so every phase can work
with EITHER a live webcam OR an uploaded video file through the exact
same interface. This replaces every direct `cv2.VideoCapture(0)` call
that used to be scattered across the phase scripts.
"""

import os
import time

import cv2


class VideoSource:
    """
    Wraps cv2.VideoCapture for either a webcam or a video file, adding
    the extra bookkeeping (frame index, fps, duration, seeking) that
    video-file playback needs but a live camera doesn't.
    """

    def __init__(self):
        self._cap = None
        self._source_type = None  # "camera" or "video"
        self._path = None
        self._fps = 30.0  # sensible fallback if a camera reports 0
        self._frame_count = 0  # 0 for camera (no fixed/known total length)
        self._start_time = None

    # ------------------------------------------------------------------
    # Opening
    # ------------------------------------------------------------------

    def open_camera(self, camera_index=0):
        """Opens a live webcam -- same behavior Phases 1-7 originally had."""
        self._cap = cv2.VideoCapture(camera_index)
        self._source_type = "camera"
        self._path = None

        if not self._cap.isOpened():
            raise IOError(
                f"Cannot open camera at index {camera_index}. "
                "Check that no other app is using the webcam, or try a "
                "different camera_index (1, 2, ...)."
            )

        fps = self._cap.get(cv2.CAP_PROP_FPS)
        self._fps = fps if fps and fps > 1 else 30.0
        self._frame_count = 0  # unknown/unbounded for a live camera
        self._start_time = time.time()

    def open_video(self, path):
        """Opens an uploaded video file (.mp4/.mov/.avi/.mkv)."""
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Video file not found: {path}")

        self._cap = cv2.VideoCapture(path)
        self._source_type = "video"
        self._path = path

        if not self._cap.isOpened():
            raise IOError(
                f"Cannot open video file: {path}. The file may be "
                "corrupted or use an unsupported codec."
            )

        fps = self._cap.get(cv2.CAP_PROP_FPS)
        self._fps = fps if fps and fps > 1 else 30.0
        self._frame_count = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self._start_time = time.time()

    def set_resolution(self, width, height):
        """
        Requests a capture resolution. Cameras generally respect this;
        video FILES ignore the request and keep their native
        resolution -- OpenCV doesn't resample a file's frames to match
        CAP_PROP_FRAME_WIDTH/HEIGHT the way it negotiates with a camera
        driver. This is fine: every phase already reads the actual
        frame size from the frame itself each iteration (see
        utils/phase_runner.py) rather than assuming a fixed size.
        """
        if self._cap is not None:
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    # ------------------------------------------------------------------
    # Reading
    # ------------------------------------------------------------------

    def read(self):
        """Same signature as cv2.VideoCapture.read(): returns (success, frame)."""
        if self._cap is None:
            return False, None
        return self._cap.read()

    def release(self):
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    # ------------------------------------------------------------------
    # Type checks
    # ------------------------------------------------------------------

    def is_video_file(self):
        return self._source_type == "video"

    def is_camera(self):
        return self._source_type == "camera"

    # ------------------------------------------------------------------
    # Playback / progress (mainly meaningful for video files)
    # ------------------------------------------------------------------

    def get_fps(self):
        return self._fps

    def get_total_frames(self):
        """Returns 0 for a live camera -- it has no fixed length."""
        return self._frame_count

    def get_current_frame_index(self):
        if self._cap is None:
            return 0
        return int(self._cap.get(cv2.CAP_PROP_POS_FRAMES))

    def get_total_seconds(self):
        """Returns None for a live camera -- it has no fixed duration."""
        if self.is_video_file() and self._fps > 0:
            return self._frame_count / self._fps
        return None

    def get_current_seconds(self):
        if self.is_video_file():
            return self.get_current_frame_index() / self._fps
        # For a live camera, "progress" is just wall-clock time since open.
        return time.time() - self._start_time if self._start_time else 0.0

    def seek_to_frame(self, frame_index):
        """Jumps directly to a frame number. No-op for a live camera."""
        if not self.is_video_file() or self._cap is None:
            return
        frame_index = max(0, min(frame_index, self._frame_count - 1))
        self._cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)

    def seek_relative_seconds(self, delta_seconds):
        """
        Jumps forward/backward by delta_seconds (negative = rewind).
        No-op for a live camera -- you can't rewind/fast-forward a
        live feed, only pause it.
        """
        if not self.is_video_file():
            return
        delta_frames = int(delta_seconds * self._fps)
        self.seek_to_frame(self.get_current_frame_index() + delta_frames)

    @staticmethod
    def _format_mmss(total_seconds):
        total_seconds = max(0, int(total_seconds))
        minutes, seconds = divmod(total_seconds, 60)
        return f"{minutes:02d}:{seconds:02d}"

    def format_progress(self):
        """
        Returns a progress string for on-screen display:
            "00:35 / 02:10" for a video file
            "00:35 (LIVE)"  for a live camera
        """
        current = self._format_mmss(self.get_current_seconds())
        if self.is_video_file():
            total = self._format_mmss(self.get_total_seconds() or 0)
            return f"{current} / {total}"
        return f"{current} (LIVE)"
