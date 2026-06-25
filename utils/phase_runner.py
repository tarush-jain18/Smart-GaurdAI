"""
utils/phase_runner.py
========================
The shared "run loop" used by every phase from Phase 4 onward: choosing
an input source (camera or video), reading frames with playback
controls (pause/resume/seek), collecting session analytics, and
generating the end-of-session report. Each phase only supplies its own
per-frame analysis logic via a `process_frame` callback -- everything
else (input source selection, the capture loop, mirror-flipping for a
camera, pause handling, seeking, progress display, analytics, and
report generation) lives here ONCE instead of being duplicated across
five files.

IMPORTANT DESIGN NOTE -- WHY MIRRORING IS CONDITIONAL
---------------------------------------------------------
The original webcam-only phases called cv2.flip(frame, 1) on every
frame for a natural "looking in a mirror" feel. That flip is correct
for a LIVE camera, but wrong for an uploaded VIDEO FILE: mirroring
footage of an athlete who's already moving in a specific, real-world
direction would silently swap their left and right sides -- which
would corrupt every left/right-specific coaching cue and risk factor
("raise your LEFT knee", "uneven LEFT/RIGHT hip position"). This
runner only flips when video_source.is_camera() is True.
"""

import cv2

from .video_source import VideoSource
from .session_analytics import SessionAnalytics
from .report_generator import save_session_report, export_for_flutter
from input_source_selector import choose_input_source


# Arrow-key codes are notoriously inconsistent across operating
# systems and OpenCV builds when read through cv2.waitKeyEx(). These
# sets cover the most common Windows/Linux/macOS codes observed in
# practice. If arrow keys don't register on your particular system,
# print(key) inside the loop below to find your platform's actual
# codes and add them here.
LEFT_ARROW_CODES = {65361, 2424832, 63234}
RIGHT_ARROW_CODES = {65363, 2555904, 63235}


def run_phase_pipeline(window_title, process_frame, frame_width=960, frame_height=540, on_key=None):
    """
    Runs the full capture -> process -> display -> analytics loop
    shared by every phase.

    Parameters
    ----------
    window_title : str
        Title for the OpenCV display window (and printed to console).
    process_frame : callable(frame, frame_width, frame_height) -> (annotated_frame, metrics)
        The phase-specific analysis logic. `frame` is already
        flip-corrected (see note above) and is a writable copy, safe
        to draw on directly. `metrics` is a dict that may include
        "risk_score", "safety_index", and/or "status" -- whichever
        this phase computes; phases that don't compute a numeric
        score (e.g. Phase 4, Phase 5) can return {}.
    frame_width, frame_height : int
        Requested camera resolution (ignored for video files, which
        keep their native resolution -- see VideoSource.set_resolution).
    on_key : callable(key_code) or None
        Optional hook for phase-specific keyboard shortcuts (e.g.
        Phase 5's debug-overlay toggle on 'd'). Called for any
        keypress NOT already handled by this runner's built-in
        controls (q, space, arrows).

    Returns
    -------
    dict
        The session summary (same dict written to disk).
    """
    source_choice = choose_input_source()

    video_source = VideoSource()
    if source_choice["type"] == "camera":
        video_source.open_camera(source_choice.get("camera_index", 0))
    else:
        video_source.open_video(source_choice["path"])
    video_source.set_resolution(frame_width, frame_height)

    analytics = SessionAnalytics()
    paused = False
    last_annotated_frame = None

    print(f"\n{window_title} started.")
    print("Controls: SPACE = pause/resume | LEFT/RIGHT arrows = seek 5s | Q = quit\n")

    while True:
        if not paused:
            success, frame = video_source.read()
            if not success:
                print("End of stream reached.")
                break

            if video_source.is_camera():
                frame = cv2.flip(frame, 1)

            # Use the ACTUAL frame size, not the originally requested
            # frame_width/frame_height -- video files ignore resolution
            # requests and keep their native size.
            actual_height, actual_width = frame.shape[:2]

            annotated_frame, metrics = process_frame(frame.copy(), actual_width, actual_height)

            # Only record analytics for genuinely new frames. While
            # paused we redisplay the cached frame below without
            # re-running analysis -- otherwise a long pause would
            # silently flood the session stats with thousands of
            # duplicate readings of the same instant.
            analytics.add_frame_data(**metrics)
            last_annotated_frame = annotated_frame
        else:
            annotated_frame = last_annotated_frame

        # Draw the progress overlay on a FRESH copy each time, rather
        # than mutating last_annotated_frame in place -- otherwise the
        # "[PAUSED]" text and progress readout would stack on top of
        # itself every redraw while paused.
        display_frame = annotated_frame.copy()
        _draw_progress_overlay(display_frame, video_source, paused)
        cv2.imshow(window_title, display_frame)

        key = cv2.waitKeyEx(1)
        key_low = key & 0xFF if key != -1 else -1

        if key_low in (ord('q'), ord('Q')):
            break
        elif key_low == ord(' '):
            paused = not paused
            print("Paused" if paused else "Resumed")
        elif key in LEFT_ARROW_CODES:
            video_source.seek_relative_seconds(-5)
        elif key in RIGHT_ARROW_CODES:
            video_source.seek_relative_seconds(5)
        elif on_key is not None:
            on_key(key_low)

    video_source.release()
    cv2.destroyAllWindows()

    summary = analytics.generate_summary()
    save_session_report(summary)
    export_for_flutter(summary)
    _print_summary(summary)
    _show_summary_screen(summary, frame_width, frame_height)

    return summary


def _draw_progress_overlay(frame, video_source, paused):
    progress_text = video_source.format_progress()
    if paused:
        progress_text += "  [PAUSED]"
    cv2.putText(frame, progress_text, (15, frame.shape[0] - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)


def _print_summary(summary):
    print("\n=========================")
    print("SMARTGUARD SESSION REPORT")
    print("=========================")
    print(f"Average Risk Score: {summary['average_risk']}")
    print(f"Highest Risk Score: {summary['max_risk']}")
    print(f"Warnings: {summary['warnings']}")
    print(f"High Risk Events: {summary['high_risk_events']}")
    print(f"Session Duration: {summary['duration_seconds']}s")
    print(f"Overall Rating: {summary['overall_rating']}")
    print("=========================\n")


def _show_summary_screen(summary, width, height):
    """
    Displays the same summary as a visual on-screen panel (not just
    terminal text) until the user presses any key.
    """
    import numpy as np

    screen = np.zeros((height, width, 3), dtype="uint8")

    rating_colors = {"SAFE": (0, 200, 0), "WARNING": (0, 165, 255), "HIGH RISK": (0, 0, 255)}
    rating_color = rating_colors.get(summary["overall_rating"], (255, 255, 255))

    lines = [
        ("SMARTGUARD SESSION REPORT", (255, 255, 255), 0.9),
        ("", (0, 0, 0), 0.4),
        (f"Average Risk Score: {summary['average_risk']}", (255, 255, 255), 0.7),
        (f"Highest Risk Score: {summary['max_risk']}", (255, 255, 255), 0.7),
        (f"Warnings: {summary['warnings']}", (255, 255, 255), 0.7),
        (f"High Risk Events: {summary['high_risk_events']}", (255, 255, 255), 0.7),
        (f"Session Duration: {summary['duration_seconds']}s", (255, 255, 255), 0.7),
        (f"Overall Rating: {summary['overall_rating']}", rating_color, 0.8),
        ("", (0, 0, 0), 0.4),
        ("Press any key to close", (180, 180, 180), 0.5),
    ]

    y = 60
    for text, color, scale in lines:
        if text:
            cv2.putText(screen, text, (40, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2)
        y += int(45 * max(scale, 0.5))

    cv2.imshow("SmartGuard AI - Session Report", screen)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
