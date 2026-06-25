"""
src/input_source_selector.py
================================
Asks the user whether to analyze a live webcam feed or an uploaded
video file, and for video, opens a file picker restricted to
.mp4/.mov/.avi/.mkv. Used by every phase from Phase 4 onward, via
utils/phase_runner.py.
"""

import os

SUPPORTED_VIDEO_EXTENSIONS = (".mp4", ".mov", ".avi", ".mkv")


def _pick_video_file_with_dialog():
    """
    Opens a native file-picker dialog using tkinter (part of the
    Python standard library, so no extra install is needed on most
    systems). Returns the chosen path, or None if the user cancelled.

    On some Linux distributions, tkinter needs a separate system
    package (e.g. `sudo apt-get install python3-tk`) even though
    tkinter itself ships with Python -- if that's missing, this will
    raise an ImportError/TclError, and choose_input_source() below
    falls back to a manual path prompt instead of crashing.
    """
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    root.withdraw()  # we only want the file dialog, not a blank window

    path = filedialog.askopenfilename(
        title="Select a video file",
        filetypes=[("Video files", "*.mp4 *.mov *.avi *.mkv"), ("All files", "*.*")],
    )

    root.destroy()
    return path or None


def _prompt_video_path_manually():
    """
    Fallback for headless environments where tkinter's file dialog
    can't open (e.g. some remote servers, or a Python install without
    Tk support). Asks the user to paste the path instead.
    """
    path = input(
        "Enter the full path to your video file (.mp4/.mov/.avi/.mkv): "
    ).strip().strip('"')
    return path or None


def choose_input_source():
    """
    Prompts the user and returns a dict describing the chosen source:
        {"type": "camera", "camera_index": 0}
        {"type": "video", "path": "/path/to/video.mp4"}
    Keeps asking until a valid choice/file is provided.
    """
    print("\nChoose an input source:")
    print("  [1] Live Camera")
    print("  [2] Video From Gallery")

    while True:
        choice = input("Enter 1 or 2: ").strip()

        if choice == "1":
            return {"type": "camera", "camera_index": 0}

        if choice == "2":
            try:
                path = _pick_video_file_with_dialog()
            except Exception:
                # tkinter isn't available/working in this environment --
                # fall back to a manual path prompt instead of crashing.
                path = _prompt_video_path_manually()

            if not path:
                print("No file selected. Please try again.")
                continue

            if not path.lower().endswith(SUPPORTED_VIDEO_EXTENSIONS):
                print(
                    "Unsupported file type. Please choose one of: "
                    + ", ".join(SUPPORTED_VIDEO_EXTENSIONS)
                )
                continue

            if not os.path.isfile(path):
                print(f"File not found: {path}")
                continue

            return {"type": "video", "path": path}

        print("Invalid choice. Please enter 1 or 2.")
