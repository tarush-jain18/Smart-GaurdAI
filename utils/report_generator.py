"""
utils/report_generator.py
============================
Writes the session summary produced by utils/session_analytics.py to
disk in two places:

    reports/session_report.json   -- the primary, human-readable session report
    exports/latest_session.json   -- the same data, kept at a fixed,
                                      predictable path/filename so a
                                      future Flutter app always knows
                                      exactly where to find "the most
                                      recent session" without needing
                                      to track timestamps or session IDs
"""

import json
import os

REPORTS_DIR = "reports"
EXPORTS_DIR = "exports"


def _write_json(directory, filename, data):
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, filename)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    return path


def save_session_report(summary):
    """Writes reports/session_report.json. Returns the path written."""
    path = _write_json(REPORTS_DIR, "session_report.json", summary)
    print(f"Session report saved to {path}")
    return path


def export_for_flutter(summary):
    """
    Writes exports/latest_session.json -- identical content to
    save_session_report(), but at a fixed filename so a future
    Flutter (or any other) client app has one stable path to read
    "the latest session" from.
    """
    path = _write_json(EXPORTS_DIR, "latest_session.json", summary)
    print(f"Flutter-ready export saved to {path}")
    return path
