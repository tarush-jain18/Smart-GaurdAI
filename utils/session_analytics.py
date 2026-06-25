"""
utils/session_analytics.py
=============================
Tracks per-frame metrics (risk score, safety index, status) across an
entire session, then produces a single summary dict at the end -- the
basis for reports/session_report.json and the on-screen summary screen.
"""

import time

# Mirrors the bucket boundaries in utils/risk_engine.py, so "warning"
# and "high risk" frame counts here line up with the same score ranges
# used everywhere else in the project.
WARNING_RISK_THRESHOLD = 31
HIGH_RISK_THRESHOLD = 61


class SessionAnalytics:
    """
    Call add_frame_data() once per analyzed frame (skip frames where
    the session is paused -- see utils/phase_runner.py), then call
    generate_summary() once at the end of the session.
    """

    def __init__(self):
        self._risk_scores = []
        self._safety_indices = []
        self._warning_count = 0
        self._high_risk_count = 0
        self._start_time = time.time()

    def add_frame_data(self, risk_score=None, safety_index=None, status=None, **_ignored):
        """
        Records one frame's worth of metrics. Every argument is
        optional -- phases that don't compute a risk_score (e.g.
        Phase 4 or Phase 5) simply don't pass it, and this method
        just won't track that metric for the session.

        **_ignored absorbs any extra keyword arguments a phase's
        metrics dict might include in the future, so a phase's
        process_frame() is free to return extra context without
        this call breaking.
        """
        if risk_score is not None:
            self._risk_scores.append(risk_score)
            if risk_score > HIGH_RISK_THRESHOLD:
                self._high_risk_count += 1
            elif risk_score > WARNING_RISK_THRESHOLD:
                self._warning_count += 1

        if safety_index is not None:
            self._safety_indices.append(safety_index)

    def generate_summary(self):
        """
        Returns the session summary dict matching the format requested
        for reports/session_report.json:
            {
                "average_risk": int,
                "max_risk": int,
                "max_safety_index": int,
                "warnings": int,
                "high_risk_events": int,
                "duration_seconds": int,
                "overall_rating": "SAFE" | "WARNING" | "HIGH RISK",
            }
        """
        duration_seconds = round(time.time() - self._start_time)

        average_risk = round(sum(self._risk_scores) / len(self._risk_scores)) if self._risk_scores else 0
        max_risk = max(self._risk_scores) if self._risk_scores else 0
        max_safety_index = max(self._safety_indices) if self._safety_indices else 0

        # Overall rating uses whichever score this phase actually
        # tracked: Phase 7's safety index if present, otherwise the
        # plain CV risk score from Phases 6/8.
        rating_basis = max_safety_index if self._safety_indices else max_risk
        if rating_basis <= 30:
            overall_rating = "SAFE"
        elif rating_basis <= 60:
            overall_rating = "WARNING"
        else:
            overall_rating = "HIGH RISK"

        return {
            "average_risk": average_risk,
            "max_risk": max_risk,
            "max_safety_index": max_safety_index,
            "warnings": self._warning_count,
            "high_risk_events": self._high_risk_count,
            "duration_seconds": duration_seconds,
            "overall_rating": overall_rating,
        }
