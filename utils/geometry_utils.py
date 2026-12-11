"""
utils/geometry_utils.py
==========================
The vector math behind SmartGuard AI's angle calculations.

WHY ANGLES MATTER IN SPORTS BIOMECHANICS
-----------------------------------------
Coaches and sports scientists describe technique in terms of joint
angles because angles are scale- and distance-independent -- a knee
bent to 90 degrees is 90 degrees whether the camera is close or far
away, and whether the athlete is tall or short. Raw pixel distances
between joints change with camera distance and body size, but angles
don't, which is exactly why they're the standard language for
describing things like knee flexion, hip extension, or torso lean.
That's also why SmartGuard AI converts raw landmark coordinates into
angles before generating any coaching feedback.

THE DOT PRODUCT METHOD
-----------------------
To find the angle at a joint (the "vertex"), we need the angle between
two vectors that start at that joint and point toward its two
neighboring joints. For a knee angle, the vertex is the knee, and the
two vectors point toward the hip and the ankle.

The dot product of two vectors relates to the angle between them by:

    a . b = |a| * |b| * cos(theta)

Rearranging for theta (the angle we want):

    theta = arccos( (a . b) / (|a| * |b|) )

where:
    a . b      = the dot product (sum of element-wise products)
    |a|, |b|   = the magnitudes (lengths) of each vector
    arccos     = inverse cosine, converts the ratio back into an angle

This works in 2D using just (x, y) pixel coordinates -- which is what
SmartGuard AI uses for now. It's a simplification: a true 3D
biomechanical angle would also use MediaPipe's z-coordinate (depth),
but the 2D approximation is standard practice in real-time camera-based
coaching tools and is accurate enough to drive useful feedback.
"""

import numpy as np

# Segments shorter than this (in the same units as the input coordinates)
# are treated as degenerate. In pixel coordinates this is well below one pixel.
MIN_SEGMENT_LENGTH = 1e-6


def calculate_angle(point_a, point_b, point_c):
    """
    Calculates the angle (in degrees) at point_b, between the lines
    point_b->point_a and point_b->point_c.

    Parameters
    ----------
    point_a, point_b, point_c : tuple of (x, y)
        Pixel (or normalized) coordinates. point_b is the VERTEX --
        the joint where the angle is actually measured. For a knee
        angle, point_a=hip, point_b=knee, point_c=ankle.

    Returns
    -------
    float or None
        The angle in degrees (0-180), or None if either segment has zero
        length or a coordinate is not finite, i.e. the angle is undefined.
    """
    a = np.array(point_a, dtype=float)
    b = np.array(point_b, dtype=float)
    c = np.array(point_c, dtype=float)

    # Build two vectors that both start at the vertex (b) and point
    # outward to the other two joints. Subtracting coordinates gives
    # us a vector: "how far and in what direction is a, relative to b".
    vector_ba = a - b
    vector_bc = c - b

    # np.dot() computes the dot product: sum(vector_ba[i] * vector_bc[i]).
    # np.linalg.norm() computes a vector's magnitude (length):
    # sqrt(x^2 + y^2).
    # If either segment has (near-)zero length -- two landmarks on the same
    # pixel, a detection glitch, or a missing joint mapped to (0, 0) -- the
    # angle is undefined. Return None so callers skip it, instead of
    # inventing a value (dividing by zero + epsilon used to give 90 degrees).
    norm_ba = np.linalg.norm(vector_ba)
    norm_bc = np.linalg.norm(vector_bc)
    if not (np.isfinite(norm_ba) and np.isfinite(norm_bc)) or norm_ba < MIN_SEGMENT_LENGTH or norm_bc < MIN_SEGMENT_LENGTH:
        return None

    cosine_angle = np.dot(vector_ba, vector_bc) / (norm_ba * norm_bc)

    # Floating-point rounding can occasionally push cosine_angle very
    # slightly outside the valid range [-1, 1] (e.g. 1.0000000002),
    # which would make arccos() return NaN. np.clip() forces it back
    # into the valid range first.
    cosine_angle = np.clip(cosine_angle, -1.0, 1.0)

    # arccos() gives the angle in radians; np.degrees() converts that
    # to the more familiar 0-180 degree scale.
    return float(np.degrees(np.arccos(cosine_angle)))


def get_midpoint(point_1, point_2):
    """
    Returns the midpoint between two (x, y) points -- used, for example,
    to find the center between the left and right shoulder, or left
    and right hip, when analyzing whole-torso posture rather than one
    side of the body.
    """
    return ((point_1[0] + point_2[0]) / 2, (point_1[1] + point_2[1]) / 2)


def vertical_reference_point(point, offset=100):
    """
    Returns a point directly ABOVE the given point, by `offset` pixels.
    In image coordinates, y increases DOWNWARD, so "above" means
    subtracting from y, not adding.

    This is a small trick: to measure how far a body segment leans
    away from vertical, we calculate_angle() between this artificial
    "straight up" point, the real joint, and whatever segment we're
    checking the lean of (e.g. the shoulder, when checking torso lean
    relative to the hip).
    """
    return (point[0], point[1] - offset)
