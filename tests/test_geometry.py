import math

import pytest

from utils.geometry_utils import calculate_angle, get_midpoint, vertical_reference_point


@pytest.mark.parametrize(
    "a,b,c,expected",
    [
        ((1, 0), (0, 0), (0, 1), 90.0),
        ((0, 0), (1, 0), (2, 0), 180.0),
        ((2, 0), (0, 0), (1, 0), 0.0),
        ((1, 0), (0, 0), (1, 1), 45.0),
        ((1, 0), (0, 0), (-1, 1), 135.0),
        ((1, 0), (0, 0), (0.5, math.sqrt(3) / 2), 60.0),
    ],
)
def test_known_angles(a, b, c, expected):
    assert calculate_angle(a, b, c) == pytest.approx(expected, abs=1e-9)


def test_straight_line_is_exactly_180():
    """Regression (SG-2): the old epsilon made a straight line measure 179.92 deg."""
    assert calculate_angle((0, 0), (1, 0), (2, 0)) == pytest.approx(180.0, abs=1e-9)


def test_angle_is_scale_and_translation_invariant():
    base = calculate_angle((100, 200), (150, 260), (140, 360))
    scaled = calculate_angle((1000, 2000), (1500, 2600), (1400, 3600))
    shifted = calculate_angle((110, 210), (160, 270), (150, 370))
    assert base == pytest.approx(scaled) == pytest.approx(shifted)


def test_angle_is_symmetric():
    assert calculate_angle((3, 1), (0, 0), (1, 4)) == pytest.approx(calculate_angle((1, 4), (0, 0), (3, 1)))


@pytest.mark.parametrize(
    "a,b,c",
    [
        ((1, 1), (1, 1), (2, 2)),  # first segment has zero length
        ((0, 0), (5, 5), (5, 5)),  # second segment has zero length
        ((3, 3), (3, 3), (3, 3)),  # all coincident
        ((float("nan"), 0), (0, 0), (1, 1)),
        ((float("inf"), 0), (0, 0), (1, 1)),
    ],
)
def test_degenerate_input_returns_none(a, b, c):
    """Regression (SG-1): degenerate input used to return a plausible 90 degrees."""
    assert calculate_angle(a, b, c) is None


def test_result_is_plain_float():
    assert type(calculate_angle((1, 0), (0, 0), (0, 1))) is float


def test_midpoint_and_vertical_reference():
    assert get_midpoint((0, 0), (10, 20)) == (5, 10)
    # image y grows downward, so "above" has a smaller y
    assert vertical_reference_point((50, 200)) == (50, 100)
    assert vertical_reference_point((50, 200), offset=30) == (50, 170)
