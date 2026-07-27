import math

from yopo_px4_bridge.node import (
    finite_vector,
    normalized_quaternion,
    set_quaternion_from_yaw,
    yaw_from_quaternion,
)


class Fields:
    x = 0.0
    y = 0.0
    z = 0.0
    w = 1.0


def test_nonfinite_vectors_are_rejected():
    assert finite_vector((1.0, 2.0, 3.0)) == (1.0, 2.0, 3.0)
    assert finite_vector((1.0, math.nan, 3.0)) is None


def test_quaternion_requires_unit_norm():
    message = Fields()
    assert normalized_quaternion(message) == (0.0, 0.0, 0.0, 1.0)
    message.w = 2.0
    assert normalized_quaternion(message) is None


def test_yaw_round_trip():
    message = Fields()
    set_quaternion_from_yaw(message, 0.7)
    assert abs(yaw_from_quaternion((message.x, message.y, message.z, message.w)) - 0.7) < 1.0e-12
