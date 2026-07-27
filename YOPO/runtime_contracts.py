"""Pure runtime contracts shared by the YOPO node and PX4 bridge."""

from dataclasses import dataclass
import math


ABSOLUTE_TRANSLATIONAL_SPEED_LIMIT_MPS = 0.5
ABSOLUTE_YAW_RATE_LIMIT_RADPS = 0.5
ODOM_PROFILE_VELOCITY_FRAMES = {
    'mavros_local_position_2_14_world_velocity': 'world',
    'standard_odometry_child_velocity': 'body',
}


class ContractViolation(ValueError):
    """Raised when an input cannot satisfy a runtime contract."""

    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


def _vector3(values, reason):
    values = tuple(float(value) for value in values)
    if len(values) != 3 or not all(math.isfinite(value) for value in values):
        raise ContractViolation(reason)
    return values


def _quaternion(values):
    values = tuple(float(value) for value in values)
    if len(values) != 4 or not all(math.isfinite(value) for value in values):
        raise ContractViolation('INVALID_ORIENTATION')
    norm = math.sqrt(sum(value * value for value in values))
    if norm < 1.0e-9:
        raise ContractViolation('INVALID_ORIENTATION')
    return tuple(value / norm for value in values), norm


def vector_norm(vector):
    return math.sqrt(sum(value * value for value in vector))


def clamp_vector_norm(vector, maximum):
    vector = _vector3(vector, 'NONFINITE_VECTOR')
    norm = vector_norm(vector)
    if norm <= maximum or norm == 0.0:
        return vector
    scale = maximum / norm
    return tuple(value * scale for value in vector)


def rotate_body_to_world(quaternion_xyzw, vector_body):
    """Rotate a vector by q_world_from_body without requiring NumPy/SciPy."""
    (qx, qy, qz, qw), _ = _quaternion(quaternion_xyzw)
    vx, vy, vz = _vector3(vector_body, 'INVALID_LINEAR_VELOCITY')

    tx = 2.0 * (qy * vz - qz * vy)
    ty = 2.0 * (qz * vx - qx * vz)
    tz = 2.0 * (qx * vy - qy * vx)
    return (
        vx + qw * tx + qy * tz - qz * ty,
        vy + qw * ty + qz * tx - qx * tz,
        vz + qw * tz + qx * ty - qy * tx,
    )


def velocity_frame_for_odom_profile(profile):
    try:
        return ODOM_PROFILE_VELOCITY_FRAMES[str(profile)]
    except KeyError as exc:
        raise ValueError(
            'odom_profile must explicitly select a versioned velocity contract') from exc


def odom_velocity_to_world(profile, quaternion_xyzw, linear_velocity):
    velocity_frame = velocity_frame_for_odom_profile(profile)
    if velocity_frame == 'body':
        return rotate_body_to_world(quaternion_xyzw, linear_velocity)
    return _vector3(linear_velocity, 'INVALID_LINEAR_VELOCITY')


@dataclass(frozen=True)
class PlannerState:
    stamp_ns: int
    received_steady_ns: int
    position_world: tuple
    orientation_world_from_body_xyzw: tuple
    velocity_world: tuple


class PlannerStateAdapter:
    """Validate one odometry profile and expose only YOPO's internal semantics."""

    def __init__(
            self, expected_parent_frame, expected_child_frame, velocity_frame,
            max_source_age_sec=0.20, future_tolerance_sec=0.02,
            quaternion_norm_tolerance=0.001):
        if not expected_parent_frame or not expected_child_frame:
            raise ValueError('expected odometry frames must be non-empty')
        if velocity_frame not in ('world', 'body'):
            raise ValueError('velocity_frame must be explicitly world or body')
        if max_source_age_sec <= 0.0 or future_tolerance_sec < 0.0:
            raise ValueError('invalid odometry timing contract')
        if quaternion_norm_tolerance <= 0.0:
            raise ValueError('quaternion_norm_tolerance must be positive')
        self.expected_parent_frame = expected_parent_frame
        self.expected_child_frame = expected_child_frame
        self.velocity_frame = velocity_frame
        self.max_source_age_ns = int(max_source_age_sec * 1.0e9)
        self.future_tolerance_ns = int(future_tolerance_sec * 1.0e9)
        self.quaternion_norm_tolerance = quaternion_norm_tolerance
        self.last_stamp_ns = None

    def adapt(
            self, *, stamp_ns, received_steady_ns, now_ros_ns, parent_frame,
            child_frame, position, orientation_xyzw, linear_velocity):
        stamp_ns = int(stamp_ns)
        if stamp_ns <= 0:
            raise ContractViolation('ZERO_SOURCE_STAMP')
        if self.last_stamp_ns is not None and stamp_ns <= self.last_stamp_ns:
            raise ContractViolation('NONMONOTONIC_SOURCE_STAMP')
        if parent_frame != self.expected_parent_frame:
            raise ContractViolation('PARENT_FRAME_MISMATCH')
        if child_frame != self.expected_child_frame:
            raise ContractViolation('CHILD_FRAME_MISMATCH')

        source_age_ns = int(now_ros_ns) - stamp_ns
        if source_age_ns > self.max_source_age_ns:
            raise ContractViolation('SOURCE_STALE')
        if source_age_ns < -self.future_tolerance_ns:
            raise ContractViolation('SOURCE_IN_FUTURE')

        position_world = _vector3(position, 'INVALID_POSITION')
        orientation, quaternion_norm = _quaternion(orientation_xyzw)
        if abs(quaternion_norm - 1.0) > self.quaternion_norm_tolerance:
            raise ContractViolation('QUATERNION_NORM_VIOLATION')
        velocity = _vector3(linear_velocity, 'INVALID_LINEAR_VELOCITY')
        if self.velocity_frame == 'body':
            velocity = rotate_body_to_world(orientation, velocity)

        self.last_stamp_ns = stamp_ns
        return PlannerState(
            stamp_ns=stamp_ns,
            received_steady_ns=int(received_steady_ns),
            position_world=position_world,
            orientation_world_from_body_xyzw=orientation,
            velocity_world=velocity,
        )


def state_is_fresh(state, now_steady_ns, timeout_sec):
    if state is None:
        return False
    age_ns = int(now_steady_ns) - state.received_steady_ns
    return 0 <= age_ns <= int(timeout_sec * 1.0e9)


def depth_matches_state(state, depth_stamp_ns, maximum_skew_sec):
    if state is None or int(depth_stamp_ns) <= 0:
        return False
    return abs(int(depth_stamp_ns) - state.stamp_ns) <= int(maximum_skew_sec * 1.0e9)


@dataclass(frozen=True)
class LimitedCommand:
    position: tuple
    velocity: tuple
    acceleration: tuple


class SafeCommandLimiter:
    """Reconstruct a reference whose position steps and vector speed are bounded."""

    def __init__(self, speed_limit_mps, acceleration_limit_mps2, maximum_dt_sec=0.10):
        speed_limit_mps = float(speed_limit_mps)
        acceleration_limit_mps2 = float(acceleration_limit_mps2)
        maximum_dt_sec = float(maximum_dt_sec)
        if not 0.0 < speed_limit_mps <= ABSOLUTE_TRANSLATIONAL_SPEED_LIMIT_MPS:
            raise ValueError('speed limit must be in (0, 0.5] m/s')
        if acceleration_limit_mps2 <= 0.0 or maximum_dt_sec <= 0.0:
            raise ValueError('acceleration limit and maximum dt must be positive')
        self.speed_limit = speed_limit_mps
        self.acceleration_limit = acceleration_limit_mps2
        self.maximum_dt = maximum_dt_sec
        self.position = None
        self.velocity = None

    def reset(self, position, velocity=(0.0, 0.0, 0.0)):
        position = _vector3(position, 'INVALID_LIMITER_POSITION')
        velocity = _vector3(velocity, 'INVALID_LIMITER_VELOCITY')
        if vector_norm(velocity) > self.speed_limit + 1.0e-9:
            raise ContractViolation('INITIAL_SPEED_EXCEEDS_LIMIT')
        self.position = position
        self.velocity = velocity

    def step(self, target_position, dt_sec):
        if self.position is None:
            raise ContractViolation('LIMITER_NOT_INITIALIZED')
        dt_sec = float(dt_sec)
        if not math.isfinite(dt_sec) or not 0.0 < dt_sec <= self.maximum_dt:
            raise ContractViolation('CONTROL_TIME_STEP_VIOLATION')
        target_position = _vector3(target_position, 'INVALID_TARGET_POSITION')

        desired_velocity = tuple(
            (target - current) / dt_sec
            for target, current in zip(target_position, self.position))
        desired_velocity = clamp_vector_norm(desired_velocity, self.speed_limit)

        velocity_delta = tuple(
            desired - current
            for desired, current in zip(desired_velocity, self.velocity))
        velocity_delta = clamp_vector_norm(
            velocity_delta, self.acceleration_limit * dt_sec)
        safe_velocity = tuple(
            current + delta
            for current, delta in zip(self.velocity, velocity_delta))
        safe_velocity = clamp_vector_norm(safe_velocity, self.speed_limit)
        safe_position = tuple(
            current + velocity * dt_sec
            for current, velocity in zip(self.position, safe_velocity))
        safe_acceleration = tuple(
            (current - previous) / dt_sec
            for current, previous in zip(safe_velocity, self.velocity))

        self.position = safe_position
        self.velocity = safe_velocity
        return LimitedCommand(safe_position, safe_velocity, safe_acceleration)


def wrap_angle(angle):
    return (float(angle) + math.pi) % (2.0 * math.pi) - math.pi


def limit_yaw(previous_yaw, target_yaw, dt_sec, maximum_yaw_rate_radps):
    maximum_yaw_rate_radps = float(maximum_yaw_rate_radps)
    if not 0.0 < maximum_yaw_rate_radps <= ABSOLUTE_YAW_RATE_LIMIT_RADPS:
        raise ValueError('yaw rate limit must be in (0, 0.5] rad/s')
    maximum_step = maximum_yaw_rate_radps * float(dt_sec)
    delta = wrap_angle(float(target_yaw) - float(previous_yaw))
    delta = max(-maximum_step, min(maximum_step, delta))
    return wrap_angle(float(previous_yaw) + delta), delta / float(dt_sec)
