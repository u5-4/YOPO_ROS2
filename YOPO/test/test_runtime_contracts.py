import math
import unittest

from runtime_contracts import (
    ContractViolation,
    PlannerStateAdapter,
    SafeCommandLimiter,
    depth_matches_state,
    limit_yaw,
    odom_velocity_to_world,
    rotate_body_to_world,
    state_is_fresh,
    vector_norm,
)


class PlannerStateAdapterTest(unittest.TestCase):

    def make_adapter(self, velocity_frame='world'):
        return PlannerStateAdapter('map', 'base_link', velocity_frame)

    def adapt(self, adapter, **overrides):
        values = dict(
            stamp_ns=1_000_000_000,
            received_steady_ns=5_000_000_000,
            now_ros_ns=1_010_000_000,
            parent_frame='map',
            child_frame='base_link',
            position=(1.0, 2.0, 3.0),
            orientation_xyzw=(0.0, 0.0, 0.0, 1.0),
            linear_velocity=(0.1, 0.2, 0.3),
        )
        values.update(overrides)
        return adapter.adapt(**values)

    def test_world_velocity_is_not_rotated(self):
        q_yaw_90 = (0.0, 0.0, math.sqrt(0.5), math.sqrt(0.5))
        state = self.adapt(
            self.make_adapter('world'), orientation_xyzw=q_yaw_90,
            linear_velocity=(1.0, 0.0, 0.0))
        self.assertEqual(state.velocity_world, (1.0, 0.0, 0.0))

    def test_body_velocity_uses_full_quaternion(self):
        q_yaw_90 = (0.0, 0.0, math.sqrt(0.5), math.sqrt(0.5))
        state = self.adapt(
            self.make_adapter('body'), orientation_xyzw=q_yaw_90,
            linear_velocity=(1.0, 0.0, 0.0))
        self.assertAlmostEqual(state.velocity_world[0], 0.0, places=12)
        self.assertAlmostEqual(state.velocity_world[1], 1.0, places=12)
        self.assertAlmostEqual(state.velocity_world[2], 0.0, places=12)

    def test_rejects_bad_frames_and_source_times(self):
        cases = (
            ('PARENT_FRAME_MISMATCH', {'parent_frame': ''}),
            ('CHILD_FRAME_MISMATCH', {'child_frame': ''}),
            ('ZERO_SOURCE_STAMP', {'stamp_ns': 0}),
            ('SOURCE_STALE', {'now_ros_ns': 1_300_000_000}),
            ('SOURCE_IN_FUTURE', {'now_ros_ns': 900_000_000}),
        )
        for reason, overrides in cases:
            with self.subTest(reason=reason):
                with self.assertRaisesRegex(ContractViolation, reason):
                    self.adapt(self.make_adapter(), **overrides)

    def test_rejects_duplicate_stamp(self):
        adapter = self.make_adapter()
        self.adapt(adapter)
        with self.assertRaisesRegex(ContractViolation, 'NONMONOTONIC_SOURCE_STAMP'):
            self.adapt(adapter)

    def test_depth_and_receipt_freshness_are_independent(self):
        state = self.adapt(self.make_adapter())
        self.assertTrue(state_is_fresh(state, 5_100_000_000, 0.20))
        self.assertFalse(state_is_fresh(state, 5_300_000_000, 0.20))
        self.assertTrue(depth_matches_state(state, 1_150_000_000, 0.20))
        self.assertFalse(depth_matches_state(state, 1_250_000_000, 0.20))


class SafeCommandLimiterTest(unittest.TestCase):

    def test_vector_speed_and_position_step_are_hard_limited(self):
        limiter = SafeCommandLimiter(0.3, 0.3)
        limiter.reset((0.0, 0.0, 0.0))
        previous = limiter.position
        for _ in range(1000):
            command = limiter.step((10.0, 10.0, 10.0), 0.02)
            self.assertLessEqual(vector_norm(command.velocity), 0.3 + 1.0e-12)
            step = tuple(a - b for a, b in zip(command.position, previous))
            self.assertLessEqual(vector_norm(step), 0.3 * 0.02 + 1.0e-12)
            self.assertLessEqual(vector_norm(command.acceleration), 0.3 + 1.0e-12)
            previous = command.position

    def test_diagonal_input_is_limited_by_norm_not_component(self):
        limiter = SafeCommandLimiter(0.5, 100.0)
        limiter.reset((0.0, 0.0, 0.0))
        command = limiter.step((1.0, 1.0, 1.0), 0.02)
        self.assertAlmostEqual(vector_norm(command.velocity), 0.5, places=12)

    def test_absolute_limit_cannot_be_configured_higher(self):
        with self.assertRaisesRegex(ValueError, r'\(0, 0.5\]'):
            SafeCommandLimiter(0.5001, 0.3)

    def test_initial_overspeed_and_bad_dt_are_rejected(self):
        limiter = SafeCommandLimiter(0.3, 0.3)
        with self.assertRaisesRegex(ContractViolation, 'INITIAL_SPEED_EXCEEDS_LIMIT'):
            limiter.reset((0.0, 0.0, 0.0), (0.31, 0.0, 0.0))
        limiter.reset((0.0, 0.0, 0.0))
        with self.assertRaisesRegex(ContractViolation, 'CONTROL_TIME_STEP_VIOLATION'):
            limiter.step((1.0, 0.0, 0.0), 0.11)

    def test_yaw_rate_has_an_absolute_limit(self):
        yaw, yaw_rate = limit_yaw(0.0, math.pi, 0.02, 0.3)
        self.assertAlmostEqual(abs(yaw_rate), 0.3, places=12)
        self.assertAlmostEqual(abs(yaw), 0.006, places=12)


class QuaternionTest(unittest.TestCase):

    def test_roll_rotation_is_three_dimensional(self):
        q_roll_90 = (math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5))
        rotated = rotate_body_to_world(q_roll_90, (0.0, 1.0, 0.0))
        self.assertAlmostEqual(rotated[0], 0.0, places=12)
        self.assertAlmostEqual(rotated[1], 0.0, places=12)
        self.assertAlmostEqual(rotated[2], 1.0, places=12)


class OdomProfileTest(unittest.TestCase):

    def test_standard_odometry_child_velocity_is_rotated_to_world(self):
        q_yaw_90 = (0.0, 0.0, math.sqrt(0.5), math.sqrt(0.5))
        velocity = odom_velocity_to_world(
            'standard_odometry_child_velocity', q_yaw_90, (1.0, 0.0, 0.0))
        self.assertAlmostEqual(velocity[0], 0.0, places=12)
        self.assertAlmostEqual(velocity[1], 1.0, places=12)
        self.assertAlmostEqual(velocity[2], 0.0, places=12)

    def test_world_velocity_profile_is_not_rotated(self):
        q_yaw_90 = (0.0, 0.0, math.sqrt(0.5), math.sqrt(0.5))
        velocity = odom_velocity_to_world(
            'mavros_local_position_2_14_world_velocity',
            q_yaw_90,
            (1.0, 0.0, 0.0),
        )
        self.assertEqual(velocity, (1.0, 0.0, 0.0))

    def test_unknown_profile_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'versioned velocity contract'):
            odom_velocity_to_world(
                'unconfigured', (0.0, 0.0, 0.0, 1.0), (0.0, 0.0, 0.0))


if __name__ == '__main__':
    unittest.main()
