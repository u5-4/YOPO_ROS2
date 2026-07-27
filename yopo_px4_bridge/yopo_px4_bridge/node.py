import math
import time

import rclpy
from geometry_msgs.msg import PoseStamped, TwistStamped
from mavros_msgs.msg import State
from nav_msgs.msg import Odometry
from quadrotor_msgs.msg import PositionCommand
from rclpy.node import Node

from runtime_contracts import (
    ContractViolation,
    SafeCommandLimiter,
    limit_yaw,
    vector_norm,
)


def finite_vector(values):
    values = tuple(float(value) for value in values)
    return values if len(values) == 3 and all(math.isfinite(value) for value in values) else None


def normalized_quaternion(message):
    values = (message.x, message.y, message.z, message.w)
    if not all(math.isfinite(value) for value in values):
        return None
    norm = math.sqrt(sum(value * value for value in values))
    if norm < 1.0e-9 or abs(norm - 1.0) > 0.001:
        return None
    return tuple(value / norm for value in values)


def yaw_from_quaternion(quaternion):
    x, y, z, w = quaternion
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def set_quaternion_from_yaw(message, yaw):
    message.x = 0.0
    message.y = 0.0
    message.z = math.sin(0.5 * yaw)
    message.w = math.cos(0.5 * yaw)


class LowSpeedPositionBridge(Node):

    def __init__(self):
        super().__init__('yopo_px4_bridge')
        self.declare_parameter('input_topic', '/yopo_net/safe_position_command')
        self.declare_parameter('shadow_topic', '/yopo_net/px4_setpoint_shadow')
        self.declare_parameter('mavros_output_topic', '/mavros/setpoint_position/local')
        self.declare_parameter('odom_topic', '/mavros/local_position/odom')
        self.declare_parameter(
            'velocity_local_topic', '/mavros/local_position/velocity_local')
        self.declare_parameter('mavros_state_topic', '/mavros/state')
        self.declare_parameter('expected_frame', 'map')
        self.declare_parameter('expected_child_frame', 'base_link')
        self.declare_parameter('expected_input_node', '/yopo_net')
        self.declare_parameter('mavros_output_enabled', False)
        self.declare_parameter('speed_limit_mps', 0.30)
        self.declare_parameter('acceleration_limit_mps2', 0.30)
        self.declare_parameter('yaw_rate_limit_radps', 0.30)
        self.declare_parameter('publish_rate_hz', 20.0)
        self.declare_parameter('command_timeout_sec', 0.10)
        self.declare_parameter('state_timeout_sec', 0.20)
        self.declare_parameter('mavros_state_timeout_sec', 2.0)
        self.declare_parameter('future_tolerance_sec', 0.02)
        self.declare_parameter('maximum_timer_dt_sec', 0.15)

        self.input_topic = str(self.get_parameter('input_topic').value)
        self.shadow_topic = str(self.get_parameter('shadow_topic').value)
        self.output_topic = str(self.get_parameter('mavros_output_topic').value)
        self.expected_frame = str(self.get_parameter('expected_frame').value)
        self.expected_child_frame = str(
            self.get_parameter('expected_child_frame').value)
        self.expected_input_node = str(
            self.get_parameter('expected_input_node').value)
        self.output_enabled = bool(
            self.get_parameter('mavros_output_enabled').value)
        self.speed_limit = float(self.get_parameter('speed_limit_mps').value)
        self.acceleration_limit = float(
            self.get_parameter('acceleration_limit_mps2').value)
        self.yaw_rate_limit = float(
            self.get_parameter('yaw_rate_limit_radps').value)
        publish_rate = float(self.get_parameter('publish_rate_hz').value)
        self.command_timeout_ns = int(
            float(self.get_parameter('command_timeout_sec').value) * 1.0e9)
        self.state_timeout_ns = int(
            float(self.get_parameter('state_timeout_sec').value) * 1.0e9)
        self.mavros_state_timeout_ns = int(
            float(self.get_parameter('mavros_state_timeout_sec').value) * 1.0e9)
        self.future_tolerance_ns = int(
            float(self.get_parameter('future_tolerance_sec').value) * 1.0e9)
        maximum_dt = float(self.get_parameter('maximum_timer_dt_sec').value)
        if (publish_rate < 10.0 or self.command_timeout_ns <= 0 or
                self.state_timeout_ns <= 0 or self.mavros_state_timeout_ns <= 0):
            raise ValueError('invalid bridge timing contract')

        self.limiter = SafeCommandLimiter(
            self.speed_limit, self.acceleration_limit, maximum_dt)
        limit_yaw(0.0, 0.0, 1.0 / publish_rate, self.yaw_rate_limit)

        self.latest_command = None
        self.latest_command_stamp_ns = None
        self.latest_command_received_ns = None
        self.odom_position = None
        self.odom_orientation = None
        self.odom_received_ns = None
        self.last_odom_stamp_ns = None
        self.local_velocity = None
        self.velocity_received_ns = None
        self.last_velocity_stamp_ns = None
        self.connected = False
        self.armed = False
        self.mode = ''
        self.state_received_ns = None
        self.stream_mode = None
        self.last_tick_ns = None
        self.last_yaw = None
        self.last_warning_ns = 0

        self.shadow_publisher = self.create_publisher(
            PoseStamped, self.shadow_topic, 10)
        self.output_publisher = None
        if self.output_enabled:
            self.output_publisher = self.create_publisher(
                PoseStamped, self.output_topic, 10)

        self.command_subscription = self.create_subscription(
            PositionCommand, self.input_topic, self.command_callback, 10)
        self.odom_subscription = self.create_subscription(
            Odometry, str(self.get_parameter('odom_topic').value),
            self.odom_callback, 10)
        self.velocity_subscription = self.create_subscription(
            TwistStamped, str(self.get_parameter('velocity_local_topic').value),
            self.velocity_callback, 10)
        self.state_subscription = self.create_subscription(
            State, str(self.get_parameter('mavros_state_topic').value),
            self.state_callback, 10)
        self.timer = self.create_timer(1.0 / publish_rate, self.publish_setpoint)

        mode = 'MAVROS_ENABLED' if self.output_enabled else 'SHADOW_ONLY'
        self.get_logger().warning(
            f'PX4 low-speed bridge ready: {mode}; vector_speed_limit='
            f'{self.speed_limit:.3f} m/s; bridge never arms or changes mode')

    def warn(self, reason):
        now = time.monotonic_ns()
        if now - self.last_warning_ns > 1_000_000_000:
            self.get_logger().warning(reason)
            self.last_warning_ns = now

    def command_callback(self, message):
        stamp = message.header.stamp.sec * 1_000_000_000 + message.header.stamp.nanosec
        source_age = self.get_clock().now().nanoseconds - stamp
        position = finite_vector(
            (message.position.x, message.position.y, message.position.z))
        velocity = finite_vector(
            (message.velocity.x, message.velocity.y, message.velocity.z))
        acceleration = finite_vector((
            message.acceleration.x,
            message.acceleration.y,
            message.acceleration.z,
        ))
        accepted_flags = (
            message.TRAJECTORY_STATUS_READY,
            message.TRAJECTORY_STATUS_COMPLETED,
        )
        if message.header.frame_id != self.expected_frame:
            self.warn('Rejecting YOPO command: frame mismatch')
            return
        if (stamp <= 0 or source_age > self.command_timeout_ns or
                source_age < -self.future_tolerance_ns or
                (self.latest_command_stamp_ns is not None and
                 stamp <= self.latest_command_stamp_ns)):
            self.warn('Rejecting YOPO command: invalid/stale/nonmonotonic stamp')
            return
        if position is None or velocity is None or acceleration is None:
            self.warn('Rejecting YOPO command: nonfinite state')
            return
        if (vector_norm(velocity) > self.speed_limit + 1.0e-6 or
                vector_norm(acceleration) > self.acceleration_limit + 1.0e-6):
            self.warn('Rejecting YOPO command: speed or acceleration limit exceeded')
            return
        if not math.isfinite(message.yaw) or not math.isfinite(message.yaw_dot):
            self.warn('Rejecting YOPO command: nonfinite yaw')
            return
        if abs(message.yaw_dot) > self.yaw_rate_limit + 1.0e-6:
            self.warn('Rejecting YOPO command: yaw-rate limit exceeded')
            return
        if message.trajectory_flag not in accepted_flags:
            self.warn('Rejecting YOPO command: trajectory is not ready/complete')
            return
        self.latest_command = (position, float(message.yaw))
        self.latest_command_stamp_ns = stamp
        self.latest_command_received_ns = time.monotonic_ns()

    def odom_callback(self, message):
        if (message.header.frame_id != self.expected_frame or
                message.child_frame_id != self.expected_child_frame):
            self.warn('Rejecting bridge odometry: frame mismatch')
            return
        stamp = message.header.stamp.sec * 1_000_000_000 + message.header.stamp.nanosec
        source_age = self.get_clock().now().nanoseconds - stamp
        if (stamp <= 0 or source_age > self.state_timeout_ns or
                source_age < -self.future_tolerance_ns or
                (self.last_odom_stamp_ns is not None and
                 stamp <= self.last_odom_stamp_ns)):
            self.warn('Rejecting bridge odometry: invalid source stamp')
            return
        position = finite_vector((
            message.pose.pose.position.x,
            message.pose.pose.position.y,
            message.pose.pose.position.z,
        ))
        orientation = normalized_quaternion(message.pose.pose.orientation)
        if position is None or orientation is None:
            self.warn('Rejecting bridge odometry: invalid pose')
            return
        self.odom_position = position
        self.odom_orientation = orientation
        self.odom_received_ns = time.monotonic_ns()
        self.last_odom_stamp_ns = stamp

    def velocity_callback(self, message):
        stamp = message.header.stamp.sec * 1_000_000_000 + message.header.stamp.nanosec
        source_age = self.get_clock().now().nanoseconds - stamp
        velocity = finite_vector((
            message.twist.linear.x,
            message.twist.linear.y,
            message.twist.linear.z,
        ))
        if (message.header.frame_id != self.expected_frame or velocity is None or
                stamp <= 0 or source_age > self.state_timeout_ns or
                source_age < -self.future_tolerance_ns or
                (self.last_velocity_stamp_ns is not None and
                 stamp <= self.last_velocity_stamp_ns)):
            self.warn('Rejecting local velocity: frame mismatch or invalid vector')
            return
        self.local_velocity = velocity
        self.velocity_received_ns = time.monotonic_ns()
        self.last_velocity_stamp_ns = stamp

    def state_callback(self, message):
        self.connected = bool(message.connected)
        self.armed = bool(message.armed)
        self.mode = str(message.mode)
        self.state_received_ns = time.monotonic_ns()

    def source_is_unique(self):
        publishers = self.get_publishers_info_by_topic(self.input_topic)
        names = [
            (info.node_namespace.rstrip('/') + '/' + info.node_name).replace('//', '/')
            for info in publishers
        ]
        return len(names) == 1 and names[0] == self.expected_input_node

    def output_is_unique(self):
        if not self.output_enabled:
            return True
        publishers = self.get_publishers_info_by_topic(self.output_topic)
        return len(publishers) == 1 and publishers[0].node_name == self.get_name()

    def inputs_are_fresh(self, now_ns):
        stamps = (
            (self.latest_command_received_ns, self.command_timeout_ns),
            (self.odom_received_ns, self.state_timeout_ns),
            (self.velocity_received_ns, self.state_timeout_ns),
            (self.state_received_ns, self.mavros_state_timeout_ns),
        )
        return all(
            stamp is not None and 0 <= now_ns - stamp <= timeout
            for stamp, timeout in stamps
        )

    def reset_following(self):
        self.stream_mode = None
        self.last_tick_ns = None
        self.last_yaw = None

    def make_pose(self, position, yaw=None, orientation=None):
        message = PoseStamped()
        message.header.stamp = self.get_clock().now().to_msg()
        message.header.frame_id = self.expected_frame
        message.pose.position.x, message.pose.position.y, message.pose.position.z = position
        if orientation is not None:
            (message.pose.orientation.x, message.pose.orientation.y,
             message.pose.orientation.z, message.pose.orientation.w) = orientation
        else:
            set_quaternion_from_yaw(message.pose.orientation, yaw)
        return message

    def publish_message(self, message):
        self.shadow_publisher.publish(message)
        if self.output_publisher is not None:
            self.output_publisher.publish(message)

    def publish_setpoint(self):
        now_ns = time.monotonic_ns()
        if not self.inputs_are_fresh(now_ns):
            self.reset_following()
            return
        if not self.source_is_unique():
            self.warn('Setpoint blocked: YOPO command publisher is not unique/expected')
            self.reset_following()
            return
        if not self.output_is_unique():
            self.warn('Setpoint blocked: MAVROS output has another publisher')
            self.reset_following()
            return
        if self.output_enabled and not self.connected:
            self.reset_following()
            return

        follow_command = not self.output_enabled or (self.armed and self.mode == 'OFFBOARD')
        if not follow_command:
            if vector_norm(self.local_velocity) > self.speed_limit + 1.0e-6:
                self.warn('Hold prestream blocked: measured speed exceeds limit')
                self.reset_following()
                return
            if self.stream_mode != 'hold':
                try:
                    self.limiter.reset(self.odom_position, self.local_velocity)
                except ContractViolation as exc:
                    self.warn(f'Hold prestream blocked: {exc.reason}')
                    self.reset_following()
                    return
                self.last_yaw = yaw_from_quaternion(self.odom_orientation)
                self.last_tick_ns = now_ns
                self.stream_mode = 'hold'
                self.publish_message(self.make_pose(
                    self.limiter.position, yaw=self.last_yaw))
                return
            dt_sec = (now_ns - self.last_tick_ns) * 1.0e-9
            self.last_tick_ns = now_ns
            try:
                limited = self.limiter.step(self.odom_position, dt_sec)
                yaw, _ = limit_yaw(
                    self.last_yaw,
                    yaw_from_quaternion(self.odom_orientation),
                    dt_sec,
                    self.yaw_rate_limit,
                )
            except (ContractViolation, ValueError) as exc:
                self.warn(f'Hold prestream blocked: {exc}')
                self.reset_following()
                return
            self.last_yaw = yaw
            self.publish_message(self.make_pose(limited.position, yaw=yaw))
            return

        if self.stream_mode != 'follow':
            try:
                self.limiter.reset(self.odom_position, self.local_velocity)
            except ContractViolation as exc:
                self.warn(f'Setpoint blocked: {exc.reason}')
                return
            self.last_yaw = yaw_from_quaternion(self.odom_orientation)
            self.last_tick_ns = now_ns
            self.stream_mode = 'follow'
            return

        dt_sec = (now_ns - self.last_tick_ns) * 1.0e-9
        self.last_tick_ns = now_ns
        target_position, target_yaw = self.latest_command
        try:
            limited = self.limiter.step(target_position, dt_sec)
            yaw, _ = limit_yaw(
                self.last_yaw, target_yaw, dt_sec, self.yaw_rate_limit)
        except (ContractViolation, ValueError) as exc:
            self.warn(f'Setpoint blocked: {exc}')
            self.reset_following()
            return
        self.last_yaw = yaw
        self.publish_message(self.make_pose(limited.position, yaw=yaw))


def main(args=None):
    rclpy.init(args=args)
    node = LowSpeedPositionBridge()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
