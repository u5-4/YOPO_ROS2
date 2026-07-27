import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
import std_msgs.msg
from nav_msgs.msg import Odometry
from geometry_msgs.msg import PoseStamped
from cv_bridge import CvBridge
from threading import Lock
from sensor_msgs.msg import PointCloud2, PointField, Image
import sensor_msgs_py.point_cloud2 as point_cloud2

import cv2
import os
import time
import torch
import numpy as np
from scipy.spatial.transform import Rotation as R

from config.config import cfg
from quadrotor_msgs.msg import PositionCommand
from policy.yopo_network import YopoNetwork
from policy.poly_solver import *
from policy.state_transform import *
from runtime_contracts import (
    ContractViolation,
    PlannerStateAdapter,
    SafeCommandLimiter,
    depth_matches_state,
    limit_yaw,
    state_is_fresh,
)

try:
    from torch2trt import TRTModule
except ImportError:
    TRTModule = None


class YopoNet(Node):
    def __init__(self):
        super().__init__('yopo_net')

        self.declare_parameter('weight_path', '/root/YOPO/YOPO/saved/YOPO_1/epoch50.pth')
        self.declare_parameter('trt_weight_path', '/root/YOPO/YOPO/yopo_trt.pth')
        self.declare_parameter('use_tensorrt', False)
        self.declare_parameter('goal', [50.0, 0.0, 2.0])
        self.declare_parameter('pitch_angle_deg', 0.0)
        self.declare_parameter('odom_topic', '/mavros/local_position/odom')
        self.declare_parameter('depth_topic', '/depth_image')
        self.declare_parameter('goal_topic', '/yopo_net/goal')
        self.declare_parameter('ctrl_topic', '/yopo_net/safe_position_command')
        self.declare_parameter('world_frame', 'map')
        self.declare_parameter('odom_child_frame', 'base_link')
        self.declare_parameter('odom_profile', 'unconfigured')
        self.declare_parameter('plan_from_reference', True)
        self.declare_parameter('output_enabled', False)
        self.declare_parameter('visualize', True)
        self.declare_parameter('verbose', False)
        self.declare_parameter('control_dt', 0.02)
        self.declare_parameter('odom_timeout_sec', 0.20)
        self.declare_parameter('max_source_age_sec', 0.20)
        self.declare_parameter('max_depth_odom_skew_sec', 0.20)
        self.declare_parameter('future_tolerance_sec', 0.02)
        self.declare_parameter('quaternion_norm_tolerance', 0.001)
        self.declare_parameter('prediction_timeout_sec', 0.20)
        self.declare_parameter('command_speed_limit_mps', 0.30)
        self.declare_parameter('command_acceleration_limit_mps2', 0.30)
        self.declare_parameter('command_max_dt_sec', 0.10)
        self.declare_parameter('command_yaw_rate_limit_radps', 0.30)
        self.declare_parameter('arrive_radius', 1.0)
        self.declare_parameter('min_depth_m', 0.04)
        self.declare_parameter('max_depth_m', 20.0)

        self.use_trt = bool(self.get_parameter('use_tensorrt').value)
        weight_param = 'trt_weight_path' if self.use_trt else 'weight_path'
        weight = str(self.get_parameter(weight_param).value)
        if not os.path.isfile(weight):
            raise FileNotFoundError(f'YOPO weight does not exist: {weight}')
        self.goal = np.asarray(self.get_parameter('goal').value, dtype=np.float64)
        self.plan_from_reference = bool(self.get_parameter('plan_from_reference').value)
        self.output_enabled = bool(self.get_parameter('output_enabled').value)
        self.verbose = bool(self.get_parameter('verbose').value)
        self.visualize = bool(self.get_parameter('visualize').value)
        self.world_frame = str(self.get_parameter('world_frame').value)
        self.odom_child_frame = str(self.get_parameter('odom_child_frame').value)
        self.odom_profile = str(self.get_parameter('odom_profile').value)
        self.odom_timeout_sec = float(self.get_parameter('odom_timeout_sec').value)
        self.max_depth_odom_skew_sec = float(
            self.get_parameter('max_depth_odom_skew_sec').value)
        self.prediction_timeout_sec = float(
            self.get_parameter('prediction_timeout_sec').value)
        self.arrive_radius = float(self.get_parameter('arrive_radius').value)
        if self.goal.shape != (3,):
            raise ValueError('goal parameter must contain exactly three values')

        cfg["train"] = False
        self.height = cfg['image_height']
        self.width = cfg['image_width']
        self.min_dis = float(self.get_parameter('min_depth_m').value)
        self.max_dis = float(self.get_parameter('max_depth_m').value)
        pitch_angle_deg = float(self.get_parameter('pitch_angle_deg').value)
        self.Rotation_bc = R.from_euler('ZYX', [0, pitch_angle_deg, 0], degrees=True).as_matrix()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        # variables
        self.bridge = CvBridge()
        velocity_frames = {
            'mavros_local_position_2_14_world_velocity': 'world',
            'standard_odometry_child_velocity': 'body',
        }
        if self.odom_profile not in velocity_frames:
            raise ValueError(
                'odom_profile must explicitly select a versioned velocity contract')
        self.state_adapter = PlannerStateAdapter(
            self.world_frame,
            self.odom_child_frame,
            velocity_frames[self.odom_profile],
            max_source_age_sec=float(
                self.get_parameter('max_source_age_sec').value),
            future_tolerance_sec=float(
                self.get_parameter('future_tolerance_sec').value),
            quaternion_norm_tolerance=float(
                self.get_parameter('quaternion_norm_tolerance').value),
        )
        self.state = None
        self.last_yaw = 0.0
        self.ctrl_dt = float(self.get_parameter('control_dt').value)
        if (self.ctrl_dt <= 0.0 or self.odom_timeout_sec <= 0.0 or
                self.max_depth_odom_skew_sec <= 0.0 or
                self.prediction_timeout_sec <= 0.0):
            raise ValueError('runtime timing limits must be positive')
        if not 0.0 <= self.min_dis < self.max_dis:
            raise ValueError('depth limits must satisfy 0 <= min_depth_m < max_depth_m')
        self.ctrl_time = None
        self.desire_init = False
        self.arrive = False
        self.desire_pos = None
        self.desire_vel = None
        self.desire_acc = None
        self.optimal_poly_x = None
        self.optimal_poly_y = None
        self.optimal_poly_z = None
        self.lock = Lock()
        self.last_stale_warning = None
        self.last_state_rejection_warning = None
        self.goal_received = False
        self.trajectory_id = 0
        self.command_speed_limit_mps = float(
            self.get_parameter('command_speed_limit_mps').value)
        self.command_acceleration_limit_mps2 = float(
            self.get_parameter('command_acceleration_limit_mps2').value)
        self.command_max_dt_sec = float(
            self.get_parameter('command_max_dt_sec').value)
        self.command_yaw_rate_limit_radps = float(
            self.get_parameter('command_yaw_rate_limit_radps').value)
        self.command_limiter = SafeCommandLimiter(
            self.command_speed_limit_mps,
            self.command_acceleration_limit_mps2,
            self.command_max_dt_sec,
        )
        # Validate the compile-time yaw ceiling during startup.
        limit_yaw(0.0, 0.0, self.ctrl_dt, self.command_yaw_rate_limit_radps)
        self.command_limiter_initialized = False
        self.control_fault_latched = False
        self.last_control_steady_ns = None
        self.last_prediction_steady_ns = None
        self.safe_command_stream_started = False
        self.state_transform = StateTransform()
        self.lattice_primitive = LatticePrimitive.get_instance()
        self.traj_time = self.lattice_primitive.segment_time

        # eval
        self.time_forward = 0.0
        self.time_process = 0.0
        self.time_prepare = 0.0
        self.time_interpolation = 0.0
        self.time_visualize = 0.0
        self.count = 0

        # Load Network
        if self.use_trt:
            if TRTModule is None:
                raise RuntimeError('use_tensorrt=true, but torch2trt is not installed')
            if self.device != 'cuda':
                raise RuntimeError('TensorRT inference requires a CUDA device')
            self.policy = TRTModule()
            self.policy.load_state_dict(torch.load(weight, map_location=self.device))
        else:
            try:
                state_dict = torch.load(weight, map_location=self.device, weights_only=True)
            except TypeError:
                state_dict = torch.load(weight, map_location=self.device)
            self.policy = YopoNetwork()
            self.policy.load_state_dict(state_dict)
            self.policy = self.policy.to(self.device)
            self.policy.eval()
        self.warm_up()

        # ros publisher
        self.lattice_traj_pub = self.create_publisher(PointCloud2, "/yopo_net/lattice_trajs_visual", 1)
        self.best_traj_pub = self.create_publisher(PointCloud2, "/yopo_net/best_traj_visual", 1)
        self.all_trajs_pub = self.create_publisher(PointCloud2, "/yopo_net/trajs_visual", 1)
        self.ctrl_pub = self.create_publisher(PositionCommand, self.get_parameter('ctrl_topic').value, 1)
        # ros subscriber
        self.odom_sub = self.create_subscription(
            Odometry, self.get_parameter('odom_topic').value, self.callback_odometry, qos_profile_sensor_data)
        self.depth_sub = self.create_subscription(
            Image, self.get_parameter('depth_topic').value, self.callback_depth, qos_profile_sensor_data)
        self.goal_sub = self.create_subscription(
            PoseStamped, self.get_parameter('goal_topic').value, self.callback_set_goal, 10)

        # ros timer
        self.timer_watchdog = self.create_timer(
            self.ctrl_dt, self.control_watchdog)
        mode = 'ACTIVE' if self.output_enabled else 'PASSIVE (control output disabled)'
        self.get_logger().info(
            f'YOPO node ready: {mode}; device={self.device}; weight={weight}; '
            f'odom_profile={self.odom_profile}; command_speed_limit_mps='
            f'{self.command_speed_limit_mps:.3f}')

    def callback_set_goal(self, data):
        if data.header.frame_id != self.world_frame:
            self.get_logger().error(
                f'Rejecting goal in frame "{data.header.frame_id}"; expected "{self.world_frame}"')
            return
        self.goal = np.asarray(
            [data.pose.position.x, data.pose.position.y, data.pose.position.z], dtype=np.float64)
        if not np.isfinite(self.goal).all():
            self.get_logger().error('Rejecting goal containing NaN or Inf')
            return
        self.goal_received = True
        self.arrive = False
        self.desire_init = False
        self.command_limiter_initialized = False
        self.last_control_steady_ns = None
        self.last_prediction_steady_ns = None
        self.safe_command_stream_started = False
        self.ctrl_time = None
        self.get_logger().info(
            f'New goal: ({self.goal[0]:.2f}, {self.goal[1]:.2f}, {self.goal[2]:.2f})')

    # the first frame
    def callback_odometry(self, data):
        now_ros_ns = self.get_clock().now().nanoseconds
        received_steady_ns = time.monotonic_ns()
        q = data.pose.pose.orientation
        stamp_ns = data.header.stamp.sec * 1_000_000_000 + data.header.stamp.nanosec
        try:
            state = self.state_adapter.adapt(
                stamp_ns=stamp_ns,
                received_steady_ns=received_steady_ns,
                now_ros_ns=now_ros_ns,
                parent_frame=data.header.frame_id,
                child_frame=data.child_frame_id,
                position=(
                    data.pose.pose.position.x,
                    data.pose.pose.position.y,
                    data.pose.pose.position.z,
                ),
                orientation_xyzw=(q.x, q.y, q.z, q.w),
                linear_velocity=(
                    data.twist.twist.linear.x,
                    data.twist.twist.linear.y,
                    data.twist.twist.linear.z,
                ),
            )
        except ContractViolation as exc:
            if (self.last_state_rejection_warning is None or
                    received_steady_ns - self.last_state_rejection_warning >
                    1_000_000_000):
                self.get_logger().warning(f'Rejecting odometry: {exc.reason}')
                self.last_state_rejection_warning = received_steady_ns
            return

        self.state = state
        if not self.desire_init:
            self.desire_pos = np.asarray(state.position_world, dtype=np.float64)
            self.desire_vel = np.asarray(state.velocity_world, dtype=np.float64)
            self.desire_acc = np.array((0.0, 0.0, 0.0))
            ypr = R.from_quat(state.orientation_world_from_body_xyzw).as_euler(
                'ZYX', degrees=False)
            self.last_yaw = ypr[0]

        pos = np.asarray(state.position_world, dtype=np.float64)
        if np.linalg.norm(pos - self.goal) < self.arrive_radius and not self.arrive:
            self.get_logger().info("Arrive!")
            self.arrive = True

    def odom_is_fresh(self):
        return state_is_fresh(self.state, time.monotonic_ns(), self.odom_timeout_sec)

    def prediction_is_fresh(self):
        if self.last_prediction_steady_ns is None:
            return False
        age_ns = time.monotonic_ns() - self.last_prediction_steady_ns
        return 0 <= age_ns <= int(self.prediction_timeout_sec * 1.0e9)

    def process_odom(self):
        # Rwb -> Rwc -> Rcw
        Rotation_wb = R.from_quat(
            self.state.orientation_world_from_body_xyzw).as_matrix()
        self.Rotation_wc = np.dot(Rotation_wb, self.Rotation_bc)
        Rotation_cw = self.Rotation_wc.T

        # vel and acc
        vel_w = (self.desire_vel if self.plan_from_reference else
                 np.asarray(self.state.velocity_world, dtype=np.float64))
        vel_c = np.dot(Rotation_cw, vel_w)
        acc_w = self.desire_acc
        acc_c = np.dot(Rotation_cw, acc_w)

        # goal_dir
        current_pos = np.asarray(self.state.position_world, dtype=np.float64)
        planning_pos = self.desire_pos if self.plan_from_reference else current_pos
        goal_w = self.goal - planning_pos
        goal_c = np.dot(Rotation_cw, goal_w)

        obs = np.concatenate((vel_c, acc_c, goal_c), axis=0).astype(np.float32)
        obs_norm = self.state_transform.normalize_obs(torch.from_numpy(obs[None, :]))
        return obs_norm.to(self.device, non_blocking=True)

    @torch.inference_mode()
    def callback_depth(self, data):
        depth_stamp_ns = data.header.stamp.sec * 1_000_000_000 + data.header.stamp.nanosec
        if (not self.odom_is_fresh() or
                not depth_matches_state(
                    self.state, depth_stamp_ns, self.max_depth_odom_skew_sec)):
            now = self.get_clock().now()
            if (self.last_stale_warning is None or
                    (now - self.last_stale_warning).nanoseconds > 1_000_000_000):
                self.get_logger().warning(
                    'Skipping depth frame: odometry is missing, stale, or timestamp-misaligned')
                self.last_stale_warning = now
            return

        # 1. Depth Image Process
        try:
            depth = self.bridge.imgmsg_to_cv2(data, desired_encoding='passthrough')
        except Exception as exc:
            self.get_logger().error(f'Cannot decode depth image ({data.encoding}): {exc}')
            return

        if data.encoding == '32FC1':
            depth = np.asarray(depth, dtype=np.float32)
        elif data.encoding == '16UC1':
            depth = np.asarray(depth, dtype=np.float32) / 1000.0
        else:
            self.get_logger().error(
                f'Unsupported depth encoding "{data.encoding}"; expected 32FC1 (m) or 16UC1 (mm)')
            return

        time0 = time.time()
        if depth.shape[0] != self.height or depth.shape[1] != self.width:
            depth = cv2.resize(depth, (self.width, self.height), interpolation=cv2.INTER_NEAREST)
        depth = np.minimum(depth, self.max_dis) / self.max_dis

        # interpolated the nan value (experiment shows that treating nan directly as 0 produces similar results)
        nan_mask = np.isnan(depth) | (depth < self.min_dis / self.max_dis)
        interpolated_image = cv2.inpaint(np.uint8(depth * 255), np.uint8(nan_mask), 1, cv2.INPAINT_NS)
        interpolated_image = interpolated_image.astype(np.float32) / 255.0
        depth = interpolated_image.reshape([1, 1, self.height, self.width])
        # cv2.imshow("1", depth[0][0])
        # cv2.waitKey(1)

        # 2. YOPO Network Inference
        # input prepare
        time1 = time.time()
        depth_input = torch.from_numpy(depth).to(self.device, non_blocking=True)  # (non_blocking: copying speed 3x)
        obs_norm = self.process_odom()
        obs_input = self.state_transform.prepare_input(obs_norm)
        obs_input = obs_input.to(self.device, non_blocking=True)
        # torch.cuda.synchronize()

        time2 = time.time()
        # Forward (TensorRT: inference speed increased by 5x)
        endstate_pred, score_pred = self.policy(depth_input, obs_input)
        endstate_pred, score_pred = endstate_pred.cpu().numpy(), score_pred.cpu().numpy()
        if not np.isfinite(endstate_pred).all() or not np.isfinite(score_pred).all():
            self.get_logger().error('YOPO inference produced NaN or Inf; dropping this prediction')
            return
        time3 = time.time()

        # 3. Post-Processing
        # Replacing PyTorch operation on CUDA with NumPy operation on CPU (speed increased by 10x)
        endstate, score = self.process_output(endstate_pred, score_pred, return_all_preds=self.visualize)
        # Vectorization: transform the prediction(P V A in body frame) to the world frame with the attitude (without the position)
        endstate_c = endstate.reshape(-1, 3, 3).transpose(0, 2, 1)  # [N, 9] -> [N, 3, 3] -> [px vx ax, py vy ay, pz vz az]
        endstate_w = np.matmul(self.Rotation_wc, endstate_c)

        action_id = np.argmin(score_pred) if self.visualize else 0
        with self.lock:  # Python3.8: threads are scheduled using time slices, add the lock to ensure safety
            start_pos = (self.desire_pos if self.plan_from_reference else
                         np.asarray(self.state.position_world, dtype=np.float64))
            start_vel = (self.desire_vel if self.plan_from_reference else
                         np.asarray(self.state.velocity_world, dtype=np.float64))
            self.optimal_poly_x = Poly5Solver(start_pos[0], start_vel[0], self.desire_acc[0], endstate_w[action_id, 0, 0] + start_pos[0],
                                              endstate_w[action_id, 0, 1], endstate_w[action_id, 0, 2], self.traj_time)
            self.optimal_poly_y = Poly5Solver(start_pos[1], start_vel[1], self.desire_acc[1], endstate_w[action_id, 1, 0] + start_pos[1],
                                              endstate_w[action_id, 1, 1], endstate_w[action_id, 1, 2], self.traj_time)
            self.optimal_poly_z = Poly5Solver(start_pos[2], start_vel[2], self.desire_acc[2], endstate_w[action_id, 2, 0] + start_pos[2],
                                              endstate_w[action_id, 2, 1], endstate_w[action_id, 2, 2], self.traj_time)
            self.ctrl_time = 0.0
            self.trajectory_id += 1
            self.last_prediction_steady_ns = time.monotonic_ns()
        # Generate one bounded command for each fresh prediction. The watchdog
        # timer only resets state after an input outage, so inference load
        # cannot starve command publication in a single-threaded executor.
        self.control_pub()
        time4 = time.time()
        self.visualize_trajectory(score_pred, endstate_w)
        time5 = time.time()

        if self.verbose:
            self.time_interpolation = self.time_interpolation + (time1 - time0)
            self.time_prepare = self.time_prepare + (time2 - time1)
            self.time_forward = self.time_forward + (time3 - time2)
            self.time_process = self.time_process + (time4 - time3)
            self.time_visualize = self.time_visualize + (time5 - time4)
            self.count = self.count + 1
            print(f"Time Consuming:"
                  f"depth-interpolation: {1000 * self.time_interpolation / self.count:.2f}ms;"
                  f"data-prepare: {1000 * self.time_prepare / self.count:.2f}ms; "
                  f"network-inference: {1000 * self.time_forward / self.count:.2f}ms; "
                  f"post-process: {1000 * self.time_process / self.count:.2f}ms;"
                  f"visualize-trajectory: {1000 * self.time_visualize / self.count:.2f}ms")

    def latch_control_fault(self, reason):
        if not self.control_fault_latched:
            self.get_logger().error(
                f'Control output latched off until restart: {reason}')
        self.control_fault_latched = True
        self.ctrl_time = None

    def reset_control_stream(self):
        self.ctrl_time = None
        self.desire_init = False
        self.command_limiter_initialized = False
        self.last_control_steady_ns = None

    def control_watchdog(self):
        if (not self.output_enabled or not self.goal_received or
                self.control_fault_latched):
            return
        if not self.odom_is_fresh() or not self.prediction_is_fresh():
            self.reset_control_stream()

    @staticmethod
    def set_vector3(output, values):
        output.x, output.y, output.z = (float(value) for value in values)

    def control_pub(self):
        if not self.output_enabled:
            return
        if not self.goal_received or self.control_fault_latched:
            return
        if not self.odom_is_fresh() or not self.prediction_is_fresh():
            self.reset_control_stream()
            return
        if ((self.ctrl_time is None or self.ctrl_time > self.traj_time) and
                not self.arrive):
            return

        with self.lock:  # Python3.8: threads are scheduled using time slices, add the lock to ensure safety and publish frequency
            now_steady_ns = time.monotonic_ns()
            dt_sec = self.ctrl_dt
            if self.last_control_steady_ns is not None:
                dt_sec = (now_steady_ns - self.last_control_steady_ns) * 1.0e-9
            self.last_control_steady_ns = now_steady_ns

            if not self.command_limiter_initialized:
                try:
                    self.command_limiter.reset(
                        self.state.position_world, self.state.velocity_world)
                except ContractViolation as exc:
                    self.latch_control_fault(exc.reason)
                    return
                self.command_limiter_initialized = True
                dt_sec = self.ctrl_dt

            control_msg = PositionCommand()
            control_msg.header.stamp = self.get_clock().now().to_msg()
            control_msg.header.frame_id = self.world_frame
            control_msg.trajectory_id = self.trajectory_id

            if self.arrive:
                limited_position = self.command_limiter.position
                limited_velocity = (0.0, 0.0, 0.0)
                limited_acceleration = (0.0, 0.0, 0.0)
                control_msg.trajectory_flag = control_msg.TRAJECTORY_STATUS_COMPLETED
                yaw, yaw_dot = self.last_yaw, 0.0
            else:
                self.ctrl_time = min(self.ctrl_time + dt_sec, self.traj_time)
                raw_target_position = (
                    self.optimal_poly_x.get_position(self.ctrl_time),
                    self.optimal_poly_y.get_position(self.ctrl_time),
                    self.optimal_poly_z.get_position(self.ctrl_time),
                )
                try:
                    limited = self.command_limiter.step(raw_target_position, dt_sec)
                except ContractViolation as exc:
                    self.latch_control_fault(exc.reason)
                    return
                limited_position = limited.position
                limited_velocity = limited.velocity
                limited_acceleration = limited.acceleration
                control_msg.trajectory_flag = control_msg.TRAJECTORY_STATUS_READY
                goal_dir = self.goal - np.asarray(limited_position)
                raw_yaw, _ = calculate_yaw(
                    np.asarray(limited_velocity), goal_dir, self.last_yaw, dt_sec)
                yaw, yaw_dot = limit_yaw(
                    self.last_yaw, raw_yaw, dt_sec,
                    self.command_yaw_rate_limit_radps)

            self.set_vector3(control_msg.position, limited_position)
            self.set_vector3(control_msg.velocity, limited_velocity)
            self.set_vector3(control_msg.acceleration, limited_acceleration)
            self.desire_pos = np.asarray(limited_position, dtype=np.float64)
            self.desire_vel = np.asarray(limited_velocity, dtype=np.float64)
            self.desire_acc = np.asarray(limited_acceleration, dtype=np.float64)
            self.last_yaw = yaw
            control_msg.yaw = yaw
            control_msg.yaw_dot = yaw_dot
            self.desire_init = True
            self.ctrl_pub.publish(control_msg)
            if not self.safe_command_stream_started:
                self.get_logger().info(
                    'Safe command stream started from fresh YOPO predictions')
                self.safe_command_stream_started = True

    def process_output(self, endstate_pred, score_pred, return_all_preds=False):
        endstate_pred = endstate_pred.reshape(9, self.lattice_primitive.traj_num).T
        score_pred = score_pred.reshape(self.lattice_primitive.traj_num)

        if not return_all_preds:
            action_id = np.argmin(score_pred)
            lattice_id = self.lattice_primitive.traj_num - 1 - action_id
            endstate = self.state_transform.pred_to_endstate_cpu(endstate_pred[action_id, :][np.newaxis, :], lattice_id)
            score = score_pred[action_id]
        else:
            score = score_pred
            endstate = self.state_transform.pred_to_endstate_cpu(endstate_pred, torch.arange(self.lattice_primitive.traj_num-1, -1, -1))

        return endstate, score

    def visualize_trajectory(self, pred_score, pred_endstate):
        dt = self.traj_time / 20.0
        start_pos = (self.desire_pos if self.plan_from_reference else
                     np.asarray(self.state.position_world, dtype=np.float64))
        start_vel = (self.desire_vel if self.plan_from_reference else
                     np.asarray(self.state.velocity_world, dtype=np.float64))
        # best predicted trajectory
        if self.best_traj_pub.get_subscription_count() > 0:
            t_values = np.arange(0, self.traj_time, dt)
            points_array = np.stack((
                self.optimal_poly_x.get_position(t_values),
                self.optimal_poly_y.get_position(t_values),
                self.optimal_poly_z.get_position(t_values)
            ), axis=-1)
            header = std_msgs.msg.Header()
            header.stamp = self.get_clock().now().to_msg()
            header.frame_id = self.world_frame
            point_cloud_msg = point_cloud2.create_cloud_xyz32(header, points_array)
            self.best_traj_pub.publish(point_cloud_msg)
        # lattice primitive
        if self.visualize and self.lattice_traj_pub.get_subscription_count() > 0:
            lattice_endstate = self.lattice_primitive.lattice_pos_node.cpu().numpy()
            lattice_endstate = np.dot(lattice_endstate, self.Rotation_wc.T)
            zero_state = np.zeros_like(lattice_endstate)
            lattice_poly_x = Polys5Solver(start_pos[0], start_vel[0], self.desire_acc[0],
                                          lattice_endstate[:, 0] + start_pos[0], zero_state[:, 0], zero_state[:, 0], self.traj_time)
            lattice_poly_y = Polys5Solver(start_pos[1], start_vel[1], self.desire_acc[1],
                                          lattice_endstate[:, 1] + start_pos[1], zero_state[:, 1], zero_state[:, 1], self.traj_time)
            lattice_poly_z = Polys5Solver(start_pos[2], start_vel[2], self.desire_acc[2],
                                          lattice_endstate[:, 2] + start_pos[2], zero_state[:, 2], zero_state[:, 2], self.traj_time)
            t_values = np.arange(0, self.traj_time, dt)
            points_array = np.stack((
                lattice_poly_x.get_position(t_values),
                lattice_poly_y.get_position(t_values),
                lattice_poly_z.get_position(t_values)
            ), axis=-1)
            header = std_msgs.msg.Header()
            header.stamp = self.get_clock().now().to_msg()
            header.frame_id = self.world_frame
            point_cloud_msg = point_cloud2.create_cloud_xyz32(header, points_array)
            self.lattice_traj_pub.publish(point_cloud_msg)
        # all predicted trajectories
        if self.visualize and self.all_trajs_pub.get_subscription_count() > 0:
            all_poly_x = Polys5Solver(start_pos[0], start_vel[0], self.desire_acc[0],
                                      pred_endstate[:, 0, 0] + start_pos[0], pred_endstate[:, 0, 1], pred_endstate[:, 0, 2], self.traj_time)
            all_poly_y = Polys5Solver(start_pos[1], start_vel[1], self.desire_acc[1],
                                      pred_endstate[:, 1, 0] + start_pos[1], pred_endstate[:, 1, 1], pred_endstate[:, 1, 2], self.traj_time)
            all_poly_z = Polys5Solver(start_pos[2], start_vel[2], self.desire_acc[2],
                                      pred_endstate[:, 2, 0] + start_pos[2], pred_endstate[:, 2, 1], pred_endstate[:, 2, 2], self.traj_time)
            t_values = np.arange(0, self.traj_time, dt)
            points_array = np.stack((
                all_poly_x.get_position(t_values),
                all_poly_y.get_position(t_values),
                all_poly_z.get_position(t_values)
            ), axis=-1)
            scores = np.repeat(pred_score, t_values.size)
            points_array = np.column_stack((points_array, scores))
            header = std_msgs.msg.Header()
            header.stamp = self.get_clock().now().to_msg()
            header.frame_id = self.world_frame
            fields = [
                PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
                PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1),
                PointField(name='z', offset=8, datatype=PointField.FLOAT32, count=1),
                PointField(name='intensity', offset=12, datatype=PointField.FLOAT32, count=1)
            ]
            point_cloud_msg = point_cloud2.create_cloud(header, fields, points_array)
            self.all_trajs_pub.publish(point_cloud_msg)

    def warm_up(self):
        depth = torch.zeros((1, 1, self.height, self.width), dtype=torch.float32, device=self.device)
        obs = torch.zeros((1, 9), dtype=torch.float32, device=self.device)
        obs = self.state_transform.prepare_input(obs)
        endstate_pred, score_pred = self.policy(depth, obs)
        _ = self.state_transform.pred_to_endstate(endstate_pred)


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = YopoNet()
        rclpy.spin(node)
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
