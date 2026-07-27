import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    bridge_config = os.path.join(
        get_package_share_directory('yopo_px4_bridge'),
        'config',
        'low_speed_shadow.yaml',
    )
    weight = DeclareLaunchArgument(
        'weight_path',
        default_value=(
            '/home/nvidia/catkin_ws/src/YOPO_ROS2/YOPO/saved/'
            'YOPO_1/epoch50.pth'),
        description='Absolute path to the verified YOPO PyTorch weight',
    )
    odom_profile = DeclareLaunchArgument(
        'odom_profile',
        default_value='unconfigured',
        description='Exact ODOM_PROFILE reported by the rosbag analyzer',
    )
    mavros_output = DeclareLaunchArgument(
        'mavros_output_enabled',
        default_value='false',
        choices=['false', 'true'],
        description='Create the MAVROS position publisher; false is the safe default',
    )
    planner = Node(
        package='yopo_planner',
        executable='yopo_node',
        name='yopo_net',
        output='screen',
        parameters=[{
            'weight_path': LaunchConfiguration('weight_path'),
            'use_tensorrt': False,
            'odom_topic': '/mavros/local_position/odom',
            'depth_topic': '/depth_image',
            'goal_topic': '/yopo_net/goal',
            'ctrl_topic': '/yopo_net/safe_position_command',
            'world_frame': 'map',
            'odom_child_frame': 'base_link',
            'odom_profile': LaunchConfiguration('odom_profile'),
            'plan_from_reference': True,
            'output_enabled': True,
            'visualize': True,
            'command_speed_limit_mps': 0.30,
            'command_acceleration_limit_mps2': 0.30,
            'command_yaw_rate_limit_radps': 0.30,
        }],
    )
    bridge = Node(
        package='yopo_px4_bridge',
        executable='low_speed_position_bridge',
        name='yopo_px4_bridge',
        output='screen',
        parameters=[bridge_config, {
            'odom_profile': LaunchConfiguration('odom_profile'),
            'mavros_output_enabled': ParameterValue(
                LaunchConfiguration('mavros_output_enabled'), value_type=bool),
        }],
    )
    return LaunchDescription([
        weight,
        odom_profile,
        mavros_output,
        planner,
        bridge,
    ])
