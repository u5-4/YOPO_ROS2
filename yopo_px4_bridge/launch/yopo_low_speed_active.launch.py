"""Explicit MAVROS-output launch; the bridge still never arms or changes mode."""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


def generate_launch_description():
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
    shadow_launch = os.path.join(
        get_package_share_directory('yopo_px4_bridge'),
        'launch',
        'yopo_low_speed_shadow.launch.py',
    )
    active_stack = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(shadow_launch),
        launch_arguments={
            'weight_path': LaunchConfiguration('weight_path'),
            'odom_profile': LaunchConfiguration('odom_profile'),
            'mavros_output_enabled': 'true',
        }.items(),
    )
    return LaunchDescription([weight, odom_profile, active_stack])
