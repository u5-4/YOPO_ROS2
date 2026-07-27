import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    default_config = os.path.join(
        get_package_share_directory('yopo_px4_bridge'),
        'config',
        'low_speed_shadow.yaml',
    )
    config = DeclareLaunchArgument(
        'config', default_value=default_config,
        description='Versioned low-speed bridge parameters')
    bridge = Node(
        package='yopo_px4_bridge',
        executable='low_speed_position_bridge',
        name='yopo_px4_bridge',
        output='screen',
        parameters=[LaunchConfiguration('config')],
    )
    return LaunchDescription([config, bridge])
