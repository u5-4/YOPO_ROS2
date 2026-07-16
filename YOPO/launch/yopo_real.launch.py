from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
import os


def generate_launch_description():
    default_config = os.path.join(
        get_package_share_directory('yopo_planner'), 'config', 'yopo_runtime.yaml')

    config_arg = DeclareLaunchArgument(
        'config', default_value=default_config, description='YOPO ROS 2 parameter file')

    planner = Node(
        package='yopo_planner',
        executable='yopo_node',
        name='yopo_net',
        output='screen',
        parameters=[LaunchConfiguration('config')],
    )

    return LaunchDescription([config_arg, planner])
