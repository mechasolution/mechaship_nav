import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    # Navigation 파라미터
    navigation_params = LaunchConfiguration(
        "navigation_params",
        default=os.path.join(
            get_package_share_directory("mechaship_nav"),
            "param",
            "navigation.yaml",
        ),
    )
    navigation_params_arg = DeclareLaunchArgument(
        "navigation_params",
        default_value=navigation_params,
    )

    # Navigation 노드
    navigation_node = Node(
        executable="navigation",
        package="mechaship_nav",
        name="navigation_node",
        namespace="",
        parameters=[navigation_params],
        emulate_tty=True,
        # output="screen", # debug
    )

    return LaunchDescription([navigation_params_arg, navigation_node])
