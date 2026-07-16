import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution

def generate_launch_description():
    pkg_share = get_package_share_directory('autonomous_perception')

    # Declare top-level arguments
    declare_world_arg = DeclareLaunchArgument(
        "world", default_value="init",
        description="Choose world: 'init' or 'warehouse'"
    )
    declare_detection_arg = DeclareLaunchArgument(
        "detection", default_value="deepsort",
        description="Choose detection model: 'deepsort' or 'bytetrack'"
    )
    declare_bev_arg = DeclareLaunchArgument(
        "bev", default_value="v5",
        description="Choose BEV version: 'v2', 'v3', 'v4', 'v5'"
    )

    # Include Simulation Bringup
    sim_bringup_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(PathJoinSubstitution([pkg_share, 'launch', 'sim_bringup.launch.py'])),
        launch_arguments={'world': LaunchConfiguration('world')}.items()
    )

    # Include Sensors Bringup
    sensors_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(PathJoinSubstitution([pkg_share, 'launch', 'sensors.launch.py']))
    )

    # Include Perception Bringup
    perception_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(PathJoinSubstitution([pkg_share, 'launch', 'perception.launch.py'])),
        launch_arguments={
            'detection': LaunchConfiguration('detection'),
            'bev': LaunchConfiguration('bev')
        }.items()
    )

    return LaunchDescription([
        declare_world_arg,
        declare_detection_arg,
        declare_bev_arg,
        sim_bringup_launch,
        sensors_launch,
        perception_launch
    ])
