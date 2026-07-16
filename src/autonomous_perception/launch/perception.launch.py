from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PythonExpression, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare

def generate_launch_description():
    declare_detection_arg = DeclareLaunchArgument(
        "detection", default_value="deepsort",
        description="Choose detection model: 'deepsort' or 'bytetrack'"
    )
    
    declare_bev_arg = DeclareLaunchArgument(
        "bev", default_value="v5",
        description="Choose BEV version: 'v2', 'v3', 'v4', 'v5'"
    )
    
    detection_arg = LaunchConfiguration('detection')
    bev_arg = LaunchConfiguration('bev')

    detection_exec = PythonExpression([
        "'multi_model_tracking_deepsort' if '", detection_arg, "' == 'deepsort' else 'bytetrack_tracking_node'"
    ])
    
    bev_exec = PythonExpression([
        "'BEV' + '", bev_arg, "'"
    ])

    detection_node = Node(
        package='autonomous_perception',
        executable=detection_exec,
        name='detection_node',
        output='screen'
    )

    bev_node = Node(
        package='autonomous_perception',
        executable=bev_exec,
        name='bev_node',
        output='screen'
    )

    pkg_share = FindPackageShare('autonomous_perception')
    rviz_config = PathJoinSubstitution([pkg_share, 'rviz', 'bev.rviz'])

    rviz_node = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        arguments=['-d', rviz_config],
        output='log'
    )

    return LaunchDescription([
        declare_detection_arg,
        declare_bev_arg,
        detection_node,
        bev_node,
        rviz_node,
    ])
