from launch import LaunchDescription
from launch_ros.actions import Node
import os
from ament_index_python.packages import get_package_share_directory

def generate_launch_description():
    # Bridge clock
    bridge_clock = Node(
        package='ros_ign_bridge',
        executable='parameter_bridge',
        arguments=['/clock@rosgraph_msgs/msg/Clock@ignition.msgs.Clock', '--ros-args', '--log-level', 'ERROR'],
        output='log',
        emulate_tty=False,
        parameters=[{'use_sim_time': True}],
    )

    bridge_rgb_camera = Node(
        package='ros_ign_bridge',
        executable='parameter_bridge',
        arguments=[
            '/camera/image@sensor_msgs/msg/Image@ignition.msgs.Image',
            '/camera/camera_info@sensor_msgs/msg/CameraInfo@ignition.msgs.CameraInfo',
            '--ros-args', '--log-level', 'ERROR'
        ],
        remappings=[
            ('/camera/image', '/camera/rgb/image_raw'),
            ('/camera/camera_info', '/camera/rgb/camera_info')
        ],
        output='log',
        emulate_tty=False,
        parameters=[{'use_sim_time': True}],
    )
    
    bridge_depth_camera = Node(
        package='ros_ign_bridge',
        executable='parameter_bridge',
        arguments=[
            '/camera/depth_image@sensor_msgs/msg/Image@ignition.msgs.Image',
            '/camera/points@sensor_msgs/msg/PointCloud2@ignition.msgs.PointCloudPacked',
            '/camera/camera_info@sensor_msgs/msg/CameraInfo@ignition.msgs.CameraInfo',
            '--ros-args', '--log-level', 'ERROR'
        ],
        remappings=[
            ('/camera/depth_image', '/camera/depth/image_raw'),
            ('/camera/points', '/camera/depth/points'),
            ('/camera/camera_info', '/camera/depth/camera_info')
        ],
        output='log',
        emulate_tty=False,
        parameters=[{'use_sim_time': True}],
    )

    # Bridge Lidar
    bridge_lidar = Node(
        package='ros_ign_bridge',
        executable='parameter_bridge',
        arguments=[
            '/scan@sensor_msgs/msg/LaserScan@ignition.msgs.LaserScan',
            '--ros-args', '--log-level', 'ERROR'
        ],
        remappings=[
            ('/scan', '/scan_lidar')
        ],
        output='log',
        emulate_tty=False,
        parameters=[{'use_sim_time': True}],
    )

    # Base bridge (Odom, TF, Cmd_vel)
    bridge_base = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        arguments=[
            '/cmd_vel@geometry_msgs/msg/Twist@ignition.msgs.Twist',
            '/odom@nav_msgs/msg/Odometry@ignition.msgs.Odometry',
            '/tf@tf2_msgs/msg/TFMessage@ignition.msgs.Pose_V',
            '/joint_states@sensor_msgs/msg/JointState@ignition.msgs.Model',
        ],
        output='log'
    )

    # Static transform publishers for camera frames
    tf_depth_camera = Node(
        package='tf2_ros',
        executable='static_transform_publisher',
        name='tf_depth_camera',
        arguments=['0.21', '0', '0.368', '0', '0', '0', 'base_link', 'my_robot/base_link/depth_camera', '--ros-args', '--log-level', 'ERROR'],
        output='log'
    )

    tf_rgb_camera = Node(
        package='tf2_ros',
        executable='static_transform_publisher',
        name='tf_rgb_camera',
        arguments=['0.21', '0', '0.368', '0', '0', '0', 'base_link', 'rgb_camera_sensor_frame', '--ros-args', '--log-level', 'ERROR'],
        output='log'
    )

    tf_lidar = Node(
        package='tf2_ros',
        executable='static_transform_publisher',
        name='tf_lidar',
        arguments=['0', '0', '0.2', '0', '0', '0', 'lidar_link', 'my_robot/base_link/lidar', '--ros-args', '--log-level', 'ERROR'],
        output='log'
    )

    return LaunchDescription([
        bridge_clock,
        bridge_rgb_camera,
        bridge_depth_camera,
        bridge_lidar,
        bridge_base,
        tf_depth_camera,
        tf_rgb_camera,
        tf_lidar,
    ])
