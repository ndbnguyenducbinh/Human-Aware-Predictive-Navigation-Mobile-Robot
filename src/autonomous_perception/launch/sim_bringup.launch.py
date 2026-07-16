import os
from ament_index_python.packages import get_package_prefix, get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import Command, LaunchConfiguration, PathJoinSubstitution, PythonExpression
from launch.conditions import IfCondition
from launch_ros.actions import Node, SetParameter
from launch_ros.parameter_descriptions import ParameterValue

def generate_launch_description():
    package_name = 'autonomous_perception'
    package_directory = get_package_share_directory(package_name)

    # Arguments
    declare_world_arg = DeclareLaunchArgument(
        "world", default_value="init",
        description="Choose world: 'init' (mapaBinh) or 'warehouse'"
    )

    world_arg = LaunchConfiguration('world')

    # Paths
    urdf_file_init = 'gazebo_sim.urdf.xacro'
    urdf_file_warehouse = 'robot_sim.urdf.xacro'
    
    # We load robot_sim.urdf.xacro for warehouse, gazebo_sim.urdf.xacro for init
    robot_desc_path = PathJoinSubstitution([
        package_directory, "urdf", 
        PythonExpression(["'", urdf_file_warehouse, "' if '", world_arg, "' == 'warehouse' else '", urdf_file_init, "'"])
    ])
    
    robot_description_content = Command(['xacro ', robot_desc_path])
    robot_description = ParameterValue(robot_description_content, value_type=str)

    # Robot State Publisher
    robot_state_publisher_node = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        name='robot_state_publisher',
        output="screen",
        emulate_tty=True,
        parameters=[{'use_sim_time': True, 'robot_description': robot_description}]
    )

    # Gazebo Environment Setup
    install_dir_path = get_package_prefix(package_name) + "/share"
    robot_meshes_path = os.path.join(package_directory, "meshes")
    home_dir = os.path.expanduser("~")
    fuel_cache_path = os.path.join(home_dir, ".ignition", "fuel")
    world_meshes_path = os.path.join(package_directory, "worlds")
    gazebo_resource_paths = [install_dir_path, robot_meshes_path, world_meshes_path, fuel_cache_path]
    
    if "IGN_GAZEBO_RESOURCE_PATH" in os.environ:
        for resource_path in gazebo_resource_paths:
            if resource_path not in os.environ["IGN_GAZEBO_RESOURCE_PATH"]:
                os.environ["IGN_GAZEBO_RESOURCE_PATH"] += (':' + resource_path)
    else:
        os.environ["IGN_GAZEBO_RESOURCE_PATH"] = (':'.join(gazebo_resource_paths))

    # Determine world file
    world_file = PythonExpression(["'warehouse.sdf' if '", world_arg, "' == 'warehouse' else 'mapaBinh.sdf'"])
    world_file_path = PathJoinSubstitution([package_directory, "worlds", world_file])
    
    gz_args = PythonExpression(["'-r -v 4 ' + '", world_file_path, "'"])

    # Launch Gazebo
    gzsim_pkg = get_package_share_directory("ros_gz_sim")
    gz_sim = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(PathJoinSubstitution([gzsim_pkg, "launch", "gz_sim.launch.py"])),
        launch_arguments={"gz_args": gz_args}.items(),
    )

    # Spawn configuration based on world
    # For init: x=13.9, y=-10.6, z=0.1, yaw=0.0
    # For warehouse: x=10, y=-10, z=0, yaw=1.57
    spawn_x = PythonExpression(["'10.0' if '", world_arg, "' == 'warehouse' else '13.9'"])
    spawn_y = PythonExpression(["'-10.0' if '", world_arg, "' == 'warehouse' else '-10.6'"])
    spawn_z = PythonExpression(["'0.0' if '", world_arg, "' == 'warehouse' else '0.1'"])
    spawn_yaw = PythonExpression(["'1.57' if '", world_arg, "' == 'warehouse' else '0.0'"])

    gz_spawn_entity = TimerAction(
        period=3.0,
        actions=[
            Node(
                package="ros_gz_sim",
                executable="create",
                name="my_robot_spawn",
                arguments=[
                    "-name", "my_robot",
                    "-allow_renaming", "true",
                    "-topic", "robot_description",
                    "-x", spawn_x,
                    "-y", spawn_y,
                    "-z", spawn_z,
                    "-Y", spawn_yaw,
                ],
                output="screen",
            )
        ]
    )

    return LaunchDescription([
        SetParameter(name="use_sim_time", value=True),
        declare_world_arg,
        robot_state_publisher_node,
        gz_sim,
        gz_spawn_entity
    ])
