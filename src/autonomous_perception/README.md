# Autonomous Perception Package

This package is a consolidated, modular ROS 2 framework designed for 3D robot simulation (Gazebo Ignition) and Bird's Eye View (BEV) perception and tracking. It cleanly combines environments, robot models, sensor bridges, and multiple detection/tracking algorithms into a single architecture.

## 📂 Directory Structure

```text
autonomous_perception/
├── package.xml                 # ROS 2 dependencies
├── setup.py                    # Build instructions & entry points
├── autonomous_perception/      # Core Python code
│   ├── detection/              # Object detection & tracking (YOLO, DeepSORT, ByteTrack)
│   ├── bev/                    # BEV algorithms (v2 to v5)
│   └── evaluation/             # Evaluation metrics and analysis scripts
├── launch/                     # Modular Launch System
│   ├── main.launch.py          # Master launch file (plug-and-play)
│   ├── sim_bringup.launch.py   # Gazebo environment & Robot Spawning
│   ├── sensors.launch.py       # ROS-IGN bridges and TF transforms
│   └── perception.launch.py    # Launches detection and BEV nodes dynamically
├── worlds/                     # Gazebo worlds (mapaBinh.sdf, warehouse.sdf)
├── urdf/                       # Robot descriptions
├── models/                     # 3D objects and deep learning models (.onnx, .pth)
├── meshes/                     # 3D meshes for robot URDF
├── config/                     # Configuration files (e.g., SLAM mapper)
└── rviz/                       # Rviz configuration files
```

## 🚀 Quick Start

### 1. Setup Environments

Before building or running, ensure your environments and plugins are sourced properly from the root workspace:

```bash
cd ~/datn
# Activate python environment
source ros2_env/bin/activate

# Source ROS 2 and IGN plugins
source /opt/ros/humble/setup.bash
source ~/ros2_ign_control_ws/install/setup.bash
```

### 2. Build the Package

Build only the new package using `colcon`:

```bash
cd ~/datn
colcon build --packages-select autonomous_perception
source install/setup.bash
```

### 3. Launching the System (Plug-and-Play)

The system uses a highly modular launch structure. You can spin up the environment, sensors, detection algorithm, and BEV transformation **all in one command** using `main.launch.py`.

**Arguments:**
- `world` : Choose the Gazebo world. Options: `init` (default - mapaBinh) or `warehouse`.
- `detection` : Choose the tracking algorithm. Options: `deepsort` (default) or `bytetrack`.
- `bev` : Choose the BEV version. Options: `v2`, `v3`, `v4`, `v5` (default).

#### 💡 Examples:

**1. Run with Defaults (Init map, DeepSORT, BEV v5):**
```bash
ros2 launch autonomous_perception main.launch.py
```

**2. Run in Warehouse map with BEV v2:**
```bash
ros2 launch autonomous_perception main.launch.py world:=warehouse bev:=v2
```

**3. Run with ByteTrack and BEV v4 in default map:**
```bash
ros2 launch autonomous_perception main.launch.py detection:=bytetrack bev:=v4
```

## 🎮 Starting Robot Controllers
After launching the simulation, the controllers might need to be activated. Open a **new terminal**, source the workspace, and run:
```bash
ros2 control load_controller joint_state_broadcaster --set-state active
ros2 control load_controller diffbot_base_controller --set-state active
```
