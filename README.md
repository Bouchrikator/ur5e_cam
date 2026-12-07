# UR5 Visual Servoing (IBVS/PBVS) with ROS Noetic

> **IMPORTANT — Real vs. Simulated Robot**
>
> The **real hardware** used in this project is a **UR5** (CB-Series, *not* a UR5e).
> The **Gazebo simulation** uses a UR5e model for historical reasons (the package
> tree is named `ur5e_*`), but every real-robot launch / connection / driver
> command targets a **UR5** at `192.168.1.133`. Whenever this README mentions
> "UR5e", it refers to the simulated model only.

This repository contains a complete setup for Image-Based Visual Servoing (IBVS) and Position-Based Visual Servoing (PBVS) with:
- a **real UR5** robot arm (over Ethernet, via `ur_robot_driver`), and
- a **UR5e** model in Gazebo simulation (used for development and testing).

## Features

- Real UR5 driver bringup + RViz + RealSense D435 (one-shot boot script — see [Boot the Real UR5](#boot-the-real-ur5))
- UR5e robot simulation in Gazebo
- Wrist-mounted camera for visual servoing
- IBVS (Image-Based Visual Servoing) implementation
- PBVS (Position-Based Visual Servoing) implementation
- Easy-to-use Docker container for reproducibility

## Prerequisites

- Docker (version 20.10 or higher)
- Docker Compose (version 1.29 or higher)
- For GPU support: NVIDIA Docker runtime (Linux only)

### Installing Docker

#### Linux (Ubuntu)

```bash
# Install Docker
curl -fsSL https://get.docker.com -o get-docker.sh
sudo sh get-docker.sh
sudo usermod -aG docker $USER

# Install Docker Compose
sudo apt-get install docker-compose-plugin

# For NVIDIA GPU support (optional)
distribution=$(. /etc/os-release;echo $ID$VERSION_ID)
curl -s -L https://nvidia.github.io/nvidia-docker/gpgkey | sudo apt-key add -
curl -s -L https://nvidia.github.io/nvidia-docker/$distribution/nvidia-docker.list | sudo tee /etc/apt/sources.list.d/nvidia-docker.list
sudo apt-get update && sudo apt-get install -y nvidia-container-toolkit
sudo systemctl restart docker
```
## Connect to the Real UR5 (Ethernet quick reference)

Full instructions live in [doc/ethernet_setup.md](doc/ethernet_setup.md).

```bash
sudo ip link set enp4s0 up
sudo ip addr add 192.168.1.10/24 dev enp4s0
ping 192.168.1.133   # UR5 controller
```
#### Windows

1. **Install Docker Desktop**: Download from https://www.docker.com/products/docker-desktop
2. **Enable WSL2 backend** (recommended): In Docker Desktop settings, enable "Use WSL 2 based engine"
3. **Install VcXsrv** (for GUI): Download from https://sourceforge.net/projects/vcxsrv/
   - Launch XLaunch with "Multiple windows", "Start no client", and **check "Disable access control"**

## Quick Start

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/ur5e_cam.git
cd ur5e_cam
```

### 2. Build the Docker Image

```bash
docker-compose build
```

### 3. Run the Container

#### Linux

```bash
# Allow X server connections (required for GUI)
xhost +local:docker

# With NVIDIA GPU
docker-compose up -d ur5e_ibvs
docker exec -it ur5e_ibvs_container bash

# Without GPU (CPU only)
docker-compose up -d ur5e_ibvs_nogpu
docker exec -it ur5e_ibvs_container_nogpu bash
```

Or simply use the convenience script:

```bash
chmod +x run_docker.sh
./run_docker.sh
```

#### Windows (PowerShell)

1. **Start VcXsrv** (XLaunch) first with "Disable access control" checked
2. **Get your IP address**:
```powershell
# In PowerShell
ipconfig
# Note your IPv4 Address (e.g., 192.168.1.100)
```

3. **Run the container**:
```powershell
# Set display variable and run container
docker-compose up -d ur5e_ibvs_nogpu
docker exec -it -e DISPLAY=host.docker.internal:0.0 ur5e_ibvs_container_nogpu bash
```

**Alternative using WSL2:**
```bash
# In WSL2 terminal
export DISPLAY=$(cat /etc/resolv.conf | grep nameserver | awk '{print $2}'):0
docker-compose up -d ur5e_ibvs_nogpu
docker exec -it -e DISPLAY=$DISPLAY ur5e_ibvs_container_nogpu bash
```

### 4. Launch the Simulation

> Reminder: this section is for the **simulated UR5e** in Gazebo.
> For the **real UR5**, skip ahead to [Boot the Real UR5](#boot-the-real-ur5).

Once inside the container:

```bash
# Terminal 1: Launch Gazebo with UR5e (simulation only)
roslaunch ur5e_ibvs ur5e_gazebo.launch

# Terminal 2: Move robot to view pose
rosrun ur5e_ibvs move_to_view_pose.py

# Terminal 3: Spawn the target object (red cube)
rosrun ur5e_ibvs spawn_red_cube.py

# Terminal 4: Run IBVS controller
rosrun ur5e_ibvs ibvs_controller.py
```

## Project Structure

```
ur5e_cam/
├── Dockerfile              # Docker image definition
├── docker-compose.yml      # Docker Compose configuration
├── docker/
│   └── ros_entrypoint.sh   # Container entrypoint script
├── src/
│   ├── ur5e_ibvs/          # Main IBVS package
│   ├── UR5e_Gripper_Gazebo/ # Gazebo robot description
│   └── twist_to_joint_trajectory/ # Utility package
├── launch/                 # Launch files
└── README.md
```

## Boot the Real UR5

A one-shot helper script brings up the **real UR5** with RViz (MoveIt motion
planning UI) and the **Intel RealSense D435** camera in a single command.
It opens a new terminal tab for each component and waits between steps so you
can start *External Control* on the teach pendant when prompted.

```bash
# From the workspace root
bash scripts/boot_ur5_real.sh
```

What the script does, in order:
1. Verifies the Ethernet interface (`enp4s0`) is up and assigns `192.168.1.10/24` if needed.
2. Pings the UR5 controller at `192.168.1.133`.
3. Sources `devel/setup.bash`.
4. Launches `ur_robot_driver ur5_bringup.launch` with your kinematics calibration
   (`~/my_robot_calibration.yaml`).
5. **Pauses** so you can press *Play* on the *External Control* program on the teach pendant.
6. Launches `ur5_moveit_config moveit_planning_execution.launch` (MoveIt + RViz with
   the interactive marker for motion planning).
7. Launches `realsense2_camera rs_camera.launch` (RGB + aligned depth + pointcloud)
   so the D435 stream is available in RViz.

Useful overrides:
```bash
ROBOT_IP=192.168.1.133 \
HOST_IFACE=enp4s0 \
KINEMATICS=~/my_robot_calibration.yaml \
bash scripts/boot_ur5_real.sh
```

To run only one component (e.g. only RealSense), pass the step name:
```bash
bash scripts/boot_ur5_real.sh realsense
bash scripts/boot_ur5_real.sh driver
bash scripts/boot_ur5_real.sh moveit
```

## Available View Poses

The `move_to_view_pose.py` script supports multiple preset poses:

```bash
rosrun ur5e_ibvs move_to_view_pose.py default  # Default pose
rosrun ur5e_ibvs move_to_view_pose.py high     # Higher view
rosrun ur5e_ibvs move_to_view_pose.py low      # Lower, closer to table
rosrun ur5e_ibvs move_to_view_pose.py left     # Shifted left
rosrun ur5e_ibvs move_to_view_pose.py right    # Shifted right
```

## Troubleshooting

### GUI not displaying

```bash
# Run this on your host machine
xhost +local:docker
```

### Permission denied errors

```bash
# Make sure you're in the docker group
sudo usermod -aG docker $USER
# Log out and log back in
```

### Gazebo crashes or runs slowly

Try the CPU-only version or reduce Gazebo's real-time factor:

```bash
docker-compose up -d ur5e_ibvs_nogpu
```

## License

This project is open source and available under the MIT License.

## Author

Created for UR5/UR5e visual servoing research and education
(real hardware: UR5; simulation: UR5e in Gazebo).
