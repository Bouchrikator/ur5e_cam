# ur5e_cam — Codebase Overview

> **Real vs. simulated robot.** The real hardware is a **UR5** (CB-Series),
> reached at `192.168.1.133` via `ur_robot_driver/ur5_bringup.launch`.
> The Gazebo model used in simulation is a **UR5e** (this is why the
> workspace, packages, and most launch files are named `ur5e_*`). Wherever
> this document references hardware bringup, networking, or RViz boot,
> it refers to the **real UR5**, not a UR5e.

**ROS Noetic** visual servoing research platform — **real UR5** (CB-Series)
and **simulated UR5e** (Gazebo) — with a wrist-mounted camera.  
Last read: 2026-04-23.

---

## Repository Layout

```
/home/boucherikator/ur5e_cam/
├── src/
│   ├── ur5e_ibvs/                  # Main package (18 C++ nodes, 29 Python scripts)
│   ├── UR5e_Gripper_Gazebo/        # Robot description, Gazebo, MoveIt!
│   ├── twist_to_joint_trajectory/  # Cartesian velocity → joint trajectory bridge
│   └── gazebo_ros_link_attacher/   # Dynamic attach/detach in Gazebo
├── build/                          # CMake artifacts
├── devel/                          # Built binaries/libraries
├── docker-compose.yml              # GPU + CPU-only services
├── docker/ros_entrypoint.sh
└── README.md
```

---

## Robot Hardware

> The simulation parameters below describe the **UR5e Gazebo model**.
> The **real robot is a UR5** (CB-Series) — same kinematic family, but uses
> the `ur5_*` driver/MoveIt configs (e.g. `ur_robot_driver/ur5_bringup.launch`,
> `ur5_moveit_config/moveit_planning_execution.launch`).


| Component | Details |
|-----------|---------|
| Arm | UR5e (6-DOF) |
| Gripper | Robotiq 85 |
| Eye-in-hand camera | Intel RealSense D435, fx=fy=554.25 px, 640×480 |
| Eye-to-hand camera | Fixed workspace camera on pedestal |
| Target | 5 cm red cube (HSV tracking) or AprilTag markers |
| Cable model | 60-segment flexible cable (Gazebo, ~0.96 m) |

**Camera intrinsics:** px = py = 554.254691, u0 = 320.5, v0 = 240.5  
**eMc calibration:** `src/ur5e_ibvs/config/eMc.yaml` (4×4 SE(3), Tsai-Lenz, 2026-04-10)

---

## Key Parameters

| Parameter | Value |
|-----------|-------|
| Sampling period Ts | 0.033 s (30 Hz) |
| Desired depth Z₀ | 0.4 m |
| Depth range (TS fuzzy) | Z ∈ [0.2, 1.0] m |
| Max linear velocity | 0.1 m/s |
| Max angular velocity | 0.3 rad/s |
| Convergence threshold | 0.005–0.025 px |
| Classical gain λ | 0.5 |
| TS gains λ_close/far | 0.7 / 0.3 |
| TP model vertices | 18 (HOSVD ranks [3,3,2]) |
| TP reconstruction error | 5.79×10⁻¹³ |

---

## C++ Nodes — `src/ur5e_ibvs/src/`

### Classical / Standard IBVS

| File | Algorithm |
|------|-----------|
| `ur5e_ibvs_node.cpp` | Classical IBVS via ViSP `vpServo` — `v = -λ·L⁺·e` |
| `ur5e_pbvs_node.cpp` | Position-Based VS (full 3D pose, 6 DOF) |
| `ur5e_hybrid_vs_node.cpp` | 2½D hybrid IBVS + PBVS |
| `ur5e_ibvs_full_node.cpp` | IBVS with explicit interaction matrix computation |
| `ur5e_ibvs_4point_node.cpp` | 4-point corner detection (OpenCV FAST/Harris) |
| `ur5e_ibvs_visp_node.cpp` | Pure ViSP 4-point IBVS |
| `ur5e_ibvs_simple_node.cpp` | Minimal ViSP IBVS (tutorial pattern) |
| `ur5e_visp_ibvs_node.cpp` | Pure ViSP `vpServo` interaction matrix |

### Sensor Variants

| File | Sensor |
|------|--------|
| `ur5e_ibvs_apriltag_node.cpp` | AprilTag markers, eye-in-hand, TF2 |
| `ur5e_apriltag_ibvs_node.cpp` | AprilTag, scene camera (eye-to-hand) |
| `ur5e_ibvs_d435_node.cpp` | RGB-D RealSense D435 (real depth) |

### Takagi-Sugeno Fuzzy Control

| File | Description |
|------|-------------|
| `ur5e_ts_ibvs_node.cpp` | Continuous TS-IBVS — sector nonlinearity on 1/Z, 2 rules, PDC blending |
| `ur5e_ts_pdc_node.cpp` | TS with PDC controller (LMI-computed gains) |
| `ur5e_ts_ibvs_discrete_node.cpp` | Discrete-time TS-IBVS, Euler: x(k+1)=x(k)+Ts·B(k)·u(k) |
| `ur5e_ts_ibvs_lmi_node.cpp` | Continuous TS-LMI, Chaumette reduced error x=L̂⁺e ∈ ℝ⁶ |
| `ur5e_ts_ibvs_lmi_discrete_node.cpp` | **★ Most advanced** — discrete TS-PDC, LMI gains, Lyapunov diagnostics |
| `ur5e_ts_ibvs_lmi_discrete_eth_node.cpp` | Same but eye-to-hand (sign flip per Chaumette 2007 eq.[6.9]) |

### Optimal / MPC Control

| File | Description |
|------|-------------|
| `ur5e_qmm_ibvs_mpc_node.cpp` | Quasi-Min-Max MPC (Wang 2014), TP polytope, online CVXPY SDP |

---

## Visual Servoing Theory

### Interaction Matrix (per image point at (x,y,Z))
```
L = [-1/Z,     0, x/Z,   xy,   -(1+x²),  y ]
    [    0, -1/Z, y/Z, 1+y²,       -xy, -x ]
```
4 points → e ∈ ℝ⁸, L ∈ ℝ⁸ˣ⁶

### Classical IBVS
```
v_c = -λ · L⁺ · e
```

### TS Fuzzy (continuous)
- Premise variable: α = 1/Z ∈ [α_min, α_max]
- Memberships: h_far = (α_max − α)/(α_max − α_min), h_close = 1 − h_far
- PDC control: `v = h_far·v_far + h_close·v_close`

### Discrete-Time TS-PDC-LMI (★ `ur5e_ts_ibvs_lmi_discrete_node.cpp`)
- State (Chaumette reduced): `x(k) = L̂⁺ · e(k) ∈ ℝ⁶`, L̂ = L_e(s*, Z₀)
- Model: `x(k+1) = x(k) + Ts·(h_far·B1 + h_close·B2)·u(k)`
- Control: `u(k) = −(h_far·F1 + h_close·F2)·x(k)`
- Closed-loop: `x(k+1) = Σᵢⱼ hᵢhⱼ · Gᵢⱼ · x(k)`
- Stability: `Gᵢᵢᵀ·P·Gᵢᵢ − P < 0`, |λ(G)| < 1
- Lyapunov: `V(k) = x(k)ᵀ·P·x(k)`, ΔV < 0

### Quasi-Min-Max MPC (Wang 2014)
- TP model: Tensor Product decomposition of Jacobians (18 vertices, ranks [3,3,2])
- Online SDP via CVXPY minimizes worst-case cost γ
- Visibility constraints: rectangular pixel bounds per feature point
- Horizon N=1 (receding horizon)

---

## Python Scripts — `src/ur5e_ibvs/scripts/`

### LMI / Controller Synthesis (offline)
| Script | Purpose |
|--------|---------|
| `solve_ts_lmi.py` | Verify continuous TS-LMI feasibility (3 LMI conditions) |
| `solve_ts_lmi_reduced.py` | Reduced-state (Chaumette) LMI |
| `solve_ts_pdc_lmi.py` | PDC gain synthesis via LMI |
| `solve_ts_pdc_lmi_discrete.py` | Discrete-time PDC LMI synthesis |
| `solve_ts_lmi_synthesis.py` | Full F1, F2 gain synthesis |
| `verify_lmis.py` | Offline LMI feasibility check |
| `realtime_lmi_solver.py` | Online LMI solver ROS service |

### TP Model
| Script | Purpose |
|--------|---------|
| `tp_model_build.py` | HOSVD decomposition of Jacobians → TP vertices |
| `tp_model_ud_build.py` | UD (5-param: u,v,1/Z,kx,ky) variant |

### MPC Service (real-time)
| Script | Purpose |
|--------|---------|
| `qmm_mpc_solver_node.py` | ROS service — CVXPY SDP solver (Wang 2014), per-point LMIs |

### Robot Control
| Script | Purpose |
|--------|---------|
| `move_to_view_pose.py` | Preset arm poses: default/high/low/left/right/table |
| `move_cube_circle.py` | Move red cube in circle (tracking demo) |
| `joint_teleop.py` | Manual joint-space teleoperation |

### Calibration
| Script | Purpose |
|--------|---------|
| `solve_eyeinhand_calibration.py` | Tsai-Lenz eye-in-hand → eMc.yaml |
| `collect_calibration_data.py` | Collect pose pairs |
| `calibrate_d435.py` | RealSense intrinsic calibration |
| `eye_to_hand_calibration.py` | Scene camera calibration |

### Visualization / Analysis
| Script | Purpose |
|--------|---------|
| `ibvs_plotter_enhanced.py` | IBVS error trajectory |
| `ts_ibvs_plotter_enhanced.py` | TS fuzzy weights + Lyapunov |
| `ts_lmi_plotter_enhanced.py` | TS-LMI Lyapunov stability plots |
| `pbvs_plotter_enhanced.py` | PBVS trajectory |
| `hybrid_vs_plotter_enhanced.py` | Hybrid VS |
| `plot_ts_pdc_lyapunov.py` | PDC Lyapunov stability |
| `plot_compare_cont_disc.py` | Continuous vs discrete comparison |
| `diagnose_ibvs.py` | Debug convergence issues |

---

## Launch Files — `src/ur5e_ibvs/launch/`

| Launch File | Controller |
|-------------|------------|
| `ur5e_ibvs_demo.launch` | Classical IBVS |
| `ur5e_ibvs_full_demo.launch` | Full IBVS |
| `ur5e_ibvs_4point_demo.launch` | 4-point corners |
| `ur5e_pbvs_demo.launch` | PBVS |
| `ur5e_hybrid_vs_demo.launch` | Hybrid VS |
| `ur5e_ts_ibvs_demo.launch` | Continuous TS-IBVS |
| `ur5e_ts_pdc_demo.launch` | TS-PDC |
| `ur5e_ts_ibvs_discrete_demo.launch` | Discrete TS-IBVS |
| `ur5e_ts_ibvs_lmi_demo.launch` | Continuous TS-LMI |
| `ur5e_ts_ibvs_lmi_discrete_demo.launch` | **★ Discrete TS-LMI** (loads `ts_pdc_lmi_discrete_gains.yaml`) |
| `ur5e_ts_ibvs_lmi_discrete_eth_demo.launch` | Eye-to-hand variant |
| `ur5e_ts_ibvs_plot.launch` | TS-IBVS + plotting |
| `ur5e_ibvs_apriltag_demo.launch` | AprilTag IBVS |
| `ur5e_ibvs_d435_demo.launch` | RGB-D IBVS |
| `ur5e_qmm_ibvs_mpc_demo.launch` | QMM-MPC |
| `ur5e_qmm_ibvs_mpc_ud_demo.launch` | QMM-MPC (UD model) |
| `ur5e_real_ts_ibvs_lmi_discrete.launch` | **Real robot deployment (real UR5, not UR5e)** |
| `calibrate_eyeinhand.launch` | Eye-in-hand calibration |

Each launch file: sets camera topics, intrinsics, loads YAML gains, spawns twist-to-joint bridge.

---

## Configuration Files — `src/ur5e_ibvs/config/`

| File | Contents |
|------|---------|
| `ts_pdc_lmi_discrete_gains.yaml` | B1,B2 ∈ ℝ⁶ˣ⁶, F1,F2 ∈ ℝ⁶ˣ⁸, P ∈ ℝ⁶ˣ⁶, L_hat_pinv ∈ ℝ⁸ˣ⁶, Ts=0.033, Z₀=0.5 |
| `ts_pdc_lmi_gains.yaml` | Continuous-time PDC gains |
| `tp_vertices.yaml` | 18 TP vertices, HOSVD ranks [3,3,2], kx=ky=554.25 |
| `tp_ud_vertices.yaml` | UD model (5-param: u,v,1/Z,kx,ky) |
| `eMc.yaml` | 4×4 SE(3) end-effector→camera (calibrated 2026-04-10) |
| `rPc.yaml` | Robot→camera transform |
| `apriltag_tags.yaml` | AprilTag marker definitions (tag36h11 family) |
| `calibration_data_20260410_160056.yaml` | Pose pairs used for eMc calibration |

---

## URDF / XACRO — `src/UR5e_Gripper_Gazebo/src/myur5e/myur5e_description/urdf/`

| File | Description |
|------|-------------|
| `myur5e_robot.urdf.xacro` | Main assembly: UR5e + gripper + D435 + overview camera + table |
| `realsense_d435.urdf.xacro` | Wrist RGB-D camera, parent: ee_link |
| `my_overview_camera.urdf.xacro` | Fixed scene camera on pedestal |
| `objects/mypedestal.urdf.xacro` | Robot stand |
| `objects/mytable.urdf.xacro` | Work table |

Cable: `src/ur5e_ibvs/urdf/cable_model.urdf.xacro` — 60 segments, revolute Y+X joints, kp=10⁷

---

## Gazebo Models — `src/ur5e_ibvs/models/`

| Model | Description |
|-------|-------------|
| `red_cube/` | 5 cm target cube (HSV tracked), ViSP tracker config |
| `apriltag_cube/` | AprilTag-marked cube |
| `apriltag_0/` | Single AprilTag |
| `green_dot.sdf` | Eye-to-hand target |
| `cable_anchor.sdf` | Cable fixed point |

---

## Twist-to-Joint Bridge — `src/twist_to_joint_trajectory/`

**File:** `src/twist_to_joint_trajectory_node.cpp`

- KDL chain: base_link → wrist_3_link
- Jacobian pseudo-inverse with Tikhonov damping (default 0.05)
- Null-space joint limit avoidance (margin 0.15 rad, gain 0.5)
- Velocity scaling 2.0×
- Sub: `/servo_server/delta_twist_cmds` (TwistStamped)
- Pub: `/myur5e_arm_controller/command` (JointTrajectory)

---

## ROS Topics

| Topic | Direction | Type |
|-------|-----------|------|
| `/myur5e/wrist_camera/wrist_image_raw` | in | sensor_msgs/Image |
| `/joint_states` | in | sensor_msgs/JointState |
| `/apriltag_detections` | in | apriltag_ros |
| `/servo_server/delta_twist_cmds` | out (controller) | geometry_msgs/TwistStamped |
| `/myur5e_arm_controller/command` | out (bridge) | trajectory_msgs/JointTrajectory |
| `/ibvs/error` | debug | std_msgs/Float64MultiArray |
| `/ts_ibvs_lmi_discrete/lyapunov` | debug | V(k), ΔV |
| `/ts_ibvs_lmi_discrete/ts_weights` | debug | h_close, h_far |
| `/ts_ibvs_lmi_discrete/reduced_state` | debug | x(k) ∈ ℝ⁶ |
| `*/visualization` | debug | sensor_msgs/Image (annotated) |

**ROS Service:** `/qmm_mpc_solver` — SolveMPC.srv (C++ client → Python CVXPY node)

---

## Academic References

| Paper | Implementation |
|-------|---------------|
| Chaumette 2006/2007 — IBVS, eye-to-hand formulation | All IBVS nodes; ETH sign flip |
| Tanaka & Wang 2001 — Discrete TS LMI stability | `ur5e_ts_ibvs_lmi_discrete_node.cpp` |
| Wang et al. 2014 — QMM-MPC with TP model (Asian J. Control) | `ur5e_qmm_ibvs_mpc_node.cpp` |
| Bueno-Lopez et al. 2012 — Fuzzy vs non-fuzzy 2D VS | TS-IBVS nodes |
| ViSP tutorial (INRIA) — servoFrankaIBVS | `ur5e_ibvs_simple_node.cpp` |

---

## Docker

```yaml
# docker-compose.yml
services:
  ur5e_ibvs:       # NVIDIA GPU runtime, X11 passthrough
  ur5e_ibvs_nogpu: # CPU-only fallback
```
Base: ROS Noetic (Ubuntu 20.04)

---

## Build

```bash
cd /home/boucherikator/ur5e_cam
catkin_make
source devel/setup.bash
```

**Dependencies:** roscpp, OpenCV, ViSP, Eigen3, apriltag_ros, tf2_ros, visp_bridge, KDL, CVXPY (Python)
