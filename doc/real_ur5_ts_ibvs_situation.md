# Real UR5 TS-IBVS — Situation Summary & Launch Guide

> Companion to:
> [README.md](../README.md), [doc/codebase_overview.md](codebase_overview.md),
> [doc/ethernet_setup.md](ethernet_setup.md),
> [doc/conversation_handoff_2026-04-16.md](conversation_handoff_2026-04-16.md),
> [doc/conversation_summary_2026-04-16.md](conversation_summary_2026-04-16.md),
> [doc/tp_ud_ibvs_comparison.md](tp_ud_ibvs_comparison.md),
> [src/ur5e_ibvs/doc/TS_PDC_IBVS_LMI_Derivation.md](../src/ur5e_ibvs/doc/TS_PDC_IBVS_LMI_Derivation.md).

---

## 1. Hardware reality (read this first)

| Item | What it actually is |
|------|---------------------|
| Arm  | **Real UR5 (CB-Series)** at `192.168.1.133` — *not* a UR5e, despite the workspace name `ur5e_cam` and the `ur5e_*` package tree. |
| Driver | `ur_robot_driver/ur5_bringup.launch` (CB-series), kinematics calib `~/my_robot_calibration.yaml`. |
| Camera | Intel **RealSense D435**, eye-in-hand, mounted on the wrist (`tool0`). Intrinsics fx=fy=554.25 px, 640×480. |
| Host PC | Ubuntu 20.04 / ROS Noetic, workspace `/home/boucherikator/ur5e_cam`. |
| Network | Direct Ethernet, host `enp4s0 = 192.168.1.10/24`, robot `192.168.1.133`. Full setup in [doc/ethernet_setup.md](ethernet_setup.md). |

Everything labelled "UR5e" in this repo refers to the **Gazebo simulation model** only. The real-robot bring-up commands all target the UR5 CB-series.

---

## 2. The controller — TS-IBVS, NOT classical IBVS

The real-hardware controller is **`ur5e_ts_ibvs_lmi_discrete_node`**, the most advanced node in the repo. It is **Takagi–Sugeno PDC with discrete-time LMI gains on the Chaumette reduced error**, *not* the textbook `v = -λ·L⁺·e` IBVS law.

Mathematical core (full derivation in [TS_PDC_IBVS_LMI_Derivation.md](../src/ur5e_ibvs/doc/TS_PDC_IBVS_LMI_Derivation.md)):

- 4 image points → raw error $e \in \mathbb{R}^8$, $L_e(Z) \in \mathbb{R}^{8\times 6}$.
- Standard 8D LMI design is **infeasible** (rank-deficient $B$).
- **Chaumette reduced state** (k>6 features): $x = \hat L_e^{+} e \in \mathbb{R}^6$ with $\hat L_e = L_e(s^{*}, Z_0)$ → square $B(Z) = \hat L_e^{+} L_e(Z) \in \mathbb{R}^{6\times 6}$.
- **Premise variable** $\alpha = 1/Z$, two-rule TS over depth vertices $Z_{\min}, Z_{\max}$ → $B_1, B_2$.
- **Discrete model** at $T_s = 0.033$ s: $x(k+1) = x(k) + T_s\,(h_{far}B_1 + h_{close}B_2)\,u(k)$.
- **PDC control law:** $u(k) = -(h_{far} F_1 + h_{close} F_2)\,x(k)$.
- **Stability:** discrete Lyapunov LMI $G_{ii}^\top P G_{ii} - P \prec 0$, gains pre-computed offline by [src/ur5e_ibvs/scripts/solve_ts_pdc_lmi_discrete.py](../src/ur5e_ibvs/scripts/solve_ts_pdc_lmi_discrete.py), loaded from [src/ur5e_ibvs/config/ts_pdc_lmi_discrete_gains.yaml](../src/ur5e_ibvs/config/ts_pdc_lmi_discrete_gains.yaml) ($B_1, B_2, F_1, F_2, P, \hat L_e^{+}, T_s, Z_0$).

So when this document or the launch files say "IBVS", read it as **TS-PDC-LMI Discrete IBVS** (a.k.a. TS-IBVS). Classical IBVS lives in `ur5e_ibvs_node.cpp` and is used only in simulation comparisons.

### Pipeline at runtime

```
RealSense → vision (4-point detection) → e ∈ ℝ⁸
        → x = L̂⁺·e (Chaumette reduction)
        → u = -(h_far·F1 + h_close·F2)·x          ── TwistStamped, frame = camera_color_optical_frame
        → /servo_server/delta_twist_cmds
        → twist_to_joint_trajectory_node          ── KDL J⁺ (damped), null-space gain DISABLED
        → /scaled_pos_joint_traj_controller/command
        → ur_robot_driver → real UR5
```

---

## 3. Launch order

### 3.1 One-shot bring-up: driver + MoveIt + RViz + RealSense

Script: [scripts/boot_ur5_real.sh](../scripts/boot_ur5_real.sh).

```bash
cd ~/ur5e_cam
bash scripts/boot_ur5_real.sh
```

What it does (each step in its own terminal tab):

1. Verify `enp4s0` is up; assign `192.168.1.10/24` if missing.
2. `ping 192.168.1.133` (UR5 controller).
3. `source devel/setup.bash`.
4. `roslaunch ur_robot_driver ur5_bringup.launch robot_ip:=192.168.1.133 kinematics_config:=~/my_robot_calibration.yaml`.
5. **Pause** — press *Play* on the **External Control** URCap on the teach pendant.
6. `roslaunch ur5_moveit_config moveit_planning_execution.launch` (MoveIt + RViz).
7. `roslaunch realsense2_camera rs_camera.launch` (color + aligned depth).

Run only one component:
```bash
bash scripts/boot_ur5_real.sh driver
bash scripts/boot_ur5_real.sh moveit
bash scripts/boot_ur5_real.sh realsense
```

### 3.2 Launch the TS-IBVS controller

Script: [scripts/run_ibvs_real.sh](../scripts/run_ibvs_real.sh).
Underlying launch: [src/ur5e_ibvs/launch/ur5e_real_ts_ibvs_lmi_discrete.launch](../src/ur5e_ibvs/launch/ur5e_real_ts_ibvs_lmi_discrete.launch).

```bash
# Defaults (deliberately tiny — safe even with bad mount calibration)
bash scripts/run_ibvs_real.sh
```

Key options:

| Flag | Meaning | Default |
|------|---------|---------|
| `--vel <s>` | Twist scale factor applied before the bridge | `0.05` (5 %) |
| `--lin <v>` | Hard cap on linear velocity (m/s) | `0.02` |
| `--ang <w>` | Hard cap on angular velocity (rad/s) | `0.05` |
| `--mx --my --mz` | `tool0 → d435_camera_link` translation (m) | `0 0 0` |
| `--mr --mp --myaw` | `tool0 → d435_camera_link` RPY (rad) | `0 0 0` |

The launch file publishes a single static TF chain `tool0 → d435_camera_link → … → camera_color_optical_frame`. The mount (first link) is the only physically calibrated piece; the internal D435 sub-chain uses REP-103 (same as URDF). The previous `handeye_static_tf.launch` was deleted to avoid dual publishers / orphan TF trees.

The bridge ([src/twist_to_joint_trajectory](../src/twist_to_joint_trajectory)) currently runs with `null_space_gain = 0.0` — the 0.3 default was attracting joints to a preferred posture and dominating the small IBVS twists.

---

## 4. Live diagnostics

[scripts/monitor_vel.py](../scripts/monitor_vel.py) prints, every 0.5 s, on one line:

- `||e||` — image error norm,
- twist `lin / ang` in `camera_color_optical_frame`,
- joint velocities out of the bridge,
- `delta_tool0` — XYZ drift of `tool0` in `base_link` since startup.

```bash
source devel/setup.bash
python3 scripts/monitor_vel.py
```

Subscribes to `/servo_server/delta_twist_cmds`,
`/scaled_pos_joint_traj_controller/command`,
`/ts_ibvs_lmi_discrete/error`, and reads `tool0` via TF.

Other useful debug topics (also in [doc/codebase_overview.md](codebase_overview.md)):

| Topic | Content |
|-------|---------|
| `/ts_ibvs_lmi_discrete/lyapunov` | $V(k)$, $\Delta V$ |
| `/ts_ibvs_lmi_discrete/ts_weights` | $h_{close}$, $h_{far}$ |
| `/ts_ibvs_lmi_discrete/reduced_state` | $x(k) \in \mathbb{R}^6$ |

---

## 5. Current state of the deployment

Working:

- ✅ Real UR5 bring-up end-to-end via `boot_ur5_real.sh`.
- ✅ Single TF chain `tool0 → camera_color_optical_frame` (no more orphan / collision).
- ✅ Bridge produces joint-trajectory commands that the robot accepts; tool0 moves.
- ✅ Vision pipeline detects and tracks the cube (verified in `rqt_image_view`).
- ✅ Null-space drift removed (`null_space_gain = 0.0`).
- ✅ Live monitoring tool ([scripts/monitor_vel.py](../scripts/monitor_vel.py)) is functional.

Open issue:

- ❌ **IBVS does not converge** on the real robot. With mount RPY = (0, 0, 0), the bridge interprets the camera-frame twist as if the optical axes coincided with `tool0` axes — they don't. Both sign conventions of the control law (`±F·x`) produce wrong base-frame motion, so this is a **rotation calibration** issue, not a sign / gain issue.
- Last live capture (control law `-F·x`): `lin ≈ (+0.017, +0.004, -0.005)` in cam-optical, joints ~0.3 mrad/s, `delta_tool0` grew `(+0.0007, +0.0005, +0.0004)` m over 11 s, `||e||` 0.645 → 0.651. The end-effector translates up–right–forward in `base_link` while the target lies to the left in the image.

### Next step (planned)

Empirically calibrate the `tool0 → d435_camera_link` rotation:

1. Send a fixed twist of e.g. $v_x^{\text{cam}} = +0.02$ m/s only and observe `delta_tool0` direction in `base_link`.
2. Repeat for $v_y, v_z$.
3. Solve for the 3×3 rotation that maps observed base-frame motions to the commanded camera-frame axes.
4. Convert to RPY and pass via `--mr --mp --myaw`.
5. Re-run TS-IBVS.

---

## 6. Quick reference — full sequence

```bash
# Terminal A — bring up the real UR5 stack
cd ~/ur5e_cam
bash scripts/boot_ur5_real.sh
# (press Play on External Control when prompted)

# Terminal B — live monitoring
source devel/setup.bash
python3 scripts/monitor_vel.py

# Terminal C — launch the TS-PDC-LMI Discrete IBVS controller
bash scripts/run_ibvs_real.sh
# or with a calibrated mount:
# bash scripts/run_ibvs_real.sh --mr 0 --mp 1.5707 --myaw 0
```

That's the full, current, real-robot TS-IBVS workflow.
