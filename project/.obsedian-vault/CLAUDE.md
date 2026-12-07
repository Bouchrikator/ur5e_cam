# Project

This project is a ROS Noetic visual-servoing workspace for a real UR5 robot and a UR5e Gazebo simulation model. It combines classical IBVS/PBVS, TS-PDC-LMI visual servoing, and QMM-MPC research variants, with reproducible Docker workflows and an Obsidian vault for project memory and handoff.

## Tech Stack

| Layer | Tool |
|---|---|
| Robot middleware | ROS Noetic |
| Language | C++ and Python |
| Simulation | Gazebo (UR5e model) |
| Real hardware | UR5 (CB-Series) + Intel RealSense D435 |
| Control methods | IBVS, PBVS, TS-PDC-LMI, QMM-MPC |
| Optimization | CVXPY (QMM solver service) |
| Reproducibility | Docker / Docker Compose |
| Editor | Visual Studio Code |
| Knowledge base | Obsidian (local Markdown files) |
| AI assistant | GitHub Copilot |

## Current State

> Update this section every time you return after a break. Thirty seconds here saves five minutes of re-orientation.

**Last updated:** 2026-08-23

### Working
- Real-vs-sim distinction is documented and consistent across docs: real robot is UR5, Gazebo model is UR5e.
- Real UR5 bringup flow is scripted and documented (network setup, driver, MoveIt/RViz, RealSense D435).
- TS-PDC-LMI discrete controller stack is implemented, derivation is documented, and launch paths exist.
- QMM-MPC architecture, UD-TP transformation workflow, and debug history are documented.
- SOFA Docker launcher is restored and working for local scene execution.

### Broken / Blocked
- Real-hardware TS-IBVS convergence is still calibration-sensitive; camera mount rotation/extrinsic parity remains the key risk for wrong motion direction.
- QMM-MPC can still show oscillation/infeasibility depending on depth handling, model variant, and startup conditions.

### Focus right now
- Keep real-robot deployments stable and reproducible before changing control laws.
- Use TS-PDC-LMI discrete as baseline on real UR5 and compare QMM-MPC only under matched extrinsics and depth signals.
- Maintain high-quality handoff notes in this vault so experiments are repeatable.

## Key Decisions Made

These are settled. Do not reopen them without a good reason.

- **Robot identity:** Real hardware target is UR5 CB-Series at 192.168.1.133; UR5e naming is simulation-only legacy.
- **ROS baseline:** ROS Noetic on Ubuntu 20.04 remains the project baseline.
- **Camera setup:** Eye-in-hand Intel RealSense D435 is the default sensing configuration.
- **Primary real controller path:** TS-PDC-LMI discrete IBVS is the reference real-robot control pipeline.
- **Network convention:** Direct Ethernet with host interface enp4s0 on 192.168.1.10/24 to robot 192.168.1.133.
- **Knowledge management:** Project context is tracked in Markdown docs plus this Obsidian vault for continuity.

## File Map

```text
ur5e_cam/
├── .obsedian-vault/                         # Obsidian knowledge base
│   ├── CLAUDE.md                            # AI context file (this file)
│   ├── 00-inbox.md
│   ├── daily/
│   ├── specs/
│   ├── decisions/
│   ├── bugs/
│   └── retro/
├── doc/
│   ├── codebase_overview.md
│   ├── ethernet_setup.md
│   ├── real_ur5_ts_ibvs_situation.md
│   ├── qmm_mpc_real_debug_2026-05-11.md
│   ├── tp_ud_ibvs_comparison.md
│   ├── conversation_handoff_2026-04-16.md
│   └── conversation_summary_2026-04-16.md
├── src/
│   ├── ur5e_ibvs/                           # Main research package
│   │   ├── src/                             # C++ control nodes
│   │   ├── scripts/                         # Python tools, solvers, calibration
│   │   ├── launch/                          # ROS launch files
│   │   ├── config/                          # Gains, TP vertices, calibration
│   │   └── doc/TS_PDC_IBVS_LMI_Derivation.md
│   ├── UR5e_Gripper_Gazebo/
│   ├── twist_to_joint_trajectory/
│   └── gazebo_ros_link_attacher/
├── scripts/                                 # Boot, run, and experiment helpers
├── Dockerfile
├── docker-compose.yml
└── README.md
```

## Do Not

**Stop. Read the linked project docs before suggesting changes in these areas.**

- **Do not treat the real robot as UR5e.** Real hardware commands must target UR5 bringup and UR5 calibration assets.
- **Do not change camera mount/extrinsic assumptions casually.** Real convergence depends heavily on correct tool0-to-camera rotation.
- **Do not compare controllers under mismatched conditions.** Use matched Ts, depth source, visibility limits, and mount transform when evaluating TS vs QMM.
- **Do not rewrite launch defaults without documenting why.** Every tuning change must be logged with context and observed effect.
- **Do not edit unrelated files for style cleanup during control debugging.** Keep changes scoped to the active experiment.
- **Do not bypass network/interface checks for real runs.** Ethernet configuration is part of system correctness, not a peripheral detail.
