# ur5e_cam: Agent Guide

ROS 1 **Noetic** catkin workspace (Ubuntu 20.04 host, Python 3.8) for eye-in-hand visual-servoing research. It compares TS-PDC-LMI IBVS against classical IBVS and QMM-MPC, and also holds an ICINCO paper.

- **Real robot = UR5 CB-series** at `192.168.1.133`. **Gazebo model = UR5e.** Every `ur5e_*` name is legacy sim naming. Real bringup uses the `ur5_*` driver and MoveIt configs.
- This workspace is ROS 1 only (`roslaunch`, `rospy`, `catkin_make`). The ROS 2 port is a separate repo (`~/ur5e_ts_ibvs_ros2`).

## Start Here

- [README.md](README.md): Docker/Gazebo quick start and the real-UR5 boot script.
- [doc/codebase_overview.md](doc/codebase_overview.md): nodes, scripts, launch files and topics. Some numbers are stale, so trust the code.
- [doc/real_ur5_ts_ibvs_situation.md](doc/real_ur5_ts_ibvs_situation.md): real-robot launch order and live diagnostics.
- [doc/ethernet_setup.md](doc/ethernet_setup.md): robot network setup.
- [src/ur5e_ibvs/doc/TS_PDC_IBVS_LMI_Derivation.md](src/ur5e_ibvs/doc/TS_PDC_IBVS_LMI_Derivation.md): TS-PDC-LMI theory.
- [doc/tp_ud_ibvs_comparison.md](doc/tp_ud_ibvs_comparison.md): QMM/UD-TP background. Its numeric values are outdated.
- [project/.obsedian-vault/CLAUDE.md](project/.obsedian-vault/CLAUDE.md): current state, settled decisions and the "Do Not" list. `.gitignore` references the `obsedian` spelling, so don't rename the folder.

## Architecture

The D435 publishes images at 30 Hz. The controller node turns them into a camera-frame `TwistStamped` on `/servo_server/delta_twist_cmds`. A bridge converts that into joint commands on `/scaled_pos_joint_traj_controller/command`, which go to `ur_robot_driver`. The bridge is `moveit_servo` by default, or [src/twist_to_joint_trajectory](src/twist_to_joint_trajectory) when the run script gets `--bridge`.

| Controller | Node (`src/ur5e_ibvs/src/`) | Real launch (each has a `_servo` variant) | Run script |
|---|---|---|---|
| TS-PDC-LMI discrete (the paper's method) | `ur5e_ts_ibvs_lmi_discrete_node.cpp` | `ur5e_real_ts_ibvs_lmi_discrete.launch` | [scripts/run_ts_ibvs_real.sh](scripts/run_ts_ibvs_real.sh) |
| Classical IBVS baseline | `ur5e_ibvs_node.cpp` | `ur5e_real_ibvs_demo.launch` | [scripts/run_ibvs_classic_real.sh](scripts/run_ibvs_classic_real.sh) |
| QMM-MPC / UD-TP baseline | `ur5e_qmm_ibvs_mpc_node.cpp`, plus the `qmm_mpc_solver_node.py` CVXPY service | `ur5e_real_qmm_ibvs_mpc_ud.launch` | [scripts/run_qmm_ibvs_real.sh](scripts/run_qmm_ibvs_real.sh) |

- The TS and classical nodes run on image callbacks (no timer). QMM runs on a timer and republishes its last command at 30 Hz (zero-order hold).
- The other nodes in `src/ur5e_ibvs/src/` are legacy or Gazebo `*_demo.launch` variants, e.g. `ur5e_ts_pdc_node` and `ur5e_ts_ibvs_discrete_node`.
- These third-party packages are plain copies (not submodules). Don't edit them: `src/UR5e_Gripper_Gazebo`, `baldor`, `criutils`, `gazebo_ros_link_attacher`, `handeye`, `moveit_calibration`.

## Build and Test

```bash
cd ~/ur5e_cam && catkin_make && source devel/setup.bash
```

- Build with **`catkin_make`**, not `catkin build`. `build/` and `devel/` were created by `catkin_make`, and catkin_tools won't reuse them.
- The CMake cache pins `CATKIN_WHITELIST_PACKAGES=ur5e_ibvs`, so a plain `catkin_make` rebuilds only `ur5e_ibvs`. After editing the bridge, run `catkin_make --only-pkg-with-deps ur5e_ibvs twist_to_joint_trajectory`.
- `~/.bashrc` sources a different workspace (`~/daw`). Run `source devel/setup.bash` from this workspace before `roslaunch`, `rosrun` or `rospack`.
- There are no automated tests. Check C++ by compiling and Python with `python3 -m py_compile <file>`.
- Python is **3.8**. Don't use `match` or `X | Y` types. Built-in generics like `list[int]` need `from __future__ import annotations`.
- `search.exclude` hides `runs/`, `logs/` and `*.csv` from workspace search. To find recorder data, use `ls`/`find` or include ignored files.
- The Docker image is stale: the Dockerfile copies a root `launch/` folder that no longer exists. Real-robot work runs on host ROS.

## Real-Robot Safety

- **Never run commands that move the real robot yourself.** This covers `scripts/boot_ur5_real.sh`, `scripts/run_*_real.sh` and the `ur5e_real_*.launch` files. Give the user the command instead.
- The run-script defaults are deliberately small (e.g. TS: `vel_scale=0.05`, 2 cm/s linear and ~3°/s angular caps). Don't raise them unless asked.
- The tool0→camera mount flags (`--mx --my --mz --mr --mp --myaw`, default 0) must stay identical across all three controllers. A wrong mount rotation makes the robot move away from the target.

## Conventions

- C++17, one class per node, member names end in `_`.
- Params are private (`ros::NodeHandle nh("~")`), so `<param>` tags go inside the `<node>`.
- A new real-robot param needs all of these: a node default, a launch `<arg>` in both the plain and `_servo` launch, and a run-script flag.
- Keep the three real-robot run scripts and launch files wired the same way (bridge, depth, mount, recorder) so comparisons stay fair. If you change one, change the others or say why not.
- Depth comes from D435 aligned depth (`use_depth_for_Z`, `/camera/aligned_depth_to_color/image_raw`), so RealSense needs `align_depth:=true`. The nodes fall back to PnP or target-area depth if no valid sample.
- TS gains come from [src/ur5e_ibvs/scripts/solve_ts_pdc_lmi_discrete.py](src/ur5e_ibvs/scripts/solve_ts_pdc_lmi_discrete.py). It writes `src/ur5e_ibvs/config/ts_pdc_lmi_discrete_gains.{yaml,npz}`, which the node loads through the `gains_file` param.
- The solver hard-codes `Ts = 0.033`, which must match the launch/node `Ts`. Installed CVXPY solvers: CLARABEL, ECOS, OSQP, SCS (no MOSEK).
- When you change a launch default or tuning value, record why (a launch comment or a vault note).

## Data, Analysis, Paper

- The run scripts record to `runs/ibvs_metrics/<run_id>/<method>.csv` and then run [scripts/analyze_ibvs_metrics.py](scripts/analyze_ibvs_metrics.py) automatically.
- A bare `roslaunch` writes `recorder_<mode>_<YYYYMMDD_HHMMSS>.csv` to the workspace root. That path is hard-coded in [data_recorder.h](src/ur5e_ibvs/include/ur5e_ibvs/data_recorder.h), which also defines the columns.
- Recorder CSVs are experimental evidence. Never delete, rename or overwrite them. To triage a bad run offline before asking for a new robot run, use [scripts/diagnose_ibvs.py](scripts/diagnose_ibvs.py).
- The active paper is [template_icinco/paper_icinco.tex](template_icinco/paper_icinco.tex). `article/` is an older version and `template_icinco__/` is a standalone copy.
- Build the paper with `cd template_icinco && pdflatex paper_icinco && bibtex paper_icinco && pdflatex paper_icinco && pdflatex paper_icinco`.
- Paper figures come from `scripts/make_paper_*.py` and `scripts/plot_ts_pdc_lyapunov_smoothed.py`. Regenerate them instead of editing them by hand.

## Git

- The repo has only 2 commits. `scripts/`, `runs/`, `template_icinco/`, `project/` and many `src/ur5e_ibvs/` files are **untracked**, so git can't restore them.
- Never run `git clean`, `git reset --hard`, `git checkout -- .` or `git stash -u`.
- Don't run unscoped `sed -i` on untracked files.

## Working With This User

- Follow instructions precisely and stay on the stated goal. Don't assume, and don't invent functions, params or topics. Grep for the real names.
- Reuse existing values (launch args, YAML, `CameraInfo` intrinsics, shared helpers) instead of hard-coding copies.
- Do only the runs and checks the task needs.
