# UR5e IBVS Conversation Summary (up to 2026-04-16)

## 1) Main Objective
Implement and validate a Wang-style TP-MPC IBVS controller in Gazebo for UR5e, compare against existing TS-PDC approach, and keep implementation faithful to:
- Wang et al. 2014 (quasi-min-max MPC for IBVS)
- Wang et al. 2020 (efficient TP transformation via Uniform Design)

User priorities during this session:
- Robot must move reliably in simulation
- Convergence should be smooth (minimal oscillation)
- Stay faithful to Wang 2020 (without over-engineering)

---

## 2) What Was Implemented

### 2.1 New files created
- `src/ur5e_ibvs/scripts/tp_model_ud_build.py`
  - Uniform Design + HOSVD TP transformation workflow
  - Generates reduced UD vertex set
- `src/ur5e_ibvs/config/tp_ud_vertices.yaml`
  - UD-based TP vertices (reduced vertex model)
- `src/ur5e_ibvs/launch/ur5e_qmm_ibvs_mpc_ud_demo.launch`
  - Launch for UD-MPC variant
- `scripts/compare_controllers.py`
  - Offline comparison script
- `doc/tp_ud_ibvs_comparison.md`
  - Technical write-up

### 2.2 Existing files modified
- `src/ur5e_ibvs/scripts/qmm_mpc_solver_node.py`
  - Support for UD vertex YAML format
  - Solver behavior/tuning adjustments across debugging
- `src/ur5e_ibvs/src/ur5e_qmm_ibvs_mpc_node.cpp`
  - C++ runtime integration updates for solver calls and timing behavior

---

## 3) Critical Integration Issues Found and Fixed

### Issue A: Wrong source file being compiled
- A newer implementation existed as `.cpp.bak` while catkin built `.cpp`.
- Result: expected behavior changes were not active.
- Action: content aligned into the compiled `.cpp`, then rebuilt.

### Issue B: Service interface mismatch (`e_max` vs rectangular bounds)
- C++ node was sending `e_max`, but service expected:
  - `u_min`, `u_max`, `v_min`, `v_max`
  - `desired_positions_flat`
- Result: compile/runtime incompatibility.
- Action: C++ request fields restored to match `SolveMPC.srv`.

### Issue C: "Robot not moving"
Main causes observed:
1. Controller nodes not launched (only Gazebo running)
2. Solver infeasible (returns zero velocity)
3. In some runs, launch was canceled before steady operation

---

## 4) Runtime Behavior Observed During Testing

## 4.1 Successful convergence runs
In at least one key run:
- Controller started correctly
- Error dropped quickly
- System reached convergence and entered hold state

Observed pattern: error norm reduced from large initial values to low-pixel regime, then held.

## 4.2 Oscillation behavior
Even when converging, noticeable oscillation appeared in some runs:
- Error would decrease then bounce in low-error region
- Velocity direction flips occurred between updates
- Some episodes showed occasional large transient jumps

## 4.3 Feasibility and solver behavior
- CLARABEL sometimes failed and solver fell back to SCS.
- SCS produced `optimal_inaccurate` in some cycles.
- Some runs became repeatedly INFEASIBLE at startup (zero commands).

---

## 5) Tuning and Logic Changes Attempted During Debugging

### 5.1 Velocity decay / timing experiments
- Tried different `velocity_decay_tau` values (e.g., 0.2, 2.0, 0.5)
- Purpose: reduce stale-command overshoot between slower MPC solves
- Outcome: trade-off observed; no single value eliminated oscillation in all cases

### 5.2 Velocity limits
- Tried lowering `v_max` to reduce overshoot
- Outcome: in some runs this increased infeasibility and reduced control authority
- Reverted to paper-like values where needed

### 5.3 Convergence threshold
- Increased `convergence_threshold_px` from very tight value to a more practical value
- Purpose: avoid unnecessary hunting in sub-pixel/near-target region

### 5.4 Timing model handling (`Ts`)
Two interpretations were tested:
1. Strict fixed `Ts` (paper form)
2. Practical real-time `Ts` tied to measured interval (`actual_dt`)

Observed in this session:
- Strict fixed `Ts` could trigger persistent infeasibility in real runtime conditions.
- Using real elapsed interval improved feasibility in tested runs, at cost of strict paper-form invariance assumptions.

### 5.5 Constraint enforcement robustness
- Added post-solve clipping in solver output path to respect velocity bounds when approximate solver results are slightly off.

---

## 6) Key Technical Insight from the Session
Wang 2020 does not replace the Wang 2014 MPC control law; it mainly improves TP model transformation efficiency (UD-based vertex generation). The practical challenge in ROS/Gazebo is real-time optimization latency and solver reliability, which can dominate trajectory smoothness even when formulation is correct.

In short:
- Theoretical formulation can be correct
- But real-time solve latency/inaccuracy can still create oscillatory behavior

---

## 7) Current State at End of This Conversation Window
- Build issues were resolved after source/srv mismatches were fixed.
- Controller can run and move robot in some configurations.
- Oscillation still appears in certain operating conditions.
- Feasibility can still degrade depending on timing and startup conditions.

---

## 8) Open Issues To Continue From Here
1. Stabilize low-oscillation trajectory consistently across repeated runs
2. Reduce startup infeasibility probability
3. Decide final policy for `Ts` handling:
   - strict fixed-paper mode
   - practical real-time mode
4. Lock final solver strategy and tolerances for repeatable behavior

---

## 9) Practical Notes for Reproduction
Typical prerequisites before testing:
1. Start Gazebo world and robot
2. Move robot to view pose (`move_to_view_pose.py`)
3. Launch UD-MPC stack (`ur5e_qmm_ibvs_mpc_ud_demo.launch`)
4. Confirm nodes are present:
   - `/ur5e_qmm_ibvs_mpc`
   - `/qmm_mpc_solver_node`
   - `/twist_to_joint_trajectory`
5. Monitor:
   - `/qmm_ibvs_mpc/mpc_info`
   - controller terminal logs (`OK` vs `INFEAS`)

---

## 10) What This Summary Captures
This file captures the important decisions, fixes, and outcomes discussed throughout this conversation, including implementation changes, runtime diagnoses, and unresolved trajectory smoothness concerns.