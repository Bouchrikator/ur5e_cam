# QMM-MPC Real UR5 Debug Notes — 2026-05-11

## Context

Workspace: `/home/boucherikator/ur5e_cam`

Main controller under debug:

- `src/ur5e_ibvs/src/ur5e_qmm_ibvs_mpc_node.cpp`
- `src/ur5e_ibvs/launch/ur5e_real_qmm_ibvs_mpc_ud_servo.launch`
- `scripts/run_qmm_ibvs_real.sh`

Reference controllers that behave better on the real robot:

- classic IBVS: `ur5e_ibvs_node.cpp`
- TS-PDC-LMI discrete: `ur5e_ts_ibvs_lmi_discrete_node.cpp`

Papers available in workspace:

- `Wang_2020_An Efficient TP Model Transformation Algorithm for Robust Visual Servoing in the Presence of Uncertain Data 20.pdf`
- `Chaumette_2007_Visual_servo_control_part_II_advanced_approaches.pdf`
- `doc/Chaumette_2006_Visual_servo_control_part_I_basic_approaches-2.pdf`

## Main observed problems

1. QMM velocities seemed wrong, but diagnostics showed the solver output is a model-descent direction.
2. The transform log initially showed raw camera-frame twist and published tool0 twist were identical because `tool0 -> camera_color_optical_frame` was identity.
3. QMM oscillated/circled instead of converging.
4. When the cube was rotated, QMM did not follow target rotation well.
5. Some runs became infeasible because feature corners jumped/permuted or started outside the visibility constraints.
6. Real cube dimensions are not square: about `0.075 m x 0.060 m`, not `0.05 m x 0.05 m`.
7. TS/classic do not suffer the same behavior, so QMM needed to match their real-robot geometry and depth handling.

## Important conclusions

### Solver convention is OK

QMM uses:

- error: `e = s - s*`
- model: `e(k+1) = e(k) + Ts * J * vc`

Diagnostics showed predicted norm decreased, e.g. `||e||=75 -> 74 px`. So the basic solver sign is not the root problem.

### Twist transform was a major issue

A direct static transform `tool0 -> camera_color_optical_frame` with identity RPY is wrong for an optical frame. It makes camera-frame commands execute as if camera axes equal `tool0` axes.

For a strict comparison with classic IBVS and TS-PDC-LMI, QMM should use the
same launch/wrapper extrinsic defaults as those two controllers. As of
2026-05-12, QMM real defaults were re-aligned to identity:

- `mount_roll = 0`
- `mount_pitch = 0`
- `mount_yaw = 0`

The previous diagnostic candidate was the RealSense optical-frame rotation:

- `mount_roll = -pi/2`
- `mount_pitch = 0`
- `mount_yaw = -pi/2`

If the physical mount differs, calibrate it with:

```bash
python3 scripts/identify_camera_axes.py
```

### Confirming the hypothesis away from the robot

Without a live robot run, the extrinsic/mount hypothesis cannot be proven
physically; it can only be checked for consistency against saved logs and launch
configuration. Use this three-level check:

1. **Configuration parity check**: QMM, classic IBVS, and TS-PDC-LMI must start
   with the same `tool0 -> camera_color_optical_frame` default. QMM now does:
   `mount_rpy = (0, 0, 0)`.
2. **Offline behavior check from recorder CSVs**: old QMM real runs should show
   poor actual image-error response compared with classic/TS even when the solver
   remains feasible. The helper script is:

   ```bash
   python3 scripts/diagnose_ibvs.py runs/recorder_qmm_mpc_20260511_150025.csv \
     runs/recorder_ibvs_classic_20260511_151359.csv \
     runs/recorder_ts_lmi_d_20260511_151221.csv
   ```

   Representative result from existing logs:

   - QMM `20260511_150025`: `err_norm 67.5 -> 208.9`,
     `centroid_toward_frac = 0.427`, `min_visibility_margin_px = -20.9`.
   - classic `20260511_151359`: `err_norm 0.384 -> 0.038`,
     `centroid_toward_frac = 0.790`, `min_visibility_margin_px = 85.7`.
   - TS `20260511_151221`: `err_norm 0.384 -> 0.011`,
     `centroid_toward_frac = 0.850`, `min_visibility_margin_px = 85.8`.

   This supports a real-world command/image mismatch for QMM, but does not alone
   isolate the mount transform from depth, corner ordering, saturation, or target
   visibility.
3. **Final confirmation requires one safe robot-side run**: run QMM after the
   identity-default alignment and compare the new recorder CSV with the old QMM
   log using `scripts/diagnose_ibvs.py`. If `centroid_toward_frac` rises toward
   the classic/TS range and visibility remains positive, the extrinsic/parity
   mismatch was a primary cause.

### Real depth should be used for QMM `Z`

Classic/TS use RealSense aligned depth on real robot. QMM was using planar pose/area-based depth, causing `Z` jumps and wrong Jacobians. QMM now subscribes to:

```text
/camera/aligned_depth_to_color/image_raw
```

and uses median depth around target centroid/corners when available.

### Corner matching needed reflections too

`cv::minAreaRect` can flip winding when the rectangular cube rotates. QMM previously matched only cyclic rotations. It now searches D4:

- 4 cyclic rotations
- 2 windings/reflections

This prevents mirrored feature order and helps rotation tracking.

### Cube geometry fixed

QMM now supports rectangular dimensions:

- `cube_width = 0.075`
- `cube_height = 0.060`

Aliases supported:

- `cube_size_x`
- `cube_size_y`

Desired pixels, pose estimation, and area-depth fallback use rectangular geometry.

## Current QMM real defaults after fixes

Launch: `ur5e_real_qmm_ibvs_mpc_ud_servo.launch`

Key defaults:

```text
Ts = 0.03
cube_width = 0.075
cube_height = 0.060
max_linear_vel = 0.06
max_lateral_vel = 0.06
max_depth_vel = 0.12
max_angular_vel = 0.10
rw_linear_scale = 18000
rw_angular_scale = 30000
solver_eps = 1e-4
use_depth_for_Z = true
command_filter_alpha = 0.45
use_velocity_decay = false
mount_rpy = (0, 0, 0)  # matched to classic IBVS and TS real defaults
```

Wrapper `scripts/run_qmm_ibvs_real.sh` was aligned with these defaults.

## Commands

Preferred run command:

```bash
bash scripts/run_with_metrics.sh qmm_mpc ur5e_ibvs ur5e_real_qmm_ibvs_mpc_ud_servo.launch
```

If overriding manually:

```bash
bash scripts/run_with_metrics.sh qmm_mpc ur5e_ibvs ur5e_real_qmm_ibvs_mpc_ud_servo.launch \
  Ts:=0.03 \
  cube_width:=0.075 cube_height:=0.060 \
  max_linear_vel:=0.06 max_lateral_vel:=0.06 max_depth_vel:=0.12 max_angular_vel:=0.10 \
  rw_angular_scale:=30000 command_filter_alpha:=0.45 use_depth_for_Z:=true
```

Build command used:

```bash
catkin_make --only-pkg-with-deps ur5e_ibvs --make-args ur5e_qmm_ibvs_mpc_node -j4
```

Launch validation:

```bash
roslaunch ur5e_ibvs ur5e_real_qmm_ibvs_mpc_ud_servo.launch --files
```

## Diagnostic logs to watch

Good startup indicators:

```text
[QMM-MPC] Loaded intrinsics from /camera/color/camera_info
[QMM-MPC] Target: cube_w=0.075m cube_h=0.06m
[QMM-MPC] Subscribing to depth topic: /camera/aligned_depth_to_color/image_raw
```

Important runtime diagnostics:

```text
[QMM-MPC] Z=... ||e||=current->predicted px ... vc=(...)
[QMM-MPC] twist camera_color_optical_frame raw ... -> tool0 ... p=(...)
```

After optical-frame mount fix, raw twist should generally not equal tool0 twist component-by-component.

## Metrics observed before final fixes

Example latest run before final depth/mount/D4 fixes:

- feasible solves: yes
- solver failure count: 0
- final max point error around 25 px
- saturation: 100%
- `Z` hovered around 0.56–0.61 instead of desired 0.4
- angular effort was very small compared to linear effort

Interpretation: QMM was feasible but translating/depth-chasing instead of rotating/aligning; likely wrong `Z` and wrong optical-frame transform.

## Remaining next step

Run the preferred command once. If it still rotates the wrong way or circles:

1. Do not change the solver first.
2. Run camera-axis calibration:

```bash
python3 scripts/identify_camera_axes.py
```

3. Use the resulting physical `mount_roll`, `mount_pitch`, `mount_yaw` in the launch/wrapper.

The remaining likely issue, if any, is physical camera mount calibration, not the QMM solver sign.
