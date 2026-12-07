#!/usr/bin/env bash
# =============================================================================
# run_qmm_ibvs_real.sh
#
# Launch the QMM-MPC / UD-TP IBVS baseline on the REAL UR5 with the same
# RealSense, static TF, MoveIt Servo, recorder, and metric plotting workflow
# used by the classic IBVS and TS-PDC-LMI wrappers.
#
# Prerequisites (start these first via boot_ur5_real.sh):
#   - ur_robot_driver/ur5_bringup.launch  (External Control PLAYING on pendant)
#   - realsense2_camera/rs_camera.launch  (publishing /camera/color/image_raw)
#
# Usage:
#   bash scripts/run_qmm_ibvs_real.sh                         # all defaults
#   bash scripts/run_qmm_ibvs_real.sh --vel 0.05 --lin 0.02 --ang 0.05
#   bash scripts/run_qmm_ibvs_real.sh --bridge                 # fallback bridge
#   bash scripts/run_qmm_ibvs_real.sh --desired-z 0.40 --threshold-px 3.0
#   bash scripts/run_qmm_ibvs_real.sh --model 1param --solver CLARABEL
#   bash scripts/run_qmm_ibvs_real.sh --mz -0.05 --mp 1.5707 # tune mount TF
#   bash scripts/run_qmm_ibvs_real.sh check                  # only sanity checks
# =============================================================================
set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WS_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
SETUP_BASH="$WS_DIR/devel/setup.bash"

MODE="auto"
VEL_SCALE="0.05"
TS_MPC="0.03"
MAX_LIN="0.06"
MAX_LAT="0.06"
MAX_DEPTH="0.12"
MAX_ANG="0.10"
BRIDGE_DAMP="0.30"
BRIDGE_DT="0.05"
USE_SERVO=1
SERVO_LPF="2.0"
CUBE_SIZE="0.05"
CUBE_WIDTH="0.075"
CUBE_HEIGHT="0.060"
DESIRED_Z="0.4"
CAMERA_NAME="camera"
DEPTH_TOPIC="/camera/aligned_depth_to_color/image_raw"
USE_DEPTH_FOR_Z="true"
DEPTH_WINDOW="4"
THRESHOLD_PX="3.0"
RUN_ROOT="$WS_DIR/runs/ibvs_metrics"
RUN_TAG=""

MODEL_VARIANT="1param"
SOLVER="CLARABEL"
SOLVER_MAX_ITERS="1000"
SOLVER_EPS="1e-4"
QW_SCALE="1.0"
RW_SCALE="15000.0"
RW_LINEAR_SCALE="18000.0"
RW_ANGULAR_SCALE="30000.0"
DEPTH_EMA_ALPHA="0.8"
CORNER_EMA_ALPHA="0.65"
USE_VELOCITY_DECAY="false"
VELOCITY_DECAY_TAU="0.25"
COMMAND_FILTER_ALPHA="0.45"
STALE_COMMAND_TIMEOUT="0.30"
COMPENSATE_REFERENCE_POINT="true"

U_MIN_VIS="20.0"
U_MAX_VIS="620.0"
V_MIN_VIS="20.0"
V_MAX_VIS="460.0"

MOUNT_X="0.0";  MOUNT_Y="0.0";  MOUNT_Z="0.0"
# Match the classic IBVS and TS-PDC-LMI real wrappers by default. Override with
# --mr/--mp/--myaw only when using a measured hand-eye/mount calibration.
MOUNT_R="0.0";  MOUNT_P="0.0";  MOUNT_Yaw="0.0"

c_blue()  { printf '\033[1;34m%s\033[0m\n' "$*"; }
c_green() { printf '\033[1;32m%s\033[0m\n' "$*"; }
c_yel()   { printf '\033[1;33m%s\033[0m\n' "$*"; }
c_red()   { printf '\033[1;31m%s\033[0m\n' "$*" >&2; }

# ---------- argument parsing ----------
POS_ARGS=()
while [ $# -gt 0 ]; do
    case "$1" in
        --vel)          VEL_SCALE="$2";       shift 2 ;;
        --lin)          MAX_LIN="$2";         shift 2 ;;
        --lat|--lateral) MAX_LAT="$2";        shift 2 ;;
        --depth)        MAX_DEPTH="$2";       shift 2 ;;
        --ang)          MAX_ANG="$2";         shift 2 ;;
        --ts)           TS_MPC="$2";          shift 2 ;;
        --damp)         BRIDGE_DAMP="$2";     shift 2 ;;
        --dt)           BRIDGE_DT="$2";       shift 2 ;;
        --servo)        USE_SERVO=1;          shift 1 ;;
        --bridge|--no-servo) USE_SERVO=0;     shift 1 ;;
        --lpf)          SERVO_LPF="$2";       shift 2 ;;
        --cube|--cube-size) CUBE_SIZE="$2";   shift 2 ;;
        --desired-z|--z) DESIRED_Z="$2";      shift 2 ;;
        --camera-name)  CAMERA_NAME="$2";     shift 2 ;;
        --threshold-px) THRESHOLD_PX="$2";    shift 2 ;;
        --run-root)     RUN_ROOT="$2";        shift 2 ;;
        --tag)          RUN_TAG="$2";         shift 2 ;;
        --model|--model-variant) MODEL_VARIANT="$2"; shift 2 ;;
        --solver)       SOLVER="$2";          shift 2 ;;
        --iters)        SOLVER_MAX_ITERS="$2"; shift 2 ;;
        --eps)          SOLVER_EPS="$2";      shift 2 ;;
        --qw)           QW_SCALE="$2";        shift 2 ;;
        --rw)           RW_SCALE="$2";        shift 2 ;;
        --rw-lin)       RW_LINEAR_SCALE="$2"; shift 2 ;;
        --rw-ang)       RW_ANGULAR_SCALE="$2"; shift 2 ;;
        --depth-alpha)  DEPTH_EMA_ALPHA="$2"; shift 2 ;;
        --corner-alpha) CORNER_EMA_ALPHA="$2"; shift 2 ;;
        --decay)        USE_VELOCITY_DECAY="true"; shift 1 ;;
        --no-decay)     USE_VELOCITY_DECAY="false"; shift 1 ;;
        --decay-tau)    VELOCITY_DECAY_TAU="$2"; shift 2 ;;
        --filter-alpha) COMMAND_FILTER_ALPHA="$2"; shift 2 ;;
        --stale-timeout) STALE_COMMAND_TIMEOUT="$2"; shift 2 ;;
        --u-min-vis)    U_MIN_VIS="$2";       shift 2 ;;
        --u-max-vis)    U_MAX_VIS="$2";       shift 2 ;;
        --v-min-vis)    V_MIN_VIS="$2";       shift 2 ;;
        --v-max-vis)    V_MAX_VIS="$2";       shift 2 ;;
        --mx)           MOUNT_X="$2";         shift 2 ;;
        --my)           MOUNT_Y="$2";         shift 2 ;;
        --mz)           MOUNT_Z="$2";         shift 2 ;;
        --mr)           MOUNT_R="$2";         shift 2 ;;
        --mp)           MOUNT_P="$2";         shift 2 ;;
        --myaw)         MOUNT_Yaw="$2";       shift 2 ;;
        -h|--help|help) sed -n '1,32p' "$0"; exit 0 ;;
        *)              POS_ARGS+=("$1");    shift ;;
    esac
done
if [ "${#POS_ARGS[@]}" -ge 1 ]; then
    MODE="${POS_ARGS[0]}"
fi

# ---------- source ROS + workspace ----------
source /opt/ros/noetic/setup.bash
if [ ! -f "$SETUP_BASH" ]; then
    c_red "[error] Workspace not built: $SETUP_BASH not found."
    c_red "        Build it with:  cd $WS_DIR && catkin_make -j2 -l2"
    exit 1
fi
source "$SETUP_BASH"

# ---------- sanity checks ----------
do_checks() {
    local ok=1

    c_blue "[1/4] Is roscore running?"
    if rostopic list >/dev/null 2>&1; then
        c_green "  - rosmaster reachable"
    else
        c_red "  - No rosmaster found. Did you run scripts/boot_ur5_real.sh first?"
        ok=0
    fi

    c_blue "[2/4] Is the UR5 driver up?"
    if rostopic list 2>/dev/null | grep -q '^/joint_states$'; then
        if timeout 4 rostopic echo -n1 /joint_states >/dev/null 2>&1; then
            c_green "  - /joint_states is publishing"
        else
            c_red "  - /joint_states topic exists but no messages received in 4 s."
            c_red "    Press Play on the External Control program on the pendant."
            ok=0
        fi
    else
        c_red "  - /joint_states not published. Is ur5_bringup.launch up?"
        ok=0
    fi

    c_blue "[3/4] Is the RealSense camera publishing?"
    if rostopic list 2>/dev/null | grep -q "^/${CAMERA_NAME}/color/image_raw$"; then
        if timeout 4 rostopic echo -n1 "/${CAMERA_NAME}/color/image_raw" >/dev/null 2>&1; then
            c_green "  - /${CAMERA_NAME}/color/image_raw is publishing"
        else
            c_red "  - /${CAMERA_NAME}/color/image_raw exists but no frames in 4 s."
            ok=0
        fi
    else
        c_red "  - No /${CAMERA_NAME}/color/image_raw. Start RealSense:"
        c_red "        bash scripts/boot_ur5_real.sh realsense"
        ok=0
    fi

    c_blue "[4/4] Camera mount transform (tool0 -> camera_color_optical_frame)"
    c_green "  - xyz = ($MOUNT_X, $MOUNT_Y, $MOUNT_Z) m"
    c_green "  - rpy = ($MOUNT_R, $MOUNT_P, $MOUNT_Yaw) rad"
    c_yel   "    (override with --mx/--my/--mz/--mr/--mp/--myaw)"

    if [ "$USE_SERVO" -eq 1 ]; then
        c_blue "[5/5] moveit_servo prerequisites"
        if rosparam list 2>/dev/null | grep -q '^/robot_description_semantic$'; then
            c_green "  - /robot_description_semantic loaded (MoveIt move_group is up)"
        else
            c_red "  - /robot_description_semantic is NOT loaded."
            c_red "    Start MoveIt first:"
            c_red "        bash scripts/boot_ur5_real.sh moveit"
            c_red "    or run boot_ur5_real.sh with no arguments."
            ok=0
        fi
        if [ -x "/opt/ros/noetic/lib/moveit_servo/servo_server" ] \
           || rospack find moveit_servo >/dev/null 2>&1; then
            c_green "  - moveit_servo binary found"
        else
            c_red "  - moveit_servo not installed. Install with:"
            c_red "        sudo apt install ros-noetic-moveit-servo"
            ok=0
        fi
    fi

    return $((1 - ok))
}

if [ "$MODE" = "check" ]; then
    do_checks
    exit $?
fi

if ! do_checks; then
    c_red ""
    c_red "[abort] Prerequisites failed. Fix the issues above and try again."
    exit 2
fi

# ---------- final summary + safety nag ----------
if [ "$USE_SERVO" -eq 1 ]; then
    BRIDGE_DESC="moveit_servo (lpf=$SERVO_LPF, 100 Hz)"
else
    BRIDGE_DESC="twist_to_joint_trajectory (damp=$BRIDGE_DAMP, dt=$BRIDGE_DT, vel_scale=$VEL_SCALE)"
fi

cat <<EOF

$(c_blue "================ launching QMM-MPC IBVS ================")
  controller       = ur5e_qmm_ibvs_mpc_node + qmm_mpc_solver_node.py
  model / solver   = $MODEL_VARIANT / $SOLVER
    IK bridge        = $BRIDGE_DESC
  max_linear_vel   = $MAX_LIN  m/s
  max_angular_vel  = $MAX_ANG  rad/s
  desired_Z        = $DESIRED_Z m
  threshold        = $THRESHOLD_PX px
  visibility       = u[$U_MIN_VIS,$U_MAX_VIS], v[$V_MIN_VIS,$V_MAX_VIS]
  mount transform  = ($MOUNT_X, $MOUNT_Y, $MOUNT_Z) m / ($MOUNT_R, $MOUNT_P, $MOUNT_Yaw) rad
                     (tool0 -> camera_color_optical_frame)

$(c_yel "BEFORE YOU START:")
  • Pendant Speed slider at the top → set ≤ 30 %
  • Hand on the E-STOP (red button on the pendant)
  • If anything looks off, release E-STOP and re-Play to resume

  Press Ctrl-C in this terminal to stop the QMM-MPC IBVS node at any time.
$(c_blue "=======================================================")

EOF
read -r -p "$(c_yel '  Continue? [y/N] ')" yn
case "$yn" in
    y|Y|yes|YES) ;;
    *) c_red "Aborted by user."; exit 0 ;;
esac

# ---------- recorder / metrics output ----------
STAMP="$(date +%Y%m%d_%H%M%S)"
METHOD="qmm_mpc"
RUN_ID="${RUN_TAG:-${METHOD}_${STAMP}}"
RUN_DIR="$RUN_ROOT/$RUN_ID"
RECORD_CSV="$RUN_DIR/${METHOD}.csv"
mkdir -p "$RUN_DIR"
c_blue "Recording CSV: $RECORD_CSV"
c_blue "Metric plots:  $RUN_DIR/metrics"

# ---------- launch ----------
if [ "$USE_SERVO" -eq 1 ]; then
    roslaunch ur5e_ibvs ur5e_real_qmm_ibvs_mpc_ud_servo.launch \
        camera_name:="$CAMERA_NAME" \
        servo_lpf:="$SERVO_LPF" \
        Ts:="$TS_MPC" \
        max_linear_vel:="$MAX_LIN" \
        max_lateral_vel:="$MAX_LAT" \
        max_depth_vel:="$MAX_DEPTH" \
        max_angular_vel:="$MAX_ANG" \
        cube_size:="$CUBE_SIZE" \
        cube_width:="$CUBE_WIDTH" \
        cube_height:="$CUBE_HEIGHT" \
        desired_Z:="$DESIRED_Z" \
        depth_topic:="$DEPTH_TOPIC" \
        use_depth_for_Z:="$USE_DEPTH_FOR_Z" \
        depth_window:="$DEPTH_WINDOW" \
        model_variant:="$MODEL_VARIANT" \
        solver:="$SOLVER" \
        solver_max_iters:="$SOLVER_MAX_ITERS" \
        solver_eps:="$SOLVER_EPS" \
        qw_scale:="$QW_SCALE" \
        rw_scale:="$RW_SCALE" \
        rw_linear_scale:="$RW_LINEAR_SCALE" \
        rw_angular_scale:="$RW_ANGULAR_SCALE" \
        depth_ema_alpha:="$DEPTH_EMA_ALPHA" \
        corner_ema_alpha:="$CORNER_EMA_ALPHA" \
        use_velocity_decay:="$USE_VELOCITY_DECAY" \
        velocity_decay_tau:="$VELOCITY_DECAY_TAU" \
        command_filter_alpha:="$COMMAND_FILTER_ALPHA" \
        stale_command_timeout:="$STALE_COMMAND_TIMEOUT" \
        compensate_reference_point:="$COMPENSATE_REFERENCE_POINT" \
        convergence_threshold_px:="$THRESHOLD_PX" \
        u_min_vis:="$U_MIN_VIS" \
        u_max_vis:="$U_MAX_VIS" \
        v_min_vis:="$V_MIN_VIS" \
        v_max_vis:="$V_MAX_VIS" \
        record_data:=true record_csv:="$RECORD_CSV" \
        mount_x:="$MOUNT_X"  mount_y:="$MOUNT_Y"  mount_z:="$MOUNT_Z" \
        mount_roll:="$MOUNT_R" mount_pitch:="$MOUNT_P" mount_yaw:="$MOUNT_Yaw"
else
    roslaunch ur5e_ibvs ur5e_real_qmm_ibvs_mpc_ud.launch \
        camera_name:="$CAMERA_NAME" \
        vel_scale:="$VEL_SCALE" \
        bridge_damping:="$BRIDGE_DAMP" \
        bridge_dt:="$BRIDGE_DT" \
        max_linear_vel:="$MAX_LIN" \
        max_angular_vel:="$MAX_ANG" \
        cube_size:="$CUBE_SIZE" \
        desired_Z:="$DESIRED_Z" \
        model_variant:="$MODEL_VARIANT" \
        solver:="$SOLVER" \
        solver_max_iters:="$SOLVER_MAX_ITERS" \
        solver_eps:="$SOLVER_EPS" \
        qw_scale:="$QW_SCALE" \
        rw_scale:="$RW_SCALE" \
        rw_linear_scale:="$RW_LINEAR_SCALE" \
        rw_angular_scale:="$RW_ANGULAR_SCALE" \
        depth_ema_alpha:="$DEPTH_EMA_ALPHA" \
        corner_ema_alpha:="$CORNER_EMA_ALPHA" \
        convergence_threshold_px:="$THRESHOLD_PX" \
        u_min_vis:="$U_MIN_VIS" \
        u_max_vis:="$U_MAX_VIS" \
        v_min_vis:="$V_MIN_VIS" \
        v_max_vis:="$V_MAX_VIS" \
        record_data:=true record_csv:="$RECORD_CSV" \
        mount_x:="$MOUNT_X"  mount_y:="$MOUNT_Y"  mount_z:="$MOUNT_Z" \
        mount_roll:="$MOUNT_R" mount_pitch:="$MOUNT_P" mount_yaw:="$MOUNT_Yaw"
fi
ROS_STATUS=$?

if [ -s "$RECORD_CSV" ]; then
    python3 "$SCRIPT_DIR/analyze_ibvs_metrics.py" "$RECORD_CSV" \
        --method "$METHOD" \
        --out-dir "$RUN_DIR/metrics" \
        --threshold-px "$THRESHOLD_PX" \
        --lin-cap "$MAX_LIN" \
        --ang-cap "$MAX_ANG" \
        --image-width 640 --image-height 480 \
        --u-min-vis "$U_MIN_VIS" \
        --u-max-vis "$U_MAX_VIS" \
        --v-min-vis "$V_MIN_VIS" \
        --v-max-vis "$V_MAX_VIS"
else
    c_yel "No recorder CSV found at $RECORD_CSV; skipping metric analysis."
fi

exit "$ROS_STATUS"
