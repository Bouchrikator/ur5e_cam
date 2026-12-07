#!/usr/bin/env bash
# =============================================================================
# run_ts_ibvs_real.sh
#
# Launch the discrete-time TS-PDC-LMI IBVS node on the REAL UR5.
#
# Prerequisites (start these first via boot_ur5_real.sh):
#   - ur_robot_driver/ur5_bringup.launch  (External Control PLAYING on pendant)
#   - realsense2_camera/rs_camera.launch  (publishing /camera/color/image_raw)
#   - MoveIt is required by the default MoveIt Servo bridge
#
# Usage:
#   bash scripts/run_ts_ibvs_real.sh                       # all defaults (MoveIt Servo)
#   bash scripts/run_ts_ibvs_real.sh --lin 0.05 --ang 0.10
#   bash scripts/run_ts_ibvs_real.sh --gain 15             # multiply LMI gains by 15 at runtime
#   bash scripts/run_ts_ibvs_real.sh --bridge --damp 0.10 --dt 0.03 # fallback bridge
#   bash scripts/run_ts_ibvs_real.sh --lpf 5               # heavier moveit_servo low-pass
#   bash scripts/run_ts_ibvs_real.sh --mz -0.05 --mp 1.5707  # tune mount TF
#   bash scripts/run_ts_ibvs_real.sh check                 # only run sanity checks
#
# Camera mount:
#   The launch file publishes the d435_camera_link / depth / color / *_optical
#   chain off tool0 with REP-103 rotations (same as the simulation URDF).
#   Only the FIRST link (tool0 -> d435_camera_link) depends on the physical
#   mount, controlled via --mx/--my/--mz/--mr/--mp/--myaw (default all 0).
#
# Defaults (tiny on purpose so a bad calibration cannot damage anything):
#   vel_scale       = 0.05   (5%   of commanded twist)
#   max_linear_vel  = 0.02   (2 cm/s hard cap)
#   max_angular_vel = 0.05   (~3 deg/s hard cap)
# =============================================================================
set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WS_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
SETUP_BASH="$WS_DIR/devel/setup.bash"

# Defaults — overridden by CLI flags below
MODE="auto"
VEL_SCALE="0.05"
MAX_LIN="0.02"
MAX_ANG="0.05"
GAIN_SCALE="1.0"
BRIDGE_DAMP="0.30"
BRIDGE_DT="0.05"
USE_SERVO=1           # default: use moveit_servo for the real-robot comparison
SERVO_LPF="2.0"      # moveit_servo low-pass filter coefficient
CUBE_X="0.075"
CUBE_Y="0.06"
USE_DEPTH="true"     # override Z with D435 aligned depth
RUN_ROOT="$WS_DIR/runs/ibvs_metrics"
RUN_TAG=""
THRESHOLD_PX="3.0"
U_MIN_VIS="20.0"
U_MAX_VIS="620.0"
V_MIN_VIS="20.0"
V_MAX_VIS="460.0"

# Physical mount of the D435 on the wrist (tool0 -> d435_camera_link).
# The d435 internal chain (camera_link -> depth -> color -> *_optical) is
# already published with REP-103 rotations by the launch file, so this
# transform only needs to describe how the camera body is bolted to tool0.
# Tune these once empirically; start with all zeros if you don't know yet.
MOUNT_X="0.0";  MOUNT_Y="0.0";  MOUNT_Z="0.0"
MOUNT_R="0.0";  MOUNT_P="0.0";  MOUNT_Yaw="0.0"

c_blue()  { printf '\033[1;34m%s\033[0m\n' "$*"; }
c_green() { printf '\033[1;32m%s\033[0m\n' "$*"; }
c_yel()   { printf '\033[1;33m%s\033[0m\n' "$*"; }
c_red()   { printf '\033[1;31m%s\033[0m\n' "$*" >&2; }

# ---------- argument parsing ----------
# (positional 'manual' / 'auto' / 'check' + named --vel / --lin / --ang)
POS_ARGS=()
while [ $# -gt 0 ]; do
    case "$1" in
        --vel)  VEL_SCALE="$2"; shift 2 ;;
        --lin)  MAX_LIN="$2";   shift 2 ;;
        --ang)  MAX_ANG="$2";   shift 2 ;;
        --gain) GAIN_SCALE="$2"; shift 2 ;;
        --damp) BRIDGE_DAMP="$2"; shift 2 ;;
        --dt)   BRIDGE_DT="$2";  shift 2 ;;
        --servo) USE_SERVO=1;     shift 1 ;;
        --bridge|--no-servo) USE_SERVO=0; shift 1 ;;
        --lpf)  SERVO_LPF="$2";  shift 2 ;;
        --cubex) CUBE_X="$2";    shift 2 ;;
        --cubey) CUBE_Y="$2";    shift 2 ;;
        --no-depth) USE_DEPTH="false"; shift 1 ;;
        --run-root) RUN_ROOT="$2"; shift 2 ;;
        --tag)  RUN_TAG="$2"; shift 2 ;;
        --threshold-px) THRESHOLD_PX="$2"; shift 2 ;;
        --u-min-vis) U_MIN_VIS="$2"; shift 2 ;;
        --u-max-vis) U_MAX_VIS="$2"; shift 2 ;;
        --v-min-vis) V_MIN_VIS="$2"; shift 2 ;;
        --v-max-vis) V_MAX_VIS="$2"; shift 2 ;;
        --mx)   MOUNT_X="$2";   shift 2 ;;
        --my)   MOUNT_Y="$2";   shift 2 ;;
        --mz)   MOUNT_Z="$2";   shift 2 ;;
        --mr)   MOUNT_R="$2";   shift 2 ;;
        --mp)   MOUNT_P="$2";   shift 2 ;;
        --myaw) MOUNT_Yaw="$2"; shift 2 ;;
        -h|--help|help)
            sed -n '1,30p' "$0"; exit 0 ;;
        *) POS_ARGS+=("$1"); shift ;;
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
        # Wait up to ~4 s for an actual message — the cold-start latency of
        # rostopic echo is ~1.5 s, so a too-short timeout gives a false negative.
        if timeout 4 rostopic echo -n1 /joint_states >/dev/null 2>&1; then
            c_green "  - /joint_states is publishing"
        else
            c_red "  - /joint_states topic exists but no messages received in 4 s."
            c_red "    Is the External Control program PLAYING on the teach pendant?"
            c_red "    Check the driver tab for 'Robot ready to receive control commands'."
            ok=0
        fi
    else
        c_red "  - No /joint_states topic. Start the driver:"
        c_red "        bash scripts/boot_ur5_real.sh driver"
        c_red "        (and press Play on the External Control program)"
        ok=0
    fi

    c_blue "[3/4] Is the RealSense camera up?"
    if rostopic list 2>/dev/null | grep -q '^/camera/color/image_raw$'; then
        local hz
        hz="$(timeout 3 rostopic hz -w 5 /camera/color/image_raw 2>&1 | grep -oP 'average rate: \K[0-9.]+' | head -1)"
        if [ -n "$hz" ]; then
            c_green "  - /camera/color/image_raw publishing at ~${hz} Hz"
        else
            c_yel  "  - /camera/color/image_raw exists but no frames yet (camera warming up?)"
        fi
    else
        c_red "  - No /camera/color/image_raw. Start RealSense:"
        c_red "        bash scripts/boot_ur5_real.sh realsense"
        ok=0
    fi

    c_blue "[4/4] Camera mount transform (tool0 -> camera_color_optical_frame)"
    c_green "  - xyz = ($MOUNT_X, $MOUNT_Y, $MOUNT_Z) m"
    c_green "  - rpy = ($MOUNT_R, $MOUNT_P, $MOUNT_Yaw) rad"
    c_yel   "    (override with --mx/--my/--mz/--mr/--mp/--myaw)"

    if [ "$USE_SERVO" -eq 1 ]; then
        c_blue "[5/5] moveit_servo prerequisites (only needed with --servo)"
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

$(c_blue "=================== launching IBVS ====================")
  IK bridge        = $BRIDGE_DESC
  gain_scale       = $GAIN_SCALE
  max_linear_vel   = $MAX_LIN  m/s
  max_angular_vel  = $MAX_ANG  rad/s
    metric visibility= u[$U_MIN_VIS,$U_MAX_VIS], v[$V_MIN_VIS,$V_MAX_VIS]
  mount transform  = ($MOUNT_X, $MOUNT_Y, $MOUNT_Z) m / ($MOUNT_R, $MOUNT_P, $MOUNT_Yaw) rad
                     (tool0 -> camera_color_optical_frame)

$(c_yel "BEFORE YOU START:")
  • Pendant Speed slider at the top → set ≤ 30 %
  • Hand on the E-STOP (red button on the pendant)
  • If anything looks off, release E-STOP and re-Play to resume

  Press Ctrl-C in this terminal to stop the IBVS node at any time.
$(c_blue "=======================================================")

EOF
read -r -p "$(c_yel '  Continue? [y/N] ')" yn
case "$yn" in
    y|Y|yes|YES) ;;
    *) c_red "Aborted by user."; exit 0 ;;
esac

# ---------- recorder / metrics output ----------
STAMP="$(date +%Y%m%d_%H%M%S)"
METHOD="ts_lmi_d"
RUN_ID="${RUN_TAG:-${METHOD}_${STAMP}}"
RUN_DIR="$RUN_ROOT/$RUN_ID"
RECORD_CSV="$RUN_DIR/${METHOD}.csv"
mkdir -p "$RUN_DIR"
c_blue "Recording CSV: $RECORD_CSV"
c_blue "Metric plots:  $RUN_DIR/metrics"

# ---------- launch ----------
if [ "$USE_SERVO" -eq 1 ]; then
    c_blue "Using moveit_servo as the IK bridge (lpf=$SERVO_LPF)."
    c_yel  "  Make sure 'roslaunch ur5_moveit_config moveit_planning_execution.launch' is running."
    roslaunch ur5e_ibvs ur5e_real_ts_ibvs_lmi_discrete_servo.launch \
        max_linear_vel:="$MAX_LIN" \
        max_angular_vel:="$MAX_ANG" \
        gain_scale:="$GAIN_SCALE" \
        servo_lpf:="$SERVO_LPF" \
        cube_size_x:="$CUBE_X" cube_size_y:="$CUBE_Y" \
        use_depth_for_Z:="$USE_DEPTH" \
        record_data:=true record_csv:="$RECORD_CSV" \
        mount_x:="$MOUNT_X"  mount_y:="$MOUNT_Y"  mount_z:="$MOUNT_Z" \
        mount_roll:="$MOUNT_R" mount_pitch:="$MOUNT_P" mount_yaw:="$MOUNT_Yaw"
    ROS_STATUS=$?
else
    roslaunch ur5e_ibvs ur5e_real_ts_ibvs_lmi_discrete.launch \
        vel_scale:="$VEL_SCALE" \
        max_linear_vel:="$MAX_LIN" \
        max_angular_vel:="$MAX_ANG" \
        gain_scale:="$GAIN_SCALE" \
        bridge_damping:="$BRIDGE_DAMP" \
        bridge_dt:="$BRIDGE_DT" \
        cube_size_x:="$CUBE_X" cube_size_y:="$CUBE_Y" \
        use_depth_for_Z:="$USE_DEPTH" \
        record_data:=true record_csv:="$RECORD_CSV" \
        mount_x:="$MOUNT_X"  mount_y:="$MOUNT_Y"  mount_z:="$MOUNT_Z" \
        mount_roll:="$MOUNT_R" mount_pitch:="$MOUNT_P" mount_yaw:="$MOUNT_Yaw"
    ROS_STATUS=$?
fi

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
