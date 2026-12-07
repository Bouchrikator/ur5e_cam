#!/usr/bin/env bash
# =============================================================================
# run_ibvs_only_real.sh
#
# Launch the BASELINE TS-IBVS node (Bueno-Lopez 2012 fuzzy controller,
# `ur5e_ts_ibvs_node`) on the REAL UR5 for head-to-head comparison against
# the discrete-time TS-PDC-LMI controller launched by run_ts_ibvs_real.sh.
#
# Plumbing (static TF, twist_to_joint_trajectory bridge, RealSense topics,
# velocity caps, mount overrides) is identical to run_ts_ibvs_real.sh so the
# two runs differ ONLY in the IBVS controller.
#
# Prerequisites (start these first via boot_ur5_real.sh):
#   - ur_robot_driver/ur5_bringup.launch  (External Control PLAYING on pendant)
#   - realsense2_camera/rs_camera.launch  (publishing /camera/color/image_raw)
#
# Usage:
#   bash scripts/run_ibvs_only_real.sh                          # all defaults
#   bash scripts/run_ibvs_only_real.sh --vel 0.2 --lin 0.05     # faster bridge + cap
#   bash scripts/run_ibvs_only_real.sh --l1 1.0 --l2 0.5        # tune fuzzy gains
#   bash scripts/run_ibvs_only_real.sh --membership 1           # Gaussian membership
#   bash scripts/run_ibvs_only_real.sh --mz -0.05 --mp 1.5707   # tune mount TF
#   bash scripts/run_ibvs_only_real.sh check                    # only run sanity checks
# =============================================================================
set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WS_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
SETUP_BASH="$WS_DIR/devel/setup.bash"

MODE="auto"
VEL_SCALE="0.05"
MAX_LIN="0.02"
MAX_ANG="0.05"
LAMBDA_1="0.7"
LAMBDA_2="0.3"
MEMBERSHIP_TYPE="0"
BRIDGE_DAMP="0.30"
BRIDGE_DT="0.05"

MOUNT_X="0.0";  MOUNT_Y="0.0";  MOUNT_Z="0.0"
MOUNT_R="0.0";  MOUNT_P="0.0";  MOUNT_Yaw="0.0"

c_blue()  { printf '\033[1;34m%s\033[0m\n' "$*"; }
c_green() { printf '\033[1;32m%s\033[0m\n' "$*"; }
c_yel()   { printf '\033[1;33m%s\033[0m\n' "$*"; }
c_red()   { printf '\033[1;31m%s\033[0m\n' "$*" >&2; }

# ---------- argument parsing ----------
POS_ARGS=()
while [ $# -gt 0 ]; do
    case "$1" in
        --vel)        VEL_SCALE="$2";       shift 2 ;;
        --lin)        MAX_LIN="$2";         shift 2 ;;
        --ang)        MAX_ANG="$2";         shift 2 ;;
        --l1|--lambda1) LAMBDA_1="$2";      shift 2 ;;
        --l2|--lambda2) LAMBDA_2="$2";      shift 2 ;;
        --membership) MEMBERSHIP_TYPE="$2"; shift 2 ;;
        --damp)       BRIDGE_DAMP="$2";     shift 2 ;;
        --dt)         BRIDGE_DT="$2";       shift 2 ;;
        --mx)         MOUNT_X="$2";         shift 2 ;;
        --my)         MOUNT_Y="$2";         shift 2 ;;
        --mz)         MOUNT_Z="$2";         shift 2 ;;
        --mr)         MOUNT_R="$2";         shift 2 ;;
        --mp)         MOUNT_P="$2";         shift 2 ;;
        --myaw)       MOUNT_Yaw="$2";       shift 2 ;;
        -h|--help|help) sed -n '1,30p' "$0"; exit 0 ;;
        *)            POS_ARGS+=("$1");     shift ;;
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
    if rostopic list 2>/dev/null | grep -q '^/camera/color/image_raw$'; then
        if timeout 4 rostopic echo -n1 /camera/color/image_raw >/dev/null 2>&1; then
            c_green "  - /camera/color/image_raw is publishing"
        else
            c_red "  - /camera/color/image_raw exists but no frames in 4 s."
            ok=0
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
case "$MEMBERSHIP_TYPE" in
    0) MEMBERSHIP_DESC="Linear (sector nonlinearity)" ;;
    1) MEMBERSHIP_DESC="Gaussian" ;;
    2) MEMBERSHIP_DESC="Triangular" ;;
    *) MEMBERSHIP_DESC="??? ($MEMBERSHIP_TYPE)" ;;
esac

cat <<EOF

$(c_blue "============== launching BASELINE TS-IBVS =============")
  controller       = ur5e_ts_ibvs_node (Bueno-Lopez 2012 fuzzy IBVS)
  IK bridge        = twist_to_joint_trajectory (damp=$BRIDGE_DAMP, dt=$BRIDGE_DT, vel_scale=$VEL_SCALE)
  lambda_1 (close) = $LAMBDA_1
  lambda_2 (far)   = $LAMBDA_2
  membership type  = $MEMBERSHIP_DESC
  max_linear_vel   = $MAX_LIN  m/s
  max_angular_vel  = $MAX_ANG  rad/s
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

# ---------- launch ----------
exec roslaunch ur5e_ibvs ur5e_real_ts_ibvs_demo.launch \
    vel_scale:="$VEL_SCALE" \
    max_linear_vel:="$MAX_LIN" \
    max_angular_vel:="$MAX_ANG" \
    lambda_1:="$LAMBDA_1" \
    lambda_2:="$LAMBDA_2" \
    membership_type:="$MEMBERSHIP_TYPE" \
    bridge_damping:="$BRIDGE_DAMP" \
    bridge_dt:="$BRIDGE_DT" \
    mount_x:="$MOUNT_X"  mount_y:="$MOUNT_Y"  mount_z:="$MOUNT_Z" \
    mount_roll:="$MOUNT_R" mount_pitch:="$MOUNT_P" mount_yaw:="$MOUNT_Yaw"
