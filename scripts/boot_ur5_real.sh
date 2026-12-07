#!/usr/bin/env bash
# =============================================================================
# boot_ur5_real.sh
#
# One-shot bring-up for the REAL UR5 (CB-Series, not UR5e) over Ethernet:
#   1. Make sure host iface is up and on the right subnet
#   2. Ping the UR5 controller
#   3. Open one terminal tab for ur_robot_driver/ur5_bringup
#   4. Wait for the user to press Play on the teach pendant (External Control)
#   5. Open one terminal tab for MoveIt + RViz (ur5_moveit_config)
#   6. Open one terminal tab for the Intel RealSense D435 camera
#
# Usage:
#   bash scripts/boot_ur5_real.sh             # do everything (interactive)
#   bash scripts/boot_ur5_real.sh driver      # only ur_robot_driver
#   bash scripts/boot_ur5_real.sh moveit      # only MoveIt + RViz
#   bash scripts/boot_ur5_real.sh realsense   # only RealSense D435
#   bash scripts/boot_ur5_real.sh net         # only check / bring up the link
#
# Overridable env vars:
#   ROBOT_IP    (default 192.168.1.133)
#   HOST_IP     (default 192.168.1.10)
#   HOST_IFACE  (default enp4s0)
#   KINEMATICS  (default $HOME/my_robot_calibration.yaml)
#   WS_DIR      (default repo root containing this script)
# =============================================================================
set -u

# ---------- config ----------
ROBOT_IP="${ROBOT_IP:-192.168.1.133}"
HOST_IP="${HOST_IP:-192.168.1.10}"
HOST_IFACE="${HOST_IFACE:-enp4s0}"
KINEMATICS="${KINEMATICS:-$HOME/my_robot_calibration.yaml}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WS_DIR="${WS_DIR:-$(cd "$SCRIPT_DIR/.." && pwd)}"
SETUP_BASH="$WS_DIR/devel/setup.bash"

# ---------- pretty printing ----------
c_blue()  { printf '\033[1;34m%s\033[0m\n' "$*"; }
c_green() { printf '\033[1;32m%s\033[0m\n' "$*"; }
c_yel()   { printf '\033[1;33m%s\033[0m\n' "$*"; }
c_red()   { printf '\033[1;31m%s\033[0m\n' "$*" >&2; }

# ---------- detect a terminal emulator for spawning tabs ----------
TERM_CMD=""
if   command -v gnome-terminal >/dev/null 2>&1; then TERM_CMD="gnome-terminal"
elif command -v xfce4-terminal >/dev/null 2>&1; then TERM_CMD="xfce4-terminal"
elif command -v konsole       >/dev/null 2>&1; then TERM_CMD="konsole"
elif command -v xterm         >/dev/null 2>&1; then TERM_CMD="xterm"
fi

# Spawn `cmd` in a new terminal window/tab with a title.
# If no GUI terminal is available, falls back to running detached in the background.
spawn_term() {
    local title="$1"; shift
    local cmd="$*"
    local full="bash -c 'echo \"--- $title ---\"; $cmd; echo; echo \"[$title] exited \$?. Press Enter to close.\"; read'"
    case "$TERM_CMD" in
        gnome-terminal)
            gnome-terminal --tab --title="$title" -- bash -c "$cmd; echo; echo \"[$title] exited \$?. Press Enter to close.\"; read" >/dev/null 2>&1 &
            ;;
        xfce4-terminal)
            xfce4-terminal --tab --title="$title" -e "bash -c \"$cmd; echo; echo '[$title] exited \$?. Press Enter to close.'; read\"" >/dev/null 2>&1 &
            ;;
        konsole)
            konsole --new-tab -p "tabtitle=$title" -e bash -c "$cmd; echo; echo \"[$title] exited \$?. Press Enter to close.\"; read" >/dev/null 2>&1 &
            ;;
        xterm)
            xterm -T "$title" -e bash -c "$cmd; echo; echo \"[$title] exited \$?. Press Enter to close.\"; read" >/dev/null 2>&1 &
            ;;
        *)
            c_yel "[warn] No terminal emulator found; running '$title' in background (logs to /tmp/${title// /_}.log)."
            nohup bash -c "$cmd" > "/tmp/${title// /_}.log" 2>&1 &
            ;;
    esac
}

# Wraps a command so it runs in a fresh shell with ROS + workspace sourced.
ros_cmd() {
    local inner="$*"
    echo "source /opt/ros/noetic/setup.bash && [ -f '$SETUP_BASH' ] && source '$SETUP_BASH'; $inner"
}

# =============================================================================
# Steps
# =============================================================================

check_files() {
    if [ ! -f "$SETUP_BASH" ]; then
        c_yel "[warn] Workspace not built: $SETUP_BASH not found."
        c_yel "       The driver, MoveIt and RealSense will still launch from /opt/ros/noetic,"
        c_yel "       but custom packages from this workspace will be unavailable."
    fi
    if [ ! -f "$KINEMATICS" ]; then
        c_red "[error] Kinematics calibration file not found: $KINEMATICS"
        c_red "        Override with KINEMATICS=/path/to/file.yaml or generate one with"
        c_red "        the calibration_correction launch file from ur_calibration."
        return 1
    fi
}

# Configure $HOST_IFACE with $HOST_IP/24 using NetworkManager if available
# (creates a persistent profile so the IP survives reboots and unplug/replug).
# Falls back to raw `ip` commands when NM is not in charge of the interface.
configure_iface_nm() {
    # Returns 0 on success, 1 if NM is unavailable / not managing the iface.
    command -v nmcli >/dev/null 2>&1 || return 1
    nmcli -t -f RUNNING general | grep -q '^running$' || return 1

    local conn_name="ur5-direct"
    local managed
    managed="$(nmcli -t -f DEVICE,STATE device | awk -F: -v d="$HOST_IFACE" '$1==d{print $2}')"
    if [ -z "$managed" ] || [ "$managed" = "unmanaged" ]; then
        return 1
    fi

    if nmcli -t -f NAME con show | grep -qx "$conn_name"; then
        c_green "  - NetworkManager profile '$conn_name' already exists; updating..."
        sudo nmcli con modify "$conn_name" \
            ipv4.method manual \
            ipv4.addresses "$HOST_IP/24" \
            ipv4.gateway "" \
            ipv6.method ignore \
            connection.interface-name "$HOST_IFACE" \
            connection.autoconnect yes >/dev/null
    else
        c_yel  "  - Creating NetworkManager profile '$conn_name' ($HOST_IP/24 on $HOST_IFACE)"
        sudo nmcli con add type ethernet ifname "$HOST_IFACE" con-name "$conn_name" \
            ipv4.method manual \
            ipv4.addresses "$HOST_IP/24" \
            ipv6.method ignore \
            connection.autoconnect yes >/dev/null \
            || { c_red "    nmcli con add failed"; return 1; }
    fi

    sudo nmcli con up "$conn_name" >/dev/null 2>&1 || true
    return 0
}

configure_iface_iproute() {
    c_yel "  - Falling back to raw 'ip' commands (non-persistent)"
    sudo ip link set "$HOST_IFACE" up || { c_red "Failed to bring $HOST_IFACE up"; return 1; }
    if ! ip -4 addr show dev "$HOST_IFACE" | grep -q "$HOST_IP/"; then
        sudo ip addr add "$HOST_IP/24" dev "$HOST_IFACE" 2>/dev/null || true
    fi
}

step_net() {
    c_blue "[1/4] Configuring Ethernet link on $HOST_IFACE ($HOST_IP/24) ..."

    if ! ip link show "$HOST_IFACE" >/dev/null 2>&1; then
        c_red "[error] Interface $HOST_IFACE does not exist."
        c_red "        Available interfaces:"
        ip -br link | sed 's/^/          /' >&2
        c_red "        Re-run with HOST_IFACE=<your-iface> bash $0"
        return 1
    fi

    # Detect carrier (i.e. cable plugged in + UR5 powered on)
    local carrier
    carrier="$(cat "/sys/class/net/$HOST_IFACE/carrier" 2>/dev/null || echo 0)"
    if [ "$carrier" != "1" ]; then
        c_yel "  - No carrier yet on $HOST_IFACE — bringing it up first..."
        sudo ip link set "$HOST_IFACE" up || true
        sleep 1
        carrier="$(cat "/sys/class/net/$HOST_IFACE/carrier" 2>/dev/null || echo 0)"
    fi
    if [ "$carrier" != "1" ]; then
        c_red "[error] $HOST_IFACE has no link (NO-CARRIER)."
        c_red "        Check the cable is firmly seated on both ends and that"
        c_red "        the UR5 controller is powered on."
        return 1
    fi
    c_green "  - $HOST_IFACE has carrier (cable detected)."

    # Try NetworkManager first (persistent), fall back to ip route
    if configure_iface_nm; then
        c_green "  - $HOST_IFACE configured via NetworkManager (persistent)."
    else
        configure_iface_iproute || return 1
    fi

    # Confirm IP is set
    sleep 1
    if ip -4 addr show dev "$HOST_IFACE" | grep -q "inet $HOST_IP/24"; then
        c_green "  - $HOST_IFACE address: $HOST_IP/24"
    else
        c_red "[error] Failed to set $HOST_IP/24 on $HOST_IFACE."
        ip -4 addr show dev "$HOST_IFACE" | sed 's/^/    /' >&2
        return 1
    fi

    c_blue "[2/4] Pinging UR5 controller at $ROBOT_IP ..."
    if ping -c 2 -W 2 "$ROBOT_IP" >/dev/null 2>&1; then
        c_green "  - UR5 reachable at $ROBOT_IP"
    else
        c_red "[error] Cannot reach $ROBOT_IP."
        c_red "        Checklist:"
        c_red "          • UR5 teach pendant: Setup → Network → Static Address"
        c_red "              IP=$ROBOT_IP  Mask=255.255.255.0  Gateway=0.0.0.0  → Apply"
        c_red "          • Cable in the *Ethernet* port of the UR5 controller (not service)"
        c_red "          • PC and UR5 must both be on 192.168.1.x/24"
        return 1
    fi
}

step_driver() {
    c_blue "[3/4] Launching ur_robot_driver ur5_bringup.launch in a new terminal ..."
    c_yel  "      (Watch that tab; it will say 'Robot connected to reverse interface'.)"
    spawn_term "UR5 driver" \
        "$(ros_cmd "roslaunch ur_robot_driver ur5_bringup.launch \
            robot_ip:=$ROBOT_IP \
            kinematics_config:=$KINEMATICS")"
}

wait_for_external_control() {
    cat <<EOF

  ┌─────────────────────────────────────────────────────────────────────┐
  │  ACTION REQUIRED ON THE TEACH PENDANT                               │
  │                                                                     │
  │  1. Make sure the 'External Control' URCap is loaded.               │
  │  2. Open / load the 'External Control' program.                     │
  │  3. Press the green 'Play' (▶) button.                              │
  │                                                                     │
  │  The 'UR5 driver' tab should print:                                 │
  │      'Robot ready to receive control commands.'                     │
  └─────────────────────────────────────────────────────────────────────┘

EOF
    read -r -p "  Press Enter once External Control is running on the pendant... " _
}

step_moveit() {
    c_blue "[4a/4] Launching MoveIt move_group + RViz (ur5_moveit_config) ..."
    # NOTE: this workspace overlays a custom ur5_moveit_config that does NOT
    # provide 'moveit_planning_execution.launch'. We therefore launch the two
    # underlying pieces (move_group + moveit_rviz) directly — this works with
    # both the workspace overlay and the upstream package.
    spawn_term "UR5 MoveIt move_group" \
        "$(ros_cmd "roslaunch ur5_moveit_config move_group.launch")"
    sleep 3
    spawn_term "UR5 RViz (MoveIt)" \
        "$(ros_cmd "roslaunch ur5_moveit_config moveit_rviz.launch config:=true")"
}

step_realsense() {
    c_blue "[4b/4] Launching Intel RealSense D435 (rs_camera.launch) ..."
    spawn_term "RealSense D435" \
        "$(ros_cmd "roslaunch realsense2_camera rs_camera.launch \
            align_depth:=true \
            enable_pointcloud:=true \
            filters:=pointcloud \
            color_width:=640 color_height:=480 color_fps:=30 \
            depth_width:=640 depth_height:=480 depth_fps:=30")"
}

print_summary() {
    cat <<EOF

$(c_green "All components launched.")

Open tabs / processes:
  • UR5 driver           (ur_robot_driver/ur5_bringup.launch, robot_ip=$ROBOT_IP)
  • UR5 MoveIt + RViz    (ur5_moveit_config/moveit_planning_execution.launch)
  • RealSense D435       (realsense2_camera/rs_camera.launch, aligned depth + pointcloud)

In RViz:
  • Use the 'MotionPlanning' panel → drag the interactive marker → 'Plan & Execute'
  • Add a 'Camera' display on /camera/color/image_raw
  • Add a 'PointCloud2' display on /camera/depth/color/points

To stop everything: close each tab, or run
   pkill -f 'ur_robot_driver|moveit|realsense2_camera'

EOF
}

# =============================================================================
# Dispatch
# =============================================================================
mode="${1:-all}"
case "$mode" in
    net)        step_net ;;
    driver)     check_files && step_driver ;;
    moveit)     step_moveit ;;
    realsense)  step_realsense ;;
    all|"")
        check_files || exit 1
        step_net    || exit 1
        step_driver || exit 1
        wait_for_external_control
        step_moveit
        sleep 1
        step_realsense
        print_summary
        ;;
    -h|--help|help)
        sed -n '1,40p' "$0"
        ;;
    *)
        c_red "Unknown mode: $mode"
        c_red "Use one of: all | net | driver | moveit | realsense | help"
        exit 2
        ;;
esac
