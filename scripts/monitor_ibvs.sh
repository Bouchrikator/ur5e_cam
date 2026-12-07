#!/usr/bin/env bash
# Live monitor for IBVS twist + bridge output + actual robot motion.
# Run in a separate terminal while IBVS is active. Use Ctrl-C to stop.
#
# Layout:
#   left column  : header.frame_id + twist (camera frame, what IBVS commands)
#   middle column: tool0 pose in base_link (what the robot actually does)
#   right column : direction sanity (red blob u/v in image vs target u/v=320,240)

set -u
source /opt/ros/noetic/setup.bash
WS=/home/boucherikator/ur5e_cam
[ -f "$WS/devel/setup.bash" ] && source "$WS/devel/setup.bash"

c() { printf '\033[1;%sm%s\033[0m\n' "$1" "$2"; }

c 34 "=== IBVS LIVE MONITOR ==="
echo
c 33 "1) Camera-frame twist published by IBVS (Hz + last sample):"
( timeout 4 rostopic hz /servo_server/delta_twist_cmds 2>&1 | tail -1 ) || true
echo
echo "  last twist (frame_id should be d435_color_optical_frame):"
timeout 2 rostopic echo -n1 /servo_server/delta_twist_cmds 2>/dev/null | sed 's/^/    /'
echo
c 33 "2) Static TF tool0 -> d435_color_optical_frame currently in use:"
timeout 3 rosrun tf tf_echo tool0 d435_color_optical_frame 2>&1 | head -12 | sed 's/^/  /'
echo
c 33 "3) Robot tool0 pose w.r.t. base_link (live):"
timeout 3 rosrun tf tf_echo base_link tool0 2>&1 | head -12 | sed 's/^/  /'
echo
c 33 "4) Joint trajectory commands sent to driver (Hz):"
( timeout 4 rostopic hz /scaled_pos_joint_traj_controller/command 2>&1 | tail -1 ) || true
echo
c 33 "5) IBVS error (if published):"
for t in /ts_ibvs_lmi_discrete/error /ts_ibvs_lmi_discrete/feature_error /ibvs/error /image_features/error ; do
  if rostopic info "$t" >/dev/null 2>&1; then
    echo "   $t"
    timeout 1 rostopic echo -n1 "$t" 2>/dev/null | head -8 | sed 's/^/     /'
  fi
done
echo
c 32 "Done. Re-run this script after each test to refresh the snapshot."
