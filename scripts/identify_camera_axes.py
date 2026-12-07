#!/usr/bin/env python3
"""identify_camera_axes.py — send a known camera-frame twist and observe tool0 motion.

Stops the IBVS controller (you should kill it first), then publishes a 3-second
TwistStamped on /servo_server/delta_twist_cmds with frame_id=camera_color_optical_frame
and ONE non-zero linear component at a time. After each pulse, reports the
tool0 displacement in base_link.

Result:  print of which base_link axis (and sign) corresponds to camera optical X, Y, Z.
That tells us exactly which mount_roll/mount_pitch/mount_yaw values to set.

Usage:
    1. STOP IBVS first (Ctrl-C the run_ibvs_real.sh terminal) so it doesn't fight us.
    2. Make sure twist_to_joint_trajectory and the static TF are still up
       (they are launched together; use --keep-bridge if needed).
    3. python3 scripts/identify_camera_axes.py
"""
import sys
import time
import math
import rospy
from geometry_msgs.msg import TwistStamped
import tf2_ros


SPEED = 0.01   # m/s on the camera-frame axis we excite
DURATION = 2.5  # s of motion per axis
COOLDOWN = 0.8  # s of zero twist between pulses
RATE = 30.0


def get_tool0(tf_buf):
    tf = tf_buf.lookup_transform("base_link", "tool0", rospy.Time(0), rospy.Duration(0.3))
    return (tf.transform.translation.x,
            tf.transform.translation.y,
            tf.transform.translation.z)


def pulse(pub, axis, sign, tf_buf):
    """Send a constant linear velocity on `axis` (0=x,1=y,2=z) for DURATION seconds."""
    pre = get_tool0(tf_buf)
    msg = TwistStamped()
    msg.header.frame_id = "camera_color_optical_frame"
    lin = [0.0, 0.0, 0.0]
    lin[axis] = sign * SPEED
    msg.twist.linear.x, msg.twist.linear.y, msg.twist.linear.z = lin
    rate = rospy.Rate(RATE)
    t_end = time.time() + DURATION
    while time.time() < t_end and not rospy.is_shutdown():
        msg.header.stamp = rospy.Time.now()
        pub.publish(msg)
        rate.sleep()
    # zero twist
    msg.twist.linear.x = msg.twist.linear.y = msg.twist.linear.z = 0.0
    t_end2 = time.time() + COOLDOWN
    while time.time() < t_end2 and not rospy.is_shutdown():
        msg.header.stamp = rospy.Time.now()
        pub.publish(msg)
        rate.sleep()
    post = get_tool0(tf_buf)
    return tuple(post[i] - pre[i] for i in range(3))


def describe(label, dxyz):
    biggest = max(range(3), key=lambda i: abs(dxyz[i]))
    base_axis = "xyz"[biggest]
    direction = "+" if dxyz[biggest] > 0 else "-"
    print(f"  {label}  ->  base d=( {dxyz[0]:+.4f}, {dxyz[1]:+.4f}, {dxyz[2]:+.4f} ) m"
          f"   dominant: {direction}{base_axis}  (|{abs(dxyz[biggest])*1000:.1f}| mm)")
    return direction, base_axis


def main():
    rospy.init_node("identify_camera_axes")
    pub = rospy.Publisher("/servo_server/delta_twist_cmds", TwistStamped, queue_size=10)
    tf_buf = tf2_ros.Buffer()
    tf_ls = tf2_ros.TransformListener(tf_buf)

    print("Waiting 1.0 s for publishers/TF...")
    time.sleep(1.0)

    print("Sending +x_cam (image right) ...")
    dx_cam = pulse(pub, 0, +1.0, tf_buf)
    rx = describe("+x_cam", dx_cam)

    print("Sending +y_cam (image down) ...")
    dy_cam = pulse(pub, 1, +1.0, tf_buf)
    ry = describe("+y_cam", dy_cam)

    print("Sending +z_cam (lens forward) ...")
    dz_cam = pulse(pub, 2, +1.0, tf_buf)
    rz = describe("+z_cam", dz_cam)

    print("\n=== SUMMARY ===")
    print(f"  +x_cam  =>  {rx[0]}{rx[1]} in base")
    print(f"  +y_cam  =>  {ry[0]}{ry[1]} in base")
    print(f"  +z_cam  =>  {rz[0]}{rz[1]} in base")
    print("\nUse this to choose mount_roll / mount_pitch / mount_yaw so that the")
    print("static TF tool0 -> camera_color_optical_frame matches reality.")


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, rospy.ROSInterruptException):
        pass
