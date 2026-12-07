#!/usr/bin/env python3
"""monitor_vel.py — live one-line view of IBVS twist + bridge joint cmd + error.

Usage:
    rosrun python3 scripts/monitor_vel.py
or simply:
    python3 scripts/monitor_vel.py

Prints every 0.5 s:
    t=12.3  e=0.234  u_cam=( 0.001,-0.012, 0.005 | 0.000, 0.002,-0.001) [d435_cam]
            qd=(+0.001,-0.011,-0.002,+0.005,+0.001,-0.000)  delta_t0=(dx, dy, dz)

Press Ctrl-C to stop.
"""
import math
import time
import threading
import rospy
from geometry_msgs.msg import TwistStamped
from trajectory_msgs.msg import JointTrajectory
from std_msgs.msg import Float64MultiArray
import tf2_ros


class State:
    def __init__(self):
        self.lock = threading.Lock()
        self.twist = None  # TwistStamped
        self.twist_t = 0.0
        self.qd = None  # list[6] joint velocities (first point)
        self.qd_t = 0.0
        self.err = None  # ||e||
        self.err_t = 0.0
        self.tool0_xyz = None
        self.tool0_xyz0 = None  # initial tool0 position for delta


S = State()


def twist_cb(msg):
    with S.lock:
        S.twist = msg
        S.twist_t = time.time()


def jt_cb(msg):
    if not msg.points:
        return
    with S.lock:
        S.qd = list(msg.points[0].velocities) if msg.points[0].velocities else None
        S.qd_t = time.time()


def err_cb(msg):
    if not msg.data:
        return
    n = math.sqrt(sum(v * v for v in msg.data))
    with S.lock:
        S.err = n
        S.err_t = time.time()


def fmt_vec(vec, w=6, p=3):
    if vec is None:
        return "(------,------,------)"
    return "(" + ",".join(f"{v:+{w}.{p}f}" for v in vec) + ")"


def fmt_age(now, t):
    if t == 0.0:
        return " stale"
    age = now - t
    return "stale" if age > 1.5 else f"{age*1000:3.0f}ms"


def main():
    rospy.init_node("monitor_vel", anonymous=True)
    rospy.Subscriber("/servo_server/delta_twist_cmds", TwistStamped, twist_cb, queue_size=10)
    rospy.Subscriber("/scaled_pos_joint_traj_controller/command", JointTrajectory, jt_cb, queue_size=10)
    rospy.Subscriber("/ts_ibvs_lmi_discrete/error", Float64MultiArray, err_cb, queue_size=10)

    tf_buf = tf2_ros.Buffer()
    tf_ls = tf2_ros.TransformListener(tf_buf)

    print("=== monitor_vel: Ctrl-C to stop ===")
    print("Columns: t  ||e||  twist_lin twist_ang [frame] (age)  qd  delta_tool0_xyz")
    t0 = time.time()
    rate = rospy.Rate(2.0)
    while not rospy.is_shutdown():
        now = time.time()
        with S.lock:
            tw = S.twist
            qd = list(S.qd) if S.qd else None
            err = S.err
            tw_age = fmt_age(now, S.twist_t)
            qd_age = fmt_age(now, S.qd_t)
            err_age = fmt_age(now, S.err_t)

        # tool0 pose in base_link — to detect actual motion
        try:
            tf = tf_buf.lookup_transform("base_link", "tool0", rospy.Time(0), rospy.Duration(0.1))
            x, y, z = tf.transform.translation.x, tf.transform.translation.y, tf.transform.translation.z
            if S.tool0_xyz0 is None:
                S.tool0_xyz0 = (x, y, z)
            dx = x - S.tool0_xyz0[0]
            dy = y - S.tool0_xyz0[1]
            dz = z - S.tool0_xyz0[2]
            d_str = fmt_vec((dx, dy, dz), w=7, p=4)
        except Exception:
            d_str = "(no tf base_link->tool0)"

        if tw is not None:
            lin = (tw.twist.linear.x, tw.twist.linear.y, tw.twist.linear.z)
            ang = (tw.twist.angular.x, tw.twist.angular.y, tw.twist.angular.z)
            frame = tw.header.frame_id or "<empty>"
            tw_str = f"lin={fmt_vec(lin)} ang={fmt_vec(ang)} [{frame}] ({tw_age})"
        else:
            tw_str = f"NO TWIST RECEIVED YET ({tw_age})"

        qd_str = fmt_vec(qd, w=7, p=4) if qd else "no joint cmd"
        err_str = f"{err:.4f}({err_age})" if err is not None else f"---({err_age})"

        print(f"t={now-t0:6.1f}  e={err_str:>14}  twist={tw_str}  qd={qd_str}  d_tool0={d_str}",
              flush=True)
        try:
            rate.sleep()
        except rospy.ROSInterruptException:
            break


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
