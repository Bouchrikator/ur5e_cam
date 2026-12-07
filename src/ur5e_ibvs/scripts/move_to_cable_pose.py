#!/usr/bin/env python3
"""
Move the UR5e to an initial pose suitable for cable manipulation.
The gripper holds one end of the cable; this script positions the arm so
that the cable hangs freely and is visible in the workspace.

Usage:
    rosrun ur5e_ibvs move_to_cable_pose.py [pose_name]

    pose_name: 'default', 'high', 'forward' (default: 'default')
"""

import rospy
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
import sys


def move_to_cable_pose():
    rospy.init_node('move_to_cable_pose', anonymous=True)

    pub = rospy.Publisher('/myur5e_arm_controller/command',
                          JointTrajectory, queue_size=10)
    rospy.sleep(1.0)

    joint_names = [
        'shoulder_pan_joint',
        'shoulder_lift_joint',
        'elbow_joint',
        'wrist_1_joint',
        'wrist_2_joint',
        'wrist_3_joint',
    ]

    # ---- Predefined poses for cable manipulation ----
    # 'default': arm up, gripper pointing straight down so cable hangs freely
    # 'high'   : higher position, cable fully extended downward
    # 'forward': arm extended forward over the table, cable dangling
    poses = {
        'default': [0.0, -1.57, 1.57, -1.57, -1.57, 0.0],
        'high':    [0.0, -1.2,  1.0,  -1.37, -1.57, 0.0],
        'forward': [0.0, -1.4,  1.8,  -1.97, -1.57, 0.0],
    }

    pose_name = 'default'
    if len(sys.argv) > 1:
        pose_name = sys.argv[1]
        if pose_name not in poses:
            rospy.logwarn("Unknown pose '%s'. Using 'default'.", pose_name)
            rospy.loginfo("Available poses: %s", list(poses.keys()))
            pose_name = 'default'

    target = poses[pose_name]

    # Two-waypoint trajectory: safe intermediate → target
    traj = JointTrajectory()
    traj.header.stamp = rospy.Time.now()
    traj.joint_names = joint_names

    safe_pose = [0.0, -1.57, 1.0, -1.0, -1.57, 0.0]
    pt1 = JointTrajectoryPoint()
    pt1.positions = safe_pose
    pt1.velocities = [0.0] * 6
    pt1.time_from_start = rospy.Duration(3.0)
    traj.points.append(pt1)

    pt2 = JointTrajectoryPoint()
    pt2.positions = target
    pt2.velocities = [0.0] * 6
    pt2.time_from_start = rospy.Duration(6.0)
    traj.points.append(pt2)

    rospy.loginfo("Moving to '%s' cable pose: %s", pose_name, target)
    pub.publish(traj)
    rospy.sleep(7.0)
    rospy.loginfo("Done — cable should be hanging freely from the gripper.")


if __name__ == '__main__':
    move_to_cable_pose()
