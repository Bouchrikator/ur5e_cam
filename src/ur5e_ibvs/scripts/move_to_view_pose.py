#!/usr/bin/env python3
"""
Move UR5e robot to a viewing pose where the wrist camera can see the table.
Optimized for good manipulability and workspace coverage for IBVS tracking.
"""

import rospy
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from sensor_msgs.msg import JointState
import time
import sys

def move_to_view_pose():
    rospy.init_node('move_to_view_pose', anonymous=True)
    
    # Publisher for arm controller
    pub = rospy.Publisher('/myur5e_arm_controller/command', JointTrajectory, queue_size=10)
    
    # Wait for publisher to connect
    rospy.sleep(1.0)
    
    # Joint names for UR5e
    joint_names = [
        'shoulder_pan_joint',
        'shoulder_lift_joint', 
        'elbow_joint',
        'wrist_1_joint',
        'wrist_2_joint',
        'wrist_3_joint'
    ]
    
    # ===== OPTIMIZED VIEW POSE FOR IBVS =====
    # This pose is optimized for:
    # 1. Good manipulability (far from singularities)
    # 2. Large workspace coverage (can move in all directions)
    # 3. Camera pointing down toward the table
    # 4. Centered position with room to move left/right/forward/back
    
    view_pose = [
        0.0,      # shoulder_pan: centered (can rotate left/right)
        -1.8,     # shoulder_lift: more tilted (closer to -90 deg, better workspace)
        2.0,      # elbow: bent more (avoids stretched singularity)
        -1.57,    # wrist_1: pointing down (-90 deg)
        -1.57,    # wrist_2: camera facing down  
        0.0      # wrist_3: neutral rotation
    ]
    
    # Alternative poses for different scenarios
    poses = {
        'default': [0.0, -1.4, 1.4, -1.57, -1.57, 0.0],  # Good general pose
        'high': [0.0, -1.4, 1.4, -1.57, -1.57, 3.14],     # Higher up, see more area
        'low': [0.0, -2.0, 2.2, -1.8, -1.57, 3.14],       # Lower, closer to table
        'left': [-0.5, -1.8, 1.8, -1.57, -1.57, 3.14],    # Shifted left
        'right': [0.5, -1.8, 1.8, -1.57, -1.57, 3.14],    # Shifted right
        # Flat cable manipulation: gripper near table, cable lays flat on surface
        'table': [0.0, -0.45, 1.85, -3.0, -1.57, 0.0],
    }
    
    # Check if a pose name was provided as argument
    pose_name = 'default'
    if len(sys.argv) > 1:
        pose_name = sys.argv[1]
        if pose_name not in poses:
            rospy.logwarn(f"Unknown pose '{pose_name}'. Using 'default'.")
            rospy.loginfo(f"Available poses: {list(poses.keys())}")
            pose_name = 'default'
    
    view_pose = poses[pose_name]
    
    # Create trajectory message with intermediate waypoint for smooth motion
    traj = JointTrajectory()
    traj.header.stamp = rospy.Time.now()
    traj.joint_names = joint_names
    
    # First waypoint: safe intermediate position (avoid collision)
    safe_pose = [0.0, -1.57, 1.0, -1.0, -1.57, 0.0]
    point1 = JointTrajectoryPoint()
    point1.positions = safe_pose
    point1.velocities = [0.0] * 6
    point1.time_from_start = rospy.Duration(2.0)
    traj.points.append(point1)
    
    # Second waypoint: final view pose
    point2 = JointTrajectoryPoint()
    point2.positions = view_pose
    point2.velocities = [0.0] * 6
    point2.time_from_start = rospy.Duration(4.0)
    traj.points.append(point2)
    
    rospy.loginfo(f"Moving robot to '{pose_name}' view pose...")
    rospy.loginfo(f"Target joint positions: {view_pose}")
    
    # Publish trajectory
    pub.publish(traj)
    
    rospy.loginfo("Trajectory sent! Waiting for motion to complete...")
    rospy.sleep(4.5)
    
    rospy.loginfo("Done! Robot is now in view pose.")
    rospy.loginfo("The pose is optimized for good kinematics during IBVS tracking.")
    rospy.loginfo("You can now spawn the red cube and start IBVS.")

if __name__ == '__main__':
    try:
        move_to_view_pose()
    except rospy.ROSInterruptException:
        pass
