#!/usr/bin/env python3
"""
Interactive Joint Controller for UR5e
Move the robot to any joint configuration interactively.

Usage:
  rosrun ur5e_ibvs joint_teleop.py
  
Controls:
  1-6: Select joint (1=shoulder_pan, 2=shoulder_lift, etc.)
  +/-: Increase/decrease selected joint angle
  p: Print current joint positions
  s: Save current pose
  l: Load saved pose
  h: Show help
  q: Quit
"""

import rospy
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from sensor_msgs.msg import JointState
import sys
import termios
import tty
import threading

class JointTeleop:
    def __init__(self):
        rospy.init_node('joint_teleop', anonymous=True)
        
        # Publisher
        self.pub = rospy.Publisher('/myur5e_arm_controller/command', 
                                   JointTrajectory, queue_size=10)
        
        # Joint names
        self.joint_names = [
            'shoulder_pan_joint',
            'shoulder_lift_joint', 
            'elbow_joint',
            'wrist_1_joint',
            'wrist_2_joint',
            'wrist_3_joint'
        ]
        
        # Current joint positions (will be updated from /joint_states)
        self.current_positions = [0.0, -1.57, 1.57, -1.57, -1.57, 0.0]
        self.target_positions = self.current_positions.copy()
        
        # Selected joint (0-5)
        self.selected_joint = 0
        
        # Step size (radians)
        self.step_size = 0.1
        
        # Saved poses
        self.saved_poses = {}
        
        # Subscribe to joint states
        self.joint_sub = rospy.Subscriber('/joint_states', JointState, 
                                          self.joint_state_callback)
        
        rospy.sleep(0.5)
        
    def joint_state_callback(self, msg):
        """Update current positions from joint states."""
        for i, name in enumerate(self.joint_names):
            if name in msg.name:
                idx = msg.name.index(name)
                self.current_positions[i] = msg.position[idx]
    
    def send_trajectory(self, positions, duration=1.0):
        """Send trajectory to move to target positions."""
        traj = JointTrajectory()
        traj.header.stamp = rospy.Time.now()
        traj.joint_names = self.joint_names
        
        point = JointTrajectoryPoint()
        point.positions = positions
        point.velocities = [0.0] * 6
        point.time_from_start = rospy.Duration(duration)
        traj.points.append(point)
        
        self.pub.publish(traj)
    
    def get_key(self):
        """Get a single keypress."""
        fd = sys.stdin.fileno()
        old_settings = termios.tcgetattr(fd)
        try:
            tty.setraw(sys.stdin.fileno())
            ch = sys.stdin.read(1)
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
        return ch
    
    def print_status(self):
        """Print current status."""
        print("\n" + "="*60)
        print("Joint Teleop - Current Status")
        print("="*60)
        print(f"Selected joint: {self.selected_joint + 1} ({self.joint_names[self.selected_joint]})")
        print(f"Step size: {self.step_size:.2f} rad ({self.step_size * 180/3.14159:.1f} deg)")
        print("-"*60)
        print("Current joint positions (rad):")
        for i, (name, pos) in enumerate(zip(self.joint_names, self.current_positions)):
            marker = " >>>" if i == self.selected_joint else "    "
            deg = pos * 180 / 3.14159
            print(f"{marker} [{i+1}] {name}: {pos:+.3f} rad ({deg:+.1f} deg)")
        print("="*60)
    
    def print_help(self):
        """Print help message."""
        print("\n" + "="*60)
        print("Joint Teleop Controls")
        print("="*60)
        print("  1-6    : Select joint (1=shoulder_pan ... 6=wrist_3)")
        print("  + or w : Increase selected joint angle")
        print("  - or s : Decrease selected joint angle")
        print("  [ or a : Decrease step size")
        print("  ] or d : Increase step size")
        print("  p      : Print current joint positions")
        print("  c      : Copy current positions as Python list")
        print("  r      : Reset to home position")
        print("  v      : Go to default view pose")
        print("  h      : Show this help")
        print("  q      : Quit")
        print("="*60)
    
    def run(self):
        """Main loop."""
        print("\n" + "="*60)
        print("  UR5e Interactive Joint Controller")
        print("="*60)
        print("Press 'h' for help, 'q' to quit")
        self.print_status()
        
        while not rospy.is_shutdown():
            key = self.get_key()
            
            if key == 'q':
                print("\nQuitting...")
                break
            
            elif key in '123456':
                self.selected_joint = int(key) - 1
                print(f"\nSelected joint {key}: {self.joint_names[self.selected_joint]}")
            
            elif key in '+w':
                self.target_positions = self.current_positions.copy()
                self.target_positions[self.selected_joint] += self.step_size
                print(f"\n+ {self.joint_names[self.selected_joint]}: {self.target_positions[self.selected_joint]:.3f} rad")
                self.send_trajectory(self.target_positions, duration=0.5)
            
            elif key in '-s':
                self.target_positions = self.current_positions.copy()
                self.target_positions[self.selected_joint] -= self.step_size
                print(f"\n- {self.joint_names[self.selected_joint]}: {self.target_positions[self.selected_joint]:.3f} rad")
                self.send_trajectory(self.target_positions, duration=0.5)
            
            elif key in '[a':
                self.step_size = max(0.01, self.step_size - 0.05)
                print(f"\nStep size: {self.step_size:.2f} rad")
            
            elif key in ']d':
                self.step_size = min(0.5, self.step_size + 0.05)
                print(f"\nStep size: {self.step_size:.2f} rad")
            
            elif key == 'p':
                self.print_status()
            
            elif key == 'c':
                pos_str = [f"{p:.3f}" for p in self.current_positions]
                print(f"\nCurrent pose as Python list:")
                print(f"[{', '.join(pos_str)}]")
            
            elif key == 'r':
                print("\nMoving to home position...")
                home = [0.0, -1.57, 0.0, -1.57, 0.0, 0.0]
                self.send_trajectory(home, duration=3.0)
            
            elif key == 'v':
                print("\nMoving to view pose...")
                view = [0.0, -1.8, 1.8, -1.57, -1.57, 0.0]
                self.send_trajectory(view, duration=3.0)
            
            elif key == 'h':
                self.print_help()
            
            rospy.sleep(0.05)

def main():
    try:
        teleop = JointTeleop()
        teleop.run()
    except rospy.ROSInterruptException:
        pass
    except Exception as e:
        print(f"Error: {e}")

if __name__ == '__main__':
    main()
