#!/usr/bin/env python3
"""
Move the red cube in a circular path to test visual servoing tracking.
The cube moves on a horizontal circle in front of the robot.
"""

import rospy
from gazebo_msgs.srv import SetModelState
from gazebo_msgs.msg import ModelState
import math
import argparse

def move_cube_circle(model_name="red_cube", center_x=0.35, center_y=0.0, center_z=0.90,
                     radius=0.15, angular_speed=0.3, clockwise=False):
    """
    Move a cube in a circular path in Gazebo.
    
    Args:
        model_name: Name of the model in Gazebo
        center_x, center_y, center_z: Center of the circle
        radius: Radius of the circle (meters)
        angular_speed: Angular velocity (rad/s)
        clockwise: Direction of rotation
    """
    rospy.init_node('move_cube_circle', anonymous=True)
    
    # Wait for the service
    rospy.loginfo("Waiting for /gazebo/set_model_state service...")
    rospy.wait_for_service('/gazebo/set_model_state')
    set_state = rospy.ServiceProxy('/gazebo/set_model_state', SetModelState)
    rospy.loginfo("Service connected!")
    
    rospy.loginfo(f"Moving '{model_name}' in a circle:")
    rospy.loginfo(f"  Center: ({center_x}, {center_y}, {center_z})")
    rospy.loginfo(f"  Radius: {radius} m")
    rospy.loginfo(f"  Speed: {angular_speed} rad/s")
    rospy.loginfo(f"  Direction: {'clockwise' if clockwise else 'counter-clockwise'}")
    rospy.loginfo("Press Ctrl+C to stop")
    
    rate = rospy.Rate(50)  # 50 Hz for smooth motion
    start_time = rospy.Time.now()
    
    direction = -1 if clockwise else 1
    
    while not rospy.is_shutdown():
        # Calculate elapsed time
        elapsed = (rospy.Time.now() - start_time).to_sec()
        
        # Calculate angle
        angle = direction * angular_speed * elapsed
        
        # Calculate position on circle
        x = center_x + radius * math.cos(angle)
        y = center_y + radius * math.sin(angle)
        z = center_z
        
        # Create model state message
        state = ModelState()
        state.model_name = model_name
        state.pose.position.x = x
        state.pose.position.y = y
        state.pose.position.z = z
        state.pose.orientation.x = 0
        state.pose.orientation.y = 0
        state.pose.orientation.z = 0
        state.pose.orientation.w = 1
        state.reference_frame = "world"
        
        try:
            set_state(state)
        except rospy.ServiceException as e:
            rospy.logwarn(f"Service call failed: {e}")
        
        # Print position every second
        if int(elapsed * 10) % 10 == 0:
            rospy.loginfo_throttle(1.0, f"Cube at ({x:.3f}, {y:.3f}, {z:.3f}), angle={math.degrees(angle):.1f}°")
        
        rate.sleep()

def main():
    parser = argparse.ArgumentParser(description='Move red cube in a circular path')
    parser.add_argument('--model', type=str, default='red_cube',
                        help='Model name in Gazebo (default: red_cube)')
    parser.add_argument('--cx', type=float, default=0.35,
                        help='Circle center X (default: 0.35)')
    parser.add_argument('--cy', type=float, default=0.0,
                        help='Circle center Y (default: 0.0)')
    parser.add_argument('--cz', type=float, default=0.90,
                        help='Circle center Z (default: 0.90)')
    parser.add_argument('--radius', '-r', type=float, default=0.12,
                        help='Circle radius in meters (default: 0.12)')
    parser.add_argument('--speed', '-s', type=float, default=0.3,
                        help='Angular speed in rad/s (default: 0.3)')
    parser.add_argument('--clockwise', '-cw', action='store_true',
                        help='Rotate clockwise (default: counter-clockwise)')
    
    # Parse known args to handle ROS remapping arguments
    args, _ = parser.parse_known_args()
    
    try:
        move_cube_circle(
            model_name=args.model,
            center_x=args.cx,
            center_y=args.cy,
            center_z=args.cz,
            radius=args.radius,
            angular_speed=args.speed,
            clockwise=args.clockwise
        )
    except rospy.ROSInterruptException:
        pass

if __name__ == '__main__':
    main()
