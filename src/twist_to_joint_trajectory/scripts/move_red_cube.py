#!/usr/bin/env python3
import math
import rospy
from gazebo_msgs.srv import SetModelState, SetModelStateRequest
from gazebo_msgs.msg import ModelState

def main():
    rospy.init_node("move_red_cube")

    model_name = rospy.get_param("~model_name", "red_cube")
    frame_id   = rospy.get_param("~reference_frame", "world")
    x_center   = rospy.get_param("~x_center", 0.6)   # in front of robot
    y_center   = rospy.get_param("~y_center", 0.0)
    z_center   = rospy.get_param("~z_center", 0.8)
    amplitude  = rospy.get_param("~amplitude", 0.2)  # side-to-side
    period     = rospy.get_param("~period", 10.0)    # seconds

    rospy.wait_for_service("/gazebo/set_model_state")
    set_state = rospy.ServiceProxy("/gazebo/set_model_state", SetModelState)

    rate = rospy.Rate(20.0)
    t0 = rospy.Time.now().to_sec()
    while not rospy.is_shutdown():
        t = rospy.Time.now().to_sec() - t0
        y = y_center + amplitude * math.sin(2.0 * math.pi * t / period)

        state = ModelState()
        state.model_name = model_name
        state.reference_frame = frame_id
        state.pose.position.x = x_center
        state.pose.position.y = y
        state.pose.position.z = z_center
        # keep fixed orientation (no rotation)
        state.pose.orientation.w = 1.0

        req = SetModelStateRequest()
        req.model_state = state
        try:
            set_state(req)
        except rospy.ServiceException:
            pass

        rate.sleep()

if __name__ == "__main__":
    main()
