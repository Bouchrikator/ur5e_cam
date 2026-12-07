#!/usr/bin/env python3
"""
Attach the cable end (green sphere) to a fixed point on the table.

This places an invisible anchor on the table surface and attaches
cable_end_link to it. The cable end stays pinned to the table so
the cable stretches when the arm moves.

Runs automatically from myur5e_cable_gazebo.launch (with a delay),
or manually:
    rosrun ur5e_ibvs attach_cable_to_table.py
"""
import rospy
from geometry_msgs.msg import Pose, Point, Quaternion
from gazebo_msgs.srv import SetModelState
from gazebo_msgs.msg import ModelState
from gazebo_ros_link_attacher.srv import Attach, AttachRequest

# Fixed anchor point on the table surface (world frame)
# Table centre X=0.7, Y=0.0, surface Z≈0.73
ANCHOR_X = 0.7
ANCHOR_Y = 0.0
ANCHOR_Z = 0.73


def main():
    rospy.init_node("attach_cable_to_table", anonymous=True)

    rospy.loginfo("Waiting for Gazebo services...")
    rospy.wait_for_service("/gazebo/set_model_state")
    rospy.wait_for_service("/link_attacher_node/attach")

    set_model = rospy.ServiceProxy("/gazebo/set_model_state", SetModelState)
    attach = rospy.ServiceProxy("/link_attacher_node/attach", Attach)

    # 1. Place the anchor at the fixed table-surface point
    state = ModelState()
    state.model_name = "cable_anchor"
    state.pose = Pose(Point(ANCHOR_X, ANCHOR_Y, ANCHOR_Z),
                      Quaternion(0, 0, 0, 1))
    state.reference_frame = "world"
    set_resp = set_model(state)
    if not set_resp.success:
        rospy.logerr("Could not move cable_anchor: %s", set_resp.status_message)
        return
    rospy.loginfo("Anchor placed on table at (%.2f, %.2f, %.2f)",
                  ANCHOR_X, ANCHOR_Y, ANCHOR_Z)

    rospy.sleep(0.5)

    # 2. Attach cable_end_link (robot) to anchor_link (cable_anchor)
    req = AttachRequest()
    req.model_name_1 = "robot"
    req.link_name_1 = "cable_end_link"
    req.model_name_2 = "cable_anchor"
    req.link_name_2 = "anchor_link"
    resp = attach(req)
    if resp.ok:
        rospy.loginfo("Cable end FIXED to table! Move the arm to stretch the cable.")
    else:
        rospy.logerr("Attach failed!")


if __name__ == "__main__":
    main()
