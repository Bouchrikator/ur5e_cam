#!/usr/bin/env python3
"""
Eye-to-hand calibration using visp_hand2eye_calibration ROS package.

Setup:
  - Camera (RealSense D435) is FIXED (e.g. on a tripod)
  - AprilTag 36h11 is attached to the robot end-effector
  - Robot is controlled via ROS (ur_robot_driver)

Workflow:
  1. Move the robot to different poses (manually via teach pendant or MoveIt)
  2. Press ENTER to capture each sample (camera-to-tag + base-to-ee transforms)
  3. After >= 8 samples, press 'c' to compute the calibration
  4. Result: base_link -> camera transform (rPc)

The script publishes each sample pair to the visp_hand2eye_calibration
calibrator node, then calls the compute service.
"""

import sys
import rospy
import tf2_ros
import numpy as np
import yaml
import os

from geometry_msgs.msg import Transform, TransformStamped
from apriltag_ros.msg import AprilTagDetectionArray
from visp_hand2eye_calibration.srv import compute_effector_camera, reset


class EyeToHandCalibrator:
    def __init__(self):
        rospy.init_node('eye_to_hand_calibration', anonymous=True)

        # Parameters
        self.base_frame = rospy.get_param('~base_frame', 'base_link')
        self.ee_frame = rospy.get_param('~ee_frame', 'tool0')
        self.tag_id = rospy.get_param('~tag_id', 0)

        # TF listener
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer)

        # Publishers to calibrator topics
        self.world_effector_pub = rospy.Publisher(
            '/world_effector', Transform, queue_size=10)
        self.camera_object_pub = rospy.Publisher(
            '/camera_object', Transform, queue_size=10)

        # Latest tag detection
        self.latest_detection = None
        self.tag_sub = rospy.Subscriber(
            '/tag_detections',
            AprilTagDetectionArray,
            self.tag_callback)

        self.samples = []
        rospy.loginfo("Eye-to-hand calibrator ready.")
        rospy.loginfo("  base_frame: %s", self.base_frame)
        rospy.loginfo("  ee_frame:   %s", self.ee_frame)
        rospy.loginfo("  tag_id:     %d", self.tag_id)

    def tag_callback(self, msg):
        for det in msg.detections:
            if det.id[0] == self.tag_id:
                self.latest_detection = det
                return

    def get_ee_pose(self):
        """Get base_link -> tool0 transform from TF."""
        try:
            t = self.tf_buffer.lookup_transform(
                self.base_frame, self.ee_frame,
                rospy.Time(0), rospy.Duration(2.0))
            return t.transform
        except (tf2_ros.LookupException,
                tf2_ros.ConnectivityException,
                tf2_ros.ExtrapolationException) as e:
            rospy.logwarn("TF lookup failed: %s", e)
            return None

    def get_tag_pose(self):
        """Get camera -> tag transform from apriltag_ros detection."""
        det = self.latest_detection
        if det is None:
            return None

        # Check detection is recent (within 2 seconds)
        age = (rospy.Time.now() - det.pose.header.stamp).to_sec()
        if age > 2.0:
            rospy.logwarn("Tag detection is %.1fs old, skipping", age)
            return None

        t = Transform()
        t.translation.x = det.pose.pose.pose.position.x
        t.translation.y = det.pose.pose.pose.position.y
        t.translation.z = det.pose.pose.pose.position.z
        t.rotation.x = det.pose.pose.pose.orientation.x
        t.rotation.y = det.pose.pose.pose.orientation.y
        t.rotation.z = det.pose.pose.pose.orientation.z
        t.rotation.w = det.pose.pose.pose.orientation.w
        return t

    def preview_tag(self):
        """Show current tag detection status without capturing."""
        det = self.latest_detection
        if det is None:
            print("  [PREVIEW] No tag detected!")
            return
        age = (rospy.Time.now() - det.pose.header.stamp).to_sec()
        p = det.pose.pose.pose.position
        o = det.pose.pose.pose.orientation
        fresh = "OK" if age < 2.0 else "STALE (%.1fs)" % age
        print("  [PREVIEW] Tag %d: pos=[%.3f, %.3f, %.3f] age=%s" %
              (det.id[0], p.x, p.y, p.z, fresh))

    def capture_sample(self):
        """Capture one calibration sample."""
        ee_pose = self.get_ee_pose()
        if ee_pose is None:
            rospy.logerr("Cannot get end-effector pose from TF!")
            return False

        tag_pose = self.get_tag_pose()
        if tag_pose is None:
            rospy.logerr("No AprilTag detected! Make sure tag is visible.")
            return False

        # For eye-to-hand:
        #   world_effector = base -> end-effector (wMe)
        #   camera_object  = camera -> object/tag (cMo)
        self.world_effector_pub.publish(ee_pose)
        self.camera_object_pub.publish(tag_pose)

        n = len(self.samples) + 1
        self.samples.append({
            'ee': ee_pose,
            'tag': tag_pose
        })

        rospy.loginfo("Sample %d captured.", n)
        rospy.loginfo("  EE:  t=[%.4f, %.4f, %.4f]",
                       ee_pose.translation.x,
                       ee_pose.translation.y,
                       ee_pose.translation.z)
        rospy.loginfo("  Tag: t=[%.4f, %.4f, %.4f]",
                       tag_pose.translation.x,
                       tag_pose.translation.y,
                       tag_pose.translation.z)
        return True

    def delete_last_sample(self):
        """Delete the last captured sample and re-sync with visp calibrator."""
        if not self.samples:
            rospy.logwarn("No samples to delete.")
            return

        removed = self.samples.pop()
        rospy.loginfo("Deleted sample %d (EE t=[%.4f, %.4f, %.4f])",
                       len(self.samples) + 1,
                       removed['ee'].translation.x,
                       removed['ee'].translation.y,
                       removed['ee'].translation.z)

        # visp calibrator doesn't support removing individual samples,
        # so we reset and republish all remaining samples
        try:
            rospy.wait_for_service('/reset', timeout=5.0)
            rst = rospy.ServiceProxy('/reset', reset)
            rst()
        except (rospy.ServiceException, rospy.ROSException) as e:
            rospy.logwarn("Reset during delete failed: %s", e)
            return

        for s in self.samples:
            self.world_effector_pub.publish(s['ee'])
            self.camera_object_pub.publish(s['tag'])
            rospy.sleep(0.05)  # small delay for calibrator to process

        rospy.loginfo("%d samples remaining.", len(self.samples))

    def compute_calibration(self):
        """Call visp calibration service and return result."""
        if len(self.samples) < 3:
            rospy.logerr("Need at least 3 samples (have %d). "
                         "8-15 recommended.", len(self.samples))
            return None

        rospy.loginfo("Computing calibration with %d samples...",
                       len(self.samples))

        try:
            rospy.wait_for_service('/compute_effector_camera', timeout=5.0)
            compute = rospy.ServiceProxy(
                '/compute_effector_camera', compute_effector_camera)
            resp = compute()

            rospy.loginfo("=" * 50)
            rospy.loginfo("CALIBRATION RESULT (base_link -> camera)")
            rospy.loginfo("=" * 50)
            t = resp.effector_camera
            rospy.loginfo("Translation: [%.6f, %.6f, %.6f]",
                           t.translation.x, t.translation.y, t.translation.z)
            rospy.loginfo("Rotation:    [%.6f, %.6f, %.6f, %.6f]",
                           t.rotation.x, t.rotation.y, t.rotation.z,
                           t.rotation.w)

            self.save_result(t)
            return t

        except rospy.ServiceException as e:
            rospy.logerr("Calibration service failed: %s", e)
            return None
        except rospy.ROSException as e:
            rospy.logerr("Service not available: %s", e)
            return None

    def save_result(self, t):
        """Save calibration result as YAML and as a 4x4 homogeneous matrix."""
        # Build 4x4 matrix from Transform
        from tf.transformations import quaternion_matrix
        q = [t.rotation.x, t.rotation.y, t.rotation.z, t.rotation.w]
        mat = quaternion_matrix(q)
        mat[0, 3] = t.translation.x
        mat[1, 3] = t.translation.y
        mat[2, 3] = t.translation.z

        # Save to ur5e_ibvs/config/
        config_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            'config')

        # Save as rPc.yaml (robot-base to camera)
        rPc_path = os.path.join(config_dir, 'rPc.yaml')
        rPc_data = {
            'rPc': {
                'rows': 4,
                'cols': 4,
                'data': mat.flatten().tolist()
            },
            'translation': {
                'x': float(t.translation.x),
                'y': float(t.translation.y),
                'z': float(t.translation.z),
            },
            'rotation_quaternion': {
                'x': float(t.rotation.x),
                'y': float(t.rotation.y),
                'z': float(t.rotation.z),
                'w': float(t.rotation.w),
            },
            'num_samples': len(self.samples),
        }
        with open(rPc_path, 'w') as f:
            yaml.dump(rPc_data, f, default_flow_style=False)
        rospy.loginfo("Saved calibration to %s", rPc_path)

        # Print in a copy-paste-friendly format
        rospy.loginfo("4x4 homogeneous matrix (base_link -> camera):")
        for row in range(4):
            rospy.loginfo("  [%10.6f, %10.6f, %10.6f, %10.6f]",
                           mat[row, 0], mat[row, 1],
                           mat[row, 2], mat[row, 3])

    def reset_calibrator(self):
        """Reset the visp calibrator (clear all samples)."""
        try:
            rospy.wait_for_service('/reset', timeout=5.0)
            rst = rospy.ServiceProxy('/reset', reset)
            rst()
            self.samples = []
            rospy.loginfo("Calibrator reset. All samples cleared.")
        except (rospy.ServiceException, rospy.ROSException) as e:
            rospy.logwarn("Reset failed: %s", e)

    def run(self):
        """Interactive loop."""
        rospy.sleep(1.0)  # Wait for connections

        print("\n" + "=" * 55)
        print("  EYE-TO-HAND CALIBRATION")
        print("=" * 55)
        print("Move the robot so the AprilTag is visible to the camera.")
        print("At each pose:")
        print("  ENTER   -> capture sample")
        print("  p       -> preview tag detection (check before capture)")
        print("  d       -> delete last sample")
        print("  c       -> compute calibration")
        print("  r       -> reset (clear all samples)")
        print("  q       -> quit")
        print("Capture at least 8 different poses (varied orientations).")
        print("=" * 55 + "\n")

        while not rospy.is_shutdown():
            try:
                cmd = input("[%d samples] > " % len(self.samples)).strip().lower()
            except EOFError:
                break

            if cmd == 'q':
                break
            elif cmd == 'c':
                self.compute_calibration()
            elif cmd == 'r':
                self.reset_calibrator()
            elif cmd == 'd':
                self.delete_last_sample()
            elif cmd == 'p':
                self.preview_tag()
            elif cmd == '':
                self.capture_sample()
            else:
                print("Unknown command. ENTER=capture, p=preview, "
                      "d=delete last, c=compute, r=reset, q=quit")


if __name__ == '__main__':
    try:
        node = EyeToHandCalibrator()
        node.run()
    except rospy.ROSInterruptException:
        pass
