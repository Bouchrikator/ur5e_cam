#!/usr/bin/env python3
"""
Eye-in-hand calibration data collector for UR5e + RealSense D435.

This script collects the data needed to solve the AX=XB hand-eye calibration
problem using the Ceres-based solver from ros_eyeinhand_calibration_solver.

What it records at each pose:
  - T_i: Translation of the gripper (ee_link) in base_link frame (from TF / robot FK)
  - Q_i: Rotation quaternion of the gripper (ee_link) in base_link frame
  - T_j: Translation of the calibration object in the camera frame (from AprilTag / sphere detection)

Usage:
  1. Place a calibration target (AprilTag or sphere) at a FIXED location in the workspace
  2. Launch the UR5e driver + RealSense D435
  3. Run this script
  4. Move the robot to 15+ different poses where the target is visible
  5. Press ENTER at each pose to record, 'q' to finish and save

Requirements:
  - roslaunch ur_robot_driver ur5e_bringup.launch robot_ip:=192.168.1.133
  - roslaunch realsense2_camera rs_camera.launch
  - (Optional) roslaunch apriltag_ros continuous_detection.launch  (for AprilTag mode)
"""

import rospy
import tf2_ros
import numpy as np
import yaml
import sys
import os
from datetime import datetime
from geometry_msgs.msg import TransformStamped
from sensor_msgs.msg import Image, CameraInfo
from cv_bridge import CvBridge
import cv2

# Try to import apriltag_ros messages (optional)
try:
    from apriltag_ros.msg import AprilTagDetectionArray
    HAS_APRILTAG = True
except ImportError:
    HAS_APRILTAG = False
    rospy.logwarn("apriltag_ros not found. Using ArUco detection fallback.")


class CalibrationDataCollector:
    def __init__(self):
        rospy.init_node('calibration_data_collector', anonymous=True)

        # Parameters
        self.base_frame = rospy.get_param('~base_frame', 'base_link')
        self.ee_frame = rospy.get_param('~ee_frame', 'tool0')
        self.camera_frame = rospy.get_param('~camera_frame', 'd435_color_optical_frame')
        self.detection_mode = rospy.get_param('~detection_mode', 'aruco')  # 'aruco' or 'apriltag' or 'sphere'
        self.marker_size = rospy.get_param('~marker_size', 0.05)  # 5cm marker
        self.aruco_dict_id = rospy.get_param('~aruco_dict_id', 0)  # DICT_4X4_50
        self.marker_id = rospy.get_param('~marker_id', 0)
        self.output_dir = rospy.get_param('~output_dir',
                                           os.path.join(os.path.dirname(__file__), '..', 'src', 'ur5e_ibvs', 'config'))

        # TF
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer)

        # Camera
        self.bridge = CvBridge()
        self.camera_matrix = None
        self.dist_coeffs = None
        self.latest_image = None
        self.latest_detection = None  # (tvec, rvec) of target in camera frame

        # Data storage
        self.tis = []  # Gripper translations in base frame (N x 3)
        self.qis = []  # Gripper rotations as quaternion [qw, qx, qy, qz] (N x 4)
        self.tjs = []  # Target translations in camera frame (N x 3)

        # Subscribers
        self.image_sub = rospy.Subscriber('/camera/color/image_raw', Image, self.image_cb, queue_size=1)
        self.info_sub = rospy.Subscriber('/camera/color/camera_info', CameraInfo, self.camera_info_cb, queue_size=1)

        if self.detection_mode == 'apriltag' and HAS_APRILTAG:
            self.tag_sub = rospy.Subscriber('/tag_detections', AprilTagDetectionArray,
                                             self.apriltag_cb, queue_size=1)

        # ArUco detector
        if self.detection_mode == 'aruco':
            aruco_dicts = {
                0: cv2.aruco.DICT_4X4_50,
                1: cv2.aruco.DICT_4X4_100,
                2: cv2.aruco.DICT_5X5_50,
                3: cv2.aruco.DICT_6X6_50,
                4: cv2.aruco.DICT_APRILTAG_36H11,
                5: cv2.aruco.DICT_APRILTAG_25H9,
                6: cv2.aruco.DICT_APRILTAG_16H5,
                7: cv2.aruco.DICT_ARUCO_ORIGINAL,
            }
            dict_id = aruco_dicts.get(self.aruco_dict_id, cv2.aruco.DICT_4X4_50)
            self.aruco_dict = cv2.aruco.getPredefinedDictionary(dict_id)
            self.aruco_params = cv2.aruco.DetectorParameters()
            self.aruco_detector = cv2.aruco.ArucoDetector(self.aruco_dict, self.aruco_params)

        rospy.loginfo("=== Eye-in-Hand Calibration Data Collector ===")
        rospy.loginfo(f"Base frame:   {self.base_frame}")
        rospy.loginfo(f"EE frame:     {self.ee_frame}")
        rospy.loginfo(f"Camera frame: {self.camera_frame}")
        rospy.loginfo(f"Detection:    {self.detection_mode}")
        rospy.loginfo(f"Marker size:  {self.marker_size}m")
        rospy.loginfo("Waiting for camera and TF...")

    def camera_info_cb(self, msg):
        if self.camera_matrix is None:
            self.camera_matrix = np.array(msg.K).reshape(3, 3)
            self.dist_coeffs = np.array(msg.D)
            rospy.loginfo(f"Camera intrinsics received: fx={self.camera_matrix[0,0]:.1f}, "
                          f"fy={self.camera_matrix[1,1]:.1f}, "
                          f"cx={self.camera_matrix[0,2]:.1f}, cy={self.camera_matrix[1,2]:.1f}")

    def image_cb(self, msg):
        try:
            self.latest_image = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
            if self.detection_mode == 'aruco' and self.camera_matrix is not None:
                self._detect_aruco()
        except Exception as e:
            rospy.logwarn(f"Image conversion error: {e}")

    def _detect_aruco(self):
        """Detect ArUco marker and estimate pose."""
        gray = cv2.cvtColor(self.latest_image, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = self.aruco_detector.detectMarkers(gray)

        if ids is not None and self.marker_id in ids.flatten():
            idx = list(ids.flatten()).index(self.marker_id)
            # Define marker corners in 3D (marker frame)
            half = self.marker_size / 2.0
            obj_points = np.array([[-half, half, 0], [half, half, 0],
                                   [half, -half, 0], [-half, -half, 0]], dtype=np.float32)
            _, rvec, tvec = cv2.solvePnP(obj_points, corners[idx].reshape(-1, 2),
                                          self.camera_matrix, self.dist_coeffs)
            self.latest_detection = (tvec.flatten(), rvec.flatten())
        else:
            self.latest_detection = None

    def apriltag_cb(self, msg):
        """Handle AprilTag detections."""
        if len(msg.detections) > 0:
            det = msg.detections[0]
            pos = det.pose.pose.pose.position
            self.latest_detection = (np.array([pos.x, pos.y, pos.z]), None)
        else:
            self.latest_detection = None

    def get_ee_pose(self):
        """Get end-effector pose in base frame from TF."""
        try:
            trans = self.tf_buffer.lookup_transform(
                self.base_frame, self.ee_frame, rospy.Time(0), rospy.Duration(2.0))
            t = trans.transform.translation
            q = trans.transform.rotation
            translation = np.array([t.x, t.y, t.z])
            quaternion = np.array([q.w, q.x, q.y, q.z])  # [qw, qx, qy, qz]
            return translation, quaternion
        except Exception as e:
            rospy.logwarn(f"TF lookup failed: {e}")
            return None, None

    def record_pose(self):
        """Record one calibration sample."""
        # Get gripper pose
        ti, qi = self.get_ee_pose()
        if ti is None:
            rospy.logwarn("Could not get end-effector pose from TF!")
            return False

        # Get target detection
        if self.latest_detection is None:
            rospy.logwarn("No calibration target detected in camera!")
            return False

        tj = self.latest_detection[0]  # Translation only (rotation not required by solver)

        self.tis.append(ti.tolist())
        self.qis.append(qi.tolist())
        self.tjs.append(tj.tolist())

        n = len(self.tis)
        rospy.loginfo(f"[{n}] Recorded pose:")
        rospy.loginfo(f"  T_i (ee in base):     [{ti[0]:.4f}, {ti[1]:.4f}, {ti[2]:.4f}]")
        rospy.loginfo(f"  Q_i (ee rotation):    [{qi[0]:.4f}, {qi[1]:.4f}, {qi[2]:.4f}, {qi[3]:.4f}]")
        rospy.loginfo(f"  T_j (target in cam):  [{tj[0]:.4f}, {tj[1]:.4f}, {tj[2]:.4f}]")
        return True

    def save_data(self):
        """Save collected data to YAML file."""
        if len(self.tis) < 11:
            rospy.logwarn(f"Only {len(self.tis)} samples collected. Need at least 11!")
            rospy.logwarn("Data will be saved but may not be sufficient for calibration.")

        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = os.path.join(self.output_dir, f'calibration_data_{timestamp}.yaml')

        data = {
            'calibration_data': {
                'num_samples': len(self.tis),
                'base_frame': self.base_frame,
                'ee_frame': self.ee_frame,
                'camera_frame': self.camera_frame,
                'detection_mode': self.detection_mode,
                'marker_size': self.marker_size,
                'tis': self.tis,   # N x 3 gripper translations
                'qis': self.qis,   # N x 4 gripper quaternions [qw, qx, qy, qz]
                'tjs': self.tjs,   # N x 3 target-in-camera translations
            }
        }

        os.makedirs(os.path.dirname(filename), exist_ok=True)
        with open(filename, 'w') as f:
            yaml.dump(data, f, default_flow_style=False)

        rospy.loginfo(f"Calibration data saved to: {filename}")
        rospy.loginfo(f"Total samples: {len(self.tis)}")
        return filename

    def show_live_view(self):
        """Show camera image with detection overlay."""
        if self.latest_image is None:
            return
        display = self.latest_image.copy()

        if self.detection_mode == 'aruco' and self.camera_matrix is not None:
            gray = cv2.cvtColor(display, cv2.COLOR_BGR2GRAY)
            corners, ids, _ = self.aruco_detector.detectMarkers(gray)
            if ids is not None:
                cv2.aruco.drawDetectedMarkers(display, corners, ids)
                if self.marker_id in ids.flatten():
                    idx = list(ids.flatten()).index(self.marker_id)
                    half = self.marker_size / 2.0
                    obj_points = np.array([[-half, half, 0], [half, half, 0],
                                           [half, -half, 0], [-half, -half, 0]], dtype=np.float32)
                    _, rvec, tvec = cv2.solvePnP(obj_points, corners[idx].reshape(-1, 2),
                                                  self.camera_matrix, self.dist_coeffs)
                    cv2.drawFrameAxes(display, self.camera_matrix, self.dist_coeffs,
                                      rvec, tvec, self.marker_size * 0.5)

        status = "TARGET DETECTED" if self.latest_detection else "NO TARGET"
        color = (0, 255, 0) if self.latest_detection else (0, 0, 255)
        cv2.putText(display, f"{status} | Samples: {len(self.tis)}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        cv2.putText(display, "ENTER=record | q=save&quit",
                    (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        cv2.imshow('Calibration Data Collector', display)

    def run(self):
        """Main interactive loop."""
        rospy.sleep(2.0)  # Wait for TF and camera

        if self.camera_matrix is None:
            rospy.logwarn("No camera_info received yet. Check /camera/color/camera_info topic.")

        rospy.loginfo("=" * 60)
        rospy.loginfo("INSTRUCTIONS:")
        rospy.loginfo("  1. Move robot so calibration target is visible")
        rospy.loginfo("  2. Press ENTER in the OpenCV window to record")
        rospy.loginfo("  3. Move to a DIFFERENT pose (vary position AND orientation)")
        rospy.loginfo("  4. Repeat for 15-20+ poses")
        rospy.loginfo("  5. Press 'q' to save and quit")
        rospy.loginfo(f"  Minimum required: 11 poses")
        rospy.loginfo("=" * 60)

        rate = rospy.Rate(30)
        while not rospy.is_shutdown():
            self.show_live_view()
            key = cv2.waitKey(1) & 0xFF

            if key == 13:  # ENTER
                self.record_pose()
            elif key == ord('q'):
                break

            rate.sleep()

        cv2.destroyAllWindows()

        if len(self.tis) > 0:
            filename = self.save_data()
            rospy.loginfo(f"\nNext step: run solve_eyeinhand_calibration.py {filename}")
        else:
            rospy.loginfo("No data collected.")


if __name__ == '__main__':
    try:
        collector = CalibrationDataCollector()
        collector.run()
    except rospy.ROSInterruptException:
        pass
