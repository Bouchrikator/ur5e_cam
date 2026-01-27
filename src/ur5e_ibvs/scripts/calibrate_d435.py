#!/usr/bin/env python3
"""
RealSense D435 Camera Calibration Tool for Gazebo

This script helps calibrate and verify the simulated D435 camera parameters.
It can:
1. Display current camera intrinsics from camera_info topic
2. Verify depth accuracy using a known object
3. Generate calibration YAML files for use with camera_calibration_parsers

Usage:
    rosrun ur5e_ibvs calibrate_d435.py [--verify] [--save]
"""

import rospy
import numpy as np
import cv2
from cv_bridge import CvBridge
from sensor_msgs.msg import Image, CameraInfo
from geometry_msgs.msg import PointStamped
import tf2_ros
import tf2_geometry_msgs
import argparse
import yaml
import os


class D435Calibrator:
    def __init__(self):
        rospy.init_node('d435_calibrator', anonymous=True)
        
        self.bridge = CvBridge()
        
        # Camera info storage
        self.color_info = None
        self.depth_info = None
        self.color_image = None
        self.depth_image = None
        
        # TF buffer
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer)
        
        # Subscribers
        rospy.Subscriber('/d435/color/camera_info', CameraInfo, self.color_info_cb)
        rospy.Subscriber('/d435/depth/camera_info', CameraInfo, self.depth_info_cb)
        rospy.Subscriber('/d435/color/image_raw', Image, self.color_image_cb)
        rospy.Subscriber('/d435/depth/image_raw', Image, self.depth_image_cb)
        
        # Also subscribe to the compatibility topic
        rospy.Subscriber('/myur5e/wrist_camera/wrist_camera_info', CameraInfo, self.compat_info_cb)
        
        self.compat_info = None
        
        rospy.loginfo("D435 Calibrator initialized. Waiting for camera data...")
        
    def color_info_cb(self, msg):
        self.color_info = msg
        
    def depth_info_cb(self, msg):
        self.depth_info = msg
        
    def color_image_cb(self, msg):
        try:
            self.color_image = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        except Exception as e:
            rospy.logwarn(f"Color image conversion failed: {e}")
            
    def depth_image_cb(self, msg):
        try:
            # Depth images from Gazebo are typically 32FC1
            self.depth_image = self.bridge.imgmsg_to_cv2(msg, "32FC1")
        except Exception as e:
            rospy.logwarn(f"Depth image conversion failed: {e}")
            
    def compat_info_cb(self, msg):
        self.compat_info = msg

    def print_camera_info(self):
        """Print current camera intrinsics"""
        print("\n" + "="*60)
        print("INTEL REALSENSE D435 - CAMERA CALIBRATION INFO")
        print("="*60)
        
        if self.color_info:
            print("\n--- COLOR CAMERA (RGB) ---")
            print(f"  Resolution: {self.color_info.width} x {self.color_info.height}")
            print(f"  Frame ID: {self.color_info.header.frame_id}")
            K = np.array(self.color_info.K).reshape(3, 3)
            print(f"  Intrinsic Matrix K:")
            print(f"    fx = {K[0,0]:.4f}")
            print(f"    fy = {K[1,1]:.4f}")
            print(f"    cx = {K[0,2]:.4f}")
            print(f"    cy = {K[1,2]:.4f}")
            D = np.array(self.color_info.D)
            print(f"  Distortion (D): {D}")
        else:
            print("\n--- COLOR CAMERA: Not receiving data ---")
            
        if self.depth_info:
            print("\n--- DEPTH CAMERA (IR Stereo) ---")
            print(f"  Resolution: {self.depth_info.width} x {self.depth_info.height}")
            print(f"  Frame ID: {self.depth_info.header.frame_id}")
            K = np.array(self.depth_info.K).reshape(3, 3)
            print(f"  Intrinsic Matrix K:")
            print(f"    fx = {K[0,0]:.4f}")
            print(f"    fy = {K[1,1]:.4f}")
            print(f"    cx = {K[0,2]:.4f}")
            print(f"    cy = {K[1,2]:.4f}")
            D = np.array(self.depth_info.D)
            print(f"  Distortion (D): {D}")
        else:
            print("\n--- DEPTH CAMERA: Not receiving data ---")
            
        if self.compat_info:
            print("\n--- COMPATIBILITY CAMERA (wrist_camera) ---")
            print(f"  Resolution: {self.compat_info.width} x {self.compat_info.height}")
            print(f"  Frame ID: {self.compat_info.header.frame_id}")
            K = np.array(self.compat_info.K).reshape(3, 3)
            print(f"  Intrinsic Matrix K:")
            print(f"    fx = {K[0,0]:.4f}")
            print(f"    fy = {K[1,1]:.4f}")
            print(f"    cx = {K[0,2]:.4f}")
            print(f"    cy = {K[1,2]:.4f}")
        
        print("\n" + "="*60)
        
    def verify_depth_accuracy(self):
        """Verify depth accuracy by measuring center pixel depth"""
        print("\n--- DEPTH VERIFICATION ---")
        
        if self.depth_image is None:
            print("  No depth image available!")
            return
            
        h, w = self.depth_image.shape
        center_depth = self.depth_image[h//2, w//2]
        
        print(f"  Depth image size: {w} x {h}")
        print(f"  Center pixel depth: {center_depth:.4f} m")
        
        # Calculate statistics
        valid_depths = self.depth_image[np.isfinite(self.depth_image) & (self.depth_image > 0)]
        if len(valid_depths) > 0:
            print(f"  Min depth: {np.min(valid_depths):.4f} m")
            print(f"  Max depth: {np.max(valid_depths):.4f} m")
            print(f"  Mean depth: {np.mean(valid_depths):.4f} m")
            print(f"  Valid pixels: {len(valid_depths)} / {w*h} ({100*len(valid_depths)/(w*h):.1f}%)")
        else:
            print("  No valid depth data!")
            
    def get_depth_at_pixel(self, u, v):
        """Get depth value at a specific pixel"""
        if self.depth_image is None:
            return None
        h, w = self.depth_image.shape
        if 0 <= u < w and 0 <= v < h:
            return self.depth_image[int(v), int(u)]
        return None
        
    def pixel_to_3d(self, u, v, depth):
        """Convert pixel coordinates to 3D point using camera intrinsics"""
        if self.depth_info is None:
            return None
            
        K = np.array(self.depth_info.K).reshape(3, 3)
        fx, fy = K[0, 0], K[1, 1]
        cx, cy = K[0, 2], K[1, 2]
        
        x = (u - cx) * depth / fx
        y = (v - cy) * depth / fy
        z = depth
        
        return np.array([x, y, z])
        
    def save_calibration(self, filename="d435_calibration.yaml"):
        """Save calibration to YAML file"""
        if self.color_info is None or self.depth_info is None:
            print("Cannot save - missing camera info!")
            return
            
        calibration = {
            'camera_name': 'd435',
            'color': {
                'width': self.color_info.width,
                'height': self.color_info.height,
                'frame_id': self.color_info.header.frame_id,
                'K': list(self.color_info.K),
                'D': list(self.color_info.D),
                'P': list(self.color_info.P),
            },
            'depth': {
                'width': self.depth_info.width,
                'height': self.depth_info.height,
                'frame_id': self.depth_info.header.frame_id,
                'K': list(self.depth_info.K),
                'D': list(self.depth_info.D),
                'P': list(self.depth_info.P),
            }
        }
        
        filepath = os.path.join(os.path.dirname(__file__), '..', 'config', filename)
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        with open(filepath, 'w') as f:
            yaml.dump(calibration, f, default_flow_style=False)
            
        print(f"Calibration saved to: {filepath}")
        
    def interactive_depth_test(self):
        """Interactive depth testing with mouse clicks"""
        if self.color_image is None or self.depth_image is None:
            print("Images not available for interactive test!")
            return
            
        print("\nInteractive Depth Test")
        print("  - Click on the image to measure depth at that point")
        print("  - Press 'q' to quit")
        print("  - Press 's' to save current calibration")
        
        def mouse_callback(event, x, y, flags, param):
            if event == cv2.EVENT_LBUTTONDOWN:
                depth = self.get_depth_at_pixel(x, y)
                if depth is not None and depth > 0:
                    point_3d = self.pixel_to_3d(x, y, depth)
                    print(f"  Pixel ({x}, {y}) -> Depth: {depth:.4f}m -> 3D: [{point_3d[0]:.4f}, {point_3d[1]:.4f}, {point_3d[2]:.4f}]")
                else:
                    print(f"  Pixel ({x}, {y}) -> No valid depth")
                    
        cv2.namedWindow('D435 Calibration')
        cv2.setMouseCallback('D435 Calibration', mouse_callback)
        
        while not rospy.is_shutdown():
            if self.color_image is not None and self.depth_image is not None:
                # Create visualization
                color_vis = self.color_image.copy()
                
                # Normalize depth for visualization
                depth_vis = self.depth_image.copy()
                depth_vis = np.clip(depth_vis, 0, 2.0)  # Clip to 2m
                depth_vis = (depth_vis / 2.0 * 255).astype(np.uint8)
                depth_vis = cv2.applyColorMap(depth_vis, cv2.COLORMAP_JET)
                
                # Stack images
                combined = np.hstack([color_vis, depth_vis])
                
                # Add text
                cv2.putText(combined, "RGB", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
                cv2.putText(combined, "Depth", (650, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
                
                cv2.imshow('D435 Calibration', combined)
                
            key = cv2.waitKey(30) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                self.save_calibration()
                
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description='D435 Camera Calibration Tool')
    parser.add_argument('--verify', action='store_true', help='Verify depth accuracy')
    parser.add_argument('--save', action='store_true', help='Save calibration to file')
    parser.add_argument('--interactive', action='store_true', help='Interactive depth testing')
    args = parser.parse_args()
    
    calibrator = D435Calibrator()
    
    # Wait for data
    rospy.sleep(2.0)
    
    # Print camera info
    calibrator.print_camera_info()
    
    if args.verify:
        calibrator.verify_depth_accuracy()
        
    if args.save:
        calibrator.save_calibration()
        
    if args.interactive:
        calibrator.interactive_depth_test()
    else:
        # Keep node running to allow data collection
        print("\nPress Ctrl+C to exit or run with --interactive for depth testing")
        rospy.spin()


if __name__ == '__main__':
    main()
