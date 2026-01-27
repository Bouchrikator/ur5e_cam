/**
 * @file ur5e_apriltag_ibvs_node.cpp
 * @brief AprilTag-based IBVS with UR5e robot - Following ViSP servoFrankaIBVS.cpp pattern
 * 
 * This implementation follows the exact pattern from:
 * https://visp-doc.inria.fr/doxygen/visp-daily/tutorial-franka-ibvs.html
 * 
 * IBVS Control Law: v_c = -lambda * L_inv * e
 * where:
 *   e = s - s* (feature error)
 *   L = interaction matrix (8x6 for 4 points)
 *   s = current visual features (4 points × 2 coordinates)
 */

#include <ros/ros.h>
#include <image_transport/image_transport.h>
#include <sensor_msgs/Image.h>
#include <sensor_msgs/CameraInfo.h>
#include <geometry_msgs/TwistStamped.h>
#include <std_msgs/Float64MultiArray.h>
#include <apriltag_ros/AprilTagDetectionArray.h>

#include <cv_bridge/cv_bridge.h>
#include <tf2_ros/transform_listener.h>
#include <tf2_ros/buffer.h>
#include <tf2/LinearMath/Transform.h>

#include <Eigen/Dense>
#include <opencv2/imgproc.hpp>
#include <cmath>
#include <vector>
#include <iostream>
#include <iomanip>

/**
 * 3D Point in 3D space (homogeneous coordinates)
 */
class vpPoint
{
public:
  vpPoint() : X(0), Y(0), Z(0), x(0), y(0), Z_val(0) {}
  
  void setWorldCoordinates(double X_, double Y_, double Z_) {
    X = X_;
    Y = Y_;
    Z = Z_;
  }
  
  void projection(const Eigen::Vector3d &P, Eigen::Vector2d &p_out) {
    // p = (X/Z, Y/Z)
    double Pz = P[2];
    if (std::fabs(Pz) < 1e-6) Pz = 0.001;
    p_out[0] = P[0] / Pz;
    p_out[1] = P[1] / Pz;
  }
  
  // Transform 3D point: P_camera = R * P_world + t
  void changeFrame(const Eigen::Matrix4d &transform, Eigen::Vector3d &P_out) {
    Eigen::Vector4d P_hom(X, Y, Z, 1.0);
    Eigen::Vector4d P_transformed = transform * P_hom;
    P_out[0] = P_transformed[0];
    P_out[1] = P_transformed[1];
    P_out[2] = P_transformed[2];
  }
  
  double X, Y, Z; // World coordinates
  double x, y, Z_val; // Image coordinates
};

/**
 * Feature Point (2D image coordinate + depth)
 */
class vpFeaturePoint
{
public:
  vpFeaturePoint() : x(0), y(0), Z(0.1) {}
  
  void set_x(double x_) { x = x_; }
  void set_y(double y_) { y = y_; }
  void set_Z(double Z_) { Z = Z_; }
  
  double get_x() const { return x; }
  double get_y() const { return y; }
  double get_Z() const { return Z; }
  
  // Build feature from image point and depth
  void buildFrom(double u, double v, double fx, double fy, double cx, double cy, double Z_) {
    // Normalized coordinates
    x = (u - cx) / fx;
    y = (v - cy) / fy;
    Z = Z_;
  }
  
  double x, y, Z; // (x, y) = normalized image coordinates, Z = depth
};

/**
 * Compute interaction matrix for point feature at (x, y, Z)
 * L = [-1/Z,     0, x/Z,   xy,   -(1+x²),      y]
 *     [    0, -1/Z, y/Z, 1+y²,      -xy,     -x]
 */
Eigen::MatrixXd computePointInteractionMatrix(double x, double y, double Z) {
  Eigen::MatrixXd L(2, 6);
  
  double x2 = x * x;
  double y2 = y * y;
  double xy = x * y;
  double Z_inv = 1.0 / Z;
  
  // Row 1 (x feature)
  L(0, 0) = -Z_inv;
  L(0, 1) = 0;
  L(0, 2) = x * Z_inv;
  L(0, 3) = x * y;
  L(0, 4) = -(1 + x2);
  L(0, 5) = y;
  
  // Row 2 (y feature)
  L(1, 0) = 0;
  L(1, 1) = -Z_inv;
  L(1, 2) = y * Z_inv;
  L(1, 3) = 1 + y2;
  L(1, 4) = -x * y;
  L(1, 5) = -x;
  
  return L;
}

class UR5eAprilTagIBVS
{
private:
  ros::NodeHandle nh_;
  image_transport::ImageTransport it_;
  ros::Subscriber apriltag_sub_;
  ros::Subscriber camera_info_sub_;
  ros::Publisher twist_pub_;
  ros::Publisher error_pub_;
  
  tf2_ros::Buffer tf_buffer_;
  tf2_ros::TransformListener tf_listener_;
  
  // Camera intrinsics
  double fx_, fy_, cx_, cy_;
  
  // IBVS parameters
  double lambda_;
  double max_lin_, max_ang_;
  double convergence_threshold_;
  double tag_size_;
  double desired_depth_;
  int target_tag_id_;
  
  // Frame names
  std::string camera_frame_;
  std::string command_frame_;
  std::string apriltag_topic_;
  std::string servo_topic_;
  std::string camera_info_topic_;
  
  // State
  bool camera_info_ok_;
  bool use_camera_info_;
  bool tag_frame_y_down_;
  std::vector<vpPoint> point_;      // 4 CAD model points (tag corners)
  std::vector<vpPoint> point_d_;    // 4 desired points
  std::vector<vpFeaturePoint> p_;   // Current features
  std::vector<vpFeaturePoint> p_d_; // Desired features
  
  Eigen::Vector3d c_P_[4]; // Current 3D point positions in camera frame
  
public:
  UR5eAprilTagIBVS(ros::NodeHandle &nh)
    : nh_(nh), it_(nh_), tf_listener_(tf_buffer_),
      fx_(615.0), fy_(615.0), cx_(320.0), cy_(240.0),
      lambda_(0.5), max_lin_(0.1), max_ang_(0.15),
      convergence_threshold_(8.0), tag_size_(0.05),
      desired_depth_(0.35), target_tag_id_(0),
      camera_info_ok_(false),
      use_camera_info_(true),
      tag_frame_y_down_(true)
  {
    // Get parameters
    nh_.param("tag_size", tag_size_, tag_size_);
    nh_.param("desired_depth", desired_depth_, desired_depth_);
    nh_.param("lambda", lambda_, lambda_);
    nh_.param("max_linear_vel", max_lin_, max_lin_);
    nh_.param("max_angular_vel", max_ang_, max_ang_);
    nh_.param("cam_fx", fx_, fx_);
    nh_.param("cam_fy", fy_, fy_);
    nh_.param("cam_cx", cx_, cx_);
    nh_.param("cam_cy", cy_, cy_);
    nh_.param<std::string>("apriltag_topic", apriltag_topic_, "/tag_detections");
    nh_.param<std::string>("camera_frame", camera_frame_, "d435_depth_optical_frame");
    nh_.param<std::string>("command_frame", command_frame_, "d435_depth_optical_frame");
    nh_.param<std::string>("servo_topic", servo_topic_, "/servo_server/delta_twist_cmds");
    nh_.param<std::string>("camera_info_topic", camera_info_topic_, "/camera/color/camera_info");
    nh_.param("use_camera_info", use_camera_info_, use_camera_info_);
    nh_.param("tag_frame_y_down", tag_frame_y_down_, tag_frame_y_down_);
    
    // Initialize 4 points (AprilTag corners in CAD model)
    // Tag is in plane z=0, with corners at ±tag_size/2
    point_.resize(4);
    point_d_.resize(4);
    p_.resize(4);
    p_d_.resize(4);
    
    point_[0].setWorldCoordinates(-tag_size_ / 2., -tag_size_ / 2., 0);
    point_[1].setWorldCoordinates(+tag_size_ / 2., -tag_size_ / 2., 0);
    point_[2].setWorldCoordinates(+tag_size_ / 2., +tag_size_ / 2., 0);
    point_[3].setWorldCoordinates(-tag_size_ / 2., +tag_size_ / 2., 0);
    
    // Initialize subscribers/publishers
    apriltag_sub_ = nh_.subscribe(apriltag_topic_, 1, &UR5eAprilTagIBVS::detectCallback, this);
    if (use_camera_info_) {
      camera_info_sub_ = nh_.subscribe(camera_info_topic_, 1, &UR5eAprilTagIBVS::cameraInfoCallback, this);
    }
    twist_pub_ = nh_.advertise<geometry_msgs::TwistStamped>(servo_topic_, 10);
    error_pub_ = nh_.advertise<std_msgs::Float64MultiArray>("/ibvs/error", 10);
    
    ROS_INFO("[AprilTag IBVS] Initialized");
    ROS_INFO("[AprilTag IBVS]   Tag size: %.4f m", tag_size_);
    ROS_INFO("[AprilTag IBVS]   Desired depth: %.4f m", desired_depth_);
    ROS_INFO("[AprilTag IBVS]   Lambda: %.4f", lambda_);
    ROS_INFO("[AprilTag IBVS]   Camera: fx=%.1f fy=%.1f cx=%.1f cy=%.1f", fx_, fy_, cx_, cy_);
    ROS_INFO("[AprilTag IBVS]   Use camera_info: %s", use_camera_info_ ? "true" : "false");
    ROS_INFO("[AprilTag IBVS]   Tag frame y-down: %s", tag_frame_y_down_ ? "true" : "false");
  }

  void cameraInfoCallback(const sensor_msgs::CameraInfoConstPtr &msg) {
    if (msg->K[0] <= 0.0 || msg->K[4] <= 0.0) {
      ROS_WARN_THROTTLE(5.0, "[AprilTag IBVS] Invalid CameraInfo intrinsics");
      return;
    }
    fx_ = msg->K[0];
    fy_ = msg->K[4];
    cx_ = msg->K[2];
    cy_ = msg->K[5];
    if (!camera_info_ok_) {
      camera_info_ok_ = true;
      ROS_INFO("[AprilTag IBVS] Camera intrinsics updated: fx=%.2f fy=%.2f cx=%.2f cy=%.2f",
               fx_, fy_, cx_, cy_);
    }
  }
  
  /**
   * Compute desired visual features from desired pose
   */
  void setDesiredFeatures() {
    // Desired features: centered square with size based on desired depth
    // Use normalized image coordinates
    double s = tag_size_ / desired_depth_;
    double half = s / 2.0;

    if (tag_frame_y_down_) {
      // bottom-left, bottom-right, top-right, top-left
      p_d_[0].set_x(-half); p_d_[0].set_y( half);
      p_d_[1].set_x( half); p_d_[1].set_y( half);
      p_d_[2].set_x( half); p_d_[2].set_y(-half);
      p_d_[3].set_x(-half); p_d_[3].set_y(-half);
    } else {
      // bottom-left, bottom-right, top-right, top-left (y-up)
      p_d_[0].set_x(-half); p_d_[0].set_y(-half);
      p_d_[1].set_x( half); p_d_[1].set_y(-half);
      p_d_[2].set_x( half); p_d_[2].set_y( half);
      p_d_[3].set_x(-half); p_d_[3].set_y( half);
    }

    for (int i = 0; i < 4; ++i) {
      p_d_[i].set_Z(desired_depth_);
      ROS_DEBUG("[AprilTag IBVS] Desired feature %d: (%.4f, %.4f) Z=%.4f",
                i, p_d_[i].get_x(), p_d_[i].get_y(), p_d_[i].get_Z());
    }
  }
  
  /**
   * Main detection callback - runs IBVS control law
   */
  void detectCallback(const apriltag_ros::AprilTagDetectionArray::ConstPtr &msg) {
    if (msg->detections.empty()) {
      ROS_WARN_THROTTLE(1.0, "[AprilTag IBVS] No AprilTag detected");
      publishZeroTwist();
      return;
    }
    
    // Find target tag
    const apriltag_ros::AprilTagDetection *target_tag = nullptr;
    for (const auto &det : msg->detections) {
      if (!det.id.empty() && det.id[0] == target_tag_id_) {
        target_tag = &det;
        break;
      }
    }
    
    if (!target_tag) {
      ROS_WARN_THROTTLE(1.0, "[AprilTag IBVS] Target tag ID %d not found", target_tag_id_);
      publishZeroTwist();
      return;
    }
    
    // Extract tag pose (camera frame)
    const geometry_msgs::Pose &tag_pose = target_tag->pose.pose.pose;
    
    // Convert to Eigen
    Eigen::Vector3d tag_pos(
      tag_pose.position.x,
      tag_pose.position.y,
      tag_pose.position.z
    );
    Eigen::Quaterniond tag_quat(
      tag_pose.orientation.w,
      tag_pose.orientation.x,
      tag_pose.orientation.y,
      tag_pose.orientation.z
    );
    
    // Build c_M_o (camera to object/tag frame)
    Eigen::Matrix4d c_M_o = Eigen::Matrix4d::Identity();
    c_M_o.block<3, 3>(0, 0) = tag_quat.toRotationMatrix();
    c_M_o.block<3, 1>(0, 3) = tag_pos;
    
    // Set desired features on first detection
    static bool first_time = true;
    if (first_time) {
      setDesiredFeatures();
      first_time = false;
      ROS_INFO("[AprilTag IBVS] Desired features set");
    }
    
    // ==== CURRENT FEATURES ====
    // Get tag corners from pose: corners are at (±tag_size/2, ±tag_size/2, 0) in tag frame
    std::vector<cv::Point3f> corners_3d;
    if (tag_frame_y_down_) {
      corners_3d.push_back(cv::Point3f(-tag_size_/2, +tag_size_/2, 0));
      corners_3d.push_back(cv::Point3f(+tag_size_/2, +tag_size_/2, 0));
      corners_3d.push_back(cv::Point3f(+tag_size_/2, -tag_size_/2, 0));
      corners_3d.push_back(cv::Point3f(-tag_size_/2, -tag_size_/2, 0));
    } else {
      corners_3d.push_back(cv::Point3f(-tag_size_/2, -tag_size_/2, 0));
      corners_3d.push_back(cv::Point3f(+tag_size_/2, -tag_size_/2, 0));
      corners_3d.push_back(cv::Point3f(+tag_size_/2, +tag_size_/2, 0));
      corners_3d.push_back(cv::Point3f(-tag_size_/2, +tag_size_/2, 0));
    }
    
    // Transform corners to camera frame and extract features
    Eigen::MatrixXd L(8, 6); // 8 features (4 points × 2 coordinates), 6 DOF
    L.setZero();
    
    Eigen::VectorXd e(8);
    e.setZero();
    
    for (int i = 0; i < 4; ++i) {
      // Convert corner to Eigen and transform to camera frame
      Eigen::Vector4d corner_hom(
        corners_3d[i].x, corners_3d[i].y, corners_3d[i].z, 1.0
      );
      Eigen::Vector4d c_corner = c_M_o * corner_hom;
      
      c_P_[i] = c_corner.head<3>();
      double Z = c_P_[i][2];
      
      // Normalize to image coordinates
      Eigen::Vector2d img_coords = c_P_[i].head<2>() / Z;
      
      p_[i].set_x(img_coords[0]);
      p_[i].set_y(img_coords[1]);
      p_[i].set_Z(Z);
      
      // Compute error for this point: e = s - s* (current - desired)
      // Following ViSP convention exactly
      double ex = p_[i].get_x() - p_d_[i].get_x();
      double ey = p_[i].get_y() - p_d_[i].get_y();
      
      e[2*i]   = ex;
      e[2*i+1] = ey;
      
      // Compute interaction matrix for this point
      // Use current Z for interaction matrix (standard IBVS)
      Eigen::MatrixXd Li = computePointInteractionMatrix(img_coords[0], img_coords[1], Z);
      L.block<2, 6>(2*i, 0) = Li;
    }
    
    // ==== CONTROL LAW ====
    // Standard IBVS: v_c = -lambda * L_pinv * e
    // where e = s - s* (current - desired)
    
    // Pseudo-inverse using SVD
    Eigen::JacobiSVD<Eigen::MatrixXd> svd(L, Eigen::ComputeThinU | Eigen::ComputeThinV);
    Eigen::VectorXd singular = svd.singularValues();
    Eigen::VectorXd singular_inv(singular.size());
    const double damping = 0.01;
    for (int i = 0; i < singular.size(); ++i) {
      double s = singular(i);
      singular_inv(i) = s / (s * s + damping * damping);
    }
    Eigen::MatrixXd L_pinv = svd.matrixV() * singular_inv.asDiagonal() * svd.matrixU().transpose();
    
    // Velocity command in camera frame
    // TESTING: using +lambda instead of -lambda to check sign convention
    // Standard ViSP: v_c = -lambda * L_pinv * e
    // But we're testing +lambda to see if there's a sign mismatch somewhere
    Eigen::VectorXd v_c = +lambda_ * L_pinv * e;
    
    // Debug: show interaction matrix first row to verify signs
    ROS_INFO_THROTTLE(2.0, "[IBVS L row0] %.3f %.3f %.3f %.3f %.3f %.3f",
              L(0,0), L(0,1), L(0,2), L(0,3), L(0,4), L(0,5));
    ROS_INFO_THROTTLE(2.0, "[IBVS L_pinv col0] %.3f %.3f %.3f %.3f %.3f %.3f",
              L_pinv(0,0), L_pinv(1,0), L_pinv(2,0), L_pinv(3,0), L_pinv(4,0), L_pinv(5,0));
    
    // Debug: show raw velocities before clamping
    ROS_INFO_THROTTLE(0.5, "[IBVS raw v_c] vx=%.4f vy=%.4f vz=%.4f wx=%.4f wy=%.4f wz=%.4f",
              v_c[0], v_c[1], v_c[2], v_c[3], v_c[4], v_c[5]);
    ROS_INFO_THROTTLE(0.5, "[IBVS features] p0=(%.4f,%.4f) pd0=(%.4f,%.4f) e0=(%.4f,%.4f)",
              p_[0].get_x(), p_[0].get_y(), p_d_[0].get_x(), p_d_[0].get_y(), e[0], e[1]);
    ROS_INFO_THROTTLE(2.0, "[IBVS error] e=[%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f]",
              e[0], e[1], e[2], e[3], e[4], e[5], e[6], e[7]);
    
    // Scale velocities proportionally to preserve direction (instead of clamping each independently)
    double lin_scale = 1.0;
    double ang_scale = 1.0;
    
    double lin_norm = std::sqrt(v_c[0]*v_c[0] + v_c[1]*v_c[1] + v_c[2]*v_c[2]);
    double ang_norm = std::sqrt(v_c[3]*v_c[3] + v_c[4]*v_c[4] + v_c[5]*v_c[5]);
    
    if (lin_norm > max_lin_) {
      lin_scale = max_lin_ / lin_norm;
    }
    if (ang_norm > max_ang_) {
      ang_scale = max_ang_ / ang_norm;
    }
    
    double vx = v_c[0] * lin_scale;
    double vy = v_c[1] * lin_scale;
    double vz = v_c[2] * lin_scale;
    double wx = v_c[3] * ang_scale;
    double wy = v_c[4] * ang_scale;
    double wz = v_c[5] * ang_scale;
    
    // Log error
    double error = e.norm();
    double fx_fy = 0.5 * (fx_ + fy_);
    double error_px = error * fx_fy;
    
    // Debug: show current vs desired for first point
    ROS_INFO_THROTTLE(0.5, "[AprilTag IBVS] Z=%.2f err=%.1fpx v=(%.4f,%.4f,%.4f) w=(%.4f,%.4f,%.4f)",
              c_P_[0][2], error_px,
                      vx, vy, vz, wx, wy, wz);
    ROS_DEBUG_THROTTLE(0.5, "[IBVS debug] P0: cur=(%.4f,%.4f) des=(%.4f,%.4f) e=(%.4f,%.4f)",
              p_[0].get_x(), p_[0].get_y(),
              p_d_[0].get_x(), p_d_[0].get_y(),
              e[0], e[1]);
    
    // Check convergence
    if (error_px < convergence_threshold_) {
      ROS_INFO("[AprilTag IBVS] **CONVERGED** Error=%.1f px", error_px);
    }
    
    // Publish twist command
    publishTwist(vx, vy, vz, wx, wy, wz);
    
    // Publish error
    std_msgs::Float64MultiArray error_msg;
    error_msg.data.resize(8);
    for (int i = 0; i < 8; ++i) {
      error_msg.data[i] = e[i];
    }
    error_pub_.publish(error_msg);
  }
  
  /**
   * Publish twist command in camera frame
   */
  void publishTwist(double vx, double vy, double vz, double wx, double wy, double wz) {
    geometry_msgs::TwistStamped twist;
    twist.header.stamp = ros::Time::now();
    twist.header.frame_id = command_frame_;
    
    twist.twist.linear.x = vx;
    twist.twist.linear.y = vy;
    twist.twist.linear.z = vz;
    twist.twist.angular.x = wx;
    twist.twist.angular.y = wy;
    twist.twist.angular.z = wz;
    
    twist_pub_.publish(twist);
  }
  
  /**
   * Publish zero velocity
   */
  void publishZeroTwist() {
    publishTwist(0, 0, 0, 0, 0, 0);
  }
};

int main(int argc, char **argv) {
  ros::init(argc, argv, "ur5e_apriltag_ibvs_node");
  ros::NodeHandle nh("~");
  
  UR5eAprilTagIBVS ibvs(nh);
  
  ROS_INFO("[AprilTag IBVS] Node started. Waiting for AprilTag detections...");
  ros::spin();
  
  return 0;
}
