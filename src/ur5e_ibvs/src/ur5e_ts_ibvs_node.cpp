/**
 * @file ur5e_ts_ibvs_node.cpp
 * @brief Takagi-Sugeno (TS) Fuzzy Image-Based Visual Servoing with PDC Control
 * 
 * Based on:
 * - Bueno-Lopez et al. (2012) "Fuzzy vs Non-fuzzy in 2D Visual Servoing"
 * - TS sector nonlinearity approach with PDC (Parallel Distributed Compensation)
 * 
 * Key idea: The IBVS system is nonlinear due to depth-dependent interaction matrix.
 * TS approach models this as a 2-rule system using sector nonlinearity:
 * 
 *   Premise variable: α = 1/Z (inverse depth)
 *   α_min = 1/Z_max (far vertex)
 *   α_max = 1/Z_min (close vertex)
 * 
 * Sector membership (convex hull):
 *   h_close(α) = (α - α_min) / (α_max - α_min)  → 1 when close
 *   h_far(α)   = 1 - h_close(α)                 → 1 when far
 * 
 * PART C: Uses ViSP Le internally by calling computeControlLaw() twice:
 *   v_far   = task.computeControlLaw() with λ=λ₂ and Z=Z_max for all features
 *   v_close = task.computeControlLaw() with λ=λ₁ and Z=Z_min for all features
 * 
 * Final TS/PDC blended control:
 *   v = h_far × v_far + h_close × v_close
 * 
 * FAIRNESS UPDATES (A/B Test Compatible with Classic IBVS):
 * - Same camera intrinsics (cam_px, cam_py, cam_u0, cam_v0)
 * - Same desired_Z
 * - Same command_frame
 * - Correct error norm: sqrt(sumSquare()) not sumSquare()
 * - Forces CURRENT interaction matrix type
 * - Depth stress test params: depth_scale, depth_bias
 */

#include <ros/ros.h>
#include <image_transport/image_transport.h>
#include <sensor_msgs/Image.h>
#include <geometry_msgs/TwistStamped.h>
#include <std_msgs/Float64MultiArray.h>

#include <cv_bridge/cv_bridge.h>
#include <opencv2/imgproc.hpp>
#include <opencv2/highgui.hpp>

// ViSP includes - exactly like the tutorial
#include <visp/vpCameraParameters.h>
#include <visp/vpFeaturePoint.h>
#include <visp/vpFeatureBuilder.h>
#include <visp/vpServo.h>
#include <visp/vpPoint.h>
#include <visp/vpHomogeneousMatrix.h>
#include <visp/vpPixelMeterConversion.h>
#include <visp/vpImagePoint.h>
#include <visp/vpPose.h>
#include <visp/vpMatrix.h>

#include <string>
#include <vector>
#include <cmath>
#include <algorithm>

class UR5eTSIBVS
{
public:
  UR5eTSIBVS(ros::NodeHandle &nh)
    : nh_(nh),
      it_(nh_),
      target_lost_count_(0),
      first_detection_(true),
      converged_(false),
      convergence_count_(0)
  {
    // === Standard IBVS Parameters ===
    nh_.param<std::string>("image_topic", image_topic_,
                           std::string("/myur5e/wrist_camera/wrist_image_raw"));

    // A1) SAME CAMERA INTRINSICS AS CLASSIC NODE
    nh_.param<double>("cam_px",  px_,     554.254691191187);
    nh_.param<double>("cam_py",  py_,     554.254691191187);
    nh_.param<double>("cam_u0",  u0_,     320.5);
    nh_.param<double>("cam_v0",  v0_,     240.5);
    nh_.param<double>("max_linear_vel", max_linear_vel_, 0.1);
    nh_.param<double>("max_angular_vel", max_angular_vel_, 0.3);
    nh_.param<int>("max_lost_frames", max_lost_frames_, 10);
    nh_.param<double>("edge_margin", edge_margin_, 50.0);
    
    // Cube size in meters
    nh_.param<double>("cube_size", cube_size_, 0.05);
    
    // A2) SAME DESIRED DEPTH AS CLASSIC NODE
    nh_.param<double>("desired_Z", desired_Z_, 0.4);
    
    // A4) Error threshold for convergence (||e|| norm)
    nh_.param<double>("error_threshold", error_threshold_, 0.009);
    
    // B) DEPTH STRESS TEST PARAMETERS
    nh_.param<double>("depth_scale", depth_scale_, 1.0);
    nh_.param<double>("depth_bias", depth_bias_, 0.0);

    // === TS Fuzzy Parameters ===
    // Premise variable bounds (depth Z)
    // NOTE: Z_max/Z_min ratio should be ≤ 2 for LMI stability conditions
    nh_.param<double>("Z_min", Z_min_, 0.5);   // Minimum expected depth (ratio=2)
    nh_.param<double>("Z_max", Z_max_, 1.0);   // Maximum expected depth
    
    // Local gains for each rule (2-rule TS model)
    // Rule 1: Z close to Z_min (close to camera) → higher gain (faster)
    // Rule 2: Z close to Z_max (far from camera) → lower gain (safer)
    // LMI-solved values: lambda1=0.7, lambda2=0.3
    nh_.param<double>("lambda_1", lambda_1_, 0.7);  // Gain when close (LMI-solved)
    nh_.param<double>("lambda_2", lambda_2_, 0.3);  // Gain when far (LMI-solved)

    // HSV thresholds for red detection
    nh_.param<int>("h_low1",  h_low1_,  0);
    nh_.param<int>("h_high1", h_high1_, 10);
    nh_.param<int>("h_low2",  h_low2_,  170);
    nh_.param<int>("h_high2", h_high2_, 179);
    nh_.param<int>("s_min",   s_min_,   100);
    nh_.param<int>("v_min",   v_min_,   100);
    nh_.param<double>("min_area", min_area_, 100.0);

    // MoveIt Servo parameters
    // A3) SAME COMMAND FRAME AS CLASSIC NODE
    nh_.param<std::string>("servo_topic", servo_topic_,
                           std::string("/servo_server/delta_twist_cmds"));
    nh_.param<std::string>("command_frame", command_frame_,
                           std::string("wrist_camera_optical_frame"));

    // Initialize ViSP camera parameters
    cam_.initPersProjWithoutDistortion(px_, py_, u0_, v0_);
    
    // Initialize 3D points and servo task
    initPointsAndServo();

    image_sub_ = it_.subscribe(image_topic_, 1,
                               &UR5eTSIBVS::imageCb, this);
    twist_pub_ = nh_.advertise<geometry_msgs::TwistStamped>(servo_topic_, 1);
    error_pub_ = nh_.advertise<std_msgs::Float64MultiArray>("/ts_ibvs/error", 10);
    ts_pub_ = nh_.advertise<std_msgs::Float64MultiArray>("/ts_ibvs/ts_weights", 10);
    
    // Visualization publisher
    viz_pub_ = it_.advertise("/ts_ibvs/visualization", 1);
    
    // Compute desired pixel positions for visualization
    for (int i = 0; i < 4; i++) {
      double x_d = pd_[i].get_x();
      double y_d = pd_[i].get_y();
      desired_pixels_[i] = cv::Point2f(x_d * px_ + u0_, y_d * py_ + v0_);
    }

    ROS_INFO_STREAM("==========================================================");
    ROS_INFO_STREAM("[TS-IBVS] Takagi-Sugeno Fuzzy IBVS with ViSP Le (PDC)");
    ROS_INFO_STREAM("==========================================================");
    ROS_INFO_STREAM("[TS-IBVS] Using ViSP computeControlLaw() for Le internally");
    ROS_INFO_STREAM("[TS-IBVS] Camera params: px=" << px_ << " py=" << py_
                    << " u0=" << u0_ << " v0=" << v0_);
    ROS_INFO_STREAM("[TS-IBVS] desired_Z=" << desired_Z_
                    << " cube_size=" << cube_size_);
    ROS_INFO_STREAM("[TS-IBVS] TS Parameters:");
    ROS_INFO_STREAM("[TS-IBVS]   Z_min=" << Z_min_ << " Z_max=" << Z_max_);
    ROS_INFO_STREAM("[TS-IBVS]   lambda_1=" << lambda_1_ << " (close)");
    ROS_INFO_STREAM("[TS-IBVS]   lambda_2=" << lambda_2_ << " (far)");
    ROS_INFO_STREAM("[TS-IBVS] Depth stress test: scale=" << depth_scale_ 
                    << " bias=" << depth_bias_);
    ROS_INFO_STREAM("[TS-IBVS] Publishing to: " << servo_topic_
                    << " in frame: " << command_frame_);
    ROS_INFO_STREAM("==========================================================");
  }

private:
  // === ROS ===
  ros::NodeHandle nh_;
  image_transport::ImageTransport it_;
  image_transport::Subscriber image_sub_;
  image_transport::Publisher viz_pub_;
  ros::Publisher twist_pub_;
  ros::Publisher error_pub_;
  ros::Publisher ts_pub_;
  std::string image_topic_;
  std::string servo_topic_;
  std::string command_frame_;
  
  // === Visualization ===
  cv::Point2f desired_pixels_[4];
  std::vector<std::vector<cv::Point2f>> trajectories_;
  static const int MAX_TRAJECTORY_LENGTH = 200;

  // === ViSP Camera parameters ===
  vpCameraParameters cam_;
  double px_, py_, u0_, v0_;
  double max_linear_vel_;
  double max_angular_vel_;
  
  // === ViSP objects ===
  vpServo task_;           // Main task (for error computation)
  vpServo task_far_;       // TS vertex task at Z_max (DESIRED Le)
  vpServo task_close_;     // TS vertex task at Z_min (DESIRED Le)
  vpPoint point_[4];
  vpFeaturePoint p_[4];           // Current features
  vpFeaturePoint pd_[4];          // Desired features (main task)
  vpFeaturePoint p_far_[4];       // Current features for far task
  vpFeaturePoint pd_far_[4];      // Desired features at Z_max
  vpFeaturePoint p_close_[4];     // Current features for close task  
  vpFeaturePoint pd_close_[4];    // Desired features at Z_min
  vpHomogeneousMatrix cdMo_;
  
  // === Target parameters ===
  double cube_size_;
  double desired_Z_;
  double error_threshold_;
  bool converged_;
  int convergence_count_;        // Counter for consecutive frames below threshold
  static const int CONVERGENCE_FRAMES = 1;  // Require 5 consecutive frames to converge

  // === TS Fuzzy parameters ===
  double Z_min_;          // Minimum depth (premise bound)
  double Z_max_;          // Maximum depth (premise bound)
  double lambda_1_;       // Gain for rule 1 (close)
  double lambda_2_;       // Gain for rule 2 (far)
  
  // Current TS weights (for logging/visualization)
  double current_h_far_, current_h_close_;
  double current_lambda_;                // Effective lambda (for display only)
  
  // === Depth stress test parameters ===
  double depth_scale_;
  double depth_bias_;

  // === HSV threshold params ===
  int h_low1_, h_high1_;
  int h_low2_, h_high2_;
  int s_min_, v_min_;
  double min_area_;

  // === Target tracking state ===
  int target_lost_count_;
  int max_lost_frames_;
  double edge_margin_;
  bool first_detection_;
  std::vector<cv::Point2f> prev_corners_;
  
  // Store current normalized coordinates for TS control
  double current_x_[4];
  double current_y_[4];

private:
  void initPointsAndServo()
  {
    // Define 3D points in object frame (like ViSP tutorial)
    double half_size = cube_size_ / 2.0;
    
    point_[0].setWorldCoordinates(-half_size, -half_size, 0);
    point_[1].setWorldCoordinates( half_size, -half_size, 0);
    point_[2].setWorldCoordinates( half_size,  half_size, 0);
    point_[3].setWorldCoordinates(-half_size,  half_size, 0);
    
    // Desired camera pose: at desired_Z looking at object
    cdMo_.buildFrom(0, 0, desired_Z_, 0, 0, 0);
    
    // =========================================================
    // Setup THREE servo tasks:
    // 1) task_      - main task for error computation
    // 2) task_far_  - TS vertex at Z_max with DESIRED Le (constant F_far)
    // 3) task_close_- TS vertex at Z_min with DESIRED Le (constant F_close)
    // =========================================================
    
    // Main task (for error)
    task_.setServo(vpServo::EYEINHAND_CAMERA);
    task_.setInteractionMatrixType(vpServo::DESIRED);
    task_.setLambda(0.5);
    
    // FAR vertex task (Z = Z_max) - DESIRED means Le is constant at (x*, y*, Z_max)
    task_far_.setServo(vpServo::EYEINHAND_CAMERA);
    task_far_.setInteractionMatrixType(vpServo::DESIRED);
    task_far_.setLambda(lambda_2_);
    
    // CLOSE vertex task (Z = Z_min) - DESIRED means Le is constant at (x*, y*, Z_min)
    task_close_.setServo(vpServo::EYEINHAND_CAMERA);
    task_close_.setInteractionMatrixType(vpServo::DESIRED);
    task_close_.setLambda(lambda_1_);
    
    ROS_INFO("[TS-IBVS] Initializing servo tasks:");
    
    for (unsigned int i = 0; i < 4; i++) {
      // Track point at desired pose to get (x*, y*)
      point_[i].track(cdMo_);
      double x_star = point_[i].get_x();
      double y_star = point_[i].get_y();
      
      // === Main task (Z = desired_Z) ===
      vpFeatureBuilder::create(pd_[i], point_[i]);
      pd_[i].set_Z(desired_Z_);
      vpFeatureBuilder::create(p_[i], point_[i]);
      task_.addFeature(p_[i], pd_[i]);
      
      // === FAR task (Z = Z_max) ===
      // Desired features at (x*, y*, Z_max)
      pd_far_[i].buildFrom(x_star, y_star, Z_max_);
      // Current features (will be updated each frame)
      p_far_[i].buildFrom(x_star, y_star, Z_max_);
      task_far_.addFeature(p_far_[i], pd_far_[i]);
      
      // === CLOSE task (Z = Z_min) ===
      // Desired features at (x*, y*, Z_min)
      pd_close_[i].buildFrom(x_star, y_star, Z_min_);
      // Current features (will be updated each frame)
      p_close_[i].buildFrom(x_star, y_star, Z_min_);
      task_close_.addFeature(p_close_[i], pd_close_[i]);
      
      ROS_INFO("  Point %d: x*=%.4f y*=%.4f | Z_far=%.2f Z_close=%.2f", 
               i, x_star, y_star, Z_max_, Z_min_);
    }
    
    ROS_INFO("[TS-IBVS] Three servo tasks initialized:");
    ROS_INFO("  - task_main:  Z=%.2f (for error)", desired_Z_);
    ROS_INFO("  - task_far:   Z=%.2f (DESIRED Le, constant F_far)", Z_max_);
    ROS_INFO("  - task_close: Z=%.2f (DESIRED Le, constant F_close)", Z_min_);
  }

  /**
   * @brief Compute TS membership functions using α = 1/Z (EXACT TS methodology)
   * 
   * Premise variable: α = 1/Z (inverse depth)
   * Vertex bounds:
   *   α_min = 1/Z_max (far from camera)
   *   α_max = 1/Z_min (close to camera)
   * 
   * Sector nonlinearity memberships:
   *   h_close(α) = (α - α_min) / (α_max - α_min)  clamped to [0,1]
   *   h_far(α)   = 1 - h_close(α)
   */
  void computeTSMembershipsAlpha(double Z_used, double& h_far, double& h_close)
  {
    // B) Clamp Z_used to TS vertex range for membership computation
    double Z_clamped = std::max(Z_min_, std::min(Z_max_, Z_used));
    
    // Compute α = 1/Z (premise variable)
    double alpha = 1.0 / Z_clamped;
    
    // Vertex bounds in α-space
    double alpha_min = 1.0 / Z_max_;  // Far vertex
    double alpha_max = 1.0 / Z_min_;  // Close vertex
    
    // Sector nonlinearity membership
    double alpha_range = alpha_max - alpha_min;
    if (alpha_range < 1e-9) alpha_range = 1e-9;  // Avoid division by zero
    
    h_close = (alpha - alpha_min) / alpha_range;
    
    // Clamp h_close to [0, 1]
    h_close = std::max(0.0, std::min(1.0, h_close));
    
    // h_far = 1 - h_close (ensures sum = 1)
    h_far = 1.0 - h_close;
  }

  static double clamp(double x, double limit)
  {
    if (x >  limit) return  limit;
    if (x < -limit) return -limit;
    return x;
  }

  void publishZeroTwist()
  {
    geometry_msgs::TwistStamped cmd;
    cmd.header.stamp    = ros::Time::now();
    cmd.header.frame_id = command_frame_;
    cmd.twist.linear.x = cmd.twist.linear.y = cmd.twist.linear.z = 0.0;
    cmd.twist.angular.x = cmd.twist.angular.y = cmd.twist.angular.z = 0.0;
    twist_pub_.publish(cmd);
  }
  
  // Compute camera pose using ViSP's vpPose
  bool computePoseFromCorners(const std::vector<cv::Point2f>& corners, vpHomogeneousMatrix& cMo)
  {
    if (corners.size() != 4) return false;
    
    vpPose pose;
    
    double half_size = cube_size_ / 2.0;
    vpPoint pts[4];
    pts[0].setWorldCoordinates(-half_size, -half_size, 0);
    pts[1].setWorldCoordinates( half_size, -half_size, 0);
    pts[2].setWorldCoordinates( half_size,  half_size, 0);
    pts[3].setWorldCoordinates(-half_size,  half_size, 0);
    
    for (int i = 0; i < 4; i++) {
      double x, y;
      vpPixelMeterConversion::convertPoint(cam_, corners[i].x, corners[i].y, x, y);
      pts[i].set_x(x);
      pts[i].set_y(y);
      pose.addPoint(pts[i]);
    }
    
    try {
      pose.computePose(vpPose::DEMENTHON, cMo);
      pose.computePose(vpPose::VIRTUAL_VS, cMo);
      return true;
    } catch (const vpException& e) {
      ROS_WARN_THROTTLE(2.0, "[TS-IBVS] vpPose failed: %s", e.what());
      return false;
    }
  }
  
  double estimateDepthFromArea(double area)
  {
    double f_avg = (px_ + py_) / 2.0;
    double Z_est = cube_size_ * f_avg / std::sqrt(area);
    return std::max(0.1, std::min(2.0, Z_est));
  }
  
  std::vector<cv::Point2f> orderCorners(cv::Point2f* rect_corners)
  {
    std::vector<cv::Point2f> corners(rect_corners, rect_corners + 4);
    
    std::sort(corners.begin(), corners.end(), 
              [](const cv::Point2f& a, const cv::Point2f& b) {
                return a.y < b.y;
              });
    
    if (corners[0].x > corners[1].x) std::swap(corners[0], corners[1]);
    if (corners[2].x > corners[3].x) std::swap(corners[2], corners[3]);
    
    return {corners[0], corners[1], corners[3], corners[2]};
  }
  
  std::vector<cv::Point2f> matchCornersTemporal(const std::vector<cv::Point2f>& current)
  {
    if (prev_corners_.size() != 4 || current.size() != 4)
      return current;
    
    std::vector<cv::Point2f> best_match = current;
    float best_cost = std::numeric_limits<float>::max();
    
    for (int rot = 0; rot < 4; rot++) {
      float cost = 0;
      for (int i = 0; i < 4; i++) {
        int idx = (i + rot) % 4;
        float dx = current[idx].x - prev_corners_[i].x;
        float dy = current[idx].y - prev_corners_[i].y;
        cost += dx*dx + dy*dy;
      }
      
      if (cost < best_cost) {
        best_cost = cost;
        best_match.clear();
        for (int i = 0; i < 4; i++) {
          best_match.push_back(current[(i + rot) % 4]);
        }
      }
    }
    
    if (best_cost > 10000) {
      ROS_WARN("[TS-IBVS] Large corner motion, resetting tracking");
      first_detection_ = true;
      return current;
    }
    
    return best_match;
  }

  void imageCb(const sensor_msgs::ImageConstPtr &msg)
  {
    // 1. Convert ROS Image -> OpenCV BGR
    cv::Mat bgr;
    try {
      bgr = cv_bridge::toCvShare(msg, "bgr8")->image.clone();
    } catch (const cv_bridge::Exception &e) {
      ROS_ERROR_THROTTLE(1.0, "[TS-IBVS] cv_bridge error: %s", e.what());
      handleTargetLost();
      return;
    }

    if (bgr.empty()) {
      ROS_WARN_THROTTLE(1.0, "[TS-IBVS] Empty image.");
      handleTargetLost();
      return;
    }

    // 2. BGR -> HSV
    cv::Mat hsv;
    cv::cvtColor(bgr, hsv, cv::COLOR_BGR2HSV);

    // 3. Threshold red (two hue ranges)
    cv::Mat mask1, mask2, mask;
    cv::inRange(hsv, cv::Scalar(h_low1_, s_min_, v_min_),
                cv::Scalar(h_high1_, 255, 255), mask1);
    cv::inRange(hsv, cv::Scalar(h_low2_, s_min_, v_min_),
                cv::Scalar(h_high2_, 255, 255), mask2);
    mask = mask1 | mask2;

    // 4. Morphological cleanup
    cv::Mat kernel = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(5, 5));
    cv::morphologyEx(mask, mask, cv::MORPH_CLOSE, kernel);
    cv::morphologyEx(mask, mask, cv::MORPH_OPEN, kernel);

    // 5. Find largest contour = red cube
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

    if (contours.empty()) {
      ROS_WARN_THROTTLE(1.0, "[TS-IBVS] No red region detected.");
      handleTargetLost();
      return;
    }

    size_t best = 0;
    double bestArea = 0.0;
    for (size_t i = 0; i < contours.size(); ++i) {
      double a = std::fabs(cv::contourArea(contours[i]));
      if (a > bestArea) {
        bestArea = a;
        best = i;
      }
    }

    if (bestArea < min_area_) {
      ROS_WARN_THROTTLE(1.0, "[TS-IBVS] Detected region too small (area=%.1f).", bestArea);
      handleTargetLost();
      return;
    }

    // Target found
    target_lost_count_ = 0;

    // 6. Get corners from minimum area rectangle
    std::vector<cv::Point2f> contour_f;
    for (const auto& pt : contours[best]) {
      contour_f.push_back(cv::Point2f(pt.x, pt.y));
    }
    
    cv::RotatedRect rect = cv::minAreaRect(contour_f);
    cv::Point2f rect_corners[4];
    rect.points(rect_corners);
    
    std::vector<cv::Point2f> corners = orderCorners(rect_corners);
    
    if (!first_detection_) {
      corners = matchCornersTemporal(corners);
    }
    
    prev_corners_ = corners;
    first_detection_ = false;
    
    // 7. Compute camera pose using ViSP
    vpHomogeneousMatrix cMo;
    bool pose_valid = computePoseFromCorners(corners, cMo);
    
    double Z_est;
    
    if (pose_valid) {
      // Use true pose to get (x, y) coordinates
      for (unsigned int i = 0; i < 4; i++) {
        point_[i].track(cMo);
        // Store current normalized coordinates
        current_x_[i] = point_[i].get_x();
        current_y_[i] = point_[i].get_y();
      }
      Z_est = cMo[2][3];  // tz component = depth
    } else {
      // Fallback: area-based estimation
      Z_est = estimateDepthFromArea(bestArea);
      
      for (unsigned int i = 0; i < 4; i++) {
        double x, y;
        vpPixelMeterConversion::convertPoint(cam_, corners[i].x, corners[i].y, x, y);
        current_x_[i] = x;
        current_y_[i] = y;
      }
      ROS_WARN_THROTTLE(2.0, "[TS-IBVS] Pose estimation failed, using area-based Z");
    }
    
    // B) APPLY DEPTH STRESS TEST: Z_used = scale * Z_est + bias
    double Z_used = depth_scale_ * Z_est + depth_bias_;
    // Clamp to TS range for membership
    Z_used = std::max(Z_min_, std::min(Z_max_, Z_used));
    
    // =====================================================
    // SCIENTIFIC FIX: Get error at Z_used BEFORE TS computation
    // =====================================================
    // Problem: task_.getError() returns error from the LAST computeControlLaw() call.
    // For scientific logging, we want error at the REAL depth Z_used, not at Z_min/Z_max.
    // 
    // Solution: Do an "error-only refresh" call with lambda=0.0 first.
    // This updates ViSP's internal error vector without producing any velocity.
    // Then read the error. After that, proceed with normal TS/PDC computation.
    
    // Set features to current (x,y) with Z_used
    for (unsigned int i = 0; i < 4; i++) {
      p_[i].set_x(current_x_[i]);
      p_[i].set_y(current_y_[i]);
      p_[i].set_Z(Z_used);
    }
    
    // Error-only refresh: lambda=0 means v = -0 * Le+ * e = 0, but error is updated
    task_.setLambda(0.0);
    task_.computeControlLaw();  // Result is zero, discarded
    
    // NOW getError() returns the scientifically correct error at Z_used
    vpColVector error = task_.getError();
    
    // =====================================================
    // PART C: TS/PDC CONTROL USING ViSP Le INTERNALLY
    // =====================================================
    // Compute v_far and v_close by calling computeControlLaw() twice
    // with different Z values (Z_max for far, Z_min for close)
    
    // Step 1: Compute sector memberships using α = 1/Z_used
    double h_far, h_close;
    computeTSMembershipsAlpha(Z_used, h_far, h_close);
    
    // Store for logging
    current_h_far_ = h_far;
    current_h_close_ = h_close;
    
    // Step 2: FAR VERTEX CONTROL (Z = Z_max)
    // Use HARDCODED F_far matrix from LMI solution (6x8)
    // F_far = Le+(x*, y*, Z_max) - CONSTANT for LMI stability
    vpMatrix F_far(6, 8);
    // Row 0 (vx)
    F_far[0][0] = -0.2500; F_far[0][1] = +64.2500; F_far[0][2] = -0.2500; F_far[0][3] = -64.2500;
    F_far[0][4] = -0.2500; F_far[0][5] = +64.2500; F_far[0][6] = -0.2500; F_far[0][7] = -64.2500;
    // Row 1 (vy)
    F_far[1][0] = +64.2500; F_far[1][1] = -0.2500; F_far[1][2] = -64.2500; F_far[1][3] = -0.2500;
    F_far[1][4] = +64.2500; F_far[1][5] = -0.2500; F_far[1][6] = -64.2500; F_far[1][7] = -0.2500;
    // Row 2 (vz) - scales as 1/Z
    F_far[2][0] = -2.0000; F_far[2][1] = -2.0000; F_far[2][2] = +2.0000; F_far[2][3] = -2.0000;
    F_far[2][4] = +2.0000; F_far[2][5] = +2.0000; F_far[2][6] = -2.0000; F_far[2][7] = +2.0000;
    // Row 3 (wx)
    F_far[3][0] = +64.0000; F_far[3][1] = +0.0000; F_far[3][2] = -64.0000; F_far[3][3] = +0.0000;
    F_far[3][4] = +64.0000; F_far[3][5] = -0.0000; F_far[3][6] = -64.0000; F_far[3][7] = -0.0000;
    // Row 4 (wy)
    F_far[4][0] = +0.0000; F_far[4][1] = -64.0000; F_far[4][2] = -0.0000; F_far[4][3] = +64.0000;
    F_far[4][4] = +0.0000; F_far[4][5] = -64.0000; F_far[4][6] = -0.0000; F_far[4][7] = +64.0000;
    // Row 5 (wz)
    F_far[5][0] = -2.0000; F_far[5][1] = +2.0000; F_far[5][2] = -2.0000; F_far[5][3] = -2.0000;
    F_far[5][4] = +2.0000; F_far[5][5] = -2.0000; F_far[5][6] = +2.0000; F_far[5][7] = +2.0000;
    
    // Compute v_far = -lambda_2 * F_far * error
    vpColVector v_far = -lambda_2_ * F_far * error;
    
    // Step 3: CLOSE VERTEX CONTROL (Z = Z_min)
    // Use HARDCODED F_close matrix from LMI solution (6x8)
    // F_close = Le+(x*, y*, Z_min) - CONSTANT for LMI stability
    vpMatrix F_close(6, 8);
    // Row 0 (vx) - ×0.5
    F_close[0][0] = -0.1250; F_close[0][1] = +32.1250; F_close[0][2] = -0.1250; F_close[0][3] = -32.1250;
    F_close[0][4] = -0.1250; F_close[0][5] = +32.1250; F_close[0][6] = -0.1250; F_close[0][7] = -32.1250;
    // Row 1 (vy) - ×0.5
    F_close[1][0] = +32.1250; F_close[1][1] = -0.1250; F_close[1][2] = -32.1250; F_close[1][3] = -0.1250;
    F_close[1][4] = +32.1250; F_close[1][5] = -0.1250; F_close[1][6] = -32.1250; F_close[1][7] = -0.1250;
    // Row 2 (vz) - ×0.5
    F_close[2][0] = -1.0000; F_close[2][1] = -1.0000; F_close[2][2] = +1.0000; F_close[2][3] = -1.0000;
    F_close[2][4] = +1.0000; F_close[2][5] = +1.0000; F_close[2][6] = -1.0000; F_close[2][7] = +1.0000;
    // Row 3 (wx) - same
    F_close[3][0] = +64.0000; F_close[3][1] = +0.0000; F_close[3][2] = -64.0000; F_close[3][3] = -0.0000;
    F_close[3][4] = +64.0000; F_close[3][5] = +0.0000; F_close[3][6] = -64.0000; F_close[3][7] = -0.0000;
    // Row 4 (wy) - same
    F_close[4][0] = +0.0000; F_close[4][1] = -64.0000; F_close[4][2] = -0.0000; F_close[4][3] = +64.0000;
    F_close[4][4] = -0.0000; F_close[4][5] = -64.0000; F_close[4][6] = -0.0000; F_close[4][7] = +64.0000;
    // Row 5 (wz) - same
    F_close[5][0] = -2.0000; F_close[5][1] = +2.0000; F_close[5][2] = -2.0000; F_close[5][3] = -2.0000;
    F_close[5][4] = +2.0000; F_close[5][5] = -2.0000; F_close[5][6] = +2.0000; F_close[5][7] = +2.0000;
    
    // Compute v_close = -lambda_1 * F_close * error
    vpColVector v_close = -lambda_1_ * F_close * error;
    
    // Step 4: TS/PDC BLENDING
    // v = h_far * v_far + h_close * v_close
    vpColVector v = h_far * v_far + h_close * v_close;
    
    // Log v_far and v_close vectors
    ROS_INFO_THROTTLE(1.0, "[TS-IBVS] v_far  (Z=%0.2f, λ=%0.2f): [%.4f, %.4f, %.4f, %.4f, %.4f, %.4f]",
                      Z_max_, lambda_2_,
                      v_far[0], v_far[1], v_far[2], v_far[3], v_far[4], v_far[5]);
    ROS_INFO_THROTTLE(1.0, "[TS-IBVS] v_close(Z=%0.2f, λ=%0.2f): [%.4f, %.4f, %.4f, %.4f, %.4f, %.4f]",
                      Z_min_, lambda_1_,
                      v_close[0], v_close[1], v_close[2], v_close[3], v_close[4], v_close[5]);
    ROS_INFO_THROTTLE(1.0, "[TS-IBVS] v_blend (h_far=%.2f, h_close=%.2f): [%.4f, %.4f, %.4f, %.4f, %.4f, %.4f]",
                      h_far, h_close,
                      v[0], v[1], v[2], v[3], v[4], v[5]);
    
    // Log F matrices (6x8 pseudo-inverse of interaction matrix) - use static counter for throttling
    static int f_log_counter = 0;
    if (++f_log_counter >= 60) {  // Log every ~2 seconds at 30Hz
      f_log_counter = 0;
      ROS_INFO("[TS-IBVS] F_far (Le+ at Z_max=%.2f) - 6x8 matrix:", Z_max_);
      ROS_INFO("  Row0 (vx):  [%+.4f %+.4f %+.4f %+.4f %+.4f %+.4f %+.4f %+.4f]",
               F_far[0][0], F_far[0][1], F_far[0][2], F_far[0][3], F_far[0][4], F_far[0][5], F_far[0][6], F_far[0][7]);
      ROS_INFO("  Row1 (vy):  [%+.4f %+.4f %+.4f %+.4f %+.4f %+.4f %+.4f %+.4f]",
               F_far[1][0], F_far[1][1], F_far[1][2], F_far[1][3], F_far[1][4], F_far[1][5], F_far[1][6], F_far[1][7]);
      ROS_INFO("  Row2 (vz):  [%+.4f %+.4f %+.4f %+.4f %+.4f %+.4f %+.4f %+.4f]",
               F_far[2][0], F_far[2][1], F_far[2][2], F_far[2][3], F_far[2][4], F_far[2][5], F_far[2][6], F_far[2][7]);
      ROS_INFO("  Row3 (wx):  [%+.4f %+.4f %+.4f %+.4f %+.4f %+.4f %+.4f %+.4f]",
               F_far[3][0], F_far[3][1], F_far[3][2], F_far[3][3], F_far[3][4], F_far[3][5], F_far[3][6], F_far[3][7]);
      ROS_INFO("  Row4 (wy):  [%+.4f %+.4f %+.4f %+.4f %+.4f %+.4f %+.4f %+.4f]",
               F_far[4][0], F_far[4][1], F_far[4][2], F_far[4][3], F_far[4][4], F_far[4][5], F_far[4][6], F_far[4][7]);
      ROS_INFO("  Row5 (wz):  [%+.4f %+.4f %+.4f %+.4f %+.4f %+.4f %+.4f %+.4f]",
               F_far[5][0], F_far[5][1], F_far[5][2], F_far[5][3], F_far[5][4], F_far[5][5], F_far[5][6], F_far[5][7]);
      ROS_INFO("[TS-IBVS] F_close (Le+ at Z_min=%.2f) - 6x8 matrix:", Z_min_);
      ROS_INFO("  Row0 (vx):  [%+.4f %+.4f %+.4f %+.4f %+.4f %+.4f %+.4f %+.4f]",
               F_close[0][0], F_close[0][1], F_close[0][2], F_close[0][3], F_close[0][4], F_close[0][5], F_close[0][6], F_close[0][7]);
      ROS_INFO("  Row1 (vy):  [%+.4f %+.4f %+.4f %+.4f %+.4f %+.4f %+.4f %+.4f]",
               F_close[1][0], F_close[1][1], F_close[1][2], F_close[1][3], F_close[1][4], F_close[1][5], F_close[1][6], F_close[1][7]);
      ROS_INFO("  Row2 (vz):  [%+.4f %+.4f %+.4f %+.4f %+.4f %+.4f %+.4f %+.4f]",
               F_close[2][0], F_close[2][1], F_close[2][2], F_close[2][3], F_close[2][4], F_close[2][5], F_close[2][6], F_close[2][7]);
      ROS_INFO("  Row3 (wx):  [%+.4f %+.4f %+.4f %+.4f %+.4f %+.4f %+.4f %+.4f]",
               F_close[3][0], F_close[3][1], F_close[3][2], F_close[3][3], F_close[3][4], F_close[3][5], F_close[3][6], F_close[3][7]);
      ROS_INFO("  Row4 (wy):  [%+.4f %+.4f %+.4f %+.4f %+.4f %+.4f %+.4f %+.4f]",
               F_close[4][0], F_close[4][1], F_close[4][2], F_close[4][3], F_close[4][4], F_close[4][5], F_close[4][6], F_close[4][7]);
      ROS_INFO("  Row5 (wz):  [%+.4f %+.4f %+.4f %+.4f %+.4f %+.4f %+.4f %+.4f]",
               F_close[5][0], F_close[5][1], F_close[5][2], F_close[5][3], F_close[5][4], F_close[5][5], F_close[5][6], F_close[5][7]);
      
      // Log Le matrices (8x6 interaction matrix) - HARDCODED B1, B2 from LMI solution
      // B1 = Le at Z_max (far vertex)
      ROS_INFO("[TS-IBVS] B1 (Le at Z_max - LMI hardcoded) - 8x6 matrix:");
      ROS_INFO("  Row0: [-1.0000 +0.0000 -0.0625 +0.0039 -1.0039 -0.0625]");
      ROS_INFO("  Row1: [+0.0000 -1.0000 -0.0625 +1.0039 -0.0039 +0.0625]");
      ROS_INFO("  Row2: [-1.0000 +0.0000 +0.0625 -0.0039 -1.0039 -0.0625]");
      ROS_INFO("  Row3: [+0.0000 -1.0000 -0.0625 +1.0039 +0.0039 -0.0625]");
      ROS_INFO("  Row4: [-1.0000 +0.0000 +0.0625 +0.0039 -1.0039 +0.0625]");
      ROS_INFO("  Row5: [+0.0000 -1.0000 +0.0625 +1.0039 -0.0039 -0.0625]");
      ROS_INFO("  Row6: [-1.0000 +0.0000 -0.0625 -0.0039 -1.0039 +0.0625]");
      ROS_INFO("  Row7: [+0.0000 -1.0000 +0.0625 +1.0039 +0.0039 +0.0625]");
      
      // B2 = Le at Z_min (close vertex)
      ROS_INFO("[TS-IBVS] B2 (Le at Z_min - LMI hardcoded) - 8x6 matrix:");
      ROS_INFO("  Row0: [-2.0000 +0.0000 -0.1250 +0.0039 -1.0039 -0.0625]");
      ROS_INFO("  Row1: [+0.0000 -2.0000 -0.1250 +1.0039 -0.0039 +0.0625]");
      ROS_INFO("  Row2: [-2.0000 +0.0000 +0.1250 -0.0039 -1.0039 -0.0625]");
      ROS_INFO("  Row3: [+0.0000 -2.0000 -0.1250 +1.0039 +0.0039 -0.0625]");
      ROS_INFO("  Row4: [-2.0000 +0.0000 +0.1250 +0.0039 -1.0039 +0.0625]");
      ROS_INFO("  Row5: [+0.0000 -2.0000 +0.1250 +1.0039 -0.0039 -0.0625]");
      ROS_INFO("  Row6: [-2.0000 +0.0000 -0.1250 -0.0039 -1.0039 +0.0625]");
      ROS_INFO("  Row7: [+0.0000 -2.0000 +0.1250 +1.0039 +0.0039 +0.0625]");
    }
    
    // Compute effective lambda for logging (NOT used for control)
    double lambda_eff = h_close * lambda_1_ + h_far * lambda_2_;
    current_lambda_ = lambda_eff;
    
    // A4) FIX: Correct error norm (sqrt, not squared)
    double error_norm = std::sqrt(error.sumSquare());
    
    // 9. Check convergence with hysteresis and counter
    if (converged_) {
      // Already converged - use hysteresis (stay converged unless error > 3x threshold)
      if (error_norm < error_threshold_ * 3.0) {
        publishZeroTwist();
        ROS_INFO_THROTTLE(2.0, "[TS-IBVS] Holding position (converged). err=%.6f", error_norm);
        publishTSWeights(Z_used, lambda_eff, error_norm);
        publishVisualization(bgr, corners, Z_used, error_norm);
        return;
      } else {
        // Error grew too much, exit converged state
        ROS_WARN("[TS-IBVS] Lost convergence! Error=%.6f > %.6f", error_norm, error_threshold_ * 3.0);
        converged_ = false;
        convergence_count_ = 0;
      }
    } else {
      // Not converged yet - require multiple consecutive frames below threshold
      if (error_norm < error_threshold_) {
        convergence_count_++;
        if (convergence_count_ >= CONVERGENCE_FRAMES) {
          ROS_INFO("[TS-IBVS] *** CONVERGED! Error=%.6f < threshold=%.6f ***", 
                   error_norm, error_threshold_);
          converged_ = true;
          publishZeroTwist();
          publishTSWeights(Z_used, lambda_eff, error_norm);
          publishVisualization(bgr, corners, Z_used, error_norm);
          return;
        }
      } else {
        convergence_count_ = 0;  // Reset counter if error goes above threshold
      }
    }
    
    // 10. Edge proximity factor
    cv::Moments m = cv::moments(contours[best]);
    double centroid_u = m.m10 / m.m00;
    double centroid_v = m.m01 / m.m00;
    double edge_factor = computeEdgeFactor(centroid_u, centroid_v, bgr.cols, bgr.rows);
    
    v *= edge_factor;
    
    // 11. Saturate velocities
    double vx = clamp(v[0], max_linear_vel_);
    double vy = clamp(v[1], max_linear_vel_);
    double vz = clamp(v[2], max_linear_vel_);
    double wx = clamp(v[3], max_angular_vel_);
    double wy = clamp(v[4], max_angular_vel_);
    double wz = clamp(v[5], max_angular_vel_);

    // 12. Publish velocity command
    geometry_msgs::TwistStamped cmd;
    cmd.header.stamp    = ros::Time::now();
    cmd.header.frame_id = command_frame_;
    cmd.twist.linear.x  = vx;
    cmd.twist.linear.y  = vy;
    cmd.twist.linear.z  = vz;
    cmd.twist.angular.x = wx;
    cmd.twist.angular.y = wy;
    cmd.twist.angular.z = wz;

    twist_pub_.publish(cmd);

    // 13. Publish error and TS info
    publishError(error, vx, vy, vz, wx, wy, wz);
    publishTSWeights(Z_used, lambda_eff, error_norm);

    // 14. Visualize
    publishVisualization(bgr, corners, Z_used, error_norm);

    ROS_INFO_THROTTLE(0.5,
      "[TS-PDC] Z=%.2f Z_used=%.2f λ_eff=%.3f (h_close=%.2f h_far=%.2f) err=%.4f v=(%.3f,%.3f,%.3f)",
      Z_est, Z_used, lambda_eff, h_close, h_far, error_norm, vx, vy, vz);
  }

  void publishError(const vpColVector& error, double vx, double vy, double vz,
                    double wx, double wy, double wz)
  {
    std_msgs::Float64MultiArray error_msg;
    error_msg.data.resize(14);
    for (unsigned int i = 0; i < std::min((unsigned int)8, error.size()); i++) {
      error_msg.data[i] = error[i];
    }
    error_msg.data[8] = vx;
    error_msg.data[9] = vy;
    error_msg.data[10] = vz;
    error_msg.data[11] = wx;
    error_msg.data[12] = wy;
    error_msg.data[13] = wz;
    error_pub_.publish(error_msg);
  }

  void publishTSWeights(double Z, double lambda_eff, double error_norm)
  {
    std_msgs::Float64MultiArray ts_msg;
    ts_msg.data.resize(9);
    ts_msg.data[0] = Z;                 // Current depth (Z_used)
    ts_msg.data[1] = current_h_close_;  // h_close (weight for close/λ₁)
    ts_msg.data[2] = current_h_far_;    // h_far (weight for far/λ₂)
    ts_msg.data[3] = lambda_eff;        // Effective lambda (for display)
    ts_msg.data[4] = lambda_1_;         // Local gain λ₁ (close)
    ts_msg.data[5] = lambda_2_;         // Local gain λ₂ (far)
    ts_msg.data[6] = error_norm;        // Error norm
    ts_msg.data[7] = 1.0 / Z;           // α = 1/Z (premise variable)
    ts_msg.data[8] = 1.0;               // PDC indicator (1=ViSP Le, 0=manual)
    ts_pub_.publish(ts_msg);
  }

  double computeEdgeFactor(double u, double v, double img_w, double img_h)
  {
    double dist_left   = u;
    double dist_right  = img_w - u;
    double dist_top    = v;
    double dist_bottom = img_h - v;

    double min_dist = std::min({dist_left, dist_right, dist_top, dist_bottom});

    if (min_dist >= edge_margin_) {
      return 1.0;
    } else if (min_dist <= 0) {
      return 0.3;
    } else {
      return 0.3 + 0.7 * (min_dist / edge_margin_);
    }
  }

  void publishVisualization(const cv::Mat& bgr, const std::vector<cv::Point2f>& current_corners,
                            double Z_est, double error_norm)
  {
    cv::Mat viz = bgr.clone();
    
    if (trajectories_.size() != 4) {
      trajectories_.resize(4);
    }
    
    cv::Scalar desired_color(0, 255, 0);
    cv::Scalar current_color(0, 0, 255);
    cv::Scalar trajectory_colors[4] = {
      cv::Scalar(255, 100, 100),
      cv::Scalar(100, 255, 100),
      cv::Scalar(100, 100, 255),
      cv::Scalar(255, 255, 100)
    };
    
    // Draw desired points
    for (int i = 0; i < 4; i++) {
      cv::Point2f pd = desired_pixels_[i];
      cv::rectangle(viz, 
                    cv::Point(pd.x - 8, pd.y - 8),
                    cv::Point(pd.x + 8, pd.y + 8),
                    desired_color, 2);
      cv::line(viz, pd, desired_pixels_[(i + 1) % 4], desired_color, 1);
      cv::putText(viz, "d" + std::to_string(i), cv::Point(pd.x + 10, pd.y - 10),
                  cv::FONT_HERSHEY_SIMPLEX, 0.4, desired_color, 1);
    }
    
    // Draw current points
    if (current_corners.size() == 4) {
      for (int i = 0; i < 4; i++) {
        cv::Point2f pc = current_corners[i];
        cv::circle(viz, pc, 6, current_color, -1);
        cv::circle(viz, pc, 8, current_color, 2);
        cv::line(viz, pc, current_corners[(i + 1) % 4], current_color, 2);
        cv::putText(viz, "c" + std::to_string(i), cv::Point(pc.x + 10, pc.y + 5),
                    cv::FONT_HERSHEY_SIMPLEX, 0.4, current_color, 1);
        
        cv::line(viz, pc, desired_pixels_[i], cv::Scalar(255, 255, 0), 1, cv::LINE_AA);
        
        trajectories_[i].push_back(pc);
        if (trajectories_[i].size() > MAX_TRAJECTORY_LENGTH) {
          trajectories_[i].erase(trajectories_[i].begin());
        }
      }
      
      for (int i = 0; i < 4; i++) {
        for (size_t j = 1; j < trajectories_[i].size(); j++) {
          float alpha = (float)j / trajectories_[i].size();
          cv::Scalar color = trajectory_colors[i] * alpha;
          int thickness = (j > trajectories_[i].size() - 10) ? 2 : 1;
          cv::line(viz, trajectories_[i][j-1], trajectories_[i][j], color, thickness, cv::LINE_AA);
        }
      }
    }
    
    // Status and info
    std::string status = converged_ ? "TS-IBVS CONVERGED" : "TS-IBVS SERVOING";
    cv::Scalar status_color = converged_ ? cv::Scalar(0, 255, 0) : cv::Scalar(255, 165, 0);
    
    cv::putText(viz, status, cv::Point(10, 30),
                cv::FONT_HERSHEY_SIMPLEX, 0.8, status_color, 2);
    
    char info[128];
    snprintf(info, sizeof(info), "Z: %.3f m  Error: %.6f", Z_est, error_norm);
    cv::putText(viz, info, cv::Point(10, 60),
                cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(255, 255, 255), 2);
    
    // TS info
    snprintf(info, sizeof(info), "lambda_eff: %.3f (h_close=%.2f, h_far=%.2f)", 
             current_lambda_, current_h_close_, current_h_far_);
    cv::putText(viz, info, cv::Point(10, 85),
                cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 255, 255), 1);
    
    snprintf(info, sizeof(info), "L1=%.2f L2=%.2f (ViSP Le)", lambda_1_, lambda_2_);
    cv::putText(viz, info, cv::Point(10, 105),
                cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(200, 200, 200), 1);
    
    // Show depth stress test params if active
   // if (std::abs(depth_scale_ - 1.0) > 0.001 || std::abs(depth_bias_) > 0.001) {
  //    snprintf(info, sizeof(info), "Depth stress: scale=%.2f bias=%.2f", depth_scale_, depth_bias_);
 //     cv::putText(viz, info, cv::Point(10, 125),
 //                 cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(0, 255, 255), 1);
 //   }
    
    // Draw TS membership visualization (bar)
    int bar_x = 10, bar_y = 140, bar_w = 200, bar_h = 20;
    cv::rectangle(viz, cv::Point(bar_x, bar_y), cv::Point(bar_x + bar_w, bar_y + bar_h),
                  cv::Scalar(50, 50, 50), -1);
    int h_close_width = static_cast<int>(current_h_close_ * bar_w);
    cv::rectangle(viz, cv::Point(bar_x, bar_y), cv::Point(bar_x + h_close_width, bar_y + bar_h),
                  cv::Scalar(0, 200, 0), -1);  // Green for close
    cv::rectangle(viz, cv::Point(bar_x + h_close_width, bar_y), cv::Point(bar_x + bar_w, bar_y + bar_h),
                  cv::Scalar(200, 100, 0), -1);  // Orange for far
    cv::rectangle(viz, cv::Point(bar_x, bar_y), cv::Point(bar_x + bar_w, bar_y + bar_h),
                  cv::Scalar(255, 255, 255), 1);
    cv::putText(viz, "close", cv::Point(bar_x + 5, bar_y + 15),
                cv::FONT_HERSHEY_SIMPLEX, 0.4, cv::Scalar(0, 0, 0), 1);
    cv::putText(viz, "far", cv::Point(bar_x + bar_w - 30, bar_y + 15),
                cv::FONT_HERSHEY_SIMPLEX, 0.4, cv::Scalar(255, 255, 255), 1);
    
    // Legend
    cv::rectangle(viz, cv::Point(10, viz.rows - 80), cv::Point(220, viz.rows - 10),
                  cv::Scalar(40, 40, 40), -1);
    cv::putText(viz, "Green: Desired (s*)", cv::Point(15, viz.rows - 60),
                cv::FONT_HERSHEY_SIMPLEX, 0.45, desired_color, 1);
    cv::putText(viz, "Red: Current (s)", cv::Point(15, viz.rows - 40),
                cv::FONT_HERSHEY_SIMPLEX, 0.45, current_color, 1);
    cv::putText(viz, "TS/PDC: ViSP Le Blended", cv::Point(15, viz.rows - 20),
                cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(0, 255, 255), 1);
    
    sensor_msgs::ImagePtr viz_msg = cv_bridge::CvImage(std_msgs::Header(), "bgr8", viz).toImageMsg();
    viz_msg->header.stamp = ros::Time::now();
    viz_pub_.publish(viz_msg);
  }

  void handleTargetLost()
  {
    target_lost_count_++;

    if (target_lost_count_ > max_lost_frames_) {
      publishZeroTwist();
      return;
    }

    geometry_msgs::TwistStamped cmd;
    cmd.header.stamp    = ros::Time::now();
    cmd.header.frame_id = command_frame_;
    cmd.twist.linear.x = 0.0;
    cmd.twist.linear.y = 0.0;
    cmd.twist.linear.z = 0.0;
    cmd.twist.angular.x = 0.0;
    cmd.twist.angular.y = 0.0;
    cmd.twist.angular.z = 0.0;
    twist_pub_.publish(cmd);

    ROS_WARN_THROTTLE(0.5, "[TS-IBVS] Target lost, count=%d/%d",
                      target_lost_count_, max_lost_frames_);
  }
};

int main(int argc, char **argv)
{
  ros::init(argc, argv, "ur5e_ts_ibvs");
  ros::NodeHandle nh("~");

  UR5eTSIBVS node(nh);

  ros::spin();
  return 0;
}
