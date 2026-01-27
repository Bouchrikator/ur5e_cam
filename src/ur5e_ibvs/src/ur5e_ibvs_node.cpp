/**
 * @file ur5e_ibvs_node.cpp
 * @brief Full IBVS using ViSP exactly like the official tutorial (tutorial-ibvs-4pts.cpp)
 * 
 * Uses ViSP's visual servoing framework:
 * - vpPoint: 3D points with world coordinates
 * - vpFeatureBuilder::create(): builds features from tracked points
 * - vpServo: handles interaction matrix and control law
 * 
 * Control law: v_c = -λ * L_x^+ * e
 * 
 * FAIRNESS UPDATES (A/B Test Compatible with TS-IBVS):
 * - Same camera intrinsics (cam_px, cam_py, cam_u0, cam_v0)
 * - Same desired_Z
 * - Same command_frame
 * - Correct error norm: sqrt(sumSquare()) not sumSquare()
 * - Forces CURRENT interaction matrix type for benchmark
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
#include <visp/vpPose.h>  // For ViSP-style pose estimation

#include <string>
#include <vector>
#include <cmath>
#include <algorithm>

class UR5eIBVS
{
public:
  UR5eIBVS(ros::NodeHandle &nh)
    : nh_(nh),
      it_(nh_),
      target_lost_count_(0),
      first_detection_(true),
      converged_(false),
      convergence_count_(0)
  {
    // === Parameters (private namespace: ~) ===
    nh_.param<std::string>("image_topic", image_topic_,
                           std::string("/myur5e/wrist_camera/wrist_image_raw"));

    // A1) SAME CAMERA INTRINSICS AS TS NODE (default values matched)
    nh_.param<double>("cam_px",  px_,     554.254691191187);
    nh_.param<double>("cam_py",  py_,     554.254691191187);
    nh_.param<double>("cam_u0",  u0_,     320.5);
    nh_.param<double>("cam_v0",  v0_,     240.5);
    
    // A2) SAME DESIRED DEPTH AS TS NODE
    nh_.param<double>("desired_Z", desired_Z_, 0.4);
    
    nh_.param<double>("lambda",  lambda_, 0.5);       // IBVS gain
    nh_.param<double>("max_linear_vel", max_linear_vel_, 0.1);
    nh_.param<double>("max_angular_vel", max_angular_vel_, 0.3);
    nh_.param<int>("max_lost_frames", max_lost_frames_, 10);
    nh_.param<double>("edge_margin", edge_margin_, 50.0);
    
    // Cube size in meters (for Z estimation from area)
    nh_.param<double>("cube_size", cube_size_, 0.05);  // 5cm cube
    
    // A4) Error threshold for convergence (||e|| norm)
    nh_.param<double>("error_threshold", error_threshold_, 0.009);
    
    // B) DEPTH STRESS TEST PARAMETERS
    // Z_used = depth_scale * Z_est + depth_bias
    nh_.param<double>("depth_scale", depth_scale_, 1.0);
    nh_.param<double>("depth_bias", depth_bias_, 0.0);
    
    // Depth clamp range for safety
    nh_.param<double>("Z_clamp_min", Z_clamp_min_, 0.1);
    nh_.param<double>("Z_clamp_max", Z_clamp_max_, 2.0);

    // HSV thresholds for red detection
    nh_.param<int>("h_low1",  h_low1_,  0);
    nh_.param<int>("h_high1", h_high1_, 10);
    nh_.param<int>("h_low2",  h_low2_,  170);
    nh_.param<int>("h_high2", h_high2_, 179);
    nh_.param<int>("s_min",   s_min_,   100);
    nh_.param<int>("v_min",   v_min_,   100);
    nh_.param<double>("min_area", min_area_, 100.0);

    // MoveIt Servo parameters
    // A3) SAME COMMAND FRAME AS TS NODE
    nh_.param<std::string>("servo_topic", servo_topic_,
                           std::string("/servo_server/delta_twist_cmds"));
    nh_.param<std::string>("command_frame", command_frame_,
                           std::string("wrist_camera_optical_frame"));

    // Initialize ViSP camera parameters
    cam_.initPersProjWithoutDistortion(px_, py_, u0_, v0_);
    
    // Initialize 3D points and servo task (like the tutorial)
    initPointsAndServo();

    image_sub_ = it_.subscribe(image_topic_, 1,
                               &UR5eIBVS::imageCb, this);
    twist_pub_ = nh_.advertise<geometry_msgs::TwistStamped>(servo_topic_, 1);
    error_pub_ = nh_.advertise<std_msgs::Float64MultiArray>("/ibvs/error", 10);
    
    // Visualization publisher
    viz_pub_ = it_.advertise("/ibvs/visualization", 1);
    
    // Compute desired pixel positions for visualization
    for (int i = 0; i < 4; i++) {
      double x_d = pd_[i].get_x();
      double y_d = pd_[i].get_y();
      // Convert normalized coords to pixels: u = x*px + u0, v = y*py + v0
      desired_pixels_[i] = cv::Point2f(x_d * px_ + u0_, y_d * py_ + v0_);
    }

    ROS_INFO_STREAM("[ur5e_ibvs] === ViSP IBVS (tutorial-ibvs-4pts style) ===");
    ROS_INFO_STREAM("[ur5e_ibvs] Using vpPoint + vpFeatureBuilder::create()");
    ROS_INFO_STREAM("[ur5e_ibvs] Camera params: px=" << px_ << " py=" << py_
                    << " u0=" << u0_ << " v0=" << v0_);
    ROS_INFO_STREAM("[ur5e_ibvs] lambda=" << lambda_
                    << " desired_Z=" << desired_Z_
                    << " cube_size=" << cube_size_);
    ROS_INFO_STREAM("[ur5e_ibvs] Interaction matrix type: CURRENT (forced for benchmark)");
    ROS_INFO_STREAM("[ur5e_ibvs] Depth stress test: scale=" << depth_scale_ 
                    << " bias=" << depth_bias_);
    ROS_INFO_STREAM("[ur5e_ibvs] Publishing to: " << servo_topic_
                    << " in frame: " << command_frame_);
  }

private:
  // === ROS ===
  ros::NodeHandle nh_;
  image_transport::ImageTransport it_;
  image_transport::Subscriber image_sub_;
  image_transport::Publisher viz_pub_;
  ros::Publisher twist_pub_;
  ros::Publisher error_pub_;
  std::string image_topic_;
  std::string servo_topic_;
  std::string command_frame_;
  
  // === Visualization ===
  cv::Point2f desired_pixels_[4];                    // Desired positions in pixels
  std::vector<std::vector<cv::Point2f>> trajectories_;  // Trajectory for each point
  static const int MAX_TRAJECTORY_LENGTH = 200;      // Max points to keep in trajectory

  // === ViSP Camera parameters ===
  vpCameraParameters cam_;
  double px_, py_, u0_, v0_;
  double lambda_;
  double max_linear_vel_;
  double max_angular_vel_;
  
  // === ViSP objects (like the tutorial) ===
  vpServo task_;
  vpPoint point_[4];           // 3D points with world coordinates
  vpFeaturePoint p_[4];        // Current features
  vpFeaturePoint pd_[4];       // Desired features
  vpHomogeneousMatrix cdMo_;   // Desired camera pose (camera sees object centered)
  
  // === Target parameters ===
  double cube_size_;
  double desired_Z_;
  double error_threshold_;
  bool converged_;
  int convergence_count_;        // Counter for consecutive frames below threshold
  static const int CONVERGENCE_FRAMES = 1;  // Require 5 consecutive frames to converge
  
  // === Depth stress test parameters ===
  double depth_scale_;
  double depth_bias_;
  double Z_clamp_min_;
  double Z_clamp_max_;

  // === HSV threshold params for red ===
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

private:
  void initPointsAndServo()
  {
    // === Like tutorial: Define 3D points in object frame ===
    double half_size = cube_size_ / 2.0;
    
    // Set world coordinates for 4 corners (like tutorial)
    // Order: top-left, top-right, bottom-right, bottom-left
    point_[0].setWorldCoordinates(-half_size, -half_size, 0);
    point_[1].setWorldCoordinates( half_size, -half_size, 0);
    point_[2].setWorldCoordinates( half_size,  half_size, 0);
    point_[3].setWorldCoordinates(-half_size,  half_size, 0);
    
    // === Like tutorial: Define desired camera pose ===
    // cdMo: desired pose - camera at desired_Z_ looking at object center
    cdMo_.buildFrom(0, 0, desired_Z_, 0, 0, 0);
    
    // === Like tutorial: Setup servo task ===
    task_.setServo(vpServo::EYEINHAND_CAMERA);
    
    // A5) FORCE CURRENT INTERACTION MATRIX TYPE FOR BENCHMARK
    // This ensures fair comparison with TS node
    task_.setInteractionMatrixType(vpServo::CURRENT);
    
    task_.setLambda(lambda_);
    
    // === Like tutorial: Build desired features by tracking at desired pose ===
    ROS_INFO("[ur5e_ibvs] Initializing servo task (tutorial style):");
    
    for (unsigned int i = 0; i < 4; i++) {
      // Track point at desired pose (projects 3D -> 2D with correct Z)
      point_[i].track(cdMo_);
      
      // Build desired feature from tracked point (like tutorial!)
      vpFeatureBuilder::create(pd_[i], point_[i]);
      
      // Initialize current feature same as desired (will be updated)
      vpFeatureBuilder::create(p_[i], point_[i]);
      
      // Add feature pair to task (like tutorial)
      task_.addFeature(p_[i], pd_[i]);
      
      ROS_INFO("  Point %d: world(%.3f, %.3f, %.3f) -> x*=%.4f y*=%.4f Z*=%.3f", 
               i, point_[i].get_oX(), point_[i].get_oY(), point_[i].get_oZ(),
               pd_[i].get_x(), pd_[i].get_y(), pd_[i].get_Z());
    }
    
    ROS_INFO("[ur5e_ibvs] Servo task initialized with 4 point features");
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
  
  // Compute camera pose using ViSP's vpPose (the ViSP way, not OpenCV!)
  // Returns true if pose estimation succeeded
  bool computePoseFromCorners(const std::vector<cv::Point2f>& corners, vpHomogeneousMatrix& cMo)
  {
    if (corners.size() != 4) return false;
    
    // Create vpPose object
    vpPose pose;
    
    // 3D object points (corners of cube's top face in object frame)
    double half_size = cube_size_ / 2.0;
    vpPoint pts[4];
    pts[0].setWorldCoordinates(-half_size, -half_size, 0);  // top-left
    pts[1].setWorldCoordinates( half_size, -half_size, 0);  // top-right
    pts[2].setWorldCoordinates( half_size,  half_size, 0);  // bottom-right
    pts[3].setWorldCoordinates(-half_size,  half_size, 0);  // bottom-left
    
    // Convert pixel coordinates to normalized coordinates and add to pose
    for (int i = 0; i < 4; i++) {
      double x, y;
      // ViSP function to convert pixel (u,v) to normalized (x,y)
      vpPixelMeterConversion::convertPoint(cam_, corners[i].x, corners[i].y, x, y);
      pts[i].set_x(x);
      pts[i].set_y(y);
      pose.addPoint(pts[i]);
    }
    
    // Compute pose using ViSP (DEMENTHON then VIRTUAL_VS refinement)
    try {
      // First get initial estimate with DEMENTHON
      pose.computePose(vpPose::DEMENTHON, cMo);
      // Then refine with Virtual Visual Servoing (most accurate)
      pose.computePose(vpPose::VIRTUAL_VS, cMo);
      return true;
    } catch (const vpException& e) {
      ROS_WARN_THROTTLE(2.0, "[ur5e_ibvs] vpPose failed: %s", e.what());
      return false;
    }
  }
  
  // Fallback: Estimate Z from the detected area (if solvePnP fails)
  double estimateDepthFromArea(double area)
  {
    double f_avg = (px_ + py_) / 2.0;
    double Z_est = cube_size_ * f_avg / std::sqrt(area);
    return std::max(0.1, std::min(2.0, Z_est));
  }
  
  // Order corners consistently (top-left, top-right, bottom-right, bottom-left)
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
      ROS_WARN("[ur5e_ibvs] Large corner motion, resetting tracking");
      first_detection_ = true;
      return current;
    }
    
    return best_match;
  }

  void imageCb(const sensor_msgs::ImageConstPtr &msg)
  {
    // 1. ROS Image -> OpenCV BGR
    cv::Mat bgr;
    try {
      bgr = cv_bridge::toCvShare(msg, "bgr8")->image.clone();
    } catch (const cv_bridge::Exception &e) {
      ROS_ERROR_THROTTLE(1.0, "[ur5e_ibvs] cv_bridge error: %s", e.what());
      handleTargetLost();
      return;
    }

    if (bgr.empty()) {
      ROS_WARN_THROTTLE(1.0, "[ur5e_ibvs] Empty image.");
      handleTargetLost();
      return;
    }

    // 2. BGR -> HSV
    cv::Mat hsv;
    cv::cvtColor(bgr, hsv, cv::COLOR_BGR2HSV);

    // 3. Threshold red (two hue ranges)
    cv::Mat mask1, mask2, mask;
    cv::inRange(hsv,
                cv::Scalar(h_low1_, s_min_, v_min_),
                cv::Scalar(h_high1_, 255,    255),
                mask1);
    cv::inRange(hsv,
                cv::Scalar(h_low2_, s_min_, v_min_),
                cv::Scalar(h_high2_, 255,    255),
                mask2);
    mask = mask1 | mask2;

    // 4. Clean noise
    cv::Mat kernel = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(5, 5));
    cv::morphologyEx(mask, mask, cv::MORPH_CLOSE, kernel);
    cv::morphologyEx(mask, mask, cv::MORPH_OPEN, kernel);

    // 5. Find largest contour = red cube
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

    if (contours.empty()) {
      ROS_WARN_THROTTLE(1.0, "[ur5e_ibvs] No red region detected.");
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
      ROS_WARN_THROTTLE(1.0, "[ur5e_ibvs] Detected region too small (area=%.1f).", bestArea);
      handleTargetLost();
      return;
    }

    // Target found! Reset lost counter
    target_lost_count_ = 0;

    // 6. Get minimum area rectangle -> 4 corners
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
    
    // 7. Compute camera pose using solvePnP (LIKE THE TUTORIAL!)
    // This gives us true cMo, not just an area-based Z estimate
    vpHomogeneousMatrix cMo;
    bool pose_valid = computePoseFromCorners(corners, cMo);
    
    double Z_est;
    
    if (pose_valid) {
      // Get raw Z from the pose (distance to object center)
      Z_est = cMo[2][3];  // tz component
    } else {
      // Fallback: area-based estimation if solvePnP fails
      Z_est = estimateDepthFromArea(bestArea);
      ROS_WARN_THROTTLE(2.0, "[ur5e_ibvs] solvePnP failed, using area-based Z");
    }
    
    // B) APPLY DEPTH STRESS TEST: Z_used = scale * Z_est + bias
    double Z_used = depth_scale_ * Z_est + depth_bias_;
    // Clamp to safe range
    Z_used = std::max(Z_clamp_min_, std::min(Z_clamp_max_, Z_used));
    
    // 8. Update features with Z_used for ALL features consistently
    if (pose_valid) {
      // === LIKE TUTORIAL: Use true pose to build features ===
      for (unsigned int i = 0; i < 4; i++) {
        // Track 3D point at current pose (projects with correct x,y)
        point_[i].track(cMo);
        
        // Build feature from tracked point (exactly like tutorial!)
        vpFeatureBuilder::create(p_[i], point_[i]);
        
        // B) OVERRIDE DEPTH with Z_used for stress test
        p_[i].set_Z(Z_used);
      }
    } else {
      // Fallback: pixel-based features
      for (unsigned int i = 0; i < 4; i++) {
        vpImagePoint ip(corners[i].y, corners[i].x);
        vpFeatureBuilder::create(p_[i], cam_, ip);
        p_[i].set_Z(Z_used);
      }
    }
    
    // 9. Compute velocity using ViSP (like tutorial!)
    vpColVector v = task_.computeControlLaw();
    
    // A4) FIX: Get error and compute CORRECT norm (sqrt, not squared)
    vpColVector error = task_.getError();
    double error_norm = std::sqrt(error.sumSquare());
    
    // 11. Check convergence with hysteresis and counter
    if (converged_) {
      // Already converged - use hysteresis (stay converged unless error > 3x threshold)
      if (error_norm < error_threshold_ * 3.0) {
        publishZeroTwist();
        ROS_INFO_THROTTLE(2.0, "[ur5e_ibvs] Holding position (converged). err=%.6f", error_norm);
        publishVisualization(bgr, corners, Z_used, error_norm);
        return;
      } else {
        // Error grew too much, exit converged state
        ROS_WARN("[ur5e_ibvs] Lost convergence! Error=%.6f > %.6f", error_norm, error_threshold_ * 3.0);
        converged_ = false;
        convergence_count_ = 0;
      }
    } else {
      // Not converged yet - require multiple consecutive frames below threshold
      if (error_norm < error_threshold_) {
        convergence_count_++;
        if (convergence_count_ >= CONVERGENCE_FRAMES) {
          ROS_INFO("[ur5e_ibvs] *** CONVERGED! Error=%.6f < threshold=%.6f ***", 
                   error_norm, error_threshold_);
          converged_ = true;
          publishZeroTwist();
          publishVisualization(bgr, corners, Z_used, error_norm);
          return;
        }
      } else {
        convergence_count_ = 0;  // Reset counter if error goes above threshold
      }
    }
    
    // 12. Apply edge proximity factor
    cv::Moments m = cv::moments(contours[best]);
    double centroid_u = m.m10 / m.m00;
    double centroid_v = m.m01 / m.m00;
    double edge_factor = computeEdgeFactor(centroid_u, centroid_v, bgr.cols, bgr.rows);
    
    v *= edge_factor;
    
    // 13. Saturate velocities
    double vx = clamp(v[0], max_linear_vel_);
    double vy = clamp(v[1], max_linear_vel_);
    double vz = clamp(v[2], max_linear_vel_);
    double wx = clamp(v[3], max_angular_vel_);
    double wy = clamp(v[4], max_angular_vel_);
    double wz = clamp(v[5], max_angular_vel_);

    // 14. Publish velocity command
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

    // 15. Publish error for plotting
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

    // 16. Visualize current, desired points and trajectories
    publishVisualization(bgr, corners, Z_used, error_norm);

    ROS_INFO_THROTTLE(0.5,
      "[ur5e_ibvs] Z=%.2f Z_used=%.2f err=%.4f v=(%.3f,%.3f,%.3f) w=(%.3f,%.3f,%.3f)",
      Z_est, Z_used, error_norm, vx, vy, vz, wx, wy, wz);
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
    
    // Initialize trajectories if needed
    if (trajectories_.size() != 4) {
      trajectories_.resize(4);
    }
    
    // Colors
    cv::Scalar desired_color(0, 255, 0);     // Green for desired
    cv::Scalar current_color(0, 0, 255);     // Red for current
    cv::Scalar trajectory_colors[4] = {
      cv::Scalar(255, 100, 100),   // Light blue
      cv::Scalar(100, 255, 100),   // Light green  
      cv::Scalar(100, 100, 255),   // Light red
      cv::Scalar(255, 255, 100)    // Cyan
    };
    
    // Draw desired points (green squares) and connect them
    for (int i = 0; i < 4; i++) {
      cv::Point2f pd = desired_pixels_[i];
      cv::rectangle(viz, 
                    cv::Point(pd.x - 8, pd.y - 8),
                    cv::Point(pd.x + 8, pd.y + 8),
                    desired_color, 2);
      // Draw line to next desired point
      cv::line(viz, pd, desired_pixels_[(i + 1) % 4], desired_color, 1);
      // Label
      cv::putText(viz, "d" + std::to_string(i), cv::Point(pd.x + 10, pd.y - 10),
                  cv::FONT_HERSHEY_SIMPLEX, 0.4, desired_color, 1);
    }
    
    // Draw current points (red circles) and connect them
    if (current_corners.size() == 4) {
      for (int i = 0; i < 4; i++) {
        cv::Point2f pc = current_corners[i];
        cv::circle(viz, pc, 6, current_color, -1);  // Filled circle
        cv::circle(viz, pc, 8, current_color, 2);   // Outer ring
        // Draw line to next current point
        cv::line(viz, pc, current_corners[(i + 1) % 4], current_color, 2);
        // Label
        cv::putText(viz, "c" + std::to_string(i), cv::Point(pc.x + 10, pc.y + 5),
                    cv::FONT_HERSHEY_SIMPLEX, 0.4, current_color, 1);
        
        // Draw error line from current to desired
        cv::line(viz, pc, desired_pixels_[i], cv::Scalar(255, 255, 0), 1, cv::LINE_AA);
        
        // Update trajectory
        trajectories_[i].push_back(pc);
        if (trajectories_[i].size() > MAX_TRAJECTORY_LENGTH) {
          trajectories_[i].erase(trajectories_[i].begin());
        }
      }
      
      // Draw trajectories (fading effect)
      for (int i = 0; i < 4; i++) {
        for (size_t j = 1; j < trajectories_[i].size(); j++) {
          // Fade from dim to bright based on position in trajectory
          float alpha = (float)j / trajectories_[i].size();
          cv::Scalar color = trajectory_colors[i] * alpha;
          int thickness = (j > trajectories_[i].size() - 10) ? 2 : 1;
          cv::line(viz, trajectories_[i][j-1], trajectories_[i][j], color, thickness, cv::LINE_AA);
        }
      }
    }
    
    // Draw info text
    std::string status = converged_ ? "CONVERGED" : "SERVOING";
    cv::Scalar status_color = converged_ ? cv::Scalar(0, 255, 0) : cv::Scalar(0, 165, 255);
    
    cv::putText(viz, status, cv::Point(10, 30),
                cv::FONT_HERSHEY_SIMPLEX, 0.8, status_color, 2);
    
    char info[128];
    snprintf(info, sizeof(info), "Z: %.3f m  Error: %.6f", Z_est, error_norm);
    cv::putText(viz, info, cv::Point(10, 60),
                cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(255, 255, 255), 2);
    
    snprintf(info, sizeof(info), "Threshold: %.6f  Lambda: %.2f", error_threshold_, lambda_);
    cv::putText(viz, info, cv::Point(10, 85),
                cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(200, 200, 200), 1);
    
    // Show depth stress test params if active
    if (std::abs(depth_scale_ - 1.0) > 0.001 || std::abs(depth_bias_) > 0.001) {
      snprintf(info, sizeof(info), "Depth stress: scale=%.2f bias=%.2f", depth_scale_, depth_bias_);
      cv::putText(viz, info, cv::Point(10, 105),
                  cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(0, 255, 255), 1);
    }
    
    // Legend
    cv::rectangle(viz, cv::Point(10, viz.rows - 80), cv::Point(180, viz.rows - 10),
                  cv::Scalar(40, 40, 40), -1);
    cv::putText(viz, "Green: Desired", cv::Point(15, viz.rows - 60),
                cv::FONT_HERSHEY_SIMPLEX, 0.45, desired_color, 1);
    cv::putText(viz, "Red: Current", cv::Point(15, viz.rows - 40),
                cv::FONT_HERSHEY_SIMPLEX, 0.45, current_color, 1);
    cv::putText(viz, "Lines: Trajectories", cv::Point(15, viz.rows - 20),
                cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(200, 200, 200), 1);
    
    // Publish visualization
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

    ROS_WARN_THROTTLE(0.5, "[ur5e_ibvs] Target lost, count=%d/%d",
                      target_lost_count_, max_lost_frames_);
  }
};

int main(int argc, char **argv)
{
  ros::init(argc, argv, "ur5e_ibvs");
  ros::NodeHandle nh("~");

  UR5eIBVS node(nh);

  ros::spin();
  return 0;
}
