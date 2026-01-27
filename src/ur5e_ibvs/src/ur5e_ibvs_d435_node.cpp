/**
 * @file ur5e_ibvs_d435_node.cpp
 * @brief True 4-point IBVS with RealSense D435 depth for UR5e robot
 * 
 * This node implements proper Image-Based Visual Servoing using:
 * - 4 corner points of a red cube as visual features
 * - Real depth from D435 RGB-D camera (not estimated from area)
 * - Classic IBVS interaction matrix L (ViSP formulation)
 * - Proper velocity computation: v = -lambda * L_pseudo_inverse * error
 * - Trajectory visualization showing feature point history
 */

#include <ros/ros.h>
#include <image_transport/image_transport.h>
#include <message_filters/subscriber.h>
#include <message_filters/synchronizer.h>
#include <message_filters/sync_policies/approximate_time.h>
#include <sensor_msgs/Image.h>
#include <sensor_msgs/CameraInfo.h>
#include <geometry_msgs/TwistStamped.h>
#include <std_msgs/Float64MultiArray.h>

#include <cv_bridge/cv_bridge.h>
#include <opencv2/imgproc.hpp>
#include <opencv2/highgui.hpp>

#include <Eigen/Dense>
#include <string>
#include <vector>
#include <deque>
#include <cmath>

class UR5eIBVS_D435
{
public:
  UR5eIBVS_D435(ros::NodeHandle &nh)
    : nh_(nh),
      it_(nh_),
      target_lost_count_(0),
      trajectory_max_length_(100),
      filtered_depth_(0.35),   // Initialize to expected depth
      depth_initialized_(false)
  {
    // === Parameters ===
    nh_.param<std::string>("color_topic", color_topic_, "/d435/color/image_raw");
    nh_.param<std::string>("depth_topic", depth_topic_, "/d435/depth/image_raw");
    nh_.param<std::string>("camera_info_topic", camera_info_topic_, "/d435/color/camera_info");

    // Camera intrinsics (will be updated from camera_info)
    nh_.param<double>("cam_fx", fx_, 385.0);
    nh_.param<double>("cam_fy", fy_, 385.0);
    nh_.param<double>("cam_cx", cx_, 320.5);
    nh_.param<double>("cam_cy", cy_, 240.5);

    // IBVS parameters - conservative gains to prevent wild motions
    nh_.param<double>("lambda", lambda_, 0.3);          // Reduced from 0.5 for stability
    nh_.param<double>("max_vel", max_vel_, 0.08);       // Reduced from 0.1
    nh_.param<double>("max_rot", max_rot_, 0.15);       // Reduced from 0.3 - less rotation
    nh_.param<double>("desired_depth", desired_depth_, 0.4);
    nh_.param<int>("max_lost_frames", max_lost_frames_, 10);
    nh_.param<double>("cube_size", cube_size_, 0.05);  // 5cm cube

    // HSV thresholds for red detection
    nh_.param<int>("h_low1",  h_low1_,  0);
    nh_.param<int>("h_high1", h_high1_, 10);
    nh_.param<int>("h_low2",  h_low2_,  170);
    nh_.param<int>("h_high2", h_high2_, 180);
    nh_.param<int>("s_min",   s_min_,   100);
    nh_.param<int>("v_min",   v_min_,   100);
    nh_.param<double>("min_area", min_area_, 100.0);

    // MoveIt Servo parameters
    nh_.param<std::string>("servo_topic", servo_topic_, "/servo_server/delta_twist_cmds");
    nh_.param<std::string>("command_frame", command_frame_, "d435_depth_optical_frame");

    // Initialize desired feature points (will be updated when we get camera info)
    updateDesiredFeatures();

    // Initialize trajectory history for 4 corners + centroid
    for (int i = 0; i < 5; i++) {
      trajectory_history_.push_back(std::deque<cv::Point2f>());
    }

    // Subscribe to topics with synchronization
    color_sub_.subscribe(nh_, color_topic_, 1);
    depth_sub_.subscribe(nh_, depth_topic_, 1);
    
    sync_.reset(new Sync(SyncPolicy(10), color_sub_, depth_sub_));
    sync_->registerCallback(boost::bind(&UR5eIBVS_D435::syncCallback, this, _1, _2));

    // Camera info subscriber
    camera_info_sub_ = nh_.subscribe(camera_info_topic_, 1, &UR5eIBVS_D435::cameraInfoCb, this);

    // Publishers
    twist_pub_ = nh_.advertise<geometry_msgs::TwistStamped>(servo_topic_, 1);
    error_pub_ = nh_.advertise<std_msgs::Float64MultiArray>("/ibvs/error", 10);
    debug_pub_ = it_.advertise("/ibvs/debug_image", 1);

    ROS_INFO_STREAM("[IBVS_D435] 4-Point IBVS with D435 depth initialized");
    ROS_INFO_STREAM("[IBVS_D435] Subscribing to color: " << color_topic_);
    ROS_INFO_STREAM("[IBVS_D435] Subscribing to depth: " << depth_topic_);
    ROS_INFO_STREAM("[IBVS_D435] Camera params: fx=" << fx_ << " fy=" << fy_ << " cx=" << cx_ << " cy=" << cy_);
    ROS_INFO_STREAM("[IBVS_D435] IBVS lambda=" << lambda_ << " desired_depth=" << desired_depth_);
  }

private:
  // === ROS ===
  ros::NodeHandle nh_;
  image_transport::ImageTransport it_;
  
  message_filters::Subscriber<sensor_msgs::Image> color_sub_;
  message_filters::Subscriber<sensor_msgs::Image> depth_sub_;
  
  typedef message_filters::sync_policies::ApproximateTime<sensor_msgs::Image, sensor_msgs::Image> SyncPolicy;
  typedef message_filters::Synchronizer<SyncPolicy> Sync;
  boost::shared_ptr<Sync> sync_;
  
  ros::Subscriber camera_info_sub_;
  ros::Publisher twist_pub_;
  ros::Publisher error_pub_;
  image_transport::Publisher debug_pub_;
  
  std::string color_topic_, depth_topic_, camera_info_topic_;
  std::string servo_topic_, command_frame_;

  // === Camera intrinsics ===
  double fx_, fy_, cx_, cy_;

  // === IBVS parameters ===
  double lambda_;
  double max_vel_, max_rot_;
  double desired_depth_;
  double cube_size_;
  std::vector<cv::Point2f> s_des_;  // Desired feature points (4 corners)

  // === HSV threshold params ===
  int h_low1_, h_high1_;
  int h_low2_, h_high2_;
  int s_min_, v_min_;
  double min_area_;

  // === State ===
  int target_lost_count_;
  int max_lost_frames_;
  double filtered_depth_;  // Exponentially filtered depth for stability
  bool depth_initialized_;
  
  // === Trajectory history for visualization ===
  std::vector<std::deque<cv::Point2f>> trajectory_history_;  // [0-3] = corners, [4] = centroid
  size_t trajectory_max_length_;

  void updateDesiredFeatures()
  {
    // Desired: a square centered at image center, size based on cube at desired_depth
    // For a cube of size L at distance Z, projected half-size = (L/2) * fx / Z
    double half_size = (cube_size_ / 2.0) * fx_ / desired_depth_;
    
    s_des_.clear();
    s_des_.push_back(cv::Point2f(cx_ - half_size, cy_ - half_size));  // Top-left
    s_des_.push_back(cv::Point2f(cx_ + half_size, cy_ - half_size));  // Top-right
    s_des_.push_back(cv::Point2f(cx_ + half_size, cy_ + half_size));  // Bottom-right
    s_des_.push_back(cv::Point2f(cx_ - half_size, cy_ + half_size));  // Bottom-left
    
    ROS_INFO("[IBVS_D435] Desired features: square centered at (%.1f, %.1f) with half_size=%.1f px",
             cx_, cy_, half_size);
  }

  void cameraInfoCb(const sensor_msgs::CameraInfo::ConstPtr &msg)
  {
    fx_ = msg->K[0];
    fy_ = msg->K[4];
    cx_ = msg->K[2];
    cy_ = msg->K[5];
    
    updateDesiredFeatures();
    
    ROS_INFO_ONCE("[IBVS_D435] Camera intrinsics updated: fx=%.2f fy=%.2f cx=%.2f cy=%.2f", 
                  fx_, fy_, cx_, cy_);
  }

  void syncCallback(const sensor_msgs::ImageConstPtr &color_msg,
                    const sensor_msgs::ImageConstPtr &depth_msg)
  {
    // Convert images
    cv::Mat color, depth;
    try {
      color = cv_bridge::toCvShare(color_msg, "bgr8")->image.clone();
      depth = cv_bridge::toCvShare(depth_msg)->image.clone();
    } catch (const cv_bridge::Exception &e) {
      ROS_ERROR_THROTTLE(1.0, "[IBVS_D435] cv_bridge error: %s", e.what());
      handleTargetLost();
      return;
    }

    if (color.empty() || depth.empty()) {
      handleTargetLost();
      return;
    }

    // Convert depth to meters if needed
    cv::Mat depth_m;
    if (depth.type() == CV_16UC1) {
      depth.convertTo(depth_m, CV_32FC1, 0.001);
    } else {
      depth_m = depth;
    }

    // Detect red cube corners
    std::vector<cv::Point2f> corners;
    double area;
    if (!detectRedCube(color, corners, area)) {
      handleTargetLost();
      return;
    }

    target_lost_count_ = 0;

    // Compute centroid
    cv::Point2f centroid(0, 0);
    for (const auto &c : corners) {
      centroid += c;
    }
    centroid *= 0.25f;

    // Update trajectory history
    for (int i = 0; i < 4; i++) {
      trajectory_history_[i].push_back(corners[i]);
      if (trajectory_history_[i].size() > trajectory_max_length_) {
        trajectory_history_[i].pop_front();
      }
    }
    trajectory_history_[4].push_back(centroid);
    if (trajectory_history_[4].size() > trajectory_max_length_) {
      trajectory_history_[4].pop_front();
    }

    // Get depth at CENTROID ONLY - corners may fall on background!
    // This is the key fix: use single consistent depth for all points
    double Z_raw = getDepthAtPoint(depth_m, centroid);
    
    // Validate depth reading
    double Z_centroid;
    if (Z_raw <= 0.05 || Z_raw > 2.0) {
      // Invalid depth - use filtered value or default
      Z_centroid = depth_initialized_ ? filtered_depth_ : desired_depth_;
    } else {
      // Apply exponential filter to smooth depth (alpha = 0.3 for responsiveness)
      if (!depth_initialized_) {
        filtered_depth_ = Z_raw;
        depth_initialized_ = true;
      } else {
        const double alpha = 0.3;  // Higher = more responsive, lower = smoother
        filtered_depth_ = alpha * Z_raw + (1.0 - alpha) * filtered_depth_;
      }
      Z_centroid = filtered_depth_;
    }
    
    // Use filtered centroid depth for ALL corners - much more stable
    // Corner depth sampling is unreliable as corners may be on table/background
    std::vector<double> depths(4, Z_centroid);

    // ============================================
    // 4-POINT IBVS CONTROL LAW
    // ============================================
    // 
    // Feature vector: s = [u1, v1, u2, v2, u3, v3, u4, v4]^T (8x1)
    // Desired:        s* = [u1*, v1*, u2*, v2*, u3*, v3*, u4*, v4*]^T
    // Error:          e = s - s*
    // 
    // Interaction matrix L (8x6) for each point:
    // L_i = | -fx/Z    0     (u-cx)/Z    (u-cx)(v-cy)/fx   -(fx + (u-cx)²/fx)   (v-cy)     |
    //       |   0    -fy/Z   (v-cy)/Z    (fy + (v-cy)²/fy)   -(u-cx)(v-cy)/fy   -(u-cx)    |
    //
    // Control law: v = -lambda * L+ * e
    // where L+ is the Moore-Penrose pseudo-inverse

    // Build feature error vector (8x1)
    Eigen::VectorXd e(8);
    for (int i = 0; i < 4; i++) {
      e(2*i)     = corners[i].x - s_des_[i].x;
      e(2*i + 1) = corners[i].y - s_des_[i].y;
    }

    // Build interaction matrix L (8x6)
    Eigen::MatrixXd L(8, 6);
    for (int i = 0; i < 4; i++) {
      double u = corners[i].x;
      double v = corners[i].y;
      double Z = depths[i] > 0.05 ? depths[i] : Z_centroid;
      
      // Normalized image coordinates
      double x = (u - cx_) / fx_;
      double y = (v - cy_) / fy_;
      
      // Interaction matrix in pixel coordinates (ViSP formulation)
      // Row for du/dt
      L(2*i, 0) = -fx_ / Z;
      L(2*i, 1) = 0.0;
      L(2*i, 2) = x * fx_ / Z;
      L(2*i, 3) = x * y * fx_;
      L(2*i, 4) = -(1.0 + x*x) * fx_;
      L(2*i, 5) = y * fx_;
      
      // Row for dv/dt
      L(2*i + 1, 0) = 0.0;
      L(2*i + 1, 1) = -fy_ / Z;
      L(2*i + 1, 2) = y * fy_ / Z;
      L(2*i + 1, 3) = (1.0 + y*y) * fy_;
      L(2*i + 1, 4) = -x * y * fy_;
      L(2*i + 1, 5) = -x * fy_;
    }

    // Compute pseudo-inverse using SVD for numerical stability
    Eigen::JacobiSVD<Eigen::MatrixXd> svd(L, Eigen::ComputeThinU | Eigen::ComputeThinV);
    Eigen::VectorXd singular_values = svd.singularValues();
    
    // Damped pseudo-inverse to avoid singularities
    double damping = 0.01;
    Eigen::VectorXd singular_values_inv(singular_values.size());
    for (int i = 0; i < singular_values.size(); i++) {
      singular_values_inv(i) = singular_values(i) / (singular_values(i) * singular_values(i) + damping * damping);
    }
    
    Eigen::MatrixXd L_pinv = svd.matrixV() * singular_values_inv.asDiagonal() * svd.matrixU().transpose();

    // Standard IBVS control law: v_c = -lambda * L+ * e
    // For optical frame: Z forward (into scene), X right, Y down
    Eigen::VectorXd v_c = -lambda_ * L_pinv * e;

    // Extract velocities - NO sign flips, optical frame convention is correct
    double vx = v_c(0);
    double vy = v_c(1);
    double vz = v_c(2);  // NO flip - optical frame Z+ is forward into scene
    double wx = v_c(3);
    double wy = v_c(4);
    double wz = v_c(5);

    // Saturate velocities
    vx = clamp(vx, max_vel_);
    vy = clamp(vy, max_vel_);
    vz = clamp(vz, max_vel_);
    wx = clamp(wx, max_rot_);
    wy = clamp(wy, max_rot_);
    wz = clamp(wz, max_rot_);

    // Publish twist command
    geometry_msgs::TwistStamped cmd;
    cmd.header.stamp = ros::Time::now();
    cmd.header.frame_id = command_frame_;
    cmd.twist.linear.x = vx;
    cmd.twist.linear.y = vy;
    cmd.twist.linear.z = vz;
    cmd.twist.angular.x = wx;
    cmd.twist.angular.y = wy;
    cmd.twist.angular.z = wz;
    twist_pub_.publish(cmd);

    // Publish error for plotting
    std_msgs::Float64MultiArray error_msg;
    error_msg.data.resize(12);
    error_msg.data[0] = e.norm();       // Total error norm
    error_msg.data[1] = e(0);           // Corner 0 x error
    error_msg.data[2] = e(1);           // Corner 0 y error
    error_msg.data[3] = Z_centroid;     // Current depth
    error_msg.data[4] = vx;
    error_msg.data[5] = vy;
    error_msg.data[6] = vz;
    error_msg.data[7] = wx;
    error_msg.data[8] = wy;
    error_msg.data[9] = wz;
    error_msg.data[10] = area;          // Detected area
    error_msg.data[11] = singular_values.minCoeff();  // Min singular value (conditioning)
    error_pub_.publish(error_msg);

    // Publish debug image with trajectory
    publishDebugImage(color, corners, centroid, e, Z_centroid);

    ROS_INFO_THROTTLE(0.5,
      "[IBVS_D435] Z=%.3f err=%.1f v=(%.4f,%.4f,%.4f) w=(%.4f,%.4f,%.4f)",
      Z_centroid, e.norm(), vx, vy, vz, wx, wy, wz);
  }

  bool detectRedCube(const cv::Mat &bgr, std::vector<cv::Point2f> &corners, double &area)
  {
    // BGR -> HSV
    cv::Mat hsv;
    cv::cvtColor(bgr, hsv, cv::COLOR_BGR2HSV);

    // Threshold red (two hue ranges)
    cv::Mat mask1, mask2, mask;
    cv::inRange(hsv, cv::Scalar(h_low1_, s_min_, v_min_), cv::Scalar(h_high1_, 255, 255), mask1);
    cv::inRange(hsv, cv::Scalar(h_low2_, s_min_, v_min_), cv::Scalar(h_high2_, 255, 255), mask2);
    mask = mask1 | mask2;

    // Morphological operations to clean up
    cv::erode(mask, mask, cv::Mat(), cv::Point(-1,-1), 1);
    cv::dilate(mask, mask, cv::Mat(), cv::Point(-1,-1), 2);

    // Find contours
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

    if (contours.empty()) {
      ROS_WARN_THROTTLE(1.0, "[IBVS_D435] No red region detected");
      return false;
    }

    // Find largest contour
    size_t best = 0;
    double bestArea = 0.0;
    for (size_t i = 0; i < contours.size(); i++) {
      double a = std::fabs(cv::contourArea(contours[i]));
      if (a > bestArea) {
        bestArea = a;
        best = i;
      }
    }

    if (bestArea < min_area_) {
      ROS_WARN_THROTTLE(1.0, "[IBVS_D435] Red region too small (area=%.1f)", bestArea);
      return false;
    }
    area = bestArea;

    // Get minimum area bounding rectangle
    cv::RotatedRect rect = cv::minAreaRect(contours[best]);
    cv::Point2f rectCorners[4];
    rect.points(rectCorners);

    // Sort corners consistently: TL, TR, BR, BL (clockwise from top-left)
    cv::Point2f center = rect.center;
    
    // Find corners by their position relative to center
    std::vector<cv::Point2f> sorted(4);
    for (int i = 0; i < 4; i++) {
      bool isTop = rectCorners[i].y < center.y;
      bool isLeft = rectCorners[i].x < center.x;
      
      if (isTop && isLeft)       sorted[0] = rectCorners[i];  // TL
      else if (isTop && !isLeft) sorted[1] = rectCorners[i];  // TR
      else if (!isTop && !isLeft) sorted[2] = rectCorners[i]; // BR
      else                       sorted[3] = rectCorners[i];  // BL
    }

    corners = sorted;
    return true;
  }

  double getDepthAtPoint(const cv::Mat &depth, const cv::Point2f &pt)
  {
    int x = static_cast<int>(std::round(pt.x));
    int y = static_cast<int>(std::round(pt.y));

    if (x < 0 || x >= depth.cols || y < 0 || y >= depth.rows) {
      return -1.0;
    }

    // Sample a small region for robustness
    double sum = 0;
    int count = 0;
    int radius = 3;
    for (int dy = -radius; dy <= radius; dy++) {
      for (int dx = -radius; dx <= radius; dx++) {
        int nx = x + dx;
        int ny = y + dy;
        if (nx >= 0 && nx < depth.cols && ny >= 0 && ny < depth.rows) {
          float d = depth.at<float>(ny, nx);
          if (std::isfinite(d) && d > 0.05 && d < 5.0) {
            sum += d;
            count++;
          }
        }
      }
    }

    return count > 0 ? sum / count : -1.0;
  }

  void publishDebugImage(const cv::Mat &color, const std::vector<cv::Point2f> &corners,
                         const cv::Point2f &centroid, const Eigen::VectorXd &error,
                         double depth)
  {
    cv::Mat debug = color.clone();
    
    // === Draw trajectory history (fading lines) ===
    // Colors for 4 corners: red, green, blue, yellow
    std::vector<cv::Scalar> corner_colors = {
      cv::Scalar(0, 0, 255),    // Corner 0 - Red
      cv::Scalar(0, 255, 0),    // Corner 1 - Green  
      cv::Scalar(255, 0, 0),    // Corner 2 - Blue
      cv::Scalar(0, 255, 255)   // Corner 3 - Yellow
    };
    
    // Draw trajectories for each corner
    for (int c = 0; c < 4; c++) {
      const auto &traj = trajectory_history_[c];
      for (size_t i = 1; i < traj.size(); i++) {
        // Fade alpha based on position in trajectory
        double alpha = static_cast<double>(i) / traj.size();
        cv::Scalar color = corner_colors[c] * alpha;
        cv::line(debug, traj[i-1], traj[i], color, 1, cv::LINE_AA);
      }
    }
    
    // Draw centroid trajectory (magenta)
    const auto &centroid_traj = trajectory_history_[4];
    for (size_t i = 1; i < centroid_traj.size(); i++) {
      double alpha = static_cast<double>(i) / centroid_traj.size();
      cv::Scalar color(255 * alpha, 0, 255 * alpha);  // Magenta
      cv::line(debug, centroid_traj[i-1], centroid_traj[i], color, 2, cv::LINE_AA);
    }

    // === Draw desired features (blue square) ===
    for (int i = 0; i < 4; i++) {
      cv::circle(debug, s_des_[i], 8, cv::Scalar(255, 100, 0), 2);  // Blue circles
      cv::line(debug, s_des_[i], s_des_[(i+1) % 4], cv::Scalar(255, 100, 0), 2, cv::LINE_AA);
    }
    
    // Draw desired center cross
    cv::Point2f des_center(cx_, cy_);
    cv::drawMarker(debug, des_center, cv::Scalar(255, 100, 0), cv::MARKER_CROSS, 20, 2);
    
    // === Draw current features (green) ===
    for (int i = 0; i < 4; i++) {
      // Draw corner point
      cv::circle(debug, corners[i], 6, corner_colors[i], -1);
      cv::circle(debug, corners[i], 8, cv::Scalar(255, 255, 255), 2);  // White outline
      
      // Draw edge
      cv::line(debug, corners[i], corners[(i+1) % 4], cv::Scalar(0, 255, 0), 2, cv::LINE_AA);
      
      // Draw error line from current to desired
      cv::line(debug, corners[i], s_des_[i], cv::Scalar(0, 165, 255), 1, cv::LINE_AA);  // Orange
      
      // Label corners
      char label[10];
      snprintf(label, sizeof(label), "P%d", i);
      cv::putText(debug, label, corners[i] + cv::Point2f(10, -10), 
                  cv::FONT_HERSHEY_SIMPLEX, 0.4, cv::Scalar(255, 255, 255), 1);
    }
    
    // Draw current centroid
    cv::circle(debug, centroid, 6, cv::Scalar(255, 0, 255), -1);  // Magenta
    cv::circle(debug, centroid, 8, cv::Scalar(255, 255, 255), 2);

    // === Draw info panel ===
    int panel_y = 20;
    int line_height = 22;
    cv::Scalar text_color(0, 255, 255);  // Yellow
    cv::Scalar bg_color(0, 0, 0);
    
    // Background rectangle for text
    cv::rectangle(debug, cv::Point(5, 5), cv::Point(250, 140), bg_color, -1);
    cv::rectangle(debug, cv::Point(5, 5), cv::Point(250, 140), cv::Scalar(100, 100, 100), 1);
    
    char text[100];
    
    snprintf(text, sizeof(text), "4-Point IBVS (D435 Depth)");
    cv::putText(debug, text, cv::Point(10, panel_y), cv::FONT_HERSHEY_SIMPLEX, 0.5, text_color, 1);
    panel_y += line_height;
    
    snprintf(text, sizeof(text), "Error: %.1f px", error.norm());
    cv::putText(debug, text, cv::Point(10, panel_y), cv::FONT_HERSHEY_SIMPLEX, 0.5, 
                error.norm() < 10 ? cv::Scalar(0, 255, 0) : cv::Scalar(0, 255, 255), 1);
    panel_y += line_height;
    
    snprintf(text, sizeof(text), "Depth: %.3f m (des: %.2f)", depth, desired_depth_);
    cv::putText(debug, text, cv::Point(10, panel_y), cv::FONT_HERSHEY_SIMPLEX, 0.5, text_color, 1);
    panel_y += line_height;
    
    snprintf(text, sizeof(text), "Lambda: %.2f", lambda_);
    cv::putText(debug, text, cv::Point(10, panel_y), cv::FONT_HERSHEY_SIMPLEX, 0.5, text_color, 1);
    panel_y += line_height;
    
    // Per-corner errors
    snprintf(text, sizeof(text), "e: P0(%.0f,%.0f) P1(%.0f,%.0f)", 
             error(0), error(1), error(2), error(3));
    cv::putText(debug, text, cv::Point(10, panel_y), cv::FONT_HERSHEY_SIMPLEX, 0.4, cv::Scalar(200, 200, 200), 1);
    
    // === Legend ===
    int legend_x = debug.cols - 120;
    int legend_y = 20;
    cv::rectangle(debug, cv::Point(legend_x - 5, 5), cv::Point(debug.cols - 5, 110), bg_color, -1);
    cv::rectangle(debug, cv::Point(legend_x - 5, 5), cv::Point(debug.cols - 5, 110), cv::Scalar(100, 100, 100), 1);
    
    cv::putText(debug, "Legend:", cv::Point(legend_x, legend_y), cv::FONT_HERSHEY_SIMPLEX, 0.4, text_color, 1);
    legend_y += 18;
    
    cv::circle(debug, cv::Point(legend_x + 8, legend_y - 4), 5, cv::Scalar(255, 100, 0), 2);
    cv::putText(debug, "Desired", cv::Point(legend_x + 18, legend_y), cv::FONT_HERSHEY_SIMPLEX, 0.35, cv::Scalar(255, 100, 0), 1);
    legend_y += 16;
    
    cv::circle(debug, cv::Point(legend_x + 8, legend_y - 4), 5, cv::Scalar(0, 255, 0), -1);
    cv::putText(debug, "Current", cv::Point(legend_x + 18, legend_y), cv::FONT_HERSHEY_SIMPLEX, 0.35, cv::Scalar(0, 255, 0), 1);
    legend_y += 16;
    
    cv::line(debug, cv::Point(legend_x + 3, legend_y - 4), cv::Point(legend_x + 13, legend_y - 4), cv::Scalar(255, 0, 255), 2);
    cv::putText(debug, "Trajectory", cv::Point(legend_x + 18, legend_y), cv::FONT_HERSHEY_SIMPLEX, 0.35, cv::Scalar(255, 0, 255), 1);
    legend_y += 16;
    
    cv::line(debug, cv::Point(legend_x + 3, legend_y - 4), cv::Point(legend_x + 13, legend_y - 4), cv::Scalar(0, 165, 255), 1);
    cv::putText(debug, "Error vec", cv::Point(legend_x + 18, legend_y), cv::FONT_HERSHEY_SIMPLEX, 0.35, cv::Scalar(0, 165, 255), 1);

    // Publish
    sensor_msgs::ImagePtr msg = cv_bridge::CvImage(std_msgs::Header(), "bgr8", debug).toImageMsg();
    msg->header.stamp = ros::Time::now();
    debug_pub_.publish(msg);
  }

  static double clamp(double x, double limit)
  {
    return std::max(-limit, std::min(limit, x));
  }

  void publishZeroTwist()
  {
    geometry_msgs::TwistStamped cmd;
    cmd.header.stamp = ros::Time::now();
    cmd.header.frame_id = command_frame_;
    twist_pub_.publish(cmd);
  }

  void handleTargetLost()
  {
    target_lost_count_++;
    if (target_lost_count_ > max_lost_frames_) {
      publishZeroTwist();
    }
    ROS_WARN_THROTTLE(0.5, "[IBVS_D435] Target lost, count=%d/%d", target_lost_count_, max_lost_frames_);
  }
};

int main(int argc, char **argv)
{
  ros::init(argc, argv, "ur5e_ibvs_d435");
  ros::NodeHandle nh("~");

  UR5eIBVS_D435 node(nh);

  ros::spin();
  return 0;
}
