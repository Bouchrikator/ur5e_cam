/**
 * @file ur5e_ibvs_4point_node.cpp
 * @brief Proper 4-Point IBVS following ViSP formulation exactly
 * 
 * Based on: https://visp-doc.inria.fr/doxygen/visp-daily/tutorial-ibvs.html
 * 
 * IBVS Control Law:
 *   e(t) = s(t) - s*       (feature error)
 *   v_c = -lambda * L+ * e  (camera velocity)
 * 
 * For a point feature (x, y) in normalized image coordinates:
 *   x = (u - u0) / fx
 *   y = (v - v0) / fy
 * 
 * Interaction matrix L for point (x, y, Z):
 *   L = | -1/Z   0    x/Z    xy      -(1+x²)   y  |
 *       |  0   -1/Z   y/Z   (1+y²)    -xy     -x  |
 * 
 * The velocity v_c = (vx, vy, vz, wx, wy, wz) is in camera optical frame.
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
#include <algorithm>

class UR5eIBVS4Point
{
public:
  UR5eIBVS4Point(ros::NodeHandle &nh)
    : nh_(nh),
      it_(nh_),
      target_lost_count_(0),
      trajectory_max_length_(100),
      filtered_depth_(0.4),
      depth_initialized_(false),
      converged_(false),
      corners_initialized_(false),
      detected_angle_(0.0)
  {
    // === Topic Parameters ===
    nh_.param<std::string>("color_topic", color_topic_, "/d435/color/image_raw");
    nh_.param<std::string>("depth_topic", depth_topic_, "/d435/depth/image_raw");
    nh_.param<std::string>("camera_info_topic", camera_info_topic_, "/d435/color/camera_info");

    // Camera intrinsics (D435 defaults, will update from camera_info)
    nh_.param<double>("cam_fx", fx_, 385.0);
    nh_.param<double>("cam_fy", fy_, 385.0);
    nh_.param<double>("cam_cx", cx_, 320.0);
    nh_.param<double>("cam_cy", cy_, 240.0);

    // IBVS Parameters
    nh_.param<double>("lambda", lambda_, 0.6);           // Control gain
    nh_.param<double>("max_linear_vel", max_lin_, 0.15);  // m/s
    nh_.param<double>("max_angular_vel", max_ang_, 0.2); // rad/s

    // Adaptive Levenberg-Marquardt regularization of L+ (Tikhonov damping).
    // The damped inverse caps the gain on the weakly-observed rotational
    // singular directions (sigma_i/(sigma_i^2 + mu)) instead of amplifying
    // pixel noise by 1/sigma_i. mu is scheduled with ||e|| so damping is high
    // near convergence (small error, noise-dominated) and low far away:
    //   mu = lm_mu_min + lm_mu0 * exp(-||e|| / lm_eps)
    nh_.param<double>("lm_mu0",    lm_mu0_,    0.05);   // peak damping (near conv.)
    nh_.param<double>("lm_mu_min", lm_mu_min_, 0.002);  // floor damping (far away)
    nh_.param<double>("lm_eps",    lm_eps_,    0.20);   // ||e|| decay scale (norm.)
    nh_.param<double>("convergence_threshold", conv_thresh_, 12.0); // pixels - practical convergence
    // Per-point, per-axis pixel convergence: EVERY one of the 8 errors
    // (ex,ey for the 4 points) must be below this many pixels.
    nh_.param<double>("convergence_threshold_px", conv_thresh_px_, 3.0);
    nh_.param<int>("max_lost_frames", max_lost_frames_, 15);

    // Target parameters
    nh_.param<double>("cube_size", cube_size_, 0.05);       // 5cm cube
    nh_.param<double>("desired_depth", desired_depth_, 0.35); // Desired Z distance - closer!

    // HSV thresholds for red detection
    nh_.param<int>("h_low1",  h_low1_,  0);
    nh_.param<int>("h_high1", h_high1_, 10);
    nh_.param<int>("h_low2",  h_low2_,  160);
    nh_.param<int>("h_high2", h_high2_, 180);
    nh_.param<int>("s_min",   s_min_,   80);
    nh_.param<int>("v_min",   v_min_,   80);
    nh_.param<double>("min_area", min_area_, 200.0);

    // Servo parameters
    nh_.param<std::string>("servo_topic", servo_topic_, "/servo_server/delta_twist_cmds");
    nh_.param<std::string>("command_frame", command_frame_, "d435_depth_optical_frame");

    // Initialize desired features (centered square)
    computeDesiredFeatures();

    // Initialize trajectory history for 4 corners
    trajectory_history_.resize(4);

    // Synchronized image subscribers
    color_sub_.subscribe(nh_, color_topic_, 1);
    depth_sub_.subscribe(nh_, depth_topic_, 1);
    
    sync_.reset(new Sync(SyncPolicy(10), color_sub_, depth_sub_));
    sync_->registerCallback(boost::bind(&UR5eIBVS4Point::imageCallback, this, _1, _2));

    // Camera info subscriber
    camera_info_sub_ = nh_.subscribe(camera_info_topic_, 1, 
                                      &UR5eIBVS4Point::cameraInfoCallback, this);

    // Publishers
    twist_pub_ = nh_.advertise<geometry_msgs::TwistStamped>(servo_topic_, 1);
    error_pub_ = nh_.advertise<std_msgs::Float64MultiArray>("/ibvs/error", 10);
    debug_pub_ = it_.advertise("/ibvs/debug_image", 1);

    ROS_INFO("========================================");
    ROS_INFO("  4-Point IBVS (ViSP Formulation)");
    ROS_INFO("========================================");
    ROS_INFO("Camera: fx=%.1f fy=%.1f cx=%.1f cy=%.1f", fx_, fy_, cx_, cy_);
    ROS_INFO("Lambda=%.2f, desired_depth=%.2fm", lambda_, desired_depth_);
    ROS_INFO("Max vel: linear=%.2f m/s, angular=%.2f rad/s", max_lin_, max_ang_);
    ROS_INFO("Color topic: %s", color_topic_.c_str());
    ROS_INFO("Depth topic: %s", depth_topic_.c_str());
    ROS_INFO("========================================");
  }

private:
  // ROS handles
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

  // Camera intrinsics
  double fx_, fy_, cx_, cy_;

  // IBVS parameters
  double lambda_;
  double max_lin_, max_ang_;
  double lm_mu0_, lm_mu_min_, lm_eps_;  // adaptive LM damping schedule
  double conv_thresh_;
  double conv_thresh_px_;
  double cube_size_;
  double desired_depth_;

  // Desired features: s* = [(x1*, y1*), (x2*, y2*), (x3*, y3*), (x4*, y4*)]
  // In NORMALIZED image coordinates!
  std::vector<Eigen::Vector2d> s_star_;        // Desired (normalized)
  std::vector<cv::Point2f> s_star_pixels_;     // Desired (pixels for display)

  // HSV thresholds
  int h_low1_, h_high1_, h_low2_, h_high2_;
  int s_min_, v_min_;
  double min_area_;

  // State
  int target_lost_count_;
  int max_lost_frames_;
  double filtered_depth_;
  bool depth_initialized_;
  bool converged_;
  double detected_angle_;  // Rotation angle from minAreaRect (degrees)

  // Corner tracking for temporal consistency
  std::vector<cv::Point2f> prev_corners_;
  bool corners_initialized_;

  // Visualization
  std::vector<std::deque<cv::Point2f>> trajectory_history_;
  size_t trajectory_max_length_;

  // ========================================
  // Compute desired feature positions
  // ========================================
  void computeDesiredFeatures()
  {
    // Desired: 4 corners of the cube centered in image at desired_depth
    // Half-size in normalized coords: (cube_size/2) / desired_depth
    double half_size_norm = (cube_size_ / 2.0) / desired_depth_;
    
    // Desired normalized coordinates (centered at origin)
    // Order: TL, TR, BR, BL (clockwise from top-left)
    s_star_.clear();
    s_star_.push_back(Eigen::Vector2d(-half_size_norm, -half_size_norm)); // TL
    s_star_.push_back(Eigen::Vector2d( half_size_norm, -half_size_norm)); // TR
    s_star_.push_back(Eigen::Vector2d( half_size_norm,  half_size_norm)); // BR
    s_star_.push_back(Eigen::Vector2d(-half_size_norm,  half_size_norm)); // BL

    // Convert to pixels for display
    s_star_pixels_.clear();
    for (const auto& s : s_star_) {
      float u = s(0) * fx_ + cx_;
      float v = s(1) * fy_ + cy_;
      s_star_pixels_.push_back(cv::Point2f(u, v));
    }

    double half_px = half_size_norm * fx_;
    ROS_INFO("Desired features: centered square, half_size=%.1f px (%.4f normalized)", 
             half_px, half_size_norm);
  }

  void cameraInfoCallback(const sensor_msgs::CameraInfo::ConstPtr &msg)
  {
    double new_fx = msg->K[0];
    double new_fy = msg->K[4];
    double new_cx = msg->K[2];
    double new_cy = msg->K[5];

    if (std::abs(new_fx - fx_) > 1.0 || std::abs(new_cx - cx_) > 1.0) {
      fx_ = new_fx;
      fy_ = new_fy;
      cx_ = new_cx;
      cy_ = new_cy;
      computeDesiredFeatures();
      ROS_INFO("Camera intrinsics updated: fx=%.1f fy=%.1f cx=%.1f cy=%.1f", fx_, fy_, cx_, cy_);
    }
  }

  // ========================================
  // Main image callback
  // ========================================
  void imageCallback(const sensor_msgs::ImageConstPtr &color_msg,
                     const sensor_msgs::ImageConstPtr &depth_msg)
  {
    // Convert images
    cv::Mat color, depth;
    try {
      color = cv_bridge::toCvShare(color_msg, "bgr8")->image.clone();
      depth = cv_bridge::toCvShare(depth_msg)->image.clone();
    } catch (const cv_bridge::Exception &e) {
      ROS_ERROR_THROTTLE(1.0, "cv_bridge error: %s", e.what());
      handleTargetLost();
      return;
    }

    if (color.empty() || depth.empty()) {
      handleTargetLost();
      return;
    }

    // Convert depth to meters
    cv::Mat depth_m;
    if (depth.type() == CV_16UC1) {
      depth.convertTo(depth_m, CV_32FC1, 0.001);
    } else if (depth.type() == CV_32FC1) {
      depth_m = depth;
    } else {
      ROS_ERROR_THROTTLE(1.0, "Unexpected depth type: %d", depth.type());
      handleTargetLost();
      return;
    }

    // Detect red cube and get 4 corners
    std::vector<cv::Point2f> corners_px;
    double area;
    if (!detectRedCubeCorners(color, corners_px, area)) {
      handleTargetLost();
      return;
    }

    target_lost_count_ = 0;

    // Compute centroid for depth sampling
    cv::Point2f centroid(0, 0);
    for (const auto &c : corners_px) {
      centroid += c;
    }
    centroid *= 0.25f;

    // Update trajectory history
    for (int i = 0; i < 4; i++) {
      trajectory_history_[i].push_back(corners_px[i]);
      if (trajectory_history_[i].size() > trajectory_max_length_) {
        trajectory_history_[i].pop_front();
      }
    }

    // Get depth at centroid (more stable than corner depths)
    double Z = sampleDepth(depth_m, centroid);
    if (Z < 0.05 || Z > 3.0) {
      Z = depth_initialized_ ? filtered_depth_ : desired_depth_;
    } else {
      // Exponential filter for stability
      if (!depth_initialized_) {
        filtered_depth_ = Z;
        depth_initialized_ = true;
      } else {
        filtered_depth_ = 0.2 * Z + 0.8 * filtered_depth_;
      }
      Z = filtered_depth_;
    }

    // ============================================
    // IBVS CONTROL LAW (ViSP Formulation)
    // ============================================
    
    // Convert current corners to normalized coordinates
    // s = (x, y) where x = (u - cx) / fx, y = (v - cy) / fy
    std::vector<Eigen::Vector2d> s_current(4);
    for (int i = 0; i < 4; i++) {
      double x = (corners_px[i].x - cx_) / fx_;
      double y = (corners_px[i].y - cy_) / fy_;
      s_current[i] = Eigen::Vector2d(x, y);
    }

    // Compute feature error: e = s - s*
    Eigen::VectorXd e(8);  // [ex1, ey1, ex2, ey2, ex3, ey3, ex4, ey4]
    for (int i = 0; i < 4; i++) {
      e(2*i)     = s_current[i](0) - s_star_[i](0);  // x error
      e(2*i + 1) = s_current[i](1) - s_star_[i](1);  // y error
    }

    // Build interaction matrix L (8x6)
    // For each point (x, y) at depth Z:
    // L = | -1/Z   0    x/Z    xy      -(1+x²)   y  |
    //     |  0   -1/Z   y/Z   (1+y²)    -xy     -x  |
    //
    // FAIR-COMPARISON CHOICE: evaluate (x, y) at the DESIRED features s* (the
    // "L*" interaction-matrix variant), so all three controllers (classic,
    // TS-PDC, QMM) use the same desired feature coordinates. Only the error
    // e = s_current - s* uses the live features; the depth Z remains the
    // measured value as in each method's own depth handling.
    Eigen::MatrixXd L(8, 6);
    for (int i = 0; i < 4; i++) {
      double x = s_star_[i](0);
      double y = s_star_[i](1);
      
      // Row for x (horizontal)
      L(2*i, 0) = -1.0 / Z;
      L(2*i, 1) = 0.0;
      L(2*i, 2) = x / Z;
      L(2*i, 3) = x * y;
      L(2*i, 4) = -(1.0 + x * x);
      L(2*i, 5) = y;
      
      // Row for y (vertical)
      L(2*i + 1, 0) = 0.0;
      L(2*i + 1, 1) = -1.0 / Z;
      L(2*i + 1, 2) = y / Z;
      L(2*i + 1, 3) = 1.0 + y * y;
      L(2*i + 1, 4) = -x * y;
      L(2*i + 1, 5) = -x;
    }

    // Compute pseudo-inverse with damping for stability
    // L+ = V * S^-1 * U^T (SVD-based)
    Eigen::JacobiSVD<Eigen::MatrixXd> svd(L, Eigen::ComputeThinU | Eigen::ComputeThinV);
    
    // Adaptive Levenberg-Marquardt (Tikhonov) damped pseudo-inverse:
    //   L+_mu = V * diag( sigma_i / (sigma_i^2 + mu) ) * U^T
    // equivalent to v = -lambda (L^T L + mu I)^-1 L^T e. mu grows as the error
    // shrinks so the ill-conditioned rotational DOFs (sigma ~ 1e-2) are not
    // driven by pixel noise near convergence.
    double e_norm = e.norm();
    double mu = lm_mu_min_ + lm_mu0_ * std::exp(-e_norm / lm_eps_);
    Eigen::VectorXd s_vals = svd.singularValues();
    Eigen::VectorXd s_inv(s_vals.size());
    for (int i = 0; i < s_vals.size(); i++) {
      s_inv(i) = s_vals(i) / (s_vals(i) * s_vals(i) + mu);
    }
    Eigen::MatrixXd L_pinv = svd.matrixV() * s_inv.asDiagonal() * svd.matrixU().transpose();

    // ============================================
    // CONTROL LAW: v_c = -lambda * L+ * e
    // ============================================
    Eigen::VectorXd v_c = -lambda_ * L_pinv * e;

    // v_c = [vx, vy, vz, wx, wy, wz] in camera optical frame
    // Optical frame: Z forward, X right, Y down
    double vx = v_c(0);
    double vy = v_c(1);
    double vz = v_c(2);
    double wx = v_c(3);
    double wy = v_c(4);
    double wz = v_c(5);

    // ViSP approach: Use all 6 DOF from the interaction matrix
    // The wz emerges naturally from the feature error and interaction matrix
    // No separate angle computation needed - this is the proper IBVS formulation

    // Direction-preserving (uniform) saturation. Independent per-axis clamping
    // changes the direction of the twist when several components saturate at
    // once, which destroys the -L+ e descent direction and causes limit-cycle
    // oscillation. Instead, find the single scale factor that brings the most
    // violating linear/angular component to its bound and scale the WHOLE
    // twist, keeping it parallel to -lambda L+ e (only slower).
    double max_lin_cmd = std::max({std::fabs(vx), std::fabs(vy), std::fabs(vz)});
    double max_ang_cmd = std::max({std::fabs(wx), std::fabs(wy), std::fabs(wz)});
    double scale = 1.0;
    if (max_lin_cmd > max_lin_ && max_lin_cmd > 1e-9)
      scale = std::min(scale, max_lin_ / max_lin_cmd);
    if (max_ang_cmd > max_ang_ && max_ang_cmd > 1e-9)
      scale = std::min(scale, max_ang_ / max_ang_cmd);
    vx *= scale;  vy *= scale;  vz *= scale;
    wx *= scale;  wy *= scale;  wz *= scale;

    // Check convergence
    // Per-point, per-axis: EVERY one of the 8 pixel errors (ex,ey for the 4
    // points) must be below conv_thresh_px_. e is in normalized coordinates,
    // so convert each component to pixels via fx_/fy_.
    double error_px = computePixelError(e);  // RMS pixels (for logging/plots)
    double max_abs_err_px = 0.0;
    for (int i = 0; i < 4; i++) {
      max_abs_err_px = std::max(max_abs_err_px, std::fabs(e(2*i)) * fx_);
      max_abs_err_px = std::max(max_abs_err_px, std::fabs(e(2*i + 1)) * fy_);
    }
    converged_ = (max_abs_err_px < conv_thresh_px_);

    if (converged_) {
      vx = vy = vz = wx = wy = wz = 0.0;
      ROS_INFO_THROTTLE(1.0, "CONVERGED! max|e_axis|=%.2f px (all 8 < %.1f)",
                        max_abs_err_px, conv_thresh_px_);
    }

    // Publish twist command
    publishTwist(vx, vy, vz, wx, wy, wz);

    // Publish error for plotting
    publishError(e, error_px, Z, vx, vy, vz, wx, wy, wz, s_vals.minCoeff());

    // Publish debug visualization
    publishDebugImage(color, corners_px, centroid, e, Z, max_abs_err_px);

    ROS_INFO_THROTTLE(0.5, "Z=%.3f err=%.1fpx v=(%.3f,%.3f,%.3f) w=(%.3f,%.3f,%.3f)",
                      Z, error_px, vx, vy, vz, wx, wy, wz);
  }

  // ========================================
  // Detect red cube corners
  // ========================================
  bool detectRedCubeCorners(const cv::Mat &bgr, std::vector<cv::Point2f> &corners, double &area)
  {
    // BGR -> HSV
    cv::Mat hsv;
    cv::cvtColor(bgr, hsv, cv::COLOR_BGR2HSV);

    // Red has two hue ranges (wraps around 0/180)
    cv::Mat mask1, mask2, mask;
    cv::inRange(hsv, cv::Scalar(h_low1_, s_min_, v_min_), 
                     cv::Scalar(h_high1_, 255, 255), mask1);
    cv::inRange(hsv, cv::Scalar(h_low2_, s_min_, v_min_), 
                     cv::Scalar(h_high2_, 255, 255), mask2);
    mask = mask1 | mask2;

    // Morphological cleanup
    cv::erode(mask, mask, cv::Mat(), cv::Point(-1,-1), 2);
    cv::dilate(mask, mask, cv::Mat(), cv::Point(-1,-1), 3);

    // Find contours
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

    if (contours.empty()) {
      ROS_WARN_THROTTLE(1.0, "No red region detected");
      return false;
    }

    // Find largest contour
    size_t best_idx = 0;
    double best_area = 0.0;
    for (size_t i = 0; i < contours.size(); i++) {
      double a = cv::contourArea(contours[i]);
      if (a > best_area) {
        best_area = a;
        best_idx = i;
      }
    }

    if (best_area < min_area_) {
      ROS_WARN_THROTTLE(1.0, "Red region too small: %.0f px²", best_area);
      return false;
    }
    area = best_area;

    // Get bounding rectangle corners
    cv::RotatedRect rect = cv::minAreaRect(contours[best_idx]);
    cv::Point2f rect_pts[4];
    rect.points(rect_pts);
    
    // Store the rotation angle for wz correction
    // OpenCV minAreaRect angle: [-90, 0) degrees
    // We want deviation from axis-aligned (0 or 90 degrees)
    double angle = rect.angle;
    // Normalize angle to [-45, 45] range (deviation from nearest axis)
    if (angle < -45.0) {
      angle += 90.0;
    }
    detected_angle_ = angle;  // Store for use in control law

    // Sort corners into consistent order: TL, TR, BR, BL (clockwise)
    std::vector<cv::Point2f> sorted = sortCornersClockwise(rect_pts, 4);
    
    // Use temporal tracking to maintain corner correspondence
    if (corners_initialized_ && prev_corners_.size() == 4) {
      corners = matchCornersToHistory(sorted, prev_corners_);
    } else {
      corners = sorted;
    }
    
    // Update history
    prev_corners_ = corners;
    corners_initialized_ = true;
    
    return true;
  }

  // ========================================
  // Match new corners to previous frame
  // ========================================
  std::vector<cv::Point2f> matchCornersToHistory(const std::vector<cv::Point2f>& new_corners,
                                                  const std::vector<cv::Point2f>& old_corners)
  {
    // Find the best matching permutation that minimizes total displacement
    std::vector<cv::Point2f> result = new_corners;
    double best_dist = 1e9;
    
    // Try all 4 rotations of the new corners
    for (int rot = 0; rot < 4; rot++) {
      double total_dist = 0;
      for (int i = 0; i < 4; i++) {
        cv::Point2f diff = new_corners[(i + rot) % 4] - old_corners[i];
        total_dist += std::sqrt(diff.x * diff.x + diff.y * diff.y);
      }
      
      if (total_dist < best_dist) {
        best_dist = total_dist;
        for (int i = 0; i < 4; i++) {
          result[i] = new_corners[(i + rot) % 4];
        }
      }
    }
    
    return result;
  }

  // ========================================
  // Sort corners consistently (TL, TR, BR, BL)
  // Use a more stable method based on position
  // ========================================
  std::vector<cv::Point2f> sortCornersClockwise(cv::Point2f* pts, int n)
  {
    // Compute centroid
    cv::Point2f center(0, 0);
    for (int i = 0; i < n; i++) {
      center += pts[i];
    }
    center *= (1.0f / n);

    // Categorize points as top/bottom and left/right relative to centroid
    std::vector<cv::Point2f> top_pts, bottom_pts;
    for (int i = 0; i < n; i++) {
      if (pts[i].y < center.y) {
        top_pts.push_back(pts[i]);
      } else {
        bottom_pts.push_back(pts[i]);
      }
    }

    // Sort top points by x (left to right)
    // Sort bottom points by x (right to left for clockwise)
    std::sort(top_pts.begin(), top_pts.end(), 
              [](const cv::Point2f& a, const cv::Point2f& b) { return a.x < b.x; });
    std::sort(bottom_pts.begin(), bottom_pts.end(), 
              [](const cv::Point2f& a, const cv::Point2f& b) { return a.x > b.x; });

    // Build result: TL, TR, BR, BL (clockwise)
    std::vector<cv::Point2f> result(4);
    
    // Handle edge cases where points might not split evenly
    if (top_pts.size() >= 2 && bottom_pts.size() >= 2) {
      result[0] = top_pts[0];     // TL - leftmost top
      result[1] = top_pts[1];     // TR - rightmost top
      result[2] = bottom_pts[0];  // BR - rightmost bottom
      result[3] = bottom_pts[1];  // BL - leftmost bottom
    } else {
      // Fallback: sort by angle
      std::vector<std::pair<float, int>> angle_idx;
      for (int i = 0; i < n; i++) {
        float angle = std::atan2(pts[i].y - center.y, pts[i].x - center.x);
        angle_idx.push_back({angle, i});
      }
      std::sort(angle_idx.begin(), angle_idx.end(),
                [](const auto& a, const auto& b) { return a.first < b.first; });
      
      // Find top-left (smallest x+y)
      int tl_idx = 0;
      float min_sum = 1e9;
      for (int i = 0; i < n; i++) {
        float sum = pts[angle_idx[i].second].x + pts[angle_idx[i].second].y;
        if (sum < min_sum) {
          min_sum = sum;
          tl_idx = i;
        }
      }
      
      for (int i = 0; i < 4; i++) {
        result[i] = pts[angle_idx[(tl_idx + i) % 4].second];
      }
    }

    return result;
  }

  // ========================================
  // Sample depth at a point
  // ========================================
  double sampleDepth(const cv::Mat &depth, const cv::Point2f &pt)
  {
    int x = static_cast<int>(std::round(pt.x));
    int y = static_cast<int>(std::round(pt.y));

    if (x < 0 || x >= depth.cols || y < 0 || y >= depth.rows) {
      return -1.0;
    }

    // Sample a small region and take median for robustness
    std::vector<float> samples;
    int radius = 5;
    for (int dy = -radius; dy <= radius; dy++) {
      for (int dx = -radius; dx <= radius; dx++) {
        int nx = x + dx;
        int ny = y + dy;
        if (nx >= 0 && nx < depth.cols && ny >= 0 && ny < depth.rows) {
          float d = depth.at<float>(ny, nx);
          if (std::isfinite(d) && d > 0.05 && d < 5.0) {
            samples.push_back(d);
          }
        }
      }
    }

    if (samples.empty()) return -1.0;

    // Return median
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
  }

  // ========================================
  // Compute pixel-space error for display
  // ========================================
  double computePixelError(const Eigen::VectorXd &e)
  {
    double sum = 0;
    for (int i = 0; i < 4; i++) {
      double ex_px = e(2*i) * fx_;
      double ey_px = e(2*i + 1) * fy_;
      sum += ex_px * ex_px + ey_px * ey_px;
    }
    return std::sqrt(sum / 4.0);  // RMS error in pixels
  }

  // ========================================
  // Publish twist command
  // ========================================
  void publishTwist(double vx, double vy, double vz, double wx, double wy, double wz)
  {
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
  }

  void publishZeroTwist()
  {
    publishTwist(0, 0, 0, 0, 0, 0);
  }

  // ========================================
  // Publish error for rqt_plot
  // ========================================
  void publishError(const Eigen::VectorXd &e, double err_px, double Z,
                    double vx, double vy, double vz, double wx, double wy, double wz,
                    double min_sv)
  {
    std_msgs::Float64MultiArray msg;
    msg.data.resize(12);
    msg.data[0] = err_px;           // RMS pixel error
    msg.data[1] = e(0) * fx_;       // Corner 0 x error (px)
    msg.data[2] = e(1) * fy_;       // Corner 0 y error (px)
    msg.data[3] = Z;                // Current depth
    msg.data[4] = vx;
    msg.data[5] = vy;
    msg.data[6] = vz;
    msg.data[7] = wx;
    msg.data[8] = wy;
    msg.data[9] = wz;
    msg.data[10] = converged_ ? 1.0 : 0.0;
    msg.data[11] = min_sv;          // Minimum singular value
    error_pub_.publish(msg);
  }

  // ========================================
  // Publish debug visualization
  // ========================================
  void publishDebugImage(const cv::Mat &color, 
                         const std::vector<cv::Point2f> &corners,
                         const cv::Point2f &centroid,
                         const Eigen::VectorXd &e,
                         double Z,
                         double err_px)
  {
    cv::Mat debug = color.clone();

    // Colors for corners
    std::vector<cv::Scalar> colors = {
      cv::Scalar(0, 0, 255),    // TL - Red
      cv::Scalar(0, 255, 0),    // TR - Green
      cv::Scalar(255, 0, 0),    // BR - Blue
      cv::Scalar(0, 255, 255)   // BL - Yellow
    };

    // Draw trajectory history
    for (int c = 0; c < 4; c++) {
      const auto &traj = trajectory_history_[c];
      for (size_t i = 1; i < traj.size(); i++) {
        double alpha = static_cast<double>(i) / traj.size();
        cv::Scalar col = colors[c] * alpha;
        cv::line(debug, traj[i-1], traj[i], col, 1, cv::LINE_AA);
      }
    }

    // Draw desired features (blue circles and square)
    for (int i = 0; i < 4; i++) {
      cv::circle(debug, s_star_pixels_[i], 10, cv::Scalar(255, 100, 0), 2);
      cv::line(debug, s_star_pixels_[i], s_star_pixels_[(i+1)%4], 
               cv::Scalar(255, 100, 0), 2, cv::LINE_AA);
    }
    cv::Point2f des_center(cx_, cy_);
    cv::drawMarker(debug, des_center, cv::Scalar(255, 100, 0), cv::MARKER_CROSS, 20, 2);

    // Draw current features
    for (int i = 0; i < 4; i++) {
      cv::circle(debug, corners[i], 6, colors[i], -1);
      cv::circle(debug, corners[i], 8, cv::Scalar(255, 255, 255), 2);
      cv::line(debug, corners[i], corners[(i+1)%4], cv::Scalar(0, 255, 0), 2, cv::LINE_AA);
      
      // Error vectors (orange)
      cv::line(debug, corners[i], s_star_pixels_[i], cv::Scalar(0, 165, 255), 1, cv::LINE_AA);
      
      // Labels
      char label[8];
      snprintf(label, sizeof(label), "P%d", i);
      cv::putText(debug, label, corners[i] + cv::Point2f(12, -8),
                  cv::FONT_HERSHEY_SIMPLEX, 0.4, cv::Scalar(255, 255, 255), 1);
    }

    // Draw centroid
    cv::circle(debug, centroid, 5, cv::Scalar(255, 0, 255), -1);

    // Info panel
    cv::rectangle(debug, cv::Point(5, 5), cv::Point(280, 210), cv::Scalar(0, 0, 0), -1);
    cv::rectangle(debug, cv::Point(5, 5), cv::Point(280, 210), cv::Scalar(100, 100, 100), 1);

    int y = 22;
    cv::Scalar txt_color = converged_ ? cv::Scalar(0, 255, 0) : cv::Scalar(0, 255, 255);
    
    cv::putText(debug, "4-Point IBVS (ViSP Formulation)", cv::Point(10, y),
                cv::FONT_HERSHEY_SIMPLEX, 0.5, txt_color, 1);
    y += 22;

    char buf[100];
    snprintf(buf, sizeof(buf), "max|e_axis|: %.1f px %s", err_px, converged_ ? "[CONVERGED]" : "");
    cv::putText(debug, buf, cv::Point(10, y), cv::FONT_HERSHEY_SIMPLEX, 0.5, txt_color, 1);
    y += 22;

    snprintf(buf, sizeof(buf), "Depth Z: %.3f m (des: %.2f)", Z, desired_depth_);
    cv::putText(debug, buf, cv::Point(10, y), cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(200, 200, 200), 1);
    y += 20;

    snprintf(buf, sizeof(buf), "Lambda: %.2f, Thresh: %.0f px", lambda_, conv_thresh_);
    cv::putText(debug, buf, cv::Point(10, y), cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(200, 200, 200), 1);
    y += 22;

    // Per-point error readout (all 8 components, pixels)
    for (int i = 0; i < 4; i++) {
      double ex = e(2*i)     * fx_;
      double ey = e(2*i + 1) * fy_;
      bool ok = (std::fabs(ex) < conv_thresh_) && (std::fabs(ey) < conv_thresh_);
      cv::Scalar pcol = ok ? cv::Scalar(0, 255, 0) : cv::Scalar(0, 200, 255);
      snprintf(buf, sizeof(buf), "p%d:(%+.1f,%+.1f)%s", i, ex, ey, ok ? " ok" : "");
      cv::putText(debug, buf, cv::Point(10, y), cv::FONT_HERSHEY_SIMPLEX, 0.42, pcol, 1);
      y += 18;
    }

    // Legend
    int lx = debug.cols - 120;
    cv::rectangle(debug, cv::Point(lx - 5, 5), cv::Point(debug.cols - 5, 95), cv::Scalar(0, 0, 0), -1);
    
    int ly = 20;
    cv::putText(debug, "Legend:", cv::Point(lx, ly), cv::FONT_HERSHEY_SIMPLEX, 0.4, cv::Scalar(200, 200, 200), 1);
    ly += 18;
    cv::circle(debug, cv::Point(lx + 8, ly - 4), 5, cv::Scalar(255, 100, 0), 2);
    cv::putText(debug, "s* (desired)", cv::Point(lx + 18, ly), cv::FONT_HERSHEY_SIMPLEX, 0.35, cv::Scalar(255, 100, 0), 1);
    ly += 16;
    cv::circle(debug, cv::Point(lx + 8, ly - 4), 5, cv::Scalar(0, 255, 0), -1);
    cv::putText(debug, "s (current)", cv::Point(lx + 18, ly), cv::FONT_HERSHEY_SIMPLEX, 0.35, cv::Scalar(0, 255, 0), 1);
    ly += 16;
    cv::line(debug, cv::Point(lx + 3, ly - 4), cv::Point(lx + 13, ly - 4), cv::Scalar(255, 0, 255), 2);
    cv::putText(debug, "trajectory", cv::Point(lx + 18, ly), cv::FONT_HERSHEY_SIMPLEX, 0.35, cv::Scalar(255, 0, 255), 1);
    ly += 16;
    cv::line(debug, cv::Point(lx + 3, ly - 4), cv::Point(lx + 13, ly - 4), cv::Scalar(0, 165, 255), 1);
    cv::putText(debug, "error", cv::Point(lx + 18, ly), cv::FONT_HERSHEY_SIMPLEX, 0.35, cv::Scalar(0, 165, 255), 1);

    // Publish
    sensor_msgs::ImagePtr msg = cv_bridge::CvImage(std_msgs::Header(), "bgr8", debug).toImageMsg();
    msg->header.stamp = ros::Time::now();
    debug_pub_.publish(msg);
  }

  void handleTargetLost()
  {
    target_lost_count_++;
    if (target_lost_count_ > max_lost_frames_) {
      publishZeroTwist();
    }
    ROS_WARN_THROTTLE(0.5, "Target lost (%d/%d)", target_lost_count_, max_lost_frames_);
  }

  static double clamp(double x, double limit)
  {
    return std::max(-limit, std::min(limit, x));
  }
};

int main(int argc, char **argv)
{
  ros::init(argc, argv, "ur5e_ibvs_4point");
  ros::NodeHandle nh("~");

  UR5eIBVS4Point node(nh);

  ros::spin();
  return 0;
}
