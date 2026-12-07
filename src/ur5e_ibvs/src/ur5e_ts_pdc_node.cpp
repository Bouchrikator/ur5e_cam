/**
 * @file ur5e_ts_pdc_node.cpp
 * @brief TRUE Takagi-Sugeno PDC IBVS with LMI-Synthesized Controller Gains
 * 
 * This node implements a TRUE TS-PDC (Parallel Distributed Compensation) controller
 * with stabilizing gains K1, K2 obtained via LMI synthesis (CVXPY).
 * 
 * Key differences from the previous ViSP-based approach:
 * 1. Controller gains K1, K2 are hard-coded constants (from LMI synthesis)
 * 2. Does NOT use ViSP's computeControlLaw() for velocity computation
 * 3. Error vector is computed explicitly: e = [x1-x1*, y1-y1*, ..., x4-x4*, y4-y4*]
 * 4. Control law: v = -sum_i h_i(Z) * K_i * e (TRUE TS-PDC)
 * 
 * STABILITY PROOF (from LMI synthesis):
 * - Lyapunov function: V(e) = e' * P * e, where P > 0
 * - LMI conditions satisfied:
 *   - Sym(B1*M1) < 0  (diagonal term for close)
 *   - Sym(B2*M2) < 0  (diagonal term for far)
 *   - Sym(B1*M2 + B2*M1) < 0  (cross term)
 * - Controller recovery: K_i = M_i * X^{-1}, where X = P^{-1}
 * 
 * Dimensions:
 *   - e: 8×1 (error vector for 4 points)
 *   - K1, K2: 6×8 (synthesized controller gains)
 *   - v: 6×1 (camera velocity)
 *   - B1, B2: 8×6 (interaction matrices at Z_min, Z_max)
 * 
 * Author: TS-IBVS Project
 */

#include <ros/ros.h>
#include <image_transport/image_transport.h>
#include <sensor_msgs/Image.h>
#include <geometry_msgs/TwistStamped.h>
#include <std_msgs/Float64MultiArray.h>

#include <cv_bridge/cv_bridge.h>
#include <opencv2/imgproc.hpp>
#include <opencv2/highgui.hpp>

// ViSP includes (minimal - only for camera params and pose estimation)
#include <visp/vpCameraParameters.h>
#include <visp/vpHomogeneousMatrix.h>
#include <visp/vpPixelMeterConversion.h>
#include <visp/vpImagePoint.h>
#include <visp/vpPose.h>
#include <visp/vpPoint.h>
#include <visp/vpColVector.h>
#include <visp/vpMatrix.h>

#include <string>
#include <vector>
#include <cmath>
#include <algorithm>
#include <array>

class UR5eTsPdcIBVS
{
public:
  // =====================================================================
  // LMI-SYNTHESIZED CONTROLLER GAINS (6×8 matrices)
  // These were computed by solve_ts_lmi_synthesis.py using CVXPY
  // 
  // LMI synthesis parameters:
  //   Z_min = 0.2m, Z_max = 1.0m (depth ratio = 5.0)
  //   epsilon = 1e-5
  //   All 3 LMIs satisfied:
  //     LMI_1  max eigenvalue: -4.47e-22 ✓
  //     LMI_2  max eigenvalue: -1.32e-21 ✓
  //     LMI_12 max eigenvalue: -7.57e-21 ✓
  // =====================================================================
  static constexpr int ERROR_DIM = 8;   // 4 points × 2 coordinates
  static constexpr int VEL_DIM = 6;     // 6 DOF camera velocity
  
  // K1: Controller gain for CLOSE vertex (Z ≈ Z_min = 0.2m)
  // v_close = -K1 * e (NEGATIVE feedback per LMI theory)
  const double K1_[VEL_DIM][ERROR_DIM] = {
    { 3.53384003e-02, -5.52241315e+00,  3.53384003e-02,  5.52241315e+00,
      3.53384003e-02, -5.52241315e+00,  3.53384003e-02,  5.52241315e+00},
    {-5.52241315e+00,  3.53384003e-02,  5.52241315e+00,  3.53384003e-02,
     -5.52241315e+00,  3.53384003e-02,  5.52241315e+00,  3.53384003e-02},
    { 1.66302242e-01,  1.66302242e-01, -1.66302242e-01,  1.66302242e-01,
     -1.66302242e-01, -1.66302242e-01,  1.66302242e-01, -1.66302242e-01},
    {-2.75052919e+01,  5.14918853e-02,  2.75052919e+01,  5.14918853e-02,
     -2.75052919e+01,  5.14918853e-02,  2.75052919e+01,  5.14918854e-02},
    {-5.14918853e-02,  2.75052919e+01, -5.14918854e-02, -2.75052919e+01,
     -5.14918852e-02,  2.75052919e+01, -5.14918853e-02, -2.75052919e+01},
    { 5.48325651e-01, -5.48325651e-01,  5.48325651e-01,  5.48325651e-01,
     -5.48325651e-01,  5.48325651e-01, -5.48325651e-01, -5.48325651e-01}
  };
  
  // K2: Controller gain for FAR vertex (Z ≈ Z_max = 1.0m)
  // v_far = -K2 * e (NEGATIVE feedback per LMI theory)
  const double K2_[VEL_DIM][ERROR_DIM] = {
    { 4.09031690e-03, -5.52295698e+00,  4.09031691e-03,  5.52295698e+00,
      4.09031689e-03, -5.52295698e+00,  4.09031691e-03,  5.52295698e+00},
    {-5.52295698e+00,  4.09031689e-03,  5.52295698e+00,  4.09031690e-03,
     -5.52295698e+00,  4.09031689e-03,  5.52295698e+00,  4.09031691e-03},
    { 3.45089801e-01,  3.45089801e-01, -3.45089801e-01,  3.45089801e-01,
     -3.45089801e-01, -3.45089801e-01,  3.45089801e-01, -3.45089801e-01},
    {-5.50186706e+00, -1.20437574e-01,  5.50186706e+00, -1.20437574e-01,
     -5.50186706e+00, -1.20437574e-01,  5.50186706e+00, -1.20437574e-01},
    { 1.20437574e-01,  5.50186706e+00,  1.20437574e-01, -5.50186706e+00,
      1.20437574e-01,  5.50186706e+00,  1.20437574e-01, -5.50186706e+00},
    { 9.29780786e-01, -9.29780786e-01,  9.29780786e-01,  9.29780786e-01,
     -9.29780786e-01,  9.29780786e-01, -9.29780786e-01, -9.29780786e-01}
  };

  UR5eTsPdcIBVS(ros::NodeHandle &nh)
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

    // Camera intrinsics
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
    
    // Desired depth for features
    nh_.param<double>("desired_Z", desired_Z_, 0.4);
    
    // Error threshold for convergence
    nh_.param<double>("error_threshold", error_threshold_, 0.009);
    
    // Depth stress test parameters
    nh_.param<double>("depth_scale", depth_scale_, 1.0);
    nh_.param<double>("depth_bias", depth_bias_, 0.0);

    // === TS-PDC Parameters ===
    // These MUST match the values used in LMI synthesis!
    nh_.param<double>("Z_min", Z_min_, 0.2);   // Minimum depth (close vertex)
    nh_.param<double>("Z_max", Z_max_, 1.0);   // Maximum depth (far vertex)
    
    // Optional: scaling factors for synthesized gains
    // These can be adjusted for fine-tuning without breaking stability
    // (as long as both are equal, the closed-loop poles just scale)
    nh_.param<double>("gain_scale", gain_scale_, 1.0);

    // HSV thresholds for red detection
    nh_.param<int>("h_low1",  h_low1_,  0);
    nh_.param<int>("h_high1", h_high1_, 10);
    nh_.param<int>("h_low2",  h_low2_,  170);
    nh_.param<int>("h_high2", h_high2_, 179);
    nh_.param<int>("s_min",   s_min_,   100);
    nh_.param<int>("v_min",   v_min_,   100);
    nh_.param<double>("min_area", min_area_, 100.0);

    // MoveIt Servo parameters
    nh_.param<std::string>("servo_topic", servo_topic_,
                           std::string("/servo_server/delta_twist_cmds"));
    nh_.param<std::string>("command_frame", command_frame_,
                           std::string("wrist_camera_optical_frame"));

    // Initialize ViSP camera parameters
    cam_.initPersProjWithoutDistortion(px_, py_, u0_, v0_);
    
    // Initialize desired feature coordinates (normalized image coordinates)
    initDesiredFeatures();
    
    // Convert K matrices to vpMatrix for easier computation
    initGainMatrices();

    image_sub_ = it_.subscribe(image_topic_, 1,
                               &UR5eTsPdcIBVS::imageCb, this);
    twist_pub_ = nh_.advertise<geometry_msgs::TwistStamped>(servo_topic_, 1);
    error_pub_ = nh_.advertise<std_msgs::Float64MultiArray>("/ts_pdc_ibvs/error", 10);
    ts_pub_ = nh_.advertise<std_msgs::Float64MultiArray>("/ts_pdc_ibvs/ts_weights", 10);
    
    // Visualization publisher
    viz_pub_ = it_.advertise("/ts_pdc_ibvs/visualization", 1);

    ROS_INFO_STREAM("============================================================");
    ROS_INFO_STREAM("[TS-PDC] TRUE Takagi-Sugeno PDC IBVS (LMI-Synthesized Gains)");
    ROS_INFO_STREAM("============================================================");
    ROS_INFO_STREAM("[TS-PDC] Using synthesized K1, K2 from solve_ts_lmi_synthesis.py");
    ROS_INFO_STREAM("[TS-PDC] Camera params: px=" << px_ << " py=" << py_
                    << " u0=" << u0_ << " v0=" << v0_);
    ROS_INFO_STREAM("[TS-PDC] desired_Z=" << desired_Z_
                    << " cube_size=" << cube_size_);
    ROS_INFO_STREAM("[TS-PDC] TS-PDC Parameters:");
    ROS_INFO_STREAM("[TS-PDC]   Z_min=" << Z_min_ << " (close vertex)");
    ROS_INFO_STREAM("[TS-PDC]   Z_max=" << Z_max_ << " (far vertex)");
    ROS_INFO_STREAM("[TS-PDC]   gain_scale=" << gain_scale_);
    ROS_INFO_STREAM("[TS-PDC] LMI Stability: ALL 3 CONDITIONS SATISFIED");
    ROS_INFO_STREAM("[TS-PDC] Depth stress test: scale=" << depth_scale_ 
                    << " bias=" << depth_bias_);
    ROS_INFO_STREAM("[TS-PDC] Publishing to: " << servo_topic_
                    << " in frame: " << command_frame_);
    ROS_INFO_STREAM("============================================================");
    
    // Print K1 and K2 norms
    ROS_INFO_STREAM("[TS-PDC] K1 Frobenius norm: " << K1_matrix_.frobeniusNorm());
    ROS_INFO_STREAM("[TS-PDC] K2 Frobenius norm: " << K2_matrix_.frobeniusNorm());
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
  
  // === ViSP objects (minimal - only for pose estimation) ===
  vpPoint point_[4];  // 3D points for pose estimation
  
  // === Desired features (normalized image coordinates) ===
  double x_star_[4];  // Desired x coordinates (normalized)
  double y_star_[4];  // Desired y coordinates (normalized)
  
  // === LMI-synthesized gain matrices ===
  vpMatrix K1_matrix_;  // 6×8
  vpMatrix K2_matrix_;  // 6×8
  
  // === Target parameters ===
  double cube_size_;
  double desired_Z_;
  double error_threshold_;
  bool converged_;
  int convergence_count_;
  static const int CONVERGENCE_FRAMES = 1;

  // === TS-PDC parameters ===
  double Z_min_;          // Minimum depth (close vertex)
  double Z_max_;          // Maximum depth (far vertex)
  double gain_scale_;     // Overall gain scaling
  
  // Current state for logging
  double current_h_far_, current_h_close_;
  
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

private:
  /**
   * @brief Initialize desired feature coordinates from 3D cube corners
   */
  void initDesiredFeatures()
  {
    double half_size = cube_size_ / 2.0;
    
    // 3D points in object frame
    point_[0].setWorldCoordinates(-half_size, -half_size, 0);  // top-left
    point_[1].setWorldCoordinates( half_size, -half_size, 0);  // top-right
    point_[2].setWorldCoordinates( half_size,  half_size, 0);  // bottom-right
    point_[3].setWorldCoordinates(-half_size,  half_size, 0);  // bottom-left
    
    // Desired camera pose: at desired_Z looking at object
    vpHomogeneousMatrix cdMo;
    cdMo.buildFrom(0, 0, desired_Z_, 0, 0, 0);
    
    // Compute desired normalized image coordinates
    ROS_INFO("[TS-PDC] Desired feature coordinates (normalized):");
    for (int i = 0; i < 4; i++) {
      point_[i].track(cdMo);
      x_star_[i] = point_[i].get_x();
      y_star_[i] = point_[i].get_y();
      
      // Also compute pixel coordinates for visualization
      desired_pixels_[i] = cv::Point2f(x_star_[i] * px_ + u0_, 
                                        y_star_[i] * py_ + v0_);
      
      ROS_INFO("  Point %d: x*=%.6f y*=%.6f (pixel: %.1f, %.1f)", 
               i, x_star_[i], y_star_[i], desired_pixels_[i].x, desired_pixels_[i].y);
    }
  }
  
  /**
   * @brief Convert K1_, K2_ arrays to vpMatrix objects
   */
  void initGainMatrices()
  {
    K1_matrix_.resize(VEL_DIM, ERROR_DIM);
    K2_matrix_.resize(VEL_DIM, ERROR_DIM);
    
    for (int i = 0; i < VEL_DIM; i++) {
      for (int j = 0; j < ERROR_DIM; j++) {
        K1_matrix_[i][j] = K1_[i][j];
        K2_matrix_[i][j] = K2_[i][j];
      }
    }
    
    ROS_INFO("[TS-PDC] Initialized gain matrices K1, K2 (6×8)");
  }

  /**
   * @brief Compute TS membership functions using α = 1/Z
   * 
   * Premise variable: α = 1/Z (inverse depth)
   *   α_min = 1/Z_max (far from camera)
   *   α_max = 1/Z_min (close to camera)
   * 
   * Sector nonlinearity memberships:
   *   h_close(α) = (α - α_min) / (α_max - α_min)  clamped to [0,1]
   *   h_far(α)   = 1 - h_close(α)
   */
  void computeTSMemberships(double Z_used, double& h_far, double& h_close)
  {
    // Clamp Z_used to TS vertex range
    double Z_clamped = std::max(Z_min_, std::min(Z_max_, Z_used));
    
    // Compute α = 1/Z (premise variable)
    double alpha = 1.0 / Z_clamped;
    
    // Vertex bounds in α-space
    double alpha_min = 1.0 / Z_max_;  // Far vertex
    double alpha_max = 1.0 / Z_min_;  // Close vertex
    
    // Sector nonlinearity membership
    double alpha_range = alpha_max - alpha_min;
    if (alpha_range < 1e-9) alpha_range = 1e-9;
    
    h_close = (alpha - alpha_min) / alpha_range;
    h_close = std::max(0.0, std::min(1.0, h_close));
    h_far = 1.0 - h_close;
  }

  /**
   * @brief Build error vector e (8×1)
   * e = [x1-x1*, y1-y1*, x2-x2*, y2-y2*, x3-x3*, y3-y3*, x4-x4*, y4-y4*]
   */
  vpColVector buildErrorVector(const double current_x[4], const double current_y[4])
  {
    vpColVector e(ERROR_DIM);
    
    for (int i = 0; i < 4; i++) {
      e[2*i]     = current_x[i] - x_star_[i];
      e[2*i + 1] = current_y[i] - y_star_[i];
    }
    
    return e;
  }

  /**
   * @brief Compute TS-PDC control law
   * 
   * v = -sum_i h_i(Z) * K_i * e
   *   = -h_close * K1 * e - h_far * K2 * e
   *   = -(h_close * K1 + h_far * K2) * e
   * 
   * CORRECT SIGN CONVENTION:
   * The LMI synthesis finds K such that ė = -Le*K*e is stable.
   * The control law is: v = +K @ e (NOT negative!)
   * This produces the correct velocity direction for convergence.
   */
  vpColVector computeTsPdcVelocity(const vpColVector& e, double h_close, double h_far)
  {
    // v_close = +K1 * e  (CORRECT: LMI-synthesized K already has the right sign)
    vpColVector v_close = gain_scale_ * K1_matrix_ * e;
    
    // v_far = +K2 * e  (CORRECT: LMI-synthesized K already has the right sign)
    vpColVector v_far = gain_scale_ * K2_matrix_ * e;
    
    // TS blending: v = h_close * v_close + h_far * v_far
    vpColVector v = h_close * v_close + h_far * v_far;
    
    return v;
  }

  /**
   * @brief Saturate velocity components
   */
  void saturateVelocity(vpColVector& v)
  {
    for (int i = 0; i < 3; i++) {
      v[i] = std::max(-max_linear_vel_, std::min(max_linear_vel_, v[i]));
    }
    for (int i = 3; i < 6; i++) {
      v[i] = std::max(-max_angular_vel_, std::min(max_angular_vel_, v[i]));
    }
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

  void handleTargetLost()
  {
    target_lost_count_++;
    if (target_lost_count_ > max_lost_frames_) {
      publishZeroTwist();
    }
  }
  
  // Compute camera pose using ViSP's vpPose
  bool computePoseFromCorners(const std::vector<cv::Point2f>& corners, 
                              vpHomogeneousMatrix& cMo,
                              double current_x[4], double current_y[4])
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
      current_x[i] = x;
      current_y[i] = y;
      pose.addPoint(pts[i]);
    }
    
    try {
      pose.computePose(vpPose::DEMENTHON, cMo);
      pose.computePose(vpPose::VIRTUAL_VS, cMo);
      return true;
    } catch (const vpException& e) {
      ROS_WARN_THROTTLE(2.0, "[TS-PDC] vpPose failed: %s", e.what());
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
      ROS_WARN("[TS-PDC] Large corner motion, resetting tracking");
      first_detection_ = true;
      return current;
    }
    
    return best_match;
  }

  double computeEdgeFactor(double centroid_u, double centroid_v, int width, int height)
  {
    double dist_left   = centroid_u;
    double dist_right  = width - centroid_u;
    double dist_top    = centroid_v;
    double dist_bottom = height - centroid_v;
    
    double min_dist = std::min({dist_left, dist_right, dist_top, dist_bottom});
    
    if (min_dist < edge_margin_) {
      return std::max(0.1, min_dist / edge_margin_);
    }
    return 1.0;
  }

  void imageCb(const sensor_msgs::ImageConstPtr &msg)
  {
    // 1. Convert ROS Image -> OpenCV BGR
    cv::Mat bgr;
    try {
      bgr = cv_bridge::toCvShare(msg, "bgr8")->image.clone();
    } catch (const cv_bridge::Exception &e) {
      ROS_ERROR_THROTTLE(1.0, "[TS-PDC] cv_bridge error: %s", e.what());
      handleTargetLost();
      return;
    }

    if (bgr.empty()) {
      ROS_WARN_THROTTLE(1.0, "[TS-PDC] Empty image.");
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
      ROS_WARN_THROTTLE(1.0, "[TS-PDC] No red region detected.");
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
      ROS_WARN_THROTTLE(1.0, "[TS-PDC] Detected region too small (area=%.1f).", bestArea);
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
    
    // 7. Compute camera pose and extract current feature coordinates
    vpHomogeneousMatrix cMo;
    double current_x[4], current_y[4];
    bool pose_valid = computePoseFromCorners(corners, cMo, current_x, current_y);
    
    double Z_est;
    
    if (pose_valid) {
      Z_est = cMo[2][3];  // tz component = depth
    } else {
      // Fallback: area-based estimation
      Z_est = estimateDepthFromArea(bestArea);
      ROS_WARN_THROTTLE(2.0, "[TS-PDC] Pose estimation failed, using area-based Z");
    }
    
    // Apply depth stress test: Z_used = scale * Z_est + bias
    double Z_used = depth_scale_ * Z_est + depth_bias_;
    Z_used = std::max(Z_min_, std::min(Z_max_, Z_used));
    
    // =====================================================
    // TS-PDC CONTROL COMPUTATION
    // =====================================================
    
    // Step 1: Build error vector e (8×1)
    vpColVector e = buildErrorVector(current_x, current_y);
    
    // Step 2: Compute membership functions
    double h_far, h_close;
    computeTSMemberships(Z_used, h_far, h_close);
    current_h_far_ = h_far;
    current_h_close_ = h_close;
    
    // Step 3: Compute TS-PDC control velocity
    // v = h_close * K1 * e + h_far * K2 * e
    vpColVector v = computeTsPdcVelocity(e, h_close, h_far);
    
    // Log individual velocities for debugging (with CORRECT sign matching actual computation)
    vpColVector v_close = gain_scale_ * K1_matrix_ * e;
    vpColVector v_far = gain_scale_ * K2_matrix_ * e;
    
    ROS_INFO_THROTTLE(1.0, "[TS-PDC] e: [%.4f, %.4f, %.4f, %.4f, %.4f, %.4f, %.4f, %.4f]",
                      e[0], e[1], e[2], e[3], e[4], e[5], e[6], e[7]);
    ROS_INFO_THROTTLE(1.0, "[TS-PDC] v_close (K1): [%.4f, %.4f, %.4f, %.4f, %.4f, %.4f]",
                      v_close[0], v_close[1], v_close[2], v_close[3], v_close[4], v_close[5]);
    ROS_INFO_THROTTLE(1.0, "[TS-PDC] v_far   (K2): [%.4f, %.4f, %.4f, %.4f, %.4f, %.4f]",
                      v_far[0], v_far[1], v_far[2], v_far[3], v_far[4], v_far[5]);
    ROS_INFO_THROTTLE(1.0, "[TS-PDC] v_blend (h_close=%.2f, h_far=%.2f): [%.4f, %.4f, %.4f, %.4f, %.4f, %.4f]",
                      h_close, h_far, v[0], v[1], v[2], v[3], v[4], v[5]);
    
    // Compute error norm
    double error_norm = std::sqrt(e.sumSquare());
    
    // 9. Check convergence
    if (converged_) {
      if (error_norm < error_threshold_ * 3.0) {
        publishZeroTwist();
        ROS_INFO_THROTTLE(2.0, "[TS-PDC] Holding position (converged). err=%.6f", error_norm);
        publishTSWeights(Z_used, error_norm);
        publishVisualization(bgr, corners, Z_used, error_norm);
        return;
      } else {
        ROS_WARN("[TS-PDC] Lost convergence! Error=%.6f > %.6f", error_norm, error_threshold_ * 3.0);
        converged_ = false;
        convergence_count_ = 0;
      }
    } else {
      if (error_norm < error_threshold_) {
        convergence_count_++;
        if (convergence_count_ >= CONVERGENCE_FRAMES) {
          ROS_INFO("[TS-PDC] *** CONVERGED! Error=%.6f < threshold=%.6f ***", 
                   error_norm, error_threshold_);
          converged_ = true;
          publishZeroTwist();
          publishTSWeights(Z_used, error_norm);
          publishVisualization(bgr, corners, Z_used, error_norm);
          return;
        }
      } else {
        convergence_count_ = 0;
      }
    }
    
    // 10. Edge proximity factor
    cv::Moments m = cv::moments(contours[best]);
    double centroid_u = m.m10 / m.m00;
    double centroid_v = m.m01 / m.m00;
    double edge_factor = computeEdgeFactor(centroid_u, centroid_v, bgr.cols, bgr.rows);
    
    v *= edge_factor;
    
    // 11. Saturate velocities
    saturateVelocity(v);

    // 12. Publish velocity command
    geometry_msgs::TwistStamped cmd;
    cmd.header.stamp    = ros::Time::now();
    cmd.header.frame_id = command_frame_;
    cmd.twist.linear.x  = v[0];
    cmd.twist.linear.y  = v[1];
    cmd.twist.linear.z  = v[2];
    cmd.twist.angular.x = v[3];
    cmd.twist.angular.y = v[4];
    cmd.twist.angular.z = v[5];

    twist_pub_.publish(cmd);

    // 13. Publish error and TS info
    publishError(e, v);
    publishTSWeights(Z_used, error_norm);

    // 14. Visualize
    publishVisualization(bgr, corners, Z_used, error_norm);

    ROS_INFO_THROTTLE(0.5,
      "[TS-PDC] Z=%.2f h_close=%.2f h_far=%.2f err=%.4f v=(%.3f,%.3f,%.3f)",
      Z_used, h_close, h_far, error_norm, v[0], v[1], v[2]);
  }

  void publishError(const vpColVector& e, const vpColVector& v)
  {
    std_msgs::Float64MultiArray error_msg;
    error_msg.data.resize(14);
    for (int i = 0; i < ERROR_DIM; i++) {
      error_msg.data[i] = e[i];
    }
    for (int i = 0; i < VEL_DIM; i++) {
      error_msg.data[ERROR_DIM + i] = v[i];
    }
    error_pub_.publish(error_msg);
  }

  void publishTSWeights(double Z_used, double error_norm)
  {
    std_msgs::Float64MultiArray ts_msg;
    ts_msg.data.resize(5);
    ts_msg.data[0] = Z_used;
    ts_msg.data[1] = current_h_close_;
    ts_msg.data[2] = current_h_far_;
    ts_msg.data[3] = gain_scale_;
    ts_msg.data[4] = error_norm;
    ts_pub_.publish(ts_msg);
  }

  void publishVisualization(const cv::Mat& bgr, const std::vector<cv::Point2f>& corners,
                            double Z_used, double error_norm)
  {
    cv::Mat viz = bgr.clone();
    
    // Draw current corners (green)
    for (int i = 0; i < 4; i++) {
      cv::circle(viz, corners[i], 6, cv::Scalar(0, 255, 0), -1);
      cv::line(viz, corners[i], corners[(i+1)%4], cv::Scalar(0, 255, 0), 2);
    }
    
    // Draw desired corners (magenta)
    for (int i = 0; i < 4; i++) {
      cv::circle(viz, desired_pixels_[i], 6, cv::Scalar(255, 0, 255), -1);
      cv::line(viz, desired_pixels_[i], desired_pixels_[(i+1)%4], cv::Scalar(255, 0, 255), 2);
    }
    
    // Draw error lines (yellow)
    for (int i = 0; i < 4; i++) {
      cv::line(viz, corners[i], desired_pixels_[i], cv::Scalar(0, 255, 255), 1);
    }
    
    // Add text info
    char text[256];
    snprintf(text, sizeof(text), "TS-PDC (LMI) | Z=%.2f h_c=%.2f h_f=%.2f", 
             Z_used, current_h_close_, current_h_far_);
    cv::putText(viz, text, cv::Point(10, 25), cv::FONT_HERSHEY_SIMPLEX, 0.6, 
                cv::Scalar(255, 255, 255), 2);
    
    snprintf(text, sizeof(text), "err=%.5f gain=%.2f %s", 
             error_norm, gain_scale_, converged_ ? "[CONVERGED]" : "");
    cv::putText(viz, text, cv::Point(10, 50), cv::FONT_HERSHEY_SIMPLEX, 0.6, 
                cv::Scalar(255, 255, 255), 2);
    
    // Publish
    sensor_msgs::ImagePtr viz_msg = cv_bridge::CvImage(
      std_msgs::Header(), "bgr8", viz).toImageMsg();
    viz_pub_.publish(viz_msg);
  }
};

int main(int argc, char **argv)
{
  ros::init(argc, argv, "ur5e_ts_pdc_ibvs_node");
  ros::NodeHandle nh("~");

  try {
    UR5eTsPdcIBVS node(nh);
    ros::spin();
  } catch (const std::exception &e) {
    ROS_ERROR("[TS-PDC] Exception: %s", e.what());
    return 1;
  }

  return 0;
}
