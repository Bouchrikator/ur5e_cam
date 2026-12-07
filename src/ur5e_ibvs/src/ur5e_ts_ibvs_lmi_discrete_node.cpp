/**
 * @file ur5e_ts_ibvs_lmi_discrete_node.cpp
 * @brief Takagi-Sugeno PDC IBVS with LMI-Designed Gains (Chaumette Reduced Error) - DISCRETE TIME
 *
 * THEORETICAL FOUNDATION:
 * =======================
 * This node implements TS-PDC visual servoing with PROVABLE stability via LMIs
 * using a DISCRETE-TIME formulation (Tanaka & Wang, 2001).
 * 
 * Key insight (Chaumette 2006): For k=4 points (8 features), LMI design on the raw
 * error e ∈ R^8 is INFEASIBLE because the interaction matrix L_e ∈ R^{8×6} has
 * rank ≤ 6, leaving 2+ uncontrollable modes.
 *
 * SOLUTION: Use Chaumette's "reduced error" for k>6:
 *   x = L̂_e^+ @ e ∈ R^6
 * where L̂_e = L_e(s*, Z0) is constant.
 *
 * DISCRETE-TIME TS MODEL (2 rules, sampling period T_s):
 *   x(k+1) = x(k) + T_s @ (h_far @ B1 + h_close @ B2) @ u(k)
 *
 * Equivalently in standard TS form:
 *   x(k+1) = Σ h_i(z(k)) @ (A_i @ x(k) + B_di @ u(k))
 *   where A_i = I (identity), B_di = T_s @ B_i
 *
 * PDC CONTROL:
 *   u(k) = -(h_far @ F1 + h_close @ F2) @ x(k)
 *
 * CLOSED-LOOP (discrete):
 *   x(k+1) = Σ_i Σ_j h_i @ h_j @ G_ij @ x(k)
 *   where G_ij = I - T_s @ B_i @ F_j
 *
 * STABILITY (Tanaka & Wang, Theorem - Discrete Case):
 *   Guaranteed by solving discrete LMI conditions:
 *     G_ii^T @ P @ G_ii - P < 0   for all i
 *     ((G_ij + G_ji)/2)^T @ P @ ((G_ij + G_ji)/2) - P < 0   for i < j
 *   where P > 0 is the common Lyapunov matrix.
 *
 * LYAPUNOV FUNCTION:
 *   V(k) = x(k)^T @ P @ x(k) > 0
 *   ΔV(k) = V(k+1) - V(k) < 0   (guaranteed by discrete LMIs)
 *
 * @author Generated for UR5e IBVS Project
 * @date 2026
 */

#include <ros/ros.h>
#include <image_transport/image_transport.h>
#include <sensor_msgs/Image.h>
#include <sensor_msgs/CameraInfo.h>
#include <geometry_msgs/TwistStamped.h>
#include <geometry_msgs/Vector3Stamped.h>
#include <geometry_msgs/TransformStamped.h>
#include <std_msgs/Float64MultiArray.h>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>
#include <tf2_geometry_msgs/tf2_geometry_msgs.h>

#include <cv_bridge/cv_bridge.h>
#include <opencv2/imgproc.hpp>
#include <opencv2/highgui.hpp>

#include <visp/vpCameraParameters.h>
#include <visp/vpFeaturePoint.h>
#include <visp/vpFeatureBuilder.h>
#include <visp/vpPoint.h>
#include <visp/vpHomogeneousMatrix.h>
#include <visp/vpPixelMeterConversion.h>
#include <visp/vpImagePoint.h>
#include <visp/vpPose.h>
#include <visp/vpMatrix.h>
#include <visp/vpColVector.h>

#include <Eigen/Dense>

#include <string>
#include <vector>
#include <cmath>
#include <algorithm>
#include <fstream>
#include <mutex>
#include <sensor_msgs/image_encodings.h>

#include "ur5e_ibvs/data_recorder.h"

/**
 * @class UR5eTSIBVSLMIDiscrete
 * @brief Discrete-Time TS-PDC IBVS Controller with LMI-designed gains and Chaumette reduced error
 */
class UR5eTSIBVSLMIDiscrete
{
public:
  UR5eTSIBVSLMIDiscrete(ros::NodeHandle& nh)
    : nh_(nh),
      it_(nh_),
      target_lost_count_(0),
      first_detection_(true),
      converged_(false),
      convergence_count_(0),
      prev_x_(Eigen::VectorXd::Zero(6)),
      prev_time_(0.0),
      lyap_V_prev_(0.0),
      delta_V_filtered_(0.0),
      first_lyapunov_(true)
  {
    // =============================================
    // LOAD PARAMETERS
    // =============================================
    
    // Image and servo topics
    nh_.param<std::string>("image_topic", image_topic_,
                           "/myur5e/wrist_camera/wrist_image_raw");
    nh_.param<std::string>("servo_topic", servo_topic_,
                           "/servo_server/delta_twist_cmds");
    nh_.param<std::string>("command_frame", command_frame_,
                           "wrist_camera_optical_frame");
    // Optional output frame: if non-empty and different from command_frame_,
    // the twist is rotated from command_frame_ into output_frame_ via TF
    // before publishing. Needed by moveit_servo, which requires the published
    // header.frame_id to be a URDF link (e.g. tool0).
    nh_.param<std::string>("output_frame", output_frame_, "");
    tf_listener_ptr_.reset(new tf2_ros::TransformListener(tf_buffer_));

    // Camera intrinsics
    nh_.param<double>("cam_px", px_, 554.254691191187);
    nh_.param<double>("cam_py", py_, 554.254691191187);
    nh_.param<double>("cam_u0", u0_, 320.5);
    nh_.param<double>("cam_v0", v0_, 240.5);
    
    // Target parameters
    nh_.param<double>("cube_size", cube_size_, 0.05);
    // Allow rectangular targets (e.g. a non-square red sticker on a face).
    // If cube_size_x / cube_size_y are not set, fall back to cube_size for
    // backward compatibility.
    nh_.param<double>("cube_size_x", cube_size_x_, cube_size_);
    nh_.param<double>("cube_size_y", cube_size_y_, cube_size_);
    nh_.param<double>("desired_Z", desired_Z_, 0.4);
    nh_.param<double>("error_threshold", error_threshold_, 0.005);
    // Per-point, per-axis pixel convergence: EVERY one of the 8 errors (ex,ey
    // for the 4 points) must be below this many pixels. Shared criterion with
    // the classic and QMM controllers for a fair comparison.
    nh_.param<double>("convergence_threshold_px", conv_thresh_px_, 3.0);
    nh_.param<int>("convergence_frames", convergence_frames_, 1);
    
    // Velocity limits
    nh_.param<double>("max_linear_vel", max_linear_vel_, 0.1);
    nh_.param<double>("max_angular_vel", max_angular_vel_, 0.3);

    // Runtime gain multiplier (does NOT touch F1/F2 from the YAML).
    // 1.0 = use the LMI-solved gains as-is. >1.0 = faster but may break
    // the offline stability proof — use small steps (e.g. 2, 5, 10).
    nh_.param<double>("gain_scale", gain_scale_, 1.0);
    
    // Lyapunov EMA filter (0.05 = heavy smoothing, 1.0 = no filter)
    nh_.param<double>("lyapunov_ema_alpha", lyapunov_ema_alpha_, 0.05);
    
    // Target tracking
    nh_.param<int>("max_lost_frames", max_lost_frames_, 10);
    nh_.param<double>("edge_margin", edge_margin_, 50.0);
    
    // TS Depth bounds
    nh_.param<double>("Z0", Z0_, 0.5);       // Nominal depth for L_hat
    nh_.param<double>("Z_min", Z_min_, 0.2); // Close vertex
    nh_.param<double>("Z_max", Z_max_, 1.0); // Far vertex

    // Discrete-time sampling period
    nh_.param<double>("Ts", Ts_, 0.033);  // Default ~30Hz

    // HSV thresholds for red detection
    nh_.param<int>("h_low1", h_low1_, 0);
    nh_.param<int>("h_high1", h_high1_, 10);
    nh_.param<int>("h_low2", h_low2_, 170);
    nh_.param<int>("h_high2", h_high2_, 179);
    nh_.param<int>("s_min", s_min_, 100);
    nh_.param<int>("v_min", v_min_, 100);
    nh_.param<double>("min_area", min_area_, 100.0);

    // Optional: pull intrinsics from a camera_info topic (e.g. RealSense's
    // /camera/color/camera_info). When set, fx/fy/cx/cy from the first
    // received CameraInfo override the cam_px/py/u0/v0 fallbacks above.
    std::string camera_info_topic;
    nh_.param<std::string>("camera_info_topic", camera_info_topic, "");
    nh_.param<double>("camera_info_timeout", camera_info_timeout_, 5.0);
    if (!camera_info_topic.empty()) {
      tryUpdateIntrinsicsFromTopic(camera_info_topic);
    }

    // Initialize ViSP camera parameters
    cam_.initPersProjWithoutDistortion(px_, py_, u0_, v0_);

    // =============================================
    // COMPUTE CONSTANT MATRICES
    // =============================================
    initializeMatrices();
    
    // =============================================
    // LOAD OR COMPUTE LMI GAINS
    // =============================================
    std::string gains_file;
    nh_.param<std::string>("gains_file", gains_file, "");
    
    if (!gains_file.empty() && loadGainsFromYAML(gains_file)) {
      ROS_INFO("[TS-IBVS-LMI-D] Loaded LMI gains from: %s", gains_file.c_str());
    } else {
      ROS_WARN("[TS-IBVS-LMI-D] Using default gains (may not be LMI-optimal)");
      setDefaultGains();
    }
    
    // =============================================
    // VERIFY STABILITY AT STARTUP
    // =============================================
    verifyStabilityOffline();

    // =============================================
    // SETUP ROS PUBLISHERS/SUBSCRIBERS
    // =============================================
    
    image_sub_ = it_.subscribe(image_topic_, 1, &UR5eTSIBVSLMIDiscrete::imageCb, this);
    twist_pub_ = nh_.advertise<geometry_msgs::TwistStamped>(servo_topic_, 1);

    // Optional D435 depth subscription. When a frame is available, the
    // centroid pixel's depth is used as Z (instead of the PnP cMo[2][3]).
    std::string depth_topic;
    nh_.param<std::string>("depth_topic", depth_topic,
                           std::string("/camera/aligned_depth_to_color/image_raw"));
    nh_.param<int>("depth_window", depth_window_, 4);   // (2*w+1)^2 patch
    nh_.param<double>("depth_min", depth_min_, 0.05);
    nh_.param<double>("depth_max", depth_max_, 5.0);
    nh_.param<bool>("use_depth_for_Z", use_depth_for_Z_, true);
    if (use_depth_for_Z_ && !depth_topic.empty()) {
      depth_sub_ = nh_.subscribe(depth_topic, 1,
                                 &UR5eTSIBVSLMIDiscrete::depthCb, this);
      ROS_INFO_STREAM("[TS-IBVS-LMI-D] Subscribing to depth topic: " << depth_topic
                      << " (window=" << depth_window_ << ")");
    }
    
    // Debug/visualization publishers
    error_pub_ = nh_.advertise<std_msgs::Float64MultiArray>("/ts_ibvs_lmi_discrete/error", 10);
    reduced_state_pub_ = nh_.advertise<std_msgs::Float64MultiArray>("/ts_ibvs_lmi_discrete/reduced_state", 10);
    ts_pub_ = nh_.advertise<std_msgs::Float64MultiArray>("/ts_ibvs_lmi_discrete/ts_weights", 10);
    lyapunov_pub_ = nh_.advertise<std_msgs::Float64MultiArray>("/ts_ibvs_lmi_discrete/lyapunov", 10);
    viz_pub_ = it_.advertise("/ts_ibvs_lmi_discrete/visualization", 1);

    // Compute desired pixel positions for visualization
    computeDesiredPixels();

    // Comprehensive data recorder (saves on Ctrl+C)
    rec_.init(nh_, "ts_lmi_d", &tf_buffer_);

    // Print startup info
    printStartupInfo();
  }

  ~UR5eTSIBVSLMIDiscrete() {
    rec_.close();
  }

private:
  // =============================================
  // ROS MEMBERS
  // =============================================
  ros::NodeHandle nh_;
  image_transport::ImageTransport it_;
  image_transport::Subscriber image_sub_;
  image_transport::Publisher viz_pub_;
  ros::Publisher twist_pub_;
  ros::Publisher error_pub_;
  ros::Publisher reduced_state_pub_;
  ros::Publisher ts_pub_;
  ros::Publisher lyapunov_pub_;

  // Comprehensive data recorder
  ur5e_ibvs::DataRecorder rec_;
  
  std::string image_topic_;
  std::string servo_topic_;
  std::string command_frame_;
  std::string output_frame_;
  tf2_ros::Buffer tf_buffer_;
  std::unique_ptr<tf2_ros::TransformListener> tf_listener_ptr_;

  // =============================================
  // CAMERA PARAMETERS
  // =============================================
  vpCameraParameters cam_;
  double px_, py_, u0_, v0_;
  double camera_info_timeout_;

  // =============================================
  // TARGET PARAMETERS
  // =============================================
  double cube_size_;
  double cube_size_x_;
  double cube_size_y_;
  double desired_Z_;
  double error_threshold_;
  double conv_thresh_px_;
  double last_max_px_err_{0.0};  // worst per-axis pixel error (for HUD)
  double max_linear_vel_;
  double max_angular_vel_;
  double gain_scale_;
  int max_lost_frames_;
  double edge_margin_;

  // =============================================
  // TS-PDC PARAMETERS
  // =============================================
  double Z0_;     // Nominal depth for L_hat
  double Z_min_;  // Close vertex
  double Z_max_;  // Far vertex
  double Ts_;     // Discrete-time sampling period

  // =============================================
  // CONSTANT MATRICES (computed once at startup)
  // =============================================
  Eigen::MatrixXd L_hat_;        // 8x6: L_e(s*, Z0)
  Eigen::MatrixXd L_hat_pinv_;   // 6x8: pseudo-inverse of L_hat
  Eigen::MatrixXd B1_;           // 6x6: far vertex matrix
  Eigen::MatrixXd B2_;           // 6x6: close vertex matrix
  
  // Desired features in normalized coordinates
  Eigen::MatrixXd s_star_;       // 4x2

  // =============================================
  // LMI-DESIGNED GAINS
  // =============================================
  Eigen::MatrixXd F1_;  // 6x6: far vertex gain
  Eigen::MatrixXd F2_;  // 6x6: close vertex gain
  Eigen::MatrixXd P_;   // 6x6: Lyapunov matrix

  // =============================================
  // HSV DETECTION PARAMETERS
  // =============================================
  int h_low1_, h_high1_;
  int h_low2_, h_high2_;
  int s_min_, v_min_;
  double min_area_;

  // =============================================
  // STATE TRACKING
  // =============================================
  int target_lost_count_;
  bool first_detection_;
  bool converged_;
  int convergence_count_;
  int convergence_frames_;
  
  std::vector<cv::Point2f> prev_corners_;
  cv::Point2f desired_pixels_[4];
  std::vector<std::vector<cv::Point2f>> trajectories_;
  static const int MAX_TRAJECTORY_LENGTH = 200;

  // For Lyapunov difference estimation
  Eigen::VectorXd prev_x_;
  double prev_time_;
  double lyap_V_prev_;
  double delta_V_filtered_;   // EMA-filtered ΔV for display
  double lyapunov_ema_alpha_;  // EMA smoothing factor (0→heavy, 1→no filter)
  bool first_lyapunov_;  // Skip ΔV on first frame to avoid initialization spike

  // Current state for logging
  double current_h_far_, current_h_close_;

  // =============================================
  // DEPTH SENSOR (D435 aligned depth → metric Z)
  // =============================================
  ros::Subscriber depth_sub_;
  std::mutex depth_mutex_;
  cv::Mat latest_depth_;
  std::string latest_depth_encoding_;
  int depth_window_;       // half-window: patch is (2w+1) x (2w+1)
  double depth_min_;       // [m]
  double depth_max_;       // [m]
  bool use_depth_for_Z_;

  // =============================================
  // INITIALIZATION METHODS
  // =============================================

  void tryUpdateIntrinsicsFromTopic(const std::string& topic)
  {
    ROS_INFO_STREAM("[TS-IBVS-LMI-D] Waiting up to " << camera_info_timeout_
                    << "s for CameraInfo on " << topic);
    auto msg = ros::topic::waitForMessage<sensor_msgs::CameraInfo>(
        topic, nh_, ros::Duration(camera_info_timeout_));
    if (!msg) {
      ROS_WARN_STREAM("[TS-IBVS-LMI-D] No CameraInfo on " << topic
                      << " within timeout. Falling back to cam_px/cam_py/cam_u0/cam_v0 ("
                      << px_ << ", " << py_ << ", " << u0_ << ", " << v0_ << ").");
      return;
    }
    if (msg->K.size() < 9 || msg->K[0] == 0.0 || msg->K[4] == 0.0) {
      ROS_WARN("[TS-IBVS-LMI-D] CameraInfo K matrix invalid; keeping fallback intrinsics.");
      return;
    }
    px_ = msg->K[0];
    py_ = msg->K[4];
    u0_ = msg->K[2];
    v0_ = msg->K[5];
    ROS_INFO_STREAM("[TS-IBVS-LMI-D] Loaded intrinsics from " << topic
                    << ": fx=" << px_ << " fy=" << py_
                    << " cx=" << u0_ << " cy=" << v0_);
  }

  // =============================================
  // DEPTH STREAM HANDLING
  // =============================================

  void depthCb(const sensor_msgs::ImageConstPtr& msg)
  {
    try {
      cv_bridge::CvImageConstPtr cv_ptr = cv_bridge::toCvShare(msg, msg->encoding);
      std::lock_guard<std::mutex> lk(depth_mutex_);
      latest_depth_ = cv_ptr->image.clone();
      latest_depth_encoding_ = msg->encoding;
    } catch (const cv_bridge::Exception& e) {
      ROS_ERROR_THROTTLE(2.0, "[TS-IBVS-LMI-D] depth cv_bridge error: %s", e.what());
    }
  }

  // Median Z over a (2*w+1)^2 patch around pixel (u,v). Skips zero/NaN
  // entries and values outside [depth_min_, depth_max_]. Returns false
  // if no valid sample is available.
  bool sampleDepthAt(double u, double v, double& Z)
  {
    cv::Mat depth;
    std::string enc;
    {
      std::lock_guard<std::mutex> lk(depth_mutex_);
      if (latest_depth_.empty()) return false;
      depth = latest_depth_;
      enc = latest_depth_encoding_;
    }
    int iu = static_cast<int>(std::round(u));
    int iv = static_cast<int>(std::round(v));
    int w = depth_window_;
    int u0 = std::max(0, iu - w);
    int u1 = std::min(depth.cols - 1, iu + w);
    int v0p = std::max(0, iv - w);
    int v1 = std::min(depth.rows - 1, iv + w);
    if (u0 > u1 || v0p > v1) return false;

    const bool is_16u = (enc == sensor_msgs::image_encodings::TYPE_16UC1) ||
                        (enc == "16UC1") || (enc == sensor_msgs::image_encodings::MONO16);
    const bool is_32f = (enc == sensor_msgs::image_encodings::TYPE_32FC1) ||
                        (enc == "32FC1");
    if (!is_16u && !is_32f) {
      ROS_WARN_THROTTLE(5.0, "[TS-IBVS-LMI-D] Unsupported depth encoding: %s", enc.c_str());
      return false;
    }

    std::vector<double> samples;
    samples.reserve((u1 - u0 + 1) * (v1 - v0p + 1));
    for (int y = v0p; y <= v1; y++) {
      for (int x = u0; x <= u1; x++) {
        double d_m = 0.0;
        if (is_16u) {
          uint16_t d = depth.at<uint16_t>(y, x);
          if (d == 0) continue;
          d_m = d * 0.001;  // RealSense aligned depth: millimetres
        } else {
          float d = depth.at<float>(y, x);
          if (!std::isfinite(d) || d <= 0.0f) continue;
          d_m = static_cast<double>(d);
        }
        if (d_m < depth_min_ || d_m > depth_max_) continue;
        samples.push_back(d_m);
      }
    }
    if (samples.empty()) return false;
    std::nth_element(samples.begin(), samples.begin() + samples.size() / 2, samples.end());
    Z = samples[samples.size() / 2];
    return true;
  }

  /**
   * @brief Build the 2x6 interaction matrix for a single point
   */
  Eigen::Matrix<double, 2, 6> buildPointInteractionMatrix(double x, double y, double Z)
  {
    Eigen::Matrix<double, 2, 6> L;
    L << -1.0/Z,     0.0,   x/Z,    x*y, -(1+x*x),  y,
             0.0, -1.0/Z,   y/Z, 1+y*y,    -x*y, -x;
    return L;
  }

  /**
   * @brief Build the 8x6 stacked interaction matrix for 4 points
   */
  Eigen::MatrixXd buildStackedInteractionMatrix(const Eigen::MatrixXd& points, double Z)
  {
    Eigen::MatrixXd L_e(8, 6);
    for (int i = 0; i < 4; i++) {
      double x = points(i, 0);
      double y = points(i, 1);
      L_e.block<2, 6>(2*i, 0) = buildPointInteractionMatrix(x, y, Z);
    }
    return L_e;
  }

  /**
   * @brief Initialize all constant matrices at startup
   */
  void initializeMatrices()
  {
    // Compute desired features in normalized coordinates
    // For a (cube_size_x_, cube_size_y_) rectangle at desired_Z
    double half_x_norm = (cube_size_x_ / 2.0) / desired_Z_;
    double half_y_norm = (cube_size_y_ / 2.0) / desired_Z_;

    s_star_.resize(4, 2);
    s_star_ << -half_x_norm, -half_y_norm,  // Point 0: top-left
                half_x_norm, -half_y_norm,  // Point 1: top-right
                half_x_norm,  half_y_norm,  // Point 2: bottom-right
               -half_x_norm,  half_y_norm;  // Point 3: bottom-left
    
    // Build L_hat at nominal depth Z0
    L_hat_ = buildStackedInteractionMatrix(s_star_, Z0_);
    
    // Compute pseudo-inverse: L_hat_pinv = (L_hat^T @ L_hat)^{-1} @ L_hat^T
    // Using Eigen's completeOrthogonalDecomposition for numerical stability
    L_hat_pinv_ = L_hat_.completeOrthogonalDecomposition().pseudoInverse();
    
    // Build vertex matrices
    Eigen::MatrixXd L_far = buildStackedInteractionMatrix(s_star_, Z_max_);
    Eigen::MatrixXd L_close = buildStackedInteractionMatrix(s_star_, Z_min_);
    
    B1_ = L_hat_pinv_ * L_far;   // 6x6, far vertex
    B2_ = L_hat_pinv_ * L_close; // 6x6, close vertex
    
    ROS_INFO("[TS-IBVS-LMI-D] Constant matrices initialized:");
    ROS_INFO("  L_hat: 8x6, L_hat_pinv: 6x8");
    ROS_INFO("  B1 (far, Z=%.2f): 6x6, B2 (close, Z=%.2f): 6x6", Z_max_, Z_min_);
    ROS_INFO("  Sampling period Ts = %.4f s", Ts_);
  }

  /**
   * @brief Set default gains (simple proportional, NOT LMI-optimal)
   */
  void setDefaultGains()
  {
    // Simple diagonal gains - NOT LMI-verified
    F1_ = 0.3 * Eigen::MatrixXd::Identity(6, 6);  // Lower gain for far
    F2_ = 0.7 * Eigen::MatrixXd::Identity(6, 6);  // Higher gain for close
    
    // Default P (identity, no Lyapunov guarantee)
    P_ = Eigen::MatrixXd::Identity(6, 6);
    
    ROS_WARN("[TS-IBVS-LMI-D] Using DEFAULT gains (not LMI-verified!)");
    ROS_WARN("[TS-IBVS-LMI-D] Run solve_ts_pdc_lmi_discrete.py to compute optimal gains");
  }

  /**
   * @brief Load LMI-solved gains from YAML file
   */
  bool loadGainsFromYAML(const std::string& filepath)
  {
    // Try to open and parse YAML
    // For simplicity, we'll parse manually or use a simple approach
    // In production, use yaml-cpp library
    
    std::ifstream file(filepath);
    if (!file.is_open()) {
      ROS_WARN("[TS-IBVS-LMI-D] Cannot open gains file: %s", filepath.c_str());
      return false;
    }
    
    // Read entire file
    std::stringstream buffer;
    buffer << file.rdbuf();
    std::string content = buffer.str();
    file.close();
    
    // Parse arrays supporting BOTH formats:
    //   Format A (bracket): F1: [0.3, 0.1, ...]
    //   Format B (YAML list): F1:\n  - 0.3\n  - 0.1\n  ...
    auto parseArray = [&](const std::string& key, Eigen::MatrixXd& mat, int rows, int cols) -> bool {
      size_t pos = content.find(key + ":");
      if (pos == std::string::npos) return false;
      
      std::vector<double> values;
      
      // Try bracket format first: key: [v1, v2, ...]
      size_t bracket_start = content.find('[', pos);
      size_t next_key = content.find("\n", pos);
      // Check if '[' appears on the same line as the key
      if (bracket_start != std::string::npos && 
          (next_key == std::string::npos || bracket_start < next_key)) {
        size_t bracket_end = content.find(']', bracket_start);
        if (bracket_end != std::string::npos) {
          std::string array_str = content.substr(bracket_start + 1, bracket_end - bracket_start - 1);
          std::stringstream ss(array_str);
          std::string token;
          while (std::getline(ss, token, ',')) {
            token.erase(std::remove_if(token.begin(), token.end(), ::isspace), token.end());
            if (!token.empty()) {
              values.push_back(std::stod(token));
            }
          }
        }
      }
      
      // If bracket format didn't work, try YAML list format: - value
      if (values.empty()) {
        // Move past the "key:" line
        size_t line_end = content.find('\n', pos);
        if (line_end == std::string::npos) return false;
        
        size_t cursor = line_end + 1;
        while (cursor < content.size()) {
          // Skip whitespace at start of line
          size_t line_start = cursor;
          while (cursor < content.size() && (content[cursor] == ' ' || content[cursor] == '\t')) {
            cursor++;
          }
          
          // Check if line starts with '- ' (YAML list item)
          if (cursor < content.size() - 1 && content[cursor] == '-' && content[cursor + 1] == ' ') {
            cursor += 2;  // Skip "- "
            size_t val_end = content.find('\n', cursor);
            std::string val_str = (val_end != std::string::npos) 
              ? content.substr(cursor, val_end - cursor) 
              : content.substr(cursor);
            val_str.erase(std::remove_if(val_str.begin(), val_str.end(), ::isspace), val_str.end());
            if (!val_str.empty()) {
              try {
                values.push_back(std::stod(val_str));
              } catch (...) {
                break;  // Not a number, end of this array
              }
            }
            cursor = (val_end != std::string::npos) ? val_end + 1 : content.size();
          } else {
            break;  // Not a list item, end of array
          }
        }
      }
      
      if (static_cast<int>(values.size()) != rows * cols) {
        ROS_WARN("[TS-IBVS-LMI-D] %s has wrong size: %lu vs expected %d", 
                 key.c_str(), values.size(), rows * cols);
        return false;
      }
      
      mat.resize(rows, cols);
      for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
          mat(i, j) = values[i * cols + j];
        }
      }
      return true;
    };
    
    bool ok = true;
    ok &= parseArray("F1", F1_, 6, 6);
    ok &= parseArray("F2", F2_, 6, 6);
    ok &= parseArray("P", P_, 6, 6);
    
    // Normalize P so max eigenvalue = 1.0
    // This preserves LMI stability guarantees (scale-invariant)
    // but prevents numerical amplification in V = x^T P x
    if (ok) {
      Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(P_);
      double max_eig = es.eigenvalues().maxCoeff();
      if (max_eig > 1e-6) {
        ROS_INFO("[TS-IBVS-LMI-D] Normalizing P: max eigenvalue %.6e -> 1.0", max_eig);
        P_ /= max_eig;
      }
    }
    
    // Optionally load L_hat_pinv if available
    Eigen::MatrixXd L_hat_pinv_loaded;
    if (parseArray("L_hat_pinv", L_hat_pinv_loaded, 6, 8)) {
      // Compare with computed version
      double diff = (L_hat_pinv_ - L_hat_pinv_loaded).norm();
      if (diff > 1e-6) {
        ROS_WARN("[TS-IBVS-LMI-D] L_hat_pinv from file differs from computed (diff=%.6e)", diff);
        ROS_WARN("[TS-IBVS-LMI-D] Using file version for consistency with gains");
        L_hat_pinv_ = L_hat_pinv_loaded;
      }
    }
    
    return ok;
  }

  /**
   * @brief Verify stability offline by checking eigenvalues across depth range
   * 
   * DISCRETE-TIME: Stability requires all eigenvalues of the closed-loop
   * matrix G_cl = I - Ts*B(Z)*F(Z) to lie INSIDE THE UNIT CIRCLE (|λ| < 1).
   */
  void verifyStabilityOffline()
  {
    ROS_INFO("[TS-IBVS-LMI-D] ========================================");
    ROS_INFO("[TS-IBVS-LMI-D] OFFLINE STABILITY VERIFICATION (DISCRETE)");
    ROS_INFO("[TS-IBVS-LMI-D] ========================================");
    
    double alpha_min = 1.0 / Z_max_;
    double alpha_max = 1.0 / Z_min_;
    
    double max_eig_magnitude = 0.0;
    int n_samples = 50;
    
    for (int k = 0; k < n_samples; k++) {
      double Z = Z_min_ + k * (Z_max_ - Z_min_) / (n_samples - 1);
      double alpha = 1.0 / Z;
      
      // Membership functions
      double h_far = (alpha_max - alpha) / (alpha_max - alpha_min);
      double h_close = (alpha - alpha_min) / (alpha_max - alpha_min);
      h_far = std::max(0.0, std::min(1.0, h_far));
      h_close = std::max(0.0, std::min(1.0, h_close));
      
      // TS model and controller at this Z
      Eigen::MatrixXd B_z = h_far * B1_ + h_close * B2_;
      Eigen::MatrixXd F_z = h_far * F1_ + h_close * F2_;
      
      // Discrete closed-loop: x(k+1) = (I - Ts*B(Z)*F(Z)) @ x(k)
      Eigen::MatrixXd G_cl = Eigen::MatrixXd::Identity(6, 6) - Ts_ * B_z * F_z;
      
      // Compute eigenvalues - check magnitude (must be < 1 for discrete stability)
      Eigen::EigenSolver<Eigen::MatrixXd> es(G_cl);
      Eigen::VectorXcd eigs = es.eigenvalues();
      
      for (int i = 0; i < eigs.size(); i++) {
        double magnitude = std::abs(eigs(i));
        if (magnitude > max_eig_magnitude) {
          max_eig_magnitude = magnitude;
        }
      }
    }
    
    ROS_INFO("[TS-IBVS-LMI-D] Depth range: [%.2f, %.2f] m", Z_min_, Z_max_);
    ROS_INFO("[TS-IBVS-LMI-D] Sampling period: Ts = %.4f s", Ts_);
    ROS_INFO("[TS-IBVS-LMI-D] Max |eigenvalue|: %.6e", max_eig_magnitude);
    
    if (max_eig_magnitude < 1.0) {
      ROS_INFO("[TS-IBVS-LMI-D] ✓ STABLE: All eigenvalues INSIDE UNIT CIRCLE (|λ| < 1)");
    } else {
      ROS_WARN("[TS-IBVS-LMI-D] ✗ WARNING: Some eigenvalues may be OUTSIDE the unit circle!");
      ROS_WARN("[TS-IBVS-LMI-D]   Discrete-time stability NOT guaranteed!");
    }
    
    // Also verify discrete Lyapunov conditions
    verifyLyapunovConditions();
  }

  /**
   * @brief Verify the discrete Lyapunov LMI conditions
   * 
   * DISCRETE-TIME LMI CONDITIONS (Tanaka & Wang):
   *   For G_ij = I - Ts*B_i*F_j:
   *     Cond 1: G_11^T @ P @ G_11 - P < 0
   *     Cond 2: G_22^T @ P @ G_22 - P < 0
   *     Cond 3: G_cross^T @ P @ G_cross - P < 0
   *   where G_cross = (G_12 + G_21) / 2
   */
  void verifyLyapunovConditions()
  {
    ROS_INFO("[TS-IBVS-LMI-D] ----------------------------------------");
    ROS_INFO("[TS-IBVS-LMI-D] DISCRETE LYAPUNOV LMI CONDITIONS:");
    
    Eigen::MatrixXd I6 = Eigen::MatrixXd::Identity(6, 6);
    
    // Discrete closed-loop matrices: G_ij = I - Ts*B_i*F_j
    Eigen::MatrixXd G11 = I6 - Ts_ * B1_ * F1_;
    Eigen::MatrixXd G22 = I6 - Ts_ * B2_ * F2_;
    Eigen::MatrixXd G12 = I6 - Ts_ * B1_ * F2_;
    Eigen::MatrixXd G21 = I6 - Ts_ * B2_ * F1_;
    
    // Condition 1: G_11^T @ P @ G_11 - P < 0
    Eigen::MatrixXd Q1 = G11.transpose() * P_ * G11 - P_;
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es1(Q1);
    double max_eig1 = es1.eigenvalues().maxCoeff();
    ROS_INFO("[TS-IBVS-LMI-D]   Cond 1 (G11^T P G11 - P): max_eig = %.6e %s", 
             max_eig1, max_eig1 < 0 ? "< 0 ✓" : ">= 0 ✗");
    
    // Condition 2: G_22^T @ P @ G_22 - P < 0
    Eigen::MatrixXd Q2 = G22.transpose() * P_ * G22 - P_;
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es2(Q2);
    double max_eig2 = es2.eigenvalues().maxCoeff();
    ROS_INFO("[TS-IBVS-LMI-D]   Cond 2 (G22^T P G22 - P): max_eig = %.6e %s",
             max_eig2, max_eig2 < 0 ? "< 0 ✓" : ">= 0 ✗");
    
    // Condition 3: G_cross^T @ P @ G_cross - P < 0
    //   where G_cross = (G12 + G21) / 2
    Eigen::MatrixXd G_cross = 0.5 * (G12 + G21);
    Eigen::MatrixXd Q3 = G_cross.transpose() * P_ * G_cross - P_;
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es3(Q3);
    double max_eig3 = es3.eigenvalues().maxCoeff();
    ROS_INFO("[TS-IBVS-LMI-D]   Cond 3 (Gcross^T P Gcross - P): max_eig = %.6e %s",
             max_eig3, max_eig3 < 0 ? "< 0 ✓" : ">= 0 ✗");
    
    if (max_eig1 < 0 && max_eig2 < 0 && max_eig3 < 0) {
      ROS_INFO("[TS-IBVS-LMI-D] ✓ ALL THREE DISCRETE LMI CONDITIONS SATISFIED");
    } else {
      ROS_WARN("[TS-IBVS-LMI-D] ✗ SOME DISCRETE LMI CONDITIONS NOT SATISFIED");
    }
    ROS_INFO("[TS-IBVS-LMI-D] ========================================");
  }

  /**
   * @brief Compute desired pixel positions for visualization
   */
  void computeDesiredPixels()
  {
    for (int i = 0; i < 4; i++) {
      double x_d = s_star_(i, 0);
      double y_d = s_star_(i, 1);
      desired_pixels_[i] = cv::Point2f(x_d * px_ + u0_, y_d * py_ + v0_);
    }
  }

  /**
   * @brief Print startup information
   */
  void printStartupInfo()
  {
    ROS_INFO_STREAM("==========================================================");
    ROS_INFO_STREAM("[TS-IBVS-LMI-D] Discrete-Time TS-PDC IBVS with LMI-Designed Gains");
    ROS_INFO_STREAM("[TS-IBVS-LMI-D] Using Chaumette Reduced Error x = L_hat^+ @ e");
    ROS_INFO_STREAM("[TS-IBVS-LMI-D] Discrete model: x(k+1) = x(k) + Ts*B(Z)*u(k)");
    ROS_INFO_STREAM("==========================================================");
    ROS_INFO_STREAM("[TS-IBVS-LMI-D] Camera: px=" << px_ << " py=" << py_
                    << " u0=" << u0_ << " v0=" << v0_);
    ROS_INFO_STREAM("[TS-IBVS-LMI-D] Target: cube_size=" << cube_size_ 
                    << "m, desired_Z=" << desired_Z_ << "m");
    ROS_INFO_STREAM("[TS-IBVS-LMI-D] TS Depth: Z0=" << Z0_ << " Z_min=" << Z_min_ 
                    << " Z_max=" << Z_max_);
    ROS_INFO_STREAM("[TS-IBVS-LMI-D] Sampling period: Ts=" << Ts_ << " s");
    ROS_INFO_STREAM("[TS-IBVS-LMI-D] Publishing to: " << servo_topic_
                    << " in frame: " << command_frame_);
    ROS_INFO_STREAM("==========================================================");
  }

  // =============================================
  // CONTROL COMPUTATION METHODS
  // =============================================

  /**
   * @brief Compute TS membership functions from depth Z
   */
  void computeTSMemberships(double Z, double& h_far, double& h_close)
  {
    double alpha_min = 1.0 / Z_max_;
    double alpha_max = 1.0 / Z_min_;
    
    // Clamp Z to valid range
    double Z_clamped = std::max(Z_min_, std::min(Z_max_, Z));
    double alpha = 1.0 / Z_clamped;
    
    // Linear membership (sector nonlinearity)
    h_far = (alpha_max - alpha) / (alpha_max - alpha_min);
    h_close = (alpha - alpha_min) / (alpha_max - alpha_min);
    
    // Clamp to [0, 1]
    h_far = std::max(0.0, std::min(1.0, h_far));
    h_close = std::max(0.0, std::min(1.0, h_close));
    
    // Store for logging
    current_h_far_ = h_far;
    current_h_close_ = h_close;
  }

  /**
   * @brief Compute reduced state x = L_hat^+ @ e
   */
  Eigen::VectorXd computeReducedState(const Eigen::VectorXd& e)
  {
    return L_hat_pinv_ * e;  // 6x8 @ 8x1 = 6x1
  }

  /**
   * @brief Compute TS-PDC control: u(k) = -(h_far*F1 + h_close*F2) @ x(k)
   *
   * Standard Chaumette IBVS: v_c = -L̂⁺·λ·e (textbook sign).
   * twist_to_joint_trajectory rotates this from command_frame into base
   * before solving IK, so the camera-frame sign convention is what matters.
   */
  Eigen::VectorXd computeControl(const Eigen::VectorXd& x, double h_far, double h_close)
  {
    Eigen::MatrixXd F_blend = h_far * F1_ + h_close * F2_;
    return -gain_scale_ * (F_blend * x);  // 6x1
  }

  /**
   * @brief Compute Lyapunov function V(k) = x(k)^T @ P @ x(k)
   */
  double computeLyapunovValue(const Eigen::VectorXd& x)
  {
    return x.transpose() * P_ * x;
  }

  /**
   * @brief Compute discrete Lyapunov difference: ΔV(k) = V(k) - V(k-1)
   * 
   * DISCRETE-TIME: No division by dt. The Lyapunov decrease condition is
   * simply ΔV(k) = V(k) - V(k-1) < 0.
   * 
   * Returns the raw ΔV via reference and the EMA-filtered ΔV as return value.
   * The EMA filter smooths out feature detection noise amplified by the large P matrix.
   */
  double computeLyapunovDifference(double V, double& raw_delta_V)
  {
    if (first_lyapunov_) {
      first_lyapunov_ = false;
      lyap_V_prev_ = V;  // Initialize with first real value
      raw_delta_V = 0.0;
      delta_V_filtered_ = 0.0;
      return 0.0;  // No difference on first frame
    }
    raw_delta_V = V - lyap_V_prev_;
    // EMA filter: filtered = α·raw + (1-α)·filtered_prev
    delta_V_filtered_ = lyapunov_ema_alpha_ * raw_delta_V 
                       + (1.0 - lyapunov_ema_alpha_) * delta_V_filtered_;
    return delta_V_filtered_;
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
    cmd.twist.linear.x = cmd.twist.linear.y = cmd.twist.linear.z = 0.0;
    cmd.twist.angular.x = cmd.twist.angular.y = cmd.twist.angular.z = 0.0;
    publishTwist(cmd);
  }

  /**
   * @brief Publish twist, optionally rotating it from command_frame_ into
   * output_frame_ first. moveit_servo requires header.frame_id to be a URDF
   * link, so when output_frame_ is set we rotate the twist by the (constant)
   * static TF that connects command_frame_ to output_frame_.
   */
  void publishTwist(geometry_msgs::TwistStamped cmd)
  {
    if (!output_frame_.empty() && output_frame_ != command_frame_)
    {
      try
      {
        geometry_msgs::TransformStamped tf = tf_buffer_.lookupTransform(
            output_frame_, command_frame_, ros::Time(0), ros::Duration(0.05));
        // Rotation only — twist is a free vector pair; translation must not
        // contribute. Build a rotation-only transform and reuse tf2::doTransform.
        geometry_msgs::TransformStamped tf_rot = tf;
        tf_rot.transform.translation.x = 0.0;
        tf_rot.transform.translation.y = 0.0;
        tf_rot.transform.translation.z = 0.0;
        geometry_msgs::Vector3Stamped lin_in, ang_in, lin_out, ang_out;
        lin_in.header = cmd.header;
        ang_in.header = cmd.header;
        lin_in.vector = cmd.twist.linear;
        ang_in.vector = cmd.twist.angular;
        tf2::doTransform(lin_in, lin_out, tf_rot);
        tf2::doTransform(ang_in, ang_out, tf_rot);
        cmd.twist.linear  = lin_out.vector;
        cmd.twist.angular = ang_out.vector;
        cmd.header.frame_id = output_frame_;
      }
      catch (const tf2::TransformException& ex)
      {
        ROS_WARN_THROTTLE(2.0,
          "[TS-IBVS-LMI-D] Twist rotation %s -> %s failed: %s. Dropping cmd.",
          command_frame_.c_str(), output_frame_.c_str(), ex.what());
        return;
      }
    }
    twist_pub_.publish(cmd);
  }

  // =============================================
  // FEATURE DETECTION AND POSE ESTIMATION
  // =============================================

  bool computePoseFromCorners(const std::vector<cv::Point2f>& corners, vpHomogeneousMatrix& cMo)
  {
    if (corners.size() != 4) return false;
    
    vpPose pose;
    double hx = cube_size_x_ / 2.0;
    double hy = cube_size_y_ / 2.0;
    vpPoint pts[4];
    pts[0].setWorldCoordinates(-hx, -hy, 0);
    pts[1].setWorldCoordinates( hx, -hy, 0);
    pts[2].setWorldCoordinates( hx,  hy, 0);
    pts[3].setWorldCoordinates(-hx,  hy, 0);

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
      ROS_WARN_THROTTLE(2.0, "[TS-IBVS-LMI-D] vpPose failed: %s", e.what());
      return false;
    }
  }

  double estimateDepthFromArea(double area)
  {
    double f_avg = (px_ + py_) / 2.0;
    double Z_est = std::sqrt(cube_size_x_ * cube_size_y_) * f_avg / std::sqrt(area);
    return std::max(Z_min_, std::min(Z_max_, Z_est));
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
      ROS_WARN("[TS-IBVS-LMI-D] Large corner motion, resetting tracking");
      first_detection_ = true;
      return current;
    }
    
    return best_match;
  }

  double computeEdgeFactor(double u, double v, double img_w, double img_h)
  {
    double dist_left = u;
    double dist_right = img_w - u;
    double dist_top = v;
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

  // =============================================
  // MAIN IMAGE CALLBACK
  // =============================================

  void imageCb(const sensor_msgs::ImageConstPtr& msg)
  {
    // Get current time for dt estimation
    double current_time = ros::Time::now().toSec();
    
    // 1. Convert ROS Image -> OpenCV BGR
    cv::Mat bgr;
    try {
      bgr = cv_bridge::toCvShare(msg, "bgr8")->image.clone();
    } catch (const cv_bridge::Exception& e) {
      ROS_ERROR_THROTTLE(1.0, "[TS-IBVS-LMI-D] cv_bridge error: %s", e.what());
      handleTargetLost();
      return;
    }

    if (bgr.empty()) {
      ROS_WARN_THROTTLE(1.0, "[TS-IBVS-LMI-D] Empty image.");
      handleTargetLost();
      return;
    }

    // 2. BGR -> HSV
    cv::Mat hsv;
    cv::cvtColor(bgr, hsv, cv::COLOR_BGR2HSV);

    // 3. Threshold red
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

    // 5. Find largest contour
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

    if (contours.empty()) {
      ROS_WARN_THROTTLE(1.0, "[TS-IBVS-LMI-D] No red region detected.");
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
      ROS_WARN_THROTTLE(1.0, "[TS-IBVS-LMI-D] Region too small (area=%.1f).", bestArea);
      handleTargetLost();
      return;
    }

    target_lost_count_ = 0;

    // 6. Get corners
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

    // 7. Compute pose and depth
    vpHomogeneousMatrix cMo;
    bool pose_valid = computePoseFromCorners(corners, cMo);
    
    double Z_est;
    Eigen::VectorXd s_current(8);  // Current features (normalized coords)
    
    if (pose_valid) {
      Z_est = cMo[2][3];
      // Extract current features from pose
      for (int i = 0; i < 4; i++) {
        double x, y;
        vpPixelMeterConversion::convertPoint(cam_, corners[i].x, corners[i].y, x, y);
        s_current(2*i) = x;
        s_current(2*i + 1) = y;
      }
    } else {
      Z_est = estimateDepthFromArea(bestArea);
      for (int i = 0; i < 4; i++) {
        double x, y;
        vpPixelMeterConversion::convertPoint(cam_, corners[i].x, corners[i].y, x, y);
        s_current(2*i) = x;
        s_current(2*i + 1) = y;
      }
      ROS_WARN_THROTTLE(2.0, "[TS-IBVS-LMI-D] Using area-based depth estimate");
    }

    // Override Z with D435 aligned depth, sampled at the 4 detected corners
    // (target edges on the white paper give reliable depth, unlike the red
    // saturated center). Take the median of valid corner depths; fall back to
    // centroid, then to PnP Z.
    if (use_depth_for_Z_) {
      std::vector<double> Zs;
      Zs.reserve(4);
      for (int i = 0; i < 4; i++) {
        double Zi = 0.0;
        if (sampleDepthAt(corners[i].x, corners[i].y, Zi)) Zs.push_back(Zi);
      }
      if (!Zs.empty()) {
        std::sort(Zs.begin(), Zs.end());
        Z_est = Zs[Zs.size() / 2];  // median
      } else {
        double cx = 0.0, cy = 0.0;
        for (int i = 0; i < 4; i++) { cx += corners[i].x; cy += corners[i].y; }
        cx *= 0.25; cy *= 0.25;
        double Z_d = 0.0;
        if (sampleDepthAt(cx, cy, Z_d)) {
          Z_est = Z_d;
        } else {
          ROS_WARN_THROTTLE(2.0,
              "[TS-IBVS-LMI-D] Depth invalid at all 4 corners and centroid (%.1f, %.1f); "
              "falling back to PnP Z=%.3f", cx, cy, Z_est);
        }
      }
    }

    // Clamp Z to valid range
    double Z_used = std::max(Z_min_, std::min(Z_max_, Z_est));

    // =============================================
    // TS-PDC CONTROL COMPUTATION (DISCRETE)
    // =============================================

    // 8. Compute raw error e = s - s*
    Eigen::VectorXd s_star_flat(8);
    for (int i = 0; i < 4; i++) {
      s_star_flat(2*i) = s_star_(i, 0);
      s_star_flat(2*i + 1) = s_star_(i, 1);
    }
    Eigen::VectorXd e = s_current - s_star_flat;  // 8x1

    // Per-point, per-axis pixel error. e is in normalized coordinates, so
    // convert each component to pixels via px_/py_. Convergence requires EVERY
    // one of the 8 components below conv_thresh_px_, so the worst component
    // (max_px_err) must be below the threshold.
    double max_px_err = 0.0;
    for (int i = 0; i < 4; i++) {
      max_px_err = std::max(max_px_err, std::fabs(e(2*i)) * px_);
      max_px_err = std::max(max_px_err, std::fabs(e(2*i + 1)) * py_);
    }
    last_max_px_err_ = max_px_err;  // expose to the visualization HUD
    
    // 9. Compute reduced state x(k) = L_hat^+ @ e(k)
    Eigen::VectorXd x = computeReducedState(e);  // 6x1
    
    // 9b. State jump filter: reject detection glitches
    // If converged and x suddenly jumps, it's likely a corner ordering flip
    if (converged_ && prev_x_.norm() > 1e-6) {
      double jump_ratio = (x - prev_x_).norm() / prev_x_.norm();
      if (jump_ratio > 10.0) {
        ROS_WARN_THROTTLE(1.0, "[TS-IBVS-LMI-D] Detection glitch rejected: state jump ratio=%.1f", jump_ratio);
        publishZeroTwist();
        prev_time_ = current_time;
        // Don't update prev_x_ or lyap_V_prev_ — keep previous good values
        return;
      }
    }
    
    // 10. Compute TS memberships
    double h_far, h_close;
    computeTSMemberships(Z_used, h_far, h_close);
    
    // 11. Compute control u(k) = -(h_far*F1 + h_close*F2) @ x(k)
    Eigen::VectorXd u = computeControl(x, h_far, h_close);  // 6x1
    
    // 12. Compute Lyapunov values (discrete difference)
    double V = computeLyapunovValue(x);
    double raw_delta_V;
    double delta_V = computeLyapunovDifference(V, raw_delta_V);
    
    // 13. Compute norms
    double e_norm = e.norm();
    double x_norm = x.norm();
    double u_norm = u.norm();

    // 14. Check convergence (with hysteresis + dwell-time re-arm).
    // Residual set Omega = {x : ||x|| < threshold}. Re-arm only when the state
    // leaves the dilated set ||x|| > 2*threshold for kRearmFrames consecutive
    // frames (dwell-time t_d) -- standard switched-systems hysteresis.
    static int rearm_count = 0;
    const int kRearmFrames = 5;
    const double kRearmRatio = 2.0;
    if (converged_) {
      if (max_px_err > kRearmRatio * conv_thresh_px_) {
        rearm_count++;
        if (rearm_count >= kRearmFrames) {
          ROS_WARN("[TS-IBVS-LMI-D] Re-arming (max|e_axis|=%.2f px > %.2f for %d frames)",
                   max_px_err, kRearmRatio * conv_thresh_px_, kRearmFrames);
          converged_ = false;
          convergence_count_ = 0;
          rearm_count = 0;
        } else {
          publishZeroTwist();
          publishDebugTopics(e, x, u, h_far, h_close, Z_used, V, delta_V);
          publishVisualization(bgr, corners, Z_used, x_norm);
          prev_time_ = current_time;
          prev_x_ = x;
          lyap_V_prev_ = V;
          return;
        }
      } else {
        rearm_count = 0;
        publishZeroTwist();
        publishDebugTopics(e, x, u, h_far, h_close, Z_used, V, delta_V);
        publishVisualization(bgr, corners, Z_used, x_norm);
        ROS_INFO_THROTTLE(2.0, "[TS-IBVS-LMI-D] Holding (converged). ||x||=%.6f", x_norm);
        prev_time_ = current_time;
        prev_x_ = x;
        lyap_V_prev_ = V;
        return;
      }
    } else {
      if (max_px_err < conv_thresh_px_) {
        convergence_count_++;
        if (convergence_count_ >= convergence_frames_) {
          ROS_INFO("[TS-IBVS-LMI-D] *** CONVERGED! max|e_axis|=%.2f < %.2f px (all 8 components) ***",
                   max_px_err, conv_thresh_px_);
          converged_ = true;
          publishZeroTwist();
          publishDebugTopics(e, x, u, h_far, h_close, Z_used, V, delta_V);
          publishVisualization(bgr, corners, Z_used, x_norm);
          prev_time_ = current_time;
          prev_x_ = x;
          lyap_V_prev_ = V;
          return;
        }
      } else {
        convergence_count_ = 0;
      }
    }

    // 15. Edge factor
    cv::Moments m = cv::moments(contours[best]);
    double centroid_u = m.m10 / m.m00;
    double centroid_v = m.m01 / m.m00;
    double edge_factor = computeEdgeFactor(centroid_u, centroid_v, bgr.cols, bgr.rows);
    
    u *= edge_factor;

    // 16. Saturate velocities
    double vx = clamp(u(0), max_linear_vel_);
    double vy = clamp(u(1), max_linear_vel_);
    double vz = clamp(u(2), max_linear_vel_);
    double wx = clamp(u(3), max_angular_vel_);
    double wy = clamp(u(4), max_angular_vel_);
    double wz = clamp(u(5), max_angular_vel_);

    // 17. Publish velocity command
    geometry_msgs::TwistStamped cmd;
    cmd.header.stamp = ros::Time::now();
    cmd.header.frame_id = command_frame_;
    cmd.twist.linear.x = vx;
    cmd.twist.linear.y = vy;
    cmd.twist.linear.z = vz;
    cmd.twist.angular.x = wx;
    cmd.twist.angular.y = wy;
    cmd.twist.angular.z = wz;
    publishTwist(cmd);

    // 18. Publish debug topics
    Eigen::VectorXd u_sat(6);
    u_sat << vx, vy, vz, wx, wy, wz;
    publishDebugTopics(e, x, u_sat, h_far, h_close, Z_used, V, delta_V);

    // 19. Visualize
    publishVisualization(bgr, corners, Z_used, x_norm);

    // 19b. Record full state row to CSV (saves on Ctrl+C)
    rec_.record(converged_, e_norm, V, x_norm, delta_V,
                Z_used, desired_Z_,
                vx, vy, vz, wx, wy, wz,
                corners, desired_pixels_,
                h_far, h_close);

    // 20. Update state for next iteration
    prev_time_ = current_time;
    prev_x_ = x;
    lyap_V_prev_ = V;

    ROS_INFO_THROTTLE(0.5,
      "[TS-PDC-LMI-D] Z=%.2f h=(%.2f,%.2f) ||e||=%.4f ||x||=%.4f V=%.4f ΔV=%.4f u=(%.3f,%.3f,%.3f)",
      Z_used, h_far, h_close, e_norm, x_norm, V, delta_V, vx, vy, vz);
  }

  // =============================================
  // DEBUG PUBLISHERS
  // =============================================

  void publishDebugTopics(
      const Eigen::VectorXd& e,
      const Eigen::VectorXd& x,
      const Eigen::VectorXd& u,
      double h_far, double h_close,
      double Z, double V, double delta_V)
  {
    // Raw error e (8D)
    {
      std_msgs::Float64MultiArray msg;
      msg.data.resize(8);
      for (int i = 0; i < 8; i++) {
        msg.data[i] = e(i);
      }
      error_pub_.publish(msg);
    }
    
    // Reduced state x (6D) + norm
    {
      std_msgs::Float64MultiArray msg;
      msg.data.resize(7);
      for (int i = 0; i < 6; i++) {
        msg.data[i] = x(i);
      }
      msg.data[6] = x.norm();
      reduced_state_pub_.publish(msg);
    }
    
    // TS weights + control
    {
      std_msgs::Float64MultiArray msg;
      msg.data.resize(15);
      msg.data[0] = Z;                  // Current depth
      msg.data[1] = h_close;            // Weight for close rule
      msg.data[2] = h_far;              // Weight for far rule
      msg.data[3] = u(0);               // vx
      msg.data[4] = u(1);               // vy
      msg.data[5] = u(2);               // vz
      msg.data[6] = u(3);               // wx
      msg.data[7] = u(4);               // wy
      msg.data[8] = u(5);               // wz
      msg.data[9] = u.norm();           // ||u||
      msg.data[10] = e.norm();          // ||e|| (raw)
      msg.data[11] = x.norm();          // ||x|| (reduced)
      msg.data[12] = 1.0 / Z;           // α = 1/Z
      msg.data[13] = Z_min_;            // Z_min
      msg.data[14] = Z_max_;            // Z_max
      ts_pub_.publish(msg);
    }
    
    // Lyapunov function (discrete)
    {
      std_msgs::Float64MultiArray msg;
      msg.data.resize(4);
      msg.data[0] = V;                  // V(k) = x(k)^T P x(k)
      msg.data[1] = delta_V;            // ΔV(k) EMA-filtered for smooth display
      msg.data[2] = x.norm();           // ||x(k)||
      msg.data[3] = (delta_V < 0) ? 1.0 : 0.0;  // Decreasing flag (filtered)
      lyapunov_pub_.publish(msg);
    }
  }

  void publishVisualization(const cv::Mat& bgr, const std::vector<cv::Point2f>& current_corners,
                            double Z_est, double x_norm)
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
    
    // Draw current points and trajectories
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
          float alpha = static_cast<float>(j) / trajectories_[i].size();
          cv::Scalar color = trajectory_colors[i] * alpha;
          int thickness = (j > trajectories_[i].size() - 10) ? 2 : 1;
          cv::line(viz, trajectories_[i][j-1], trajectories_[i][j], color, thickness, cv::LINE_AA);
        }
      }
    }
    
    // Status
    std::string status = converged_ ? "TS-PDC-LMI-D CONVERGED" : "TS-PDC-LMI-D SERVOING";
    cv::Scalar status_color = converged_ ? cv::Scalar(0, 255, 0) : cv::Scalar(255, 165, 0);
    cv::putText(viz, status, cv::Point(10, 30),
                cv::FONT_HERSHEY_SIMPLEX, 0.8, status_color, 2);
    
    // Info
    char info[128];
    snprintf(info, sizeof(info), "Z: %.3f m  ||x||: %.6f  Ts: %.3f s", Z_est, x_norm, Ts_);
    cv::putText(viz, info, cv::Point(10, 60),
                cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(255, 255, 255), 2);
    char info2[128];
    snprintf(info2, sizeof(info2), "max|e_axis|: %.1f px (conv < %.1f)",
             last_max_px_err_, conv_thresh_px_);
    cv::putText(viz, info2, cv::Point(10, 85),
                cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(255, 255, 255), 2);
    
    snprintf(info, sizeof(info), "h_close=%.2f  h_far=%.2f", current_h_close_, current_h_far_);
    cv::putText(viz, info, cv::Point(10, 105),
                cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 255, 255), 1);
    
    cv::putText(viz, "Discrete-Time Chaumette Reduced Error (6D)", cv::Point(10, 125),
                cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(200, 200, 200), 1);

    // Per-point error readout (all 8 components, pixels): current - desired
    if (current_corners.size() == 4) {
      int py = 148;
      for (int i = 0; i < 4; i++) {
        double ex = current_corners[i].x - desired_pixels_[i].x;
        double ey = current_corners[i].y - desired_pixels_[i].y;
        bool ok = (std::fabs(ex) < conv_thresh_px_) && (std::fabs(ey) < conv_thresh_px_);
        cv::Scalar pcol = ok ? cv::Scalar(0, 255, 0) : cv::Scalar(0, 200, 255);
        char pbuf[64];
        snprintf(pbuf, sizeof(pbuf), "p%d:(%+.1f,%+.1f)%s", i, ex, ey, ok ? " ok" : "");
        cv::putText(viz, pbuf, cv::Point(10, py), cv::FONT_HERSHEY_SIMPLEX, 0.42, pcol, 1);
        py += 18;
      }
    }
    
    // TS membership bar
    int bar_x = 10, bar_y = 125, bar_w = 200, bar_h = 20;
    cv::rectangle(viz, cv::Point(bar_x, bar_y), cv::Point(bar_x + bar_w, bar_y + bar_h),
                  cv::Scalar(50, 50, 50), -1);
    int h_close_width = static_cast<int>(current_h_close_ * bar_w);
    cv::rectangle(viz, cv::Point(bar_x, bar_y), cv::Point(bar_x + h_close_width, bar_y + bar_h),
                  cv::Scalar(0, 200, 0), -1);
    cv::rectangle(viz, cv::Point(bar_x + h_close_width, bar_y), cv::Point(bar_x + bar_w, bar_y + bar_h),
                  cv::Scalar(200, 100, 0), -1);
    cv::rectangle(viz, cv::Point(bar_x, bar_y), cv::Point(bar_x + bar_w, bar_y + bar_h),
                  cv::Scalar(255, 255, 255), 1);
    cv::putText(viz, "close", cv::Point(bar_x + 5, bar_y + 15),
                cv::FONT_HERSHEY_SIMPLEX, 0.4, cv::Scalar(0, 0, 0), 1);
    cv::putText(viz, "far", cv::Point(bar_x + bar_w - 30, bar_y + 15),
                cv::FONT_HERSHEY_SIMPLEX, 0.4, cv::Scalar(255, 255, 255), 1);
    
    // Legend
    cv::rectangle(viz, cv::Point(10, viz.rows - 80), cv::Point(240, viz.rows - 10),
                  cv::Scalar(40, 40, 40), -1);
    cv::putText(viz, "Green: Desired (s*)", cv::Point(15, viz.rows - 60),
                cv::FONT_HERSHEY_SIMPLEX, 0.45, desired_color, 1);
    cv::putText(viz, "Red: Current (s)", cv::Point(15, viz.rows - 40),
                cv::FONT_HERSHEY_SIMPLEX, 0.45, current_color, 1);
    cv::putText(viz, "Discrete LMI Stability", cv::Point(15, viz.rows - 20),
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
    cmd.header.stamp = ros::Time::now();
    cmd.header.frame_id = command_frame_;
    cmd.twist.linear.x = cmd.twist.linear.y = cmd.twist.linear.z = 0.0;
    cmd.twist.angular.x = cmd.twist.angular.y = cmd.twist.angular.z = 0.0;
    publishTwist(cmd);
    
    ROS_WARN_THROTTLE(0.5, "[TS-IBVS-LMI-D] Target lost, count=%d/%d",
                      target_lost_count_, max_lost_frames_);
  }
};

// =============================================
// MAIN
// =============================================

int main(int argc, char** argv)
{
  ros::init(argc, argv, "ur5e_ts_ibvs_lmi_discrete");
  ros::NodeHandle nh("~");
  
  UR5eTSIBVSLMIDiscrete node(nh);
  
  ros::spin();
  return 0;
}
