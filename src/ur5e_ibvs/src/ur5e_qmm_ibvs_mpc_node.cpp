/**
 * @file ur5e_qmm_ibvs_mpc_node.cpp
 * @brief Quasi-Min-Max MPC for Image-Based Visual Servoing with TP Model
 *
 * THEORETICAL FOUNDATION:
 * =======================
 * Implements the quasi-min-max MPC-based IBVS controller from:
 *   Wang et al. (2014) "Quasi-Min-Max MPC for IBVS with TP Model Transformation"
 *     Asian Journal of Control, Vol.17, No.2, pp.402-416
 *   Wang et al. (2020) "An Efficient TP Model Transformation Algorithm for
 *     Robust Visual Servoing in the Presence of Uncertain Data"
 *     Acta Polytechnica Hungarica, Vol.17, No.6
 *
 * KEY FEATURES (paper-faithful):
 * - Per-point 2D errors e_j ∈ R^2 in pixel coordinates (j=1,...,4)
 * - Pixel-coordinate Jacobian J_m(P_j) from Eq.(13)/(4) of the papers
 * - Online LMI optimization via Python CVXPY service (Eqs.15-21 / 17-23)
 * - Input constraints via MPC; the solver only clips tiny numerical violations
 * - Visibility constraints via MPC output LMIs
 * - Fixed sampling time Ts (default 0.04s per 2014 paper)
 * - TP vertex matrices from offline UD+HOSVD (2020 method)
 *
 * VISION PIPELINE: Unchanged from ur5e_ts_ibvs_lmi_node.cpp
 *   HSV red detection → contour → minAreaRect corners → temporal matching
 *   → ViSP pose estimation (DEMENTHON+VIRTUAL_VS) with area-based fallback
 *   → Visualization overlay (desired/current points, trajectories, status)
 *
 * @author Generated for UR5e IBVS Project
 * @date 2026
 */

#include <ros/ros.h>
#include <image_transport/image_transport.h>
#include <sensor_msgs/Image.h>
#include <sensor_msgs/image_encodings.h>
#include <sensor_msgs/CameraInfo.h>
#include <geometry_msgs/TwistStamped.h>
#include <geometry_msgs/Vector3Stamped.h>
#include <std_msgs/Float64MultiArray.h>

#include <sstream>
#include <iomanip>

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

#include <ur5e_ibvs/SolveMPC.h>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>
#include <tf2_geometry_msgs/tf2_geometry_msgs.h>
#include "ur5e_ibvs/data_recorder.h"

#include <string>
#include <vector>
#include <cmath>
#include <algorithm>
#include <fstream>
#include <mutex>
#include <atomic>

/**
 * @class UR5eQMMIBVSMPC
 * @brief Quasi-Min-Max MPC IBVS Controller (Wang 2014/2020)
 */
class UR5eQMMIBVSMPC
{
public:
  UR5eQMMIBVSMPC(ros::NodeHandle& nh)
    : nh_(nh),
      it_(nh_),
      tf_listener_(tf_buffer_),
      target_lost_count_(0),
      first_detection_(true),
      converged_(false),
      convergence_count_(0),
      has_new_vision_data_(false),
      prev_time_(0.0),
      lyap_V_prev_(0.0),
      smooth_Z_(0.4),
      has_smooth_Z_(false),
      last_control_time_sec_(0.0),
      last_vc_(Eigen::VectorXd::Zero(6)),
      last_solve_stamp_(0.0),
      mpc_active_(false)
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
    // Optional output frame for moveit_servo. When set to a URDF link such as
    // tool0, commands are rotated from the camera optical frame into that link
    // before publishing because moveit_servo rejects non-URDF frames.
    nh_.param<std::string>("output_frame", output_frame_, "");
    nh_.param<bool>("compensate_reference_point", compensate_reference_point_, true);
    nh_.param<bool>("debug_twist_transform", debug_twist_transform_, false);

    // Camera intrinsics
    nh_.param<double>("cam_px", px_, 554.254691191187);
    nh_.param<double>("cam_py", py_, 554.254691191187);
    nh_.param<double>("cam_u0", u0_, 320.5);
    nh_.param<double>("cam_v0", v0_, 240.5);
    std::string camera_info_topic;
    nh_.param<std::string>("camera_info_topic", camera_info_topic, "");
    nh_.param<double>("camera_info_timeout", camera_info_timeout_, 5.0);
    if (!camera_info_topic.empty()) {
      tryUpdateIntrinsicsFromTopic(camera_info_topic);
    }

    // Target parameters
    nh_.param<double>("cube_size", cube_size_, 0.05);
    // Per-axis cube/target dimensions (m). If unset, fall back to cube_size
    // (legacy square assumption). Real cube here is 7.5 cm x 6.0 cm.
    nh_.param<double>("cube_width",  cube_width_,  cube_size_);
    nh_.param<double>("cube_height", cube_height_, cube_size_);
    // Compatibility aliases used by classic/TS real launches.
    nh_.param<double>("cube_size_x", cube_width_,  cube_width_);
    nh_.param<double>("cube_size_y", cube_height_, cube_height_);
    nh_.param<double>("desired_Z", desired_Z_, 0.4);

    // Optional D435 aligned-depth override for the common IBVS depth Z.
    // Classic and TS use the RealSense depth stream on the real robot; using
    // only planar PnP/area in QMM makes Z jump and creates circular oscillation
    // because the current Jacobian is built with the wrong depth.
    std::string depth_topic;
    nh_.param<std::string>("depth_topic", depth_topic,
                 std::string("/camera/aligned_depth_to_color/image_raw"));
    nh_.param<int>("depth_window", depth_window_, 4);
    nh_.param<double>("depth_min", depth_min_, 0.05);
    nh_.param<double>("depth_max", depth_max_, 5.0);
    nh_.param<bool>("use_depth_for_Z", use_depth_for_Z_, true);

    // MPC parameters (from paper)
    nh_.param<double>("Ts", Ts_, 0.04);    // Sampling time (2014 paper: 40ms)
    nh_.param<double>("v_max_linear", v_max_linear_, 0.25);   // m/s (paper Table I)
    nh_.param<double>("v_max_angular", v_max_angular_, 0.25);  // rad/s (paper Table I)
    nh_.param<double>("v_max_lateral", v_max_lateral_, v_max_linear_);
    nh_.param<double>("v_max_depth", v_max_depth_, v_max_linear_);
    nh_.param<double>("convergence_threshold_px", convergence_threshold_px_, 2.0);

    // Rectangular visibility bounds (pixels) — Wang 2014 Eq.(22)/(23)
    // Features must stay within [u_min,u_max] x [v_min,v_max] in the image
    nh_.param<double>("u_min_vis", u_min_vis_, 20.0);
    nh_.param<double>("u_max_vis", u_max_vis_, 620.0);
    nh_.param<double>("v_min_vis", v_min_vis_, 20.0);
    nh_.param<double>("v_max_vis", v_max_vis_, 460.0);

    // Velocity decay time constant (seconds)
    // Between MPC solves, velocity decays as exp(-t/tau) to prevent overshoot
    // from holding a stale velocity while the Jacobian changes (esp. during Z approach).
    // Effective application time ≈ tau, NOT the full inter-MPC interval.
    nh_.param<double>("velocity_decay_tau", velocity_decay_tau_, 0.2);
    nh_.param<bool>("use_velocity_decay", use_velocity_decay_, false);
    nh_.param<double>("command_filter_alpha", command_filter_alpha_, 0.45);
    nh_.param<double>("stale_command_timeout", stale_command_timeout_, 0.35);
    if (velocity_decay_tau_ <= 1e-3) {
      ROS_WARN("[QMM-MPC] velocity_decay_tau=%.3f too small; clamping to 0.2", velocity_decay_tau_);
      velocity_decay_tau_ = 0.2;
    }
    if (command_filter_alpha_ <= 0.0 || command_filter_alpha_ > 1.0) {
      ROS_WARN("[QMM-MPC] command_filter_alpha=%.3f out of (0,1]; clamping to 1.0", command_filter_alpha_);
      command_filter_alpha_ = 1.0;
    }
    if (stale_command_timeout_ < Ts_) {
      stale_command_timeout_ = 3.0 * Ts_;
    }

    // Depth bounds for parameter clamping (transformation space Ω)
    nh_.param<double>("Z_min", Z_min_, 0.15);
    nh_.param<double>("Z_max", Z_max_, 1.2);

    // EMA smoothing factors (alpha = weight on NEW measurement, in (0,1])
    // depth_ema_alpha: higher -> less lag in Z (matters during approach).
    // corner_ema_alpha: higher -> less lag in pixel features.
    nh_.param<double>("depth_ema_alpha", depth_ema_alpha_, 0.7);
    nh_.param<double>("corner_ema_alpha", corner_ema_alpha_, 0.85);
    // Threshold on the sum-of-squared per-corner displacement that triggers
    // the "large corner motion" warning. cost = Σ_i (Δx_i² + Δy_i²) over the
    // 4 corners, so threshold T corresponds to mean per-corner motion
    // sqrt(T/4) px/frame. Default 40000 → ~100 px/corner/frame, which
    // tolerates real-robot motion + minAreaRect jitter without spuriously
    // disabling temporal matching.
    nh_.param<double>("corner_reset_cost", corner_reset_cost_, 40000.0);
    if (depth_ema_alpha_ <= 0.0 || depth_ema_alpha_ > 1.0) {
      ROS_WARN("[QMM-MPC] depth_ema_alpha=%.3f out of (0,1]; clamping to 0.7", depth_ema_alpha_);
      depth_ema_alpha_ = 0.7;
    }
    if (corner_ema_alpha_ <= 0.0 || corner_ema_alpha_ > 1.0) {
      ROS_WARN("[QMM-MPC] corner_ema_alpha=%.3f out of (0,1]; clamping to 0.85", corner_ema_alpha_);
      corner_ema_alpha_ = 0.85;
    }

    // Target tracking
    nh_.param<int>("max_lost_frames", max_lost_frames_, 10);

    // HSV thresholds for red detection
    nh_.param<int>("h_low1", h_low1_, 0);
    nh_.param<int>("h_high1", h_high1_, 10);
    nh_.param<int>("h_low2", h_low2_, 170);
    nh_.param<int>("h_high2", h_high2_, 179);
    nh_.param<int>("s_min", s_min_, 100);
    nh_.param<int>("v_min", v_min_, 100);
    nh_.param<double>("min_area", min_area_, 100.0);

    // Initialize ViSP camera parameters
    cam_.initPersProjWithoutDistortion(px_, py_, u0_, v0_);

    // =============================================
    // COMPUTE DESIRED PIXEL POSITIONS
    // =============================================
    computeDesiredPixelPositions();

    // =============================================
    // MPC SERVICE CLIENT
    // =============================================
    std::string solver_service;
    nh_.param<std::string>("solver_service", solver_service,
                           "/qmm_mpc_solver_node/solve_mpc");
    ROS_INFO("[QMM-MPC] Waiting for solver service: %s", solver_service.c_str());
    mpc_client_ = nh_.serviceClient<ur5e_ibvs::SolveMPC>(solver_service);
    // Don't block startup waiting — check availability in control loop

    // =============================================
    // SETUP ROS PUBLISHERS/SUBSCRIBERS
    // =============================================

    image_sub_ = it_.subscribe(image_topic_, 1, &UR5eQMMIBVSMPC::imageCb, this);
    if (use_depth_for_Z_ && !depth_topic.empty()) {
      depth_sub_ = nh_.subscribe(depth_topic, 1, &UR5eQMMIBVSMPC::depthCb, this);
      ROS_INFO_STREAM("[QMM-MPC] Subscribing to depth topic: " << depth_topic
                      << " (window=" << depth_window_ << ")");
    }
    twist_pub_ = nh_.advertise<geometry_msgs::TwistStamped>(servo_topic_, 1);

    // Debug/visualization publishers
    error_pub_ = nh_.advertise<std_msgs::Float64MultiArray>("/qmm_ibvs_mpc/error", 10);
    mpc_info_pub_ = nh_.advertise<std_msgs::Float64MultiArray>("/qmm_ibvs_mpc/mpc_info", 10);
    lyapunov_pub_ = nh_.advertise<std_msgs::Float64MultiArray>("/qmm_ibvs_mpc/lyapunov", 10);
    viz_pub_ = it_.advertise("/qmm_ibvs_mpc/visualization", 1);

    // =============================================
    // CONTROL TIMER at fixed Ts
    // =============================================
    control_timer_ = nh_.createTimer(ros::Duration(Ts_),
                                     &UR5eQMMIBVSMPC::controlTimerCb, this);

    // Fast timer at ~30Hz: republishes the latest MPC velocity between solves.
    // Between MPC solves (~2-5Hz), the robot would otherwise receive no
    // commands and decelerate/stop. By default, the velocity is held unchanged
    // between solves (paper-faithful zero-order hold). Optional decay/filtering
    // is available only as a practical debugging aid and is disabled by launch.
    fast_timer_ = nh_.createTimer(ros::Duration(1.0/30.0),
                                  &UR5eQMMIBVSMPC::fastTimerCb, this);

    // Common CSV recorder used by the comparison metric script.
    rec_.init(nh_, "qmm_mpc", &tf_buffer_);

    // Print startup info
    printStartupInfo();
  }

  ~UR5eQMMIBVSMPC()
  {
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
  ros::Subscriber depth_sub_;
  ros::Publisher twist_pub_;
  ros::Publisher error_pub_;
  ros::Publisher mpc_info_pub_;
  ros::Publisher lyapunov_pub_;
  ros::ServiceClient mpc_client_;
  ros::Timer control_timer_;
  ros::Timer fast_timer_;  // 30Hz velocity republish between MPC solves
  tf2_ros::Buffer tf_buffer_;
  tf2_ros::TransformListener tf_listener_;
  ur5e_ibvs::DataRecorder rec_;

  std::string image_topic_;
  std::string servo_topic_;
  std::string command_frame_;
  std::string output_frame_;
  bool compensate_reference_point_;
  bool first_twist_published_{false};
  bool debug_twist_transform_;
  std::atomic_bool control_busy_{false};

  // =============================================
  // CAMERA PARAMETERS
  // =============================================
  vpCameraParameters cam_;
  double px_, py_, u0_, v0_;
  double camera_info_timeout_;
  cv::Mat latest_depth_;
  std::string latest_depth_encoding_;
  std::mutex depth_mutex_;
  bool use_depth_for_Z_;
  int depth_window_;
  double depth_min_;
  double depth_max_;

  // =============================================
  // TARGET PARAMETERS
  // =============================================
  double cube_size_;
  double cube_width_;
  double cube_height_;
  double desired_Z_;
  double convergence_threshold_px_;
  double depth_ema_alpha_;
  double corner_ema_alpha_;
  double corner_reset_cost_;
  int max_lost_frames_;

  // =============================================
  // MPC PARAMETERS
  // =============================================
  double Ts_;             // Fixed sampling time
  double v_max_linear_;
  double v_max_lateral_;
  double v_max_depth_;
  double v_max_angular_;
  double u_min_vis_, u_max_vis_;  // Rectangular visibility bounds (pixels)
  double v_min_vis_, v_max_vis_;
  double Z_min_, Z_max_;  // Depth bounds (transformation space Ω)
  double velocity_decay_tau_;  // Exponential decay time constant (s)
  bool use_velocity_decay_;    // Practical Gazebo smoothing between solves
  double command_filter_alpha_; // Low-pass weight on new MPC command
  double stale_command_timeout_; // Stop replaying old commands after this age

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
  static const int CONVERGENCE_FRAMES = 3;

  std::vector<cv::Point2f> prev_corners_;
  std::vector<cv::Point2f> smooth_corners_; // EMA-filtered corners
  cv::Point2f desired_pixels_[4];      // Desired pixel positions s_j*
  double desired_uc_[4], desired_vc_[4]; // Desired centered-pixel coords
  std::vector<std::vector<cv::Point2f>> trajectories_;
  static const int MAX_TRAJECTORY_LENGTH = 200;

  // Lyapunov tracking
  double prev_time_;
  double lyap_V_prev_;

  // Depth smoothing (EMA) — reduces Jacobian oscillation from noisy pose
  double smooth_Z_;
  bool has_smooth_Z_;

  // Actual dt tracking (for Ts correction)
  double last_control_time_sec_;   // Wall clock of last MPC call
  ros::Time last_viz_time_;         // Rate-limit visualization

  // Fast velocity republish: hold last MPC velocity between solves
  Eigen::VectorXd last_vc_;        // Last MPC velocity (6D), zero-initialized
  double last_solve_stamp_;         // When last MPC solve completed
  bool mpc_active_;                 // True when MPC has started producing velocities

  // =============================================
  // VISION DATA (shared between image CB and control timer)
  // =============================================
  std::mutex vision_mutex_;
  bool has_new_vision_data_;

  // Latest vision output (protected by vision_mutex_)
  std::vector<cv::Point2f> latest_corners_;
  double latest_Z_;
  cv::Mat latest_bgr_;
  std::vector<std::vector<cv::Point>> latest_contours_;
  size_t latest_best_contour_;

  // =============================================
  // INITIALIZATION METHODS
  // =============================================

  void tryUpdateIntrinsicsFromTopic(const std::string& topic)
  {
    ROS_INFO_STREAM("[QMM-MPC] Waiting up to " << camera_info_timeout_
                    << "s for CameraInfo on " << topic);
    auto msg = ros::topic::waitForMessage<sensor_msgs::CameraInfo>(
        topic, nh_, ros::Duration(camera_info_timeout_));
    if (!msg) {
      ROS_WARN_STREAM("[QMM-MPC] No CameraInfo on " << topic
                      << " within timeout. Falling back to cam_px/cam_py/cam_u0/cam_v0 ("
                      << px_ << ", " << py_ << ", " << u0_ << ", " << v0_ << ").");
      return;
    }
    if (msg->K.size() < 9 || msg->K[0] == 0.0 || msg->K[4] == 0.0) {
      ROS_WARN("[QMM-MPC] CameraInfo K matrix invalid; keeping fallback intrinsics.");
      return;
    }
    px_ = msg->K[0];
    py_ = msg->K[4];
    u0_ = msg->K[2];
    v0_ = msg->K[5];
    ROS_INFO_STREAM("[QMM-MPC] Loaded intrinsics from " << topic
                    << ": fx=" << px_ << " fy=" << py_
                    << " cx=" << u0_ << " cy=" << v0_);
  }

  void depthCb(const sensor_msgs::ImageConstPtr& msg)
  {
    try {
      cv_bridge::CvImageConstPtr cv_ptr = cv_bridge::toCvShare(msg, msg->encoding);
      std::lock_guard<std::mutex> lk(depth_mutex_);
      latest_depth_ = cv_ptr->image.clone();
      latest_depth_encoding_ = msg->encoding;
    } catch (const cv_bridge::Exception& e) {
      ROS_ERROR_THROTTLE(2.0, "[QMM-MPC] depth cv_bridge error: %s", e.what());
    }
  }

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
    int u0p = std::max(0, iu - w);
    int u1p = std::min(depth.cols - 1, iu + w);
    int v0p = std::max(0, iv - w);
    int v1p = std::min(depth.rows - 1, iv + w);
    if (u0p > u1p || v0p > v1p) return false;

    const bool is_16u = (enc == sensor_msgs::image_encodings::TYPE_16UC1) ||
                        (enc == "16UC1") || (enc == sensor_msgs::image_encodings::MONO16);
    const bool is_32f = (enc == sensor_msgs::image_encodings::TYPE_32FC1) ||
                        (enc == "32FC1");
    if (!is_16u && !is_32f) {
      ROS_WARN_THROTTLE(5.0, "[QMM-MPC] Unsupported depth encoding: %s", enc.c_str());
      return false;
    }

    std::vector<double> samples;
    samples.reserve((u1p - u0p + 1) * (v1p - v0p + 1));
    for (int y = v0p; y <= v1p; y++) {
      for (int x = u0p; x <= u1p; x++) {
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

  bool sampleTargetDepth(const std::vector<cv::Point2f>& corners, double& Z)
  {
    std::vector<double> zs;
    zs.reserve(5);

    cv::Point2f centroid(0.f, 0.f);
    for (const auto& p : corners) centroid += p;
    centroid *= 0.25f;

    double zc = 0.0;
    if (sampleDepthAt(centroid.x, centroid.y, zc)) zs.push_back(zc);
    for (const auto& p : corners) {
      double zi = 0.0;
      if (sampleDepthAt(p.x, p.y, zi)) zs.push_back(zi);
    }

    if (zs.empty()) return false;
    std::nth_element(zs.begin(), zs.begin() + zs.size() / 2, zs.end());
    Z = zs[zs.size() / 2];
    return true;
  }

  /**
   * @brief Compute desired pixel positions from target geometry
   */
  void computeDesiredPixelPositions()
  {
    // Per-axis half extents in normalized image coordinates.
    // The cube/target may be rectangular (e.g. 7.5 cm x 6.0 cm), so accept
    // separate cube_width (x, m) and cube_height (y, m). Falls back to the
    // legacy square cube_size if the per-axis params are not provided.
    const double half_x_norm = (cube_width_  / 2.0) / desired_Z_;
    const double half_y_norm = (cube_height_ / 2.0) / desired_Z_;

    // Desired features in normalized coordinates (same ordering as baseline)
    double s_star_norm[4][2] = {
      {-half_x_norm, -half_y_norm},  // Point 0: top-left
      { half_x_norm, -half_y_norm},  // Point 1: top-right
      { half_x_norm,  half_y_norm},  // Point 2: bottom-right
      {-half_x_norm,  half_y_norm}   // Point 3: bottom-left
    };

    for (int i = 0; i < 4; i++) {
      // Convert to pixel coordinates
      desired_pixels_[i] = cv::Point2f(
        s_star_norm[i][0] * px_ + u0_,
        s_star_norm[i][1] * py_ + v0_
      );
      // Centered pixel coordinates (u - u0, v - v0)
      desired_uc_[i] = desired_pixels_[i].x - u0_;
      desired_vc_[i] = desired_pixels_[i].y - v0_;
    }

    ROS_INFO("[QMM-MPC] Desired pixel positions:");
    for (int i = 0; i < 4; i++) {
      ROS_INFO("  s*_%d = (%.1f, %.1f) px, centered=(%.1f, %.1f)",
               i, desired_pixels_[i].x, desired_pixels_[i].y,
               desired_uc_[i], desired_vc_[i]);
    }
  }

  void printStartupInfo()
  {
    ROS_INFO_STREAM("==========================================================");
    ROS_INFO_STREAM("[QMM-MPC] Quasi-Min-Max MPC for IBVS (Wang 2014/2020)");
    ROS_INFO_STREAM("[QMM-MPC] Per-point 2D pixel errors, online LMI solver");
    ROS_INFO_STREAM("==========================================================");
    ROS_INFO_STREAM("[QMM-MPC] Camera: px=" << px_ << " py=" << py_
                    << " u0=" << u0_ << " v0=" << v0_);
    ROS_INFO_STREAM("[QMM-MPC] Target: cube_w=" << cube_width_
                    << "m cube_h=" << cube_height_
                    << "m, desired_Z=" << desired_Z_ << "m");
    ROS_INFO_STREAM("[QMM-MPC] Ts=" << Ts_ << "s, v_max_lin=" << v_max_linear_
                    << " v_max_lat=" << v_max_lateral_
                    << " v_max_z=" << v_max_depth_
                    << " v_max_ang=" << v_max_angular_
                    << " vis=[" << u_min_vis_ << "," << u_max_vis_
                    << "]x[" << v_min_vis_ << "," << v_max_vis_ << "]");
    ROS_INFO_STREAM("[QMM-MPC] Depth bounds: Z∈[" << Z_min_ << ", " << Z_max_ << "]");
    ROS_INFO_STREAM("[QMM-MPC] Publishing to: " << servo_topic_
                    << " in frame: " << command_frame_);
    ROS_INFO_STREAM("==========================================================");
  }

  // =============================================
  // PIXEL-COORDINATE IMAGE JACOBIAN (Eq.13/4)
  // =============================================

  /**
   * @brief Build the 2x6 pixel-coordinate Jacobian for a single point.
   *
   * From Wang 2020 Eq.(13) / Wang 2014 Eq.(4):
    *   J_si = [[-kx/z,     0,   (u-u0)/z,  (u-u0)(v-v0)/ky,  -(kx+(u-u0)^2/kx),   kx(v-v0)/ky],
    *           [    0,  -ky/z,   (v-v0)/z,  ky+(v-v0)^2/ky,   -(u-u0)(v-v0)/kx,  -ky(u-u0)/kx]]
   *
   * @param u_px Pixel x-coordinate
   * @param v_px Pixel y-coordinate
   * @param Z    Depth in meters
   */
  Eigen::Matrix<double, 2, 6> buildPixelJacobian(double u_px, double v_px, double Z)
  {
    double uc = u_px - u0_;   // Centered pixel u
    double vc = v_px - v0_;   // Centered pixel v
    double inv_z = 1.0 / Z;

    Eigen::Matrix<double, 2, 6> J;
    // Row 0
    J(0, 0) = -px_ * inv_z;
    J(0, 1) = 0.0;
    J(0, 2) = uc * inv_z;
    J(0, 3) = uc * vc / py_;
    J(0, 4) = -(px_ + uc * uc / px_);
    J(0, 5) = px_ * vc / py_;
    // Row 1
    J(1, 0) = 0.0;
    J(1, 1) = -py_ * inv_z;
    J(1, 2) = vc * inv_z;
    J(1, 3) = py_ + vc * vc / py_;
    J(1, 4) = -(uc * vc / px_);
    J(1, 5) = -py_ * uc / px_;

    return J;
  }

  // =============================================
  // FEATURE DETECTION AND POSE ESTIMATION
  // (Unchanged from baseline)
  // =============================================

  bool computePoseFromCorners(const std::vector<cv::Point2f>& corners, vpHomogeneousMatrix& cMo)
  {
    if (corners.size() != 4) return false;

    vpPose pose;
    // Per-axis half extents (rectangular target supported).
    double half_w = cube_width_  / 2.0;
    double half_h = cube_height_ / 2.0;
    vpPoint pts[4];
    pts[0].setWorldCoordinates(-half_w, -half_h, 0);
    pts[1].setWorldCoordinates( half_w, -half_h, 0);
    pts[2].setWorldCoordinates( half_w,  half_h, 0);
    pts[3].setWorldCoordinates(-half_w,  half_h, 0);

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
      ROS_WARN_THROTTLE(2.0, "[QMM-MPC] vpPose failed: %s", e.what());
      return false;
    }
  }

  double estimateDepthFromArea(double area)
  {
    double f_avg = (px_ + py_) / 2.0;
    // For a rectangular target with physical area = w*h, the projected
    // pixel area scales as (w*h)*f^2/Z^2, so Z = sqrt(w*h)*f / sqrt(area).
    double Z_est = std::sqrt(cube_width_ * cube_height_) * f_avg / std::sqrt(area);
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

    // Search the full D4 corner-order group (4 rotations x 2 windings).
    // cv::minAreaRect can flip CW/CCW winding as the real rectangular cube is
    // rotated in hand; if QMM only tries cyclic rotations, the feature vector
    // can become mirrored and the MPC will translate instead of rotating.
    for (int reflect = 0; reflect < 2; reflect++) {
      for (int rot = 0; rot < 4; rot++) {
        float cost = 0;
        for (int i = 0; i < 4; i++) {
          int idx = reflect ? ((4 - i + rot) % 4) : ((i + rot) % 4);
          float dx = current[idx].x - prev_corners_[i].x;
          float dy = current[idx].y - prev_corners_[i].y;
          cost += dx*dx + dy*dy;
        }

        if (cost < best_cost) {
          best_cost = cost;
          best_match.clear();
          for (int i = 0; i < 4; i++) {
            int idx = reflect ? ((4 - i + rot) % 4) : ((i + rot) % 4);
            best_match.push_back(current[idx]);
          }
        }
      }
    }

    if (best_cost > corner_reset_cost_) {
      // Best cyclic rotation still produced a large per-frame jump.
      // Keep the best-rotation match (more stable than the raw orderCorners
      // output) and warn (throttled). Do NOT set first_detection_ = true:
      // doing so disables the next frame's matching AND the EMA smoothing,
      // which causes the feature vector to permute, the IBVS error to spike
      // by hundreds of pixels, and the QMM-MPC problem to become infeasible.
      ROS_WARN_THROTTLE(1.0,
        "[QMM-MPC] Large corner motion (cost=%.0f > %.0f); keeping best match",
        best_cost, corner_reset_cost_);
      return best_match;
    }

    return best_match;
  }

  // =============================================
  // MAIN IMAGE CALLBACK (vision only)
  // =============================================

  void imageCb(const sensor_msgs::ImageConstPtr& msg)
  {
    // 1. Convert ROS Image → OpenCV BGR
    cv::Mat bgr;
    try {
      bgr = cv_bridge::toCvShare(msg, "bgr8")->image.clone();
    } catch (const cv_bridge::Exception& e) {
      ROS_ERROR_THROTTLE(1.0, "[QMM-MPC] cv_bridge error: %s", e.what());
      handleTargetLost();
      return;
    }

    if (bgr.empty()) {
      ROS_WARN_THROTTLE(1.0, "[QMM-MPC] Empty image.");
      handleTargetLost();
      return;
    }

    // 2. BGR → HSV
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
      ROS_WARN_THROTTLE(1.0, "[QMM-MPC] No red region detected.");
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
      ROS_WARN_THROTTLE(1.0, "[QMM-MPC] Region too small (area=%.1f).", bestArea);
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

    // EMA corner smoothing to reduce minAreaRect jitter
    // Alpha close to 1.0 = fast response (minimal lag), less smoothing
    // Alpha close to 0.0 = heavy smoothing but introduces tracking lag
    // 0.85 balances jitter rejection with minimal phase lag for MPC
    if (smooth_corners_.size() == 4 && !first_detection_) {
      const double alpha = corner_ema_alpha_;  // ROS param, 0=all old, 1=all new
      for (int i = 0; i < 4; i++) {
        corners[i].x = static_cast<float>(alpha * corners[i].x + (1.0 - alpha) * smooth_corners_[i].x);
        corners[i].y = static_cast<float>(alpha * corners[i].y + (1.0 - alpha) * smooth_corners_[i].y);
      }
    }
    smooth_corners_ = corners;

    prev_corners_ = corners;
    first_detection_ = false;

    // 7. Compute pose and depth
    vpHomogeneousMatrix cMo;
    bool pose_valid = computePoseFromCorners(corners, cMo);

    double Z_est;
    if (pose_valid) {
      Z_est = cMo[2][3];
    } else {
      Z_est = estimateDepthFromArea(bestArea);
      ROS_WARN_THROTTLE(2.0, "[QMM-MPC] Using area-based depth estimate");
    }

    if (use_depth_for_Z_) {
      double Z_depth = 0.0;
      if (sampleTargetDepth(corners, Z_depth)) {
        Z_est = Z_depth;
      } else {
        ROS_WARN_THROTTLE(2.0,
          "[QMM-MPC] Depth override enabled but no valid D435 depth sample; using vision Z=%.3f",
          Z_est);
      }
    }

    // Clamp Z to transformation space Ω bounds
    double Z_clamped = std::max(Z_min_, std::min(Z_max_, Z_est));

    // EMA smoothing on depth to reduce Jacobian oscillation.
    // ViSP pose estimation produces noisy Z, which makes the Jacobian
    // (~1/Z) jitter between steps. But too much smoothing lags the
    // real Z during the approach (Z 0.6 -> 0.4), giving a wrong
    // Jacobian and producing chatter on vx/vy. alpha = depth_ema_alpha_
    // (ROS param, default 0.7 = light smoothing, low lag).
    double Z_used;
    if (!has_smooth_Z_) {
      smooth_Z_ = Z_clamped;
      has_smooth_Z_ = true;
    } else {
      smooth_Z_ = depth_ema_alpha_ * Z_clamped
                + (1.0 - depth_ema_alpha_) * smooth_Z_;
    }
    Z_used = smooth_Z_;

    // 8. Store vision data for control timer (thread-safe)
    {
      std::lock_guard<std::mutex> lock(vision_mutex_);
      latest_corners_ = corners;
      latest_Z_ = Z_used;
      latest_bgr_ = bgr.clone();
      latest_contours_ = contours;
      latest_best_contour_ = best;
      has_new_vision_data_ = true;
    }
  }

  // =============================================
  // CONTROL TIMER CALLBACK (fixed Ts rate)
  // =============================================

  void controlTimerCb(const ros::TimerEvent&)
  {
    if (control_busy_.exchange(true)) {
      ROS_WARN_THROTTLE(2.0,
        "[QMM-MPC] Previous MPC solve is still running; skipping this tick. "
        "Increase Ts or use a faster solver for real-time operation.");
      return;
    }
    struct BusyReset {
      std::atomic_bool& flag;
      ~BusyReset() { flag.store(false); }
    } busy_reset{control_busy_};

    // Get latest vision data
    std::vector<cv::Point2f> corners;
    double Z_used;
    cv::Mat bgr;
    bool has_data;

    {
      std::lock_guard<std::mutex> lock(vision_mutex_);
      has_data = has_new_vision_data_;
      if (has_data) {
        corners = latest_corners_;
        Z_used = latest_Z_;
        bgr = latest_bgr_.clone();
        has_new_vision_data_ = false;  // Consume: don't re-process stale data
      }
    }

    if (!has_data || corners.size() != 4) {
      // No vision data yet
      if (mpc_active_ &&
          (ros::Time::now().toSec() - last_solve_stamp_) > stale_command_timeout_) {
        last_vc_.setZero();
        mpc_active_ = false;
        publishZeroTwist();
      }
      return;
    }

    double current_time = ros::Time::now().toSec();

    // =============================================
    // MEASURE ACTUAL ELAPSED TIME (for MPC model accuracy)
    // The timer fires at Ts_ but the service call + viz may take longer.
    // Use real dt so MPC prediction e(k+1) = e(k) + dt*J*vc is accurate.
    // =============================================
    double actual_dt = Ts_;  // default on first call
    if (last_control_time_sec_ > 0.0) {
      actual_dt = current_time - last_control_time_sec_;
      actual_dt = std::max(0.01, std::min(1.0, actual_dt));  // safety clamp
    }
    last_control_time_sec_ = current_time;

    // =============================================
    // COMPUTE PER-POINT PIXEL ERRORS AND JACOBIANS
    // =============================================
    // e_j = s_j - s_j* in pixel coordinates (Wang 2014/2020)
    Eigen::VectorXd errors_flat(8);  // 4 points × 2
    Eigen::VectorXd jacobians_flat(48);  // 4 points × 2 × 6

    double max_error_norm = 0.0;
    double total_error_norm_sq = 0.0;
    // Per-component (per-point, per-axis) absolute pixel error. Convergence
    // requires EVERY one of the 8 components (ex,ey for 4 points) to be below
    // the pixel threshold, not just an aggregate norm.
    double max_abs_err_px = 0.0;

    for (int j = 0; j < 4; j++) {
      double u_j = corners[j].x;
      double v_j = corners[j].y;

      // Per-point pixel error: e_j = s_j - s_j*
      double eu = u_j - desired_pixels_[j].x;
      double ev = v_j - desired_pixels_[j].y;
      errors_flat(2*j)     = eu;
      errors_flat(2*j + 1) = ev;

      double ej_norm = std::sqrt(eu*eu + ev*ev);
      max_error_norm = std::max(max_error_norm, ej_norm);
      max_abs_err_px = std::max(max_abs_err_px,
                                std::max(std::fabs(eu), std::fabs(ev)));
      total_error_norm_sq += eu*eu + ev*ev;

      // Per-point pixel Jacobian J_m(P_j): Eq.(13)/(4)
      // FAIR-COMPARISON CHOICE: evaluate (u, v) at the DESIRED features so all
      // three controllers (classic, TS-PDC, QMM) use the same desired feature
      // coordinates in the interaction matrix. Only the error e_j above uses
      // the live features; the depth Z_used remains the measured value. This
      // makes the executed-step Jacobian consistent with the desired-feature
      // depth polytope vertices.
      Eigen::Matrix<double, 2, 6> Jj = buildPixelJacobian(
          desired_pixels_[j].x, desired_pixels_[j].y, Z_used);
      for (int r = 0; r < 2; r++) {
        for (int c = 0; c < 6; c++) {
          jacobians_flat(j*12 + r*6 + c) = Jj(r, c);
        }
      }
    }

    double e_stacked_norm = std::sqrt(total_error_norm_sq);

    // =============================================
    // CHECK CONVERGENCE
    // Per-point, per-axis: EVERY one of the 8 pixel errors (ex,ey for the 4
    // points) must be below convergence_threshold_px_. max_abs_err_px is the
    // worst single component, so max_abs_err_px < thr <=> all 8 below thr.
    // =============================================
    if (converged_) {
      if (max_abs_err_px < convergence_threshold_px_ * 3.0) {
        last_vc_.setZero();
        mpc_active_ = false;
        publishZeroTwist();
        publishDebugTopics(errors_flat, Eigen::VectorXd::Zero(6), Z_used,
                           0.0, true, 0.0, lyap_V_prev_);
        publishVisualization(bgr, corners, Z_used, max_abs_err_px, true, 0.0);
        rec_.record(converged_, e_stacked_norm, lyap_V_prev_, std::nan(""), std::nan(""),
              Z_used, desired_Z_,
              0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
              corners, desired_pixels_, std::nan(""), std::nan(""),
              0.0, 1.0);
        ROS_INFO_THROTTLE(2.0, "[QMM-MPC] Holding (converged). max|e_axis|=%.2f px",
                          max_abs_err_px);
        return;
      } else {
        ROS_WARN("[QMM-MPC] Lost convergence! max||e_j||=%.2f px", max_error_norm);
        converged_ = false;
        convergence_count_ = 0;
      }
    } else {
      if (max_abs_err_px < convergence_threshold_px_) {
        convergence_count_++;
        if (convergence_count_ >= CONVERGENCE_FRAMES) {
          ROS_INFO("[QMM-MPC] *** CONVERGED! max|e_axis|=%.2f < %.2f px (all 8 components) ***",
                   max_abs_err_px, convergence_threshold_px_);
          converged_ = true;
          last_vc_.setZero();
          mpc_active_ = false;
          publishZeroTwist();
          publishDebugTopics(errors_flat, Eigen::VectorXd::Zero(6), Z_used,
                             0.0, true, 0.0, lyap_V_prev_);
          publishVisualization(bgr, corners, Z_used, max_abs_err_px, true, 0.0);
          rec_.record(converged_, e_stacked_norm, lyap_V_prev_, std::nan(""), std::nan(""),
                      Z_used, desired_Z_,
                      0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                      corners, desired_pixels_, std::nan(""), std::nan(""),
                      0.0, 1.0);
          return;
        }
      } else {
        convergence_count_ = 0;
      }
    }

    // =============================================
    // CALL MPC SOLVER SERVICE
    // =============================================
    if (!mpc_client_.exists()) {
      ROS_WARN_THROTTLE(2.0, "[QMM-MPC] Solver service not available yet");
      last_vc_.setZero();
      mpc_active_ = false;
      publishZeroTwist();
      return;
    }

    // =============================================
    // Wang 2014/2020: FIXED Ts in MPC model
    // =============================================
    // Wang 2014 Eq.(12): e(k+1) = e(k) + Ts*J_m*vc, with J_er = Ts*J_mr
    // The stability proof (Theorem 1) requires that the vertex LMI Eq.(19)
    // and the current-step LMI Eq.(18) use the SAME fixed Ts.
    // The vertex matrices form a convex hull at scale Ts — using a variable
    // actual_dt would destroy the convex hull guarantee and Lyapunov
    // invariant, causing oscillation.
    // Between MPC solves, the fast timer republishes vc at constant
    // magnitude (no decay), so the displacement matches Ts * vc per step.

    ur5e_ibvs::SolveMPC srv;
    srv.request.errors_flat.assign(errors_flat.data(), errors_flat.data() + 8);
    srv.request.jacobians_flat.assign(jacobians_flat.data(), jacobians_flat.data() + 48);
    srv.request.Ts = Ts_;  // Fixed sampling time (paper Theorem 1 requires this)
    srv.request.v_max_linear = v_max_linear_;
    srv.request.v_max_angular = v_max_angular_;
    srv.request.v_max_lateral = v_max_lateral_;
    srv.request.v_max_depth = v_max_depth_;

    // Rectangular visibility bounds (Wang 2014 Eq.22/23)
    srv.request.u_min = u_min_vis_;
    srv.request.u_max = u_max_vis_;
    srv.request.v_min = v_min_vis_;
    srv.request.v_max = v_max_vis_;

    // Desired pixel positions for per-point error bound computation
    srv.request.desired_positions_flat.resize(8);
    for (int j = 0; j < 4; j++) {
      srv.request.desired_positions_flat[2*j]     = desired_pixels_[j].x;
      srv.request.desired_positions_flat[2*j + 1] = desired_pixels_[j].y;
    }

    bool call_ok = mpc_client_.call(srv);

    if (!call_ok) {
      ROS_WARN_THROTTLE(1.0, "[QMM-MPC] Service call failed");
      last_vc_.setZero();
      mpc_active_ = false;
      publishZeroTwist();
      return;
    }

    bool feasible = srv.response.feasible;
    double gamma = srv.response.gamma;
    double solver_time = srv.response.solver_time_ms;
    double lyap_V = srv.response.lyapunov_V;

    Eigen::VectorXd vc(6);
    if (feasible && srv.response.vc.size() == 6) {
      for (int i = 0; i < 6; i++) {
        vc(i) = srv.response.vc[i];
      }
      // Practical Gazebo damping: avoid abrupt solve-to-solve direction flips.
      // This is a convex blend of two already bounded commands, so it preserves
      // the per-component velocity limits while reducing circular transients.
      if (mpc_active_) {
        vc = command_filter_alpha_ * vc + (1.0 - command_filter_alpha_) * last_vc_;
      }
      // Store for fast timer republishing
      last_vc_ = vc;
      last_solve_stamp_ = ros::Time::now().toSec();
      mpc_active_ = true;
    } else {
      vc.setZero();
      last_vc_.setZero();
      mpc_active_ = false;
      ROS_WARN_THROTTLE(1.0, "[QMM-MPC] INFEASIBLE (status: %s). Sending zero velocity.",
                        srv.response.solver_status.c_str());

      // Diagnostic: when the solver is infeasible, the most common cause is
      // that one or more current corners lies OUTSIDE the rectangular
      // visibility box [u_min,u_max]x[v_min,v_max], so constraint (e)
      // (e_j + J*vc in [lb, ub]) cannot be satisfied even with vc=0.
      // Print each corner's pixel and flag those out of the window so the
      // user can see whether the detector is producing a bogus quad or the
      // cube is genuinely outside the safe region.
      std::ostringstream oss;
      bool any_outside = false;
      for (int j = 0; j < 4; j++) {
        const float u = corners[j].x;
        const float v = corners[j].y;
        const bool ok = (u >= u_min_vis_ && u <= u_max_vis_ &&
                         v >= v_min_vis_ && v <= v_max_vis_);
        if (!ok) any_outside = true;
        oss << " s_" << j << "=(" << std::fixed << std::setprecision(1)
            << u << "," << v << ")" << (ok ? "" : "[OUT]");
      }
      ROS_WARN_THROTTLE(1.0,
        "[QMM-MPC] Z=%.2f Z_clamped=%s win=[%.0f,%.0f]x[%.0f,%.0f]%s%s",
        Z_used,
        (Z_used <= Z_min_ + 1e-3 || Z_used >= Z_max_ - 1e-3) ? "YES" : "no",
        u_min_vis_, u_max_vis_, v_min_vis_, v_max_vis_,
        oss.str().c_str(),
        any_outside ? "" : " (all corners inside box)");
    }

    Eigen::VectorXd predicted_errors = errors_flat;
    for (int j = 0; j < 4; j++) {
      for (int r = 0; r < 2; r++) {
        double delta = 0.0;
        for (int c = 0; c < 6; c++) {
          delta += Ts_ * jacobians_flat(j*12 + r*6 + c) * vc(c);
        }
        predicted_errors(2*j + r) += delta;
      }
    }
    const double predicted_e_norm = predicted_errors.norm();

    // =============================================
    // CLIENT-SIDE HARDWARE SAFETY CLAMP
    // The input-saturation LMIs (Wang Eq.20/21) were removed from the solver,
    // so vc is now bounded only by the Rw cost weight. This per-component cap
    // is NOT part of the paper's controller — it is a pure hardware guard.
    //
    // SAME SCHEME as the classic IBVS (ur5e_ibvs_4point_node) and TS-PDC LMI
    // (ur5e_ts_ibvs_lmi_discrete_node) nodes so all three controllers run under
    // identical velocity conditions: a single linear cap for vx,vy,vz and a
    // single angular cap for wx,wy,wz.
    // =============================================
    if (mpc_active_) {
      const double lin = v_max_linear_;
      const double ang = v_max_angular_;
      vc(0) = std::max(-lin, std::min(lin, vc(0)));
      vc(1) = std::max(-lin, std::min(lin, vc(1)));
      vc(2) = std::max(-lin, std::min(lin, vc(2)));
      vc(3) = std::max(-ang, std::min(ang, vc(3)));
      vc(4) = std::max(-ang, std::min(ang, vc(4)));
      vc(5) = std::max(-ang, std::min(ang, vc(5)));
      // Keep the republished/warm-blended command consistent with what is sent.
      last_vc_ = vc;
    }

    // =============================================
    // PUBLISH VELOCITY COMMAND
    // Velocity now bounded by the client-side hardware clamp above (the
    // paper's input-saturation LMIs were intentionally removed).
    // =============================================
    geometry_msgs::TwistStamped cmd;
    cmd.header.stamp = ros::Time::now();
    cmd.header.frame_id = command_frame_;
    cmd.twist.linear.x = vc(0);
    cmd.twist.linear.y = vc(1);
    cmd.twist.linear.z = vc(2);
    cmd.twist.angular.x = vc(3);
    cmd.twist.angular.y = vc(4);
    cmd.twist.angular.z = vc(5);
    publishTwist(cmd);

    // =============================================
    // PUBLISH DEBUG TOPICS
    // =============================================
    publishDebugTopics(errors_flat, vc, Z_used, gamma, feasible, solver_time, lyap_V);

    // Lyapunov derivative estimate
    double V_dot_est = 0.0;
    if (prev_time_ > 0 && lyap_V > 0 && lyap_V_prev_ > 0) {
      V_dot_est = (lyap_V - lyap_V_prev_) / actual_dt;
    }

    rec_.record(converged_, e_stacked_norm, lyap_V, std::nan(""), V_dot_est,
                Z_used, desired_Z_,
                vc(0), vc(1), vc(2), vc(3), vc(4), vc(5),
                corners, desired_pixels_, std::nan(""), std::nan(""),
                solver_time, feasible ? 1.0 : 0.0);

    // Rate-limit visualization (heavy: draws 800 trajectory lines)
    // to avoid slowing down the control loop
    ros::Time now_ros = ros::Time::now();
    if (last_viz_time_.isZero() || (now_ros - last_viz_time_).toSec() > 0.1) {
      publishVisualization(bgr, corners, Z_used, max_abs_err_px, feasible, gamma);
      last_viz_time_ = now_ros;
    }

    prev_time_ = current_time;
    lyap_V_prev_ = lyap_V;

    ROS_INFO_THROTTLE(0.5,
      "[QMM-MPC] Z=%.2f ||e||=%.1f->%.1fpx γ=%.2f V=%.2f t=%.1fms Ts=%.0fms %s vc=(%.3f,%.3f,%.3f | %.3f,%.3f,%.3f)",
      Z_used, e_stacked_norm, predicted_e_norm, gamma, lyap_V, solver_time,
      actual_dt*1000.0,
      feasible ? "OK" : "INFEAS",
      vc(0), vc(1), vc(2), vc(3), vc(4), vc(5));
  }

  // =============================================
  // FAST TIMER: Republish last MPC velocity at 30Hz
  // =============================================
  // Between MPC solves (~2-5Hz), the robot would otherwise receive no
  // commands and decelerate/stop.  This 30Hz timer keeps applying the
  // last MPC velocity, filling the open-loop gap → much smoother motion.

  void fastTimerCb(const ros::TimerEvent&)
  {
    if (!mpc_active_ || converged_) return;

    double age = ros::Time::now().toSec() - last_solve_stamp_;

    // Safety: if MPC has not produced a recent solve, stop instead of
    // replaying a stale velocity that can drive circular motion.
    if (age > stale_command_timeout_) {
      last_vc_.setZero();
      mpc_active_ = false;
      publishZeroTwist();
      return;
    }

    double decay = 1.0;
    if (use_velocity_decay_) {
      decay = std::exp(-age / velocity_decay_tau_);
    }

    geometry_msgs::TwistStamped cmd;
    cmd.header.stamp = ros::Time::now();
    cmd.header.frame_id = command_frame_;
    cmd.twist.linear.x  = last_vc_(0) * decay;
    cmd.twist.linear.y  = last_vc_(1) * decay;
    cmd.twist.linear.z  = last_vc_(2) * decay;
    cmd.twist.angular.x = last_vc_(3) * decay;
    cmd.twist.angular.y = last_vc_(4) * decay;
    cmd.twist.angular.z = last_vc_(5) * decay;
    publishTwist(cmd);
  }

  // =============================================
  // DEBUG PUBLISHERS
  // =============================================

  void publishDebugTopics(
      const Eigen::VectorXd& errors_flat,
      const Eigen::VectorXd& vc,
      double Z, double gamma, bool feasible,
      double solver_time_ms, double lyap_V)
  {
    // Raw error (8D) — compatible with existing plotters
    {
      std_msgs::Float64MultiArray msg;
      msg.data.resize(8);
      for (int i = 0; i < 8; i++) {
        msg.data[i] = errors_flat(i);
      }
      error_pub_.publish(msg);
    }

    // MPC info
    {
      std_msgs::Float64MultiArray msg;
      msg.data.resize(15);
      msg.data[0] = Z;                    // Current depth
      msg.data[1] = gamma;                // Optimal cost bound
      msg.data[2] = feasible ? 1.0 : 0.0; // Feasibility flag
      msg.data[3] = vc(0);                // vx
      msg.data[4] = vc(1);                // vy
      msg.data[5] = vc(2);                // vz
      msg.data[6] = vc(3);                // wx
      msg.data[7] = vc(4);                // wy
      msg.data[8] = vc(5);                // wz
      msg.data[9] = vc.norm();            // ||v_c||
      msg.data[10] = errors_flat.norm();   // ||e|| (stacked 8D)

      // Per-point error norms
      double max_ej = 0.0;
      for (int j = 0; j < 4; j++) {
        double n = std::sqrt(errors_flat(2*j)*errors_flat(2*j) +
                             errors_flat(2*j+1)*errors_flat(2*j+1));
        max_ej = std::max(max_ej, n);
      }
      msg.data[11] = max_ej;              // max ||e_j||
      msg.data[12] = solver_time_ms;      // Solver time (ms)
      msg.data[13] = Z_min_;
      msg.data[14] = Z_max_;
      mpc_info_pub_.publish(msg);
    }

    // Lyapunov function
    {
      std_msgs::Float64MultiArray msg;
      msg.data.resize(4);
      msg.data[0] = lyap_V;               // V(k)
      double V_dot = 0.0;
      if (lyap_V_prev_ > 0 && lyap_V > 0) {
        V_dot = (lyap_V - lyap_V_prev_) / Ts_;
      }
      msg.data[1] = V_dot;                // dV/dt estimate
      msg.data[2] = errors_flat.norm();    // ||e||
      msg.data[3] = (V_dot < 0) ? 1.0 : 0.0;  // Decreasing flag
      lyapunov_pub_.publish(msg);
    }
  }

  // =============================================
  // VISUALIZATION (unchanged visual style from baseline)
  // =============================================

  void publishVisualization(const cv::Mat& bgr,
                            const std::vector<cv::Point2f>& current_corners,
                            double Z_est, double max_err_px,
                            bool feasible, double gamma)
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
    std::string status;
    cv::Scalar status_color;
    if (converged_) {
      status = "QMM-MPC CONVERGED";
      status_color = cv::Scalar(0, 255, 0);
    } else if (feasible) {
      status = "QMM-MPC SERVOING";
      status_color = cv::Scalar(255, 165, 0);
    } else {
      status = "QMM-MPC INFEASIBLE";
      status_color = cv::Scalar(0, 0, 255);
    }
    cv::putText(viz, status, cv::Point(10, 30),
                cv::FONT_HERSHEY_SIMPLEX, 0.8, status_color, 2);

    // Info
    char info[128];
    snprintf(info, sizeof(info), "Z: %.3f m  max|e_axis|: %.1f px", Z_est, max_err_px);
    cv::putText(viz, info, cv::Point(10, 60),
                cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(255, 255, 255), 2);

    snprintf(info, sizeof(info), "gamma=%.2f  Ts=%.0fms", gamma, Ts_ * 1000);
    cv::putText(viz, info, cv::Point(10, 85),
                cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 255, 255), 1);

    cv::putText(viz, "Wang 2014/2020 Quasi-Min-Max MPC", cv::Point(10, 105),
                cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(200, 200, 200), 1);

    // Per-point error readout (all 8 components, pixels): current - desired
    if (current_corners.size() == 4) {
      int py = 128;
      for (int i = 0; i < 4; i++) {
        double ex = current_corners[i].x - desired_pixels_[i].x;
        double ey = current_corners[i].y - desired_pixels_[i].y;
        bool ok = (std::fabs(ex) < convergence_threshold_px_) &&
                  (std::fabs(ey) < convergence_threshold_px_);
        cv::Scalar pcol = ok ? cv::Scalar(0, 255, 0) : cv::Scalar(0, 200, 255);
        char pbuf[64];
        snprintf(pbuf, sizeof(pbuf), "p%d:(%+.1f,%+.1f)%s", i, ex, ey, ok ? " ok" : "");
        cv::putText(viz, pbuf, cv::Point(10, py), cv::FONT_HERSHEY_SIMPLEX, 0.42, pcol, 1);
        py += 18;
      }
    }

    // Legend
    cv::rectangle(viz, cv::Point(10, viz.rows - 80), cv::Point(260, viz.rows - 10),
                  cv::Scalar(40, 40, 40), -1);
    cv::putText(viz, "Green: Desired (s*)", cv::Point(15, viz.rows - 60),
                cv::FONT_HERSHEY_SIMPLEX, 0.45, desired_color, 1);
    cv::putText(viz, "Red: Current (s)", cv::Point(15, viz.rows - 40),
                cv::FONT_HERSHEY_SIMPLEX, 0.45, current_color, 1);
    cv::putText(viz, "MPC LMI-Constrained Control", cv::Point(15, viz.rows - 20),
                cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(0, 255, 255), 1);

    sensor_msgs::ImagePtr viz_msg = cv_bridge::CvImage(std_msgs::Header(), "bgr8", viz).toImageMsg();
    viz_msg->header.stamp = ros::Time::now();
    viz_pub_.publish(viz_msg);
  }

  // =============================================
  // HELPERS
  // =============================================

  void publishTwist(geometry_msgs::TwistStamped cmd)
  {
    const std::string input_frame = cmd.header.frame_id;
    const geometry_msgs::Vector3 raw_linear = cmd.twist.linear;
    const geometry_msgs::Vector3 raw_angular = cmd.twist.angular;
    double rx = 0.0, ry = 0.0, rz = 0.0;

    if (!output_frame_.empty() && output_frame_ != command_frame_)
    {
      // Use a generous wait on the very first call so the latched
      // tool0 -> camera_color_optical_frame static TF has time to arrive
      // when MoveIt / driver / camera are all coming up together.
      const ros::Duration wait = first_twist_published_
          ? ros::Duration(0.05) : ros::Duration(2.0);
      try
      {
        geometry_msgs::TransformStamped tf = tf_buffer_.lookupTransform(
            output_frame_, command_frame_, ros::Time(0), wait);
          rx = tf.transform.translation.x;
          ry = tf.transform.translation.y;
          rz = tf.transform.translation.z;
        // Rotation only: a twist command is represented as free linear/angular
        // vectors at this stage, so do not translate the vectors.
        tf.transform.translation.x = 0.0;
        tf.transform.translation.y = 0.0;
        tf.transform.translation.z = 0.0;

        geometry_msgs::Vector3Stamped lin_in, ang_in, lin_out, ang_out;
        lin_in.header = cmd.header;
        ang_in.header = cmd.header;
        lin_in.vector = cmd.twist.linear;
        ang_in.vector = cmd.twist.angular;
        tf2::doTransform(lin_in, lin_out, tf);
        tf2::doTransform(ang_in, ang_out, tf);
        cmd.twist.linear = lin_out.vector;
        cmd.twist.angular = ang_out.vector;
        if (compensate_reference_point_) {
          // The MPC command is the desired camera-origin twist. MoveIt Servo
          // interprets a TwistStamped in output_frame as a twist at the
          // output_frame origin (tool0). For a rigid body:
          //   v_camera = v_tool0 + omega x p_tool0_camera
          // so publish v_tool0 = v_camera - omega x p_tool0_camera.
          const geometry_msgs::Vector3& w = cmd.twist.angular;
          cmd.twist.linear.x -= (w.y * rz - w.z * ry);
          cmd.twist.linear.y -= (w.z * rx - w.x * rz);
          cmd.twist.linear.z -= (w.x * ry - w.y * rx);
        }
        cmd.header.frame_id = output_frame_;
      }
      catch (const tf2::TransformException& ex)
      {
        ROS_WARN_THROTTLE(2.0,
          "[QMM-MPC] Twist rotation %s -> %s failed: %s. Dropping cmd.",
          command_frame_.c_str(), output_frame_.c_str(), ex.what());
        return;
      }
    }
    if (debug_twist_transform_) {
      ROS_INFO_THROTTLE(0.5,
        "[QMM-MPC] twist %s raw lin=(%.4f,%.4f,%.4f) ang=(%.4f,%.4f,%.4f) -> %s lin=(%.4f,%.4f,%.4f) ang=(%.4f,%.4f,%.4f) p=(%.3f,%.3f,%.3f)",
        input_frame.c_str(),
        raw_linear.x, raw_linear.y, raw_linear.z,
        raw_angular.x, raw_angular.y, raw_angular.z,
        cmd.header.frame_id.c_str(),
        cmd.twist.linear.x, cmd.twist.linear.y, cmd.twist.linear.z,
        cmd.twist.angular.x, cmd.twist.angular.y, cmd.twist.angular.z,
        rx, ry, rz);
    }
    twist_pub_.publish(cmd);
    first_twist_published_ = true;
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

  void handleTargetLost()
  {
    target_lost_count_++;
    last_vc_.setZero();
    mpc_active_ = false;

    if (target_lost_count_ > max_lost_frames_) {
      publishZeroTwist();
      return;
    }

    publishZeroTwist();

    ROS_WARN_THROTTLE(0.5, "[QMM-MPC] Target lost, count=%d/%d",
                      target_lost_count_, max_lost_frames_);
  }
};

// =============================================
// MAIN
// =============================================

int main(int argc, char** argv)
{
  ros::init(argc, argv, "ur5e_qmm_ibvs_mpc");
  ros::NodeHandle nh("~");

  UR5eQMMIBVSMPC node(nh);

  // Use AsyncSpinner for concurrent image callback + control timer + fast timer
  ros::AsyncSpinner spinner(3);
  spinner.start();
  ros::waitForShutdown();

  return 0;
}
