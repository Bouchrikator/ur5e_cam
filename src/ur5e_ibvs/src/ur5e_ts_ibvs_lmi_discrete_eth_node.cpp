/**
 * @file ur5e_ts_ibvs_lmi_discrete_eth_node.cpp
 * @brief Takagi-Sugeno PDC IBVS with LMI-Designed Gains - DISCRETE TIME - EYE-TO-HAND
 *
 * THEORETICAL FOUNDATION (Chaumette 2007 §6.2.3, Chaumette 2016 §34.9):
 * =====================================================================
 * Eye-to-hand (scene camera) visual servoing with a FIXED camera observing the
 * robot's end-effector and a target.
 *
 * KEY DIFFERENCE FROM EYE-IN-HAND (Chaumette 2007, eq. [6.5] vs [6.9]):
 *   Eye-in-hand:  ṡ =  L_s · v_c                       [6.5]
 *   Eye-to-hand:  ṡ = -L_s · ᶜV_e · v_e                [6.9]
 *
 * where ᶜV_e is the velocity twist matrix from camera frame to EE frame.
 * The minus sign is fundamental: the same robot motion produces OPPOSITE
 * image motion with a scene camera vs a mounted camera.
 *
 * For a FIXED camera (Chaumette 2007 eq. [6.10]-[6.11], 2016 eq. 34.37):
 *   ṡ = -L_s · ᶜV₀ · ⁰V_e · v_e = -L_s · ᶜV_e · v_e
 * where ᶜV₀ is constant (camera-to-robot-base) and ⁰V_e changes with q.
 *
 * CONTROL FORMULATION:
 *   Define: J_s = -L_s · ᶜV_e (the feature Jacobian for eye-to-hand)
 *   Then:   ṡ = J_s · v_e
 *   Control: v_e = -λ · Ĵ_s⁺ · e  (standard exponential decrease)
 *   Which gives: v_e = λ · (L̂_s · ᶜV̂_e)⁺ · e  (note: sign absorbed)
 *
 * TS-PDC FORMULATION WITH CHAUMETTE REDUCED ERROR:
 *   Reduced state: x = L̂_e⁺ · e ∈ R⁶
 *   The TS vertex matrices incorporate the velocity twist:
 *     B_i(Z_i) = L̂_e⁺ · L_e(s*, Z_i) · ᶜV_e  (6×6)
 *
 *   BUT: ᶜV_e changes at every timestep (since the robot moves).
 *   So we must recompute B_i at each control iteration using the
 *   current TF lookup for ᶜM_e.
 *
 *   Discrete model: x(k+1) = x(k) + Ts · (h_far·B1(k) + h_close·B2(k)) · u(k)
 *
 *   PDC control: u(k) = (h_far·F1 + h_close·F2) · x(k)
 *   NOTE: No minus sign! The sign flip from the eye-to-hand formulation
 *   is absorbed into B_i (which contains -L_s · ᶜV_e, but we factor in
 *   the sign into the control law directly).
 *
 * Actually, to keep the LMI gains from the eye-in-hand case reusable, we
 * use a simpler approach:
 *   1. Compute v_c = -(h_far·F1 + h_close·F2) · x  (same as eye-in-hand)
 *   2. Transform: v_e = -(ᶜV_e)⁻¹ · v_c
 *      This gives v_e = (ᶜV_e)⁻¹ · (h_far·F1 + h_close·F2) · x
 *      which matches the sign convention from eq. [6.9].
 *
 * @author Generated for UR5e IBVS Project  
 * @date 2026
 */

#include <ros/ros.h>
#include <image_transport/image_transport.h>
#include <sensor_msgs/Image.h>
#include <geometry_msgs/TwistStamped.h>
#include <std_msgs/Float64MultiArray.h>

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

#include <tf2_ros/transform_listener.h>
#include <tf2_ros/buffer.h>
#include <geometry_msgs/TransformStamped.h>

#include <string>
#include <vector>
#include <cmath>
#include <algorithm>
#include <fstream>

/**
 * @class UR5eTSIBVSLMIDiscreteETH
 * @brief Discrete-Time TS-PDC IBVS Controller - Eye-to-Hand (Scene Camera)
 *
 * Uses Chaumette reduced error + velocity twist transform for fixed camera config.
 */
class UR5eTSIBVSLMIDiscreteETH
{
public:
  UR5eTSIBVSLMIDiscreteETH(ros::NodeHandle& nh)
    : nh_(nh),
      it_(nh_),
      tf_buffer_(),
      tf_listener_(tf_buffer_),
      target_lost_count_(0),
      first_detection_(true),
      converged_(false),
      convergence_count_(0),
      prev_x_(Eigen::VectorXd::Zero(6)),
      prev_time_(0.0),
      lyap_V_prev_(0.0),
      delta_V_filtered_(0.0),
      first_lyapunov_(true),
      s_star_initialized_(false),
      s_star_dynamic_(Eigen::VectorXd::Zero(8))
  {
    // =============================================
    // LOAD PARAMETERS
    // =============================================
    
    // Image topic (fixed overview camera)
    nh_.param<std::string>("image_topic", image_topic_,
                           "/myur5e/overview/overview_image_raw");
    nh_.param<std::string>("servo_topic", servo_topic_,
                           "/servo_server/delta_twist_cmds");
    // Command frame is the EE frame (we send v_e, not v_c)
    nh_.param<std::string>("command_frame", command_frame_, "ee_link");

    // TF frames for the velocity twist matrix lookup
    nh_.param<std::string>("camera_frame", camera_frame_,
                           "overcamera_optical_frame");
    nh_.param<std::string>("ee_frame", ee_frame_, "ee_link");

    // Camera intrinsics (overview camera: 512x512, HFOV=1.3962634)
    nh_.param<double>("cam_px", px_, 305.105);
    nh_.param<double>("cam_py", py_, 305.105);
    nh_.param<double>("cam_u0", u0_, 256.0);
    nh_.param<double>("cam_v0", v0_, 256.0);
    
    // Target parameters
    nh_.param<double>("cube_size", cube_size_, 0.05);
    nh_.param<double>("desired_Z", desired_Z_, 0.4);
    nh_.param<double>("error_threshold", error_threshold_, 0.005);
    
    // Velocity limits
    nh_.param<double>("max_linear_vel", max_linear_vel_, 0.1);
    nh_.param<double>("max_angular_vel", max_angular_vel_, 0.3);
    
    // Lyapunov EMA filter
    nh_.param<double>("lyapunov_ema_alpha", lyapunov_ema_alpha_, 0.05);
    
    // Target tracking
    nh_.param<int>("max_lost_frames", max_lost_frames_, 10);
    nh_.param<double>("edge_margin", edge_margin_, 50.0);
    
    // TS Depth bounds
    nh_.param<double>("Z0", Z0_, 0.5);
    nh_.param<double>("Z_min", Z_min_, 0.2);
    nh_.param<double>("Z_max", Z_max_, 1.0);

    // Discrete-time sampling period
    nh_.param<double>("Ts", Ts_, 0.033);

    // Marker size (green marker on gripper, must match cube_size for proper convergence)
    nh_.param<double>("marker_size", marker_size_, 0.05);

    // Approach height: desired distance of marker ABOVE the cube (in world Z)
    // This is how high the marker should be when the gripper is at the goal pose.
    // E.g., 0.12m means gripper fingers are ~8cm above the cube.
    nh_.param<double>("approach_height", approach_height_, 0.12);

    // HSV thresholds for RED detection (target cube = desired features s*)
    nh_.param<int>("h_low1", h_low1_, 0);
    nh_.param<int>("h_high1", h_high1_, 10);
    nh_.param<int>("h_low2", h_low2_, 170);
    nh_.param<int>("h_high2", h_high2_, 179);
    nh_.param<int>("s_min", s_min_, 100);
    nh_.param<int>("v_min", v_min_, 100);
    nh_.param<double>("min_area", min_area_, 15.0);

    // HSV thresholds for GREEN detection (EE marker = current features s)
    nh_.param<int>("green_h_low", green_h_low_, 35);
    nh_.param<int>("green_h_high", green_h_high_, 85);
    nh_.param<int>("green_s_min", green_s_min_, 80);
    nh_.param<int>("green_v_min", green_v_min_, 80);
    nh_.param<double>("green_min_area", green_min_area_, 10.0);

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
      ROS_INFO("[TS-IBVS-LMI-D-ETH] Loaded LMI gains from: %s", gains_file.c_str());
    } else {
      ROS_WARN("[TS-IBVS-LMI-D-ETH] Using default gains (may not be LMI-optimal)");
      setDefaultGains();
    }
    
    // =============================================
    // VERIFY STABILITY AT STARTUP
    // =============================================
    verifyStabilityOffline();

    // =============================================
    // SETUP ROS PUBLISHERS/SUBSCRIBERS
    // =============================================
    
    image_sub_ = it_.subscribe(image_topic_, 1, &UR5eTSIBVSLMIDiscreteETH::imageCb, this);
    twist_pub_ = nh_.advertise<geometry_msgs::TwistStamped>(servo_topic_, 1);
    
    // Debug/visualization publishers
    error_pub_ = nh_.advertise<std_msgs::Float64MultiArray>("/ts_ibvs_lmi_discrete_eth/error", 10);
    reduced_state_pub_ = nh_.advertise<std_msgs::Float64MultiArray>("/ts_ibvs_lmi_discrete_eth/reduced_state", 10);
    ts_pub_ = nh_.advertise<std_msgs::Float64MultiArray>("/ts_ibvs_lmi_discrete_eth/ts_weights", 10);
    lyapunov_pub_ = nh_.advertise<std_msgs::Float64MultiArray>("/ts_ibvs_lmi_discrete_eth/lyapunov", 10);
    viz_pub_ = it_.advertise("/ts_ibvs_lmi_discrete_eth/visualization", 1);

    // Compute desired pixel positions for visualization
    computeDesiredPixels();

    // Print startup info
    printStartupInfo();
  }

private:
  // =============================================
  // ROS MEMBERS
  // =============================================
  ros::NodeHandle nh_;
  image_transport::ImageTransport it_;
  tf2_ros::Buffer tf_buffer_;
  tf2_ros::TransformListener tf_listener_;
  image_transport::Subscriber image_sub_;
  image_transport::Publisher viz_pub_;
  ros::Publisher twist_pub_;
  ros::Publisher error_pub_;
  ros::Publisher reduced_state_pub_;
  ros::Publisher ts_pub_;
  ros::Publisher lyapunov_pub_;
  
  std::string image_topic_;
  std::string servo_topic_;
  std::string command_frame_;
  std::string camera_frame_;
  std::string ee_frame_;

  // =============================================
  // CAMERA PARAMETERS
  // =============================================
  vpCameraParameters cam_;
  double px_, py_, u0_, v0_;

  // =============================================
  // TARGET PARAMETERS
  // =============================================
  double cube_size_;
  double desired_Z_;
  double error_threshold_;
  double max_linear_vel_;
  double max_angular_vel_;
  int max_lost_frames_;
  double edge_margin_;

  // =============================================
  // TS-PDC PARAMETERS
  // =============================================
  double Z0_;
  double Z_min_;
  double Z_max_;
  double Ts_;

  // =============================================
  // CONSTANT MATRICES (computed once at startup)
  // =============================================
  Eigen::MatrixXd L_hat_;        // 8x6: L_e(s*, Z0)
  Eigen::MatrixXd L_hat_pinv_;   // 6x8: pseudo-inverse of L_hat
  Eigen::MatrixXd B1_;           // 6x6: far vertex matrix
  Eigen::MatrixXd B2_;           // 6x6: close vertex matrix
  
  // Desired features in normalized coordinates
  Eigen::MatrixXd s_star_;       // 4x2

  // L_e at each vertex (kept for recomputing B with ᶜV_e)
  Eigen::MatrixXd L_far_;        // 8x6
  Eigen::MatrixXd L_close_;      // 8x6

  // =============================================
  // LMI-DESIGNED GAINS
  // =============================================
  Eigen::MatrixXd F1_;  // 6x6: far vertex gain
  Eigen::MatrixXd F2_;  // 6x6: close vertex gain
  Eigen::MatrixXd P_;   // 6x6: Lyapunov matrix

  // =============================================
  // HSV DETECTION PARAMETERS
  // =============================================
  // Red (target cube → s*)
  int h_low1_, h_high1_;
  int h_low2_, h_high2_;
  int s_min_, v_min_;
  double min_area_;
  // Green (EE marker → s_current)
  int green_h_low_, green_h_high_;
  int green_s_min_, green_v_min_;
  double green_min_area_;
  double marker_size_;
  double approach_height_;  // desired marker height above cube (in world Z, meters)

  // Dynamic desired features from red cube detection
  bool s_star_initialized_;          // true once red cube detected at least once
  Eigen::VectorXd s_star_dynamic_;   // 8-vector: (x,y) for 4 corners in normalized coords
  cv::Point2f desired_pixels_dynamic_[4]; // pixel coords for visualization

  // =============================================
  // STATE TRACKING
  // =============================================
  int target_lost_count_;
  bool first_detection_;
  bool converged_;
  int convergence_count_;
  static const int CONVERGENCE_FRAMES = 3;
  
  std::vector<cv::Point2f> prev_corners_;
  cv::Point2f desired_pixels_[4];
  std::vector<std::vector<cv::Point2f>> trajectories_;
  static const int MAX_TRAJECTORY_LENGTH = 200;
  
  // For Lyapunov difference estimation
  Eigen::VectorXd prev_x_;
  double prev_time_;
  double lyap_V_prev_;
  double delta_V_filtered_;
  double lyapunov_ema_alpha_;
  bool first_lyapunov_;

  // Current state for logging
  double current_h_far_, current_h_close_;


  // =============================================
  // INITIALIZATION METHODS
  // =============================================

  Eigen::Matrix<double, 2, 6> buildPointInteractionMatrix(double x, double y, double Z)
  {
    Eigen::Matrix<double, 2, 6> L;
    L << -1.0/Z,     0.0,   x/Z,    x*y, -(1+x*x),  y,
             0.0, -1.0/Z,   y/Z, 1+y*y,    -x*y, -x;
    return L;
  }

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

  void initializeMatrices()
  {
    double half_norm = (cube_size_ / 2.0) / desired_Z_;
    
    s_star_.resize(4, 2);
    s_star_ << -half_norm, -half_norm,
                half_norm, -half_norm,
                half_norm,  half_norm,
               -half_norm,  half_norm;
    
    // Build L_hat at nominal depth Z0
    L_hat_ = buildStackedInteractionMatrix(s_star_, Z0_);
    L_hat_pinv_ = L_hat_.completeOrthogonalDecomposition().pseudoInverse();
    
    // Build vertex interaction matrices (kept for potential re-use)
    L_far_ = buildStackedInteractionMatrix(s_star_, Z_max_);
    L_close_ = buildStackedInteractionMatrix(s_star_, Z_min_);
    
    // Default B matrices (without ᶜV_e — these are used for offline
    // stability verification only; at runtime B is recomputed with ᶜV_e)
    B1_ = L_hat_pinv_ * L_far_;
    B2_ = L_hat_pinv_ * L_close_;
    
    ROS_INFO("[TS-IBVS-LMI-D-ETH] Constant matrices initialized:");
    ROS_INFO("  L_hat: 8x6, L_hat_pinv: 6x8");
    ROS_INFO("  B1 (far, Z=%.2f): 6x6, B2 (close, Z=%.2f): 6x6", Z_max_, Z_min_);
    ROS_INFO("  Sampling period Ts = %.4f s", Ts_);
    ROS_INFO("[TS-IBVS-LMI-D-ETH] Eye-to-hand: camera=%s, ee=%s",
             camera_frame_.c_str(), ee_frame_.c_str());
  }

  void setDefaultGains()
  {
    F1_ = 0.3 * Eigen::MatrixXd::Identity(6, 6);
    F2_ = 0.7 * Eigen::MatrixXd::Identity(6, 6);
    P_ = Eigen::MatrixXd::Identity(6, 6);
    
    ROS_WARN("[TS-IBVS-LMI-D-ETH] Using DEFAULT gains (not LMI-verified!)");
  }

  bool loadGainsFromYAML(const std::string& filepath)
  {
    std::ifstream file(filepath);
    if (!file.is_open()) {
      ROS_WARN("[TS-IBVS-LMI-D-ETH] Cannot open gains file: %s", filepath.c_str());
      return false;
    }
    
    std::stringstream buffer;
    buffer << file.rdbuf();
    std::string content = buffer.str();
    file.close();
    
    auto parseArray = [&](const std::string& key, Eigen::MatrixXd& mat, int rows, int cols) -> bool {
      size_t pos = content.find(key + ":");
      if (pos == std::string::npos) return false;
      
      std::vector<double> values;
      
      size_t bracket_start = content.find('[', pos);
      size_t next_key = content.find("\n", pos);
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
      
      if (values.empty()) {
        size_t line_end = content.find('\n', pos);
        if (line_end == std::string::npos) return false;
        
        size_t cursor = line_end + 1;
        while (cursor < content.size()) {
          size_t line_start = cursor;
          while (cursor < content.size() && (content[cursor] == ' ' || content[cursor] == '\t')) {
            cursor++;
          }
          
          if (cursor < content.size() - 1 && content[cursor] == '-' && content[cursor + 1] == ' ') {
            cursor += 2;
            size_t val_end = content.find('\n', cursor);
            std::string val_str = (val_end != std::string::npos) 
              ? content.substr(cursor, val_end - cursor) 
              : content.substr(cursor);
            val_str.erase(std::remove_if(val_str.begin(), val_str.end(), ::isspace), val_str.end());
            if (!val_str.empty()) {
              try {
                values.push_back(std::stod(val_str));
              } catch (...) {
                break;
              }
            }
            cursor = (val_end != std::string::npos) ? val_end + 1 : content.size();
          } else {
            break;
          }
        }
      }
      
      if (static_cast<int>(values.size()) != rows * cols) {
        ROS_WARN("[TS-IBVS-LMI-D-ETH] %s has wrong size: %lu vs expected %d", 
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
    
    if (ok) {
      Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(P_);
      double max_eig = es.eigenvalues().maxCoeff();
      if (max_eig > 1e-6) {
        ROS_INFO("[TS-IBVS-LMI-D-ETH] Normalizing P: max eigenvalue %.6e -> 1.0", max_eig);
        P_ /= max_eig;
      }
    }
    
    Eigen::MatrixXd L_hat_pinv_loaded;
    if (parseArray("L_hat_pinv", L_hat_pinv_loaded, 6, 8)) {
      double diff = (L_hat_pinv_ - L_hat_pinv_loaded).norm();
      if (diff > 1e-6) {
        ROS_WARN("[TS-IBVS-LMI-D-ETH] L_hat_pinv from file differs (diff=%.6e), using file version", diff);
        L_hat_pinv_ = L_hat_pinv_loaded;
      }
    }
    
    return ok;
  }

  void verifyStabilityOffline()
  {
    ROS_INFO("[TS-IBVS-LMI-D-ETH] ========================================");
    ROS_INFO("[TS-IBVS-LMI-D-ETH] OFFLINE STABILITY VERIFICATION (DISCRETE)");
    ROS_INFO("[TS-IBVS-LMI-D-ETH] ========================================");
    ROS_INFO("[TS-IBVS-LMI-D-ETH] Note: Using B without cVe (offline check only)");
    
    double alpha_min = 1.0 / Z_max_;
    double alpha_max = 1.0 / Z_min_;
    
    double max_eig_magnitude = 0.0;
    int n_samples = 50;
    
    for (int k = 0; k < n_samples; k++) {
      double Z = Z_min_ + k * (Z_max_ - Z_min_) / (n_samples - 1);
      double alpha = 1.0 / Z;
      
      double h_far = (alpha_max - alpha) / (alpha_max - alpha_min);
      double h_close = (alpha - alpha_min) / (alpha_max - alpha_min);
      h_far = std::max(0.0, std::min(1.0, h_far));
      h_close = std::max(0.0, std::min(1.0, h_close));
      
      Eigen::MatrixXd B_z = h_far * B1_ + h_close * B2_;
      Eigen::MatrixXd F_z = h_far * F1_ + h_close * F2_;
      
      Eigen::MatrixXd G_cl = Eigen::MatrixXd::Identity(6, 6) - Ts_ * B_z * F_z;
      
      Eigen::EigenSolver<Eigen::MatrixXd> es(G_cl);
      Eigen::VectorXcd eigs = es.eigenvalues();
      
      for (int i = 0; i < eigs.size(); i++) {
        double magnitude = std::abs(eigs(i));
        if (magnitude > max_eig_magnitude) {
          max_eig_magnitude = magnitude;
        }
      }
    }
    
    ROS_INFO("[TS-IBVS-LMI-D-ETH] Depth range: [%.2f, %.2f] m", Z_min_, Z_max_);
    ROS_INFO("[TS-IBVS-LMI-D-ETH] Sampling period: Ts = %.4f s", Ts_);
    ROS_INFO("[TS-IBVS-LMI-D-ETH] Max |eigenvalue|: %.6e (without cVe)", max_eig_magnitude);
    
    if (max_eig_magnitude < 1.0) {
      ROS_INFO("[TS-IBVS-LMI-D-ETH] STABLE (base matrices, without cVe)");
    } else {
      ROS_WARN("[TS-IBVS-LMI-D-ETH] WARNING: Some eigenvalues outside unit circle");
    }
    
    verifyLyapunovConditions();
  }

  void verifyLyapunovConditions()
  {
    ROS_INFO("[TS-IBVS-LMI-D-ETH] ----------------------------------------");
    ROS_INFO("[TS-IBVS-LMI-D-ETH] DISCRETE LYAPUNOV LMI CONDITIONS:");
    
    Eigen::MatrixXd I6 = Eigen::MatrixXd::Identity(6, 6);
    
    Eigen::MatrixXd G11 = I6 - Ts_ * B1_ * F1_;
    Eigen::MatrixXd G22 = I6 - Ts_ * B2_ * F2_;
    Eigen::MatrixXd G12 = I6 - Ts_ * B1_ * F2_;
    Eigen::MatrixXd G21 = I6 - Ts_ * B2_ * F1_;
    
    Eigen::MatrixXd Q1 = G11.transpose() * P_ * G11 - P_;
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es1(Q1);
    double max_eig1 = es1.eigenvalues().maxCoeff();
    ROS_INFO("[TS-IBVS-LMI-D-ETH]   Cond 1: max_eig = %.6e %s", 
             max_eig1, max_eig1 < 0 ? "< 0 OK" : ">= 0 FAIL");
    
    Eigen::MatrixXd Q2 = G22.transpose() * P_ * G22 - P_;
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es2(Q2);
    double max_eig2 = es2.eigenvalues().maxCoeff();
    ROS_INFO("[TS-IBVS-LMI-D-ETH]   Cond 2: max_eig = %.6e %s",
             max_eig2, max_eig2 < 0 ? "< 0 OK" : ">= 0 FAIL");
    
    Eigen::MatrixXd G_cross = 0.5 * (G12 + G21);
    Eigen::MatrixXd Q3 = G_cross.transpose() * P_ * G_cross - P_;
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es3(Q3);
    double max_eig3 = es3.eigenvalues().maxCoeff();
    ROS_INFO("[TS-IBVS-LMI-D-ETH]   Cond 3: max_eig = %.6e %s",
             max_eig3, max_eig3 < 0 ? "< 0 OK" : ">= 0 FAIL");
    
    if (max_eig1 < 0 && max_eig2 < 0 && max_eig3 < 0) {
      ROS_INFO("[TS-IBVS-LMI-D-ETH] ALL DISCRETE LMI CONDITIONS SATISFIED");
    } else {
      ROS_WARN("[TS-IBVS-LMI-D-ETH] SOME DISCRETE LMI CONDITIONS NOT SATISFIED");
    }
    ROS_INFO("[TS-IBVS-LMI-D-ETH] ========================================");
  }

  void computeDesiredPixels()
  {
    for (int i = 0; i < 4; i++) {
      double x_d = s_star_(i, 0);
      double y_d = s_star_(i, 1);
      desired_pixels_[i] = cv::Point2f(x_d * px_ + u0_, y_d * py_ + v0_);
    }
  }

  void printStartupInfo()
  {
    ROS_INFO_STREAM("==========================================================");
    ROS_INFO_STREAM("[TS-IBVS-LMI-D-ETH] Discrete-Time TS-PDC IBVS - EYE-TO-HAND");
    ROS_INFO_STREAM("[TS-IBVS-LMI-D-ETH] Chaumette 2007 eq.[6.9]: ds = -Ls cVe ve");
    ROS_INFO_STREAM("[TS-IBVS-LMI-D-ETH] Reduced error x = L_hat^+ @ e");
    ROS_INFO_STREAM("==========================================================");
    ROS_INFO_STREAM("[TS-IBVS-LMI-D-ETH] Camera: px=" << px_ << " py=" << py_
                    << " u0=" << u0_ << " v0=" << v0_);
    ROS_INFO_STREAM("[TS-IBVS-LMI-D-ETH] Target: cube_size=" << cube_size_ 
                    << "m, desired_Z=" << desired_Z_ << "m");
    ROS_INFO_STREAM("[TS-IBVS-LMI-D-ETH] TS Depth: Z0=" << Z0_ << " Z_min=" << Z_min_ 
                    << " Z_max=" << Z_max_);
    ROS_INFO_STREAM("[TS-IBVS-LMI-D-ETH] Sampling period: Ts=" << Ts_ << " s");
    ROS_INFO_STREAM("[TS-IBVS-LMI-D-ETH] Camera frame: " << camera_frame_
                    << " -> EE frame: " << ee_frame_);
    ROS_INFO_STREAM("[TS-IBVS-LMI-D-ETH] Publishing v_e to: " << servo_topic_
                    << " in frame: " << command_frame_);
    ROS_INFO_STREAM("==========================================================");
  }

  // =============================================
  // VELOCITY TWIST MATRIX
  // =============================================

  /**
   * @brief Build 6x6 velocity twist matrix ᶜV_e from TF (Chaumette 2007 eq. [6.6])
   *
   * ᶜV_e = [ ᶜR_e    [ᶜt_e]× · ᶜR_e ]
   *         [  0            ᶜR_e       ]
   *
   * Transforms a velocity screw from frame E to frame C.
   */
  Eigen::Matrix<double, 6, 6> buildVelocityTwistMatrix(
      const geometry_msgs::TransformStamped& tf_msg)
  {
    Eigen::Quaterniond q(
        tf_msg.transform.rotation.w,
        tf_msg.transform.rotation.x,
        tf_msg.transform.rotation.y,
        tf_msg.transform.rotation.z);
    Eigen::Matrix3d R = q.toRotationMatrix();
    Eigen::Vector3d t(
        tf_msg.transform.translation.x,
        tf_msg.transform.translation.y,
        tf_msg.transform.translation.z);

    // Skew-symmetric matrix [t]×
    Eigen::Matrix3d skew_t;
    skew_t <<     0, -t(2),  t(1),
              t(2),      0, -t(0),
             -t(1),  t(0),      0;

    Eigen::Matrix<double, 6, 6> V;
    V.setZero();
    V.block<3,3>(0,0) = R;
    V.block<3,3>(0,3) = skew_t * R;
    V.block<3,3>(3,3) = R;
    return V;
  }

  // =============================================
  // CONTROL COMPUTATION METHODS
  // =============================================

  void computeTSMemberships(double Z, double& h_far, double& h_close)
  {
    double alpha_min = 1.0 / Z_max_;
    double alpha_max = 1.0 / Z_min_;
    
    double Z_clamped = std::max(Z_min_, std::min(Z_max_, Z));
    double alpha = 1.0 / Z_clamped;
    
    h_far = (alpha_max - alpha) / (alpha_max - alpha_min);
    h_close = (alpha - alpha_min) / (alpha_max - alpha_min);
    
    h_far = std::max(0.0, std::min(1.0, h_far));
    h_close = std::max(0.0, std::min(1.0, h_close));
    
    current_h_far_ = h_far;
    current_h_close_ = h_close;
  }

  Eigen::VectorXd computeReducedState(const Eigen::VectorXd& e)
  {
    return L_hat_pinv_ * e;
  }

  /**
   * @brief Compute camera-frame control: v_c = -(h_far*F1 + h_close*F2) @ x
   *
   * This is the same PDC law as eye-in-hand.  The eye-to-hand sign
   * flip is handled by the ᶜV_e transform afterwards.
   */
  Eigen::VectorXd computeControl(const Eigen::VectorXd& x, double h_far, double h_close)
  {
    Eigen::MatrixXd F_blend = h_far * F1_ + h_close * F2_;
    return -F_blend * x;
  }

  double computeLyapunovValue(const Eigen::VectorXd& x)
  {
    return x.transpose() * P_ * x;
  }

  double computeLyapunovDifference(double V, double& raw_delta_V)
  {
    if (first_lyapunov_) {
      first_lyapunov_ = false;
      lyap_V_prev_ = V;
      raw_delta_V = 0.0;
      delta_V_filtered_ = 0.0;
      return 0.0;
    }
    raw_delta_V = V - lyap_V_prev_;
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
    twist_pub_.publish(cmd);
  }

  // =============================================
  // FEATURE DETECTION AND POSE ESTIMATION
  // =============================================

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
      ROS_WARN_THROTTLE(2.0, "[TS-IBVS-LMI-D-ETH] vpPose failed: %s", e.what());
      return false;
    }
  }

  double estimateDepthFromArea(double area)
  {
    double f_avg = (px_ + py_) / 2.0;
    double Z_est = cube_size_ * f_avg / std::sqrt(area);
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
      ROS_WARN("[TS-IBVS-LMI-D-ETH] Large corner motion, resetting tracking");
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
  // COLOR DETECTION HELPERS
  // =============================================

  /**
   * @brief Detect a colored region and extract ordered corners.
   * @param hsv  HSV image
   * @param mask_out  output mask for visualization
   * @param corners_out  output: 4 ordered corners in pixel coords
   * @param area_out  output: contour area
   * @param contour_out  output: best contour
   * @param is_red  true: detect red (dual-range), false: detect green (single range)
   * @return true if detection succeeded
   */
  bool detectColoredRegion(const cv::Mat& hsv, cv::Mat& mask_out,
                           std::vector<cv::Point2f>& corners_out,
                           double& area_out,
                           std::vector<cv::Point>& contour_out,
                           bool is_red)
  {
    cv::Mat mask;
    if (is_red) {
      cv::Mat mask1, mask2;
      cv::inRange(hsv, cv::Scalar(h_low1_, s_min_, v_min_),
                  cv::Scalar(h_high1_, 255, 255), mask1);
      cv::inRange(hsv, cv::Scalar(h_low2_, s_min_, v_min_),
                  cv::Scalar(h_high2_, 255, 255), mask2);
      mask = mask1 | mask2;
    } else {
      cv::inRange(hsv, cv::Scalar(green_h_low_, green_s_min_, green_v_min_),
                  cv::Scalar(green_h_high_, 255, 255), mask);
    }

    cv::Mat kernel = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3));
    cv::morphologyEx(mask, mask, cv::MORPH_CLOSE, kernel);
    cv::morphologyEx(mask, mask, cv::MORPH_OPEN, kernel);
    mask_out = mask;

    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

    if (contours.empty()) return false;

    size_t best = 0;
    double bestArea = 0.0;
    for (size_t i = 0; i < contours.size(); ++i) {
      double a = std::fabs(cv::contourArea(contours[i]));
      if (a > bestArea) { bestArea = a; best = i; }
    }

    double min_a = is_red ? min_area_ : green_min_area_;
    if (bestArea < min_a) return false;

    area_out = bestArea;
    contour_out = contours[best];

    std::vector<cv::Point2f> contour_f;
    for (const auto& pt : contours[best])
      contour_f.push_back(cv::Point2f(pt.x, pt.y));

    cv::RotatedRect rect = cv::minAreaRect(contour_f);
    cv::Point2f rc[4];
    rect.points(rc);
    corners_out = orderCorners(rc);
    return true;
  }

  // =============================================
  // MAIN IMAGE CALLBACK
  // =============================================

  void imageCb(const sensor_msgs::ImageConstPtr& msg)
  {
    double current_time = ros::Time::now().toSec();

    // 1. Convert ROS Image -> OpenCV BGR
    cv::Mat bgr;
    try {
      bgr = cv_bridge::toCvShare(msg, "bgr8")->image.clone();
    } catch (const cv_bridge::Exception& e) {
      ROS_ERROR_THROTTLE(1.0, "[TS-IBVS-LMI-D-ETH] cv_bridge error: %s", e.what());
      handleTargetLost();
      return;
    }
    if (bgr.empty()) {
      ROS_WARN_THROTTLE(1.0, "[TS-IBVS-LMI-D-ETH] Empty image.");
      handleTargetLost();
      return;
    }

    // 2. BGR -> HSV
    cv::Mat hsv;
    cv::cvtColor(bgr, hsv, cv::COLOR_BGR2HSV);

    // =============================================
    // 3. DETECT RED CUBE (desired features s*)
    // =============================================
    cv::Mat red_mask;
    std::vector<cv::Point2f> red_corners;
    double red_area;
    std::vector<cv::Point> red_contour;
    bool red_ok = detectColoredRegion(hsv, red_mask, red_corners, red_area, red_contour, true);

    if (red_ok) {
      // ================================================================
      // COMPUTE s* WITH 3D HEIGHT OFFSET (not raw red cube features!)
      //
      // The desired position for the green marker is NOT at the cube,
      // but at approach_height ABOVE the cube in world Z.
      // We project this 3D offset through the camera model.
      // ================================================================

      // (a) Red cube centroid in normalized image coords
      cv::Moments red_m = cv::moments(red_contour);
      double red_cu = red_m.m10 / red_m.m00;
      double red_cv = red_m.m01 / red_m.m00;
      double x_cube_n, y_cube_n;
      vpPixelMeterConversion::convertPoint(cam_, red_cu, red_cv, x_cube_n, y_cube_n);

      // (b) Estimate Z_cube from red area
      double f_avg_red = (px_ + py_) / 2.0;
      double Z_cube = cube_size_ * f_avg_red / std::sqrt(red_area);
      Z_cube = std::max(0.1, std::min(2.0, Z_cube));

      // (c) Red cube 3D position in camera optical frame
      Eigen::Vector3d P_cube_cam(x_cube_n * Z_cube, y_cube_n * Z_cube, Z_cube);

      // (d) Get world-up vector in camera optical frame via TF
      Eigen::Vector3d world_z_in_cam(0, 0, 1);  // fallback
      try {
        geometry_msgs::TransformStamped tf_cam_base =
            tf_buffer_.lookupTransform(camera_frame_, "base_link", ros::Time(0), ros::Duration(0.05));
        Eigen::Quaterniond q_cb(
            tf_cam_base.transform.rotation.w,
            tf_cam_base.transform.rotation.x,
            tf_cam_base.transform.rotation.y,
            tf_cam_base.transform.rotation.z);
        Eigen::Matrix3d R_cam_base = q_cb.toRotationMatrix();
        world_z_in_cam = R_cam_base.col(2);  // base_link Z-axis in camera frame
      } catch (const tf2::TransformException& ex) {
        ROS_WARN_THROTTLE(2.0, "[ETH] TF cam->base_link failed for height offset: %s", ex.what());
      }

      // (e) Desired marker 3D position = cube + approach_height * world_up
      Eigen::Vector3d P_marker_desired = P_cube_cam + approach_height_ * world_z_in_cam;

      // Safety: ensure marker is in front of camera
      if (P_marker_desired(2) < 0.05) {
        ROS_WARN_THROTTLE(1.0, "[ETH] Desired marker behind camera! Z=%.3f", P_marker_desired(2));
        P_marker_desired(2) = 0.05;
      }

      // (f) Project desired marker center to normalized image coords
      double x_star_center = P_marker_desired(0) / P_marker_desired(2);
      double y_star_center = P_marker_desired(1) / P_marker_desired(2);
      double Z_marker_desired = P_marker_desired(2);

      // (g) Build s* as 4 corners of the marker at the projected position
      //     (square of marker_size at distance Z_marker_desired)
      double half_n = (marker_size_ / 2.0) / Z_marker_desired;
      // Order: TL, TR, BR, BL (matching orderCorners convention)
      s_star_dynamic_(0) = x_star_center - half_n;  // TL x
      s_star_dynamic_(1) = y_star_center - half_n;  // TL y
      s_star_dynamic_(2) = x_star_center + half_n;  // TR x
      s_star_dynamic_(3) = y_star_center - half_n;  // TR y
      s_star_dynamic_(4) = x_star_center + half_n;  // BR x
      s_star_dynamic_(5) = y_star_center + half_n;  // BR y
      s_star_dynamic_(6) = x_star_center - half_n;  // BL x
      s_star_dynamic_(7) = y_star_center + half_n;  // BL y

      // (h) Convert to pixel coords for visualization
      for (int i = 0; i < 4; i++) {
        double px = s_star_dynamic_(2*i) * px_ + u0_;
        double py = s_star_dynamic_(2*i + 1) * py_ + v0_;
        desired_pixels_dynamic_[i] = cv::Point2f(px, py);
      }

      if (!s_star_initialized_) {
        ROS_INFO("[TS-IBVS-LMI-D-ETH] s* computed: marker at %.2fm above cube (Z_cube=%.2f, Z_marker=%.2f)",
                 approach_height_, Z_cube, Z_marker_desired);
        s_star_initialized_ = true;
      }
    } else {
      if (!s_star_initialized_) {
        ROS_WARN_THROTTLE(1.0, "[TS-IBVS-LMI-D-ETH] Red cube not detected, s* not initialized yet.");
        publishZeroTwist();
        prev_time_ = current_time;
        return;
      }
      // else: keep using last known s*
      ROS_WARN_THROTTLE(2.0, "[TS-IBVS-LMI-D-ETH] Red cube lost, using last known s*.");
    }

    // =============================================
    // 4. DETECT GREEN EE MARKER (current features s)
    // =============================================
    cv::Mat green_mask;
    std::vector<cv::Point2f> green_corners;
    double green_area;
    std::vector<cv::Point> green_contour;
    bool green_ok = detectColoredRegion(hsv, green_mask, green_corners, green_area, green_contour, false);

    if (!green_ok) {
      ROS_WARN_THROTTLE(1.0, "[TS-IBVS-LMI-D-ETH] Green EE marker not detected (area too small?).");
      handleTargetLost();
      return;
    }

    target_lost_count_ = 0;

    // Temporal matching for green marker
    if (!first_detection_) {
      green_corners = matchCornersTemporal(green_corners);
    }
    prev_corners_ = green_corners;
    first_detection_ = false;

    // =============================================
    // 5. Compute current features s from green marker
    // =============================================
    Eigen::VectorXd s_current(8);
    for (int i = 0; i < 4; i++) {
      double x, y;
      vpPixelMeterConversion::convertPoint(cam_, green_corners[i].x, green_corners[i].y, x, y);
      s_current(2*i) = x;
      s_current(2*i + 1) = y;
    }

    // 6. Estimate depth from green marker area
    double f_avg = (px_ + py_) / 2.0;
    double Z_est = marker_size_ * f_avg / std::sqrt(green_area);
    double Z_used = std::max(Z_min_, std::min(Z_max_, Z_est));

    // =============================================
    // 7. EYE-TO-HAND: Lookup ᶜV_e
    // =============================================
    geometry_msgs::TransformStamped tf_cam_ee;
    try {
      tf_cam_ee = tf_buffer_.lookupTransform(
          camera_frame_, ee_frame_, ros::Time(0), ros::Duration(0.05));
    } catch (const tf2::TransformException& ex) {
      ROS_WARN_THROTTLE(1.0, "[TS-IBVS-LMI-D-ETH] TF lookup %s -> %s failed: %s",
                         camera_frame_.c_str(), ee_frame_.c_str(), ex.what());
      publishZeroTwist();
      prev_time_ = current_time;
      return;
    }
    Eigen::Matrix<double, 6, 6> cVe = buildVelocityTwistMatrix(tf_cam_ee);

    // =============================================
    // 8. TS-PDC CONTROL (DISCRETE, EYE-TO-HAND)
    // =============================================

    // Error: e = s_green - s* (green marker - computed desired position above cube)
    Eigen::VectorXd e = s_current - s_star_dynamic_;

    // Reduced state: x(k) = L_hat^+ @ e(k)
    Eigen::VectorXd x = computeReducedState(e);

    // State jump filter
    if (converged_ && prev_x_.norm() > 1e-6) {
      double jump_ratio = (x - prev_x_).norm() / prev_x_.norm();
      if (jump_ratio > 10.0) {
        ROS_WARN_THROTTLE(1.0, "[TS-IBVS-LMI-D-ETH] Detection glitch rejected: jump=%.1f", jump_ratio);
        publishZeroTwist();
        prev_time_ = current_time;
        return;
      }
    }

    // TS memberships
    double h_far, h_close;
    computeTSMemberships(Z_used, h_far, h_close);

    // Camera-frame control: v_c = -(h_far*F1 + h_close*F2) @ x
    Eigen::VectorXd v_c = computeControl(x, h_far, h_close);

    // Eye-to-hand transform (Chaumette eq. [6.9]):
    //   ṡ = -Ls · ᶜVe · ve  ⟹  ve = -(ᶜVe)⁻¹ · v_c
    Eigen::VectorXd v_e = -(cVe.inverse()) * v_c;

    // DIAGNOSTIC
    ROS_INFO_THROTTLE(1.0,
      "[ETH-DIAG] v_c=(%.4f,%.4f,%.4f) v_e=(%.4f,%.4f,%.4f) ||e||=%.4f Z=%.2f",
      v_c(0), v_c(1), v_c(2), v_e(0), v_e(1), v_e(2), e.norm(), Z_used);

    // Lyapunov
    double V = computeLyapunovValue(x);
    double raw_delta_V;
    double delta_V = computeLyapunovDifference(V, raw_delta_V);

    double e_norm = e.norm();
    double x_norm = x.norm();

    // Convergence check
    if (converged_) {
      if (x_norm < error_threshold_ * 3.0) {
        publishZeroTwist();
        publishDebugTopics(e, x, v_e, h_far, h_close, Z_used, V, delta_V);
        publishVisualization(bgr, green_corners, red_ok ? red_corners : std::vector<cv::Point2f>(), Z_used, x_norm);
        ROS_INFO_THROTTLE(2.0, "[TS-IBVS-LMI-D-ETH] Holding (converged). ||x||=%.6f", x_norm);
        prev_time_ = current_time;
        prev_x_ = x;
        lyap_V_prev_ = V;
        return;
      } else {
        ROS_WARN("[TS-IBVS-LMI-D-ETH] Lost convergence! ||x||=%.6f", x_norm);
        converged_ = false;
        convergence_count_ = 0;
      }
    } else {
      if (x_norm < error_threshold_) {
        convergence_count_++;
        if (convergence_count_ >= CONVERGENCE_FRAMES) {
          ROS_INFO("[TS-IBVS-LMI-D-ETH] *** CONVERGED! ||x||=%.6f < %.6f ***",
                   x_norm, error_threshold_);
          converged_ = true;
          publishZeroTwist();
          publishDebugTopics(e, x, v_e, h_far, h_close, Z_used, V, delta_V);
          publishVisualization(bgr, green_corners, red_ok ? red_corners : std::vector<cv::Point2f>(), Z_used, x_norm);
          prev_time_ = current_time;
          prev_x_ = x;
          lyap_V_prev_ = V;
          return;
        }
      } else {
        convergence_count_ = 0;
      }
    }

    // Edge factor (on green marker centroid)
    cv::Moments m = cv::moments(green_contour);
    double centroid_u = m.m10 / m.m00;
    double centroid_v = m.m01 / m.m00;
    double edge_factor = computeEdgeFactor(centroid_u, centroid_v, bgr.cols, bgr.rows);
    v_e *= edge_factor;

    // Saturate
    double vx = clamp(v_e(0), max_linear_vel_);
    double vy = clamp(v_e(1), max_linear_vel_);
    double vz = clamp(v_e(2), max_linear_vel_);
    double wx = clamp(v_e(3), max_angular_vel_);
    double wy = clamp(v_e(4), max_angular_vel_);
    double wz = clamp(v_e(5), max_angular_vel_);

    // Publish v_e in EE frame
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

    // Debug topics
    Eigen::VectorXd v_e_sat(6);
    v_e_sat << vx, vy, vz, wx, wy, wz;
    publishDebugTopics(e, x, v_e_sat, h_far, h_close, Z_used, V, delta_V);

    // Visualize
    publishVisualization(bgr, green_corners, red_ok ? red_corners : std::vector<cv::Point2f>(), Z_used, x_norm);

    // Update state
    prev_time_ = current_time;
    prev_x_ = x;
    lyap_V_prev_ = V;

    ROS_INFO_THROTTLE(0.5,
      "[TS-PDC-LMI-D-ETH] Z=%.2f h=(%.2f,%.2f) ||e||=%.4f ||x||=%.4f V=%.4f dV=%.4f ve=(%.3f,%.3f,%.3f)",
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
    {
      std_msgs::Float64MultiArray msg;
      msg.data.resize(8);
      for (int i = 0; i < 8; i++) {
        msg.data[i] = e(i);
      }
      error_pub_.publish(msg);
    }
    
    {
      std_msgs::Float64MultiArray msg;
      msg.data.resize(7);
      for (int i = 0; i < 6; i++) {
        msg.data[i] = x(i);
      }
      msg.data[6] = x.norm();
      reduced_state_pub_.publish(msg);
    }
    
    {
      std_msgs::Float64MultiArray msg;
      msg.data.resize(15);
      msg.data[0] = Z;
      msg.data[1] = h_close;
      msg.data[2] = h_far;
      msg.data[3] = u(0);
      msg.data[4] = u(1);
      msg.data[5] = u(2);
      msg.data[6] = u(3);
      msg.data[7] = u(4);
      msg.data[8] = u(5);
      msg.data[9] = u.norm();
      msg.data[10] = e.norm();
      msg.data[11] = x.norm();
      msg.data[12] = 1.0 / Z;
      msg.data[13] = Z_min_;
      msg.data[14] = Z_max_;
      ts_pub_.publish(msg);
    }
    
    {
      std_msgs::Float64MultiArray msg;
      msg.data.resize(4);
      msg.data[0] = V;
      msg.data[1] = delta_V;
      msg.data[2] = x.norm();
      msg.data[3] = (delta_V < 0) ? 1.0 : 0.0;
      lyapunov_pub_.publish(msg);
    }
  }

  void publishVisualization(const cv::Mat& bgr,
                            const std::vector<cv::Point2f>& green_corners,
                            const std::vector<cv::Point2f>& red_corners,
                            double Z_est, double x_norm)
  {
    cv::Mat viz = bgr.clone();

    if (trajectories_.size() != 4) {
      trajectories_.resize(4);
    }

    cv::Scalar green_color(0, 255, 0);   // green marker = current s (green overlay)
    cv::Scalar red_color(0, 0, 255);     // red cube = desired s* (red overlay)
    cv::Scalar link_color(255, 255, 0);  // yellow error lines
    cv::Scalar trajectory_colors[4] = {
      cv::Scalar(255, 100, 100),
      cv::Scalar(100, 255, 100),
      cv::Scalar(100, 100, 255),
      cv::Scalar(255, 255, 100)
    };

    // Draw RED CUBE (desired s*) if available
    if (red_corners.size() == 4) {
      for (int i = 0; i < 4; i++) {
        cv::Point2f pd = red_corners[i];
        cv::rectangle(viz,
                      cv::Point(pd.x - 8, pd.y - 8),
                      cv::Point(pd.x + 8, pd.y + 8),
                      red_color, 2);
        cv::line(viz, pd, red_corners[(i + 1) % 4], red_color, 1);
        cv::putText(viz, "s*" + std::to_string(i), cv::Point(pd.x + 10, pd.y - 10),
                    cv::FONT_HERSHEY_SIMPLEX, 0.4, red_color, 1);
      }
    } else if (s_star_initialized_) {
      // Draw from last known s*
      for (int i = 0; i < 4; i++) {
        cv::Point2f pd = desired_pixels_dynamic_[i];
        cv::rectangle(viz,
                      cv::Point(pd.x - 8, pd.y - 8),
                      cv::Point(pd.x + 8, pd.y + 8),
                      cv::Scalar(0, 0, 180), 2);
        cv::line(viz, pd, desired_pixels_dynamic_[(i + 1) % 4], cv::Scalar(0, 0, 180), 1);
      }
    }

    // Draw GREEN MARKER (current s) and trajectories
    if (green_corners.size() == 4) {
      for (int i = 0; i < 4; i++) {
        cv::Point2f pc = green_corners[i];
        cv::circle(viz, pc, 6, green_color, -1);
        cv::circle(viz, pc, 8, green_color, 2);
        cv::line(viz, pc, green_corners[(i + 1) % 4], green_color, 2);
        cv::putText(viz, "s" + std::to_string(i), cv::Point(pc.x + 10, pc.y + 5),
                    cv::FONT_HERSHEY_SIMPLEX, 0.4, green_color, 1);

        // Error line from current to desired
        if (s_star_initialized_) {
          cv::line(viz, pc, desired_pixels_dynamic_[i], link_color, 1, cv::LINE_AA);
        }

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
    std::string status = converged_ ? "TS-PDC-LMI-D-ETH CONVERGED" : "TS-PDC-LMI-D-ETH SERVOING";
    cv::Scalar status_color = converged_ ? cv::Scalar(0, 255, 0) : cv::Scalar(255, 165, 0);
    cv::putText(viz, status, cv::Point(10, 30),
                cv::FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2);

    char info[128];
    snprintf(info, sizeof(info), "Z: %.3f m  ||x||: %.6f  Ts: %.3f s", Z_est, x_norm, Ts_);
    cv::putText(viz, info, cv::Point(10, 60),
                cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(255, 255, 255), 2);

    snprintf(info, sizeof(info), "h_close=%.2f  h_far=%.2f", current_h_close_, current_h_far_);
    cv::putText(viz, info, cv::Point(10, 85),
                cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(0, 255, 255), 1);

    cv::putText(viz, "Eye-to-Hand (green=EE, red=target)", cv::Point(10, 105),
                cv::FONT_HERSHEY_SIMPLEX, 0.4, cv::Scalar(200, 200, 200), 1);

    // TS membership bar
    int bar_x = 10, bar_y = 120, bar_w = 200, bar_h = 20;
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
    cv::rectangle(viz, cv::Point(10, viz.rows - 80), cv::Point(300, viz.rows - 10),
                  cv::Scalar(40, 40, 40), -1);
    cv::putText(viz, "Green circles: EE marker (current s)", cv::Point(15, viz.rows - 60),
                cv::FONT_HERSHEY_SIMPLEX, 0.4, green_color, 1);
    cv::putText(viz, "Red squares: Target cube (desired s*)", cv::Point(15, viz.rows - 40),
                cv::FONT_HERSHEY_SIMPLEX, 0.4, red_color, 1);
    cv::putText(viz, "Yellow: error vectors", cv::Point(15, viz.rows - 20),
                cv::FONT_HERSHEY_SIMPLEX, 0.4, link_color, 1);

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
    twist_pub_.publish(cmd);
    
    ROS_WARN_THROTTLE(0.5, "[TS-IBVS-LMI-D-ETH] Target lost, count=%d/%d",
                      target_lost_count_, max_lost_frames_);
  }
};

// =============================================
// MAIN
// =============================================

int main(int argc, char** argv)
{
  ros::init(argc, argv, "ur5e_ts_ibvs_lmi_discrete_eth");
  ros::NodeHandle nh("~");
  
  UR5eTSIBVSLMIDiscreteETH node(nh);
  
  ros::spin();
  return 0;
}
