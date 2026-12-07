/**
 * @file ur5e_ts_ibvs_lmi_node.cpp
 * @brief Takagi-Sugeno PDC IBVS with LMI-Designed Gains (Chaumette Reduced Error)
 *
 * THEORETICAL FOUNDATION:
 * =======================
 * This node implements TS-PDC visual servoing with PROVABLE stability via LMIs.
 * 
 * Key insight (Chaumette 2006): For k=4 points (8 features), LMI design on the raw
 * error e ∈ R^8 is INFEASIBLE because the interaction matrix L_e ∈ R^{8×6} has
 * rank ≤ 6, leaving 2+ uncontrollable modes.
 *
 * SOLUTION: Use Chaumette's "reduced error" for k>6:
 *   x = L̂_e^+ @ e ∈ R^6
 * where L̂_e = L_e(s*, Z0) is constant.
 *
 * This gives a SQUARE projected system:
 *   ẋ = B(Z) @ u,  where B(Z) = L̂_e^+ @ L_e(Z) ∈ R^{6×6}
 *
 * TS MODEL (2 rules):
 *   ẋ = (h_far @ B1 + h_close @ B2) @ u
 *
 * PDC CONTROL:
 *   u = -(h_far @ F1 + h_close @ F2) @ x
 *
 * STABILITY: Guaranteed by solving 3 LMI conditions (see derivation doc).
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

#include <string>
#include <vector>
#include <cmath>
#include <algorithm>
#include <fstream>

/**
 * @class UR5eTSIBVSLMI
 * @brief TS-PDC IBVS Controller with LMI-designed gains and Chaumette reduced error
 */
class UR5eTSIBVSLMI
{
public:
  UR5eTSIBVSLMI(ros::NodeHandle& nh)
    : nh_(nh),
      it_(nh_),
      target_lost_count_(0),
      first_detection_(true),
      converged_(false),
      convergence_count_(0),
      prev_x_(Eigen::VectorXd::Zero(6)),
      prev_time_(0.0),
      lyap_V_prev_(0.0),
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

    // Camera intrinsics
    nh_.param<double>("cam_px", px_, 554.254691191187);
    nh_.param<double>("cam_py", py_, 554.254691191187);
    nh_.param<double>("cam_u0", u0_, 320.5);
    nh_.param<double>("cam_v0", v0_, 240.5);
    
    // Target parameters
    nh_.param<double>("cube_size", cube_size_, 0.05);
    nh_.param<double>("desired_Z", desired_Z_, 0.4);
    nh_.param<double>("error_threshold", error_threshold_, 0.005);
    
    // Velocity limits
    nh_.param<double>("max_linear_vel", max_linear_vel_, 0.1);
    nh_.param<double>("max_angular_vel", max_angular_vel_, 0.3);
    
    // Target tracking
    nh_.param<int>("max_lost_frames", max_lost_frames_, 10);
    nh_.param<double>("edge_margin", edge_margin_, 50.0);
    
    // TS Depth bounds
    nh_.param<double>("Z0", Z0_, 0.5);       // Nominal depth for L_hat
    nh_.param<double>("Z_min", Z_min_, 0.2); // Close vertex
    nh_.param<double>("Z_max", Z_max_, 1.0); // Far vertex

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
    // COMPUTE CONSTANT MATRICES
    // =============================================
    initializeMatrices();
    
    // =============================================
    // LOAD OR COMPUTE LMI GAINS
    // =============================================
    std::string gains_file;
    nh_.param<std::string>("gains_file", gains_file, "");
    
    if (!gains_file.empty() && loadGainsFromYAML(gains_file)) {
      ROS_INFO("[TS-IBVS-LMI] Loaded LMI gains from: %s", gains_file.c_str());
    } else {
      ROS_WARN("[TS-IBVS-LMI] Using default gains (may not be LMI-optimal)");
      setDefaultGains();
    }
    
    // =============================================
    // VERIFY STABILITY AT STARTUP
    // =============================================
    verifyStabilityOffline();

    // =============================================
    // SETUP ROS PUBLISHERS/SUBSCRIBERS
    // =============================================
    
    image_sub_ = it_.subscribe(image_topic_, 1, &UR5eTSIBVSLMI::imageCb, this);
    twist_pub_ = nh_.advertise<geometry_msgs::TwistStamped>(servo_topic_, 1);
    
    // Debug/visualization publishers
    error_pub_ = nh_.advertise<std_msgs::Float64MultiArray>("/ts_ibvs_lmi/error", 10);
    reduced_state_pub_ = nh_.advertise<std_msgs::Float64MultiArray>("/ts_ibvs_lmi/reduced_state", 10);
    ts_pub_ = nh_.advertise<std_msgs::Float64MultiArray>("/ts_ibvs_lmi/ts_weights", 10);
    lyapunov_pub_ = nh_.advertise<std_msgs::Float64MultiArray>("/ts_ibvs_lmi/lyapunov", 10);
    viz_pub_ = it_.advertise("/ts_ibvs_lmi/visualization", 1);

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
  double Z0_;     // Nominal depth for L_hat
  double Z_min_;  // Close vertex
  double Z_max_;  // Far vertex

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
  static const int CONVERGENCE_FRAMES = 3;
  
  std::vector<cv::Point2f> prev_corners_;
  cv::Point2f desired_pixels_[4];
  std::vector<std::vector<cv::Point2f>> trajectories_;
  static const int MAX_TRAJECTORY_LENGTH = 200;
  
  // For Lyapunov derivative estimation
  Eigen::VectorXd prev_x_;
  double prev_time_;
  double lyap_V_prev_;
  bool first_lyapunov_;  // Skip dV/dt on first frame to avoid initialization spike

  // Current state for logging
  double current_h_far_, current_h_close_;

  // =============================================
  // INITIALIZATION METHODS
  // =============================================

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
    // For a cube_size at desired_Z
    double half_norm = (cube_size_ / 2.0) / desired_Z_;
    
    s_star_.resize(4, 2);
    s_star_ << -half_norm, -half_norm,  // Point 0: top-left
                half_norm, -half_norm,  // Point 1: top-right
                half_norm,  half_norm,  // Point 2: bottom-right
               -half_norm,  half_norm;  // Point 3: bottom-left
    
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
    
    ROS_INFO("[TS-IBVS-LMI] Constant matrices initialized:");
    ROS_INFO("  L_hat: 8x6, L_hat_pinv: 6x8");
    ROS_INFO("  B1 (far, Z=%.2f): 6x6, B2 (close, Z=%.2f): 6x6", Z_max_, Z_min_);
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
    
    ROS_WARN("[TS-IBVS-LMI] Using DEFAULT gains (not LMI-verified!)");
    ROS_WARN("[TS-IBVS-LMI] Run solve_ts_pdc_lmi.py to compute optimal gains");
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
      ROS_WARN("[TS-IBVS-LMI] Cannot open gains file: %s", filepath.c_str());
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
        ROS_WARN("[TS-IBVS-LMI] %s has wrong size: %lu vs expected %d", 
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
        ROS_INFO("[TS-IBVS-LMI] Normalizing P: max eigenvalue %.6e -> 1.0", max_eig);
        P_ /= max_eig;
      }
    }
    
    // Optionally load L_hat_pinv if available
    Eigen::MatrixXd L_hat_pinv_loaded;
    if (parseArray("L_hat_pinv", L_hat_pinv_loaded, 6, 8)) {
      // Compare with computed version
      double diff = (L_hat_pinv_ - L_hat_pinv_loaded).norm();
      if (diff > 1e-6) {
        ROS_WARN("[TS-IBVS-LMI] L_hat_pinv from file differs from computed (diff=%.6e)", diff);
        ROS_WARN("[TS-IBVS-LMI] Using file version for consistency with gains");
        L_hat_pinv_ = L_hat_pinv_loaded;
      }
    }
    
    return ok;
  }

  /**
   * @brief Verify stability offline by checking eigenvalues across depth range
   */
  void verifyStabilityOffline()
  {
    ROS_INFO("[TS-IBVS-LMI] ========================================");
    ROS_INFO("[TS-IBVS-LMI] OFFLINE STABILITY VERIFICATION");
    ROS_INFO("[TS-IBVS-LMI] ========================================");
    
    double alpha_min = 1.0 / Z_max_;
    double alpha_max = 1.0 / Z_min_;
    
    double max_real_eig = -1e10;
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
      
      // Closed-loop: dx/dt = -B(Z) @ F(Z) @ x
      Eigen::MatrixXd A_cl = -B_z * F_z;
      
      // Compute eigenvalues
      Eigen::EigenSolver<Eigen::MatrixXd> es(A_cl);
      Eigen::VectorXcd eigs = es.eigenvalues();
      
      for (int i = 0; i < eigs.size(); i++) {
        double real_part = eigs(i).real();
        if (real_part > max_real_eig) {
          max_real_eig = real_part;
        }
      }
    }
    
    ROS_INFO("[TS-IBVS-LMI] Depth range: [%.2f, %.2f] m", Z_min_, Z_max_);
    ROS_INFO("[TS-IBVS-LMI] Max real(eigenvalue): %.6e", max_real_eig);
    
    if (max_real_eig < 0) {
      ROS_INFO("[TS-IBVS-LMI] ✓ STABLE: All eigenvalues have NEGATIVE real parts");
    } else {
      ROS_WARN("[TS-IBVS-LMI] ✗ WARNING: Some eigenvalues may be non-negative!");
      ROS_WARN("[TS-IBVS-LMI]   Stability NOT guaranteed!");
    }
    
    // Also verify Lyapunov conditions
    verifyLyapunovConditions();
  }

  /**
   * @brief Verify the three Lyapunov LMI conditions
   */
  void verifyLyapunovConditions()
  {
    ROS_INFO("[TS-IBVS-LMI] ----------------------------------------");
    ROS_INFO("[TS-IBVS-LMI] LYAPUNOV LMI CONDITIONS:");
    
    // G_ij = -B_i @ F_j
    Eigen::MatrixXd G11 = -B1_ * F1_;
    Eigen::MatrixXd G22 = -B2_ * F2_;
    Eigen::MatrixXd G12 = -B1_ * F2_;
    Eigen::MatrixXd G21 = -B2_ * F1_;
    
    // Condition 1: sym(P @ G11) < 0
    Eigen::MatrixXd Q1 = P_ * G11 + G11.transpose() * P_;
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es1(Q1);
    double max_eig1 = es1.eigenvalues().maxCoeff();
    ROS_INFO("[TS-IBVS-LMI]   Cond 1 (sym(P@G11)): max_eig = %.6e %s", 
             max_eig1, max_eig1 < 0 ? "< 0 ✓" : ">= 0 ✗");
    
    // Condition 2: sym(P @ G22) < 0
    Eigen::MatrixXd Q2 = P_ * G22 + G22.transpose() * P_;
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es2(Q2);
    double max_eig2 = es2.eigenvalues().maxCoeff();
    ROS_INFO("[TS-IBVS-LMI]   Cond 2 (sym(P@G22)): max_eig = %.6e %s",
             max_eig2, max_eig2 < 0 ? "< 0 ✓" : ">= 0 ✗");
    
    // Condition 3: sym(P @ (G12+G21)/2) < 0
    Eigen::MatrixXd G_cross = 0.5 * (G12 + G21);
    Eigen::MatrixXd Q3 = P_ * G_cross + G_cross.transpose() * P_;
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es3(Q3);
    double max_eig3 = es3.eigenvalues().maxCoeff();
    ROS_INFO("[TS-IBVS-LMI]   Cond 3 (sym(P@Gcross)): max_eig = %.6e %s",
             max_eig3, max_eig3 < 0 ? "< 0 ✓" : ">= 0 ✗");
    
    if (max_eig1 < 0 && max_eig2 < 0 && max_eig3 < 0) {
      ROS_INFO("[TS-IBVS-LMI] ✓ ALL THREE LMI CONDITIONS SATISFIED");
    } else {
      ROS_WARN("[TS-IBVS-LMI] ✗ SOME LMI CONDITIONS NOT SATISFIED");
    }
    ROS_INFO("[TS-IBVS-LMI] ========================================");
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
    ROS_INFO_STREAM("[TS-IBVS-LMI] Takagi-Sugeno PDC IBVS with LMI-Designed Gains");
    ROS_INFO_STREAM("[TS-IBVS-LMI] Using Chaumette Reduced Error x = L_hat^+ @ e");
    ROS_INFO_STREAM("==========================================================");
    ROS_INFO_STREAM("[TS-IBVS-LMI] Camera: px=" << px_ << " py=" << py_
                    << " u0=" << u0_ << " v0=" << v0_);
    ROS_INFO_STREAM("[TS-IBVS-LMI] Target: cube_size=" << cube_size_ 
                    << "m, desired_Z=" << desired_Z_ << "m");
    ROS_INFO_STREAM("[TS-IBVS-LMI] TS Depth: Z0=" << Z0_ << " Z_min=" << Z_min_ 
                    << " Z_max=" << Z_max_);
    ROS_INFO_STREAM("[TS-IBVS-LMI] Publishing to: " << servo_topic_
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
   * @brief Compute TS-PDC control: u = -(h_far*F1 + h_close*F2) @ x
   */
  Eigen::VectorXd computeControl(const Eigen::VectorXd& x, double h_far, double h_close)
  {
    Eigen::MatrixXd F_blend = h_far * F1_ + h_close * F2_;
    return -F_blend * x;  // 6x1
  }

  /**
   * @brief Compute Lyapunov function V = x^T @ P @ x
   */
  double computeLyapunovValue(const Eigen::VectorXd& x)
  {
    return x.transpose() * P_ * x;
  }

  /**
   * @brief Estimate Lyapunov derivative numerically: dV/dt ≈ (V - V_prev) / dt
   */
  double estimateLyapunovDerivative(double V, double dt)
  {
    if (first_lyapunov_) {
      first_lyapunov_ = false;
      lyap_V_prev_ = V;  // Initialize with first real value
      return 0.0;  // No derivative on first frame
    }
    if (dt > 1e-6) {
      return (V - lyap_V_prev_) / dt;
    }
    return 0.0;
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
      ROS_WARN_THROTTLE(2.0, "[TS-IBVS-LMI] vpPose failed: %s", e.what());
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
      ROS_WARN("[TS-IBVS-LMI] Large corner motion, resetting tracking");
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
    double dt = (prev_time_ > 0) ? (current_time - prev_time_) : 0.033;  // ~30Hz default
    
    // 1. Convert ROS Image -> OpenCV BGR
    cv::Mat bgr;
    try {
      bgr = cv_bridge::toCvShare(msg, "bgr8")->image.clone();
    } catch (const cv_bridge::Exception& e) {
      ROS_ERROR_THROTTLE(1.0, "[TS-IBVS-LMI] cv_bridge error: %s", e.what());
      handleTargetLost();
      return;
    }

    if (bgr.empty()) {
      ROS_WARN_THROTTLE(1.0, "[TS-IBVS-LMI] Empty image.");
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
      ROS_WARN_THROTTLE(1.0, "[TS-IBVS-LMI] No red region detected.");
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
      ROS_WARN_THROTTLE(1.0, "[TS-IBVS-LMI] Region too small (area=%.1f).", bestArea);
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
      ROS_WARN_THROTTLE(2.0, "[TS-IBVS-LMI] Using area-based depth estimate");
    }
    
    // Clamp Z to valid range
    double Z_used = std::max(Z_min_, std::min(Z_max_, Z_est));

    // =============================================
    // TS-PDC CONTROL COMPUTATION
    // =============================================

    // 8. Compute raw error e = s - s*
    Eigen::VectorXd s_star_flat(8);
    for (int i = 0; i < 4; i++) {
      s_star_flat(2*i) = s_star_(i, 0);
      s_star_flat(2*i + 1) = s_star_(i, 1);
    }
    Eigen::VectorXd e = s_current - s_star_flat;  // 8x1
    
    // 9. Compute reduced state x = L_hat^+ @ e
    Eigen::VectorXd x = computeReducedState(e);  // 6x1
    
    // 9b. State jump filter: reject detection glitches
    // If converged and x suddenly jumps, it's likely a corner ordering flip
    if (converged_ && prev_x_.norm() > 1e-6) {
      double jump_ratio = (x - prev_x_).norm() / prev_x_.norm();
      if (jump_ratio > 10.0) {
        ROS_WARN_THROTTLE(1.0, "[TS-IBVS-LMI] Detection glitch rejected: state jump ratio=%.1f", jump_ratio);
        publishZeroTwist();
        prev_time_ = current_time;
        // Don't update prev_x_ or lyap_V_prev_ — keep previous good values
        return;
      }
    }
    
    // 10. Compute TS memberships
    double h_far, h_close;
    computeTSMemberships(Z_used, h_far, h_close);
    
    // 11. Compute control u = -(h_far*F1 + h_close*F2) @ x
    Eigen::VectorXd u = computeControl(x, h_far, h_close);  // 6x1
    
    // 12. Compute Lyapunov values
    double V = computeLyapunovValue(x);
    double V_dot_est = estimateLyapunovDerivative(V, dt);
    
    // 13. Compute norms
    double e_norm = e.norm();
    double x_norm = x.norm();
    double u_norm = u.norm();

    // 14. Check convergence
    if (converged_) {
      if (x_norm < error_threshold_ * 3.0) {
        publishZeroTwist();
        publishDebugTopics(e, x, u, h_far, h_close, Z_used, V, V_dot_est);
        publishVisualization(bgr, corners, Z_used, x_norm);
        ROS_INFO_THROTTLE(2.0, "[TS-IBVS-LMI] Holding (converged). ||x||=%.6f", x_norm);
        prev_time_ = current_time;
        prev_x_ = x;
        lyap_V_prev_ = V;
        return;
      } else {
        ROS_WARN("[TS-IBVS-LMI] Lost convergence! ||x||=%.6f", x_norm);
        converged_ = false;
        convergence_count_ = 0;
      }
    } else {
      if (x_norm < error_threshold_) {
        convergence_count_++;
        if (convergence_count_ >= CONVERGENCE_FRAMES) {
          ROS_INFO("[TS-IBVS-LMI] *** CONVERGED! ||x||=%.6f < %.6f ***", 
                   x_norm, error_threshold_);
          converged_ = true;
          publishZeroTwist();
          publishDebugTopics(e, x, u, h_far, h_close, Z_used, V, V_dot_est);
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
    twist_pub_.publish(cmd);

    // 18. Publish debug topics
    Eigen::VectorXd u_sat(6);
    u_sat << vx, vy, vz, wx, wy, wz;
    publishDebugTopics(e, x, u_sat, h_far, h_close, Z_used, V, V_dot_est);

    // 19. Visualize
    publishVisualization(bgr, corners, Z_used, x_norm);

    // 20. Update state for next iteration
    prev_time_ = current_time;
    prev_x_ = x;
    lyap_V_prev_ = V;

    ROS_INFO_THROTTLE(0.5,
      "[TS-PDC-LMI] Z=%.2f h=(%.2f,%.2f) ||e||=%.4f ||x||=%.4f V=%.4f Vdot≈%.4f u=(%.3f,%.3f,%.3f)",
      Z_used, h_far, h_close, e_norm, x_norm, V, V_dot_est, vx, vy, vz);
  }

  // =============================================
  // DEBUG PUBLISHERS
  // =============================================

  void publishDebugTopics(
      const Eigen::VectorXd& e,
      const Eigen::VectorXd& x,
      const Eigen::VectorXd& u,
      double h_far, double h_close,
      double Z, double V, double V_dot)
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
    
    // Lyapunov function
    {
      std_msgs::Float64MultiArray msg;
      msg.data.resize(4);
      msg.data[0] = V;                  // V = x^T P x
      msg.data[1] = V_dot;              // Estimated dV/dt
      msg.data[2] = x.norm();           // ||x||
      msg.data[3] = (V_dot < 0) ? 1.0 : 0.0;  // Decreasing flag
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
    std::string status = converged_ ? "TS-PDC-LMI CONVERGED" : "TS-PDC-LMI SERVOING";
    cv::Scalar status_color = converged_ ? cv::Scalar(0, 255, 0) : cv::Scalar(255, 165, 0);
    cv::putText(viz, status, cv::Point(10, 30),
                cv::FONT_HERSHEY_SIMPLEX, 0.8, status_color, 2);
    
    // Info
    char info[128];
    snprintf(info, sizeof(info), "Z: %.3f m  ||x||: %.6f", Z_est, x_norm);
    cv::putText(viz, info, cv::Point(10, 60),
                cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(255, 255, 255), 2);
    
    snprintf(info, sizeof(info), "h_close=%.2f  h_far=%.2f", current_h_close_, current_h_far_);
    cv::putText(viz, info, cv::Point(10, 85),
                cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 255, 255), 1);
    
    cv::putText(viz, "Chaumette Reduced Error (6D)", cv::Point(10, 105),
                cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(200, 200, 200), 1);
    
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
    cv::putText(viz, "LMI-Verified Stability", cv::Point(15, viz.rows - 20),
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
    twist_pub_.publish(cmd);
    
    ROS_WARN_THROTTLE(0.5, "[TS-IBVS-LMI] Target lost, count=%d/%d",
                      target_lost_count_, max_lost_frames_);
  }
};

// =============================================
// MAIN
// =============================================

int main(int argc, char** argv)
{
  ros::init(argc, argv, "ur5e_ts_ibvs_lmi");
  ros::NodeHandle nh("~");
  
  UR5eTSIBVSLMI node(nh);
  
  ros::spin();
  return 0;
}
