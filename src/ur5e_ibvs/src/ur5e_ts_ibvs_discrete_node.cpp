/**
 * @file ur5e_ts_ibvs_discrete_node.cpp
 * @brief Takagi-Sugeno (TS) Fuzzy IBVS with DISCRETE-TIME Model Builder
 * 
 * This node extends the continuous TS-IBVS with explicit discrete-time
 * state-space model computation for future MPC/LMI integration.
 * 
 * ============================================================================
 * DISCRETE-TIME IBVS MODEL (Forward Euler / Finite Difference)
 * ============================================================================
 * 
 * Continuous model:
 *   ṡ(t) = L_s(q(t)) · v_c(t)
 * 
 * Discretized model (forward Euler with sampling period T_s):
 *   s(k+1) = s(k) + T_s · L(k) · v_c(k)
 * 
 * Error form (with s* = constant desired features):
 *   e(k)   = s(k) - s*
 *   e(k+1) = e(k) + T_s · L(k) · v_c(k)
 * 
 * State-space form:
 *   x(k) = e(k) ∈ ℝ^(2·Np)   (Np=4 → 8)
 *   u(k) = v_c(k) ∈ ℝ^6
 *   A = I₈  (identity, since e(k+1) = e(k) + B(k)·u(k))
 *   B(k) = T_s · L(k)  ∈ ℝ^(8×6)
 * 
 * ============================================================================
 * 
 * Based on:
 * - Bueno-Lopez et al. (2012) "Fuzzy vs Non-fuzzy in 2D Visual Servoing"
 * - TS sector nonlinearity approach with PDC
 * 
 * @author Generated for UR5e Gazebo simulation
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

// ViSP includes for pose estimation and feature computation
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

// Eigen for discrete-time model matrices (for MPC/LMI integration)
#include <Eigen/Dense>

#include <string>
#include <vector>
#include <cmath>
#include <algorithm>

// ============================================================================
// DISCRETE-TIME IBVS MODEL STRUCTURE
// ============================================================================
/**
 * @struct DiscreteIBVSModel
 * @brief Contains all discrete-time IBVS model components at time k
 * 
 * State-space form: x(k+1) = A·x(k) + B(k)·u(k)
 * where: x(k) = e(k) = s(k) - s*  (error)
 *        u(k) = v_c(k)            (camera velocity)
 */
struct DiscreteIBVSModel
{
    // ─────────────────────────────────────────────────────────────────────
    // STEP 1: Sampling period (computed from timestamps or param)
    // ─────────────────────────────────────────────────────────────────────
    double T_s;                      ///< Sampling period [s] (dt between frames)
    
    // ─────────────────────────────────────────────────────────────────────
    // STEP 2: Current feature vector s(k) ∈ ℝ^8
    // ─────────────────────────────────────────────────────────────────────
    Eigen::VectorXd s_k;             ///< s(k) = [x1,y1,x2,y2,x3,y3,x4,y4]^T
    
    // ─────────────────────────────────────────────────────────────────────
    // STEP 3: Desired feature vector s* ∈ ℝ^8 (constant)
    // ─────────────────────────────────────────────────────────────────────
    Eigen::VectorXd s_star;          ///< s* = [x1*,y1*,x2*,y2*,x3*,y3*,x4*,y4*]^T
    
    // ─────────────────────────────────────────────────────────────────────
    // STEP 4: Error vector e(k) = s(k) - s* ∈ ℝ^8
    // ─────────────────────────────────────────────────────────────────────
    Eigen::VectorXd e_k;             ///< e(k) = s(k) - s*
    
    // ─────────────────────────────────────────────────────────────────────
    // STEP 5: Interaction matrix L(k) ∈ ℝ^(8×6)
    // ─────────────────────────────────────────────────────────────────────
    Eigen::MatrixXd L_k;             ///< L(k) = [L1; L2; L3; L4] stacked
    
    // ─────────────────────────────────────────────────────────────────────
    // STEP 8: State-space matrices
    // ─────────────────────────────────────────────────────────────────────
    Eigen::MatrixXd A;               ///< A = I₈ (state transition, identity)
    Eigen::MatrixXd B_k;             ///< B(k) = T_s · L(k) ∈ ℝ^(8×6)
    
    // ─────────────────────────────────────────────────────────────────────
    // Additional info for debugging
    // ─────────────────────────────────────────────────────────────────────
    double Z_used;                   ///< Depth used for L computation
    bool valid;                      ///< Model validity flag
    
    // Constructor initializes all matrices to correct dimensions
    DiscreteIBVSModel() 
        : T_s(0.0333333),            // Default 30 Hz
          s_k(Eigen::VectorXd::Zero(8)),
          s_star(Eigen::VectorXd::Zero(8)),
          e_k(Eigen::VectorXd::Zero(8)),
          L_k(Eigen::MatrixXd::Zero(8, 6)),
          A(Eigen::MatrixXd::Identity(8, 8)),
          B_k(Eigen::MatrixXd::Zero(8, 6)),
          Z_used(0.4),
          valid(false)
    {}
};


class UR5eTSIBVSDiscrete
{
public:
    UR5eTSIBVSDiscrete(ros::NodeHandle &nh)
        : nh_(nh),
          it_(nh_),
          target_lost_count_(0),
          first_detection_(true),
          converged_(false),
          convergence_count_(0),
          last_stamp_(ros::Time(0)),
          discrete_model_initialized_(false)
    {
        // =====================================================================
        // PARAMETER INITIALIZATION
        // =====================================================================
        
        // === Standard IBVS Parameters ===
        nh_.param<std::string>("image_topic", image_topic_,
                               std::string("/myur5e/wrist_camera/wrist_image_raw"));

        // Camera intrinsics (same as classic IBVS node)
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
        
        // Desired depth
        nh_.param<double>("desired_Z", desired_Z_, 0.4);
        
        // Error threshold for convergence
        nh_.param<double>("error_threshold", error_threshold_, 0.009);
        
        // Depth stress test parameters
        nh_.param<double>("depth_scale", depth_scale_, 1.0);
        nh_.param<double>("depth_bias", depth_bias_, 0.0);

        // === TS Fuzzy Parameters ===
        nh_.param<double>("Z_min", Z_min_, 0.5);
        nh_.param<double>("Z_max", Z_max_, 1.0);
        nh_.param<double>("lambda_1", lambda_1_, 0.7);  // Gain when close
        nh_.param<double>("lambda_2", lambda_2_, 0.3);  // Gain when far

        // === DISCRETE-TIME PARAMETERS (Part A, Step 1) ===
        // Option 1: Fixed sampling period from ROS param (default 30 Hz)
        nh_.param<double>("T_s", T_s_param_, 0.0333333);
        // Option 2: Compute dt from timestamps (enabled by default)
        nh_.param<bool>("use_timestamp_dt", use_timestamp_dt_, true);
        // Safety clamps for dt
        nh_.param<double>("dt_min", dt_min_, 0.005);   // Min 5 ms
        nh_.param<double>("dt_max", dt_max_, 0.1);    // Max 100 ms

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
        
        // Initialize 3D points and servo task
        initPointsAndServo();

        // =====================================================================
        // SUBSCRIBER / PUBLISHER SETUP
        // =====================================================================
        
        image_sub_ = it_.subscribe(image_topic_, 1,
                                   &UR5eTSIBVSDiscrete::imageCb, this);
        twist_pub_ = nh_.advertise<geometry_msgs::TwistStamped>(servo_topic_, 1);
        error_pub_ = nh_.advertise<std_msgs::Float64MultiArray>("/ts_ibvs/error", 10);
        ts_pub_ = nh_.advertise<std_msgs::Float64MultiArray>("/ts_ibvs/ts_weights", 10);
        viz_pub_ = it_.advertise("/ts_ibvs/visualization", 1);
        
        // === DISCRETE-TIME DEBUG PUBLISHERS (Part C) ===
        discrete_e_pub_ = nh_.advertise<std_msgs::Float64MultiArray>("/ts_ibvs/discrete_e", 10);
        discrete_L_pub_ = nh_.advertise<std_msgs::Float64MultiArray>("/ts_ibvs/discrete_L", 10);
        discrete_B_pub_ = nh_.advertise<std_msgs::Float64MultiArray>("/ts_ibvs/discrete_B", 10);
        discrete_dt_pub_ = nh_.advertise<std_msgs::Float64MultiArray>("/ts_ibvs/dt", 10);
        discrete_e_pred_pub_ = nh_.advertise<std_msgs::Float64MultiArray>("/ts_ibvs/e_pred", 10);
        discrete_s_pub_ = nh_.advertise<std_msgs::Float64MultiArray>("/ts_ibvs/discrete_s", 10);
        discrete_s_star_pub_ = nh_.advertise<std_msgs::Float64MultiArray>("/ts_ibvs/discrete_s_star", 10);
        
        // Compute desired pixel positions for visualization
        for (int i = 0; i < 4; i++) {
            double x_d = pd_[i].get_x();
            double y_d = pd_[i].get_y();
            desired_pixels_[i] = cv::Point2f(x_d * px_ + u0_, y_d * py_ + v0_);
        }

        ROS_INFO_STREAM("==========================================================");
        ROS_INFO_STREAM("[TS-IBVS-DISCRETE] Takagi-Sugeno Fuzzy IBVS with Discrete Model");
        ROS_INFO_STREAM("==========================================================");
        ROS_INFO_STREAM("[TS-IBVS-DISCRETE] Camera params: px=" << px_ << " py=" << py_
                        << " u0=" << u0_ << " v0=" << v0_);
        ROS_INFO_STREAM("[TS-IBVS-DISCRETE] desired_Z=" << desired_Z_
                        << " cube_size=" << cube_size_);
        ROS_INFO_STREAM("[TS-IBVS-DISCRETE] TS Parameters:");
        ROS_INFO_STREAM("[TS-IBVS-DISCRETE]   Z_min=" << Z_min_ << " Z_max=" << Z_max_);
        ROS_INFO_STREAM("[TS-IBVS-DISCRETE]   lambda_1=" << lambda_1_ << " (close)");
        ROS_INFO_STREAM("[TS-IBVS-DISCRETE]   lambda_2=" << lambda_2_ << " (far)");
        ROS_INFO_STREAM("[TS-IBVS-DISCRETE] Discrete-time parameters:");
        ROS_INFO_STREAM("[TS-IBVS-DISCRETE]   T_s_param=" << T_s_param_ << " s");
        ROS_INFO_STREAM("[TS-IBVS-DISCRETE]   use_timestamp_dt=" << (use_timestamp_dt_ ? "true" : "false"));
        ROS_INFO_STREAM("[TS-IBVS-DISCRETE]   dt_clamp=[" << dt_min_ << ", " << dt_max_ << "] s");
        ROS_INFO_STREAM("[TS-IBVS-DISCRETE] Publishing discrete model to:");
        ROS_INFO_STREAM("[TS-IBVS-DISCRETE]   /ts_ibvs/discrete_e   (error e(k), 8x1)");
        ROS_INFO_STREAM("[TS-IBVS-DISCRETE]   /ts_ibvs/discrete_L   (L(k), 8x6 row-major)");
        ROS_INFO_STREAM("[TS-IBVS-DISCRETE]   /ts_ibvs/discrete_B   (B(k)=T_s*L(k), 8x6 row-major)");
        ROS_INFO_STREAM("[TS-IBVS-DISCRETE]   /ts_ibvs/dt           (sampling period)");
        ROS_INFO_STREAM("[TS-IBVS-DISCRETE]   /ts_ibvs/e_pred       (predicted e(k+1), 8x1)");
        ROS_INFO_STREAM("==========================================================");
    }

private:
    // =========================================================================
    // ROS MEMBERS
    // =========================================================================
    ros::NodeHandle nh_;
    image_transport::ImageTransport it_;
    image_transport::Subscriber image_sub_;
    image_transport::Publisher viz_pub_;
    ros::Publisher twist_pub_;
    ros::Publisher error_pub_;
    ros::Publisher ts_pub_;
    
    // Discrete-time debug publishers (Part C)
    ros::Publisher discrete_e_pub_;
    ros::Publisher discrete_L_pub_;
    ros::Publisher discrete_B_pub_;
    ros::Publisher discrete_dt_pub_;
    ros::Publisher discrete_e_pred_pub_;
    ros::Publisher discrete_s_pub_;
    ros::Publisher discrete_s_star_pub_;
    
    std::string image_topic_;
    std::string servo_topic_;
    std::string command_frame_;
    
    // =========================================================================
    // VISUALIZATION
    // =========================================================================
    cv::Point2f desired_pixels_[4];
    std::vector<std::vector<cv::Point2f>> trajectories_;
    static const int MAX_TRAJECTORY_LENGTH = 200;

    // =========================================================================
    // VISP CAMERA PARAMETERS
    // =========================================================================
    vpCameraParameters cam_;
    double px_, py_, u0_, v0_;
    double max_linear_vel_;
    double max_angular_vel_;
    
    // =========================================================================
    // VISP SERVO OBJECTS
    // =========================================================================
    vpServo task_;           // Main task (for error computation)
    vpServo task_far_;       // TS vertex task at Z_max
    vpServo task_close_;     // TS vertex task at Z_min
    vpPoint point_[4];
    vpFeaturePoint p_[4];
    vpFeaturePoint pd_[4];
    vpFeaturePoint p_far_[4];
    vpFeaturePoint pd_far_[4];
    vpFeaturePoint p_close_[4];
    vpFeaturePoint pd_close_[4];
    vpHomogeneousMatrix cdMo_;
    
    // =========================================================================
    // TARGET PARAMETERS
    // =========================================================================
    double cube_size_;
    double desired_Z_;
    double error_threshold_;
    bool converged_;
    int convergence_count_;
    static const int CONVERGENCE_FRAMES = 1;

    // =========================================================================
    // TS FUZZY PARAMETERS
    // =========================================================================
    double Z_min_;
    double Z_max_;
    double lambda_1_;
    double lambda_2_;
    double current_h_far_, current_h_close_;
    double current_lambda_;
    
    // =========================================================================
    // DEPTH STRESS TEST PARAMETERS
    // =========================================================================
    double depth_scale_;
    double depth_bias_;

    // =========================================================================
    // HSV THRESHOLD PARAMS
    // =========================================================================
    int h_low1_, h_high1_;
    int h_low2_, h_high2_;
    int s_min_, v_min_;
    double min_area_;

    // =========================================================================
    // TARGET TRACKING STATE
    // =========================================================================
    int target_lost_count_;
    int max_lost_frames_;
    double edge_margin_;
    bool first_detection_;
    std::vector<cv::Point2f> prev_corners_;
    
    // Current normalized coordinates (used for both TS and discrete model)
    double current_x_[4];
    double current_y_[4];

    // =========================================================================
    // DISCRETE-TIME MODEL MEMBERS (Part A)
    // =========================================================================
    double T_s_param_;              ///< Sampling period from ROS param
    bool use_timestamp_dt_;         ///< Use timestamp-based dt computation
    double dt_min_;                 ///< Minimum allowed dt
    double dt_max_;                 ///< Maximum allowed dt
    ros::Time last_stamp_;          ///< Last image timestamp
    bool discrete_model_initialized_; ///< Flag for first frame
    
    DiscreteIBVSModel discrete_model_; ///< Current discrete-time model
    Eigen::VectorXd s_star_eigen_;    ///< Desired features (constant, stored once)

    // =========================================================================
    // INITIALIZATION
    // =========================================================================
    
    void initPointsAndServo()
    {
        // Define 3D points in object frame
        double half_size = cube_size_ / 2.0;
        
        point_[0].setWorldCoordinates(-half_size, -half_size, 0);
        point_[1].setWorldCoordinates( half_size, -half_size, 0);
        point_[2].setWorldCoordinates( half_size,  half_size, 0);
        point_[3].setWorldCoordinates(-half_size,  half_size, 0);
        
        // Desired camera pose: at desired_Z looking at object
        cdMo_.buildFrom(0, 0, desired_Z_, 0, 0, 0);
        
        // =====================================================================
        // Setup THREE servo tasks (same as continuous TS node)
        // =====================================================================
        
        task_.setServo(vpServo::EYEINHAND_CAMERA);
        task_.setInteractionMatrixType(vpServo::DESIRED);
        task_.setLambda(0.5);
        
        task_far_.setServo(vpServo::EYEINHAND_CAMERA);
        task_far_.setInteractionMatrixType(vpServo::DESIRED);
        task_far_.setLambda(lambda_2_);
        
        task_close_.setServo(vpServo::EYEINHAND_CAMERA);
        task_close_.setInteractionMatrixType(vpServo::DESIRED);
        task_close_.setLambda(lambda_1_);
        
        // =====================================================================
        // PART A, STEP 3: Initialize s* (desired feature vector) with Eigen
        // =====================================================================
        s_star_eigen_ = Eigen::VectorXd::Zero(8);
        
        ROS_INFO("[TS-IBVS-DISCRETE] Initializing servo tasks and s*:");
        
        for (unsigned int i = 0; i < 4; i++) {
            // Track point at desired pose to get (x*, y*)
            point_[i].track(cdMo_);
            double x_star = point_[i].get_x();
            double y_star = point_[i].get_y();
            
            // Store in Eigen vector for discrete model (STEP 3)
            // s* = [x1*, y1*, x2*, y2*, x3*, y3*, x4*, y4*]^T
            s_star_eigen_(2*i)     = x_star;
            s_star_eigen_(2*i + 1) = y_star;
            
            // === Main task (Z = desired_Z) ===
            vpFeatureBuilder::create(pd_[i], point_[i]);
            pd_[i].set_Z(desired_Z_);
            vpFeatureBuilder::create(p_[i], point_[i]);
            task_.addFeature(p_[i], pd_[i]);
            
            // === FAR task (Z = Z_max) ===
            pd_far_[i].buildFrom(x_star, y_star, Z_max_);
            p_far_[i].buildFrom(x_star, y_star, Z_max_);
            task_far_.addFeature(p_far_[i], pd_far_[i]);
            
            // === CLOSE task (Z = Z_min) ===
            pd_close_[i].buildFrom(x_star, y_star, Z_min_);
            p_close_[i].buildFrom(x_star, y_star, Z_min_);
            task_close_.addFeature(p_close_[i], pd_close_[i]);
            
            ROS_INFO("  Point %d: x*=%.6f y*=%.6f | Z_far=%.2f Z_close=%.2f", 
                     i, x_star, y_star, Z_max_, Z_min_);
        }
        
        // Store s* in discrete model (constant throughout operation)
        discrete_model_.s_star = s_star_eigen_;
        
        ROS_INFO("[TS-IBVS-DISCRETE] s* (desired features) initialized:");
        ROS_INFO("  s* = [%.6f, %.6f, %.6f, %.6f, %.6f, %.6f, %.6f, %.6f]^T",
                 s_star_eigen_(0), s_star_eigen_(1), s_star_eigen_(2), s_star_eigen_(3),
                 s_star_eigen_(4), s_star_eigen_(5), s_star_eigen_(6), s_star_eigen_(7));
    }

    // =========================================================================
    // DISCRETE-TIME MODEL BUILDER (Part A - Core Implementation)
    // =========================================================================
    
    /**
     * @brief Build the discrete-time IBVS model at current time step k
     * 
     * This function implements ALL discretization steps explicitly:
     *   Step 1: Compute T_s (sampling period)
     *   Step 2: Build s(k) from current_x_, current_y_
     *   Step 3: s* already stored (constant)
     *   Step 4: Compute e(k) = s(k) - s*
     *   Step 5: Build interaction matrix L(k)
     *   Step 6-7: Documented (forward Euler approximation)
     *   Step 8: Compute A=I₈, B(k)=T_s·L(k)
     * 
     * @param current_x Array of current normalized x-coordinates (4 points)
     * @param current_y Array of current normalized y-coordinates (4 points)
     * @param Z_used    Depth value used for interaction matrix
     * @param dt        Sampling period computed from timestamps
     * @return Updated DiscreteIBVSModel structure
     */
    void buildDiscreteIBVSModel(const double current_x[4], 
                                const double current_y[4],
                                double Z_used,
                                double dt)
    {
        // =====================================================================
        // STEP 1: Define sampling period T_s
        // =====================================================================
        // T_s = dt (computed from image timestamps, or param fallback)
        // In discrete-time: t_k = k · T_s
        
        // Validate dt (Part E - Guardrails)
        if (dt <= 0.0) {
            ROS_WARN_THROTTLE(1.0, "[DISCRETE] Invalid dt=%.6f, using param T_s=%.6f", dt, T_s_param_);
            dt = T_s_param_;
        }
        
        discrete_model_.T_s = dt;
        
        // =====================================================================
        // STEP 2: Extract/define the feature vector s(k) ∈ ℝ^8
        // =====================================================================
        // For 4 points in normalized image coordinates:
        //   s(k) = [x1, y1, x2, y2, x3, y3, x4, y4]^T
        //
        // These come from the pixel-to-meter conversion:
        //   x = (u - u0) / px
        //   y = (v - v0) / py
        
        Eigen::VectorXd s_k(8);
        for (int i = 0; i < 4; i++) {
            s_k(2*i)     = current_x[i];   // x_i
            s_k(2*i + 1) = current_y[i];   // y_i
        }
        discrete_model_.s_k = s_k;
        
        // =====================================================================
        // STEP 3: Desired feature vector s* is constant (already initialized)
        // =====================================================================
        // s* = [x1*, y1*, x2*, y2*, x3*, y3*, x4*, y4*]^T
        // Stored in discrete_model_.s_star during initPointsAndServo()
        
        // =====================================================================
        // STEP 4: Compute the error vector e(k) = s(k) - s*
        // =====================================================================
        // e(k) ∈ ℝ^8, where e_i = s_i - s_i*
        
        discrete_model_.e_k = s_k - discrete_model_.s_star;
        
        // =====================================================================
        // STEP 5: Build the interaction matrix L(k) ∈ ℝ^(8×6)
        // =====================================================================
        // For each point, the interaction matrix is 2×6:
        //
        //   L_point(x, y, Z) = [ -1/Z    0    x/Z     x·y   -(1+x²)    y  ]
        //                     [   0   -1/Z   y/Z   (1+y²)    -x·y    -x  ]
        //
        // Stack 4 points to get L(k) ∈ ℝ^(8×6):
        //   L(k) = [L_1; L_2; L_3; L_4]
        
        // Validate Z_used (Part E - Guardrails)
        const double Z_epsilon = 1e-3;
        if (Z_used <= 0.0) {
            ROS_WARN_THROTTLE(1.0, "[DISCRETE] Invalid Z_used=%.6f, clamping to %.6f", Z_used, Z_epsilon);
            Z_used = Z_epsilon;
        }
        
        discrete_model_.Z_used = Z_used;
        
        Eigen::MatrixXd L_k(8, 6);
        
        for (int i = 0; i < 4; i++) {
            double x = current_x[i];
            double y = current_y[i];
            double Z = Z_used;
            
            // Precompute terms
            double inv_Z = 1.0 / Z;
            double x_over_Z = x * inv_Z;
            double y_over_Z = y * inv_Z;
            double xy = x * y;
            double x_sq = x * x;
            double y_sq = y * y;
            
            // Row 2*i: dx/dt equation
            // L_x = [-1/Z,  0,   x/Z,    x·y,  -(1+x²),   y]
            L_k(2*i, 0) = -inv_Z;
            L_k(2*i, 1) = 0.0;
            L_k(2*i, 2) = x_over_Z;
            L_k(2*i, 3) = xy;
            L_k(2*i, 4) = -(1.0 + x_sq);
            L_k(2*i, 5) = y;
            
            // Row 2*i+1: dy/dt equation
            // L_y = [0,  -1/Z,  y/Z,  (1+y²),  -x·y,  -x]
            L_k(2*i + 1, 0) = 0.0;
            L_k(2*i + 1, 1) = -inv_Z;
            L_k(2*i + 1, 2) = y_over_Z;
            L_k(2*i + 1, 3) = 1.0 + y_sq;
            L_k(2*i + 1, 4) = -xy;
            L_k(2*i + 1, 5) = -x;
        }
        
        discrete_model_.L_k = L_k;
        
        // =====================================================================
        // STEP 6 & 7: Forward Euler Finite Difference Approximation
        // =====================================================================
        // Starting from continuous integral form:
        //   s(k+1) = s(k) + ∫_{t_k}^{t_{k+1}} L(q(t)) · v(t) dt
        //
        // With zero-order hold assumption (v(t) = v(k) for t ∈ [t_k, t_{k+1})):
        //   s(k+1) = s(k) + ∫_{t_k}^{t_{k+1}} L(q(t)) dt · v(k)
        //
        // With piecewise-constant Jacobian approximation (L(q(t)) ≈ L(q(t_k))):
        //   s(k+1) = s(k) + T_s · L(k) · v(k)
        //
        // Converting to error update (s* is constant, so ṡ* = 0):
        //   e(k+1) = s(k+1) - s*
        //          = s(k) + T_s · L(k) · v(k) - s*
        //          = (s(k) - s*) + T_s · L(k) · v(k)
        //          = e(k) + T_s · L(k) · v(k)
        //
        // This is the forward Euler discretization of ė = L · v
        
        // =====================================================================
        // STEP 8: Output discrete-time state-space matrices
        // =====================================================================
        // State-space form:
        //   x(k+1) = A · x(k) + B(k) · u(k)
        //
        // where:
        //   x(k) = e(k) ∈ ℝ^8 (state = error)
        //   u(k) = v_c(k) ∈ ℝ^6 (input = camera velocity)
        //   A = I₈ (identity matrix)
        //   B(k) = T_s · L(k) ∈ ℝ^(8×6)
        //
        // Note: A is identity because e(k+1) = e(k) + B(k)·u(k)
        //       This is an autonomous system without explicit state dynamics
        
        // A = I₈ (already initialized in constructor, but explicit for clarity)
        discrete_model_.A = Eigen::MatrixXd::Identity(8, 8);
        
        // B(k) = T_s · L(k)
        discrete_model_.B_k = dt * L_k;
        
        // Mark model as valid
        discrete_model_.valid = true;
        
        // Log model computation (throttled)
        ROS_DEBUG_THROTTLE(1.0, "[DISCRETE] Model built: T_s=%.6f, Z=%.4f, ||e||=%.6f",
                           dt, Z_used, discrete_model_.e_k.norm());
    }
    
    // =========================================================================
    // STEP 9: Predict Next Error (Part A)
    // =========================================================================
    
    /**
     * @brief Predict next error using discrete-time model
     * 
     * Given current e(k), B(k), and velocity command v(k), compute:
     *   e_pred = e(k) + B(k) · v(k)
     *          = e(k) + T_s · L(k) · v(k)
     * 
     * This is the one-step-ahead prediction for MPC/validation.
     * 
     * @param e Current error vector e(k) ∈ ℝ^8
     * @param B Current input matrix B(k) = T_s·L(k) ∈ ℝ^(8×6)
     * @param v Current velocity command v(k) ∈ ℝ^6
     * @return Predicted error e(k+1) ∈ ℝ^8
     */
    Eigen::VectorXd predictNextError(const Eigen::VectorXd& e,
                                     const Eigen::MatrixXd& B,
                                     const Eigen::VectorXd& v)
    {
        // Validate dimensions (Part E - Guardrails)
        assert(e.size() == 8 && "Error vector must be 8x1");
        assert(B.rows() == 8 && B.cols() == 6 && "B matrix must be 8x6");
        assert(v.size() == 6 && "Velocity vector must be 6x1");
        
        // e(k+1) = e(k) + B(k) · v(k)
        //        = A · e(k) + B(k) · v(k)  [since A = I]
        return e + B * v;
    }

    // =========================================================================
    // DISCRETE MODEL DEBUG PUBLISHERS (Part C)
    // =========================================================================
    
    /**
     * @brief Publish all discrete-time model components for validation
     * 
     * Publishers:
     *   /ts_ibvs/discrete_e   (8x1 error vector)
     *   /ts_ibvs/discrete_L   (8x6 interaction matrix, row-major)
     *   /ts_ibvs/discrete_B   (8x6 input matrix, row-major)
     *   /ts_ibvs/dt           (1x1 sampling period)
     *   /ts_ibvs/e_pred       (8x1 predicted error, if command available)
     */
    void publishDiscreteModel(const Eigen::VectorXd* v_cmd = nullptr)
    {
        if (!discrete_model_.valid) return;
        
        // 1) Publish e(k) - error vector (8x1)
        {
            std_msgs::Float64MultiArray msg;
            msg.data.resize(8);
            for (int i = 0; i < 8; i++) {
                msg.data[i] = discrete_model_.e_k(i);
            }
            discrete_e_pub_.publish(msg);
        }
        
        // 2) Publish L(k) - interaction matrix (8x6, row-major)
        {
            std_msgs::Float64MultiArray msg;
            msg.data.resize(48);  // 8 rows × 6 cols
            int idx = 0;
            for (int row = 0; row < 8; row++) {
                for (int col = 0; col < 6; col++) {
                    msg.data[idx++] = discrete_model_.L_k(row, col);
                }
            }
            discrete_L_pub_.publish(msg);
        }
        
        // 3) Publish B(k) = T_s · L(k) - input matrix (8x6, row-major)
        {
            std_msgs::Float64MultiArray msg;
            msg.data.resize(48);  // 8 rows × 6 cols
            int idx = 0;
            for (int row = 0; row < 8; row++) {
                for (int col = 0; col < 6; col++) {
                    msg.data[idx++] = discrete_model_.B_k(row, col);
                }
            }
            discrete_B_pub_.publish(msg);
        }
        
        // 4) Publish dt (sampling period)
        {
            std_msgs::Float64MultiArray msg;
            msg.data.resize(1);
            msg.data[0] = discrete_model_.T_s;
            discrete_dt_pub_.publish(msg);
        }
        
        // 5) Publish s(k) - current feature vector (8x1)
        {
            std_msgs::Float64MultiArray msg;
            msg.data.resize(8);
            for (int i = 0; i < 8; i++) {
                msg.data[i] = discrete_model_.s_k(i);
            }
            discrete_s_pub_.publish(msg);
        }
        
        // 6) Publish s* - desired feature vector (8x1)
        {
            std_msgs::Float64MultiArray msg;
            msg.data.resize(8);
            for (int i = 0; i < 8; i++) {
                msg.data[i] = discrete_model_.s_star(i);
            }
            discrete_s_star_pub_.publish(msg);
        }
        
        // 7) Publish e_pred if velocity command is provided
        if (v_cmd != nullptr && v_cmd->size() == 6) {
            Eigen::VectorXd e_pred = predictNextError(discrete_model_.e_k,
                                                      discrete_model_.B_k,
                                                      *v_cmd);
            std_msgs::Float64MultiArray msg;
            msg.data.resize(8);
            for (int i = 0; i < 8; i++) {
                msg.data[i] = e_pred(i);
            }
            discrete_e_pred_pub_.publish(msg);
        }
    }

    // =========================================================================
    // TS MEMBERSHIP COMPUTATION (Same as continuous node)
    // =========================================================================
    
    void computeTSMembershipsAlpha(double Z_used, double& h_far, double& h_close)
    {
        double Z_clamped = std::max(Z_min_, std::min(Z_max_, Z_used));
        double alpha = 1.0 / Z_clamped;
        double alpha_min = 1.0 / Z_max_;
        double alpha_max = 1.0 / Z_min_;
        double alpha_range = alpha_max - alpha_min;
        if (alpha_range < 1e-9) alpha_range = 1e-9;
        
        h_close = (alpha - alpha_min) / alpha_range;
        h_close = std::max(0.0, std::min(1.0, h_close));
        h_far = 1.0 - h_close;
    }

    // =========================================================================
    // UTILITY FUNCTIONS
    // =========================================================================
    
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
            ROS_WARN_THROTTLE(2.0, "[TS-IBVS-DISCRETE] vpPose failed: %s", e.what());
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
            ROS_WARN("[TS-IBVS-DISCRETE] Large corner motion, resetting tracking");
            first_detection_ = true;
            return current;
        }
        
        return best_match;
    }

    // =========================================================================
    // MAIN IMAGE CALLBACK
    // =========================================================================
    
    void imageCb(const sensor_msgs::ImageConstPtr &msg)
    {
        // =====================================================================
        // STEP 1 (Part A): Compute sampling period dt from timestamps
        // =====================================================================
        double dt = T_s_param_;  // Default fallback
        
        if (use_timestamp_dt_ && last_stamp_.toSec() > 0.0) {
            dt = (msg->header.stamp - last_stamp_).toSec();
            
            // Clamp dt to safe range (Part E - Guardrails)
            if (dt < dt_min_) {
                ROS_DEBUG_THROTTLE(1.0, "[DISCRETE] dt=%.6f too small, clamping to %.6f", dt, dt_min_);
                dt = dt_min_;
            } else if (dt > dt_max_) {
                ROS_DEBUG_THROTTLE(1.0, "[DISCRETE] dt=%.6f too large, clamping to %.6f", dt, dt_max_);
                dt = dt_max_;
            }
        }
        last_stamp_ = msg->header.stamp;
        
        // =====================================================================
        // IMAGE PROCESSING (Same as continuous node)
        // =====================================================================
        
        cv::Mat bgr;
        try {
            bgr = cv_bridge::toCvShare(msg, "bgr8")->image.clone();
        } catch (const cv_bridge::Exception &e) {
            ROS_ERROR_THROTTLE(1.0, "[TS-IBVS-DISCRETE] cv_bridge error: %s", e.what());
            handleTargetLost();
            return;
        }

        if (bgr.empty()) {
            ROS_WARN_THROTTLE(1.0, "[TS-IBVS-DISCRETE] Empty image.");
            handleTargetLost();
            return;
        }

        cv::Mat hsv;
        cv::cvtColor(bgr, hsv, cv::COLOR_BGR2HSV);

        cv::Mat mask1, mask2, mask;
        cv::inRange(hsv, cv::Scalar(h_low1_, s_min_, v_min_),
                    cv::Scalar(h_high1_, 255, 255), mask1);
        cv::inRange(hsv, cv::Scalar(h_low2_, s_min_, v_min_),
                    cv::Scalar(h_high2_, 255, 255), mask2);
        mask = mask1 | mask2;

        cv::Mat kernel = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(5, 5));
        cv::morphologyEx(mask, mask, cv::MORPH_CLOSE, kernel);
        cv::morphologyEx(mask, mask, cv::MORPH_OPEN, kernel);

        std::vector<std::vector<cv::Point>> contours;
        cv::findContours(mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

        if (contours.empty()) {
            ROS_WARN_THROTTLE(1.0, "[TS-IBVS-DISCRETE] No red region detected.");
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
            ROS_WARN_THROTTLE(1.0, "[TS-IBVS-DISCRETE] Detected region too small (area=%.1f).", bestArea);
            handleTargetLost();
            return;
        }

        target_lost_count_ = 0;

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
        
        // =====================================================================
        // POSE ESTIMATION AND FEATURE EXTRACTION
        // =====================================================================
        
        vpHomogeneousMatrix cMo;
        bool pose_valid = computePoseFromCorners(corners, cMo);
        
        double Z_est;
        
        if (pose_valid) {
            for (unsigned int i = 0; i < 4; i++) {
                point_[i].track(cMo);
                current_x_[i] = point_[i].get_x();
                current_y_[i] = point_[i].get_y();
            }
            Z_est = cMo[2][3];
        } else {
            Z_est = estimateDepthFromArea(bestArea);
            for (unsigned int i = 0; i < 4; i++) {
                double x, y;
                vpPixelMeterConversion::convertPoint(cam_, corners[i].x, corners[i].y, x, y);
                current_x_[i] = x;
                current_y_[i] = y;
            }
            ROS_WARN_THROTTLE(2.0, "[TS-IBVS-DISCRETE] Pose estimation failed, using area-based Z");
        }
        
        // Apply depth stress test
        double Z_used = depth_scale_ * Z_est + depth_bias_;
        Z_used = std::max(Z_min_, std::min(Z_max_, Z_used));
        
        // =====================================================================
        // PART B: Build discrete-time IBVS model (INTEGRATION POINT)
        // =====================================================================
        // This computes: s(k), e(k), L(k), A, B(k)
        
        buildDiscreteIBVSModel(current_x_, current_y_, Z_used, dt);
        
        // =====================================================================
        // TS/PDC CONTROL (Same as continuous node)
        // =====================================================================
        
        // Set features for ViSP error computation
        for (unsigned int i = 0; i < 4; i++) {
            p_[i].set_x(current_x_[i]);
            p_[i].set_y(current_y_[i]);
            p_[i].set_Z(Z_used);
        }
        
        task_.setLambda(0.0);
        task_.computeControlLaw();
        vpColVector error = task_.getError();
        
        // Compute TS memberships
        double h_far, h_close;
        computeTSMembershipsAlpha(Z_used, h_far, h_close);
        current_h_far_ = h_far;
        current_h_close_ = h_close;
        
        // FAR vertex control (Z = Z_max) - hardcoded F_far matrix
        vpMatrix F_far(6, 8);
        F_far[0][0] = -0.2500; F_far[0][1] = +64.2500; F_far[0][2] = -0.2500; F_far[0][3] = -64.2500;
        F_far[0][4] = -0.2500; F_far[0][5] = +64.2500; F_far[0][6] = -0.2500; F_far[0][7] = -64.2500;
        F_far[1][0] = +64.2500; F_far[1][1] = -0.2500; F_far[1][2] = -64.2500; F_far[1][3] = -0.2500;
        F_far[1][4] = +64.2500; F_far[1][5] = -0.2500; F_far[1][6] = -64.2500; F_far[1][7] = -0.2500;
        F_far[2][0] = -2.0000; F_far[2][1] = -2.0000; F_far[2][2] = +2.0000; F_far[2][3] = -2.0000;
        F_far[2][4] = +2.0000; F_far[2][5] = +2.0000; F_far[2][6] = -2.0000; F_far[2][7] = +2.0000;
        F_far[3][0] = +64.0000; F_far[3][1] = +0.0000; F_far[3][2] = -64.0000; F_far[3][3] = +0.0000;
        F_far[3][4] = +64.0000; F_far[3][5] = -0.0000; F_far[3][6] = -64.0000; F_far[3][7] = -0.0000;
        F_far[4][0] = +0.0000; F_far[4][1] = -64.0000; F_far[4][2] = -0.0000; F_far[4][3] = +64.0000;
        F_far[4][4] = +0.0000; F_far[4][5] = -64.0000; F_far[4][6] = -0.0000; F_far[4][7] = +64.0000;
        F_far[5][0] = -2.0000; F_far[5][1] = +2.0000; F_far[5][2] = -2.0000; F_far[5][3] = -2.0000;
        F_far[5][4] = +2.0000; F_far[5][5] = -2.0000; F_far[5][6] = +2.0000; F_far[5][7] = +2.0000;
        
        vpColVector v_far = -lambda_2_ * F_far * error;
        
        // CLOSE vertex control (Z = Z_min) - hardcoded F_close matrix
        vpMatrix F_close(6, 8);
        F_close[0][0] = -0.1250; F_close[0][1] = +32.1250; F_close[0][2] = -0.1250; F_close[0][3] = -32.1250;
        F_close[0][4] = -0.1250; F_close[0][5] = +32.1250; F_close[0][6] = -0.1250; F_close[0][7] = -32.1250;
        F_close[1][0] = +32.1250; F_close[1][1] = -0.1250; F_close[1][2] = -32.1250; F_close[1][3] = -0.1250;
        F_close[1][4] = +32.1250; F_close[1][5] = -0.1250; F_close[1][6] = -32.1250; F_close[1][7] = -0.1250;
        F_close[2][0] = -1.0000; F_close[2][1] = -1.0000; F_close[2][2] = +1.0000; F_close[2][3] = -1.0000;
        F_close[2][4] = +1.0000; F_close[2][5] = +1.0000; F_close[2][6] = -1.0000; F_close[2][7] = +1.0000;
        F_close[3][0] = +64.0000; F_close[3][1] = +0.0000; F_close[3][2] = -64.0000; F_close[3][3] = -0.0000;
        F_close[3][4] = +64.0000; F_close[3][5] = +0.0000; F_close[3][6] = -64.0000; F_close[3][7] = -0.0000;
        F_close[4][0] = +0.0000; F_close[4][1] = -64.0000; F_close[4][2] = -0.0000; F_close[4][3] = +64.0000;
        F_close[4][4] = -0.0000; F_close[4][5] = -64.0000; F_close[4][6] = -0.0000; F_close[4][7] = +64.0000;
        F_close[5][0] = -2.0000; F_close[5][1] = +2.0000; F_close[5][2] = -2.0000; F_close[5][3] = -2.0000;
        F_close[5][4] = +2.0000; F_close[5][5] = -2.0000; F_close[5][6] = +2.0000; F_close[5][7] = +2.0000;
        
        vpColVector v_close = -lambda_1_ * F_close * error;
        
        // TS/PDC blending
        vpColVector v = h_far * v_far + h_close * v_close;
        
        double lambda_eff = h_close * lambda_1_ + h_far * lambda_2_;
        current_lambda_ = lambda_eff;
        
        double error_norm = std::sqrt(error.sumSquare());
        
        // =====================================================================
        // CONVERGENCE CHECK
        // =====================================================================
        
        if (converged_) {
            if (error_norm < error_threshold_ * 3.0) {
                publishZeroTwist();
                
                // Still publish discrete model when converged (for monitoring)
                Eigen::VectorXd v_zero = Eigen::VectorXd::Zero(6);
                publishDiscreteModel(&v_zero);
                
                ROS_INFO_THROTTLE(2.0, "[TS-IBVS-DISCRETE] Holding position (converged). err=%.6f", error_norm);
                publishTSWeights(Z_used, lambda_eff, error_norm);
                publishVisualization(bgr, corners, Z_used, error_norm);
                return;
            } else {
                ROS_WARN("[TS-IBVS-DISCRETE] Lost convergence! Error=%.6f > %.6f", error_norm, error_threshold_ * 3.0);
                converged_ = false;
                convergence_count_ = 0;
            }
        } else {
            if (error_norm < error_threshold_) {
                convergence_count_++;
                if (convergence_count_ >= CONVERGENCE_FRAMES) {
                    ROS_INFO("[TS-IBVS-DISCRETE] *** CONVERGED! Error=%.6f < threshold=%.6f ***", 
                             error_norm, error_threshold_);
                    converged_ = true;
                    publishZeroTwist();
                    
                    Eigen::VectorXd v_zero = Eigen::VectorXd::Zero(6);
                    publishDiscreteModel(&v_zero);
                    
                    publishTSWeights(Z_used, lambda_eff, error_norm);
                    publishVisualization(bgr, corners, Z_used, error_norm);
                    return;
                }
            } else {
                convergence_count_ = 0;
            }
        }
        
        // =====================================================================
        // EDGE PROXIMITY AND VELOCITY SATURATION
        // =====================================================================
        
        cv::Moments m = cv::moments(contours[best]);
        double centroid_u = m.m10 / m.m00;
        double centroid_v = m.m01 / m.m00;
        double edge_factor = computeEdgeFactor(centroid_u, centroid_v, bgr.cols, bgr.rows);
        
        v *= edge_factor;
        
        double vx = clamp(v[0], max_linear_vel_);
        double vy = clamp(v[1], max_linear_vel_);
        double vz = clamp(v[2], max_linear_vel_);
        double wx = clamp(v[3], max_angular_vel_);
        double wy = clamp(v[4], max_angular_vel_);
        double wz = clamp(v[5], max_angular_vel_);

        // =====================================================================
        // PUBLISH VELOCITY COMMAND
        // =====================================================================
        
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

        // =====================================================================
        // PART C: PUBLISH DISCRETE MODEL DEBUG OUTPUT
        // =====================================================================
        // Create Eigen vector from actual (saturated) command for e_pred
        
        Eigen::VectorXd v_cmd(6);
        v_cmd << vx, vy, vz, wx, wy, wz;
        
        publishDiscreteModel(&v_cmd);

        // =====================================================================
        // PUBLISH OTHER TOPICS
        // =====================================================================
        
        publishError(error, vx, vy, vz, wx, wy, wz);
        publishTSWeights(Z_used, lambda_eff, error_norm);
        publishVisualization(bgr, corners, Z_used, error_norm);

        ROS_INFO_THROTTLE(0.5,
            "[TS-DISCRETE] Z=%.2f dt=%.4f λ_eff=%.3f (h_c=%.2f h_f=%.2f) ||e||=%.4f v=(%.3f,%.3f,%.3f)",
            Z_used, dt, lambda_eff, h_close, h_far, error_norm, vx, vy, vz);
    }

    // =========================================================================
    // PUBLISHING FUNCTIONS
    // =========================================================================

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
        ts_msg.data[0] = Z;
        ts_msg.data[1] = current_h_close_;
        ts_msg.data[2] = current_h_far_;
        ts_msg.data[3] = lambda_eff;
        ts_msg.data[4] = lambda_1_;
        ts_msg.data[5] = lambda_2_;
        ts_msg.data[6] = error_norm;
        ts_msg.data[7] = 1.0 / Z;
        ts_msg.data[8] = 1.0;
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
        
        // Status info
        std::string status = converged_ ? "TS-IBVS-DISCRETE CONVERGED" : "TS-IBVS-DISCRETE SERVOING";
        cv::Scalar status_color = converged_ ? cv::Scalar(0, 255, 0) : cv::Scalar(255, 165, 0);
        
        cv::putText(viz, status, cv::Point(10, 30),
                    cv::FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2);
        
        char info[128];
        snprintf(info, sizeof(info), "Z: %.3f m  Error: %.6f  dt: %.4f s", 
                 Z_est, error_norm, discrete_model_.T_s);
        cv::putText(viz, info, cv::Point(10, 55),
                    cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(255, 255, 255), 1);
        
        snprintf(info, sizeof(info), "lambda_eff: %.3f (h_close=%.2f, h_far=%.2f)", 
                 current_lambda_, current_h_close_, current_h_far_);
        cv::putText(viz, info, cv::Point(10, 75),
                    cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(0, 255, 255), 1);
        
        // Discrete model info
        snprintf(info, sizeof(info), "Discrete: ||e||=%.6f B(k)=Ts*L(k)", 
                 discrete_model_.e_k.norm());
        cv::putText(viz, info, cv::Point(10, 95),
                    cv::FONT_HERSHEY_SIMPLEX, 0.4, cv::Scalar(200, 200, 255), 1);
        
        // TS membership bar
        int bar_x = 10, bar_y = 110, bar_w = 200, bar_h = 15;
        cv::rectangle(viz, cv::Point(bar_x, bar_y), cv::Point(bar_x + bar_w, bar_y + bar_h),
                      cv::Scalar(50, 50, 50), -1);
        int h_close_width = static_cast<int>(current_h_close_ * bar_w);
        cv::rectangle(viz, cv::Point(bar_x, bar_y), cv::Point(bar_x + h_close_width, bar_y + bar_h),
                      cv::Scalar(0, 200, 0), -1);
        cv::rectangle(viz, cv::Point(bar_x + h_close_width, bar_y), cv::Point(bar_x + bar_w, bar_y + bar_h),
                      cv::Scalar(200, 100, 0), -1);
        cv::rectangle(viz, cv::Point(bar_x, bar_y), cv::Point(bar_x + bar_w, bar_y + bar_h),
                      cv::Scalar(255, 255, 255), 1);
        cv::putText(viz, "close", cv::Point(bar_x + 5, bar_y + 12),
                    cv::FONT_HERSHEY_SIMPLEX, 0.35, cv::Scalar(0, 0, 0), 1);
        cv::putText(viz, "far", cv::Point(bar_x + bar_w - 25, bar_y + 12),
                    cv::FONT_HERSHEY_SIMPLEX, 0.35, cv::Scalar(255, 255, 255), 1);
        
        // Legend
        cv::rectangle(viz, cv::Point(10, viz.rows - 65), cv::Point(210, viz.rows - 10),
                      cv::Scalar(40, 40, 40), -1);
        cv::putText(viz, "Green: Desired (s*)", cv::Point(15, viz.rows - 48),
                    cv::FONT_HERSHEY_SIMPLEX, 0.4, desired_color, 1);
        cv::putText(viz, "Red: Current (s)", cv::Point(15, viz.rows - 32),
                    cv::FONT_HERSHEY_SIMPLEX, 0.4, current_color, 1);
        cv::putText(viz, "Discrete: e(k+1)=e(k)+B(k)v(k)", cv::Point(15, viz.rows - 16),
                    cv::FONT_HERSHEY_SIMPLEX, 0.35, cv::Scalar(200, 200, 255), 1);
        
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

        ROS_WARN_THROTTLE(0.5, "[TS-IBVS-DISCRETE] Target lost, count=%d/%d",
                          target_lost_count_, max_lost_frames_);
    }
};

// =============================================================================
// MAIN
// =============================================================================

int main(int argc, char **argv)
{
    ros::init(argc, argv, "ur5e_ts_ibvs_discrete");
    ros::NodeHandle nh("~");

    UR5eTSIBVSDiscrete node(nh);

    ros::spin();
    return 0;
}
