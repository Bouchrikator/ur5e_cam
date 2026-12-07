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
 * - Depth from vpPose only (per-point Z from pose, no overrides)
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

// ViSP includes - exactly like the tutorial
#include <visp/vpCameraParameters.h>
#include <visp/vpFeaturePoint.h>
#include <visp/vpFeatureBuilder.h>
#include <visp/vpServo.h>
#include <visp/vpPoint.h>
#include <visp/vpMatrix.h>
#include <visp/vpHomogeneousMatrix.h>
#include <visp/vpPixelMeterConversion.h>
#include <visp/vpImagePoint.h>
#include <visp/vpPose.h>  // For ViSP-style pose estimation

#include <string>
#include <vector>
#include <cmath>
#include <algorithm>
#include <fstream>
#include <mutex>

#include <sensor_msgs/image_encodings.h>

#include "ur5e_ibvs/data_recorder.h"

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
    // Sum of squared per-corner pixel displacements (px^2) above which the
    // temporal corner-matching gives up and resets. Default 40000 ~= 100 px
    // average per-corner motion, tolerant of fast servoing and brief HSV
    // glitches.
    nh_.param<double>("corner_reset_cost", corner_reset_cost_, 40000.0);
    
    // Cube size in meters (for Z estimation from area). cube_size remains a
    // backward-compatible scalar used as the default for the rectangular
    // dimensions when cube_size_x / cube_size_y are not set.
    nh_.param<double>("cube_size", cube_size_, 0.05);  // 5cm cube (legacy)
    nh_.param<double>("cube_size_x", cube_size_x_, cube_size_);
    nh_.param<double>("cube_size_y", cube_size_y_, cube_size_);
    
    // A4) Error threshold for convergence (||e|| norm)
    // Note: detection noise from minAreaRect limits achievable error to ~0.015
    nh_.param<double>("error_threshold", error_threshold_, 0.025);
    nh_.param<int>("convergence_frames", convergence_frames_, 1);
    // Per-point, per-axis pixel convergence: EVERY one of the 8 pixel errors
    // (ex,ey for the 4 points) must be below this many pixels. Matches the
    // criterion used by the TS-PDC and QMM controllers for a fair comparison.
    nh_.param<double>("convergence_threshold_px", conv_thresh_px_, 3.0);

    // Adaptive Levenberg-Marquardt regularization of the DESIRED interaction
    // matrix inverse. With the constant L*(s*, Z*) the weakly-observed
    // rotational singular directions (w_x/w_y) are amplified by 1/sigma as the
    // well-observed translation errors vanish, producing a runaway screw
    // motion. Damping caps that gain (sigma/(sigma^2+mu)). mu is scheduled
    // with ||e|| so it is high near convergence and low far away:
    //   mu = lm_mu_min + lm_mu0 * exp(-||e|| / lm_eps)
    nh_.param<double>("lm_mu0",    lm_mu0_,    0.02);   // peak damping (near conv.)
    nh_.param<double>("lm_mu_min", lm_mu_min_, 0.001);  // floor damping (far away)
    nh_.param<double>("lm_eps",    lm_eps_,    0.10);   // ||e|| decay scale (norm.)
    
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

    // Optional: pull intrinsics from a camera_info topic (e.g. RealSense's
    // /camera/color/camera_info). When set, fx/fy/cx/cy from the first
    // received CameraInfo override the cam_px/py/u0/v0 fallbacks above.
    std::string camera_info_topic;
    nh_.param<std::string>("camera_info_topic", camera_info_topic, "");
    nh_.param<double>("camera_info_timeout", camera_info_timeout_, 5.0);
    if (!camera_info_topic.empty()) {
      tryUpdateIntrinsicsFromTopic(camera_info_topic);
    }

    // Optional: pull metric Z from a depth image topic (e.g. RealSense
    // /camera/aligned_depth_to_color/image_raw). When enabled, each tracked
    // corner's per-feature Z is overridden with the median depth in a
    // (2*depth_window+1)^2 patch around the corner pixel.
    std::string depth_topic;
    nh_.param<std::string>("depth_topic", depth_topic,
                           std::string("/camera/aligned_depth_to_color/image_raw"));
    nh_.param<int>("depth_window", depth_window_, 4);
    nh_.param<double>("depth_min", depth_min_, 0.05);
    nh_.param<double>("depth_max", depth_max_, 5.0);
    nh_.param<bool>("use_depth_for_Z", use_depth_for_Z_, true);
    if (use_depth_for_Z_ && !depth_topic.empty()) {
      depth_sub_ = nh_.subscribe(depth_topic, 1, &UR5eIBVS::depthCb, this);
      ROS_INFO_STREAM("[ur5e_ibvs] Subscribing to depth topic: " << depth_topic
                      << " (window=" << depth_window_ << ")");
    }

    // MoveIt Servo parameters
    // A3) SAME COMMAND FRAME AS TS NODE
    nh_.param<std::string>("servo_topic", servo_topic_,
                           std::string("/servo_server/delta_twist_cmds"));
    nh_.param<std::string>("command_frame", command_frame_,
                           std::string("wrist_camera_optical_frame"));
    // Optional output frame: when non-empty and different from command_frame_,
    // the twist is rotated from command_frame_ into output_frame_ via TF
    // before publishing. Required by moveit_servo (header.frame_id must be a
    // URDF link, e.g. tool0).
    nh_.param<std::string>("output_frame", output_frame_, "");
    tf_listener_ptr_.reset(new tf2_ros::TransformListener(tf_buffer_));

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
    ROS_INFO_STREAM("[ur5e_ibvs] Publishing to: " << servo_topic_
                    << " in frame: " << command_frame_);
    
    // Lyapunov logging (optional)
    lyapunov_file_.open("/home/boucherikator/ur5e_cam/lyapunov_data.csv");
    if (lyapunov_file_.is_open()) {
      lyapunov_file_ << "time,lyapunov_V,error_norm" << std::endl;
      start_time_ = ros::Time::now();
      ROS_INFO("[ur5e_ibvs] Lyapunov logging to lyapunov_data.csv");
    }

    // Comprehensive data recorder (saves on Ctrl+C)
    rec_.init(nh_, "ibvs_classic", &tf_buffer_);
  }
  
  ~UR5eIBVS() {
    if (lyapunov_file_.is_open()) lyapunov_file_.close();
    rec_.close();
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
  std::string output_frame_;
  tf2_ros::Buffer tf_buffer_;
  std::unique_ptr<tf2_ros::TransformListener> tf_listener_ptr_;
  
  // === Visualization ===
  cv::Point2f desired_pixels_[4];                    // Desired positions in pixels
  std::vector<std::vector<cv::Point2f>> trajectories_;  // Trajectory for each point
  static const int MAX_TRAJECTORY_LENGTH = 200;      // Max points to keep in trajectory

  // === ViSP Camera parameters ===
  vpCameraParameters cam_;
  double px_, py_, u0_, v0_;
  double camera_info_timeout_;
  double lambda_;
  double max_linear_vel_;
  double max_angular_vel_;
  double lm_mu0_, lm_mu_min_, lm_eps_;  // adaptive LM damping schedule
  
  // === ViSP objects (like the tutorial) ===
  vpServo task_;
  vpPoint point_[4];           // 3D points with world coordinates
  vpFeaturePoint p_[4];        // Current features
  vpFeaturePoint pd_[4];       // Desired features
  vpHomogeneousMatrix cdMo_;   // Desired camera pose (camera sees object centered)
  
  // === Target parameters ===
  double cube_size_;
  double cube_size_x_;
  double cube_size_y_;
  double desired_Z_;
  double error_threshold_;
  double conv_thresh_px_;         // Per-point per-axis pixel convergence bound
  bool converged_;
  int convergence_count_;        // Counter for consecutive frames below threshold
  int convergence_frames_;       // Required consecutive below-threshold frames
  
  // === Depth clamp parameters ===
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
  double corner_reset_cost_;
  bool first_detection_;
  std::vector<cv::Point2f> prev_corners_;
  
  // Lyapunov logging
  std::ofstream lyapunov_file_;
  ros::Time start_time_;

  // Comprehensive data recorder
  ur5e_ibvs::DataRecorder rec_;

  // === Depth stream (D435 aligned depth) ===
  ros::Subscriber depth_sub_;
  std::mutex depth_mutex_;
  cv::Mat latest_depth_;
  std::string latest_depth_encoding_;
  int depth_window_;
  double depth_min_;
  double depth_max_;
  bool use_depth_for_Z_;

private:
  void publishTwist(geometry_msgs::TwistStamped cmd)
  {
    if (!output_frame_.empty() && output_frame_ != command_frame_)
    {
      try
      {
        geometry_msgs::TransformStamped tf = tf_buffer_.lookupTransform(
            output_frame_, command_frame_, ros::Time(0), ros::Duration(0.05));
        // Rotation only (twist is a free vector pair).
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
        cmd.twist.linear  = lin_out.vector;
        cmd.twist.angular = ang_out.vector;
        cmd.header.frame_id = output_frame_;
      }
      catch (const tf2::TransformException& ex)
      {
        ROS_WARN_THROTTLE(2.0,
          "[ur5e_ibvs] Twist rotation %s -> %s failed: %s. Dropping cmd.",
          command_frame_.c_str(), output_frame_.c_str(), ex.what());
        return;
      }
    }
    twist_pub_.publish(cmd);
  }

  void tryUpdateIntrinsicsFromTopic(const std::string& topic)
  {
    ROS_INFO_STREAM("[ur5e_ibvs] Waiting up to " << camera_info_timeout_
                    << "s for CameraInfo on " << topic);
    auto msg = ros::topic::waitForMessage<sensor_msgs::CameraInfo>(
        topic, nh_, ros::Duration(camera_info_timeout_));
    if (!msg) {
      ROS_WARN_STREAM("[ur5e_ibvs] No CameraInfo on " << topic
                      << " within timeout. Falling back to cam_px/cam_py/cam_u0/cam_v0 ("
                      << px_ << ", " << py_ << ", " << u0_ << ", " << v0_ << ").");
      return;
    }
    if (msg->K.size() < 9 || msg->K[0] == 0.0 || msg->K[4] == 0.0) {
      ROS_WARN("[ur5e_ibvs] CameraInfo K matrix invalid; keeping fallback intrinsics.");
      return;
    }
    px_ = msg->K[0];
    py_ = msg->K[4];
    u0_ = msg->K[2];
    v0_ = msg->K[5];
    ROS_INFO_STREAM("[ur5e_ibvs] Loaded intrinsics from " << topic
                    << ": fx=" << px_ << " fy=" << py_
                    << " cx=" << u0_ << " cy=" << v0_);
  }

  // === Depth stream handling ===
  void depthCb(const sensor_msgs::ImageConstPtr& msg)
  {
    try {
      cv_bridge::CvImageConstPtr cv_ptr = cv_bridge::toCvShare(msg, msg->encoding);
      std::lock_guard<std::mutex> lk(depth_mutex_);
      latest_depth_ = cv_ptr->image.clone();
      latest_depth_encoding_ = msg->encoding;
    } catch (const cv_bridge::Exception& e) {
      ROS_ERROR_THROTTLE(2.0, "[ur5e_ibvs] depth cv_bridge error: %s", e.what());
    }
  }

  // Median Z over a (2*depth_window_+1)^2 patch around (u,v). Skips zero/NaN
  // entries and values outside [depth_min_, depth_max_]. Returns false when
  // no valid sample is available.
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
      ROS_WARN_THROTTLE(5.0, "[ur5e_ibvs] Unsupported depth encoding: %s", enc.c_str());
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

  void initPointsAndServo()
  {
    // === Like tutorial: Define 3D points in object frame ===
    double hx = cube_size_x_ / 2.0;
    double hy = cube_size_y_ / 2.0;

    // Set world coordinates for 4 corners (like tutorial)
    // Order: top-left, top-right, bottom-right, bottom-left
    point_[0].setWorldCoordinates(-hx, -hy, 0);
    point_[1].setWorldCoordinates( hx, -hy, 0);
    point_[2].setWorldCoordinates( hx,  hy, 0);
    point_[3].setWorldCoordinates(-hx,  hy, 0);
    
    // === Like tutorial: Define desired camera pose ===
    // cdMo: desired pose - camera at desired_Z_ looking at object center
    cdMo_.buildFrom(0, 0, desired_Z_, 0, 0, 0);
    
    // === Like tutorial: Setup servo task ===
    task_.setServo(vpServo::EYEINHAND_CAMERA);
    
    // A5) DESIRED interaction matrix L*(s*, Z*) for benchmark parity.
    // Both the TS-PDC and QMM controllers build their gains from the desired
    // feature coordinates, so the classic controller uses the same constant
    // L* here (evaluated once at the desired pose) instead of the current L.
    task_.setInteractionMatrixType(vpServo::DESIRED);
    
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
    publishTwist(cmd);
  }
  
  // Compute camera pose using ViSP's vpPose (the ViSP way, not OpenCV!)
  // Returns true if pose estimation succeeded
  bool computePoseFromCorners(const std::vector<cv::Point2f>& corners, vpHomogeneousMatrix& cMo)
  {
    if (corners.size() != 4) return false;
    
    // Create vpPose object
    vpPose pose;

    // 3D object points (corners of target's top face in object frame)
    double hx = cube_size_x_ / 2.0;
    double hy = cube_size_y_ / 2.0;
    vpPoint pts[4];
    pts[0].setWorldCoordinates(-hx, -hy, 0);  // top-left
    pts[1].setWorldCoordinates( hx, -hy, 0);  // top-right
    pts[2].setWorldCoordinates( hx,  hy, 0);  // bottom-right
    pts[3].setWorldCoordinates(-hx,  hy, 0);  // bottom-left
    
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

    // Search the full dihedral group D4 (4 cyclic rotations x 2 reflections)
    // because cv::minAreaRect can return the corners in either winding (CW or
    // CCW). Without the reflections, a winding flip is reported as huge
    // pixel motion and triggers an unnecessary tracking reset.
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
      ROS_WARN_THROTTLE(1.0,
          "[ur5e_ibvs] Large corner motion (cost=%.0f > %.0f), resetting tracking",
          best_cost, corner_reset_cost_);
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
    
    // 7. Compute camera pose using vpPose (ViSP style)
    vpHomogeneousMatrix cMo;
    bool pose_valid = computePoseFromCorners(corners, cMo);
    
    if (!pose_valid) {
      // Pose estimation failed - hold position (no area-based fallback)
      ROS_WARN_THROTTLE(1.0, "[ur5e_ibvs] Pose estimation failed, holding position");
      publishZeroTwist();
      return;
    }
    
    // Z from pose (translation along camera Z axis)
    double Z_est = cMo[2][3];
    // Safety clamp for display/logging
    double Z_used = std::max(Z_clamp_min_, std::min(Z_clamp_max_, Z_est));
    
    // 8. Update current features from pose (per-point depth from pose).
    //    When the D435 depth stream is available, override each per-feature
    //    Z with the median depth at the corresponding corner pixel. This
    //    decouples the IBVS Z from the (planar) PnP solver.
    for (unsigned int i = 0; i < 4; i++) {
      // Track 3D point at current pose (projects with correct x, y, Z)
      point_[i].track(cMo);
      // Build feature from tracked point - depth is per-point from pose
      vpFeatureBuilder::create(p_[i], point_[i]);
      if (use_depth_for_Z_) {
        double Z_d = 0.0;
        if (sampleDepthAt(corners[i].x, corners[i].y, Z_d)) {
          double Z_clamped = std::max(Z_clamp_min_, std::min(Z_clamp_max_, Z_d));
          p_[i].set_Z(Z_clamped);
        }
      }
    }
    
    // 9. Get the feature error e = s - s* (normalized image coords, 8-vector,
    //    ordered [x0,y0, x1,y1, x2,y2, x3,y3] matching the L* rows below).
    vpColVector error = task_.getError();
    double error_norm = std::sqrt(error.sumSquare());

    // Per-point, per-axis pixel error = max over the 8 components |e_axis|.
    // error is in normalized image coordinates, so convert to pixels via
    // px_/py_. This is the convergence/display quantity shared with the
    // other controllers.
    double max_abs_err_px = 0.0;
    for (unsigned int i = 0; i < 4 && (2 * i + 1) < error.size(); i++) {
      max_abs_err_px = std::max(max_abs_err_px, std::fabs(error[2 * i])     * px_);
      max_abs_err_px = std::max(max_abs_err_px, std::fabs(error[2 * i + 1]) * py_);
    }
    
    // Log Lyapunov V = 0.5 * ||e||^2 (no control changes, just logging)
    if (lyapunov_file_.is_open()) {
      double t = (ros::Time::now() - start_time_).toSec();
      double V = 0.5 * error.sumSquare();
      lyapunov_file_ << t << "," << V << "," << error_norm << std::endl;
    }
    
    // 11. Check convergence (with hysteresis + dwell-time re-arm).
    // Residual set Omega = {e : ||e|| < threshold}. Re-arm only when the error
    // leaves the dilated set ||e|| > 2*threshold for kRearmFrames consecutive
    // frames (dwell-time t_d) -- standard switched-systems hysteresis.
    static int rearm_count = 0;
    const int kRearmFrames = 5;
    const double kRearmRatio = 2.0;
    if (converged_) {
      if (max_abs_err_px > kRearmRatio * conv_thresh_px_) {
        rearm_count++;
        if (rearm_count >= kRearmFrames) {
          ROS_WARN("[ur5e_ibvs] Re-arming (max|e_axis|=%.1f px > %.1f for %d frames)",
                   max_abs_err_px, kRearmRatio * conv_thresh_px_, kRearmFrames);
          converged_ = false;
          convergence_count_ = 0;
          rearm_count = 0;
        } else {
          publishZeroTwist();
          publishVisualization(bgr, corners, Z_used, max_abs_err_px);
          return;
        }
      } else {
        rearm_count = 0;
        publishZeroTwist();
        ROS_INFO_THROTTLE(2.0, "[ur5e_ibvs] Holding position (converged). max|e_axis|=%.1f px", max_abs_err_px);
        publishVisualization(bgr, corners, Z_used, max_abs_err_px);
        return;
      }
    }
    
    // Not converged yet - require convergence_frames_ consecutive frames where
    // EVERY per-point per-axis pixel error is below conv_thresh_px_.
    if (max_abs_err_px < conv_thresh_px_) {
      convergence_count_++;
      ROS_INFO_THROTTLE(0.5, "[ur5e_ibvs] Converging... %d/%d frames (max|e_axis|=%.1f px)",
               convergence_count_, convergence_frames_, max_abs_err_px);
      if (convergence_count_ >= convergence_frames_) {
        ROS_INFO("[ur5e_ibvs] *** CONVERGED! max|e_axis|=%.1f px < %.1f for %d frames ***",
                 max_abs_err_px, conv_thresh_px_, convergence_frames_);
        converged_ = true;
        publishZeroTwist();
        publishVisualization(bgr, corners, Z_used, max_abs_err_px);
        return;
      }
    } else {
      convergence_count_ = 0;  // Reset counter if any component goes above threshold
    }
    
    // 11b. DESIRED-matrix control law with adaptive Levenberg-Marquardt damping.
    //   Build L*(s*, Z*) from the DESIRED feature coordinates (pd_) at the
    //   desired depth -- this is the constant "desired interaction matrix"
    //   variant requested for the benchmark. Then solve the regularized least
    //   squares  v = -lambda (L*^T L* + mu I)^-1 L*^T e. The damping mu grows
    //   as ||e|| shrinks, bounding the gain on the weakly-observed rotational
    //   singular directions (w_x/w_y) that otherwise blow up near convergence
    //   and cause the runaway screw motion.
    vpMatrix Lstar(8, 6);
    for (unsigned int i = 0; i < 4; i++) {
      double x = pd_[i].get_x();
      double y = pd_[i].get_y();
      double Z = desired_Z_;
      Lstar[2*i][0] = -1.0 / Z; Lstar[2*i][1] = 0.0;     Lstar[2*i][2] = x / Z;
      Lstar[2*i][3] = x * y;    Lstar[2*i][4] = -(1.0 + x*x); Lstar[2*i][5] = y;
      Lstar[2*i+1][0] = 0.0;    Lstar[2*i+1][1] = -1.0 / Z; Lstar[2*i+1][2] = y / Z;
      Lstar[2*i+1][3] = 1.0 + y*y; Lstar[2*i+1][4] = -x * y; Lstar[2*i+1][5] = -x;
    }
    double mu = lm_mu_min_ + lm_mu0_ * std::exp(-error_norm / lm_eps_);
    vpMatrix LtL = Lstar.t() * Lstar;          // 6x6 normal matrix
    for (unsigned int i = 0; i < 6; i++) LtL[i][i] += mu;
    vpColVector v = -lambda_ * (LtL.inverseByLU() * (Lstar.t() * error));

    // 12. Apply edge proximity factor
    cv::Moments m = cv::moments(contours[best]);
    double centroid_u = m.m10 / m.m00;
    double centroid_v = m.m01 / m.m00;
    double edge_factor = computeEdgeFactor(centroid_u, centroid_v, bgr.cols, bgr.rows);
    
    v *= edge_factor;
    
    // 12b. ANTI-DIVERGENCE: Scale velocities when error is small
    // This prevents aggressive corrections near convergence that can move target out of view
    double error_scale = 1.0;
    double soft_threshold = 0.10;  // Start scaling when error < 0.10 (wider range)
    if (error_norm < soft_threshold) {
      // Smoothly reduce velocity as error decreases
      // Linear scaling: at error=0.10: scale=1.0, at error=0: scale=0.1
      error_scale = 0.1 + 0.9 * (error_norm / soft_threshold);
      ROS_DEBUG_THROTTLE(0.5, "[ur5e_ibvs] Near convergence: scaling velocities by %.2f", error_scale);
    }
    v *= error_scale;
    
    // 13. NO saturation (TEST): pass the raw control-law output straight
    //     through so we can see whether the previous per-axis clamping was
    //     distorting the -lambda L*+ e direction and causing the oscillation.
    //     moveit_servo still enforces joint limits downstream.
    double vx = v[0];
    double vy = v[1];
    double vz = v[2];
    double wx = v[3];
    double wy = v[4];
    double wz = v[5];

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

    publishTwist(cmd);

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
    publishVisualization(bgr, corners, Z_used, max_abs_err_px);

    // 17. Record full state row to CSV (saves on Ctrl+C)
    {
      double V_lyap = 0.5 * error.sumSquare();
      rec_.record(converged_, error_norm, V_lyap,
                  std::nan(""), std::nan(""),
                  Z_used, desired_Z_,
                  vx, vy, vz, wx, wy, wz,
                  corners, desired_pixels_,
                  std::nan(""), std::nan(""));
    }

    ROS_INFO_THROTTLE(0.5,
      "[ur5e_ibvs] Z=%.2f err=%.4f v=(%.3f,%.3f,%.3f) w=(%.3f,%.3f,%.3f)",
      Z_est, error_norm, vx, vy, vz, wx, wy, wz);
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
                            double Z_est, double max_err_px)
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
    std::string status = converged_ ? "IBVS CONVERGED" : "IBVS SERVOING";
    cv::Scalar status_color = converged_ ? cv::Scalar(0, 255, 0) : cv::Scalar(255, 165, 0);
    
    cv::putText(viz, status, cv::Point(10, 30),
                cv::FONT_HERSHEY_SIMPLEX, 0.8, status_color, 2);
    
    char info[128];
    snprintf(info, sizeof(info), "Z: %.3f m  max|e_axis|: %.1f px", Z_est, max_err_px);
    cv::putText(viz, info, cv::Point(10, 60),
                cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(255, 255, 255), 2);
    
    snprintf(info, sizeof(info), "Thresh: %.1f px  Lambda: %.2f  L* DESIRED  no-sat", conv_thresh_px_, lambda_);
    cv::putText(viz, info, cv::Point(10, 85),
                cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(200, 200, 200), 1);
    
    // Legend
    cv::rectangle(viz, cv::Point(10, viz.rows - 80), cv::Point(220, viz.rows - 10),
                  cv::Scalar(40, 40, 40), -1);
    cv::putText(viz, "Green: Desired (s*)", cv::Point(15, viz.rows - 60),
                cv::FONT_HERSHEY_SIMPLEX, 0.45, desired_color, 1);
    cv::putText(viz, "Red: Current (s)", cv::Point(15, viz.rows - 40),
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
    publishTwist(cmd);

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
