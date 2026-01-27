/**
 * @file ur5e_visp_ibvs_node.cpp
 * @brief AprilTag IBVS using ViSP visual servoing library
 * 
 * This implementation follows EXACTLY the ViSP tutorial and examples:
 * - https://visp-doc.inria.fr/doxygen/visp-daily/tutorial-ibvs.html
 * - https://visp-doc.inria.fr/doxygen/visp-daily/servoUniversalRobotsIBVS_8cpp_source.html
 * 
 * Uses vpServo, vpFeaturePoint, and vpFeatureBuilder from ViSP.
 */

#include <ros/ros.h>
#include <geometry_msgs/TwistStamped.h>
#include <sensor_msgs/CameraInfo.h>
#include <sensor_msgs/Image.h>
#include <apriltag_ros/AprilTagDetectionArray.h>
#include <std_msgs/Float64.h>
#include <cv_bridge/cv_bridge.h>
#include <image_transport/image_transport.h>
#include <message_filters/subscriber.h>
#include <message_filters/synchronizer.h>
#include <message_filters/sync_policies/approximate_time.h>

// OpenCV headers
#include <opencv2/opencv.hpp>
#include <opencv2/imgproc.hpp>

#include <iomanip>
#include <deque>

// ViSP headers
#include <visp3/core/vpHomogeneousMatrix.h>
#include <visp3/core/vpPoint.h>
#include <visp3/core/vpCameraParameters.h>
#include <visp3/core/vpColVector.h>
#include <visp3/core/vpMath.h>
#include <visp3/core/vpMeterPixelConversion.h>
#include <visp3/visual_features/vpFeaturePoint.h>
#include <visp3/visual_features/vpFeatureBuilder.h>
#include <visp3/vs/vpServo.h>

class UR5eVispIBVS
{
private:
  ros::NodeHandle nh_;
  ros::Subscriber apriltag_sub_;
  ros::Subscriber camera_info_sub_;
  ros::Subscriber image_sub_;
  ros::Publisher twist_pub_;
  ros::Publisher error_pub_;
  image_transport::Publisher vis_pub_;
  
  // ViSP objects
  vpServo task_;
  std::vector<vpFeaturePoint> p_;   // Current features (4 points)
  std::vector<vpFeaturePoint> pd_;  // Desired features (4 points)
  std::vector<vpPoint> point_;      // 3D points in object frame
  vpCameraParameters cam_;
  
  // Visualization: trajectory history
  std::vector<std::deque<cv::Point2d>> trajectories_;  // Trajectory for each point
  static const int MAX_TRAJECTORY_LENGTH = 200;
  
  // Current image
  cv::Mat current_image_;
  bool has_image_;
  
  // Parameters
  double tag_size_;
  double desired_depth_;
  double lambda_;
  double max_linear_vel_;
  double max_angular_vel_;
  double convergence_threshold_;
  int target_tag_id_;
  
  // Frame names
  std::string camera_frame_;
  std::string servo_topic_;
  std::string image_topic_;
  
  // State
  bool camera_info_ok_;
  bool initialized_;
  
  // Low-pass filter for feature measurements (reduces noise oscillation)
  std::vector<double> filtered_x_;  // Filtered x coordinates
  std::vector<double> filtered_y_;  // Filtered y coordinates
  std::vector<double> filtered_Z_;  // Filtered Z depths
  double filter_alpha_;             // Filter coefficient (0-1, higher = more responsive)
  bool filter_initialized_;
  
public:
  UR5eVispIBVS(ros::NodeHandle &nh)
    : nh_(nh),
      p_(4), pd_(4), point_(4),
      trajectories_(4),
      filtered_x_(4, 0.0), filtered_y_(4, 0.0), filtered_Z_(4, 0.0),
      filter_alpha_(0.15),  // Low-pass filter: 0.15 = very smooth, 1.0 = no filter
      filter_initialized_(false),
      has_image_(false),
      tag_size_(0.05),
      desired_depth_(0.6),
      lambda_(0.5),
      max_linear_vel_(0.15),
      max_angular_vel_(0.25),
      convergence_threshold_(2.0),
      target_tag_id_(0),
      camera_info_ok_(false),
      initialized_(false)
  {
    // Get parameters
    nh_.param("tag_size", tag_size_, tag_size_);
    nh_.param("desired_depth", desired_depth_, desired_depth_);
    nh_.param("lambda", lambda_, lambda_);
    nh_.param("max_linear_vel", max_linear_vel_, max_linear_vel_);
    nh_.param("max_angular_vel", max_angular_vel_, max_angular_vel_);
    nh_.param("convergence_threshold", convergence_threshold_, convergence_threshold_);
    nh_.param("target_tag_id", target_tag_id_, target_tag_id_);
    nh_.param<std::string>("camera_frame", camera_frame_, "d435_color_optical_frame");
    nh_.param<std::string>("servo_topic", servo_topic_, "/servo_server/delta_twist_cmds");
    nh_.param<std::string>("image_topic", image_topic_, "/d435/color/image_raw");
    
    // Default camera parameters (will be updated from camera_info)
    double fx = 385.0, fy = 385.0, cx = 320.5, cy = 240.5;
    nh_.param("cam_fx", fx, fx);
    nh_.param("cam_fy", fy, fy);
    nh_.param("cam_cx", cx, cx);
    nh_.param("cam_cy", cy, cy);
    cam_.initPersProjWithoutDistortion(fx, fy, cx, cy);
    
    // Define 4 3D points corresponding to AprilTag corners (in tag frame)
    // Following ViSP convention: corners at ±tag_size/2
    point_[0].setWorldCoordinates(-tag_size_ / 2., -tag_size_ / 2., 0);
    point_[1].setWorldCoordinates(+tag_size_ / 2., -tag_size_ / 2., 0);
    point_[2].setWorldCoordinates(+tag_size_ / 2., +tag_size_ / 2., 0);
    point_[3].setWorldCoordinates(-tag_size_ / 2., +tag_size_ / 2., 0);
    
    // Initialize vpServo task - EXACTLY as in ViSP tutorial-boost-vs.html
    task_.setServo(vpServo::EYEINHAND_CAMERA);
    task_.setInteractionMatrixType(vpServo::CURRENT);
    
    // Use ADAPTIVE GAIN for faster convergence (from ViSP tutorial-boost-vs.html)
    // setLambda(gain_at_zero, gain_at_infinity, slope_at_zero)
    // - gain_at_zero: high gain when error is large (fast initial motion)
    // - gain_at_infinity: gain when close to target (controls final precision)
    // - slope_at_zero: controls transition speed
    // This gives: lambda(||e||) = (lambda(0) - lambda(inf)) * exp(-slope * ||e||) + lambda(inf)
    double lambda_0 = 3.0 * lambda_;      // High gain at start (fast initial motion)
    double lambda_inf = 1.5 * lambda_;    // Still reasonably high at end (precise convergence)
    double lambda_slope = 15.0;           // Moderate transition
    task_.setLambda(lambda_0, lambda_inf, lambda_slope);
    
    ROS_INFO("[ViSP IBVS] Using adaptive gain: lambda(0)=%.2f, lambda(inf)=%.2f, slope=%.1f",
             lambda_0, lambda_inf, lambda_slope);
    
    // Add the 4 visual feature points to the task
    for (size_t i = 0; i < 4; ++i) {
      task_.addFeature(p_[i], pd_[i]);
    }
    
    // Initialize subscribers/publishers
    apriltag_sub_ = nh_.subscribe("/tag_detections", 1, &UR5eVispIBVS::apriltagCallback, this);
    camera_info_sub_ = nh_.subscribe("/camera/color/camera_info", 1, &UR5eVispIBVS::cameraInfoCallback, this);
    image_sub_ = nh_.subscribe(image_topic_, 1, &UR5eVispIBVS::imageCallback, this);
    twist_pub_ = nh_.advertise<geometry_msgs::TwistStamped>(servo_topic_, 10);
    error_pub_ = nh_.advertise<std_msgs::Float64>("/ibvs/error_norm", 10);
    
    // Image transport for visualization
    image_transport::ImageTransport it(nh_);
    vis_pub_ = it.advertise("/ibvs/visualization", 1);
    
    ROS_INFO("[ViSP IBVS] Initialized");
    ROS_INFO("[ViSP IBVS]   Tag size: %.4f m", tag_size_);
    ROS_INFO("[ViSP IBVS]   Desired depth: %.4f m", desired_depth_);
    ROS_INFO("[ViSP IBVS]   Lambda: %.4f", lambda_);
    ROS_INFO("[ViSP IBVS]   Camera: fx=%.1f fy=%.1f cx=%.1f cy=%.1f", 
             cam_.get_px(), cam_.get_py(), cam_.get_u0(), cam_.get_v0());
    ROS_INFO("[ViSP IBVS]   Visualization on: /ibvs/visualization");
  }
  
  ~UR5eVispIBVS() {
    // vpServo destructor handles cleanup
  }
  
  void cameraInfoCallback(const sensor_msgs::CameraInfoConstPtr &msg) {
    if (msg->K[0] > 0.0 && msg->K[4] > 0.0) {
      cam_.initPersProjWithoutDistortion(msg->K[0], msg->K[4], msg->K[2], msg->K[5]);
      if (!camera_info_ok_) {
        camera_info_ok_ = true;
        ROS_INFO("[ViSP IBVS] Camera params updated: fx=%.1f fy=%.1f cx=%.1f cy=%.1f",
                 cam_.get_px(), cam_.get_py(), cam_.get_u0(), cam_.get_v0());
      }
    }
  }
  
  void imageCallback(const sensor_msgs::ImageConstPtr &msg) {
    try {
      cv_bridge::CvImagePtr cv_ptr = cv_bridge::toCvCopy(msg, sensor_msgs::image_encodings::BGR8);
      current_image_ = cv_ptr->image.clone();
      has_image_ = true;
    } catch (cv_bridge::Exception& e) {
      ROS_ERROR_THROTTLE(1.0, "[ViSP IBVS] cv_bridge exception: %s", e.what());
    }
  }
  
  void apriltagCallback(const apriltag_ros::AprilTagDetectionArray::ConstPtr &msg) {
    if (msg->detections.empty()) {
      ROS_WARN_THROTTLE(1.0, "[ViSP IBVS] No AprilTag detected");
      publishZeroTwist();
      return;
    }
    
    // Find target tag
    const apriltag_ros::AprilTagDetection *target_tag = nullptr;
    for (const auto &det : msg->detections) {
      if (!det.id.empty() && det.id[0] == target_tag_id_) {
        target_tag = &det;
        break;
      }
    }
    
    if (!target_tag) {
      ROS_WARN_THROTTLE(1.0, "[ViSP IBVS] Target tag ID %d not found", target_tag_id_);
      publishZeroTwist();
      return;
    }
    
    // Extract tag pose and convert to vpHomogeneousMatrix
    const geometry_msgs::Pose &pose = target_tag->pose.pose.pose;
    vpHomogeneousMatrix cMo;
    
    // Build rotation matrix from quaternion
    vpQuaternionVector q(pose.orientation.x, pose.orientation.y, 
                         pose.orientation.z, pose.orientation.w);
    vpRotationMatrix R(q);
    vpTranslationVector t(pose.position.x, pose.position.y, pose.position.z);
    cMo.buildFrom(t, R);
    
    // On first detection, compute desired features
    static bool first_time = true;
    if (first_time) {
      computeDesiredFeatures(cMo);
      first_time = false;
      initialized_ = true;
      ROS_INFO("[ViSP IBVS] Desired features computed");
    }
    
    // Update current visual features from tag pose with LOW-PASS FILTER
    // This reduces oscillation caused by AprilTag detection noise
    // Following ViSP pattern but with exponential moving average filter
    for (size_t i = 0; i < 4; ++i) {
      point_[i].track(cMo);
      
      // Get raw measurements
      double raw_x = point_[i].get_x();
      double raw_y = point_[i].get_y();
      double raw_Z = point_[i].get_Z();
      
      // Apply low-pass filter: filtered = alpha * raw + (1-alpha) * filtered_prev
      if (!filter_initialized_) {
        // First measurement: initialize filter state
        filtered_x_[i] = raw_x;
        filtered_y_[i] = raw_y;
        filtered_Z_[i] = raw_Z;
      } else {
        // Exponential moving average filter
        filtered_x_[i] = filter_alpha_ * raw_x + (1.0 - filter_alpha_) * filtered_x_[i];
        filtered_y_[i] = filter_alpha_ * raw_y + (1.0 - filter_alpha_) * filtered_y_[i];
        filtered_Z_[i] = filter_alpha_ * raw_Z + (1.0 - filter_alpha_) * filtered_Z_[i];
      }
      
      // Set filtered feature (using ViSP vpFeaturePoint::set_xyZ)
      p_[i].set_xyZ(filtered_x_[i], filtered_y_[i], filtered_Z_[i]);
    }
    filter_initialized_ = true;
    
    // Compute control law using vpServo
    vpColVector v_c = task_.computeControlLaw();
    
    // Get error for logging
    vpColVector error = task_.getError();
    double error_norm = error.frobeniusNorm();
    
    // Convert error to pixels for display
    double fx = cam_.get_px();
    double fy = cam_.get_py();
    double avg_focal = 0.5 * (fx + fy);
    double error_px = error_norm * avg_focal;
    
    // No deadband - let ViSP control law run until true convergence
    // The adaptive gain will naturally slow down as error approaches zero
    
    // STOP when error is below threshold (converged)
    if (error_px < convergence_threshold_) {
      ROS_INFO_THROTTLE(1.0, "[ViSP IBVS] CONVERGED! Error=%.2fpx < %.1fpx threshold. Stopping.", 
                        error_px, convergence_threshold_);
      publishZeroTwist();
      
      // Publish error and visualization even when stopped
      std_msgs::Float64 error_msg;
      error_msg.data = error_px;
      error_pub_.publish(error_msg);
      publishVisualization(error_px, pose.position.z);
      return;
    }
    
    // Following ViSP tutorial EXACTLY: use velocity directly from computeControlLaw()
    // The gain lambda controls the velocity magnitude - no manual scaling needed
    // robot.setVelocity(vpRobot::CAMERA_FRAME, v_c) is the ViSP way
    double vx = v_c[0];
    double vy = v_c[1];
    double vz = v_c[2];
    double wx = v_c[3];
    double wy = v_c[4];
    double wz = v_c[5];
    
    // Log status
    ROS_INFO_THROTTLE(0.5, "[ViSP IBVS] Z=%.2f err=%.1fpx v=(%.3f,%.3f,%.3f) w=(%.3f,%.3f,%.3f)",
             pose.position.z, error_px, vx, vy, vz, wx, wy, wz);
    
    // Debug: show features
    ROS_DEBUG_THROTTLE(0.5, "[ViSP IBVS] p0: cur=(%.4f,%.4f) des=(%.4f,%.4f)",
              p_[0].get_x(), p_[0].get_y(), pd_[0].get_x(), pd_[0].get_y());
    
    // Publish twist command
    publishTwist(vx, vy, vz, wx, wy, wz);
    
    // Publish error norm
    std_msgs::Float64 error_msg;
    error_msg.data = error_px;
    error_pub_.publish(error_msg);
    
    // Publish visualization
    publishVisualization(error_px, pose.position.z);
  }
  
  void computeDesiredFeatures(const vpHomogeneousMatrix &cMo) {
    // Following EXACTLY the ViSP servoUniversalRobotsIBVS.cpp example:
    // https://github.com/lagadic/visp/blob/main/example/servo-universal-robots/servoUniversalRobotsIBVS.cpp
    //
    // The example uses:
    //   vpHomogeneousMatrix cdMo(vpTranslationVector(0, 0, opt_tagSize * 3),
    //                            vpRotationMatrix({ 1, 0, 0, 0, -1, 0, 0, 0, -1 }));
    //
    // The rotation matrix diag(1, -1, -1) means:
    //   - X_cam = X_obj  (same direction)
    //   - Y_cam = -Y_obj (opposite direction)
    //   - Z_cam = -Z_obj (opposite direction - camera looks at tag face)
    //
    // This is the standard convention for camera facing a planar target.
    
    // Use EXACTLY the same construction as ViSP example
    vpHomogeneousMatrix cdMo(vpTranslationVector(0, 0, desired_depth_),
                             vpRotationMatrix({1, 0, 0, 0, -1, 0, 0, 0, -1}));
    
    // Check if we need to add PI rotation around Z to avoid large camera rotation
    // This handles the case where tag might be upside-down relative to camera
    // (Same logic as ViSP servoUniversalRobotsIBVS.cpp)
    std::vector<vpHomogeneousMatrix> v_oMo(2), v_cdMc(2);
    v_oMo[0].eye();  // No additional rotation
    v_oMo[1].buildFrom(0, 0, 0, 0, 0, M_PI);  // 180° rotation around Z
    
    for (size_t i = 0; i < 2; i++) {
      v_cdMc[i] = cdMo * v_oMo[i] * cMo.inverse();
    }
    
    // Choose the rotation that requires the smallest angle change
    vpHomogeneousMatrix oMo;
    if (std::fabs(v_cdMc[0].getThetaUVector().getTheta()) < 
        std::fabs(v_cdMc[1].getThetaUVector().getTheta())) {
      oMo = v_oMo[0];
    } else {
      oMo = v_oMo[1];
      ROS_INFO("[ViSP IBVS] Adding PI rotation to avoid large camera rotation");
    }
    
    // Compute the desired position of the features from the desired pose
    // Following EXACTLY servoUniversalRobotsIBVS.cpp:
    //   point[i].changeFrame(cdMo * oMo, cP);
    //   point[i].projection(cP, p_);
    //   pd[i].set_x(p_[0]);
    //   pd[i].set_y(p_[1]);
    //   pd[i].set_Z(cP[2]);
    for (size_t i = 0; i < 4; ++i) {
      vpColVector cP, p_;
      point_[i].changeFrame(cdMo * oMo, cP);
      point_[i].projection(cP, p_);
      
      pd_[i].set_x(p_[0]);
      pd_[i].set_y(p_[1]);
      pd_[i].set_Z(cP[2]);
      
      ROS_INFO("[ViSP IBVS] Desired feature %zu: (x=%.4f, y=%.4f) Z=%.3f m",
               i, pd_[i].get_x(), pd_[i].get_y(), pd_[i].get_Z());
    }
    
    // Verify: Desired features should be approximately symmetric around (0,0)
    double sum_x = 0, sum_y = 0;
    for (size_t i = 0; i < 4; ++i) {
      sum_x += pd_[i].get_x();
      sum_y += pd_[i].get_y();
    }
    ROS_INFO("[ViSP IBVS] Desired centroid: (%.4f, %.4f) - should be near (0,0)", 
             sum_x/4.0, sum_y/4.0);
  }
  
  void publishTwist(double vx, double vy, double vz, double wx, double wy, double wz) {
    geometry_msgs::TwistStamped twist;
    twist.header.stamp = ros::Time::now();
    twist.header.frame_id = camera_frame_;
    
    twist.twist.linear.x = vx;
    twist.twist.linear.y = vy;
    twist.twist.linear.z = vz;
    twist.twist.angular.x = wx;
    twist.twist.angular.y = wy;
    twist.twist.angular.z = wz;
    
    twist_pub_.publish(twist);
  }
  
  void publishZeroTwist() {
    publishTwist(0, 0, 0, 0, 0, 0);
  }
  
  // Convert normalized coordinates to pixel coordinates using ViSP
  cv::Point2d normalizedToPixel(double x, double y) {
    double u, v;
    vpMeterPixelConversion::convertPoint(cam_, x, y, u, v);
    return cv::Point2d(u, v);
  }
  
  // Display trajectory following ViSP tutorial-ibvs-4pts-display.cpp style
  void displayTrajectory(cv::Mat &I) {
    int thickness = 1;
    
    for (size_t i = 0; i < 4; ++i) {
      // Get current point in pixels
      cv::Point2d cog = normalizedToPixel(p_[i].get_x(), p_[i].get_y());
      
      // Add to trajectory
      trajectories_[i].push_back(cog);
      if (trajectories_[i].size() > MAX_TRAJECTORY_LENGTH) {
        trajectories_[i].pop_front();
      }
      
      // Draw trajectory in GREEN (like ViSP tutorial)
      for (size_t j = 1; j < trajectories_[i].size(); ++j) {
        cv::line(I, 
                 cv::Point((int)trajectories_[i][j-1].x, (int)trajectories_[i][j-1].y),
                 cv::Point((int)trajectories_[i][j].x, (int)trajectories_[i][j].y),
                 cv::Scalar(0, 255, 0), thickness);  // Green trajectory
      }
    }
  }
  
  // Display servo features following vpServoDisplay::display() style
  // Current features in GREEN, desired features in RED
  void displayServoFeatures(cv::Mat &I) {
    int radius = 6;
    int thickness = 2;
    
    for (size_t i = 0; i < 4; ++i) {
      // Current feature - GREEN filled circle
      cv::Point2d cur_px = normalizedToPixel(p_[i].get_x(), p_[i].get_y());
      cv::circle(I, cv::Point((int)cur_px.x, (int)cur_px.y), radius, 
                 cv::Scalar(0, 255, 0), -1);  // Green filled
      cv::circle(I, cv::Point((int)cur_px.x, (int)cur_px.y), radius, 
                 cv::Scalar(0, 200, 0), thickness);  // Dark green border
      
      // Desired feature - RED filled circle
      cv::Point2d des_px = normalizedToPixel(pd_[i].get_x(), pd_[i].get_y());
      cv::circle(I, cv::Point((int)des_px.x, (int)des_px.y), radius, 
                 cv::Scalar(0, 0, 255), -1);  // Red filled
      cv::circle(I, cv::Point((int)des_px.x, (int)des_px.y), radius, 
                 cv::Scalar(0, 0, 200), thickness);  // Dark red border
      
      // Draw line from current to desired (white dashed style)
      cv::line(I, cv::Point((int)cur_px.x, (int)cur_px.y),
               cv::Point((int)des_px.x, (int)des_px.y),
               cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
    }
    
    // Draw desired quadrilateral in RED
    for (size_t i = 0; i < 4; ++i) {
      cv::Point2d p1 = normalizedToPixel(pd_[i].get_x(), pd_[i].get_y());
      cv::Point2d p2 = normalizedToPixel(pd_[(i+1)%4].get_x(), pd_[(i+1)%4].get_y());
      cv::line(I, cv::Point((int)p1.x, (int)p1.y), cv::Point((int)p2.x, (int)p2.y), 
               cv::Scalar(0, 0, 255), 2, cv::LINE_AA);  // Red
    }
    
    // Draw current quadrilateral in GREEN
    for (size_t i = 0; i < 4; ++i) {
      cv::Point2d p1 = normalizedToPixel(p_[i].get_x(), p_[i].get_y());
      cv::Point2d p2 = normalizedToPixel(p_[(i+1)%4].get_x(), p_[(i+1)%4].get_y());
      cv::line(I, cv::Point((int)p1.x, (int)p1.y), cv::Point((int)p2.x, (int)p2.y), 
               cv::Scalar(0, 255, 0), 2, cv::LINE_AA);  // Green
    }
  }
  
  // Publish visualization image - ViSP tutorial style
  void publishVisualization(double error_px, double depth) {
    if (!has_image_ || current_image_.empty()) {
      return;
    }
    
    cv::Mat vis_image = current_image_.clone();
    
    // Display trajectory (green lines showing feature path)
    displayTrajectory(vis_image);
    
    // Display current (green) and desired (red) features
    displayServoFeatures(vis_image);
    
    // Add text overlay
    int font = cv::FONT_HERSHEY_SIMPLEX;
    double font_scale = 0.6;
    int thickness = 2;
    int y_offset = 25;
    
    // Background for text
    cv::rectangle(vis_image, cv::Point(5, 5), cv::Point(320, 130), cv::Scalar(0, 0, 0), -1);
    cv::rectangle(vis_image, cv::Point(5, 5), cv::Point(320, 130), cv::Scalar(255, 255, 255), 1);
    
    // Error info
    std::stringstream ss;
    ss << "Error: " << std::fixed << std::setprecision(1) << error_px << " px";
    cv::putText(vis_image, ss.str(), cv::Point(10, y_offset), font, font_scale, 
                error_px < convergence_threshold_ ? cv::Scalar(0, 255, 0) : cv::Scalar(0, 165, 255), thickness);
    
    // Depth info
    ss.str("");
    ss << "Depth: " << std::fixed << std::setprecision(3) << depth << " m (des: " << desired_depth_ << ")";
    cv::putText(vis_image, ss.str(), cv::Point(10, y_offset + 25), font, font_scale, cv::Scalar(255, 255, 255), thickness);
    
    // Lambda info
    ss.str("");
    ss << "Lambda: " << std::fixed << std::setprecision(2) << lambda_;
    cv::putText(vis_image, ss.str(), cv::Point(10, y_offset + 50), font, font_scale, cv::Scalar(255, 255, 255), thickness);
    
    // Legend (matching ViSP colors)
    cv::circle(vis_image, cv::Point(20, y_offset + 75), 6, cv::Scalar(0, 255, 0), -1);  // Green
    cv::putText(vis_image, "Current (s)", cv::Point(35, y_offset + 80), font, font_scale * 0.8, cv::Scalar(0, 255, 0), 1);
    cv::circle(vis_image, cv::Point(160, y_offset + 75), 6, cv::Scalar(0, 0, 255), -1);  // Red
    cv::putText(vis_image, "Desired (s*)", cv::Point(175, y_offset + 80), font, font_scale * 0.8, cv::Scalar(0, 0, 255), 1);
    
    // Trajectory legend
    cv::line(vis_image, cv::Point(15, y_offset + 100), cv::Point(50, y_offset + 100), cv::Scalar(0, 255, 0), 2);
    cv::putText(vis_image, "Trajectory", cv::Point(60, y_offset + 105), font, font_scale * 0.8, cv::Scalar(0, 255, 0), 1);
    
    // Publish visualization
    sensor_msgs::ImagePtr vis_msg = cv_bridge::CvImage(std_msgs::Header(), "bgr8", vis_image).toImageMsg();
    vis_msg->header.stamp = ros::Time::now();
    vis_pub_.publish(vis_msg);
  }
};

int main(int argc, char **argv) {
  ros::init(argc, argv, "ur5e_visp_ibvs_node");
  ros::NodeHandle nh("~");
  
  try {
    UR5eVispIBVS ibvs(nh);
    ROS_INFO("[ViSP IBVS] Node started. Waiting for AprilTag detections...");
    ros::spin();
  }
  catch (const vpException &e) {
    ROS_ERROR("[ViSP IBVS] ViSP exception: %s", e.what());
    return 1;
  }
  catch (const std::exception &e) {
    ROS_ERROR("[ViSP IBVS] Exception: %s", e.what());
    return 1;
  }
  
  return 0;
}
