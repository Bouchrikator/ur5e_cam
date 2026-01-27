/**
 * @file ur5e_pbvs_node.cpp
 * @brief Position-Based Visual Servoing (PBVS) node for UR5e robot
 * 
 * This node implements PBVS control using ViSP for camera parameters and
 * Eigen for pose/matrix computations. The control law follows:
 *   cdMc = cdMo * cMo^(-1)  (relative pose from desired to current camera)
 *   error = [translation_error, rotation_error (axis-angle)]
 *   velocity = -lambda * error
 */

#include <ros/ros.h>
#include <image_transport/image_transport.h>
#include <sensor_msgs/Image.h>
#include <geometry_msgs/TwistStamped.h>
#include <std_msgs/Float64MultiArray.h>

#include <cv_bridge/cv_bridge.h>
#include <opencv2/imgproc.hpp>
#include <opencv2/highgui.hpp>

// ViSP for camera model only (same as working IBVS)
#include <visp/vpCameraParameters.h>

// Eigen for matrix math
#include <Eigen/Dense>
#include <Eigen/Geometry>

#include <string>
#include <cmath>

class UR5ePBVS
{
public:
    UR5ePBVS(ros::NodeHandle &nh)
        : nh_(nh),
          it_(nh_),
          target_detected_(false),
          target_lost_count_(0),
          first_measurement_(true)
    {
        // === Parameters ===
        nh_.param<std::string>("image_topic", image_topic_,
                               std::string("/myur5e/wrist_camera/wrist_image_raw"));
        nh_.param<std::string>("servo_topic", servo_topic_,
                               std::string("/servo_server/delta_twist_cmds"));
        nh_.param<std::string>("command_frame", command_frame_,
                               std::string("wrist_camera_optical_frame"));

        // Camera intrinsics
        nh_.param<double>("cam_px", px_, 600.0);
        nh_.param<double>("cam_py", py_, 600.0);
        nh_.param<double>("cam_u0", u0_, 320.0);
        nh_.param<double>("cam_v0", v0_, 240.0);

        // PBVS parameters
        nh_.param<double>("lambda", lambda_, 0.5);
        nh_.param<double>("max_vel", max_vel_, 0.1);
        nh_.param<double>("max_rot_vel", max_rot_vel_, 0.3);
        nh_.param<double>("cube_size", cube_size_, 0.02);
        nh_.param<double>("desired_distance", desired_distance_, 0.3);

        // HSV thresholds for red detection
        nh_.param<int>("h_low1", h_low1_, 0);
        nh_.param<int>("h_high1", h_high1_, 10);
        nh_.param<int>("h_low2", h_low2_, 170);
        nh_.param<int>("h_high2", h_high2_, 179);
        nh_.param<int>("s_min", s_min_, 100);
        nh_.param<int>("v_min", v_min_, 100);
        nh_.param<double>("min_area", min_area_, 30.0);

        // Recovery parameters
        nh_.param<int>("max_lost_frames", max_lost_frames_, 10);
        
        // Convergence thresholds (can be adjusted via launch file)
        nh_.param<double>("translation_threshold", translation_threshold_, 0.02);  // 2cm default
        nh_.param<double>("rotation_threshold", rotation_threshold_, 0.01);
        
        // Filter
        nh_.param<double>("filter_alpha", filter_alpha_, 0.3);

        // Initialize ViSP camera parameters
        cam_.initPersProjWithoutDistortion(px_, py_, u0_, v0_);

        // Initialize desired pose: camera at desired_distance looking at object
        // Object at origin, camera at (0, 0, desired_distance) looking at origin
        cdMo_ = Eigen::Matrix4d::Identity();
        cdMo_(2, 3) = desired_distance_;

        // Initialize current pose estimate
        cMo_ = Eigen::Matrix4d::Identity();
        cMo_(2, 3) = 0.5;  // Initial guess
        
        // Initialize filtered error
        filtered_error_ = Eigen::VectorXd::Zero(6);

        // Subscribers and publishers
        image_sub_ = it_.subscribe(image_topic_, 1, &UR5ePBVS::imageCb, this);
        twist_pub_ = nh_.advertise<geometry_msgs::TwistStamped>(servo_topic_, 1);
        error_pub_ = nh_.advertise<std_msgs::Float64MultiArray>("/pbvs/error", 1);
        status_pub_ = nh_.advertise<std_msgs::Float64MultiArray>("/pbvs/status", 1);

        ROS_INFO("[PBVS] Initialized with lambda=%.2f, desired_distance=%.3fm", lambda_, desired_distance_);
        ROS_INFO("[PBVS] Cube size=%.3fm, max_vel=%.2f m/s", cube_size_, max_vel_);
        ROS_INFO("[PBVS] Subscribing to: %s", image_topic_.c_str());
    }

private:
    // === ROS ===
    ros::NodeHandle nh_;
    image_transport::ImageTransport it_;
    image_transport::Subscriber image_sub_;
    ros::Publisher twist_pub_;
    ros::Publisher error_pub_;
    ros::Publisher status_pub_;
    std::string image_topic_;
    std::string servo_topic_;
    std::string command_frame_;

    // === Camera parameters (ViSP) ===
    vpCameraParameters cam_;
    double px_, py_, u0_, v0_;

    // === PBVS parameters ===
    double lambda_;
    double max_vel_;
    double max_rot_vel_;
    double cube_size_;
    double desired_distance_;

    // === Pose matrices (Eigen) ===
    Eigen::Matrix4d cdMo_;  // Desired pose
    Eigen::Matrix4d cMo_;   // Current pose

    // === HSV threshold params ===
    int h_low1_, h_high1_;
    int h_low2_, h_high2_;
    int s_min_, v_min_;
    double min_area_;

    // === State ===
    bool target_detected_;
    int target_lost_count_;
    int max_lost_frames_;
    double translation_threshold_;
    double rotation_threshold_;

    // === Filtered error for smoothing ===
    Eigen::VectorXd filtered_error_;
    bool first_measurement_;
    double filter_alpha_;

private:
    void publishZeroTwist()
    {
        geometry_msgs::TwistStamped cmd;
        cmd.header.stamp = ros::Time::now();
        cmd.header.frame_id = command_frame_;
        cmd.twist.linear.x = cmd.twist.linear.y = cmd.twist.linear.z = 0.0;
        cmd.twist.angular.x = cmd.twist.angular.y = cmd.twist.angular.z = 0.0;
        twist_pub_.publish(cmd);
    }

    // Convert rotation matrix to axis-angle (theta*u) representation
    Eigen::Vector3d rotationMatrixToThetaU(const Eigen::Matrix3d& R)
    {
        // Use Eigen's AngleAxis
        Eigen::AngleAxisd aa(R);
        return aa.angle() * aa.axis();
    }

    void imageCb(const sensor_msgs::ImageConstPtr &msg)
    {
        // 1. ROS Image -> OpenCV BGR
        cv::Mat bgr;
        try {
            bgr = cv_bridge::toCvShare(msg, "bgr8")->image.clone();
        } catch (const cv_bridge::Exception &e) {
            ROS_ERROR_THROTTLE(1.0, "[PBVS] cv_bridge error: %s", e.what());
            handleTargetLost();
            return;
        }

        if (bgr.empty()) {
            ROS_WARN_THROTTLE(1.0, "[PBVS] Empty image.");
            handleTargetLost();
            return;
        }

        // 2. Detect red cube
        cv::Point2d centroid;
        double area;
        bool detected = detectRedCube(bgr, centroid, area);

        if (!detected) {
            handleTargetLost();
            return;
        }

        // Target found - reset lost counter
        target_detected_ = true;
        target_lost_count_ = 0;

        // 3. Estimate current pose from detection
        estimatePose(centroid, area);

        // 4. Compute PBVS control law and publish velocity
        computeAndPublishVelocity();
    }

    bool detectRedCube(const cv::Mat& bgr, cv::Point2d& centroid, double& area)
    {
        // BGR -> HSV
        cv::Mat hsv;
        cv::cvtColor(bgr, hsv, cv::COLOR_BGR2HSV);

        // Threshold red (two hue ranges for wraparound)
        cv::Mat mask1, mask2, mask;
        cv::inRange(hsv, cv::Scalar(h_low1_, s_min_, v_min_),
                    cv::Scalar(h_high1_, 255, 255), mask1);
        cv::inRange(hsv, cv::Scalar(h_low2_, s_min_, v_min_),
                    cv::Scalar(h_high2_, 255, 255), mask2);
        mask = mask1 | mask2;

        // Morphological cleanup
        cv::Mat kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(5, 5));
        cv::morphologyEx(mask, mask, cv::MORPH_OPEN, kernel);
        cv::morphologyEx(mask, mask, cv::MORPH_CLOSE, kernel);

        // Find contours
        std::vector<std::vector<cv::Point>> contours;
        cv::findContours(mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

        if (contours.empty())
            return false;

        // Find largest contour
        double maxArea = 0;
        int maxIdx = -1;
        for (size_t i = 0; i < contours.size(); i++) {
            double a = cv::contourArea(contours[i]);
            if (a > maxArea && a > min_area_) {
                maxArea = a;
                maxIdx = static_cast<int>(i);
            }
        }

        if (maxIdx < 0)
            return false;

        // Compute centroid
        cv::Moments m = cv::moments(contours[maxIdx]);
        if (m.m00 < 1e-6)
            return false;

        centroid.x = m.m10 / m.m00;
        centroid.y = m.m01 / m.m00;
        area = maxArea;

        return true;
    }

    void estimatePose(const cv::Point2d& centroid, double area)
    {
        // Estimate depth from blob area
        // area ≈ (cube_size * f / Z)^2 => Z = cube_size * f / sqrt(area)
        double f = cam_.get_px();
        double Z = cube_size_ * f / std::sqrt(area);

        // Clamp Z to reasonable range
        Z = std::max(0.1, std::min(Z, 1.5));

        // Convert pixel to normalized image coordinates
        // x = (u - u0) / px, y = (v - v0) / py
        double x = (centroid.x - u0_) / px_;
        double y = (centroid.y - v0_) / py_;

        // Back-project to 3D: P_cam = (x*Z, y*Z, Z)
        double X = x * Z;
        double Y = y * Z;

        // Update current pose cMo (object at (X,Y,Z) in camera frame)
        cMo_ = Eigen::Matrix4d::Identity();
        cMo_(0, 3) = X;
        cMo_(1, 3) = Y;
        cMo_(2, 3) = Z;
    }

    void computeAndPublishVelocity()
    {
        // ============================================================
        // PBVS Control Law - Direct Error Formulation
        // ============================================================
        // 
        // Current observation: object at cMo = (cX, cY, cZ) in camera frame
        // Desired observation: object at cdMo = (0, 0, desired_distance)
        //
        // Error = current - desired = (cX - 0, cY - 0, cZ - desired_distance)
        //
        // To reduce error to zero:
        //   - If err_x > 0 (object is right of center), camera should move RIGHT (+X)
        //     to "follow" the object and bring it back to center
        //   - If err_z > 0 (object is too far), camera should move FORWARD (+Z)
        //     to get closer
        //
        // Therefore: v = +lambda * error
        // ============================================================
        
        // Current object position in camera frame
        double cX = cMo_(0, 3);
        double cY = cMo_(1, 3);
        double cZ = cMo_(2, 3);
        
        // Desired object position
        double dX = cdMo_(0, 3);  // = 0
        double dY = cdMo_(1, 3);  // = 0
        double dZ = cdMo_(2, 3);  // = desired_distance
        
        // Position error
        double err_x = cX - dX;  // positive = object is to the right
        double err_y = cY - dY;  // positive = object is below center
        double err_z = cZ - dZ;  // positive = object is too far away
        
        // No rotation error (object detection doesn't give orientation)
        Eigen::VectorXd error(6);
        error << err_x, err_y, err_z, 0.0, 0.0, 0.0;

        // Apply low-pass filter for smooth motion
        if (first_measurement_) {
            filtered_error_ = error;
            first_measurement_ = false;
        } else {
            filtered_error_ = filter_alpha_ * error + (1.0 - filter_alpha_) * filtered_error_;
        }

        // Compute error norms
        double t_norm = filtered_error_.head<3>().norm();
        double tu_norm = filtered_error_.tail<3>().norm();

        // Check convergence
        if (t_norm < translation_threshold_) {
            ROS_INFO_THROTTLE(2.0, "[PBVS] Converged! translation error=%.4fm", t_norm);
            publishZeroTwist();
            publishError(t_norm, tu_norm);
            return;
        }

        // ============================================================
        // Control law: v = -lambda * error (NEGATIVE FEEDBACK)
        // ============================================================
        // Like IBVS, we use negative feedback because:
        // - The twist commands are in camera_link frame
        // - When object is right of center (err_x > 0), we need negative vx
        //   to move the camera so object appears more centered
        // - When object is too far (err_z > 0), we need negative vz?
        //   Actually for depth, it depends on frame convention...
        //
        // Let's match IBVS which works:
        // - X/Y: use negative feedback (v = -lambda * err)
        // - Z: when object is far (err_z > 0), need to move forward
        //      In camera optical frame, +Z is forward
        //      But camera_link might be different...
        //
        // For now, let's try: vx, vy negative feedback, vz positive
        // ============================================================
        double vx = lambda_ * filtered_error_(0);   // FLIPPED for wrist_3=3.14
        double vy = lambda_ * filtered_error_(1);   // FLIPPED for wrist_3=3.14
        double vz = lambda_ * filtered_error_(2);   // Positive feedback for Z (move forward when far)

        // Saturate each velocity component
        vx = std::max(-max_vel_, std::min(max_vel_, vx));
        vy = std::max(-max_vel_, std::min(max_vel_, vy));
        vz = std::max(-max_vel_, std::min(max_vel_, vz));

        // Publish TwistStamped in camera frame
        geometry_msgs::TwistStamped cmd;
        cmd.header.stamp = ros::Time::now();
        cmd.header.frame_id = command_frame_;
        cmd.twist.linear.x = vx;
        cmd.twist.linear.y = vy;
        cmd.twist.linear.z = vz;
        cmd.twist.angular.x = 0.0;
        cmd.twist.angular.y = 0.0;
        cmd.twist.angular.z = 0.0;
        twist_pub_.publish(cmd);

        // Publish error for plotting
        publishError(t_norm, tu_norm);

        // Debug output
        ROS_INFO_THROTTLE(0.5, "[PBVS] obj=(%.3f,%.3f,%.3f) err=(%.3f,%.3f,%.3f) vel=(%.3f,%.3f,%.3f)",
                         cX, cY, cZ,
                         filtered_error_(0), filtered_error_(1), filtered_error_(2),
                         vx, vy, vz);
    }

    void publishError(double t_norm, double tu_norm)
    {
        // Publish full error vector
        std_msgs::Float64MultiArray error_msg;
        error_msg.data.resize(6);
        for (int i = 0; i < 6; i++) {
            error_msg.data[i] = filtered_error_(i);
        }
        error_pub_.publish(error_msg);

        // Publish status
        std_msgs::Float64MultiArray status_msg;
        status_msg.data.resize(4);
        status_msg.data[0] = t_norm;
        status_msg.data[1] = tu_norm;
        status_msg.data[2] = target_detected_ ? 1.0 : 0.0;
        status_msg.data[3] = cMo_(2, 3);  // Current depth
        status_pub_.publish(status_msg);
    }

    void handleTargetLost()
    {
        target_lost_count_++;
        if (target_lost_count_ > max_lost_frames_) {
            if (target_detected_) {
                ROS_WARN("[PBVS] Target lost, stopping");
                target_detected_ = false;
            }
            publishZeroTwist();
        }
    }
};

int main(int argc, char** argv)
{
    ros::init(argc, argv, "ur5e_pbvs");
    ros::NodeHandle nh("~");

    ROS_INFO("[PBVS] Starting Position-Based Visual Servoing node...");

    try {
        UR5ePBVS pbvs(nh);
        ros::spin();
    }
    catch (const std::exception& e) {
        ROS_ERROR("[PBVS] Exception: %s", e.what());
        return 1;
    }

    return 0;
}
