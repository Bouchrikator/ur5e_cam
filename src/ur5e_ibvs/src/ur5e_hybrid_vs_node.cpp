/**
 * @file ur5e_hybrid_vs_node.cpp
 * @brief Hybrid (2½D) Visual Servoing node for UR5e robot
 * 
 * This implements the Hybrid Visual Servo from Chaumette & Hutchinson 2007:
 * - Translation control uses IBVS features (image point + log(Z))
 * - Rotation control uses PBVS (θu axis-angle from homography)
 * 
 * The control law is:
 *   ω_c = -λ * θu                          (rotation from PBVS)
 *   v_c = -L_v^+ * (λ*e_t + L_ω * ω_c)     (translation from modified IBVS)
 * 
 * where:
 *   e_t = (x - x*, y - y*, log(Z/Z*))  (image feature error + depth ratio)
 *   L_v = [[-1/Z, 0, x/Z], [0, -1/Z, y/Z], [0, 0, -1/Z]]
 *   L_ω = [[xy, -(1+x²), y], [1+y², -xy, -x], [-y, x, 0]]
 * 
 * Reference: Chaumette & Hutchinson, "Visual Servo Control Part II", 
 *            IEEE R&A Magazine, 2007
 */

#include <ros/ros.h>
#include <image_transport/image_transport.h>
#include <sensor_msgs/Image.h>
#include <geometry_msgs/TwistStamped.h>
#include <std_msgs/Float64MultiArray.h>

#include <cv_bridge/cv_bridge.h>
#include <opencv2/imgproc.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/calib3d.hpp>

#include <visp/vpCameraParameters.h>

#include <Eigen/Dense>
#include <Eigen/Geometry>

#include <string>
#include <cmath>
#include <vector>

class UR5eHybridVS
{
public:
    UR5eHybridVS(ros::NodeHandle &nh)
        : nh_(nh),
          it_(nh_),
          target_detected_(false),
          target_lost_count_(0),
          desired_features_set_(false),
          first_run_(true)
    {
        // === Parameters ===
        nh_.param<std::string>("image_topic", image_topic_,
                               std::string("/myur5e/wrist_camera/wrist_image_raw"));
        nh_.param<std::string>("servo_topic", servo_topic_,
                               std::string("/servo_server/delta_twist_cmds"));
        nh_.param<std::string>("command_frame", command_frame_,
                               std::string("camera_link"));

        // Camera intrinsics
        nh_.param<double>("cam_px", px_, 600.0);
        nh_.param<double>("cam_py", py_, 600.0);
        nh_.param<double>("cam_u0", u0_, 320.0);
        nh_.param<double>("cam_v0", v0_, 240.0);

        // Hybrid VS parameters
        nh_.param<double>("lambda", lambda_, 0.3);           // Main gain
        nh_.param<double>("lambda_rot", lambda_rot_, 0.5);   // Rotation gain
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

        // Recovery and convergence parameters
        nh_.param<int>("max_lost_frames", max_lost_frames_, 10);
        nh_.param<double>("convergence_threshold", convergence_threshold_, 0.01);

        // Initialize ViSP camera parameters
        cam_.initPersProjWithoutDistortion(px_, py_, u0_, v0_);

        // Desired features: image center and desired depth
        x_des_ = 0.0;  // Normalized image coordinate (image center)
        y_des_ = 0.0;
        Z_des_ = desired_distance_;

        // Subscribers and publishers
        image_sub_ = it_.subscribe(image_topic_, 1, &UR5eHybridVS::imageCb, this);
        twist_pub_ = nh_.advertise<geometry_msgs::TwistStamped>(servo_topic_, 1);
        error_pub_ = nh_.advertise<std_msgs::Float64MultiArray>("/hybrid_vs/error", 10);

        ROS_INFO("============================================");
        ROS_INFO("[Hybrid 2.5D VS] Initialized");
        ROS_INFO("  lambda=%.2f, lambda_rot=%.2f", lambda_, lambda_rot_);
        ROS_INFO("  desired_distance=%.3fm, cube_size=%.3fm", desired_distance_, cube_size_);
        ROS_INFO("  max_vel=%.2f m/s, max_rot_vel=%.2f rad/s", max_vel_, max_rot_vel_);
        ROS_INFO("  Subscribing to: %s", image_topic_.c_str());
        ROS_INFO("============================================");
    }

private:
    // === ROS ===
    ros::NodeHandle nh_;
    image_transport::ImageTransport it_;
    image_transport::Subscriber image_sub_;
    ros::Publisher twist_pub_;
    ros::Publisher error_pub_;
    std::string image_topic_;
    std::string servo_topic_;
    std::string command_frame_;

    // === Camera parameters (ViSP) ===
    vpCameraParameters cam_;
    double px_, py_, u0_, v0_;

    // === Hybrid VS parameters ===
    double lambda_;
    double lambda_rot_;
    double max_vel_;
    double max_rot_vel_;
    double cube_size_;
    double desired_distance_;
    double convergence_threshold_;

    // === Desired features ===
    double x_des_, y_des_;  // Normalized image coordinates
    double Z_des_;          // Desired depth
    bool desired_features_set_;

    // === Current features ===
    double x_cur_, y_cur_;  // Current normalized coordinates
    double Z_cur_;          // Current depth

    // === HSV threshold params ===
    int h_low1_, h_high1_;
    int h_low2_, h_high2_;
    int s_min_, v_min_;
    double min_area_;

    // === State ===
    bool target_detected_;
    int target_lost_count_;
    int max_lost_frames_;
    bool first_run_;

    // === Corner tracking for homography ===
    std::vector<cv::Point2f> desired_corners_;
    std::vector<cv::Point2f> current_corners_;

private:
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

    void handleTargetLost()
    {
        target_lost_count_++;
        if (target_lost_count_ > max_lost_frames_) {
            if (target_detected_) {
                ROS_WARN("[Hybrid VS] Target lost!");
                target_detected_ = false;
            }
            publishZeroTwist();
        }
    }

    void imageCb(const sensor_msgs::ImageConstPtr &msg)
    {
        // 1. Convert ROS Image -> OpenCV BGR
        cv::Mat bgr;
        try {
            bgr = cv_bridge::toCvShare(msg, "bgr8")->image.clone();
        } catch (const cv_bridge::Exception &e) {
            ROS_ERROR_THROTTLE(1.0, "[Hybrid VS] cv_bridge error: %s", e.what());
            handleTargetLost();
            return;
        }

        if (bgr.empty()) {
            ROS_WARN_THROTTLE(1.0, "[Hybrid VS] Empty image.");
            handleTargetLost();
            return;
        }

        // 2. Detect red cube and get bounding box corners
        cv::Point2d centroid;
        double area;
        cv::RotatedRect bbox;
        bool detected = detectRedCube(bgr, centroid, area, bbox);

        if (!detected) {
            handleTargetLost();
            return;
        }

        // Target found - reset lost counter
        target_detected_ = true;
        target_lost_count_ = 0;

        // 3. Estimate current features
        estimateFeatures(centroid, area, bbox);

        // 4. Compute hybrid control law and publish velocity
        computeAndPublishVelocity();
    }

    bool detectRedCube(const cv::Mat& bgr, cv::Point2d& centroid, double& area, 
                       cv::RotatedRect& bbox)
    {
        // BGR -> HSV
        cv::Mat hsv;
        cv::cvtColor(bgr, hsv, cv::COLOR_BGR2HSV);

        // Threshold red (two hue ranges)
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

        // Get bounding box for rotation estimation
        bbox = cv::minAreaRect(contours[maxIdx]);

        // Extract corners
        cv::Point2f corners[4];
        bbox.points(corners);
        current_corners_.clear();
        for (int i = 0; i < 4; i++) {
            current_corners_.push_back(corners[i]);
        }

        // Set desired corners if first detection
        if (!desired_features_set_ || desired_corners_.empty()) {
            // Desired corners: centered square at image center
            double half_size = std::sqrt(area) / 2.0;  // Approximate
            double cx = u0_;
            double cy = v0_;
            desired_corners_.clear();
            desired_corners_.push_back(cv::Point2f(cx - half_size, cy - half_size));
            desired_corners_.push_back(cv::Point2f(cx + half_size, cy - half_size));
            desired_corners_.push_back(cv::Point2f(cx + half_size, cy + half_size));
            desired_corners_.push_back(cv::Point2f(cx - half_size, cy + half_size));
            desired_features_set_ = true;
        }

        return true;
    }

    void estimateFeatures(const cv::Point2d& centroid, double area, const cv::RotatedRect& bbox)
    {
        // === Current normalized image coordinates ===
        x_cur_ = (centroid.x - u0_) / px_;
        y_cur_ = (centroid.y - v0_) / py_;

        // === Estimate depth from blob area ===
        // area ≈ (cube_size * f / Z)^2  =>  Z = cube_size * f / sqrt(area)
        double f = px_;  // focal length in pixels
        Z_cur_ = cube_size_ * f / std::sqrt(area);
        Z_cur_ = std::max(0.1, std::min(Z_cur_, 1.5));  // Clamp
    }

    Eigen::Vector3d estimateRotationError()
    {
        // Estimate rotation using the bounding box angle
        // For a simple cube, we can use the angle of the rotated rect
        // More sophisticated: use homography decomposition
        
        // Simple approach: assume no rotation for now (cube is axis-aligned)
        // The depth and XY centering are the main goals
        // θu = 0 (no rotation error)
        
        // If you have 4 corners, you can estimate homography:
        if (current_corners_.size() == 4 && desired_corners_.size() == 4) {
            try {
                cv::Mat H = cv::findHomography(desired_corners_, current_corners_);
                
                if (!H.empty()) {
                    // Decompose homography to get rotation
                    // H = K * (R + t*n'/d) * K^(-1)
                    // For planar object, we can extract R
                    
                    cv::Mat K = (cv::Mat_<double>(3, 3) << px_, 0, u0_,
                                                           0, py_, v0_,
                                                           0, 0, 1);
                    
                    std::vector<cv::Mat> Rs, Ts, normals;
                    int solutions = cv::decomposeHomographyMat(H, K, Rs, Ts, normals);
                    
                    if (solutions > 0) {
                        // Select first valid solution (typically the one with positive Z)
                        cv::Mat R = Rs[0];
                        
                        // Convert to Eigen and extract axis-angle
                        Eigen::Matrix3d R_eigen;
                        for (int i = 0; i < 3; i++)
                            for (int j = 0; j < 3; j++)
                                R_eigen(i, j) = R.at<double>(i, j);
                        
                        Eigen::AngleAxisd aa(R_eigen);
                        return aa.angle() * aa.axis();
                    }
                }
            } catch (...) {
                // Homography failed, return zero rotation
            }
        }
        
        // Default: no rotation error (for simple tracking)
        return Eigen::Vector3d::Zero();
    }

    void computeAndPublishVelocity()
    {
        // ============================================================
        // Simplified Hybrid 2½D Visual Servo Control Law
        // ============================================================
        // 
        // Following the WORKING IBVS approach with added depth control
        // 
        // In camera_link frame (same as optical frame for your setup):
        //   X = right, Y = down, Z = forward
        //
        // Classic IBVS control: v = -lambda * error
        // When target is RIGHT of center (x > 0), move LEFT (vx < 0)
        // When target is BELOW center (y > 0), move UP (vy < 0)
        // When target is TOO FAR (Z > Z_des), move FORWARD (vz > 0)
        // ============================================================

        double x = x_cur_;  // Normalized image coordinate
        double y = y_cur_;
        double Z = Z_cur_;  // Estimated depth

        // === Feature errors ===
        // x_des_ = 0 (image center), y_des_ = 0
        double e_x = x - x_des_;                    // Positive when target is right of center
        double e_y = y - y_des_;                    // Positive when target is below center
        double e_z = Z - Z_des_;                    // Positive when target is too far
        
        // Also compute log ratio for reference
        double e_log_z = std::log(Z / Z_des_);
        
        Eigen::Vector3d e_t(e_x, e_y, e_log_z);

        // === Rotation error (θu) - skip for now as cube has no orientation ===
        Eigen::Vector3d theta_u = Eigen::Vector3d::Zero();

        // === SIMPLE IBVS-STYLE CONTROL (like the working IBVS node) ===
        // v = lambda * e  (flipped for wrist_3=3.14 rotation)
        // vz = lambda * e_z    (for depth)
        
        // Use direct error without Z multiplication for faster response
        // Signs flipped because wrist_3=3.14 rotates camera 180°
        double vx = lambda_ * e_x;    // FLIPPED for wrist_3=3.14
        double vy = lambda_ * e_y;    // FLIPPED for wrist_3=3.14
        
        // Depth control: e_z = Z - Z_des
        // If Z < Z_des (too close), e_z < 0, need vz < 0 (move back)
        // If Z > Z_des (too far), e_z > 0, need vz > 0 (move forward)
        // So: vz = lambda * e_z (positive feedback for depth)
        double vz = lambda_ * e_z;  // Full gain for depth control
        
        // === No rotation for simple cube tracking ===
        double wx = 0.0, wy = 0.0, wz = 0.0;

        // === Saturate velocities ===
        vx = clamp(vx, max_vel_);
        vy = clamp(vy, max_vel_);
        vz = clamp(vz, max_vel_);

        // === Check convergence ===
        // Use actual errors: e_x, e_y in normalized image coords, e_z in meters
        double error_norm = std::sqrt(e_x*e_x + e_y*e_y + e_z*e_z);
        if (error_norm < convergence_threshold_) {
            ROS_INFO("[Hybrid VS] *** CONVERGED! *** error_norm=%.4f (threshold=%.4f)", 
                     error_norm, convergence_threshold_);
            ROS_INFO("[Hybrid VS] Final: x=%.3f y=%.3f Z=%.3f (target Z=%.3f)", x, y, Z, Z_des_);
            publishZeroTwist();
            publishError(e_t, theta_u, Eigen::Vector3d(0, 0, 0), Eigen::Vector3d(0, 0, 0));
            return;
        }

        // === Publish velocity command (directly in camera_link frame) ===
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

        // === Publish error for plotting ===
        publishError(e_t, theta_u, Eigen::Vector3d(vx, vy, vz), Eigen::Vector3d(wx, wy, wz));

        // === Log status ===
        ROS_INFO_THROTTLE(0.5,
            "[Hybrid VS] x=%.3f y=%.3f Z=%.3f(%.3f) e=(%.3f,%.3f,%.3f) v=(%.4f,%.4f,%.4f) ||e||=%.4f",
            x, y, Z, Z_des_,
            e_x, e_y, e_log_z,
            vx, vy, vz,
            error_norm);
    }

    void publishError(const Eigen::Vector3d& e_t, const Eigen::Vector3d& theta_u,
                      const Eigen::Vector3d& v_c, const Eigen::Vector3d& omega_c)
    {
        std_msgs::Float64MultiArray msg;
        msg.data.resize(12);
        // Translation error (normalized image + log depth)
        msg.data[0] = e_t(0);       // e_x
        msg.data[1] = e_t(1);       // e_y
        msg.data[2] = e_t(2);       // e_log_z
        // Rotation error (θu)
        msg.data[3] = theta_u(0);
        msg.data[4] = theta_u(1);
        msg.data[5] = theta_u(2);
        // Translation velocity
        msg.data[6] = v_c(0);
        msg.data[7] = v_c(1);
        msg.data[8] = v_c(2);
        // Rotation velocity
        msg.data[9] = omega_c(0);
        msg.data[10] = omega_c(1);
        msg.data[11] = omega_c(2);
        error_pub_.publish(msg);
    }
};

int main(int argc, char **argv)
{
    ros::init(argc, argv, "ur5e_hybrid_vs_node");
    ros::NodeHandle nh("~");
    
    UR5eHybridVS node(nh);
    
    ros::spin();
    return 0;
}
