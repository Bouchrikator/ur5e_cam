/**
 * @file ur5e_ibvs_apriltag_node.cpp
 * @brief 4-Point IBVS using AprilTag corners for robust asymmetric detection
 * 
 * AprilTag provides:
 * - Robust detection even with partial occlusion
 * - Consistent corner ordering (no 90° ambiguity like with squares)
 * - Built-in pose estimation (though we use corners for IBVS)
 * 
 * This node subscribes to apriltag_ros detections and uses the 4 corners
 * for classical 4-point IBVS control.
 */

#include <ros/ros.h>
#include <image_transport/image_transport.h>
#include <sensor_msgs/Image.h>
#include <geometry_msgs/TwistStamped.h>
#include <std_msgs/Float64MultiArray.h>
#include <sensor_msgs/CameraInfo.h>
#include <apriltag_ros/AprilTagDetectionArray.h>

#include <cv_bridge/cv_bridge.h>
#include <opencv2/imgproc.hpp>
#include <opencv2/highgui.hpp>

#include <Eigen/Dense>

#include <string>
#include <cmath>
#include <vector>
#include <mutex>

/**
 * @brief Structure to hold a 2D point feature with depth
 */
struct PointFeature {
    double x;      // Normalized x coordinate
    double y;      // Normalized y coordinate
    double Z;      // Depth
    double u;      // Pixel x coordinate
    double v;      // Pixel y coordinate
};

class UR5eIBVSAprilTag
{
public:
    UR5eIBVSAprilTag(ros::NodeHandle &nh)
        : nh_(nh),
          it_(nh_),
          target_detected_(false),
          target_lost_count_(0),
          converged_(false),
            prev_velocity_(Eigen::Matrix<double, 6, 1>::Zero()),
            velocity_initialized_(false),
            use_camera_info_(true),
            camera_info_ok_(false),
            tag_frame_y_down_(true)
    {
        // === Load parameters ===
        nh_.param<std::string>("image_topic", image_topic_, "/myur5e/wrist_camera/wrist_image_raw");
        nh_.param<std::string>("tag_detections_topic", tag_topic_, "/tag_detections");
        nh_.param<std::string>("servo_topic", servo_topic_, "/servo_server/delta_twist_cmds");
        nh_.param<std::string>("command_frame", command_frame_, "camera_link");
        nh_.param<std::string>("camera_info_topic", camera_info_topic_, "/camera/color/camera_info");

        // Target tag ID
        nh_.param<int>("target_tag_id", target_tag_id_, 0);

        // Control gains
        nh_.param<double>("lambda", lambda_, 0.3);
        nh_.param<double>("max_linear_vel", max_linear_vel_, 0.05);
        nh_.param<double>("max_angular_vel", max_angular_vel_, 0.1);

        // Camera intrinsics
        nh_.param<double>("cam_fx", cam_fx_, 554.254691);
        nh_.param<double>("cam_fy", cam_fy_, 554.254691);
        nh_.param<double>("cam_cx", cam_cx_, 320.5);
        nh_.param<double>("cam_cy", cam_cy_, 240.5);
        nh_.param<bool>("use_camera_info", use_camera_info_, true);

        // Tag parameters
        nh_.param<double>("tag_size", tag_size_, 0.05);      // Tag size in meters
        nh_.param<double>("desired_depth", Z_des_, 0.4);     // Desired depth Z* in meters
        nh_.param<bool>("tag_frame_y_down", tag_frame_y_down_, true);

        // Convergence
        nh_.param<double>("convergence_threshold", convergence_threshold_, 0.02);
        nh_.param<int>("max_lost_frames", max_lost_frames_, 15);

        // Velocity filtering
        nh_.param<double>("velocity_filter_alpha", velocity_filter_alpha_, 0.2);

        // Initialize desired features (4 corners centered in image)
        initializeDesiredFeatures();

        // === Setup publishers/subscribers ===
        tag_sub_ = nh_.subscribe(tag_topic_, 1, &UR5eIBVSAprilTag::tagCallback, this);
        image_sub_ = it_.subscribe(image_topic_, 1, &UR5eIBVSAprilTag::imageCallback, this);
        if (use_camera_info_) {
            camera_info_sub_ = nh_.subscribe(camera_info_topic_, 1, &UR5eIBVSAprilTag::cameraInfoCallback, this);
        }
        twist_pub_ = nh_.advertise<geometry_msgs::TwistStamped>(servo_topic_, 1);
        error_pub_ = nh_.advertise<std_msgs::Float64MultiArray>("ibvs_apriltag/error", 1);
        debug_pub_ = it_.advertise("ibvs_apriltag/debug_image", 1);

        ROS_INFO("==============================================");
        ROS_INFO("  AprilTag 4-Point IBVS Node");
        ROS_INFO("==============================================");
        ROS_INFO("  Tag detections: %s", tag_topic_.c_str());
        ROS_INFO("  Target tag ID: %d", target_tag_id_);
        ROS_INFO("  Servo topic: %s", servo_topic_.c_str());
        ROS_INFO("  Lambda: %.2f", lambda_);
        ROS_INFO("  Tag size: %.3f m", tag_size_);
        ROS_INFO("  Desired depth Z*: %.2f m", Z_des_);
        ROS_INFO("  Use camera_info: %s", use_camera_info_ ? "true" : "false");
        ROS_INFO("  Tag frame y-down: %s", tag_frame_y_down_ ? "true" : "false");
        ROS_INFO("==============================================");
    }

private:
    ros::NodeHandle nh_;
    image_transport::ImageTransport it_;
    ros::Subscriber tag_sub_;
    image_transport::Subscriber image_sub_;
    ros::Subscriber camera_info_sub_;
    image_transport::Publisher debug_pub_;
    ros::Publisher twist_pub_;
    ros::Publisher error_pub_;

    std::string image_topic_;
    std::string tag_topic_;
    std::string servo_topic_;
    std::string command_frame_;
    std::string camera_info_topic_;

    int target_tag_id_;

    // Control parameters
    double lambda_;
    double max_linear_vel_;
    double max_angular_vel_;

    // Camera intrinsics
    double cam_fx_, cam_fy_, cam_cx_, cam_cy_;

    // Tag parameters
    double tag_size_;
    double Z_des_;

    // Camera info
    bool use_camera_info_;
    bool camera_info_ok_;
    bool tag_frame_y_down_;

    // Current and desired features (4 points each)
    std::vector<PointFeature> features_cur_;
    std::vector<PointFeature> features_des_;

    // State
    bool target_detected_;
    int target_lost_count_;
    int max_lost_frames_;
    double convergence_threshold_;
    bool converged_;

    // Velocity filtering
    Eigen::Matrix<double, 6, 1> prev_velocity_;
    bool velocity_initialized_;
    double velocity_filter_alpha_;

    // Latest image for debug visualization
    cv::Mat latest_image_;
    std::mutex image_mutex_;

    // Latest tag corners
    std::vector<cv::Point2f> latest_corners_;
    double latest_depth_;
    std::mutex tag_mutex_;

    /**
     * @brief Initialize desired features (4 corners of centered tag)
     */
    void initializeDesiredFeatures()
    {
        features_des_.clear();
        features_des_.resize(4);

        // Calculate the apparent size of the tag at desired depth
        // s_pixels = tag_size * focal_length / Z
        double s_pixels = tag_size_ * cam_fx_ / Z_des_;
        double half_s = s_pixels / 2.0;

        // AprilTag corner order: bottom-left, bottom-right, top-right, top-left
        // We want them centered in the image
        double u_corners[4] = {
            cam_cx_ - half_s,  // bottom-left
            cam_cx_ + half_s,  // bottom-right
            cam_cx_ + half_s,  // top-right
            cam_cx_ - half_s   // top-left
        };
        double v_corners[4] = {
            cam_cy_ + half_s,  // bottom-left
            cam_cy_ + half_s,  // bottom-right
            cam_cy_ - half_s,  // top-right
            cam_cy_ - half_s   // top-left
        };

        for (int i = 0; i < 4; ++i) {
            features_des_[i].u = u_corners[i];
            features_des_[i].v = v_corners[i];
            features_des_[i].x = (u_corners[i] - cam_cx_) / cam_fx_;
            features_des_[i].y = (v_corners[i] - cam_cy_) / cam_fy_;
            features_des_[i].Z = Z_des_;
        }

        ROS_INFO("Desired features (4 corners at Z*=%.2fm):", Z_des_);
        for (int i = 0; i < 4; ++i) {
            ROS_INFO("  P%d: (%.3f, %.3f) norm, (%.1f, %.1f) px", 
                     i+1, features_des_[i].x, features_des_[i].y,
                     features_des_[i].u, features_des_[i].v);
        }
    }

    /**
     * @brief Camera info callback to update intrinsics
     */
    void cameraInfoCallback(const sensor_msgs::CameraInfoConstPtr& msg)
    {
        if (msg->K[0] <= 0.0 || msg->K[4] <= 0.0) {
            ROS_WARN_THROTTLE(5.0, "Invalid camera intrinsics in CameraInfo");
            return;
        }

        cam_fx_ = msg->K[0];
        cam_fy_ = msg->K[4];
        cam_cx_ = msg->K[2];
        cam_cy_ = msg->K[5];

        if (!camera_info_ok_) {
            camera_info_ok_ = true;
            ROS_INFO("Camera intrinsics updated from CameraInfo: fx=%.2f fy=%.2f cx=%.2f cy=%.2f",
                     cam_fx_, cam_fy_, cam_cx_, cam_cy_);
        }

        // Recompute desired features using the updated intrinsics
        initializeDesiredFeatures();
    }

    /**
     * @brief Compute 2x6 interaction matrix for a single point feature
     */
    Eigen::Matrix<double, 2, 6> computePointInteractionMatrix(double x, double y, double Z)
    {
        Eigen::Matrix<double, 2, 6> L;
        
        double Z_inv = 1.0 / Z;
        double x2 = x * x;
        double y2 = y * y;
        double xy = x * y;

        // Row 1: dx/dt
        L(0, 0) = -Z_inv;
        L(0, 1) = 0.0;
        L(0, 2) = x * Z_inv;
        L(0, 3) = xy;
        L(0, 4) = -(1.0 + x2);
        L(0, 5) = y;

        // Row 2: dy/dt
        L(1, 0) = 0.0;
        L(1, 1) = -Z_inv;
        L(1, 2) = y * Z_inv;
        L(1, 3) = 1.0 + y2;
        L(1, 4) = -xy;
        L(1, 5) = -x;

        return L;
    }

    /**
     * @brief Build the full 8x6 interaction matrix from 4 points
     */
    Eigen::Matrix<double, 8, 6> buildFullInteractionMatrix(const std::vector<PointFeature>& features)
    {
        Eigen::Matrix<double, 8, 6> L;
        
        for (int i = 0; i < 4; ++i) {
            Eigen::Matrix<double, 2, 6> Li = computePointInteractionMatrix(
                features[i].x, features[i].y, features[i].Z);
            L.block<2, 6>(i * 2, 0) = Li;
        }
        
        return L;
    }

    /**
     * @brief Compute pseudo-inverse using SVD with damping
     */
    Eigen::MatrixXd computePseudoInverse(const Eigen::MatrixXd& L, double damping = 0.01)
    {
        Eigen::JacobiSVD<Eigen::MatrixXd> svd(L, Eigen::ComputeThinU | Eigen::ComputeThinV);
        
        Eigen::VectorXd singularValues = svd.singularValues();
        Eigen::VectorXd singularValuesInv(singularValues.size());
        
        for (int i = 0; i < singularValues.size(); ++i) {
            double sigma = singularValues(i);
            singularValuesInv(i) = sigma / (sigma * sigma + damping * damping);
        }
        
        return svd.matrixV() * singularValuesInv.asDiagonal() * svd.matrixU().transpose();
    }

    /**
     * @brief Apply low-pass filter to velocity command
     */
    Eigen::Matrix<double, 6, 1> filterVelocity(const Eigen::Matrix<double, 6, 1>& v_new)
    {
        if (!velocity_initialized_) {
            prev_velocity_ = v_new;
            velocity_initialized_ = true;
            return v_new;
        }
        
        Eigen::Matrix<double, 6, 1> v_filtered = 
            velocity_filter_alpha_ * v_new + (1.0 - velocity_filter_alpha_) * prev_velocity_;
        prev_velocity_ = v_filtered;
        return v_filtered;
    }

    /**
     * @brief Compute error vector e = s - s*
     */
    Eigen::Matrix<double, 8, 1> computeError()
    {
        Eigen::Matrix<double, 8, 1> e;
        
        for (int i = 0; i < 4; ++i) {
            e(i * 2)     = features_cur_[i].x - features_des_[i].x;
            e(i * 2 + 1) = features_cur_[i].y - features_des_[i].y;
        }
        
        return e;
    }

    static double clamp(double x, double limit)
    {
        return std::max(-limit, std::min(x, limit));
    }

    void publishZeroTwist()
    {
        geometry_msgs::TwistStamped cmd;
        cmd.header.stamp = ros::Time::now();
        cmd.header.frame_id = command_frame_;
        twist_pub_.publish(cmd);
    }

    /**
     * @brief Callback for AprilTag detections
     */
    void tagCallback(const apriltag_ros::AprilTagDetectionArray::ConstPtr& msg)
    {
        // Find our target tag
        for (const auto& detection : msg->detections) {
            if (detection.id.size() > 0 && detection.id[0] == target_tag_id_) {
                
                // Get depth from pose (Z component of translation)
                double Z = detection.pose.pose.pose.position.z;
                if (Z < 0.05 || Z > 3.0) {
                    ROS_WARN_THROTTLE(1.0, "Invalid depth from AprilTag: %.3f", Z);
                    continue;
                }

                // Extract corners from the detection
                // apriltag_ros doesn't directly expose corners, so we compute them
                // from the pose and tag size
                std::vector<cv::Point2f> corners = computeCornersFromPose(detection, Z);
                
                if (corners.size() == 4) {
                    std::lock_guard<std::mutex> lock(tag_mutex_);
                    latest_corners_ = corners;
                    latest_depth_ = Z;
                    target_detected_ = true;
                    target_lost_count_ = 0;
                    
                    // Update current features
                    updateCurrentFeatures(corners, Z);
                    
                    // Run IBVS control
                    runIBVSControl();
                }
                return;
            }
        }

        // Tag not found
        target_lost_count_++;
        if (target_lost_count_ > max_lost_frames_) {
            if (target_detected_) {
                ROS_WARN("AprilTag %d lost!", target_tag_id_);
                target_detected_ = false;
            }
            publishZeroTwist();
        }
    }

    /**
     * @brief Compute tag corners from pose
     * 
     * AprilTag corner order: bottom-left, bottom-right, top-right, top-left
     * (counter-clockwise starting from bottom-left)
     */
    std::vector<cv::Point2f> computeCornersFromPose(
        const apriltag_ros::AprilTagDetection& detection, double Z)
    {
        std::vector<cv::Point2f> corners(4);
        
        // Get tag center in camera frame
        double tx = detection.pose.pose.pose.position.x;
        double ty = detection.pose.pose.pose.position.y;
        double tz = detection.pose.pose.pose.position.z;

        // Get quaternion
        double qx = detection.pose.pose.pose.orientation.x;
        double qy = detection.pose.pose.pose.orientation.y;
        double qz = detection.pose.pose.pose.orientation.z;
        double qw = detection.pose.pose.pose.orientation.w;

        // Convert quaternion to rotation matrix
        Eigen::Quaterniond q(qw, qx, qy, qz);
        Eigen::Matrix3d R = q.toRotationMatrix();

        // Half tag size
        double half_s = tag_size_ / 2.0;

        // Corner positions in tag frame (counter-clockwise from bottom-left)
        // Tag frame: X right, Y down (apriltag_ros default), Z out of tag
        Eigen::Vector3d corners_tag[4];
        if (tag_frame_y_down_) {
            corners_tag[0] = Eigen::Vector3d(-half_s,  half_s, 0);  // bottom-left
            corners_tag[1] = Eigen::Vector3d( half_s,  half_s, 0);  // bottom-right
            corners_tag[2] = Eigen::Vector3d( half_s, -half_s, 0);  // top-right
            corners_tag[3] = Eigen::Vector3d(-half_s, -half_s, 0);  // top-left
        } else {
            corners_tag[0] = Eigen::Vector3d(-half_s, -half_s, 0);  // bottom-left
            corners_tag[1] = Eigen::Vector3d( half_s, -half_s, 0);  // bottom-right
            corners_tag[2] = Eigen::Vector3d( half_s,  half_s, 0);  // top-right
            corners_tag[3] = Eigen::Vector3d(-half_s,  half_s, 0);  // top-left
        }

        // Transform corners to camera frame and project
        for (int i = 0; i < 4; ++i) {
            Eigen::Vector3d p_cam = R * corners_tag[i] + Eigen::Vector3d(tx, ty, tz);
            
            // Project to image plane
            double u = cam_fx_ * p_cam.x() / p_cam.z() + cam_cx_;
            double v = cam_fy_ * p_cam.y() / p_cam.z() + cam_cy_;
            
            corners[i] = cv::Point2f(u, v);
        }

        return corners;
    }

    /**
     * @brief Update current features from detected corners
     */
    void updateCurrentFeatures(const std::vector<cv::Point2f>& corners, double Z)
    {
        features_cur_.resize(4);

        for (int i = 0; i < 4; ++i) {
            features_cur_[i].u = corners[i].x;
            features_cur_[i].v = corners[i].y;
            features_cur_[i].x = (corners[i].x - cam_cx_) / cam_fx_;
            features_cur_[i].y = (corners[i].y - cam_cy_) / cam_fy_;
            features_cur_[i].Z = Z;
        }
    }

    /**
     * @brief Run IBVS control law
     */
    void runIBVSControl()
    {
        if (features_cur_.size() != 4) return;

        // Compute error vector (8x1)
        Eigen::Matrix<double, 8, 1> e = computeError();
        double error_norm = e.norm();

        // Check convergence
        if (error_norm < convergence_threshold_) {
            if (!converged_) {
                ROS_INFO("=== CONVERGED! Error norm: %.4f ===", error_norm);
                converged_ = true;
            }
            publishZeroTwist();
            return;
        }
        converged_ = false;

        // Get 8x6 interaction matrix (using current features)
        Eigen::Matrix<double, 8, 6> L = buildFullInteractionMatrix(features_cur_);

        // Compute pseudo-inverse with damping
        Eigen::MatrixXd L_pinv = computePseudoInverse(L, 0.01);

        // IBVS Control Law: v = -λ * L+ * e
        Eigen::Matrix<double, 6, 1> v_raw = -lambda_ * L_pinv * e;

        // Apply low-pass filter
        Eigen::Matrix<double, 6, 1> v = filterVelocity(v_raw);

        // Apply velocity limits
        v(0) = clamp(v(0), max_linear_vel_);
        v(1) = clamp(v(1), max_linear_vel_);
        v(2) = clamp(v(2), max_linear_vel_);
        v(3) = clamp(v(3), max_angular_vel_);
        v(4) = clamp(v(4), max_angular_vel_);
        v(5) = clamp(v(5), max_angular_vel_);

        // Publish velocity command
        geometry_msgs::TwistStamped cmd;
        cmd.header.stamp = ros::Time::now();
        cmd.header.frame_id = command_frame_;
        cmd.twist.linear.x = v(0);
        cmd.twist.linear.y = v(1);
        cmd.twist.linear.z = v(2);
        cmd.twist.angular.x = v(3);
        cmd.twist.angular.y = v(4);
        cmd.twist.angular.z = v(5);
        twist_pub_.publish(cmd);

        // Publish error
        std_msgs::Float64MultiArray error_msg;
        error_msg.data.resize(10);
        for (int i = 0; i < 8; ++i) {
            error_msg.data[i] = e(i);
        }
        error_msg.data[8] = error_norm;
        error_msg.data[9] = features_cur_[0].Z;
        error_pub_.publish(error_msg);

        ROS_INFO_THROTTLE(0.5, "[AprilTag-IBVS] ||e||=%.4f, Z=%.3fm, lin=(%.3f,%.3f,%.3f), ang=(%.3f,%.3f,%.3f)", 
                          error_norm, features_cur_[0].Z, v(0), v(1), v(2), v(3), v(4), v(5));
    }

    /**
     * @brief Image callback for debug visualization
     */
    void imageCallback(const sensor_msgs::ImageConstPtr& msg)
    {
        try {
            cv::Mat bgr = cv_bridge::toCvShare(msg, "bgr8")->image.clone();
            
            std::lock_guard<std::mutex> lock(image_mutex_);
            latest_image_ = bgr;
            
            // Publish debug image if we have corners
            publishDebugImage();
        } catch (const cv_bridge::Exception& e) {
            ROS_ERROR_THROTTLE(1.0, "cv_bridge error: %s", e.what());
        }
    }

    /**
     * @brief Publish debug visualization image
     */
    void publishDebugImage()
    {
        if (latest_image_.empty()) return;

        cv::Mat debug = latest_image_.clone();
        
        std::lock_guard<std::mutex> lock(tag_mutex_);
        
        // Draw current corners (green)
        if (latest_corners_.size() == 4) {
            for (int i = 0; i < 4; ++i) {
                cv::circle(debug, latest_corners_[i], 8, cv::Scalar(0, 255, 0), -1);
                cv::putText(debug, std::to_string(i+1), 
                            cv::Point(latest_corners_[i].x + 10, latest_corners_[i].y), 
                            cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 255, 0), 2);
                
                // Draw lines
                cv::line(debug, latest_corners_[i], latest_corners_[(i+1)%4], 
                         cv::Scalar(0, 255, 0), 2);
            }
        }

        // Draw desired corners (yellow)
        for (int i = 0; i < 4; ++i) {
            cv::Point2f des_pt(features_des_[i].u, features_des_[i].v);
            cv::circle(debug, des_pt, 8, cv::Scalar(0, 255, 255), 2);
            
            cv::Point2f p2(features_des_[(i+1)%4].u, features_des_[(i+1)%4].v);
            cv::line(debug, des_pt, p2, cv::Scalar(0, 255, 255), 2);
        }

        // Status text
        cv::putText(debug, "AprilTag IBVS", cv::Point(10, 25), 
                    cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(255, 255, 255), 2);
        
        std::string status = target_detected_ ? (converged_ ? "CONVERGED" : "TRACKING") : "SEARCHING";
        cv::Scalar status_color = converged_ ? cv::Scalar(0, 255, 0) : 
                                  (target_detected_ ? cv::Scalar(0, 165, 255) : cv::Scalar(0, 0, 255));
        cv::putText(debug, status, cv::Point(10, 50), 
                    cv::FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2);

        if (target_detected_ && features_cur_.size() == 4) {
            char buf[100];
            Eigen::Matrix<double, 8, 1> e = computeError();
            snprintf(buf, sizeof(buf), "||e|| = %.4f", e.norm());
            cv::putText(debug, buf, cv::Point(10, 75), 
                        cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(255, 255, 255), 1);
            
            snprintf(buf, sizeof(buf), "Z = %.3f m", latest_depth_);
            cv::putText(debug, buf, cv::Point(10, 95), 
                        cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(255, 255, 255), 1);
        }

        sensor_msgs::ImagePtr debug_msg = cv_bridge::CvImage(
            std_msgs::Header(), "bgr8", debug).toImageMsg();
        debug_pub_.publish(debug_msg);
    }
};

int main(int argc, char** argv)
{
    ros::init(argc, argv, "ur5e_ibvs_apriltag_node");
    ros::NodeHandle nh("~");
    
    UR5eIBVSAprilTag node(nh);
    
    ros::spin();
    return 0;
}
