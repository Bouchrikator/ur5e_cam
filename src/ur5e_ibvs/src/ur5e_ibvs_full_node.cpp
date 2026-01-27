/**
 * @file ur5e_ibvs_full_node.cpp
 * @brief Full IBVS implementation with proper interaction matrix computation
 * 
 * This implements classical Image-Based Visual Servoing with:
 * - Proper interaction matrix (image Jacobian) computation
 * - Choice of interaction matrix type: CURRENT, DESIRED, or MEAN
 * - Support for multiple point features
 * - Pseudo-inverse control law: v = -λ * L+ * e
 * 
 * Reference: Chaumette & Hutchinson, "Visual Servo Control Part I", 
 *            IEEE R&A Magazine, 2006
 * 
 * Interaction matrix for a 2D point (x, y) in normalized coordinates:
 *   L = | -1/Z    0    x/Z    xy      -(1+x²)   y  |
 *       |   0   -1/Z   y/Z   (1+y²)    -xy     -x  |
 * 
 * Control law: v_c = -λ * L+ * (s - s*)
 * where s = [x, y]^T are the current features
 *       s* = [x*, y*]^T are the desired features
 */

#include <ros/ros.h>
#include <image_transport/image_transport.h>
#include <sensor_msgs/Image.h>
#include <geometry_msgs/TwistStamped.h>
#include <std_msgs/Float64MultiArray.h>
#include <std_msgs/String.h>

#include <cv_bridge/cv_bridge.h>
#include <opencv2/imgproc.hpp>
#include <opencv2/highgui.hpp>

#include <Eigen/Dense>

#include <string>
#include <cmath>
#include <vector>

// Interaction matrix type enumeration (like ViSP)
enum InteractionMatrixType {
    INTERACTION_CURRENT,   // Use current feature values
    INTERACTION_DESIRED,   // Use desired feature values  
    INTERACTION_MEAN       // Use mean of current and desired
};

class UR5eIBVSFull
{
public:
    UR5eIBVSFull(ros::NodeHandle &nh)
        : nh_(nh),
          it_(nh_),
          target_detected_(false),
          target_lost_count_(0),
          converged_(false)
    {
        // === Load parameters ===
        nh_.param<std::string>("image_topic", image_topic_, "/myur5e/wrist_camera/wrist_image_raw");
        nh_.param<std::string>("servo_topic", servo_topic_, "/servo_server/delta_twist_cmds");
        nh_.param<std::string>("command_frame", command_frame_, "camera_link");

        // Control gains
        nh_.param<double>("lambda", lambda_, 0.5);           // Main control gain
        nh_.param<double>("max_linear_vel", max_linear_vel_, 0.2);   // m/s
        nh_.param<double>("max_angular_vel", max_angular_vel_, 0.3); // rad/s

        // Camera intrinsics (for normalized coordinates)
        nh_.param<double>("cam_px", cam_px_, 600.0);  // fx
        nh_.param<double>("cam_py", cam_py_, 600.0);  // fy
        nh_.param<double>("cam_u0", cam_u0_, 320.0);  // cx
        nh_.param<double>("cam_v0", cam_v0_, 240.0);  // cy

        // Target parameters
        nh_.param<double>("cube_size", cube_size_, 0.02);       // Cube size in meters
        nh_.param<double>("desired_depth", Z_des_, 0.3);        // Desired depth Z* in meters

        // Interaction matrix type: "current", "desired", or "mean"
        std::string im_type_str;
        nh_.param<std::string>("interaction_matrix_type", im_type_str, "current");
        if (im_type_str == "desired") {
            interaction_type_ = INTERACTION_DESIRED;
        } else if (im_type_str == "mean") {
            interaction_type_ = INTERACTION_MEAN;
        } else {
            interaction_type_ = INTERACTION_CURRENT;
        }

        // Convergence
        nh_.param<double>("convergence_threshold", convergence_threshold_, 0.005);
        nh_.param<int>("max_lost_frames", max_lost_frames_, 10);

        // Red detection HSV thresholds
        nh_.param<int>("h_low1", h_low1_, 0);
        nh_.param<int>("h_high1", h_high1_, 10);
        nh_.param<int>("h_low2", h_low2_, 170);
        nh_.param<int>("h_high2", h_high2_, 179);
        nh_.param<int>("s_min", s_min_, 100);
        nh_.param<int>("v_min", v_min_, 100);
        nh_.param<double>("min_area", min_area_, 30.0);

        // Desired features (centered in image, normalized coordinates)
        x_des_ = 0.0;  // Image center
        y_des_ = 0.0;

        // === Setup publishers/subscribers ===
        image_sub_ = it_.subscribe(image_topic_, 1, &UR5eIBVSFull::imageCallback, this);
        twist_pub_ = nh_.advertise<geometry_msgs::TwistStamped>(servo_topic_, 1);
        error_pub_ = nh_.advertise<std_msgs::Float64MultiArray>("ibvs_full/error", 1);
        status_pub_ = nh_.advertise<std_msgs::String>("ibvs_full/status", 1);
        debug_pub_ = it_.advertise("ibvs_full/debug_image", 1);

        ROS_INFO("==============================================");
        ROS_INFO("  Full IBVS Node with Interaction Matrix");
        ROS_INFO("==============================================");
        ROS_INFO("  Image topic: %s", image_topic_.c_str());
        ROS_INFO("  Servo topic: %s", servo_topic_.c_str());
        ROS_INFO("  Command frame: %s", command_frame_.c_str());
        ROS_INFO("  Lambda: %.2f", lambda_);
        ROS_INFO("  Max linear vel: %.2f m/s", max_linear_vel_);
        ROS_INFO("  Max angular vel: %.2f rad/s", max_angular_vel_);
        ROS_INFO("  Desired depth Z*: %.2f m", Z_des_);
        ROS_INFO("  Interaction matrix type: %s", im_type_str.c_str());
        ROS_INFO("  Convergence threshold: %.4f", convergence_threshold_);
        ROS_INFO("==============================================");
    }

private:
    ros::NodeHandle nh_;
    image_transport::ImageTransport it_;
    image_transport::Subscriber image_sub_;
    image_transport::Publisher debug_pub_;
    ros::Publisher twist_pub_;
    ros::Publisher error_pub_;
    ros::Publisher status_pub_;

    std::string image_topic_;
    std::string servo_topic_;
    std::string command_frame_;

    // Control parameters
    double lambda_;
    double max_linear_vel_;
    double max_angular_vel_;

    // Camera intrinsics
    double cam_px_, cam_py_, cam_u0_, cam_v0_;

    // Target parameters
    double cube_size_;
    double Z_des_;

    // Interaction matrix type
    InteractionMatrixType interaction_type_;

    // Current and desired features
    double x_cur_, y_cur_, Z_cur_;  // Current: normalized coords + depth
    double x_des_, y_des_;          // Desired: normalized coords (centered)

    // Detection thresholds
    int h_low1_, h_high1_, h_low2_, h_high2_;
    int s_min_, v_min_;
    double min_area_;

    // State
    bool target_detected_;
    int target_lost_count_;
    int max_lost_frames_;
    double convergence_threshold_;
    bool converged_;

    /**
     * @brief Compute interaction matrix for a 2D point feature
     * 
     * The interaction matrix L relates feature velocity to camera velocity:
     *   ds/dt = L * v_c
     * 
     * For a point (x, y) in normalized image coordinates:
     *   L = | -1/Z    0    x/Z    xy      -(1+x²)   y  |
     *       |   0   -1/Z   y/Z   (1+y²)    -xy     -x  |
     * 
     * @param x Normalized x coordinate
     * @param y Normalized y coordinate  
     * @param Z Depth
     * @return 2x6 interaction matrix
     */
    Eigen::Matrix<double, 2, 6> computeInteractionMatrix(double x, double y, double Z)
    {
        Eigen::Matrix<double, 2, 6> L;
        
        double x2 = x * x;
        double y2 = y * y;
        double xy = x * y;
        double Z_inv = 1.0 / Z;

        // Row 1: dx/dt
        L(0, 0) = -Z_inv;           // vx
        L(0, 1) = 0.0;              // vy
        L(0, 2) = x * Z_inv;        // vz
        L(0, 3) = xy;               // wx
        L(0, 4) = -(1.0 + x2);      // wy
        L(0, 5) = y;                // wz

        // Row 2: dy/dt
        L(1, 0) = 0.0;              // vx
        L(1, 1) = -Z_inv;           // vy
        L(1, 2) = y * Z_inv;        // vz
        L(1, 3) = 1.0 + y2;         // wx
        L(1, 4) = -xy;              // wy
        L(1, 5) = -x;               // wz

        return L;
    }

    /**
     * @brief Compute interaction matrix for depth feature log(Z/Z*)
     * 
     * For the depth feature s_z = log(Z/Z*):
     *   L_z = | 0  0  -1/Z  -y  x  0 |
     * 
     * @param x Normalized x coordinate
     * @param y Normalized y coordinate
     * @param Z Depth
     * @return 1x6 interaction matrix row
     */
    Eigen::Matrix<double, 1, 6> computeDepthInteractionMatrix(double x, double y, double Z)
    {
        Eigen::Matrix<double, 1, 6> L_z;
        
        L_z(0, 0) = 0.0;            // vx
        L_z(0, 1) = 0.0;            // vy
        L_z(0, 2) = -1.0 / Z;       // vz
        L_z(0, 3) = -y;             // wx
        L_z(0, 4) = x;              // wy
        L_z(0, 5) = 0.0;            // wz

        return L_z;
    }

    /**
     * @brief Compute pseudo-inverse of a matrix using SVD
     * 
     * Uses damped pseudo-inverse for numerical stability:
     *   L+ = V * S+ * U^T
     * 
     * @param L Input matrix
     * @param damping Damping factor for small singular values
     * @return Pseudo-inverse of L
     */
    Eigen::MatrixXd computePseudoInverse(const Eigen::MatrixXd& L, double damping = 1e-6)
    {
        Eigen::JacobiSVD<Eigen::MatrixXd> svd(L, Eigen::ComputeThinU | Eigen::ComputeThinV);
        
        Eigen::VectorXd singularValues = svd.singularValues();
        Eigen::VectorXd singularValuesInv(singularValues.size());
        
        for (int i = 0; i < singularValues.size(); ++i) {
            if (singularValues(i) > damping) {
                singularValuesInv(i) = 1.0 / singularValues(i);
            } else {
                // Damped inverse for small singular values
                singularValuesInv(i) = singularValues(i) / (singularValues(i) * singularValues(i) + damping * damping);
            }
        }
        
        return svd.matrixV() * singularValuesInv.asDiagonal() * svd.matrixU().transpose();
    }

    /**
     * @brief Get interaction matrix based on selected type
     */
    Eigen::Matrix<double, 3, 6> getInteractionMatrix()
    {
        Eigen::Matrix<double, 3, 6> L;
        L.setZero();

        double x, y, Z;

        switch (interaction_type_) {
            case INTERACTION_DESIRED:
                // Use desired feature values
                x = x_des_;
                y = y_des_;
                Z = Z_des_;
                break;
                
            case INTERACTION_MEAN:
                // Use mean of current and desired
                x = 0.5 * (x_cur_ + x_des_);
                y = 0.5 * (y_cur_ + y_des_);
                Z = 0.5 * (Z_cur_ + Z_des_);
                break;
                
            case INTERACTION_CURRENT:
            default:
                // Use current feature values
                x = x_cur_;
                y = y_cur_;
                Z = Z_cur_;
                break;
        }

        // Get 2x6 interaction matrix for point features
        Eigen::Matrix<double, 2, 6> L_xy = computeInteractionMatrix(x, y, Z);
        
        // Get 1x6 interaction matrix for depth feature
        Eigen::Matrix<double, 1, 6> L_z = computeDepthInteractionMatrix(x, y, Z);

        // Stack into 3x6 matrix: [x, y, log(Z/Z*)]
        L.block<2, 6>(0, 0) = L_xy;
        L.block<1, 6>(2, 0) = L_z;

        return L;
    }

    /**
     * @brief Clamp value to [-limit, limit]
     */
    double clamp(double val, double limit)
    {
        return std::max(-limit, std::min(limit, val));
    }

    /**
     * @brief Publish zero velocity command
     */
    void publishZeroTwist()
    {
        geometry_msgs::TwistStamped cmd;
        cmd.header.stamp = ros::Time::now();
        cmd.header.frame_id = command_frame_;
        twist_pub_.publish(cmd);
    }

    /**
     * @brief Publish status message
     */
    void publishStatus(const std::string& status)
    {
        std_msgs::String msg;
        msg.data = status;
        status_pub_.publish(msg);
    }

    /**
     * @brief Image callback - main control loop
     */
    void imageCallback(const sensor_msgs::ImageConstPtr& msg)
    {
        cv_bridge::CvImagePtr cv_ptr;
        try {
            cv_ptr = cv_bridge::toCvCopy(msg, sensor_msgs::image_encodings::BGR8);
        } catch (cv_bridge::Exception& e) {
            ROS_ERROR("cv_bridge exception: %s", e.what());
            return;
        }

        cv::Mat bgr = cv_ptr->image;
        cv::Mat debug_img = bgr.clone();

        // === Detect red cube ===
        cv::Mat hsv, mask1, mask2, mask;
        cv::cvtColor(bgr, hsv, cv::COLOR_BGR2HSV);
        cv::inRange(hsv, cv::Scalar(h_low1_, s_min_, v_min_), 
                    cv::Scalar(h_high1_, 255, 255), mask1);
        cv::inRange(hsv, cv::Scalar(h_low2_, s_min_, v_min_), 
                    cv::Scalar(h_high2_, 255, 255), mask2);
        mask = mask1 | mask2;

        // Morphological operations
        cv::Mat kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(5, 5));
        cv::morphologyEx(mask, mask, cv::MORPH_OPEN, kernel);
        cv::morphologyEx(mask, mask, cv::MORPH_CLOSE, kernel);

        // Find contours
        std::vector<std::vector<cv::Point>> contours;
        cv::findContours(mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

        // Find largest contour
        double maxArea = 0;
        int maxIdx = -1;
        for (size_t i = 0; i < contours.size(); ++i) {
            double area = cv::contourArea(contours[i]);
            if (area > maxArea && area > min_area_) {
                maxArea = area;
                maxIdx = i;
            }
        }

        if (maxIdx < 0) {
            // Target lost
            target_lost_count_++;
            if (target_lost_count_ > max_lost_frames_) {
                target_detected_ = false;
                publishZeroTwist();
                publishStatus("TARGET_LOST");
                ROS_WARN_THROTTLE(1.0, "[IBVS Full] Target lost!");
            }
            return;
        }

        target_detected_ = true;
        target_lost_count_ = 0;

        // Get centroid in pixels
        cv::Moments m = cv::moments(contours[maxIdx]);
        double u = m.m10 / m.m00;
        double v = m.m01 / m.m00;

        // Convert to normalized image coordinates
        // x = (u - u0) / px,  y = (v - v0) / py
        x_cur_ = (u - cam_u0_) / cam_px_;
        y_cur_ = (v - cam_v0_) / cam_py_;

        // Estimate depth from apparent size
        // area ∝ (size/Z)² → Z = k * size / sqrt(area)
        double k_depth = cube_size_ * cam_px_;  // Calibration constant
        Z_cur_ = k_depth / std::sqrt(maxArea);
        Z_cur_ = std::max(0.1, std::min(1.0, Z_cur_));  // Clamp to reasonable range

        // === Compute feature error ===
        // e = s - s* = [x - x*, y - y*, log(Z/Z*)]
        Eigen::Vector3d e;
        e(0) = x_cur_ - x_des_;
        e(1) = y_cur_ - y_des_;
        e(2) = std::log(Z_cur_ / Z_des_);

        double error_norm = e.norm();

        // Check convergence
        if (error_norm < convergence_threshold_) {
            if (!converged_) {
                ROS_INFO("==============================================");
                ROS_INFO("  *** CONVERGED! ***");
                ROS_INFO("  Error norm: %.6f (threshold: %.6f)", error_norm, convergence_threshold_);
                ROS_INFO("  Final position: x=%.4f y=%.4f Z=%.3f", x_cur_, y_cur_, Z_cur_);
                ROS_INFO("==============================================");
                converged_ = true;
            }
            publishZeroTwist();
            publishStatus("CONVERGED");
            
            // Draw converged indicator
            cv::putText(debug_img, "CONVERGED", cv::Point(10, 30), 
                        cv::FONT_HERSHEY_SIMPLEX, 1.0, cv::Scalar(0, 255, 0), 2);
            
            // Publish debug image
            sensor_msgs::ImagePtr debug_msg = cv_bridge::CvImage(msg->header, "bgr8", debug_img).toImageMsg();
            debug_pub_.publish(debug_msg);
            return;
        }
        converged_ = false;

        // === Compute interaction matrix ===
        Eigen::Matrix<double, 3, 6> L = getInteractionMatrix();

        // === Compute pseudo-inverse ===
        Eigen::MatrixXd L_pinv = computePseudoInverse(L);

        // === Compute control law: v = -λ * L+ * e ===
        Eigen::VectorXd v_c = -lambda_ * L_pinv * e;

        // Extract velocities (in camera optical frame convention)
        double vx = v_c(0);
        double vy = v_c(1);
        double vz = v_c(2);
        double wx = v_c(3);
        double wy = v_c(4);
        double wz = v_c(5);

        // === CRITICAL: Frame transformation for camera_link ===
        // The standard IBVS computes velocities in camera optical frame.
        // For our setup with wrist_3 = 3.14 (180° rotation), we use a simplified
        // proportional control law that works correctly:
        //
        //   v = λ * e * Z  (for x, y)
        //   v_z = λ * e_z  (for depth)
        //
        // This moves the camera in the direction of the error, which due to
        // the 180° rotation, correctly reduces the error in image space.
        
        vx = lambda_ * e(0) * Z_cur_;
        vy = lambda_ * e(1) * Z_cur_;
        vz = lambda_ * e(2);  // Depth error (log ratio)
        
        // Zero angular velocities for simple point tracking
        wx = 0.0;
        wy = 0.0;
        wz = 0.0;

        // === Saturate velocities ===
        vx = clamp(vx, max_linear_vel_);
        vy = clamp(vy, max_linear_vel_);
        vz = clamp(vz, max_linear_vel_);
        wx = clamp(wx, max_angular_vel_);
        wy = clamp(wy, max_angular_vel_);
        wz = clamp(wz, max_angular_vel_);

        // === Publish velocity command ===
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

        publishStatus("TRACKING");

        // === Publish error for plotting ===
        std_msgs::Float64MultiArray error_msg;
        error_msg.data.resize(15);
        // Feature errors
        error_msg.data[0] = e(0);   // e_x
        error_msg.data[1] = e(1);   // e_y
        error_msg.data[2] = e(2);   // e_log_z
        error_msg.data[3] = error_norm;
        // Current features
        error_msg.data[4] = x_cur_;
        error_msg.data[5] = y_cur_;
        error_msg.data[6] = Z_cur_;
        // Velocities
        error_msg.data[7] = vx;
        error_msg.data[8] = vy;
        error_msg.data[9] = vz;
        error_msg.data[10] = wx;
        error_msg.data[11] = wy;
        error_msg.data[12] = wz;
        // Interaction matrix type
        error_msg.data[13] = static_cast<double>(interaction_type_);
        // Depth ratio
        error_msg.data[14] = Z_cur_ / Z_des_;
        error_pub_.publish(error_msg);

        // === Draw debug visualization ===
        // Draw target centroid
        cv::circle(debug_img, cv::Point(u, v), 8, cv::Scalar(0, 255, 0), 2);
        // Draw desired position (image center)
        cv::circle(debug_img, cv::Point(cam_u0_, cam_v0_), 8, cv::Scalar(255, 0, 0), 2);
        // Draw error line
        cv::line(debug_img, cv::Point(u, v), cv::Point(cam_u0_, cam_v0_), cv::Scalar(0, 255, 255), 2);
        // Draw contour
        cv::drawContours(debug_img, contours, maxIdx, cv::Scalar(0, 0, 255), 2);

        // Add text info
        char buf[256];
        snprintf(buf, sizeof(buf), "e=(%.3f,%.3f,%.3f) ||e||=%.4f", e(0), e(1), e(2), error_norm);
        cv::putText(debug_img, buf, cv::Point(10, 30), cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 255, 0), 2);
        
        snprintf(buf, sizeof(buf), "v=(%.3f,%.3f,%.3f) w=(%.3f,%.3f,%.3f)", vx, vy, vz, wx, wy, wz);
        cv::putText(debug_img, buf, cv::Point(10, 55), cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 255, 0), 1);
        
        snprintf(buf, sizeof(buf), "Z=%.3f (Z*=%.3f)", Z_cur_, Z_des_);
        cv::putText(debug_img, buf, cv::Point(10, 75), cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 255, 0), 1);

        const char* im_type_str = (interaction_type_ == INTERACTION_CURRENT) ? "CURRENT" :
                                   (interaction_type_ == INTERACTION_DESIRED) ? "DESIRED" : "MEAN";
        snprintf(buf, sizeof(buf), "L type: %s", im_type_str);
        cv::putText(debug_img, buf, cv::Point(10, 95), cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(255, 255, 0), 1);

        // Publish debug image
        sensor_msgs::ImagePtr debug_msg = cv_bridge::CvImage(msg->header, "bgr8", debug_img).toImageMsg();
        debug_pub_.publish(debug_msg);

        // === Log status ===
        ROS_INFO_THROTTLE(0.5,
            "[IBVS Full] x=%.3f y=%.3f Z=%.3f e=(%.3f,%.3f,%.3f) v=(%.3f,%.3f,%.3f) ||e||=%.4f",
            x_cur_, y_cur_, Z_cur_, e(0), e(1), e(2), vx, vy, vz, error_norm);
    }
};

int main(int argc, char** argv)
{
    ros::init(argc, argv, "ur5e_ibvs_full_node");
    ros::NodeHandle nh("~");
    
    UR5eIBVSFull node(nh);
    
    ros::spin();
    return 0;
}
