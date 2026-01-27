/**
 * @file ur5e_ibvs_visp_node.cpp
 * @brief 4-point IBVS using ViSP library for contour detection and visual servoing
 * 
 * Uses ViSP's findContours, autoThreshold, and vpServo for visual servoing
 */

#include <ros/ros.h>
#include <sensor_msgs/Image.h>
#include <geometry_msgs/TwistStamped.h>
#include <cv_bridge/cv_bridge.h>
#include <image_transport/image_transport.h>

// ViSP includes (for visual servoing only) - use flat visp/ includes for ROS ViSP
#include <visp/vpImage.h>
#include <visp/vpImageConvert.h>
#include <visp/vpPixelMeterConversion.h>
#include <visp/vpCameraParameters.h>
#include <visp/vpHomogeneousMatrix.h>
#include <visp/vpPoint.h>
#include <visp/vpFeaturePoint.h>
#include <visp/vpServo.h>

// OpenCV for image processing and contour detection
#include <opencv2/opencv.hpp>

#include <algorithm>  // for std::next_permutation
#include <limits>     // for std::numeric_limits

// Note: ROS ViSP 3.5.0 does not use namespaces by default

class ViSPIBVSNode
{
public:
    ViSPIBVSNode()
    {
        ros::NodeHandle nh;
        ros::NodeHandle pnh("~");
        
        // Camera parameters
        double px = 554.254691191187;
        double py = 554.254691191187;
        double u0 = 320.5;
        double v0 = 240.5;
        cam_.initPersProjWithoutDistortion(px, py, u0, v0);
        
        // Cube parameters
        cube_size_ = 0.05;  // 5cm cube
        Z_est_ = 0.5;       // Estimated depth
        
        // Velocity limits
        v_max_ = 0.3;
        w_max_ = 0.5;
        
        // Lambda gain
        lambda_ = 0.5;
        
        // Initialize visual servoing task
        initServoTask();
        
        // Publishers and subscribers
        image_transport::ImageTransport it(nh);
        image_sub_ = it.subscribe("/myur5e/wrist_camera/wrist_image_raw", 1, &ViSPIBVSNode::imageCallback, this);
        vel_pub_ = nh.advertise<geometry_msgs::TwistStamped>("/servo_server/delta_twist_cmds", 1);
        debug_pub_ = it.advertise("/ibvs/debug_image", 1);
        
        ROS_INFO("ViSP IBVS Node initialized");
        ROS_INFO("Camera params: px=%.2f, py=%.2f, u0=%.2f, v0=%.2f", px, py, u0, v0);
    }
    
private:
    // ViSP camera parameters
    vpCameraParameters cam_;
    
    // Visual servoing task
    vpServo task_;
    
    // Current and desired features (4 points)
    vpFeaturePoint s_cur_[4];
    vpFeaturePoint s_des_[4];
    
    // Cube parameters
    double cube_size_;
    double Z_est_;
    
    // Velocity limits
    double v_max_;
    double w_max_;
    double lambda_;
    
    // ROS
    image_transport::Subscriber image_sub_;
    image_transport::Publisher debug_pub_;
    ros::Publisher vel_pub_;
    
    // Previous corners for temporal tracking
    std::vector<cv::Point2f> prev_corners_;
    bool first_detection_ = true;
    
    void initServoTask()
    {
        // Configure task
        task_.setServo(vpServo::EYEINHAND_CAMERA);
        task_.setInteractionMatrixType(vpServo::CURRENT);
        task_.setLambda(lambda_);
        
        // Define desired features (centered in image)
        double half_size = cube_size_ / 2.0;
        double x, y;
        
        // Desired corners in normalized image coordinates
        // Order: top-left, top-right, bottom-right, bottom-left
        double corners_3d[4][2] = {
            {-half_size, -half_size},  // top-left
            { half_size, -half_size},  // top-right
            { half_size,  half_size},  // bottom-right
            {-half_size,  half_size}   // bottom-left
        };
        
        for (int i = 0; i < 4; i++)
        {
            // Project 3D point to normalized coordinates at Z_est
            x = corners_3d[i][0] / Z_est_;
            y = corners_3d[i][1] / Z_est_;
            
            s_des_[i].buildFrom(x, y, Z_est_);
            s_cur_[i].buildFrom(x, y, Z_est_);  // Initialize current same as desired
            
            task_.addFeature(s_cur_[i], s_des_[i]);
        }
        
        ROS_INFO("Servo task initialized with 4 point features");
    }
    
    std::vector<cv::Point2f> detectCubeCorners(const cv::Mat& bgr_image, cv::Mat& debug_image)
    {
        std::vector<cv::Point2f> corners;
        debug_image = bgr_image.clone();
        
        // Convert to HSV for red detection
        cv::Mat hsv;
        cv::cvtColor(bgr_image, hsv, cv::COLOR_BGR2HSV);
        
        // Create red mask (two ranges for red hue)
        cv::Mat mask1, mask2, red_mask;
        cv::inRange(hsv, cv::Scalar(0, 100, 100), cv::Scalar(10, 255, 255), mask1);
        cv::inRange(hsv, cv::Scalar(160, 100, 100), cv::Scalar(180, 255, 255), mask2);
        red_mask = mask1 | mask2;
        
        // Morphological operations
        cv::Mat kernel = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(5, 5));
        cv::morphologyEx(red_mask, red_mask, cv::MORPH_CLOSE, kernel);
        cv::morphologyEx(red_mask, red_mask, cv::MORPH_OPEN, kernel);
        
        // Use OpenCV contour detection
        std::vector<std::vector<cv::Point>> contours;
        cv::findContours(red_mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
        
        if (contours.empty())
        {
            ROS_WARN_THROTTLE(1.0, "No contours found");
            return corners;
        }
        
        // Find largest contour
        int largest_idx = -1;
        double largest_area = 0;
        
        for (size_t i = 0; i < contours.size(); i++)
        {
            double area = cv::contourArea(contours[i]);
            if (area > largest_area && area > 500)  // Min area threshold
            {
                largest_area = area;
                largest_idx = i;
            }
        }
        
        if (largest_idx < 0)
        {
            ROS_WARN_THROTTLE(1.0, "No valid contour found");
            return corners;
        }
        
        // Convert largest contour to Point2f
        std::vector<cv::Point2f> cv_contour_f;
        for (const auto& pt : contours[largest_idx])
        {
            cv_contour_f.push_back(cv::Point2f(pt.x, pt.y));
        }
        
        // Get minimum area rectangle
        cv::RotatedRect rect = cv::minAreaRect(cv_contour_f);
        cv::Point2f rect_corners[4];
        rect.points(rect_corners);
        
        // On first detection: match corners to closest desired positions
        // On subsequent frames: use temporal tracking only to maintain consistency
        if (first_detection_)
        {
            // Initial match to desired positions (locks in one of 4 symmetric solutions)
            corners = matchCornersToDesired(rect_corners);
            ROS_INFO("Initial corner assignment locked");
        }
        else if (!prev_corners_.empty())
        {
            // For subsequent frames, use temporal matching from rect_corners directly
            // This maintains the initial assignment without re-matching to desired
            std::vector<cv::Point2f> rect_corners_vec(rect_corners, rect_corners + 4);
            corners = matchCornersTemporal(rect_corners_vec);
        }
        else
        {
            // Fallback
            corners = matchCornersToDesired(rect_corners);
        }
        
        // Draw debug info
        for (int i = 0; i < 4; i++)
        {
            cv::line(debug_image, rect_corners[i], rect_corners[(i+1)%4], cv::Scalar(0, 255, 0), 2);
            cv::circle(debug_image, corners[i], 8, cv::Scalar(0, 0, 255), -1);
            cv::putText(debug_image, std::to_string(i), corners[i] + cv::Point2f(10, 10),
                       cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(255, 255, 0), 2);
        }
        
        // Draw center
        cv::circle(debug_image, rect.center, 5, cv::Scalar(255, 0, 255), -1);
        
        // Update previous corners
        prev_corners_ = corners;
        first_detection_ = false;
        
        return corners;
    }
    
    // Get desired corner positions in pixel coordinates
    std::vector<cv::Point2f> getDesiredPixelPositions()
    {
        std::vector<cv::Point2f> desired_pixels(4);
        for (int i = 0; i < 4; i++)
        {
            double x_des = s_des_[i].get_x();
            double y_des = s_des_[i].get_y();
            double u = x_des * cam_.get_px() + cam_.get_u0();
            double v = y_des * cam_.get_py() + cam_.get_v0();
            desired_pixels[i] = cv::Point2f(u, v);
        }
        return desired_pixels;
    }
    
    // Match detected corners to desired corners using minimum cost assignment
    // This finds the optimal permutation that minimizes total distance
    std::vector<cv::Point2f> matchCornersToDesired(cv::Point2f* corners)
    {
        std::vector<cv::Point2f> desired_pixels = getDesiredPixelPositions();
        std::vector<cv::Point2f> matched(4);
        
        // Brute force check all 24 permutations and find minimum cost
        std::vector<int> indices = {0, 1, 2, 3};
        float best_cost = std::numeric_limits<float>::max();
        std::vector<int> best_perm = indices;
        
        do {
            float cost = 0;
            for (int i = 0; i < 4; i++)
            {
                float dx = corners[indices[i]].x - desired_pixels[i].x;
                float dy = corners[indices[i]].y - desired_pixels[i].y;
                cost += dx*dx + dy*dy;
            }
            
            if (cost < best_cost)
            {
                best_cost = cost;
                best_perm = indices;
            }
        } while (std::next_permutation(indices.begin(), indices.end()));
        
        // Apply best permutation
        for (int i = 0; i < 4; i++)
        {
            matched[i] = corners[best_perm[i]];
        }
        
        ROS_DEBUG("Matched corners with cost: %.2f", best_cost);
        return matched;
    }
    
    std::vector<cv::Point2f> matchCornersTemporal(const std::vector<cv::Point2f>& current)
    {
        if (prev_corners_.size() != 4 || current.size() != 4)
            return current;
        
        // Try all 4 rotations of current corners and find best match
        std::vector<cv::Point2f> best_match = current;
        float best_cost = std::numeric_limits<float>::max();
        
        for (int rot = 0; rot < 4; rot++)
        {
            float cost = 0;
            for (int i = 0; i < 4; i++)
            {
                int idx = (i + rot) % 4;
                float dx = current[idx].x - prev_corners_[i].x;
                float dy = current[idx].y - prev_corners_[i].y;
                cost += dx*dx + dy*dy;
            }
            
            if (cost < best_cost)
            {
                best_cost = cost;
                best_match.clear();
                for (int i = 0; i < 4; i++)
                {
                    best_match.push_back(current[(i + rot) % 4]);
                }
            }
        }
        
        // Only accept if cost is reasonable (not too large jump)
        if (best_cost > 10000)  // ~100 pixels per corner
        {
            ROS_WARN("Large corner motion detected, resetting tracking");
            first_detection_ = true;
            return current;
        }
        
        return best_match;
    }
    
    void imageCallback(const sensor_msgs::ImageConstPtr& msg)
    {
        cv_bridge::CvImagePtr cv_ptr;
        try
        {
            cv_ptr = cv_bridge::toCvCopy(msg, sensor_msgs::image_encodings::BGR8);
        }
        catch (cv_bridge::Exception& e)
        {
            ROS_ERROR("cv_bridge exception: %s", e.what());
            return;
        }
        
        cv::Mat debug_image;
        std::vector<cv::Point2f> corners = detectCubeCorners(cv_ptr->image, debug_image);
        
        if (corners.size() != 4)
        {
            // Stop robot if no detection
            geometry_msgs::TwistStamped stop_cmd;
            stop_cmd.header.stamp = msg->header.stamp;
            stop_cmd.header.frame_id = "camera_link";
            vel_pub_.publish(stop_cmd);
            
            // Publish debug image
            if (debug_pub_.getNumSubscribers() > 0)
            {
                sensor_msgs::ImagePtr debug_msg = cv_bridge::CvImage(msg->header, "bgr8", debug_image).toImageMsg();
                debug_pub_.publish(debug_msg);
            }
            return;
        }
        
        // Update current features
        for (int i = 0; i < 4; i++)
        {
            double x, y;
            vpPixelMeterConversion::convertPoint(cam_, corners[i].x, corners[i].y, x, y);
            s_cur_[i].set_xyZ(x, y, Z_est_);
        }
        
        // Compute control law
        vpColVector v = task_.computeControlLaw();
        
        // Get error for debugging
        double error = task_.getError().sumSquare();
        
        // Create velocity command
        geometry_msgs::TwistStamped cmd;
        cmd.header.stamp = msg->header.stamp;
        cmd.header.frame_id = "camera_link";
        
        // Apply velocity limits
        cmd.twist.linear.x = std::max(-v_max_, std::min(v_max_, v[0]));
        cmd.twist.linear.y = std::max(-v_max_, std::min(v_max_, v[1]));
        cmd.twist.linear.z = std::max(-v_max_, std::min(v_max_, v[2]));
        cmd.twist.angular.x = std::max(-w_max_, std::min(w_max_, v[3]));
        cmd.twist.angular.y = std::max(-w_max_, std::min(w_max_, v[4]));
        // For symmetric square target, don't control wz - any rotation is valid
        // This prevents the oscillation issue caused by corner ordering ambiguity
        cmd.twist.angular.z = 0.0;
        
        vel_pub_.publish(cmd);
        
        // Debug output
        ROS_INFO_THROTTLE(0.5, "Error: %.4f | vx: %.3f, vy: %.3f, vz: %.3f, wx: %.3f, wy: %.3f, wz: %.3f",
                         error, cmd.twist.linear.x, cmd.twist.linear.y, cmd.twist.linear.z,
                         cmd.twist.angular.x, cmd.twist.angular.y, cmd.twist.angular.z);
        
        // Draw feature points on debug image
        cv::Point2f img_center(320, 240);
        for (int i = 0; i < 4; i++)
        {
            // Get desired position in pixels
            double u_des, v_des;
            double x_des = s_des_[i].get_x();
            double y_des = s_des_[i].get_y();
            u_des = x_des * cam_.get_px() + cam_.get_u0();
            v_des = y_des * cam_.get_py() + cam_.get_v0();
            
            cv::circle(debug_image, cv::Point2f(u_des, v_des), 6, cv::Scalar(255, 0, 0), 2);
            cv::line(debug_image, corners[i], cv::Point2f(u_des, v_des), cv::Scalar(0, 255, 255), 1);
        }
        
        // Draw error text
        char error_text[50];
        snprintf(error_text, sizeof(error_text), "Error: %.4f", error);
        cv::putText(debug_image, error_text, cv::Point(10, 30), cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(0, 255, 0), 2);
        
        // Publish debug image
        if (debug_pub_.getNumSubscribers() > 0)
        {
            sensor_msgs::ImagePtr debug_msg = cv_bridge::CvImage(msg->header, "bgr8", debug_image).toImageMsg();
            debug_pub_.publish(debug_msg);
        }
    }
};

int main(int argc, char** argv)
{
    ros::init(argc, argv, "ur5e_ibvs_visp_node");
    ViSPIBVSNode node;
    ros::spin();
    return 0;
}
