/**
 * @file ur5e_ibvs_simple_node.cpp
 * @brief Simple 4-point IBVS following ViSP tutorial structure
 * 
 * Uses visp_tracker pose to project cube corners for robust IBVS
 * Based on: https://visp-doc.inria.fr/doxygen/visp-daily/tutorial-ibvs.html
 */

#include <ros/ros.h>
#include <geometry_msgs/TransformStamped.h>
#include <geometry_msgs/TwistStamped.h>

// ViSP includes
#include <visp/vpPoint.h>
#include <visp/vpFeaturePoint.h>
#include <visp/vpFeatureBuilder.h>
#include <visp/vpServo.h>
#include <visp/vpCameraParameters.h>
#include <visp/vpHomogeneousMatrix.h>
#include <visp/vpTranslationVector.h>
#include <visp/vpQuaternionVector.h>

class SimpleIBVSNode
{
public:
    SimpleIBVSNode()
    {
        ros::NodeHandle nh;
        ros::NodeHandle pnh("~");
        
        // Get parameters
        pnh.param("lambda", lambda_, 0.5);
        pnh.param("cube_size", cube_size_, 0.05);  // 5cm cube
        pnh.param("desired_distance", Z_des_, 0.3);  // 30cm desired distance
        
        // Camera parameters (from your camera)
        cam_.initPersProjWithoutDistortion(890.441, 890.441, 320.5, 240.5);
        
        // Define the 4 corner points of the cube top face (in object frame)
        // Order: top-left, top-right, bottom-right, bottom-left
        double half = cube_size_ / 2.0;
        point_[0].setWorldCoordinates(-half, -half, half);  // corner 0
        point_[1].setWorldCoordinates( half, -half, half);  // corner 1
        point_[2].setWorldCoordinates( half,  half, half);  // corner 2
        point_[3].setWorldCoordinates(-half,  half, half);  // corner 3
        
        // Initialize visual servo task (following tutorial)
        task_.setServo(vpServo::EYEINHAND_CAMERA);
        task_.setInteractionMatrixType(vpServo::CURRENT);
        task_.setLambda(lambda_);
        
        // Create desired features (cube centered at Z_des_)
        vpHomogeneousMatrix cdMo(0, 0, Z_des_, 0, 0, 0);  // Desired pose: centered, at Z_des
        
        for (int i = 0; i < 4; i++)
        {
            // Project point in desired camera frame
            point_[i].track(cdMo);
            vpFeatureBuilder::create(pd_[i], point_[i]);
            
            // Initialize current features same as desired (will be updated)
            vpFeatureBuilder::create(p_[i], point_[i]);
            
            // Add feature pair to task
            task_.addFeature(p_[i], pd_[i]);
        }
        
        // Publishers and subscribers
        pose_sub_ = nh.subscribe("/object_position", 1, &SimpleIBVSNode::poseCallback, this);
        vel_pub_ = nh.advertise<geometry_msgs::TwistStamped>("/servo_server/delta_twist_cmds", 1);
        
        ROS_INFO("Simple IBVS Node initialized");
        ROS_INFO("  Lambda: %.2f", lambda_);
        ROS_INFO("  Cube size: %.3f m", cube_size_);
        ROS_INFO("  Desired distance: %.2f m", Z_des_);
        ROS_INFO("Waiting for /object_position from visp_tracker...");
    }
    
    ~SimpleIBVSNode()
    {
        task_.kill();
    }

private:
    // Visual servo task
    vpServo task_;
    
    // Camera parameters
    vpCameraParameters cam_;
    
    // 4 3D points (cube corners)
    vpPoint point_[4];
    
    // Current and desired features
    vpFeaturePoint p_[4];   // current
    vpFeaturePoint pd_[4];  // desired
    
    // Parameters
    double lambda_;
    double cube_size_;
    double Z_des_;
    
    // ROS
    ros::Subscriber pose_sub_;
    ros::Publisher vel_pub_;
    
    void poseCallback(const geometry_msgs::TransformStamped::ConstPtr& msg)
    {
        // Convert ROS transform to ViSP homogeneous matrix (cMo)
        vpHomogeneousMatrix cMo;
        
        vpTranslationVector t(
            msg->transform.translation.x,
            msg->transform.translation.y,
            msg->transform.translation.z
        );
        
        vpQuaternionVector q(
            msg->transform.rotation.x,
            msg->transform.rotation.y,
            msg->transform.rotation.z,
            msg->transform.rotation.w
        );
        
        cMo.buildFrom(t, q);
        
        // Update current features by projecting 3D points
        // (Following tutorial: tutorial-ibvs-4pts.cpp)
        for (int i = 0; i < 4; i++)
        {
            // Project point in current camera frame
            point_[i].track(cMo);
            
            // Update current visual feature
            vpFeatureBuilder::create(p_[i], point_[i]);
        }
        
        // Compute control law: v = -lambda * L+ * e
        vpColVector v = task_.computeControlLaw();
        
        // Get error for logging
        vpColVector error = task_.getError();
        double error_norm = error.sumSquare();
        
        // Publish velocity command
        geometry_msgs::TwistStamped twist_msg;
        twist_msg.header.stamp = ros::Time::now();
        twist_msg.header.frame_id = "tool0";
        
        // Velocity limits
        double v_max = 0.1;  // m/s
        double w_max = 0.3;  // rad/s
        
        // Scale if needed
        double v_scale = 1.0;
        double w_scale = 1.0;
        
        double v_norm = sqrt(v[0]*v[0] + v[1]*v[1] + v[2]*v[2]);
        double w_norm = sqrt(v[3]*v[3] + v[4]*v[4] + v[5]*v[5]);
        
        if (v_norm > v_max) v_scale = v_max / v_norm;
        if (w_norm > w_max) w_scale = w_max / w_norm;
        
        double scale = std::min(v_scale, w_scale);
        
        // Apply velocities (in camera frame)
        twist_msg.twist.linear.x = v[0] * scale;
        twist_msg.twist.linear.y = v[1] * scale;
        twist_msg.twist.linear.z = v[2] * scale;
        twist_msg.twist.angular.x = v[3] * scale;
        twist_msg.twist.angular.y = v[4] * scale;
        twist_msg.twist.angular.z = v[5] * scale;
        
        vel_pub_.publish(twist_msg);
        
        // Log progress
        ROS_INFO_THROTTLE(0.5, "IBVS: error=%.4f, v=(%.3f,%.3f,%.3f), w=(%.3f,%.3f,%.3f)",
            sqrt(error_norm),
            twist_msg.twist.linear.x,
            twist_msg.twist.linear.y,
            twist_msg.twist.linear.z,
            twist_msg.twist.angular.x,
            twist_msg.twist.angular.y,
            twist_msg.twist.angular.z);
        
        // Check convergence
        if (sqrt(error_norm) < 0.001)
        {
            ROS_INFO_THROTTLE(1.0, "IBVS converged!");
        }
    }
};

int main(int argc, char** argv)
{
    ros::init(argc, argv, "ur5e_ibvs_simple_node");
    SimpleIBVSNode node;
    ros::spin();
    return 0;
}
