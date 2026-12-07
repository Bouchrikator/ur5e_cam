#include <ros/ros.h>
#include <geometry_msgs/TwistStamped.h>
#include <sensor_msgs/JointState.h>
#include <trajectory_msgs/JointTrajectory.h>
#include <trajectory_msgs/JointTrajectoryPoint.h>
#include <tf2_ros/transform_listener.h>
#include <tf2_geometry_msgs/tf2_geometry_msgs.h>
#include <tf2/LinearMath/Matrix3x3.h>
#include <kdl_parser/kdl_parser.hpp>
#include <kdl/chain.hpp>
#include <kdl/chainjnttojacsolver.hpp>
#include <kdl/jacobian.hpp>
#include <urdf/model.h>
#include <Eigen/Dense>
#include <cmath>

class TwistToJointTrajectory
{
public:
  TwistToJointTrajectory(ros::NodeHandle& nh)
  {
    nh.param<std::string>("servo_topic", servo_topic_, std::string("/servo_server/delta_twist_cmds"));
    nh.param<std::string>("joint_trajectory_topic", joint_traj_topic_, std::string("/myur5e_arm_controller/command"));
    nh.param<double>("dt", dt_, 0.05);
    nh.param<double>("vel_scale", vel_scale_, 2.0);
    nh.param<bool>("enabled", enabled_, true);
    nh.param<double>("min_vel_threshold", min_vel_threshold_, 1e-5);
    nh.param<double>("damping", damping_, 0.05);  // Damping for pseudo-inverse
    nh.param<bool>("use_tf_to_base", use_tf_to_base_, true);
    nh.param<bool>("compensate_reference_point", compensate_reference_point_, true);
    
    // Joint limit avoidance parameters
    nh.param<double>("joint_limit_margin", joint_limit_margin_, 0.15);  // rad from limit to start avoiding
    nh.param<double>("null_space_gain", null_space_gain_, 0.5);  // Gain for null-space optimization
    
    // Base and tip link for the kinematic chain
    nh.param<std::string>("base_link", base_link_, "base_link");
    nh.param<std::string>("tip_link", tip_link_, "wrist_3_link");

    joint_names_ = {
      "shoulder_pan_joint",
      "shoulder_lift_joint",
      "elbow_joint",
      "wrist_1_joint",
      "wrist_2_joint",
      "wrist_3_joint"
    };

    // UR5e joint limits (in radians) - conservative limits
    joint_lower_limits_ = {-6.28, -3.14, -3.14, -6.28, -6.28, -6.28};
    joint_upper_limits_ = { 6.28,  0.0,   3.14,  6.28,  6.28,  6.28};
    
    // Preferred joint configuration (good manipulability posture)
    // This is a "home-like" pose that avoids singularities
    joint_preferred_ = {0.0, -1.57, 1.57, -1.57, -1.57, 0.0};

    // Initialize KDL chain from robot description
    if (!initKDLChain())
    {
      ROS_WARN("Failed to initialize KDL chain. Falling back to simple wrist control.");
      use_jacobian_ = false;
    }
    else
    {
      use_jacobian_ = true;
      ROS_INFO("KDL chain initialized with joint limit avoidance and null-space optimization.");
    }

    joint_state_sub_ = nh.subscribe("/joint_states", 1, &TwistToJointTrajectory::jointStateCb, this);
    twist_sub_       = nh.subscribe(servo_topic_, 10, &TwistToJointTrajectory::twistCb, this);
    traj_pub_        = nh.advertise<trajectory_msgs::JointTrajectory>(joint_traj_topic_, 1);

    ROS_INFO_STREAM("TwistToJointTrajectory: Cartesian control " << (use_jacobian_ ? "ENABLED" : "DISABLED"));
    ROS_INFO_STREAM("TwistToJointTrajectory: TF transform to base " << (use_tf_to_base_ ? "ENABLED" : "DISABLED"));
    ROS_INFO_STREAM("TwistToJointTrajectory: reference-point compensation "
                    << (compensate_reference_point_ ? "ENABLED" : "DISABLED"));
    ROS_INFO_STREAM("Listening on: " << servo_topic_ << ", commanding: " << joint_traj_topic_);
  }

private:
  bool initKDLChain()
  {
    // Get robot description from parameter server
    std::string robot_description;
    if (!ros::param::get("/robot_description", robot_description))
    {
      ROS_ERROR("Failed to get robot_description from parameter server");
      return false;
    }

    // Parse URDF
    urdf::Model urdf_model;
    if (!urdf_model.initString(robot_description))
    {
      ROS_ERROR("Failed to parse URDF");
      return false;
    }

    // Build KDL tree
    KDL::Tree kdl_tree;
    if (!kdl_parser::treeFromUrdfModel(urdf_model, kdl_tree))
    {
      ROS_ERROR("Failed to build KDL tree from URDF");
      return false;
    }

    // Extract chain from base to tip
    if (!kdl_tree.getChain(base_link_, tip_link_, kdl_chain_))
    {
      ROS_ERROR_STREAM("Failed to get KDL chain from " << base_link_ << " to " << tip_link_);
      return false;
    }

    ROS_INFO_STREAM("KDL chain has " << kdl_chain_.getNrOfJoints() << " joints");
    
    // Create Jacobian solver
    jac_solver_.reset(new KDL::ChainJntToJacSolver(kdl_chain_));
    
    return true;
  }

  void jointStateCb(const sensor_msgs::JointState::ConstPtr& msg)
  {
    last_joint_state_ = *msg;
  }

  bool fillCurrentPositions(std::vector<double>& q)
  {
    if (last_joint_state_.name.empty())
    {
      ROS_WARN_THROTTLE(1.0, "No joint_states yet, skipping twist command.");
      return false;
    }
    q.resize(joint_names_.size());
    for (size_t j = 0; j < joint_names_.size(); ++j)
    {
      const std::string& name = joint_names_[j];
      bool found = false;
      for (size_t i = 0; i < last_joint_state_.name.size(); ++i)
      {
        if (last_joint_state_.name[i] == name)
        {
          if (i < last_joint_state_.position.size())
          {
            q[j] = last_joint_state_.position[i];
            found = true;
          }
          break;
        }
      }
      if (!found)
      {
        ROS_WARN_THROTTLE(1.0, "Joint %s not in joint_states.", name.c_str());
        return false;
      }
    }
    return true;
  }

  // Compute joint velocities from Cartesian velocity using Jacobian pseudo-inverse
  // with null-space optimization for joint limit avoidance
  bool computeJointVelocities(const std::vector<double>& q, 
                               const Eigen::Vector3d& linear_vel,
                               const Eigen::Vector3d& angular_vel,
                               std::vector<double>& q_dot)
  {
    if (!jac_solver_)
      return false;

    int n_joints = kdl_chain_.getNrOfJoints();
    
    // Set current joint positions
    KDL::JntArray q_kdl(n_joints);
    for (int i = 0; i < n_joints && i < (int)q.size(); ++i)
    {
      q_kdl(i) = q[i];
    }

    // Compute Jacobian
    KDL::Jacobian jac(n_joints);
    if (jac_solver_->JntToJac(q_kdl, jac) < 0)
    {
      ROS_WARN_THROTTLE(1.0, "Failed to compute Jacobian");
      return false;
    }

    // Convert to Eigen matrix
    Eigen::MatrixXd J = jac.data;  // 6 x n_joints

    // Compute manipulability measure for adaptive damping
    Eigen::MatrixXd JJT = J * J.transpose();
    double manipulability = std::sqrt(std::max(JJT.determinant(), 0.0));
    
    // Adaptive damping: increase damping near singularities (low manipulability)
    double min_manipulability = 0.01;
    double adaptive_damping = damping_;
    if (manipulability < min_manipulability)
    {
      // Near singularity - increase damping significantly
      adaptive_damping = damping_ * (min_manipulability / std::max(manipulability, 1e-6));
      adaptive_damping = std::min(adaptive_damping, 0.5);  // Cap damping
      ROS_WARN_THROTTLE(1.0, "Near singularity! Manipulability=%.4f, damping=%.3f", 
                        manipulability, adaptive_damping);
    }

    // Create desired Cartesian velocity vector (6x1) in base frame
    Eigen::VectorXd v_cart(6);
    v_cart(0) = linear_vel.x();
    v_cart(1) = linear_vel.y();
    v_cart(2) = linear_vel.z();
    v_cart(3) = angular_vel.x();
    v_cart(4) = angular_vel.y();
    v_cart(5) = angular_vel.z();

    // Damped least-squares pseudo-inverse (more stable than regular pseudo-inverse)
    // J_pinv = J^T * (J * J^T + lambda^2 * I)^-1
    Eigen::MatrixXd damped = JJT + adaptive_damping * adaptive_damping * Eigen::MatrixXd::Identity(6, 6);
    Eigen::MatrixXd J_pinv = J.transpose() * damped.inverse();

    // Primary task: achieve desired Cartesian velocity
    Eigen::VectorXd q_dot_primary = J_pinv * v_cart;

    // ===== NULL-SPACE OPTIMIZATION FOR JOINT LIMIT AVOIDANCE =====
    // q_dot = J_pinv * v + (I - J_pinv * J) * q0_dot
    // where q0_dot pushes joints away from limits toward preferred configuration
    
    Eigen::MatrixXd I_n = Eigen::MatrixXd::Identity(n_joints, n_joints);
    Eigen::MatrixXd null_space_proj = I_n - J_pinv * J;
    
    // Compute null-space velocity that:
    // 1. Pushes joints away from limits
    // 2. Attracts joints toward preferred configuration
    Eigen::VectorXd q0_dot = Eigen::VectorXd::Zero(n_joints);
    
    for (int i = 0; i < n_joints; ++i)
    {
      double q_i = q[i];
      double q_lower = joint_lower_limits_[i];
      double q_upper = joint_upper_limits_[i];
      double q_pref = joint_preferred_[i];
      double range = q_upper - q_lower;
      
      // Distance to limits
      double dist_to_lower = q_i - q_lower;
      double dist_to_upper = q_upper - q_i;
      
      // Joint limit avoidance gradient (strong repulsion near limits)
      double limit_grad = 0.0;
      if (dist_to_lower < joint_limit_margin_)
      {
        // Too close to lower limit - push up
        double penetration = (joint_limit_margin_ - dist_to_lower) / joint_limit_margin_;
        limit_grad = penetration * penetration * 2.0;  // Quadratic repulsion
      }
      else if (dist_to_upper < joint_limit_margin_)
      {
        // Too close to upper limit - push down
        double penetration = (joint_limit_margin_ - dist_to_upper) / joint_limit_margin_;
        limit_grad = -penetration * penetration * 2.0;  // Quadratic repulsion
      }
      
      // Attraction to preferred configuration (weak, for better manipulability)
      double pref_grad = (q_pref - q_i) / range * 0.3;  // Normalized, weak attraction
      
      q0_dot(i) = null_space_gain_ * (limit_grad + pref_grad);
    }
    
    // Project null-space velocity and add to primary task
    Eigen::VectorXd q_dot_null = null_space_proj * q0_dot;
    Eigen::VectorXd q_dot_final = q_dot_primary + q_dot_null;

    // Copy to output with velocity limits
    q_dot.resize(n_joints);
    for (int i = 0; i < n_joints; ++i)
    {
      q_dot[i] = q_dot_final(i);
    }

    return true;
  }

  // Check if joints are near limits and compute a workspace quality metric
  double computeWorkspaceQuality(const std::vector<double>& q)
  {
    double quality = 1.0;
    int n_joints = q.size();
    
    for (int i = 0; i < n_joints; ++i)
    {
      double q_i = q[i];
      double q_lower = joint_lower_limits_[i];
      double q_upper = joint_upper_limits_[i];
      
      double dist_to_lower = q_i - q_lower;
      double dist_to_upper = q_upper - q_i;
      double min_dist = std::min(dist_to_lower, dist_to_upper);
      
      if (min_dist < joint_limit_margin_)
      {
        double factor = min_dist / joint_limit_margin_;
        quality *= factor;  // Reduce quality near limits
      }
    }
    
    return quality;
  }

  void twistCb(const geometry_msgs::TwistStamped::ConstPtr& msg)
  {
    if (!enabled_)
      return;

    double vx = msg->twist.linear.x * vel_scale_;
    double vy = msg->twist.linear.y * vel_scale_;
    double vz = msg->twist.linear.z * vel_scale_;
    double wx = msg->twist.angular.x * vel_scale_;
    double wy = msg->twist.angular.y * vel_scale_;
    double wz = msg->twist.angular.z * vel_scale_;

    // Transform twist from its frame into base_link_ if requested.
    // The KDL Jacobian maps joint velocities to the velocity of tip_link_'s
    // origin. The IBVS controller may publish a twist at a camera optical
    // origin. If the command frame and tip_link_ origins differ, convert the
    // linear velocity to the tip origin:
    //   v_cmd = v_tip + omega x (p_cmd - p_tip)
    //   v_tip = v_cmd - omega x (p_cmd - p_tip)
    // Without this correction, angular commands around the wrist make the
    // camera orbit the target, which appears as circular image motion.
    bool tf_ok = false;
    if (use_tf_to_base_ && !msg->header.frame_id.empty() && msg->header.frame_id != base_link_)
    {
      try
      {
        geometry_msgs::TransformStamped tf = tf_buffer_.lookupTransform(
            base_link_, msg->header.frame_id, ros::Time(0), ros::Duration(0.05));

        tf2::Quaternion q;
        tf2::fromMsg(tf.transform.rotation, q);
        tf2::Matrix3x3 R(q);

        tf2::Vector3 lin(vx, vy, vz);
        tf2::Vector3 ang(wx, wy, wz);

        // Simply rotate the velocities to express them in base frame
        // No cross-product term needed - we're just changing coordinate frame,
        // not changing reference point
        tf2::Vector3 ang_b = R * ang;
        tf2::Vector3 lin_b = R * lin;

        if (compensate_reference_point_ && use_jacobian_ && !tip_link_.empty())
        {
          try
          {
            geometry_msgs::TransformStamped tf_tip = tf_buffer_.lookupTransform(
                base_link_, tip_link_, ros::Time(0), ros::Duration(0.05));

            tf2::Vector3 p_cmd(tf.transform.translation.x,
                                tf.transform.translation.y,
                                tf.transform.translation.z);
            tf2::Vector3 p_tip(tf_tip.transform.translation.x,
                                tf_tip.transform.translation.y,
                                tf_tip.transform.translation.z);
            tf2::Vector3 r_tip_to_cmd = p_cmd - p_tip;
            lin_b = lin_b - ang_b.cross(r_tip_to_cmd);
          }
          catch (const tf2::TransformException& ex)
          {
            ROS_WARN_THROTTLE(1.0,
                              "Reference-point compensation failed (%s -> %s): %s. Using rotation-only twist.",
                              tip_link_.c_str(), base_link_.c_str(), ex.what());
          }
        }

        vx = lin_b.x();
        vy = lin_b.y();
        vz = lin_b.z();
        wx = ang_b.x();
        wy = ang_b.y();
        wz = ang_b.z();
        tf_ok = true;
        
        ROS_DEBUG_THROTTLE(0.5, "Transformed twist: lin=(%.4f,%.4f,%.4f) ang=(%.4f,%.4f,%.4f)",
                           vx, vy, vz, wx, wy, wz);
      }
      catch (const tf2::TransformException& ex)
      {
        ROS_WARN_THROTTLE(1.0, "TF transform failed (%s -> %s): %s", msg->header.frame_id.c_str(), base_link_.c_str(), ex.what());
      }
    }

    // Fallback mapping for down-looking camera if TF is unavailable
    if (!tf_ok && (!msg->header.frame_id.empty() && msg->header.frame_id != base_link_))
    {
      double vxf = vx;
      double vyf = vy;
      double vzf = vz;
      vx = vyf;
      vy = vxf;
      vz = -vzf;
    }

    // Check if velocity is too small (include both linear AND angular)
    double linear_vel_norm = std::sqrt(vx*vx + vy*vy + vz*vz);
    double angular_vel_norm = std::sqrt(wx*wx + wy*wy + wz*wz);
    if (linear_vel_norm < min_vel_threshold_ && angular_vel_norm < 0.01)
      return;

    std::vector<double> q;
    if (!fillCurrentPositions(q))
      return;

    std::vector<double> q_new = q;

    if (use_jacobian_)
    {
      // Use Jacobian-based Cartesian velocity control with null-space optimization
      Eigen::Vector3d linear_vel(vx, vy, vz);
      Eigen::Vector3d angular_vel(wx, wy, wz);
      
      std::vector<double> q_dot;
      if (computeJointVelocities(q, linear_vel, angular_vel, q_dot))
      {
        // Compute workspace quality for adaptive velocity limiting
        double ws_quality = computeWorkspaceQuality(q);
        
        // Integrate velocities to get new positions
        for (size_t i = 0; i < q.size() && i < q_dot.size(); ++i)
        {
          // Adaptive max joint velocity based on workspace quality
          // Slow down when near joint limits
          double max_joint_vel = 0.8 * ws_quality + 0.2;  // Range: [0.2, 1.0] rad/s
          max_joint_vel = std::max(max_joint_vel, 0.2);   // Minimum 0.2 rad/s
          
          double limited_q_dot = std::max(-max_joint_vel, std::min(max_joint_vel, q_dot[i]));
          double q_new_i = q[i] + limited_q_dot * dt_;
          
          // Hard clamp to joint limits with small margin
          double safety_margin = 0.05;  // 0.05 rad safety margin
          q_new_i = std::max(joint_lower_limits_[i] + safety_margin, q_new_i);
          q_new_i = std::min(joint_upper_limits_[i] - safety_margin, q_new_i);
          
          q_new[i] = q_new_i;
        }
        
        ROS_DEBUG_THROTTLE(0.5, "Jacobian control: ws_quality=%.2f v=(%.3f,%.3f,%.3f)", 
                           ws_quality, vx, vy, vz);
      }
      else
      {
        // Fallback to simple control
        ROS_WARN_THROTTLE(2.0, "Jacobian computation failed, using fallback");
        q_new[5] += vx * dt_;
        q_new[4] += vy * dt_;
        q_new[3] += vz * dt_;
      }
    }
    else
    {
      // Simple wrist-only control (fallback)
      q_new[5] += vx * dt_;
      q_new[4] += vy * dt_;
      q_new[3] += vz * dt_;
    }

    // Publish trajectory with smooth time profile
    trajectory_msgs::JointTrajectory traj;
    traj.header.stamp = ros::Time::now();
    traj.joint_names = joint_names_;

    trajectory_msgs::JointTrajectoryPoint pt;
    pt.positions = q_new;
    
    // Add velocity profile for smoother motion
    pt.velocities.resize(joint_names_.size(), 0.0);
    for (size_t i = 0; i < q.size(); ++i)
    {
      pt.velocities[i] = (q_new[i] - q[i]) / dt_;
    }
    
    pt.time_from_start = ros::Duration(dt_);

    traj.points.push_back(pt);
    traj_pub_.publish(traj);
  }

  // Parameters
  std::string servo_topic_;
  std::string joint_traj_topic_;
  std::string base_link_;
  std::string tip_link_;
  double dt_;
  double vel_scale_;
  bool enabled_;
  double min_vel_threshold_;
  double damping_;
  double joint_limit_margin_;
  double null_space_gain_;
  bool use_jacobian_;
  bool use_tf_to_base_;
  bool compensate_reference_point_;

  std::vector<std::string> joint_names_;
  std::vector<double> joint_lower_limits_;
  std::vector<double> joint_upper_limits_;
  std::vector<double> joint_preferred_;
  sensor_msgs::JointState last_joint_state_;

  // KDL for Jacobian computation
  KDL::Chain kdl_chain_;
  std::shared_ptr<KDL::ChainJntToJacSolver> jac_solver_;

  // TF for frame transforms
  tf2_ros::Buffer tf_buffer_;
  tf2_ros::TransformListener tf_listener_{tf_buffer_};

  // ROS interfaces
  ros::Subscriber twist_sub_;
  ros::Subscriber joint_state_sub_;
  ros::Publisher traj_pub_;
};

int main(int argc, char** argv)
{
  ros::init(argc, argv, "twist_to_joint_trajectory");
  ros::NodeHandle nh("~");
  TwistToJointTrajectory node(nh);
  ros::spin();
  return 0;
}
