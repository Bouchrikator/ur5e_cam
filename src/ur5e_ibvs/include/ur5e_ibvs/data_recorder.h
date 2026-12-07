// Comprehensive IBVS data recorder.
//
// One row per control loop iteration. Saves on Ctrl+C (destructor flushes/closes).
// Same schema for the classic IBVS and the TS-PDC LMI nodes so the two
// resulting CSVs can be loaded together for head-to-head comparison plots.
//
// Columns:
//   t                      - seconds since recorder start
//   mode                   - "ibvs_classic" | "ts_lmi_d"
//   converged              - 0/1 (controller's converged_ flag)
//   err_norm               - ||e|| (8-D normalized image error)
//   V                      - Lyapunov function value (mode-specific)
//   x_norm                 - ||x|| reduced state (TS only; nan for classic)
//   dV                     - V(k+1)-V(k) (TS only; nan for classic)
//   Z_used                 - depth used in this iteration
//   Z_desired              - reference depth Z*
//   v_x..w_z               - published twist (after saturation), camera frame
//   u0..v3                 - 4 detected corner pixels (sensor frame)
//   u0_des..v3_des         - 4 desired corner pixels (sensor frame)
//   ee_x..ee_qw            - end-effector pose (TF base_link -> tool0)
//   q0..q5, qd0..qd5       - joint positions and velocities (/joint_states)
//   h_far, h_close         - TS-PDC membership weights (TS only; nan for classic)
//   solver_time_ms         - online solver wall time (QMM-MPC only; nan otherwise)
//   solver_feasible        - online solver feasibility flag (QMM-MPC only; nan otherwise)

#ifndef UR5E_IBVS_DATA_RECORDER_H
#define UR5E_IBVS_DATA_RECORDER_H

#include <fstream>
#include <mutex>
#include <string>
#include <vector>
#include <cmath>
#include <ctime>
#include <iomanip>

#include <ros/ros.h>
#include <sensor_msgs/JointState.h>
#include <geometry_msgs/TransformStamped.h>
#include <tf2_ros/buffer.h>
#include <opencv2/core/types.hpp>

namespace ur5e_ibvs {

class DataRecorder
{
public:
  DataRecorder() = default;

  ~DataRecorder() { close(); }

  void init(ros::NodeHandle& nh,
            const std::string& mode,
            tf2_ros::Buffer* tf_buffer)
  {
    mode_ = mode;
    tf_buffer_ = tf_buffer;
    nh.param<bool>("record_data", enabled_, true);
    nh.param<std::string>("record_csv", path_, std::string(""));
    nh.param<std::string>("record_base_link", base_link_, std::string("base_link"));
    nh.param<std::string>("record_ee_link",   ee_link_,   std::string("tool0"));
    if (!enabled_) {
      ROS_INFO("[%s] Recorder disabled (record_data:=false)", mode_.c_str());
      return;
    }
    if (path_.empty()) {
      std::time_t t = std::time(nullptr);
      char buf[32];
      std::strftime(buf, sizeof(buf), "%Y%m%d_%H%M%S", std::localtime(&t));
      path_ = "/home/boucherikator/ur5e_cam/recorder_" + mode_ + "_" + buf + ".csv";
    }
    file_.open(path_);
    if (!file_.is_open()) {
      ROS_ERROR("[%s] Failed to open recorder CSV: %s", mode_.c_str(), path_.c_str());
      enabled_ = false;
      return;
    }
    file_ << "t,mode,converged,err_norm,V,x_norm,dV,Z_used,Z_desired,"
          << "v_x,v_y,v_z,w_x,w_y,w_z,"
          << "u0,v0,u1,v1,u2,v2,u3,v3,"
          << "u0_des,v0_des,u1_des,v1_des,u2_des,v2_des,u3_des,v3_des,"
          << "ee_x,ee_y,ee_z,ee_qx,ee_qy,ee_qz,ee_qw,"
          << "q0,q1,q2,q3,q4,q5,qd0,qd1,qd2,qd3,qd4,qd5,"
          << "h_far,h_close,solver_time_ms,solver_feasible\n";
    js_sub_ = nh.subscribe("/joint_states", 1, &DataRecorder::jsCb, this);
    start_time_ = ros::Time::now();
    opened_ = true;
    ROS_INFO("[%s] Recording to: %s", mode_.c_str(), path_.c_str());
  }

  void close()
  {
    std::lock_guard<std::mutex> lk(mtx_);
    if (file_.is_open()) {
      file_.flush();
      file_.close();
      ROS_WARN("[%s] Saved recorder CSV: %s", mode_.c_str(), path_.c_str());
    }
  }

  bool enabled() const { return enabled_ && opened_; }

  void record(bool converged,
              double err_norm, double V, double x_norm, double dV,
              double Z_used, double Z_desired,
              double vx, double vy, double vz,
              double wx, double wy, double wz,
              const std::vector<cv::Point2f>& corners_now,
              const cv::Point2f desired_pixels[4],
              double h_far, double h_close,
              double solver_time_ms = std::nan(""),
              double solver_feasible = std::nan(""))
  {
    if (!enabled()) return;

    // End-effector pose via TF (base_link -> tool0)
    double ee_x  = std::nan(""), ee_y  = std::nan(""), ee_z  = std::nan("");
    double ee_qx = std::nan(""), ee_qy = std::nan(""), ee_qz = std::nan(""), ee_qw = std::nan("");
    if (tf_buffer_) {
      try {
        geometry_msgs::TransformStamped tf =
          tf_buffer_->lookupTransform(base_link_, ee_link_, ros::Time(0));
        ee_x = tf.transform.translation.x;
        ee_y = tf.transform.translation.y;
        ee_z = tf.transform.translation.z;
        ee_qx = tf.transform.rotation.x;
        ee_qy = tf.transform.rotation.y;
        ee_qz = tf.transform.rotation.z;
        ee_qw = tf.transform.rotation.w;
      } catch (...) {}
    }

    // Latest joint state snapshot
    sensor_msgs::JointState js;
    {
      std::lock_guard<std::mutex> lk(js_mtx_);
      js = last_js_;
    }
    double q[6]  = { std::nan(""), std::nan(""), std::nan(""), std::nan(""), std::nan(""), std::nan("") };
    double qd[6] = { std::nan(""), std::nan(""), std::nan(""), std::nan(""), std::nan(""), std::nan("") };
    for (size_t i = 0; i < js.position.size() && i < 6; i++) q[i]  = js.position[i];
    for (size_t i = 0; i < js.velocity.size() && i < 6; i++) qd[i] = js.velocity[i];

    std::lock_guard<std::mutex> lk(mtx_);
    double t = (ros::Time::now() - start_time_).toSec();
    file_ << std::fixed << std::setprecision(6)
          << t << "," << mode_ << "," << (converged ? 1 : 0) << ","
          << err_norm << "," << V << "," << x_norm << "," << dV << ","
          << Z_used << "," << Z_desired << ","
          << vx << "," << vy << "," << vz << ","
          << wx << "," << wy << "," << wz << ",";
    for (int i = 0; i < 4; i++) {
      if (i < static_cast<int>(corners_now.size()))
        file_ << corners_now[i].x << "," << corners_now[i].y << ",";
      else
        file_ << "nan,nan,";
    }
    for (int i = 0; i < 4; i++)
      file_ << desired_pixels[i].x << "," << desired_pixels[i].y << ",";
    file_ << ee_x  << "," << ee_y  << "," << ee_z  << ","
          << ee_qx << "," << ee_qy << "," << ee_qz << "," << ee_qw << ",";
    for (int i = 0; i < 6; i++) file_ << q[i]  << ",";
    for (int i = 0; i < 6; i++) file_ << qd[i] << ",";
        file_ << h_far << "," << h_close << ","
          << solver_time_ms << "," << solver_feasible << "\n";
  }

private:
  void jsCb(const sensor_msgs::JointStateConstPtr& msg)
  {
    std::lock_guard<std::mutex> lk(js_mtx_);
    last_js_ = *msg;
  }

  bool          enabled_   = false;
  bool          opened_    = false;
  std::string   mode_;
  std::string   path_;
  std::string   base_link_;
  std::string   ee_link_;
  std::ofstream file_;
  std::mutex    mtx_;
  ros::Time     start_time_;
  tf2_ros::Buffer* tf_buffer_ = nullptr;
  ros::Subscriber js_sub_;
  sensor_msgs::JointState last_js_;
  std::mutex    js_mtx_;
};

}  // namespace ur5e_ibvs

#endif  // UR5E_IBVS_DATA_RECORDER_H
