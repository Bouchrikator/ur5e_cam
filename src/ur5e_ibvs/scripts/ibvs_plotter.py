#!/usr/bin/env python3
"""
IBVS Plotter - Real-time visualization of Image-Based Visual Servoing

This script creates plots for IBVS:
1. Pixel errors (err_u, err_v in pixels)
2. Target size (sqrt(area))
3. Camera velocities (vx, vy, vz)
4. Error norm convergence
5. Image plane trajectory

Usage:
    rosrun ur5e_ibvs ibvs_plotter.py

Subscribes to:
    /ibvs/error - Float64MultiArray with [err_u, err_v, size_current, size_desired, vx, vy, vz]
"""

import rospy
from std_msgs.msg import Float64MultiArray
import matplotlib.pyplot as plt
import numpy as np
from threading import Lock

class IBVSPlotter:
    def __init__(self):
        rospy.init_node('ibvs_plotter', anonymous=True)
        
        # Thread safety
        self.lock = Lock()
        
        # Data storage (max points to keep)
        self.max_points = 500
        
        # Error data
        self.time_data = []
        self.err_u = []
        self.err_v = []
        self.size_current = []
        self.size_desired = []
        self.vel_x = []
        self.vel_y = []
        self.vel_z = []
        
        self.start_time = None
        
        # Subscribe to error topic
        rospy.Subscriber('/ibvs/error', Float64MultiArray, self.error_callback)
        
        # Setup plot
        self.setup_plot()
        
    def setup_plot(self):
        """Setup the matplotlib figure with subplots"""
        plt.ion()
        self.fig, self.axes = plt.subplots(2, 3, figsize=(14, 8))
        self.fig.suptitle('IBVS - Image-Based Visual Servoing', fontsize=14, fontweight='bold')
        
        # Pixel error plot (u, v)
        self.ax_pixel = self.axes[0, 0]
        self.ax_pixel.set_title('Pixel Error')
        self.ax_pixel.set_xlabel('Time (s)')
        self.ax_pixel.set_ylabel('Error (pixels)')
        self.ax_pixel.grid(True, alpha=0.3)
        self.ax_pixel.axhline(y=0, color='k', linestyle='--', alpha=0.3)
        self.line_err_u, = self.ax_pixel.plot([], [], 'r-', label='err_u', linewidth=1.5)
        self.line_err_v, = self.ax_pixel.plot([], [], 'g-', label='err_v', linewidth=1.5)
        self.ax_pixel.legend(loc='upper right', fontsize=8)
        
        # Target size plot
        self.ax_size = self.axes[0, 1]
        self.ax_size.set_title('Target Size (√area)')
        self.ax_size.set_xlabel('Time (s)')
        self.ax_size.set_ylabel('Size (pixels)')
        self.ax_size.grid(True, alpha=0.3)
        self.line_size, = self.ax_size.plot([], [], 'b-', label='Current', linewidth=1.5)
        self.line_desired, = self.ax_size.plot([], [], 'g--', label='Desired', linewidth=1.5)
        self.ax_size.legend(loc='upper right', fontsize=8)
        
        # Velocity plot
        self.ax_vel = self.axes[0, 2]
        self.ax_vel.set_title('Camera Velocity (m/s)')
        self.ax_vel.set_xlabel('Time (s)')
        self.ax_vel.set_ylabel('Velocity (m/s)')
        self.ax_vel.grid(True, alpha=0.3)
        self.ax_vel.axhline(y=0, color='k', linestyle='--', alpha=0.3)
        self.line_vx, = self.ax_vel.plot([], [], 'r-', label='vx', linewidth=1.5)
        self.line_vy, = self.ax_vel.plot([], [], 'g-', label='vy', linewidth=1.5)
        self.line_vz, = self.ax_vel.plot([], [], 'b-', label='vz', linewidth=1.5)
        self.ax_vel.legend(loc='upper right', fontsize=8)
        
        # Error norm plot
        self.ax_norm = self.axes[1, 0]
        self.ax_norm.set_title('Pixel Error Norm')
        self.ax_norm.set_xlabel('Time (s)')
        self.ax_norm.set_ylabel('||error|| (pixels)')
        self.ax_norm.grid(True, alpha=0.3)
        self.line_norm, = self.ax_norm.plot([], [], 'b-', linewidth=2)
        
        # Image plane trajectory
        self.ax_traj = self.axes[1, 1]
        self.ax_traj.set_title('Feature Trajectory (image plane)')
        self.ax_traj.set_xlabel('err_u (pixels)')
        self.ax_traj.set_ylabel('err_v (pixels)')
        self.ax_traj.grid(True, alpha=0.3)
        self.ax_traj.axhline(y=0, color='k', linestyle='--', alpha=0.3)
        self.ax_traj.axvline(x=0, color='k', linestyle='--', alpha=0.3)
        self.line_traj, = self.ax_traj.plot([], [], 'b-', linewidth=1, alpha=0.7)
        self.point_current, = self.ax_traj.plot([], [], 'ro', markersize=8, label='Current')
        self.ax_traj.plot([0], [0], 'g*', markersize=15, label='Target')
        self.ax_traj.legend(loc='upper right', fontsize=8)
        self.ax_traj.set_aspect('equal', adjustable='datalim')
        
        # Status text
        self.ax_status = self.axes[1, 2]
        self.ax_status.axis('off')
        self.status_text = self.ax_status.text(0.1, 0.5, 'Waiting for data...\n\nSubscribed to:\n/ibvs/error', 
                                                fontsize=11, transform=self.ax_status.transAxes,
                                                verticalalignment='center', family='monospace')
        
        plt.tight_layout()
        plt.show(block=False)
        
    def error_callback(self, msg):
        """Handle error message from IBVS node"""
        with self.lock:
            if self.start_time is None:
                self.start_time = rospy.Time.now()
                
            current_time = (rospy.Time.now() - self.start_time).to_sec()
            
            # Expected format: [err_u, err_v, size_current, size_desired, vx, vy, vz]
            if len(msg.data) >= 7:
                # Trim if too long
                if len(self.time_data) >= self.max_points:
                    self.time_data.pop(0)
                    self.err_u.pop(0)
                    self.err_v.pop(0)
                    self.size_current.pop(0)
                    self.size_desired.pop(0)
                    self.vel_x.pop(0)
                    self.vel_y.pop(0)
                    self.vel_z.pop(0)
                
                self.time_data.append(current_time)
                self.err_u.append(msg.data[0])
                self.err_v.append(msg.data[1])
                self.size_current.append(msg.data[2])
                self.size_desired.append(msg.data[3])
                self.vel_x.append(msg.data[4])
                self.vel_y.append(msg.data[5])
                self.vel_z.append(msg.data[6])
        
    def update_plot(self):
        """Update all plots"""
        with self.lock:
            n = len(self.time_data)
            if n < 2:
                return
                
            t = self.time_data[:]
            
            # Pixel error
            self.line_err_u.set_data(t, self.err_u)
            self.line_err_v.set_data(t, self.err_v)
            self.ax_pixel.relim()
            self.ax_pixel.autoscale_view()
            
            # Target size
            self.line_size.set_data(t, self.size_current)
            self.line_desired.set_data([t[0], t[-1]], [self.size_desired[-1], self.size_desired[-1]])
            self.ax_size.relim()
            self.ax_size.autoscale_view()
            
            # Velocity
            self.line_vx.set_data(t, self.vel_x)
            self.line_vy.set_data(t, self.vel_y)
            self.line_vz.set_data(t, self.vel_z)
            self.ax_vel.relim()
            self.ax_vel.autoscale_view()
            
            # Error norm (pixel norm)
            norm = [np.sqrt(self.err_u[i]**2 + self.err_v[i]**2) for i in range(n)]
            self.line_norm.set_data(t, norm)
            self.ax_norm.relim()
            self.ax_norm.autoscale_view()
            
            # Image plane trajectory
            self.line_traj.set_data(self.err_u, self.err_v)
            self.point_current.set_data([self.err_u[-1]], [self.err_v[-1]])
            self.ax_traj.relim()
            self.ax_traj.autoscale_view()
            
            # Update status
            status = f"Pixel Error:\n  u: {self.err_u[-1]:.1f} px\n  v: {self.err_v[-1]:.1f} px\n\n"
            status += f"Error Norm: {norm[-1]:.1f} px\n\n"
            status += f"Target Size: {self.size_current[-1]:.1f}\n"
            status += f"Desired Size: {self.size_desired[-1]:.1f}\n\n"
            status += f"Velocity:\n  vx: {self.vel_x[-1]:.4f} m/s\n  vy: {self.vel_y[-1]:.4f} m/s\n  vz: {self.vel_z[-1]:.4f} m/s\n\n"
            status += f"Time: {t[-1]:.1f} s\nSamples: {n}"
            self.status_text.set_text(status)
        
        try:
            self.fig.canvas.draw_idle()
            self.fig.canvas.flush_events()
        except:
            pass
        
    def run(self):
        """Main loop"""
        rate = rospy.Rate(10)  # 10 Hz update
        rospy.loginfo("[IBVS Plotter] Started - waiting for data on /ibvs/error ...")
        
        while not rospy.is_shutdown():
            try:
                self.update_plot()
            except Exception as e:
                rospy.logerr_throttle(5.0, f"Plot update error: {e}")
            rate.sleep()
            
        plt.close('all')

if __name__ == '__main__':
    try:
        plotter = IBVSPlotter()
        plotter.run()
    except rospy.ROSInterruptException:
        pass
    except Exception as e:
        rospy.logerr(f"Error: {e}")
