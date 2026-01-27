#!/usr/bin/env python3
"""
Enhanced TS-IBVS Plotter - Real-time visualization of Takagi-Sugeno visual servoing

This script parses the TS-IBVS log output directly to get ACTUAL values.
It displays graphs similar to ViSP's plotting:
https://visp-doc.inria.fr/doxygen/visp-3.5.0/tutorial-franka-ibvs.html

Features:
- Feature errors from TS-IBVS node output
- Camera velocities (vx, vy, vz, wx, wy, wz)
- TS membership weights (h_close, h_far) and effective gain λ_eff
- Depth Z tracking
- Exponential convergence visualization
- Data export to CSV/PNG
- Comparison mode for TS-IBVS vs standard IBVS

Usage:
    rosrun ur5e_ibvs ts_ibvs_plotter_enhanced.py [--save]
    rosrun ur5e_ibvs ts_ibvs_plotter_enhanced.py --compare file1.csv file2.csv

Author: UR5e TS-IBVS Project
"""

import rospy
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from geometry_msgs.msg import TwistStamped
from rosgraph_msgs.msg import Log
from std_msgs.msg import Float64MultiArray
from collections import deque
import threading
import signal
import sys
import re
import os
from datetime import datetime


class TSIBVSPlotterEnhanced:
    """
    Enhanced TS-IBVS plotter that parses actual log output for real values.
    """
    
    def __init__(self, max_points=1000, save_data=False, method_name='TS-IBVS'):
        """
        Initialize the plotter.
        
        Args:
            max_points: Maximum number of data points to display
            save_data: Whether to save data on exit
            method_name: Name for plot title (TS-IBVS or IBVS)
        """
        self.max_points = max_points
        self.save_data = save_data
        self.method_name = method_name
        
        # Data storage using deques
        self.time_data = deque(maxlen=max_points)
        self.error_norm_data = deque(maxlen=max_points)
        self.depth_data = deque(maxlen=max_points)
        self.alpha_data = deque(maxlen=max_points)
        self.h_close_data = deque(maxlen=max_points)
        self.h_far_data = deque(maxlen=max_points)
        self.lambda_eff_data = deque(maxlen=max_points)
        self.vel_x_data = deque(maxlen=max_points)
        self.vel_y_data = deque(maxlen=max_points)
        self.vel_z_data = deque(maxlen=max_points)
        self.vel_wx_data = deque(maxlen=max_points)
        self.vel_wy_data = deque(maxlen=max_points)
        self.vel_wz_data = deque(maxlen=max_points)
        
        # Individual feature errors (8 components)
        self.error_components = [deque(maxlen=max_points) for _ in range(8)]
        
        # Thread lock
        self.lock = threading.Lock()
        
        # Start time reference
        self.start_time = None
        
        # Convergence threshold
        self.convergence_threshold = 0.0003
        self.converged = False
        self.convergence_time = None
        
        # Setup matplotlib figure
        self.setup_figure()
        
        # ROS setup
        rospy.init_node('ts_ibvs_plotter_enhanced', anonymous=True)
        
        # Subscribe to /rosout to parse TS-IBVS log messages
        self.log_sub = rospy.Subscriber('/rosout', Log, self.log_callback, queue_size=100)
        
        # Subscribe to error topic for detailed error components
        self.error_sub = rospy.Subscriber('/ts_ibvs/error', Float64MultiArray, 
                                          self.error_callback, queue_size=10)
        
        # Subscribe to TS weights topic
        self.ts_sub = rospy.Subscriber('/ts_ibvs/ts_weights', Float64MultiArray,
                                       self.ts_callback, queue_size=10)
        
        rospy.loginfo(f"[TSIBVSPlotter] Enhanced plotter started for {method_name}")
        rospy.loginfo("[TSIBVSPlotter] Parsing TS-IBVS output from /rosout")
        rospy.loginfo("[TSIBVSPlotter] Press Ctrl+C to stop and save data")
        
    def setup_figure(self):
        """Setup matplotlib figure with subplots similar to ViSP."""
        plt.style.use('dark_background')
        
        self.fig = plt.figure(figsize=(16, 12))
        self.fig.suptitle(f'{self.method_name} Visual Servoing Monitor\n(ViSP-style plotting)', 
                         fontsize=14, fontweight='bold', color='white')
        
        # Create grid for subplots: 3 rows, 2 columns
        gs = self.fig.add_gridspec(3, 2, height_ratios=[1, 1, 1], 
                                   hspace=0.35, wspace=0.25)
        
        # ===== Subplot 1: Feature Error Norm ||s - s*|| (top left) =====
        self.ax_error = self.fig.add_subplot(gs[0, 0])
        self.ax_error.set_title('Feature Error Norm ||s - s*||', fontsize=12, color='cyan')
        self.ax_error.set_xlabel('Time (s)', fontsize=10)
        self.ax_error.set_ylabel('||e||', fontsize=10)
        self.ax_error.grid(True, alpha=0.3, linestyle='--')
        self.ax_error.set_yscale('log')
        
        # ===== Subplot 2: TS Parameters (top right) =====
        self.ax_ts = self.fig.add_subplot(gs[0, 1])
        self.ax_ts.set_title('TS Membership Weights', fontsize=12, color='cyan')
        self.ax_ts.set_xlabel('Time (s)', fontsize=10)
        self.ax_ts.set_ylabel('Weight', fontsize=10)
        self.ax_ts.grid(True, alpha=0.3, linestyle='--')
        self.ax_ts.set_ylim(0, 1.1)
        
        # ===== Subplot 3: Linear Velocities (middle left) =====
        self.ax_vel_lin = self.fig.add_subplot(gs[1, 0])
        self.ax_vel_lin.set_title('Camera Linear Velocity $v_c$', fontsize=12, color='cyan')
        self.ax_vel_lin.set_xlabel('Time (s)', fontsize=10)
        self.ax_vel_lin.set_ylabel('Velocity (m/s)', fontsize=10)
        self.ax_vel_lin.grid(True, alpha=0.3, linestyle='--')
        self.ax_vel_lin.axhline(y=0, color='white', linestyle='-', alpha=0.3, linewidth=1)
        
        # ===== Subplot 4: Angular Velocities (middle right) =====
        self.ax_vel_ang = self.fig.add_subplot(gs[1, 1])
        self.ax_vel_ang.set_title('Camera Angular Velocity $\\omega_c$', fontsize=12, color='cyan')
        self.ax_vel_ang.set_xlabel('Time (s)', fontsize=10)
        self.ax_vel_ang.set_ylabel('Velocity (rad/s)', fontsize=10)
        self.ax_vel_ang.grid(True, alpha=0.3, linestyle='--')
        self.ax_vel_ang.axhline(y=0, color='white', linestyle='-', alpha=0.3, linewidth=1)
        
        # ===== Subplot 5: Depth Z (bottom left) =====
        self.ax_depth = self.fig.add_subplot(gs[2, 0])
        self.ax_depth.set_title('Depth Z and Effective Gain λ', fontsize=12, color='cyan')
        self.ax_depth.set_xlabel('Time (s)', fontsize=10)
        self.ax_depth.set_ylabel('Z (m)', fontsize=10, color='yellow')
        self.ax_depth.grid(True, alpha=0.3, linestyle='--')
        # Second y-axis for lambda
        self.ax_lambda = self.ax_depth.twinx()
        self.ax_lambda.set_ylabel('λ_eff', fontsize=10, color='lime')
        
        # ===== Subplot 6: Individual Feature Errors (bottom right) =====
        self.ax_features = self.fig.add_subplot(gs[2, 1])
        self.ax_features.set_title('Feature Errors (x components)', fontsize=12, color='cyan')
        self.ax_features.set_xlabel('Time (s)', fontsize=10)
        self.ax_features.set_ylabel('Error', fontsize=10)
        self.ax_features.grid(True, alpha=0.3, linestyle='--')
        self.ax_features.axhline(y=0, color='white', linestyle='-', alpha=0.3, linewidth=1)
        
        # Initialize plot lines
        # Error norm
        self.line_error, = self.ax_error.plot([], [], 'c-', label='||e||', linewidth=2)
        self.line_threshold = self.ax_error.axhline(y=self.convergence_threshold, 
                                                     color='red', linestyle='--', 
                                                     alpha=0.7, label='threshold')
        self.ax_error.legend(loc='upper right', fontsize=9, framealpha=0.7)
        
        # TS weights
        self.line_h_close, = self.ax_ts.plot([], [], 'g-', label='h_close', linewidth=2)
        self.line_h_far, = self.ax_ts.plot([], [], 'orange', label='h_far', linewidth=2)
        self.ax_ts.legend(loc='right', fontsize=9, framealpha=0.7)
        
        # Linear velocities
        self.line_vx, = self.ax_vel_lin.plot([], [], 'r-', label='$v_x$', linewidth=1.8)
        self.line_vy, = self.ax_vel_lin.plot([], [], 'g-', label='$v_y$', linewidth=1.8)
        self.line_vz, = self.ax_vel_lin.plot([], [], 'b-', label='$v_z$', linewidth=1.8)
        self.ax_vel_lin.legend(loc='upper right', fontsize=9, framealpha=0.7)
        
        # Angular velocities
        self.line_wx, = self.ax_vel_ang.plot([], [], 'r-', label='$\\omega_x$', linewidth=1.8)
        self.line_wy, = self.ax_vel_ang.plot([], [], 'g-', label='$\\omega_y$', linewidth=1.8)
        self.line_wz, = self.ax_vel_ang.plot([], [], 'b-', label='$\\omega_z$', linewidth=1.8)
        self.ax_vel_ang.legend(loc='upper right', fontsize=9, framealpha=0.7)
        
        # Depth and lambda
        self.line_depth, = self.ax_depth.plot([], [], 'y-', label='Z', linewidth=2)
        self.line_lambda, = self.ax_lambda.plot([], [], 'lime', label='λ_eff', 
                                                 linewidth=2, linestyle='--')
        self.ax_depth.axhline(y=0.4, color='yellow', linestyle=':', alpha=0.5, label='Z*')
        self.ax_depth.legend(loc='upper left', fontsize=8, framealpha=0.7)
        self.ax_lambda.legend(loc='upper right', fontsize=8, framealpha=0.7)
        
        # Feature errors (x components of 4 points)
        colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4']
        self.line_e0, = self.ax_features.plot([], [], color=colors[0], linewidth=1.5, label='$e_{x0}$')
        self.line_e2, = self.ax_features.plot([], [], color=colors[1], linewidth=1.5, label='$e_{x1}$')
        self.line_e4, = self.ax_features.plot([], [], color=colors[2], linewidth=1.5, label='$e_{x2}$')
        self.line_e6, = self.ax_features.plot([], [], color=colors[3], linewidth=1.5, label='$e_{x3}$')
        self.ax_features.legend(loc='upper right', fontsize=8, framealpha=0.7)
        
        # Text annotations
        self.text_error = self.ax_error.text(0.02, 0.95, '', transform=self.ax_error.transAxes,
                                              fontsize=10, verticalalignment='top', color='white',
                                              bbox=dict(boxstyle='round,pad=0.3', facecolor='black', 
                                                       alpha=0.7, edgecolor='cyan'))
        self.text_ts = self.ax_ts.text(0.02, 0.95, '', transform=self.ax_ts.transAxes,
                                        fontsize=10, verticalalignment='top', color='white',
                                        bbox=dict(boxstyle='round,pad=0.3', facecolor='black',
                                                 alpha=0.7, edgecolor='cyan'))
        self.text_vel = self.ax_vel_lin.text(0.02, 0.95, '', transform=self.ax_vel_lin.transAxes,
                                              fontsize=9, verticalalignment='top', color='white',
                                              bbox=dict(boxstyle='round,pad=0.3', facecolor='black',
                                                       alpha=0.7, edgecolor='cyan'))
        
        plt.tight_layout(rect=[0, 0.02, 1, 0.96])
        
    def log_callback(self, msg):
        """
        Parse TS-IBVS log messages to extract actual data.
        
        Expected format from ur5e_ts_ibvs_node:
        [TS-PDC] Z=0.41 α=2.45 λ_eff=0.445 (h_close=0.36 h_far=0.64) err=0.0004 v=(-0.002,-0.001,0.005)
        """
        # Only process messages from ts_ibvs node
        if 'TS-PDC' not in msg.msg and 'TS-IBVS' not in msg.msg:
            return
        
        # Pattern to match TS-PDC output
        # [TS-PDC] Z=0.41 α=2.45 λ_eff=0.445 (h_close=0.36 h_far=0.64) err=0.0004 v=(-0.002,-0.001,0.005)
        pattern = r'Z=([0-9.]+)\s+.*=([0-9.]+)\s+.*_eff=([0-9.]+)\s+\(h_close=([0-9.]+)\s+h_far=([0-9.]+)\)\s+err=([0-9.]+)\s+v=\(([^,]+),([^,]+),([^)]+)\)'
        
        match = re.search(pattern, msg.msg)
        
        if match:
            with self.lock:
                if self.start_time is None:
                    self.start_time = rospy.Time.now()
                
                current_time = (rospy.Time.now() - self.start_time).to_sec()
                
                # Extract values
                Z = float(match.group(1))
                alpha = float(match.group(2))
                lambda_eff = float(match.group(3))
                h_close = float(match.group(4))
                h_far = float(match.group(5))
                error_norm = float(match.group(6))
                vel_x = float(match.group(7))
                vel_y = float(match.group(8))
                vel_z = float(match.group(9))
                
                # Store data
                self.time_data.append(current_time)
                self.depth_data.append(Z)
                self.alpha_data.append(alpha)
                self.lambda_eff_data.append(lambda_eff)
                self.h_close_data.append(h_close)
                self.h_far_data.append(h_far)
                self.error_norm_data.append(error_norm)
                self.vel_x_data.append(vel_x)
                self.vel_y_data.append(vel_y)
                self.vel_z_data.append(vel_z)
                
                # Check convergence
                if error_norm < self.convergence_threshold and not self.converged:
                    self.converged = True
                    self.convergence_time = current_time
                    rospy.loginfo(f"[TSIBVSPlotter] Converged at t={current_time:.2f}s")
    
    def error_callback(self, msg):
        """Callback for detailed error components."""
        if len(msg.data) >= 14:
            with self.lock:
                # Store individual error components
                for i in range(8):
                    if i < len(msg.data):
                        self.error_components[i].append(msg.data[i])
                
                # Store angular velocities
                if len(msg.data) >= 14:
                    self.vel_wx_data.append(msg.data[11])
                    self.vel_wy_data.append(msg.data[12])
                    self.vel_wz_data.append(msg.data[13])
    
    def ts_callback(self, msg):
        """Callback for TS weights topic (backup)."""
        pass  # Log parsing is primary source
    
    def update_plot(self, frame):
        """Update all plots with current data."""
        with self.lock:
            if len(self.time_data) < 2:
                return []
            
            # Convert to numpy arrays
            time_array = np.array(self.time_data)
            error_array = np.array(self.error_norm_data)
            depth_array = np.array(self.depth_data)
            h_close_array = np.array(self.h_close_data)
            h_far_array = np.array(self.h_far_data)
            lambda_array = np.array(self.lambda_eff_data)
            vx_array = np.array(self.vel_x_data)
            vy_array = np.array(self.vel_y_data)
            vz_array = np.array(self.vel_z_data)
            
            # Angular velocities (may have different length)
            n_ang = min(len(time_array), len(self.vel_wx_data))
            if n_ang > 0:
                wx_array = np.array(list(self.vel_wx_data)[:n_ang])
                wy_array = np.array(list(self.vel_wy_data)[:n_ang])
                wz_array = np.array(list(self.vel_wz_data)[:n_ang])
                t_ang = time_array[:n_ang]
            else:
                wx_array = wy_array = wz_array = np.array([])
                t_ang = np.array([])
            
            # Feature error components
            n_feat = min(len(time_array), len(self.error_components[0]))
            if n_feat > 0:
                e0_array = np.array(list(self.error_components[0])[:n_feat])
                e2_array = np.array(list(self.error_components[2])[:n_feat])
                e4_array = np.array(list(self.error_components[4])[:n_feat])
                e6_array = np.array(list(self.error_components[6])[:n_feat])
                t_feat = time_array[:n_feat]
            else:
                e0_array = e2_array = e4_array = e6_array = np.array([])
                t_feat = np.array([])
        
        # Update error norm
        self.line_error.set_data(time_array, error_array)
        
        # Update TS weights
        self.line_h_close.set_data(time_array, h_close_array)
        self.line_h_far.set_data(time_array, h_far_array)
        
        # Update linear velocities
        self.line_vx.set_data(time_array, vx_array)
        self.line_vy.set_data(time_array, vy_array)
        self.line_vz.set_data(time_array, vz_array)
        
        # Update angular velocities
        if len(wx_array) > 0:
            self.line_wx.set_data(t_ang, wx_array)
            self.line_wy.set_data(t_ang, wy_array)
            self.line_wz.set_data(t_ang, wz_array)
        
        # Update depth and lambda
        self.line_depth.set_data(time_array, depth_array)
        self.line_lambda.set_data(time_array, lambda_array)
        
        # Update feature errors
        if len(e0_array) > 0:
            self.line_e0.set_data(t_feat, e0_array)
            self.line_e2.set_data(t_feat, e2_array)
            self.line_e4.set_data(t_feat, e4_array)
            self.line_e6.set_data(t_feat, e6_array)
        
        # Auto-scale axes
        if len(time_array) > 0:
            t_max = time_array[-1]
            t_margin = max(1.0, t_max * 0.05)
            
            # Error norm axis (log scale)
            self.ax_error.set_xlim(-t_margin * 0.2, t_max + t_margin)
            e_min = max(error_array.min() * 0.5, 1e-6)
            e_max = error_array.max() * 2
            self.ax_error.set_ylim(e_min, e_max)
            
            # TS weights axis
            self.ax_ts.set_xlim(-t_margin * 0.2, t_max + t_margin)
            
            # Linear velocities axis
            self.ax_vel_lin.set_xlim(-t_margin * 0.2, t_max + t_margin)
            all_lin_vels = np.concatenate([vx_array, vy_array, vz_array])
            v_max = max(np.abs(all_lin_vels).max() * 1.2, 0.01)
            self.ax_vel_lin.set_ylim(-v_max, v_max)
            
            # Angular velocities axis
            self.ax_vel_ang.set_xlim(-t_margin * 0.2, t_max + t_margin)
            if len(wx_array) > 0:
                all_ang_vels = np.concatenate([wx_array, wy_array, wz_array])
                w_max = max(np.abs(all_ang_vels).max() * 1.2, 0.01)
                self.ax_vel_ang.set_ylim(-w_max, w_max)
            
            # Depth axis
            self.ax_depth.set_xlim(-t_margin * 0.2, t_max + t_margin)
            z_min = depth_array.min() - 0.1
            z_max = depth_array.max() + 0.1
            self.ax_depth.set_ylim(z_min, z_max)
            self.ax_lambda.set_ylim(0, max(lambda_array.max() * 1.2, 0.8))
            
            # Feature errors axis
            self.ax_features.set_xlim(-t_margin * 0.2, t_max + t_margin)
            if len(e0_array) > 0:
                all_feat = np.concatenate([e0_array, e2_array, e4_array, e6_array])
                f_max = max(np.abs(all_feat).max() * 1.2, 0.01)
                self.ax_features.set_ylim(-f_max, f_max)
        
        # Update text annotations
        if len(error_array) > 0:
            status = "CONVERGED" if self.converged else "SERVOING"
            color = "lime" if self.converged else "yellow"
            conv_text = f"\nConv. at {self.convergence_time:.2f}s" if self.converged else ""
            self.text_error.set_text(
                f'Status: {status}{conv_text}\n'
                f'||e|| = {error_array[-1]:.6f}')
            self.text_error.set_color(color)
            
            self.text_ts.set_text(
                f'h_close: {h_close_array[-1]:.3f}\n'
                f'h_far: {h_far_array[-1]:.3f}\n'
                f'λ_eff: {lambda_array[-1]:.3f}')
            
            self.text_vel.set_text(
                f'vx: {vx_array[-1]*1000:+.2f} mm/s\n'
                f'vy: {vy_array[-1]*1000:+.2f} mm/s\n'
                f'vz: {vz_array[-1]*1000:+.2f} mm/s')
        
        return []
    
    def run(self):
        """Start the plotting animation."""
        self.anim = FuncAnimation(self.fig, self.update_plot,
                                  interval=100, blit=False, cache_frame_data=False)
        plt.show()
    
    def export_data(self, prefix='ts_ibvs'):
        """Export collected data to files."""
        with self.lock:
            if len(self.time_data) == 0:
                rospy.logwarn("[TSIBVSPlotter] No data to export")
                return
            
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            
            # Save as CSV
            csv_file = f'{prefix}_data_{timestamp}.csv'
            with open(csv_file, 'w') as f:
                f.write('time,error_norm,Z,alpha,h_close,h_far,lambda_eff,vx,vy,vz,wx,wy,wz\n')
                for i in range(len(self.time_data)):
                    wx = self.vel_wx_data[i] if i < len(self.vel_wx_data) else 0
                    wy = self.vel_wy_data[i] if i < len(self.vel_wy_data) else 0
                    wz = self.vel_wz_data[i] if i < len(self.vel_wz_data) else 0
                    f.write(f'{self.time_data[i]:.4f},{self.error_norm_data[i]:.8f},'
                           f'{self.depth_data[i]:.4f},{self.alpha_data[i]:.4f},'
                           f'{self.h_close_data[i]:.4f},{self.h_far_data[i]:.4f},'
                           f'{self.lambda_eff_data[i]:.4f},'
                           f'{self.vel_x_data[i]:.6f},{self.vel_y_data[i]:.6f},{self.vel_z_data[i]:.6f},'
                           f'{wx:.6f},{wy:.6f},{wz:.6f}\n')
            
            rospy.loginfo(f"[TSIBVSPlotter] Data saved to {csv_file}")
            
            # Save figure as PNG
            png_file = f'{prefix}_plot_{timestamp}.png'
            self.fig.savefig(png_file, dpi=150, facecolor='black', edgecolor='none',
                            bbox_inches='tight')
            rospy.loginfo(f"[TSIBVSPlotter] Plot saved to {png_file}")
            
            return csv_file, png_file


def plot_from_csv(csv_file, method_name='TS-IBVS'):
    """
    Generate plots from a previously saved CSV file.
    """
    import pandas as pd
    
    df = pd.read_csv(csv_file)
    
    plt.style.use('dark_background')
    fig = plt.figure(figsize=(16, 12))
    fig.suptitle(f'{method_name} Visual Servoing Results\n{os.path.basename(csv_file)}', 
                fontsize=14, fontweight='bold')
    
    gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 1], hspace=0.35, wspace=0.25)
    
    # Error norm (log scale)
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.semilogy(df['time'], df['error_norm'], 'c-', linewidth=2, label='||e||')
    ax1.axhline(y=0.0003, color='red', linestyle='--', alpha=0.7, label='threshold')
    ax1.set_title('Feature Error Norm', fontsize=12, color='cyan')
    ax1.set_xlabel('Time (s)')
    ax1.set_ylabel('||e||')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # TS weights
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(df['time'], df['h_close'], 'g-', linewidth=2, label='h_close')
    ax2.plot(df['time'], df['h_far'], 'orange', linewidth=2, label='h_far')
    ax2.set_title('TS Membership Weights', fontsize=12, color='cyan')
    ax2.set_xlabel('Time (s)')
    ax2.set_ylabel('Weight')
    ax2.set_ylim(0, 1.1)
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Linear velocities
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.plot(df['time'], df['vx'], 'r-', linewidth=1.8, label='$v_x$')
    ax3.plot(df['time'], df['vy'], 'g-', linewidth=1.8, label='$v_y$')
    ax3.plot(df['time'], df['vz'], 'b-', linewidth=1.8, label='$v_z$')
    ax3.axhline(y=0, color='white', linestyle='--', alpha=0.3)
    ax3.set_title('Linear Velocity', fontsize=12, color='cyan')
    ax3.set_xlabel('Time (s)')
    ax3.set_ylabel('Velocity (m/s)')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Angular velocities
    ax4 = fig.add_subplot(gs[1, 1])
    if 'wx' in df.columns:
        ax4.plot(df['time'], df['wx'], 'r-', linewidth=1.8, label='$\\omega_x$')
        ax4.plot(df['time'], df['wy'], 'g-', linewidth=1.8, label='$\\omega_y$')
        ax4.plot(df['time'], df['wz'], 'b-', linewidth=1.8, label='$\\omega_z$')
    ax4.axhline(y=0, color='white', linestyle='--', alpha=0.3)
    ax4.set_title('Angular Velocity', fontsize=12, color='cyan')
    ax4.set_xlabel('Time (s)')
    ax4.set_ylabel('Velocity (rad/s)')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    # Depth and lambda
    ax5 = fig.add_subplot(gs[2, 0])
    ax5.plot(df['time'], df['Z'], 'y-', linewidth=2, label='Z')
    ax5.axhline(y=0.4, color='yellow', linestyle=':', alpha=0.5, label='Z*')
    ax5.set_title('Depth Z', fontsize=12, color='cyan')
    ax5.set_xlabel('Time (s)')
    ax5.set_ylabel('Z (m)')
    ax5.legend(loc='upper left')
    ax5.grid(True, alpha=0.3)
    ax5b = ax5.twinx()
    ax5b.plot(df['time'], df['lambda_eff'], 'lime', linewidth=2, linestyle='--', label='λ_eff')
    ax5b.set_ylabel('λ_eff', color='lime')
    ax5b.legend(loc='upper right')
    
    # Convergence info
    ax6 = fig.add_subplot(gs[2, 1])
    # Find convergence time
    conv_idx = df[df['error_norm'] < 0.0003].index
    if len(conv_idx) > 0:
        conv_time = df.loc[conv_idx[0], 'time']
        ax6.text(0.5, 0.7, f'Convergence Time: {conv_time:.2f} s', 
                transform=ax6.transAxes, fontsize=14, ha='center', color='lime')
    ax6.text(0.5, 0.5, f'Final Error: {df["error_norm"].iloc[-1]:.6f}', 
            transform=ax6.transAxes, fontsize=14, ha='center', color='cyan')
    ax6.text(0.5, 0.3, f'Final Z: {df["Z"].iloc[-1]:.3f} m', 
            transform=ax6.transAxes, fontsize=14, ha='center', color='yellow')
    ax6.set_title('Summary', fontsize=12, color='cyan')
    ax6.axis('off')
    
    plt.tight_layout(rect=[0, 0.02, 1, 0.96])
    
    # Save and show
    output_file = csv_file.replace('.csv', '_analysis.png')
    plt.savefig(output_file, dpi=150, facecolor='black', bbox_inches='tight')
    print(f"Saved analysis plot to {output_file}")
    
    plt.show()


def compare_methods(csv_files, labels=None):
    """
    Compare multiple visual servoing runs (e.g., TS-IBVS vs IBVS).
    """
    import pandas as pd
    
    if labels is None:
        labels = [os.path.basename(f).replace('.csv', '') for f in csv_files]
    
    plt.style.use('dark_background')
    fig = plt.figure(figsize=(14, 10))
    fig.suptitle('Visual Servoing Comparison', fontsize=14, fontweight='bold')
    
    colors = plt.cm.tab10(np.linspace(0, 1, len(csv_files)))
    
    gs = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.25)
    
    ax1 = fig.add_subplot(gs[0, 0])  # Error norm
    ax2 = fig.add_subplot(gs[0, 1])  # vz
    ax3 = fig.add_subplot(gs[1, 0])  # |v|
    ax4 = fig.add_subplot(gs[1, 1])  # Convergence summary
    
    summary_data = []
    
    for idx, (csv_file, label) in enumerate(zip(csv_files, labels)):
        df = pd.read_csv(csv_file)
        c = colors[idx]
        
        # Error norm
        ax1.semilogy(df['time'], df['error_norm'], color=c, linewidth=2, label=label)
        
        # vz
        ax2.plot(df['time'], df['vz'], color=c, linewidth=2, label=label)
        
        # |v|
        v_mag = np.sqrt(df['vx']**2 + df['vy']**2 + df['vz']**2)
        ax3.plot(df['time'], v_mag, color=c, linewidth=2, label=label)
        
        # Find convergence time
        conv_idx = df[df['error_norm'] < 0.0003].index
        conv_time = df.loc[conv_idx[0], 'time'] if len(conv_idx) > 0 else df['time'].iloc[-1]
        summary_data.append((label, conv_time, df['error_norm'].iloc[-1]))
    
    ax1.axhline(y=0.0003, color='red', linestyle='--', alpha=0.7, label='threshold')
    ax1.set_title('Feature Error Norm ||e||', fontsize=12, color='cyan')
    ax1.set_xlabel('Time (s)')
    ax1.set_ylabel('||e||')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    ax2.axhline(y=0, color='white', linestyle='--', alpha=0.3)
    ax2.set_title('Forward Velocity $v_z$', fontsize=12, color='cyan')
    ax2.set_xlabel('Time (s)')
    ax2.set_ylabel('$v_z$ (m/s)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    ax3.set_title('Velocity Magnitude ||v||', fontsize=12, color='cyan')
    ax3.set_xlabel('Time (s)')
    ax3.set_ylabel('||v|| (m/s)')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Summary table
    ax4.axis('off')
    ax4.set_title('Convergence Summary', fontsize=12, color='cyan')
    table_text = "Method          Conv. Time    Final Error\n"
    table_text += "-" * 45 + "\n"
    for label, conv_time, final_err in summary_data:
        table_text += f"{label:<15} {conv_time:>8.2f} s    {final_err:.6f}\n"
    ax4.text(0.1, 0.7, table_text, transform=ax4.transAxes, fontsize=11, 
            family='monospace', color='white', verticalalignment='top')
    
    plt.tight_layout(rect=[0, 0.02, 1, 0.96])
    
    output_file = 'vs_comparison.png'
    plt.savefig(output_file, dpi=150, facecolor='black', bbox_inches='tight')
    print(f"Comparison saved to {output_file}")
    
    plt.show()


def signal_handler(sig, frame):
    """Handle Ctrl+C gracefully."""
    print("\n[TSIBVSPlotter] Shutting down...")
    plt.close('all')
    sys.exit(0)


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Enhanced TS-IBVS Plotter - Real-time visualization',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
Examples:
  rosrun ur5e_ibvs ts_ibvs_plotter_enhanced.py              # Real-time plotting
  rosrun ur5e_ibvs ts_ibvs_plotter_enhanced.py --save       # Save data on exit
  python ts_ibvs_plotter_enhanced.py --plot ts_ibvs_data.csv   # Plot from file
  python ts_ibvs_plotter_enhanced.py --compare ts.csv ibvs.csv # Compare methods
        '''
    )
    parser.add_argument('--save', action='store_true',
                        help='Save data and plot to files on exit')
    parser.add_argument('--plot', type=str, metavar='CSV_FILE',
                        help='Plot from a previously saved CSV file')
    parser.add_argument('--compare', nargs='+', type=str, metavar='CSV_FILE',
                        help='Compare multiple CSV files')
    parser.add_argument('--labels', nargs='+', type=str,
                        help='Labels for comparison mode')
    parser.add_argument('--max-points', type=int, default=1000,
                        help='Maximum data points to display (default: 1000)')
    parser.add_argument('--method', type=str, default='TS-IBVS',
                        help='Method name for plot title')
    
    args, unknown = parser.parse_known_args()
    
    signal.signal(signal.SIGINT, signal_handler)
    
    try:
        if args.compare:
            compare_methods(args.compare, args.labels)
        elif args.plot:
            plot_from_csv(args.plot, args.method)
        else:
            # Real-time plotting
            plotter = TSIBVSPlotterEnhanced(max_points=args.max_points, 
                                            save_data=args.save,
                                            method_name=args.method)
            
            if args.save:
                def on_shutdown():
                    plotter.export_data()
                rospy.on_shutdown(on_shutdown)
            
            plotter.run()
            
    except rospy.ROSInterruptException:
        pass
    except Exception as e:
        print(f"[TSIBVSPlotter] Error: {e}")
        import traceback
        traceback.print_exc()
