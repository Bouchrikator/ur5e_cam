#!/usr/bin/env python3
"""
Enhanced PBVS Plotter - Real-time visualization of Position-Based Visual Servoing

This script parses the PBVS log output directly to get ACTUAL pose errors,
not estimated ones. It displays graphs similar to ViSP's plotting:
https://visp-doc.inria.fr/doxygen/visp-3.5.0/tutorial-franka-pbvs.html

Features:
- Real pose errors from PBVS node output (X, Y, Z in meters)
- Camera velocities (vx, vy, vz)
- 3D pose trajectory visualization
- Exponential convergence visualization
- Data export to CSV/PNG

Usage:
    rosrun ur5e_ibvs pbvs_plotter_enhanced.py [--save]

Author: UR5e PBVS Project
"""

import rospy
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from geometry_msgs.msg import TwistStamped
from std_msgs.msg import Float64MultiArray
from rosgraph_msgs.msg import Log
from collections import deque
import threading
import signal
import sys
import re
import os
from datetime import datetime


class PBVSPlotterEnhanced:
    """
    Enhanced PBVS plotter that parses actual log output for real error values.
    """
    
    def __init__(self, max_points=1000, save_data=False):
        """
        Initialize the plotter.
        
        Args:
            max_points: Maximum number of data points to display
            save_data: Whether to save data on exit
        """
        self.max_points = max_points
        self.save_data = save_data
        
        # Data storage using deques
        self.time_data = deque(maxlen=max_points)
        self.err_x_data = deque(maxlen=max_points)  # X error in meters
        self.err_y_data = deque(maxlen=max_points)  # Y error in meters
        self.err_z_data = deque(maxlen=max_points)  # Z error in meters
        self.vel_x_data = deque(maxlen=max_points)
        self.vel_y_data = deque(maxlen=max_points)
        self.vel_z_data = deque(maxlen=max_points)
        self.t_norm_data = deque(maxlen=max_points)  # Translation norm
        self.depth_data = deque(maxlen=max_points)   # Current depth Z
        
        # Thread lock
        self.lock = threading.Lock()
        
        # Start time reference
        self.start_time = None
        
        # Default parameters
        self.desired_depth = 0.3  # meters
        
        # Setup matplotlib figure
        self.setup_figure()
        
        # ROS setup
        rospy.init_node('pbvs_plotter_enhanced', anonymous=True)
        
        # Subscribe to /rosout to parse PBVS log messages
        self.log_sub = rospy.Subscriber('/rosout', Log, self.log_callback, queue_size=100)
        
        # Also subscribe to error topic as backup
        self.error_sub = rospy.Subscriber('/pbvs/error', Float64MultiArray, 
                                          self.error_callback, queue_size=10)
        
        # Subscribe to twist for velocity data
        self.twist_sub = rospy.Subscriber('/servo_server/delta_twist_cmds', 
                                          TwistStamped, self.twist_callback, queue_size=10)
        
        rospy.loginfo("[PBVSPlotter] Enhanced plotter started")
        rospy.loginfo("[PBVSPlotter] Parsing PBVS output from /rosout and /pbvs/error")
        rospy.loginfo("[PBVSPlotter] Press Ctrl+C to stop and save data")
        
    def setup_figure(self):
        """Setup matplotlib figure with 3 subplots similar to IBVS enhanced."""
        # Use dark style like IBVS enhanced
        plt.style.use('dark_background')
        
        self.fig = plt.figure(figsize=(14, 10))
        self.fig.suptitle('PBVS Position-Based Visual Servoing Monitor\n(Similar to ViSP plotting)', 
                         fontsize=14, fontweight='bold', color='white')
        
        # Create grid for subplots
        gs = self.fig.add_gridspec(3, 2, height_ratios=[1, 1, 0.8], 
                                   hspace=0.35, wspace=0.25)
        
        # Subplot 1: Pose Errors (full width)
        self.ax_errors = self.fig.add_subplot(gs[0, :])
        self.ax_errors.set_title('Pose Errors (cMo - cdMo)', fontsize=12, color='cyan')
        self.ax_errors.set_xlabel('Time (s)', fontsize=10)
        self.ax_errors.set_ylabel('Error (meters)', fontsize=10)
        self.ax_errors.grid(True, alpha=0.3, linestyle='--')
        self.ax_errors.axhline(y=0, color='white', linestyle='-', alpha=0.5, linewidth=1)
        
        # Subplot 2: Camera Velocities (full width)
        self.ax_velocities = self.fig.add_subplot(gs[1, :])
        self.ax_velocities.set_title('Camera Velocities vc', fontsize=12, color='cyan')
        self.ax_velocities.set_xlabel('Time (s)', fontsize=10)
        self.ax_velocities.set_ylabel('Velocity (m/s)', fontsize=10)
        self.ax_velocities.grid(True, alpha=0.3, linestyle='--')
        self.ax_velocities.axhline(y=0, color='white', linestyle='-', alpha=0.5, linewidth=1)
        
        # Subplot 3a: Error norm / Depth tracking
        self.ax_norm = self.fig.add_subplot(gs[2, 0])
        self.ax_norm.set_title('Translation Error Norm ||t||', fontsize=11, color='cyan')
        self.ax_norm.set_xlabel('Time (s)', fontsize=10)
        self.ax_norm.set_ylabel('||error|| (m)', fontsize=10)
        self.ax_norm.grid(True, alpha=0.3, linestyle='--')
        
        # Subplot 3b: 3D trajectory in XY plane
        self.ax_trajectory = self.fig.add_subplot(gs[2, 1])
        self.ax_trajectory.set_title('Pose Error Trajectory (XY plane)', fontsize=11, color='cyan')
        self.ax_trajectory.set_xlabel('X error (m)', fontsize=10)
        self.ax_trajectory.set_ylabel('Y error (m)', fontsize=10)
        self.ax_trajectory.grid(True, alpha=0.3, linestyle='--')
        self.ax_trajectory.axhline(y=0, color='yellow', linestyle='--', alpha=0.5)
        self.ax_trajectory.axvline(x=0, color='yellow', linestyle='--', alpha=0.5)
        
        # Initialize plot lines
        # Pose errors
        self.line_err_x, = self.ax_errors.plot([], [], 'r-', label='err_X', 
                                                linewidth=2, alpha=0.9)
        self.line_err_y, = self.ax_errors.plot([], [], 'g-', label='err_Y', 
                                                linewidth=2, alpha=0.9)
        self.line_err_z, = self.ax_errors.plot([], [], 'b-', label='err_Z (depth)', 
                                                linewidth=2, alpha=0.9)
        self.ax_errors.legend(loc='upper right', fontsize=9, framealpha=0.7)
        
        # Velocities
        self.line_vel_x, = self.ax_velocities.plot([], [], 'r-', label='vx', linewidth=1.8)
        self.line_vel_y, = self.ax_velocities.plot([], [], 'g-', label='vy', linewidth=1.8)
        self.line_vel_z, = self.ax_velocities.plot([], [], 'b-', label='vz', linewidth=1.8)
        self.ax_velocities.legend(loc='upper right', fontsize=9, framealpha=0.7)
        
        # Error norm
        self.line_norm, = self.ax_norm.plot([], [], 'y-', label='||t||', linewidth=2)
        self.ax_norm.legend(loc='upper right', fontsize=9, framealpha=0.7)
        
        # Trajectory
        self.line_traj, = self.ax_trajectory.plot([], [], 'g-', linewidth=1.5, alpha=0.8)
        self.point_current = self.ax_trajectory.scatter([], [], c='lime', s=100, 
                                                         marker='o', zorder=5, label='current')
        self.point_target = self.ax_trajectory.scatter([0], [0], c='yellow', s=150,
                                                        marker='*', zorder=5, label='target')
        self.ax_trajectory.legend(loc='upper right', fontsize=8, framealpha=0.7)
        
        # Text annotations
        self.text_errors = self.ax_errors.text(0.02, 0.95, '', transform=self.ax_errors.transAxes,
                                                fontsize=10, verticalalignment='top', color='white',
                                                bbox=dict(boxstyle='round,pad=0.3', facecolor='black', 
                                                         alpha=0.7, edgecolor='cyan'))
        self.text_vel = self.ax_velocities.text(0.02, 0.95, '', transform=self.ax_velocities.transAxes,
                                                 fontsize=10, verticalalignment='top', color='white',
                                                 bbox=dict(boxstyle='round,pad=0.3', facecolor='black',
                                                          alpha=0.7, edgecolor='cyan'))
        
        plt.tight_layout(rect=[0, 0.02, 1, 0.96])
        
    def log_callback(self, msg):
        """
        Parse PBVS log messages to extract actual data.
        
        Expected format from ur5e_pbvs_node:
        [ur5e_pbvs] PBVS: X=0.032 Y=-0.018 Z=0.270 (target=0.300) vel=(vx,vy,vz) ||t||=0.035
        """
        # Only process messages from ur5e_pbvs node
        if 'ur5e_pbvs' not in msg.name and 'PBVS' not in msg.msg:
            return
        
        # Pattern to match PBVS output
        # Example: PBVS: X=0.032 Y=-0.018 Z=0.270 (target=0.300) vel=(-0.0096,0.0054,0.0090) ||t||=0.035
        pattern = r'PBVS:\s+X=([+-]?[\d.]+)\s+Y=([+-]?[\d.]+)\s+Z=([+-]?[\d.]+)\s+\(target=([+-]?[\d.]+)\)\s+vel=\(([^,]+),([^,]+),([^)]+)\)\s+\|\|t\|\|=([+-]?[\d.]+)'
        
        match = re.search(pattern, msg.msg)
        
        if match:
            with self.lock:
                if self.start_time is None:
                    self.start_time = rospy.Time.now()
                
                current_time = (rospy.Time.now() - self.start_time).to_sec()
                
                # Extract all values
                err_x = float(match.group(1))
                err_y = float(match.group(2))
                err_z = float(match.group(3))
                target_z = float(match.group(4))
                vel_x = float(match.group(5))
                vel_y = float(match.group(6))
                vel_z = float(match.group(7))
                t_norm = float(match.group(8))
                
                self.desired_depth = target_z
                
                # Store all data
                self.time_data.append(current_time)
                self.err_x_data.append(err_x)
                self.err_y_data.append(err_y)
                self.err_z_data.append(err_z - target_z)  # Error from desired depth
                self.depth_data.append(err_z)
                self.vel_x_data.append(vel_x)
                self.vel_y_data.append(vel_y)
                self.vel_z_data.append(vel_z)
                self.t_norm_data.append(t_norm)
    
    def error_callback(self, msg):
        """Backup callback for error data from /pbvs/error topic."""
        # Format: [err_x, err_y, err_z, t_norm, tu_norm]
        if len(msg.data) >= 5:
            with self.lock:
                if self.start_time is None:
                    self.start_time = rospy.Time.now()
                
                # Only use this if we don't have log data
                if len(self.time_data) == 0 or \
                   (len(self.time_data) > 0 and 
                    (rospy.Time.now() - self.start_time).to_sec() - self.time_data[-1] > 0.5):
                    current_time = (rospy.Time.now() - self.start_time).to_sec()
                    
                    self.time_data.append(current_time)
                    self.err_x_data.append(msg.data[0])
                    self.err_y_data.append(msg.data[1])
                    self.err_z_data.append(msg.data[2] - self.desired_depth)
                    self.depth_data.append(msg.data[2])
                    self.t_norm_data.append(msg.data[3])
    
    def twist_callback(self, msg):
        """Callback for velocity data."""
        with self.lock:
            # Store velocity if we have time data but no velocity yet
            if len(self.time_data) > len(self.vel_x_data):
                self.vel_x_data.append(msg.twist.linear.x)
                self.vel_y_data.append(msg.twist.linear.y)
                self.vel_z_data.append(msg.twist.linear.z)
    
    def update_plot(self, frame):
        """Update all plots with current data."""
        with self.lock:
            if len(self.time_data) < 2:
                return (self.line_err_x, self.line_err_y, self.line_err_z,
                       self.line_vel_x, self.line_vel_y, self.line_vel_z,
                       self.line_norm, self.line_traj)
            
            # Convert to numpy arrays
            time_array = np.array(self.time_data)
            err_x_array = np.array(self.err_x_data)
            err_y_array = np.array(self.err_y_data)
            err_z_array = np.array(self.err_z_data)
            t_norm_array = np.array(self.t_norm_data)
            
            # Handle velocity arrays (may be shorter)
            n_vel = min(len(self.vel_x_data), len(time_array))
            vel_x_array = np.array(list(self.vel_x_data)[:n_vel])
            vel_y_array = np.array(list(self.vel_y_data)[:n_vel])
            vel_z_array = np.array(list(self.vel_z_data)[:n_vel])
            time_vel = time_array[:n_vel]
        
        # Update pose error lines
        self.line_err_x.set_data(time_array, err_x_array)
        self.line_err_y.set_data(time_array, err_y_array)
        self.line_err_z.set_data(time_array, err_z_array)
        
        # Update velocity lines
        if len(vel_x_array) > 0:
            self.line_vel_x.set_data(time_vel, vel_x_array)
            self.line_vel_y.set_data(time_vel, vel_y_array)
            self.line_vel_z.set_data(time_vel, vel_z_array)
        
        # Update norm line
        self.line_norm.set_data(time_array, t_norm_array)
        
        # Update trajectory
        self.line_traj.set_data(err_x_array, err_y_array)
        self.point_current.set_offsets([[err_x_array[-1], err_y_array[-1]]])
        
        # Auto-scale axes
        if len(time_array) > 0:
            t_min, t_max = 0, time_array[-1]
            t_margin = max(1.0, t_max * 0.05)
            
            # Pose errors axis
            self.ax_errors.set_xlim(-t_margin * 0.5, t_max + t_margin)
            err_max = max(abs(err_x_array).max(), abs(err_y_array).max(), 
                         abs(err_z_array).max(), 0.01)
            self.ax_errors.set_ylim(-err_max * 1.3, err_max * 1.3)
            
            # Velocities axis
            self.ax_velocities.set_xlim(-t_margin * 0.5, t_max + t_margin)
            if len(vel_x_array) > 0:
                all_vels = np.concatenate([vel_x_array, vel_y_array, vel_z_array])
                vel_max = max(abs(all_vels).max(), 0.001)
                self.ax_velocities.set_ylim(-vel_max * 1.3, vel_max * 1.3)
            
            # Norm axis
            self.ax_norm.set_xlim(-t_margin * 0.5, t_max + t_margin)
            norm_max = max(t_norm_array.max(), 0.01)
            self.ax_norm.set_ylim(0, norm_max * 1.2)
            
            # Trajectory axis - equal aspect
            xy_max = max(abs(err_x_array).max(), abs(err_y_array).max(), 0.02)
            self.ax_trajectory.set_xlim(-xy_max * 1.3, xy_max * 1.3)
            self.ax_trajectory.set_ylim(-xy_max * 1.3, xy_max * 1.3)
        
        # Update text annotations
        if len(err_x_array) > 0:
            self.text_errors.set_text(
                f'X: {err_x_array[-1]*1000:+.1f} mm\n'
                f'Y: {err_y_array[-1]*1000:+.1f} mm\n'
                f'Z: {err_z_array[-1]*1000:+.1f} mm\n'
                f'||t||: {t_norm_array[-1]*1000:.1f} mm')
            
            if len(vel_x_array) > 0:
                self.text_vel.set_text(
                    f'vx: {vel_x_array[-1]*1000:+.2f} mm/s\n'
                    f'vy: {vel_y_array[-1]*1000:+.2f} mm/s\n'
                    f'vz: {vel_z_array[-1]*1000:+.2f} mm/s')
        
        return (self.line_err_x, self.line_err_y, self.line_err_z,
                self.line_vel_x, self.line_vel_y, self.line_vel_z,
                self.line_norm, self.line_traj)
    
    def run(self):
        """Start the plotting animation."""
        self.anim = FuncAnimation(self.fig, self.update_plot,
                                  interval=100, blit=False, cache_frame_data=False)
        plt.show()
    
    def export_data(self, prefix='pbvs'):
        """Export collected data to files."""
        with self.lock:
            if len(self.time_data) == 0:
                rospy.logwarn("[PBVSPlotter] No data to export")
                return
            
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            
            # Save as CSV
            csv_file = f'{prefix}_data_{timestamp}.csv'
            with open(csv_file, 'w') as f:
                f.write('time,err_x,err_y,err_z,depth,vel_x,vel_y,vel_z,t_norm\n')
                n = len(self.time_data)
                for i in range(n):
                    vx = self.vel_x_data[i] if i < len(self.vel_x_data) else 0
                    vy = self.vel_y_data[i] if i < len(self.vel_y_data) else 0
                    vz = self.vel_z_data[i] if i < len(self.vel_z_data) else 0
                    f.write(f'{self.time_data[i]:.4f},{self.err_x_data[i]:.6f},'
                           f'{self.err_y_data[i]:.6f},{self.err_z_data[i]:.6f},'
                           f'{self.depth_data[i]:.6f},{vx:.6f},{vy:.6f},{vz:.6f},'
                           f'{self.t_norm_data[i]:.6f}\n')
            
            rospy.loginfo(f"[PBVSPlotter] Data saved to {csv_file}")
            
            # Save figure as PNG
            png_file = f'{prefix}_plot_{timestamp}.png'
            self.fig.savefig(png_file, dpi=150, facecolor='black', edgecolor='none',
                            bbox_inches='tight')
            rospy.loginfo(f"[PBVSPlotter] Plot saved to {png_file}")
            
            return csv_file, png_file


def plot_from_csv(csv_file):
    """
    Generate plots from a previously saved CSV file.
    
    Usage: python pbvs_plotter_enhanced.py --plot <csv_file>
    """
    import pandas as pd
    
    df = pd.read_csv(csv_file)
    
    plt.style.use('dark_background')
    fig = plt.figure(figsize=(14, 10))
    fig.suptitle(f'PBVS Visual Servoing Results\n{os.path.basename(csv_file)}', 
                fontsize=14, fontweight='bold')
    
    gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 0.8], hspace=0.35, wspace=0.25)
    
    # Pose errors
    ax1 = fig.add_subplot(gs[0, :])
    ax1.plot(df['time'], df['err_x']*1000, 'r-', linewidth=2, label='X')
    ax1.plot(df['time'], df['err_y']*1000, 'g-', linewidth=2, label='Y')
    ax1.plot(df['time'], df['err_z']*1000, 'b-', linewidth=2, label='Z')
    ax1.axhline(y=0, color='white', linestyle='--', alpha=0.5)
    ax1.set_title('Pose Errors', fontsize=12, color='cyan')
    ax1.set_xlabel('Time (s)')
    ax1.set_ylabel('Error (mm)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Velocities
    ax2 = fig.add_subplot(gs[1, :])
    ax2.plot(df['time'], df['vel_x']*1000, 'r-', linewidth=1.8, label='vx')
    ax2.plot(df['time'], df['vel_y']*1000, 'g-', linewidth=1.8, label='vy')
    ax2.plot(df['time'], df['vel_z']*1000, 'b-', linewidth=1.8, label='vz')
    ax2.axhline(y=0, color='white', linestyle='--', alpha=0.5)
    ax2.set_title('Camera Velocities', fontsize=12, color='cyan')
    ax2.set_xlabel('Time (s)')
    ax2.set_ylabel('Velocity (mm/s)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Error norm
    ax3 = fig.add_subplot(gs[2, 0])
    ax3.plot(df['time'], df['t_norm']*1000, 'y-', linewidth=2, label='||t||')
    ax3.set_title('Translation Error Norm', fontsize=11, color='cyan')
    ax3.set_xlabel('Time (s)')
    ax3.set_ylabel('||t|| (mm)')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # XY Trajectory
    ax4 = fig.add_subplot(gs[2, 1])
    ax4.plot(df['err_x']*1000, df['err_y']*1000, 'g-', linewidth=1.5, alpha=0.8)
    ax4.scatter(df['err_x'].iloc[0]*1000, df['err_y'].iloc[0]*1000, c='red', s=100, 
                marker='o', zorder=5, label='start')
    ax4.scatter(df['err_x'].iloc[-1]*1000, df['err_y'].iloc[-1]*1000, c='lime', s=100,
                marker='o', zorder=5, label='end')
    ax4.scatter(0, 0, c='yellow', s=150, marker='*', zorder=5, label='target')
    ax4.axhline(y=0, color='yellow', linestyle='--', alpha=0.5)
    ax4.axvline(x=0, color='yellow', linestyle='--', alpha=0.5)
    ax4.set_title('Pose Error Trajectory (XY)', fontsize=11, color='cyan')
    ax4.set_xlabel('X error (mm)')
    ax4.set_ylabel('Y error (mm)')
    ax4.legend(loc='upper right', fontsize=8)
    ax4.grid(True, alpha=0.3)
    ax4.set_aspect('equal', adjustable='datalim')
    
    plt.tight_layout(rect=[0, 0.02, 1, 0.96])
    
    # Save and show
    output_file = csv_file.replace('.csv', '_analysis.png')
    plt.savefig(output_file, dpi=150, facecolor='black', bbox_inches='tight')
    print(f"Saved analysis plot to {output_file}")
    
    plt.show()


def signal_handler(sig, frame):
    """Handle Ctrl+C gracefully."""
    print("\n[PBVSPlotter] Shutting down...")
    plt.close('all')
    sys.exit(0)


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Enhanced PBVS Plotter - Real-time visualization of position-based visual servoing',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
Examples:
  rosrun ur5e_ibvs pbvs_plotter_enhanced.py              # Real-time plotting
  rosrun ur5e_ibvs pbvs_plotter_enhanced.py --save       # Save data on exit
  python pbvs_plotter_enhanced.py --plot pbvs_data.csv   # Plot from file
        '''
    )
    parser.add_argument('--save', action='store_true',
                        help='Save data and plot to files on exit')
    parser.add_argument('--plot', type=str, metavar='CSV_FILE',
                        help='Plot from a previously saved CSV file')
    parser.add_argument('--max-points', type=int, default=1000,
                        help='Maximum data points to display (default: 1000)')
    
    args, unknown = parser.parse_known_args()
    
    signal.signal(signal.SIGINT, signal_handler)
    
    try:
        if args.plot:
            # Offline plotting from file
            plot_from_csv(args.plot)
        else:
            # Real-time plotting
            plotter = PBVSPlotterEnhanced(max_points=args.max_points, save_data=args.save)
            
            if args.save:
                # Register shutdown hook to save data
                def on_shutdown():
                    plotter.export_data()
                rospy.on_shutdown(on_shutdown)
            
            plotter.run()
            
    except rospy.ROSInterruptException:
        pass
    except Exception as e:
        print(f"[PBVSPlotter] Error: {e}")
        import traceback
        traceback.print_exc()
