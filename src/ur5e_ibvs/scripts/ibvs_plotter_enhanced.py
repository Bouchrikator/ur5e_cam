#!/usr/bin/env python3
"""
Enhanced IBVS Plotter - Real-time visualization of visual servoing data

This script parses the IBVS log output directly to get ACTUAL pixel errors,
not estimated ones. It displays graphs similar to ViSP's plotting:
https://visp-doc.inria.fr/doxygen/visp-3.5.0/tutorial-franka-ibvs.html

Features:
- Real pixel errors from IBVS node output (not estimated)
- Camera velocities (vx, vy, vz)
- Feature size tracking (depth control)
- Exponential convergence visualization
- Data export to CSV/PNG

Usage:
    rosrun ur5e_ibvs ibvs_plotter_enhanced.py [--save]

Author: UR5e IBVS Project
"""

import rospy
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from geometry_msgs.msg import TwistStamped
from rosgraph_msgs.msg import Log
from collections import deque
import threading
import signal
import sys
import re
import os
from datetime import datetime


class IBVSPlotterEnhanced:
    """
    Enhanced IBVS plotter that parses actual log output for real error values.
    Supports both /rosout log parsing and /ibvs/error topic subscription.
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
        self.err_data = deque(maxlen=max_points)       # Error norm
        self.Z_data = deque(maxlen=max_points)         # Estimated depth
        self.vel_x_data = deque(maxlen=max_points)
        self.vel_y_data = deque(maxlen=max_points)
        self.vel_z_data = deque(maxlen=max_points)
        self.ang_x_data = deque(maxlen=max_points)
        self.ang_y_data = deque(maxlen=max_points)
        self.ang_z_data = deque(maxlen=max_points)
        # Feature errors (8 values: x1,y1,x2,y2,x3,y3,x4,y4 in normalized coords)
        self.feature_errors = deque(maxlen=max_points)
        
        # Thread lock
        self.lock = threading.Lock()
        
        # Start time reference
        self.start_time = None
        
        # Default parameters
        self.u0 = 320  # Image center x
        self.v0 = 240  # Image center y
        
        # Setup matplotlib figure
        self.setup_figure()
        
        # ROS setup
        rospy.init_node('ibvs_plotter_enhanced', anonymous=True)
        
        # Subscribe to /rosout to parse IBVS log messages
        self.log_sub = rospy.Subscriber('/rosout', Log, self.log_callback, queue_size=100)
        
        # Subscribe to /ibvs/error topic for detailed error data
        from std_msgs.msg import Float64MultiArray
        self.error_sub = rospy.Subscriber('/ibvs/error', Float64MultiArray, 
                                          self.error_callback, queue_size=10)
        
        # Also subscribe to twist for backup velocity data
        self.twist_sub = rospy.Subscriber('/servo_server/delta_twist_cmds', 
                                          TwistStamped, self.twist_callback, queue_size=10)
        
        rospy.loginfo("[IBVSPlotter] Enhanced plotter started")
        rospy.loginfo("[IBVSPlotter] Subscribing to /ibvs/error and /rosout")
        rospy.loginfo("[IBVSPlotter] Press Ctrl+C to stop and save data")
        
    def setup_figure(self):
        """Setup matplotlib figure with subplots similar to ViSP tutorial."""
        # Use a clean style
        plt.style.use('dark_background')
        
        self.fig = plt.figure(figsize=(14, 10))
        self.fig.suptitle('IBVS Visual Servoing Monitor\n(Similar to ViSP plotting)', 
                         fontsize=14, fontweight='bold', color='white')
        
        # Create grid for subplots: 3 rows x 2 cols
        gs = self.fig.add_gridspec(3, 2, height_ratios=[1, 1, 1], 
                                   hspace=0.35, wspace=0.25)
        
        # Subplot 1: Error norm (log scale) - like ViSP
        self.ax_error = self.fig.add_subplot(gs[0, 0])
        self.ax_error.set_title('||s - s*|| (Error Norm)', fontsize=12, color='cyan')
        self.ax_error.set_xlabel('Time (s)', fontsize=10)
        self.ax_error.set_ylabel('Error (normalized)', fontsize=10)
        self.ax_error.set_yscale('log')
        self.ax_error.grid(True, alpha=0.3, linestyle='--')
        
        # Subplot 2: Estimated Depth Z
        self.ax_depth = self.fig.add_subplot(gs[0, 1])
        self.ax_depth.set_title('Estimated Depth Z', fontsize=12, color='cyan')
        self.ax_depth.set_xlabel('Time (s)', fontsize=10)
        self.ax_depth.set_ylabel('Z (m)', fontsize=10)
        self.ax_depth.grid(True, alpha=0.3, linestyle='--')
        
        # Subplot 3: Linear Velocities (full width)
        self.ax_lin_vel = self.fig.add_subplot(gs[1, :])
        self.ax_lin_vel.set_title('Camera Linear Velocities vc', fontsize=12, color='cyan')
        self.ax_lin_vel.set_xlabel('Time (s)', fontsize=10)
        self.ax_lin_vel.set_ylabel('Velocity (m/s)', fontsize=10)
        self.ax_lin_vel.grid(True, alpha=0.3, linestyle='--')
        self.ax_lin_vel.axhline(y=0, color='white', linestyle='-', alpha=0.5, linewidth=1)
        
        # Subplot 4: Angular Velocities (full width)
        self.ax_ang_vel = self.fig.add_subplot(gs[2, :])
        self.ax_ang_vel.set_title('Camera Angular Velocities ωc', fontsize=12, color='cyan')
        self.ax_ang_vel.set_xlabel('Time (s)', fontsize=10)
        self.ax_ang_vel.set_ylabel('Angular Velocity (rad/s)', fontsize=10)
        self.ax_ang_vel.grid(True, alpha=0.3, linestyle='--')
        self.ax_ang_vel.axhline(y=0, color='white', linestyle='-', alpha=0.5, linewidth=1)
        
        # Initialize plot lines
        # Error norm
        self.line_err, = self.ax_error.plot([], [], 'c-', label='||e||', linewidth=2)
        self.ax_error.legend(loc='upper right', fontsize=9, framealpha=0.7)
        
        # Depth
        self.line_Z, = self.ax_depth.plot([], [], 'y-', label='Z', linewidth=2)
        self.ax_depth.legend(loc='upper right', fontsize=9, framealpha=0.7)
        
        # Linear velocities
        self.line_vx, = self.ax_lin_vel.plot([], [], 'r-', label='vx', linewidth=1.8)
        self.line_vy, = self.ax_lin_vel.plot([], [], 'g-', label='vy', linewidth=1.8)
        self.line_vz, = self.ax_lin_vel.plot([], [], 'b-', label='vz', linewidth=1.8)
        self.ax_lin_vel.legend(loc='upper right', fontsize=9, framealpha=0.7)
        
        # Angular velocities
        self.line_wx, = self.ax_ang_vel.plot([], [], 'r-', label='ωx', linewidth=1.8)
        self.line_wy, = self.ax_ang_vel.plot([], [], 'g-', label='ωy', linewidth=1.8)
        self.line_wz, = self.ax_ang_vel.plot([], [], 'b-', label='ωz', linewidth=1.8)
        self.ax_ang_vel.legend(loc='upper right', fontsize=9, framealpha=0.7)
        
        # Text annotations
        self.text_error = self.ax_error.text(0.02, 0.95, '', transform=self.ax_error.transAxes,
                                              fontsize=10, verticalalignment='top', color='white',
                                              bbox=dict(boxstyle='round,pad=0.3', facecolor='black', 
                                                       alpha=0.7, edgecolor='cyan'))
        self.text_depth = self.ax_depth.text(0.02, 0.95, '', transform=self.ax_depth.transAxes,
                                              fontsize=10, verticalalignment='top', color='white',
                                              bbox=dict(boxstyle='round,pad=0.3', facecolor='black',
                                                       alpha=0.7, edgecolor='cyan'))
        
        plt.tight_layout(rect=[0, 0.02, 1, 0.96])
    
    def error_callback(self, msg):
        """
        Callback for /ibvs/error topic.
        
        Float64MultiArray format from ur5e_ibvs_node:
        data[0-7]: feature errors (x1,y1,x2,y2,x3,y3,x4,y4)
        data[8-10]: linear velocities (vx, vy, vz)
        data[11-13]: angular velocities (wx, wy, wz)
        """
        if len(msg.data) < 14:
            return
            
        with self.lock:
            if self.start_time is None:
                self.start_time = rospy.Time.now()
            
            current_time = (rospy.Time.now() - self.start_time).to_sec()
            
            # Compute error norm from feature errors
            feature_err = np.array(msg.data[0:8])
            err_norm = np.linalg.norm(feature_err)
            
            # Store data
            self.time_data.append(current_time)
            self.err_data.append(err_norm)
            self.vel_x_data.append(msg.data[8])
            self.vel_y_data.append(msg.data[9])
            self.vel_z_data.append(msg.data[10])
            self.ang_x_data.append(msg.data[11])
            self.ang_y_data.append(msg.data[12])
            self.ang_z_data.append(msg.data[13])
            self.feature_errors.append(feature_err.copy())
        
    def log_callback(self, msg):
        """
        Parse IBVS log messages to extract Z and error data.
        
        Expected format from ur5e_ibvs_node:
        [ur5e_ibvs] Z=0.50 err=0.0025 v=(0.001,0.002,0.003) w=(0.001,0.002,0.003)
        """
        # Only process messages from ur5e_ibvs node
        if 'ur5e_ibvs' not in msg.name and 'ur5e_ibvs' not in msg.msg:
            return
        
        # Pattern to match IBVS output
        # Example: [ur5e_ibvs] Z=0.50 err=0.0025 v=(0.001,0.002,0.003) w=(0.001,0.002,0.003)
        pattern = r'Z=([0-9.]+)\s+err=([0-9.]+)\s+v=\(([^,]+),([^,]+),([^)]+)\)\s+w=\(([^,]+),([^,]+),([^)]+)\)'
        
        match = re.search(pattern, msg.msg)
        
        if match:
            with self.lock:
                Z = float(match.group(1))
                self.Z_data.append(Z)
                
                # If we don't have data from /ibvs/error topic, use log data
                if len(self.time_data) == 0 or self.start_time is None:
                    self.start_time = rospy.Time.now()
                
                # Only add time/error/velocity if we didn't get it from topic callback
                if len(self.Z_data) > len(self.time_data):
                    current_time = (rospy.Time.now() - self.start_time).to_sec()
                    err = float(match.group(2))
                    vx = float(match.group(3))
                    vy = float(match.group(4))
                    vz = float(match.group(5))
                    wx = float(match.group(6))
                    wy = float(match.group(7))
                    wz = float(match.group(8))
                    
                    self.time_data.append(current_time)
                    self.err_data.append(err)
                    self.vel_x_data.append(vx)
                    self.vel_y_data.append(vy)
                    self.vel_z_data.append(vz)
                    self.ang_x_data.append(wx)
                    self.ang_y_data.append(wy)
                    self.ang_z_data.append(wz)
    
    def twist_callback(self, msg):
        """Backup callback for velocity data if log parsing misses it."""
        pass  # Log parsing and /ibvs/error are preferred
    
    def update_plot(self, frame):
        """Update all plots with current data."""
        with self.lock:
            if len(self.time_data) < 2:
                return (self.line_err, self.line_Z,
                       self.line_vx, self.line_vy, self.line_vz,
                       self.line_wx, self.line_wy, self.line_wz)
            
            # Convert to numpy arrays
            time_array = np.array(self.time_data)
            err_array = np.array(self.err_data)
            vel_x_array = np.array(self.vel_x_data)
            vel_y_array = np.array(self.vel_y_data)
            vel_z_array = np.array(self.vel_z_data)
            ang_x_array = np.array(self.ang_x_data)
            ang_y_array = np.array(self.ang_y_data)
            ang_z_array = np.array(self.ang_z_data)
            
            # Z data may have different length, trim to match
            Z_len = min(len(self.Z_data), len(time_array))
            Z_array = np.array(list(self.Z_data)[:Z_len])
            Z_time = time_array[:Z_len]
        
        # Update error norm line
        # Ensure positive values for log scale
        err_plot = np.maximum(err_array, 1e-10)
        self.line_err.set_data(time_array, err_plot)
        
        # Update depth line
        if len(Z_array) > 0:
            self.line_Z.set_data(Z_time, Z_array)
        
        # Update linear velocity lines
        self.line_vx.set_data(time_array, vel_x_array)
        self.line_vy.set_data(time_array, vel_y_array)
        self.line_vz.set_data(time_array, vel_z_array)
        
        # Update angular velocity lines
        self.line_wx.set_data(time_array, ang_x_array)
        self.line_wy.set_data(time_array, ang_y_array)
        self.line_wz.set_data(time_array, ang_z_array)
        
        # Auto-scale axes
        if len(time_array) > 0:
            t_max = time_array[-1]
            t_margin = max(1.0, t_max * 0.05)
            
            # Error axis (log scale)
            self.ax_error.set_xlim(-t_margin * 0.5, t_max + t_margin)
            err_min = max(err_plot.min() * 0.5, 1e-6)
            err_max = err_plot.max() * 2
            self.ax_error.set_ylim(err_min, err_max)
            
            # Depth axis
            self.ax_depth.set_xlim(-t_margin * 0.5, t_max + t_margin)
            if len(Z_array) > 0:
                Z_min = Z_array.min() - 0.1
                Z_max = Z_array.max() + 0.1
                self.ax_depth.set_ylim(max(0, Z_min), Z_max)
            
            # Linear velocities axis
            self.ax_lin_vel.set_xlim(-t_margin * 0.5, t_max + t_margin)
            all_lin_vels = np.concatenate([vel_x_array, vel_y_array, vel_z_array])
            vel_max = max(abs(all_lin_vels).max(), 0.01)
            self.ax_lin_vel.set_ylim(-vel_max * 1.2, vel_max * 1.2)
            
            # Angular velocities axis
            self.ax_ang_vel.set_xlim(-t_margin * 0.5, t_max + t_margin)
            all_ang_vels = np.concatenate([ang_x_array, ang_y_array, ang_z_array])
            ang_max = max(abs(all_ang_vels).max(), 0.01)
            self.ax_ang_vel.set_ylim(-ang_max * 1.2, ang_max * 1.2)
        
        # Update text annotations
        if len(err_array) > 0:
            self.text_error.set_text(f'||e|| = {err_array[-1]:.6f}')
            
        if len(Z_array) > 0:
            self.text_depth.set_text(f'Z = {Z_array[-1]:.3f} m')
        
        return (self.line_err, self.line_Z,
                self.line_vx, self.line_vy, self.line_vz,
                self.line_wx, self.line_wy, self.line_wz)
    
    def run(self):
        """Start the plotting animation."""
        self.anim = FuncAnimation(self.fig, self.update_plot,
                                  interval=100, blit=False, cache_frame_data=False)
        plt.show()
    
    def export_data(self, prefix='ibvs'):
        """Export collected data to files."""
        with self.lock:
            if len(self.time_data) == 0:
                rospy.logwarn("[IBVSPlotter] No data to export")
                return
            
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            
            # Save as CSV
            csv_file = f'{prefix}_data_{timestamp}.csv'
            with open(csv_file, 'w') as f:
                f.write('time,err_norm,Z,vx,vy,vz,wx,wy,wz\n')
                for i in range(len(self.time_data)):
                    Z_val = self.Z_data[i] if i < len(self.Z_data) else 0.0
                    f.write(f'{self.time_data[i]:.4f},{self.err_data[i]:.6f},'
                           f'{Z_val:.4f},{self.vel_x_data[i]:.6f},'
                           f'{self.vel_y_data[i]:.6f},{self.vel_z_data[i]:.6f},'
                           f'{self.ang_x_data[i]:.6f},{self.ang_y_data[i]:.6f},'
                           f'{self.ang_z_data[i]:.6f}\n')
            
            rospy.loginfo(f"[IBVSPlotter] Data saved to {csv_file}")
            
            # Save figure as PNG
            png_file = f'{prefix}_plot_{timestamp}.png'
            self.fig.savefig(png_file, dpi=150, facecolor='black', edgecolor='none',
                            bbox_inches='tight')
            rospy.loginfo(f"[IBVSPlotter] Plot saved to {png_file}")
            
            return csv_file, png_file


def plot_from_csv(csv_file):
    """
    Generate plots from a previously saved CSV file.
    
    Usage: python ibvs_plotter_enhanced.py --plot <csv_file>
    """
    import pandas as pd
    
    df = pd.read_csv(csv_file)
    
    plt.style.use('dark_background')
    fig = plt.figure(figsize=(14, 10))
    fig.suptitle(f'IBVS Visual Servoing Results\n{os.path.basename(csv_file)}', 
                fontsize=14, fontweight='bold')
    
    gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 1], hspace=0.35, wspace=0.25)
    
    # Error norm (log scale)
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.semilogy(df['time'], df['err_norm'], 'c-', linewidth=2, label='||e||')
    ax1.set_title('||s - s*|| (Error Norm)', fontsize=12, color='cyan')
    ax1.set_xlabel('Time (s)')
    ax1.set_ylabel('Error (normalized)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Depth Z
    ax2 = fig.add_subplot(gs[0, 1])
    if 'Z' in df.columns:
        ax2.plot(df['time'], df['Z'], 'y-', linewidth=2, label='Z')
    ax2.set_title('Estimated Depth Z', fontsize=12, color='cyan')
    ax2.set_xlabel('Time (s)')
    ax2.set_ylabel('Z (m)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Linear Velocities
    ax3 = fig.add_subplot(gs[1, :])
    ax3.plot(df['time'], df['vx'], 'r-', linewidth=1.8, label='vx')
    ax3.plot(df['time'], df['vy'], 'g-', linewidth=1.8, label='vy')
    ax3.plot(df['time'], df['vz'], 'b-', linewidth=1.8, label='vz')
    ax3.axhline(y=0, color='white', linestyle='--', alpha=0.5)
    ax3.set_title('Camera Linear Velocities', fontsize=12, color='cyan')
    ax3.set_xlabel('Time (s)')
    ax3.set_ylabel('Velocity (m/s)')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Angular Velocities
    ax4 = fig.add_subplot(gs[2, :])
    ax4.plot(df['time'], df['wx'], 'r-', linewidth=1.8, label='ωx')
    ax4.plot(df['time'], df['wy'], 'g-', linewidth=1.8, label='ωy')
    ax4.plot(df['time'], df['wz'], 'b-', linewidth=1.8, label='ωz')
    ax4.axhline(y=0, color='white', linestyle='--', alpha=0.5)
    ax4.set_title('Camera Angular Velocities', fontsize=12, color='cyan')
    ax4.set_xlabel('Time (s)')
    ax4.set_ylabel('Angular Velocity (rad/s)')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout(rect=[0, 0.02, 1, 0.96])
    
    # Save and show
    output_file = csv_file.replace('.csv', '_analysis.png')
    plt.savefig(output_file, dpi=150, facecolor='black', bbox_inches='tight')
    print(f"Saved analysis plot to {output_file}")
    
    plt.show()


def signal_handler(sig, frame):
    """Handle Ctrl+C gracefully."""
    print("\n[IBVSPlotter] Shutting down...")
    plt.close('all')
    sys.exit(0)


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Enhanced IBVS Plotter - Real-time visualization of visual servoing',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
Examples:
  rosrun ur5e_ibvs ibvs_plotter_enhanced.py              # Real-time plotting
  rosrun ur5e_ibvs ibvs_plotter_enhanced.py --save       # Save data on exit
  python ibvs_plotter_enhanced.py --plot ibvs_data.csv   # Plot from file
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
            plotter = IBVSPlotterEnhanced(max_points=args.max_points, save_data=args.save)
            
            if args.save:
                # Register shutdown hook to save data
                def on_shutdown():
                    plotter.export_data()
                rospy.on_shutdown(on_shutdown)
            
            plotter.run()
            
    except rospy.ROSInterruptException:
        pass
    except Exception as e:
        print(f"[IBVSPlotter] Error: {e}")
        import traceback
        traceback.print_exc()
