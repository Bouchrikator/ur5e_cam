#!/usr/bin/env python3
"""
Enhanced Hybrid VS Plotter - Real-time visualization of 2½D Visual Servoing

This script visualizes the Hybrid Visual Servo performance:
- Translation feature errors (x, y, log(Z/Z*))
- Rotation errors (θu axis-angle)
- Camera velocities (v_c, ω_c)
- Feature trajectory in image plane

Reference: Chaumette & Hutchinson 2007

Usage:
    rosrun ur5e_ibvs hybrid_vs_plotter_enhanced.py [--save]
"""

import rospy
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from std_msgs.msg import Float64MultiArray
from geometry_msgs.msg import TwistStamped
from rosgraph_msgs.msg import Log
from collections import deque
import threading
import signal
import sys
import re
import os
from datetime import datetime


class HybridVSPlotterEnhanced:
    """
    Enhanced plotter for Hybrid 2½D Visual Servoing.
    """
    
    def __init__(self, max_points=1000, save_data=False):
        self.max_points = max_points
        self.save_data = save_data
        
        # Data storage using deques
        self.time_data = deque(maxlen=max_points)
        # Translation errors (e_x, e_y, e_log_z)
        self.e_x_data = deque(maxlen=max_points)
        self.e_y_data = deque(maxlen=max_points)
        self.e_logz_data = deque(maxlen=max_points)
        # Rotation errors (θu)
        self.theta_x_data = deque(maxlen=max_points)
        self.theta_y_data = deque(maxlen=max_points)
        self.theta_z_data = deque(maxlen=max_points)
        # Translation velocities
        self.vx_data = deque(maxlen=max_points)
        self.vy_data = deque(maxlen=max_points)
        self.vz_data = deque(maxlen=max_points)
        # Rotation velocities
        self.wx_data = deque(maxlen=max_points)
        self.wy_data = deque(maxlen=max_points)
        self.wz_data = deque(maxlen=max_points)
        
        # Thread lock
        self.lock = threading.Lock()
        
        # Start time reference
        self.start_time = None
        
        # Setup matplotlib figure
        self.setup_figure()
        
        # ROS setup
        rospy.init_node('hybrid_vs_plotter_enhanced', anonymous=True)
        
        # Subscribe to error topic
        self.error_sub = rospy.Subscriber('/hybrid_vs/error', Float64MultiArray, 
                                          self.error_callback, queue_size=100)
        
        # Also subscribe to /rosout for log parsing
        self.log_sub = rospy.Subscriber('/rosout', Log, self.log_callback, queue_size=100)
        
        rospy.loginfo("[Hybrid VS Plotter] Enhanced plotter started")
        rospy.loginfo("[Hybrid VS Plotter] Subscribing to /hybrid_vs/error")
        
    def setup_figure(self):
        """Setup matplotlib figure with subplots."""
        plt.style.use('dark_background')
        
        self.fig = plt.figure(figsize=(14, 10))
        self.fig.suptitle('Hybrid 2½D Visual Servoing Monitor\n(IBVS Translation + PBVS Rotation)', 
                         fontsize=14, fontweight='bold', color='white')
        
        # Create grid for subplots
        gs = self.fig.add_gridspec(3, 2, height_ratios=[1, 1, 0.8], 
                                   hspace=0.35, wspace=0.25)
        
        # Subplot 1: Translation Feature Errors (full width)
        self.ax_trans = self.fig.add_subplot(gs[0, :])
        self.ax_trans.set_title('Translation Feature Errors (IBVS): s - s*', fontsize=12, color='cyan')
        self.ax_trans.set_xlabel('Time (s)', fontsize=10)
        self.ax_trans.set_ylabel('Error', fontsize=10)
        self.ax_trans.grid(True, alpha=0.3, linestyle='--')
        self.ax_trans.axhline(y=0, color='white', linestyle='-', alpha=0.5, linewidth=1)
        
        # Subplot 2: Camera Velocities (full width)
        self.ax_vel = self.fig.add_subplot(gs[1, :])
        self.ax_vel.set_title('Camera Velocities v_c', fontsize=12, color='cyan')
        self.ax_vel.set_xlabel('Time (s)', fontsize=10)
        self.ax_vel.set_ylabel('Velocity (m/s)', fontsize=10)
        self.ax_vel.grid(True, alpha=0.3, linestyle='--')
        self.ax_vel.axhline(y=0, color='white', linestyle='-', alpha=0.5, linewidth=1)
        
        # Subplot 3a: Rotation errors (θu)
        self.ax_rot = self.fig.add_subplot(gs[2, 0])
        self.ax_rot.set_title('Rotation Error θu (PBVS)', fontsize=11, color='cyan')
        self.ax_rot.set_xlabel('Time (s)', fontsize=10)
        self.ax_rot.set_ylabel('θu (rad)', fontsize=10)
        self.ax_rot.grid(True, alpha=0.3, linestyle='--')
        self.ax_rot.axhline(y=0, color='white', linestyle='-', alpha=0.5, linewidth=1)
        
        # Subplot 3b: Error norm convergence
        self.ax_norm = self.fig.add_subplot(gs[2, 1])
        self.ax_norm.set_title('Error Norm Convergence', fontsize=11, color='cyan')
        self.ax_norm.set_xlabel('Time (s)', fontsize=10)
        self.ax_norm.set_ylabel('||e||', fontsize=10)
        self.ax_norm.grid(True, alpha=0.3, linestyle='--')
        
        # Initialize plot lines
        # Translation errors
        self.line_ex, = self.ax_trans.plot([], [], 'r-', label='e_x (norm)', linewidth=2, alpha=0.9)
        self.line_ey, = self.ax_trans.plot([], [], 'g-', label='e_y (norm)', linewidth=2, alpha=0.9)
        self.line_ez, = self.ax_trans.plot([], [], 'b-', label='e_log(Z)', linewidth=2, alpha=0.9)
        self.ax_trans.legend(loc='upper right', fontsize=9, framealpha=0.7)
        
        # Velocities
        self.line_vx, = self.ax_vel.plot([], [], 'r-', label='vx', linewidth=1.8)
        self.line_vy, = self.ax_vel.plot([], [], 'g-', label='vy', linewidth=1.8)
        self.line_vz, = self.ax_vel.plot([], [], 'b-', label='vz', linewidth=1.8)
        self.ax_vel.legend(loc='upper right', fontsize=9, framealpha=0.7)
        
        # Rotation errors
        self.line_thx, = self.ax_rot.plot([], [], 'r-', label='θu_x', linewidth=1.8)
        self.line_thy, = self.ax_rot.plot([], [], 'g-', label='θu_y', linewidth=1.8)
        self.line_thz, = self.ax_rot.plot([], [], 'b-', label='θu_z', linewidth=1.8)
        self.ax_rot.legend(loc='upper right', fontsize=9, framealpha=0.7)
        
        # Error norm
        self.line_norm_t, = self.ax_norm.plot([], [], 'c-', label='||e_t||', linewidth=2)
        self.line_norm_r, = self.ax_norm.plot([], [], 'm-', label='||θu||', linewidth=2)
        self.ax_norm.legend(loc='upper right', fontsize=9, framealpha=0.7)
        
        # Text annotations
        self.text_trans = self.ax_trans.text(0.02, 0.95, '', transform=self.ax_trans.transAxes,
                                              fontsize=10, verticalalignment='top', color='white',
                                              bbox=dict(boxstyle='round,pad=0.3', facecolor='black', 
                                                       alpha=0.7, edgecolor='cyan'))
        self.text_vel = self.ax_vel.text(0.02, 0.95, '', transform=self.ax_vel.transAxes,
                                          fontsize=10, verticalalignment='top', color='white',
                                          bbox=dict(boxstyle='round,pad=0.3', facecolor='black',
                                                   alpha=0.7, edgecolor='cyan'))
        
        plt.tight_layout(rect=[0, 0.02, 1, 0.96])
        
    def error_callback(self, msg):
        """Handle error message from hybrid VS node."""
        # Format: [e_x, e_y, e_logz, θu_x, θu_y, θu_z, vx, vy, vz, wx, wy, wz]
        if len(msg.data) >= 12:
            with self.lock:
                if self.start_time is None:
                    self.start_time = rospy.Time.now()
                
                current_time = (rospy.Time.now() - self.start_time).to_sec()
                
                self.time_data.append(current_time)
                self.e_x_data.append(msg.data[0])
                self.e_y_data.append(msg.data[1])
                self.e_logz_data.append(msg.data[2])
                self.theta_x_data.append(msg.data[3])
                self.theta_y_data.append(msg.data[4])
                self.theta_z_data.append(msg.data[5])
                self.vx_data.append(msg.data[6])
                self.vy_data.append(msg.data[7])
                self.vz_data.append(msg.data[8])
                self.wx_data.append(msg.data[9])
                self.wy_data.append(msg.data[10])
                self.wz_data.append(msg.data[11])
    
    def log_callback(self, msg):
        """Parse log messages as backup."""
        # Pattern: [Hybrid VS] e=(ex,ey,ez) θu=(thx,thy,thz) v=(vx,vy,vz) ||e||=norm
        if 'Hybrid VS' not in msg.msg:
            return
        
        pattern = r'e=\(([^,]+),([^,]+),([^)]+)\)\s+θu=\(([^,]+),([^,]+),([^)]+)\)\s+v=\(([^,]+),([^,]+),([^)]+)\)'
        match = re.search(pattern, msg.msg)
        
        if match:
            with self.lock:
                if self.start_time is None:
                    self.start_time = rospy.Time.now()
                
                current_time = (rospy.Time.now() - self.start_time).to_sec()
                
                self.time_data.append(current_time)
                self.e_x_data.append(float(match.group(1)))
                self.e_y_data.append(float(match.group(2)))
                self.e_logz_data.append(float(match.group(3)))
                self.theta_x_data.append(float(match.group(4)))
                self.theta_y_data.append(float(match.group(5)))
                self.theta_z_data.append(float(match.group(6)))
                self.vx_data.append(float(match.group(7)))
                self.vy_data.append(float(match.group(8)))
                self.vz_data.append(float(match.group(9)))
                # Rotation velocities not in log, use zeros
                self.wx_data.append(0)
                self.wy_data.append(0)
                self.wz_data.append(0)
    
    def update_plot(self, frame):
        """Update all plots with current data."""
        with self.lock:
            if len(self.time_data) < 2:
                return (self.line_ex, self.line_ey, self.line_ez,
                       self.line_vx, self.line_vy, self.line_vz,
                       self.line_thx, self.line_thy, self.line_thz,
                       self.line_norm_t, self.line_norm_r)
            
            # Convert to numpy arrays
            time_array = np.array(self.time_data)
            ex_array = np.array(self.e_x_data)
            ey_array = np.array(self.e_y_data)
            ez_array = np.array(self.e_logz_data)
            thx_array = np.array(self.theta_x_data)
            thy_array = np.array(self.theta_y_data)
            thz_array = np.array(self.theta_z_data)
            vx_array = np.array(self.vx_data)
            vy_array = np.array(self.vy_data)
            vz_array = np.array(self.vz_data)
        
        # Update translation error lines
        self.line_ex.set_data(time_array, ex_array)
        self.line_ey.set_data(time_array, ey_array)
        self.line_ez.set_data(time_array, ez_array)
        
        # Update velocity lines
        self.line_vx.set_data(time_array, vx_array)
        self.line_vy.set_data(time_array, vy_array)
        self.line_vz.set_data(time_array, vz_array)
        
        # Update rotation error lines
        self.line_thx.set_data(time_array, thx_array)
        self.line_thy.set_data(time_array, thy_array)
        self.line_thz.set_data(time_array, thz_array)
        
        # Update error norm
        norm_t = np.sqrt(ex_array**2 + ey_array**2 + ez_array**2)
        norm_r = np.sqrt(thx_array**2 + thy_array**2 + thz_array**2)
        self.line_norm_t.set_data(time_array, norm_t)
        self.line_norm_r.set_data(time_array, norm_r)
        
        # Auto-scale axes
        if len(time_array) > 0:
            t_min, t_max = 0, time_array[-1]
            t_margin = max(1.0, t_max * 0.05)
            
            # Translation errors axis
            self.ax_trans.set_xlim(-t_margin * 0.5, t_max + t_margin)
            err_max = max(abs(ex_array).max(), abs(ey_array).max(), abs(ez_array).max(), 0.01)
            self.ax_trans.set_ylim(-err_max * 1.3, err_max * 1.3)
            
            # Velocities axis
            self.ax_vel.set_xlim(-t_margin * 0.5, t_max + t_margin)
            all_vels = np.concatenate([vx_array, vy_array, vz_array])
            vel_max = max(abs(all_vels).max(), 0.001)
            self.ax_vel.set_ylim(-vel_max * 1.3, vel_max * 1.3)
            
            # Rotation errors axis
            self.ax_rot.set_xlim(-t_margin * 0.5, t_max + t_margin)
            rot_max = max(abs(thx_array).max(), abs(thy_array).max(), abs(thz_array).max(), 0.001)
            self.ax_rot.set_ylim(-rot_max * 1.3, rot_max * 1.3)
            
            # Error norm axis
            self.ax_norm.set_xlim(-t_margin * 0.5, t_max + t_margin)
            self.ax_norm.set_ylim(0, max(norm_t.max(), norm_r.max(), 0.01) * 1.2)
        
        # Update text annotations
        if len(ex_array) > 0:
            self.text_trans.set_text(
                f'e_x: {ex_array[-1]:+.4f}\n'
                f'e_y: {ey_array[-1]:+.4f}\n'
                f'e_log(Z): {ez_array[-1]:+.4f}\n'
                f'||e_t||: {norm_t[-1]:.4f}')
            
            self.text_vel.set_text(
                f'vx: {vx_array[-1]*1000:+.2f} mm/s\n'
                f'vy: {vy_array[-1]*1000:+.2f} mm/s\n'
                f'vz: {vz_array[-1]*1000:+.2f} mm/s')
        
        return (self.line_ex, self.line_ey, self.line_ez,
                self.line_vx, self.line_vy, self.line_vz,
                self.line_thx, self.line_thy, self.line_thz,
                self.line_norm_t, self.line_norm_r)
    
    def run(self):
        """Start the plotting animation."""
        self.anim = FuncAnimation(self.fig, self.update_plot,
                                  interval=100, blit=False, cache_frame_data=False)
        plt.show()
    
    def export_data(self, prefix='hybrid_vs'):
        """Export collected data to files."""
        with self.lock:
            if len(self.time_data) == 0:
                rospy.logwarn("[Hybrid VS Plotter] No data to export")
                return
            
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            
            # Save as CSV
            csv_file = f'{prefix}_data_{timestamp}.csv'
            with open(csv_file, 'w') as f:
                f.write('time,e_x,e_y,e_logz,theta_x,theta_y,theta_z,vx,vy,vz,wx,wy,wz\n')
                for i in range(len(self.time_data)):
                    f.write(f'{self.time_data[i]:.4f},{self.e_x_data[i]:.6f},'
                           f'{self.e_y_data[i]:.6f},{self.e_logz_data[i]:.6f},'
                           f'{self.theta_x_data[i]:.6f},{self.theta_y_data[i]:.6f},'
                           f'{self.theta_z_data[i]:.6f},{self.vx_data[i]:.6f},'
                           f'{self.vy_data[i]:.6f},{self.vz_data[i]:.6f},'
                           f'{self.wx_data[i]:.6f},{self.wy_data[i]:.6f},{self.wz_data[i]:.6f}\n')
            
            rospy.loginfo(f"[Hybrid VS Plotter] Data saved to {csv_file}")
            
            # Save figure as PNG
            png_file = f'{prefix}_plot_{timestamp}.png'
            self.fig.savefig(png_file, dpi=150, facecolor='black', edgecolor='none',
                            bbox_inches='tight')
            rospy.loginfo(f"[Hybrid VS Plotter] Plot saved to {png_file}")
            
            return csv_file, png_file


def signal_handler(sig, frame):
    """Handle Ctrl+C gracefully."""
    print("\n[Hybrid VS Plotter] Shutting down...")
    plt.close('all')
    sys.exit(0)


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Enhanced Hybrid 2½D VS Plotter',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
Examples:
  rosrun ur5e_ibvs hybrid_vs_plotter_enhanced.py              # Real-time plotting
  rosrun ur5e_ibvs hybrid_vs_plotter_enhanced.py --save       # Save data on exit
        '''
    )
    parser.add_argument('--save', action='store_true',
                        help='Save data and plot to files on exit')
    parser.add_argument('--max-points', type=int, default=1000,
                        help='Maximum data points to display (default: 1000)')
    
    args, unknown = parser.parse_known_args()
    
    signal.signal(signal.SIGINT, signal_handler)
    
    try:
        plotter = HybridVSPlotterEnhanced(max_points=args.max_points, save_data=args.save)
        
        if args.save:
            def on_shutdown():
                plotter.export_data()
            rospy.on_shutdown(on_shutdown)
        
        plotter.run()
            
    except rospy.ROSInterruptException:
        pass
    except Exception as e:
        print(f"[Hybrid VS Plotter] Error: {e}")
        import traceback
        traceback.print_exc()
