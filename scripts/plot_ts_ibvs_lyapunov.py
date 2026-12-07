#!/usr/bin/env python3
"""
Lyapunov Stability Analysis Plot for TS-IBVS Controller
Records error data and plots V(t) = ½e'e and ||e|| over time
"""

import rospy
from std_msgs.msg import Float64MultiArray
import numpy as np
import matplotlib.pyplot as plt
from collections import deque
import signal
import sys

class TSIBVSLyapunovPlotter:
    def __init__(self, max_duration=60.0):
        rospy.init_node('ts_ibvs_lyapunov_plotter', anonymous=True)
        
        self.max_duration = max_duration
        self.start_time = None
        self.recording = True
        
        # Data storage
        self.times = []
        self.error_norms = []
        self.lyapunov_values = []  # V(t) = 0.5 * e' * e = 0.5 * ||e||^2
        self.errors = []  # Full error vector
        
        # Subscribe to TS-IBVS error topic
        self.sub = rospy.Subscriber('/ts_ibvs/error', Float64MultiArray, self.error_callback)
        
        # Handle Ctrl+C gracefully
        signal.signal(signal.SIGINT, self.signal_handler)
        
        rospy.loginfo("[Lyapunov] Recording TS-IBVS data... Press Ctrl+C to stop and plot")
        
    def error_callback(self, msg):
        if not self.recording:
            return
            
        if self.start_time is None:
            self.start_time = rospy.Time.now()
            
        current_time = (rospy.Time.now() - self.start_time).to_sec()
        
        # Check if we've exceeded max duration
        if current_time > self.max_duration:
            self.recording = False
            rospy.loginfo(f"[Lyapunov] Max duration reached ({self.max_duration}s), stopping recording")
            return
        
        # Extract error vector (first 8 elements are the feature errors)
        if len(msg.data) >= 8:
            error = np.array(msg.data[:8])
            
            # Compute error norm ||e||
            error_norm = np.linalg.norm(error)
            
            # Compute Lyapunov function V(t) = 0.5 * e' * e = 0.5 * ||e||^2
            V = 0.5 * np.dot(error, error)
            
            self.times.append(current_time)
            self.error_norms.append(error_norm)
            self.lyapunov_values.append(V)
            self.errors.append(error.copy())
            
            if len(self.times) % 50 == 0:
                rospy.loginfo(f"[Lyapunov] t={current_time:.1f}s, ||e||={error_norm:.6f}, V={V:.6f}")
    
    def signal_handler(self, sig, frame):
        rospy.loginfo("\n[Lyapunov] Ctrl+C detected, stopping recording...")
        self.recording = False
        
    def plot_results(self):
        if len(self.times) < 2:
            rospy.logerr("[Lyapunov] Not enough data to plot!")
            return
            
        times = np.array(self.times)
        error_norms = np.array(self.error_norms)
        lyapunov_values = np.array(self.lyapunov_values)
        
        # Create figure with two subplots
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
        fig.suptitle('IBVS Lyapunov Stability Analysis', fontsize=14, fontweight='bold')
        
        # Top plot: Lyapunov function V(t)
        ax1.fill_between(times, lyapunov_values, alpha=0.3, color='blue')
        ax1.plot(times, lyapunov_values, 'b-', linewidth=1.5, label=r'$V(t) = \frac{1}{2}e^Te$')
        ax1.set_ylabel(r'Lyapunov Function $V(t)$', fontsize=11)
        ax1.legend(loc='upper right', fontsize=10)
        ax1.grid(True, alpha=0.3)
        ax1.set_xlim([0, times[-1]])
        
        # Add statistics box
        V0 = lyapunov_values[0]
        V_final = lyapunov_values[-1]
        reduction = (1 - V_final/V0) * 100 if V0 > 0 else 0
        
        stats_text = f'$V_0$ = {V0:.4f}\n$V_{{final}}$ = {V_final:.6f}\nReduction: {reduction:.1f}%'
        props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
        ax1.text(0.02, 0.95, stats_text, transform=ax1.transAxes, fontsize=9,
                verticalalignment='top', bbox=props)
        
        # Bottom plot: Error norm ||e||
        ax2.fill_between(times, error_norms, alpha=0.3, color='purple')
        ax2.plot(times, error_norms, color='purple', linewidth=1.5, label=r'$||e||$')
        ax2.set_xlabel('time (s)', fontsize=11)
        ax2.set_ylabel(r'Error Norm $||e||$', fontsize=11)
        ax2.legend(loc='upper right', fontsize=10)
        ax2.grid(True, alpha=0.3)
        ax2.set_xlim([0, times[-1]])
        
        plt.tight_layout()
        
        # Save figure
        timestamp = rospy.Time.now().to_sec()
        filename = f'/home/boucherikator/ur5e_cam/ts_ibvs_lyapunov_{int(timestamp)}.png'
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        rospy.loginfo(f"[Lyapunov] Plot saved to: {filename}")
        
        # Also save CSV data
        csv_filename = f'/home/boucherikator/ur5e_cam/ts_ibvs_lyapunov_data_{int(timestamp)}.csv'
        data = np.column_stack([times, error_norms, lyapunov_values])
        header = 'time,error_norm,lyapunov_V'
        np.savetxt(csv_filename, data, delimiter=',', header=header, comments='')
        rospy.loginfo(f"[Lyapunov] Data saved to: {csv_filename}")
        
        plt.show()
        
    def run(self):
        rate = rospy.Rate(10)
        while not rospy.is_shutdown() and self.recording:
            rate.sleep()
        
        rospy.loginfo(f"[Lyapunov] Recording stopped. Collected {len(self.times)} samples")
        self.plot_results()


def main():
    try:
        plotter = TSIBVSLyapunovPlotter(max_duration=30.0)
        plotter.run()
    except rospy.ROSInterruptException:
        pass

if __name__ == '__main__':
    main()
