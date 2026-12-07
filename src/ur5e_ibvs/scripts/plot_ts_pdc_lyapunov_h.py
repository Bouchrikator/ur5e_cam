#!/usr/bin/env python3
"""
Plot Lyapunov function V(t) and membership functions h1, h2 for TS-PDC-LMI IBVS.

Lyapunov function: V = x' P x, where x = L_hat_pinv @ e (Chaumette reduced error)
Membership functions: h1 = h_far, h2 = h_close (sector nonlinearity)

Subscribes to:
  - /ts_pdc_ibvs/error: [e0..e7, v0..v5] feature errors and velocities
  - /ts_pdc_ibvs/ts_weights: [Z, h_close, h_far, gain_scale, error_norm]

Author: Generated for TS-PDC-LMI IBVS analysis
"""

import rospy
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from std_msgs.msg import Float64MultiArray
import threading
import signal
import sys
import csv
from datetime import datetime

class TSPDCLyapunovPlotter:
    def __init__(self, max_duration=60.0):
        rospy.init_node('ts_pdc_lyapunov_plotter', anonymous=True)
        
        self.max_duration = max_duration
        self.recording = True
        
        # Parameters
        self.Z_min = rospy.get_param('~Z_min', 0.2)
        self.Z_max = rospy.get_param('~Z_max', 1.0)
        self.Z0 = rospy.get_param('~Z0', 0.5)
        
        # Camera intrinsics
        self.px = 554.254691191187
        self.py = 554.254691191187
        self.u0 = 320.5
        self.v0 = 240.5
        
        # Desired features (4 corners of cube at Z0)
        self.s_star = np.array([
            [289.48, 209.48],
            [351.52, 209.48],
            [351.52, 271.52],
            [289.48, 271.52]
        ])
        
        # Compute L_hat_pinv at nominal depth Z0
        self.L_hat = self.build_stacked_interaction_matrix(self.s_star, self.Z0)
        self.L_hat_pinv = np.linalg.pinv(self.L_hat)
        
        # P matrix for Lyapunov: V = x' P x
        # Using P = I for normalized Lyapunov (equivalent to V = ||x||^2)
        self.P = np.eye(6)
        
        # Data storage
        self.times = []
        self.V_values = []      # Lyapunov V = x'Px
        self.h1_values = []     # h_far (Z -> Z_max)
        self.h2_values = []     # h_close (Z -> Z_min)
        self.Z_values = []
        self.error_norms = []   # ||e||
        self.x_norms = []       # ||x|| reduced error norm
        
        self.start_time = None
        self.lock = threading.Lock()
        
        # Current error for Lyapunov calculation
        self.current_error = None
        
        # Handle Ctrl+C gracefully
        signal.signal(signal.SIGINT, self.signal_handler)
        
        # Subscribe to TS-PDC controller topics
        self.error_sub = rospy.Subscriber(
            '/ts_pdc_ibvs/error',
            Float64MultiArray,
            self.error_callback,
            queue_size=10
        )
        
        self.ts_sub = rospy.Subscriber(
            '/ts_pdc_ibvs/ts_weights',
            Float64MultiArray,
            self.ts_weights_callback,
            queue_size=10
        )
        
        rospy.loginfo("=" * 60)
        rospy.loginfo("TS-PDC Lyapunov Plotter initialized")
        rospy.loginfo(f"Z_min={self.Z_min}, Z_max={self.Z_max}, Z0={self.Z0}")
        rospy.loginfo(f"Max duration: {max_duration}s")
        rospy.loginfo("Subscribing to /ts_pdc_ibvs/error and /ts_pdc_ibvs/ts_weights")
        rospy.loginfo("Press Ctrl+C to stop and plot")
        rospy.loginfo("=" * 60)
    
    def signal_handler(self, sig, frame):
        rospy.loginfo("\n[Lyapunov] Ctrl+C detected, stopping recording...")
        self.recording = False
    
    def build_interaction_matrix_point(self, u, v, Z):
        """Build 2x6 interaction matrix for one point."""
        x = (u - self.u0) / self.px
        y = (v - self.v0) / self.py
        
        L = np.array([
            [-1/Z,    0,  x/Z,   x*y,    -(1+x*x),  y],
            [   0, -1/Z,  y/Z, 1+y*y,       -x*y, -x]
        ])
        return L
    
    def build_stacked_interaction_matrix(self, features, Z):
        """Build 8x6 stacked interaction matrix for 4 points."""
        L = []
        for (u, v) in features:
            L.append(self.build_interaction_matrix_point(u, v, Z))
        return np.vstack(L)
    
    def error_callback(self, msg):
        """Process error message from TS-PDC controller."""
        if not self.recording:
            return
        
        # Error message format: [e0..e7, v0..v5] (14 values)
        if len(msg.data) < 8:
            return
        
        # Extract feature error (8 values)
        e = np.array(msg.data[:8])
        
        # Compute reduced error: x = L_hat_pinv @ e
        x = self.L_hat_pinv @ e
        
        # Compute Lyapunov function: V = x' P x
        V = x.T @ self.P @ x
        
        # Store current error for combining with ts_weights
        with self.lock:
            self.current_error = e
    
    def ts_weights_callback(self, msg):
        """Process TS weights message from TS-PDC controller."""
        if not self.recording:
            return
        
        # ts_weights format: [Z, h_close, h_far, gain_scale, error_norm]
        if len(msg.data) < 5:
            return
        
        Z_used = msg.data[0]
        h_close = msg.data[1]  # h2 in our notation
        h_far = msg.data[2]    # h1 in our notation
        error_norm = msg.data[4]
        
        with self.lock:
            if self.start_time is None:
                self.start_time = rospy.Time.now()
            
            current_time = (rospy.Time.now() - self.start_time).to_sec()
            
            # Check max duration
            if current_time > self.max_duration:
                self.recording = False
                rospy.loginfo(f"[Lyapunov] Max duration reached ({self.max_duration}s)")
                return
            
            # Compute Lyapunov if we have error data
            if self.current_error is not None:
                e = self.current_error
                x = self.L_hat_pinv @ e
                V = x.T @ self.P @ x
                x_norm = np.linalg.norm(x)
                
                self.times.append(current_time)
                self.V_values.append(V)
                self.h1_values.append(h_far)    # h_far = h1
                self.h2_values.append(h_close)  # h_close = h2
                self.Z_values.append(Z_used)
                self.error_norms.append(error_norm)
                self.x_norms.append(x_norm)
                
                if len(self.times) % 50 == 0:
                    rospy.loginfo(f"[Lyapunov] t={current_time:.1f}s, V={V:.4f}, "
                                 f"h1={h_far:.2f}, h2={h_close:.2f}, Z={Z_used:.2f}")
    
    def save_data(self, filename=None):
        """Save data to CSV file."""
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"/home/boucherikator/ur5e_cam/ts_pdc_lyapunov_data_{timestamp}.csv"
        
        with self.lock:
            with open(filename, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(['time', 'V', 'h1_far', 'h2_close', 'Z', 'error_norm', 'x_norm'])
                for i in range(len(self.times)):
                    writer.writerow([
                        self.times[i],
                        self.V_values[i],
                        self.h1_values[i],
                        self.h2_values[i],
                        self.Z_values[i],
                        self.error_norms[i],
                        self.x_norms[i]
                    ])
        
        rospy.loginfo(f"[Lyapunov] Data saved to {filename}")
        return filename
    
    def plot_results(self):
        """Create final plots from collected data."""
        with self.lock:
            times = np.array(self.times)
            V_vals = np.array(self.V_values)
            h1_vals = np.array(self.h1_values)
            h2_vals = np.array(self.h2_values)
            Z_vals = np.array(self.Z_values)
            error_norms = np.array(self.error_norms)
        
        if len(times) < 2:
            rospy.logerr("[Lyapunov] Not enough data to plot!")
            return
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # =====================================================
        # FIGURE 1: Lyapunov Function V(t) - ALONE
        # =====================================================
        fig1, ax1 = plt.subplots(figsize=(10, 6))
        
        ax1.fill_between(times, V_vals, alpha=0.3, color='blue')
        ax1.plot(times, V_vals, 'b-', linewidth=2, label=r"$V(t) = x'Px$ (Chaumette reduced error)")
        ax1.set_xlabel('Time (s)', fontsize=12)
        ax1.set_ylabel(r'Lyapunov Function $V(x)$', fontsize=12)
        ax1.set_title('TS-PDC-LMI Lyapunov Function', fontsize=14, fontweight='bold')
        ax1.grid(True, alpha=0.3)
        ax1.legend(loc='upper right', fontsize=11)
        ax1.set_xlim([0, times[-1]])
        
        # Add statistics box
        V0 = V_vals[0]
        V_final = V_vals[-1]
        reduction = (1 - V_final/V0) * 100 if V0 > 0 else 0
        
        stats_text = f'$V_0$ = {V0:.4f}\n$V_{{final}}$ = {V_final:.6f}\nReduction: {reduction:.1f}%'
        props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
        ax1.text(0.02, 0.95, stats_text, transform=ax1.transAxes, fontsize=10,
                verticalalignment='top', bbox=props)
        
        plt.tight_layout()
        fig1.savefig(f'/home/boucherikator/ur5e_cam/ts_pdc_lyapunov_{timestamp}.png', dpi=150, bbox_inches='tight')
        rospy.loginfo(f"[Lyapunov] Lyapunov plot saved")
        
        # =====================================================
        # FIGURE 2: Membership Functions h1 and h2 - SAME GRAPH
        # =====================================================
        fig2, ax2 = plt.subplots(figsize=(10, 6))
        
        ax2.plot(times, h1_vals, 'r-', linewidth=2, label=r'$h_1$ = $h_{far}$ (Z $\rightarrow$ Z$_{max}$)')
        ax2.plot(times, h2_vals, 'g-', linewidth=2, label=r'$h_2$ = $h_{close}$ (Z $\rightarrow$ Z$_{min}$)')
        ax2.set_xlabel('Time (s)', fontsize=12)
        ax2.set_ylabel('Membership Value', fontsize=12)
        ax2.set_title('TS Membership Functions (Sector Nonlinearity)', fontsize=14, fontweight='bold')
        ax2.grid(True, alpha=0.3)
        ax2.set_ylim(-0.05, 1.05)
        ax2.set_xlim([0, times[-1]])
        ax2.legend(loc='right', fontsize=11)
        
        # Add horizontal line at 0.5
        ax2.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5)
        
        # Add text showing h1 + h2 = 1
        ax2.text(0.02, 0.95, r'$h_1 + h_2 = 1$ (convex sum)', 
                transform=ax2.transAxes, fontsize=10,
                verticalalignment='top', 
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        # Add Z range info
        ax2.text(0.98, 0.95, f'Z$_{{min}}$={self.Z_min}m, Z$_{{max}}$={self.Z_max}m', 
                transform=ax2.transAxes, fontsize=10,
                verticalalignment='top', horizontalalignment='right',
                bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))
        
        plt.tight_layout()
        fig2.savefig(f'/home/boucherikator/ur5e_cam/ts_pdc_membership_{timestamp}.png', dpi=150, bbox_inches='tight')
        rospy.loginfo(f"[Lyapunov] Membership plot saved")
        
        # Also save CSV data
        csv_filename = f'/home/boucherikator/ur5e_cam/ts_pdc_lyapunov_data_{timestamp}.csv'
        data = np.column_stack([times, V_vals, h1_vals, h2_vals, Z_vals, error_norms])
        header = 'time,V_lyapunov,h1_far,h2_close,Z,error_norm'
        np.savetxt(csv_filename, data, delimiter=',', header=header, comments='')
        rospy.loginfo(f"[Lyapunov] Data saved to: {csv_filename}")
        
        plt.show()
    
    def run(self):
        """Main run loop - record data then plot."""
        rate = rospy.Rate(10)
        while not rospy.is_shutdown() and self.recording:
            rate.sleep()
        
        rospy.loginfo(f"[Lyapunov] Recording stopped. Collected {len(self.times)} samples")
        self.plot_results()


def main():
    import argparse
    parser = argparse.ArgumentParser(description='TS-PDC Lyapunov and Membership Plotter')
    parser.add_argument('--duration', type=float, default=30.0, help='Recording duration (s)')
    args, _ = parser.parse_known_args()
    
    try:
        plotter = TSPDCLyapunovPlotter(max_duration=args.duration)
        plotter.run()
    except rospy.ROSInterruptException:
        pass


if __name__ == '__main__':
    main()
