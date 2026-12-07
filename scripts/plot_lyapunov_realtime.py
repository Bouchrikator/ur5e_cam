#!/usr/bin/env python3
"""
Real-time Lyapunov Function Plotter for ROS IBVS

This script subscribes to the IBVS error topic and plots the Lyapunov function
V(t) = (1/2) * e^T * e in real-time.

Usage:
    rosrun ur5e_ibvs plot_lyapunov_realtime.py
    
Or:
    python3 plot_lyapunov_realtime.py
"""

import rospy
from std_msgs.msg import Float64MultiArray
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from collections import deque
import threading

class LyapunovPlotter:
    def __init__(self, max_points=500):
        self.max_points = max_points
        
        # Data storage with thread-safe deques
        self.times = deque(maxlen=max_points)
        self.lyapunov_V = deque(maxlen=max_points)
        self.error_norm = deque(maxlen=max_points)
        self.dV_dt = deque(maxlen=max_points)
        self.errors = [deque(maxlen=max_points) for _ in range(8)]
        
        self.start_time = None
        self.prev_V = None
        self.prev_time = 0.0
        self.lock = threading.Lock()
        
        # Setup matplotlib
        plt.style.use('seaborn-v0_8-darkgrid')
        self.fig, self.axes = plt.subplots(2, 2, figsize=(12, 8))
        self.fig.suptitle('IBVS Lyapunov Function - Real-time', fontsize=14, fontweight='bold')
        
        # Initialize plots
        self.setup_plots()
        
        # ROS subscriber
        rospy.init_node('lyapunov_plotter', anonymous=True)
        rospy.Subscriber('/ibvs/error', Float64MultiArray, self.error_callback)
        
        rospy.loginfo("Lyapunov plotter started. Waiting for /ibvs/error messages...")
    
    def setup_plots(self):
        """Initialize the plot lines and labels."""
        
        # Plot 1: Lyapunov function
        self.ax_lyap = self.axes[0, 0]
        self.line_lyap, = self.ax_lyap.plot([], [], 'b-', linewidth=2, label='V(t)')
        self.ax_lyap.set_xlabel('Time (s)')
        self.ax_lyap.set_ylabel('V(t)')
        self.ax_lyap.set_title('Lyapunov Function: V = ½eᵀe')
        self.ax_lyap.legend(loc='upper right')
        self.ax_lyap.grid(True, alpha=0.3)
        
        # Plot 2: Log scale
        self.ax_log = self.axes[0, 1]
        self.line_log, = self.ax_log.semilogy([], [], 'b-', linewidth=2, label='V(t)')
        self.ax_log.set_xlabel('Time (s)')
        self.ax_log.set_ylabel('V(t) [log]')
        self.ax_log.set_title('Lyapunov Function (Log Scale)')
        self.ax_log.legend(loc='upper right')
        self.ax_log.grid(True, alpha=0.3, which='both')
        
        # Plot 3: Error norm
        self.ax_err = self.axes[1, 0]
        self.line_err, = self.ax_err.plot([], [], 'm-', linewidth=2, label='||e||')
        self.ax_err.set_xlabel('Time (s)')
        self.ax_err.set_ylabel('||e||')
        self.ax_err.set_title('Error Norm')
        self.ax_err.legend(loc='upper right')
        self.ax_err.grid(True, alpha=0.3)
        
        # Plot 4: dV/dt
        self.ax_dv = self.axes[1, 1]
        self.line_dv, = self.ax_dv.plot([], [], 'orange', linewidth=1.5, label='dV/dt')
        self.ax_dv.axhline(y=0, color='red', linestyle='--', linewidth=1, alpha=0.7)
        self.ax_dv.set_xlabel('Time (s)')
        self.ax_dv.set_ylabel('dV/dt')
        self.ax_dv.set_title('Lyapunov Derivative (dV/dt < 0 = stable)')
        self.ax_dv.legend(loc='upper right')
        self.ax_dv.grid(True, alpha=0.3)
        
        plt.tight_layout()
    
    def error_callback(self, msg):
        """Process incoming error messages and compute Lyapunov function."""
        
        if len(msg.data) < 8:
            return
        
        # Get current time
        if self.start_time is None:
            self.start_time = rospy.Time.now()
        
        current_time = (rospy.Time.now() - self.start_time).to_sec()
        
        # Extract error components (first 8 values are error)
        error = np.array(msg.data[:8])
        
        # Compute Lyapunov function V = (1/2) * e^T * e
        V = 0.5 * np.sum(error**2)
        err_norm = np.sqrt(np.sum(error**2))
        
        # Compute dV/dt
        dv = 0.0
        if self.prev_V is not None and current_time > self.prev_time:
            dv = (V - self.prev_V) / (current_time - self.prev_time)
        self.prev_V = V
        self.prev_time = current_time
        
        # Thread-safe update
        with self.lock:
            self.times.append(current_time)
            self.lyapunov_V.append(V)
            self.error_norm.append(err_norm)
            self.dV_dt.append(dv)
            for i in range(8):
                self.errors[i].append(error[i])
    
    def update_plot(self, frame):
        """Update the plots with new data."""
        
        with self.lock:
            if len(self.times) < 2:
                return self.line_lyap, self.line_log, self.line_err, self.line_dv
            
            times = list(self.times)
            lyap_V = list(self.lyapunov_V)
            err_norm = list(self.error_norm)
            dv_dt = list(self.dV_dt)
        
        # Update Lyapunov plot
        self.line_lyap.set_data(times, lyap_V)
        self.ax_lyap.relim()
        self.ax_lyap.autoscale_view()
        
        # Update log plot
        valid_V = [max(v, 1e-12) for v in lyap_V]
        self.line_log.set_data(times, valid_V)
        self.ax_log.relim()
        self.ax_log.autoscale_view()
        
        # Update error norm plot
        self.line_err.set_data(times, err_norm)
        self.ax_err.relim()
        self.ax_err.autoscale_view()
        
        # Update dV/dt plot
        self.line_dv.set_data(times, dv_dt)
        self.ax_dv.relim()
        self.ax_dv.autoscale_view()
        
        # Update title with current values
        if lyap_V:
            self.fig.suptitle(f'IBVS Lyapunov Function - V={lyap_V[-1]:.6f}, ||e||={err_norm[-1]:.6f}', 
                           fontsize=12, fontweight='bold')
        
        return self.line_lyap, self.line_log, self.line_err, self.line_dv
    
    def run(self):
        """Start the animation and ROS spin."""
        ani = FuncAnimation(self.fig, self.update_plot, interval=100, blit=False)
        plt.show()


def main():
    try:
        plotter = LyapunovPlotter()
        plotter.run()
    except rospy.ROSInterruptException:
        pass


if __name__ == '__main__':
    main()
