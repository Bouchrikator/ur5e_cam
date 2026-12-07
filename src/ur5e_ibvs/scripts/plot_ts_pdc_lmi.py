#!/usr/bin/env python3
"""
Real-time plotter for TS-PDC-LMI IBVS node.

Subscribes to debug topics and plots:
- Raw error e (8D)
- Reduced state x (6D)
- Lyapunov function V and estimated dV/dt
- TS membership weights
- Control signal u

Usage:
  rosrun ur5e_ibvs plot_ts_pdc_lmi.py
"""

import rospy
from std_msgs.msg import Float64MultiArray
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import numpy as np
from collections import deque

# Buffer size for time series
BUFFER_SIZE = 500

class TSPDCLMIPlotter:
    def __init__(self):
        rospy.init_node('ts_pdc_lmi_plotter', anonymous=True)
        
        # Data buffers
        self.time_buf = deque(maxlen=BUFFER_SIZE)
        self.t0 = None
        
        # Error buffers
        self.e_norm_buf = deque(maxlen=BUFFER_SIZE)
        self.x_norm_buf = deque(maxlen=BUFFER_SIZE)
        
        # Lyapunov buffers
        self.V_buf = deque(maxlen=BUFFER_SIZE)
        self.V_dot_buf = deque(maxlen=BUFFER_SIZE)
        
        # TS weights
        self.h_close_buf = deque(maxlen=BUFFER_SIZE)
        self.h_far_buf = deque(maxlen=BUFFER_SIZE)
        self.Z_buf = deque(maxlen=BUFFER_SIZE)
        
        # Control buffers
        self.u_norm_buf = deque(maxlen=BUFFER_SIZE)
        self.u_buf = {i: deque(maxlen=BUFFER_SIZE) for i in range(6)}
        
        # Reduced state components
        self.x_buf = {i: deque(maxlen=BUFFER_SIZE) for i in range(6)}
        
        # Subscribers
        rospy.Subscriber('/ts_ibvs_lmi/ts_weights', Float64MultiArray, self.ts_cb)
        rospy.Subscriber('/ts_ibvs_lmi/lyapunov', Float64MultiArray, self.lyap_cb)
        rospy.Subscriber('/ts_ibvs_lmi/reduced_state', Float64MultiArray, self.state_cb)
        
        # Setup plots
        self.setup_plots()
        
    def ts_cb(self, msg):
        """Callback for TS weights and control data."""
        if len(msg.data) < 15:
            return
        
        t = rospy.Time.now().to_sec()
        if self.t0 is None:
            self.t0 = t
        
        self.time_buf.append(t - self.t0)
        
        # Parse message
        Z = msg.data[0]
        h_close = msg.data[1]
        h_far = msg.data[2]
        u = [msg.data[i] for i in range(3, 9)]  # vx, vy, vz, wx, wy, wz
        u_norm = msg.data[9]
        e_norm = msg.data[10]
        x_norm = msg.data[11]
        
        self.Z_buf.append(Z)
        self.h_close_buf.append(h_close)
        self.h_far_buf.append(h_far)
        self.u_norm_buf.append(u_norm)
        self.e_norm_buf.append(e_norm)
        
        for i in range(6):
            self.u_buf[i].append(u[i])
    
    def lyap_cb(self, msg):
        """Callback for Lyapunov data."""
        if len(msg.data) < 4:
            return
        
        V = msg.data[0]
        V_dot = msg.data[1]
        
        self.V_buf.append(V)
        self.V_dot_buf.append(V_dot)
    
    def state_cb(self, msg):
        """Callback for reduced state x."""
        if len(msg.data) < 7:
            return
        
        for i in range(6):
            self.x_buf[i].append(msg.data[i])
        self.x_norm_buf.append(msg.data[6])
    
    def setup_plots(self):
        """Initialize matplotlib figures."""
        plt.ion()
        
        self.fig, self.axes = plt.subplots(2, 3, figsize=(15, 8))
        self.fig.suptitle('TS-PDC-LMI IBVS Monitor', fontsize=14)
        
        # Subplot 1: Error norms
        self.ax_err = self.axes[0, 0]
        self.ax_err.set_title('Error Norms')
        self.ax_err.set_xlabel('Time (s)')
        self.ax_err.set_ylabel('Norm')
        self.line_e_norm, = self.ax_err.plot([], [], 'b-', label='||e|| (8D)')
        self.line_x_norm, = self.ax_err.plot([], [], 'r-', label='||x|| (6D)')
        self.ax_err.legend()
        self.ax_err.grid(True)
        
        # Subplot 2: Lyapunov function
        self.ax_lyap = self.axes[0, 1]
        self.ax_lyap.set_title('Lyapunov Function V = x^T P x')
        self.ax_lyap.set_xlabel('Time (s)')
        self.ax_lyap.set_ylabel('V')
        self.line_V, = self.ax_lyap.plot([], [], 'g-', label='V')
        self.ax_lyap.legend()
        self.ax_lyap.grid(True)
        
        # Subplot 3: dV/dt estimate
        self.ax_Vdot = self.axes[0, 2]
        self.ax_Vdot.set_title('Lyapunov Derivative (est)')
        self.ax_Vdot.set_xlabel('Time (s)')
        self.ax_Vdot.set_ylabel('dV/dt')
        self.line_Vdot, = self.ax_Vdot.plot([], [], 'm-', label='dV/dt')
        self.ax_Vdot.axhline(y=0, color='k', linestyle='--', alpha=0.5)
        self.ax_Vdot.legend()
        self.ax_Vdot.grid(True)
        
        # Subplot 4: TS Memberships
        self.ax_ts = self.axes[1, 0]
        self.ax_ts.set_title('TS Membership Weights')
        self.ax_ts.set_xlabel('Time (s)')
        self.ax_ts.set_ylabel('Weight')
        self.line_h_close, = self.ax_ts.plot([], [], 'g-', label='h_close')
        self.line_h_far, = self.ax_ts.plot([], [], 'orange', label='h_far')
        self.ax_ts.set_ylim(-0.1, 1.1)
        self.ax_ts.legend()
        self.ax_ts.grid(True)
        
        # Subplot 5: Depth
        self.ax_Z = self.axes[1, 1]
        self.ax_Z.set_title('Estimated Depth')
        self.ax_Z.set_xlabel('Time (s)')
        self.ax_Z.set_ylabel('Z (m)')
        self.line_Z, = self.ax_Z.plot([], [], 'c-', label='Z')
        self.ax_Z.legend()
        self.ax_Z.grid(True)
        
        # Subplot 6: Control norm
        self.ax_u = self.axes[1, 2]
        self.ax_u.set_title('Control Velocity')
        self.ax_u.set_xlabel('Time (s)')
        self.ax_u.set_ylabel('||u||')
        self.line_u_norm, = self.ax_u.plot([], [], 'purple', label='||u||')
        self.ax_u.legend()
        self.ax_u.grid(True)
        
        plt.tight_layout()
    
    def update_plots(self, frame):
        """Animation update function."""
        if len(self.time_buf) < 2:
            return
        
        t = np.array(self.time_buf)
        
        # Update error norms
        if len(self.e_norm_buf) == len(t):
            self.line_e_norm.set_data(t, np.array(self.e_norm_buf))
        if len(self.x_norm_buf) == len(t):
            self.line_x_norm.set_data(t, np.array(self.x_norm_buf))
        self.ax_err.relim()
        self.ax_err.autoscale_view()
        
        # Update Lyapunov
        if len(self.V_buf) == len(t):
            self.line_V.set_data(t, np.array(self.V_buf))
        self.ax_lyap.relim()
        self.ax_lyap.autoscale_view()
        
        if len(self.V_dot_buf) == len(t):
            self.line_Vdot.set_data(t, np.array(self.V_dot_buf))
        self.ax_Vdot.relim()
        self.ax_Vdot.autoscale_view()
        
        # Update TS weights
        if len(self.h_close_buf) == len(t):
            self.line_h_close.set_data(t, np.array(self.h_close_buf))
        if len(self.h_far_buf) == len(t):
            self.line_h_far.set_data(t, np.array(self.h_far_buf))
        self.ax_ts.relim()
        self.ax_ts.autoscale_view()
        
        # Update depth
        if len(self.Z_buf) == len(t):
            self.line_Z.set_data(t, np.array(self.Z_buf))
        self.ax_Z.relim()
        self.ax_Z.autoscale_view()
        
        # Update control norm
        if len(self.u_norm_buf) == len(t):
            self.line_u_norm.set_data(t, np.array(self.u_norm_buf))
        self.ax_u.relim()
        self.ax_u.autoscale_view()
        
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()
    
    def run(self):
        """Main loop."""
        ani = FuncAnimation(self.fig, self.update_plots, interval=100, cache_frame_data=False)
        plt.show(block=True)


if __name__ == '__main__':
    try:
        plotter = TSPDCLMIPlotter()
        plotter.run()
    except rospy.ROSInterruptException:
        pass
