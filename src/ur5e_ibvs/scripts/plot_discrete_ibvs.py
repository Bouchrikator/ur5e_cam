#!/usr/bin/env python3
"""
plot_discrete_ibvs.py - Real-time visualization of discrete-time IBVS model

This script subscribes to the discrete-time IBVS debug topics and displays:
1. Error vector e(k) over time
2. Interaction matrix L(k) elements
3. Input matrix B(k) = T_s * L(k)
4. Sampling period dt
5. Predicted vs actual error comparison

Topics subscribed:
  /ts_ibvs/discrete_e      - Error vector e(k) (8x1)
  /ts_ibvs/discrete_L      - Interaction matrix L(k) (8x6, row-major)
  /ts_ibvs/discrete_B      - Input matrix B(k) (8x6, row-major)
  /ts_ibvs/dt              - Sampling period T_s
  /ts_ibvs/discrete_s      - Current features s(k) (8x1)
  /ts_ibvs/discrete_s_star - Desired features s* (8x1)
  /ts_ibvs/e_pred          - Predicted error e(k+1) (8x1)

Usage:
  rosrun ur5e_ibvs plot_discrete_ibvs.py

Author: Generated for UR5e Gazebo simulation
"""

import rospy
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from std_msgs.msg import Float64MultiArray
from collections import deque

class DiscreteIBVSPlotter:
    def __init__(self):
        rospy.init_node('discrete_ibvs_plotter', anonymous=True)
        
        # Data buffers (circular buffers for plotting)
        self.max_samples = 500
        self.time_buffer = deque(maxlen=self.max_samples)
        self.e_buffer = deque(maxlen=self.max_samples)        # 8x1 error
        self.e_norm_buffer = deque(maxlen=self.max_samples)   # ||e||
        self.dt_buffer = deque(maxlen=self.max_samples)       # sampling period
        self.e_pred_buffer = deque(maxlen=self.max_samples)   # 8x1 predicted error
        self.e_pred_norm_buffer = deque(maxlen=self.max_samples)
        
        # Current values
        self.current_e = np.zeros(8)
        self.current_L = np.zeros((8, 6))
        self.current_B = np.zeros((8, 6))
        self.current_dt = 0.0333
        self.current_s = np.zeros(8)
        self.current_s_star = np.zeros(8)
        self.current_e_pred = np.zeros(8)
        
        self.start_time = rospy.Time.now()
        self.last_update = rospy.Time.now()
        
        # Subscribers
        rospy.Subscriber('/ts_ibvs/discrete_e', Float64MultiArray, self.e_callback)
        rospy.Subscriber('/ts_ibvs/discrete_L', Float64MultiArray, self.L_callback)
        rospy.Subscriber('/ts_ibvs/discrete_B', Float64MultiArray, self.B_callback)
        rospy.Subscriber('/ts_ibvs/dt', Float64MultiArray, self.dt_callback)
        rospy.Subscriber('/ts_ibvs/discrete_s', Float64MultiArray, self.s_callback)
        rospy.Subscriber('/ts_ibvs/discrete_s_star', Float64MultiArray, self.s_star_callback)
        rospy.Subscriber('/ts_ibvs/e_pred', Float64MultiArray, self.e_pred_callback)
        
        # Setup figure
        self.setup_figure()
        
        rospy.loginfo("[DiscreteIBVSPlotter] Initialized, waiting for data...")
        
    def e_callback(self, msg):
        if len(msg.data) >= 8:
            self.current_e = np.array(msg.data[:8])
            t = (rospy.Time.now() - self.start_time).to_sec()
            self.time_buffer.append(t)
            self.e_buffer.append(self.current_e.copy())
            self.e_norm_buffer.append(np.linalg.norm(self.current_e))
            self.last_update = rospy.Time.now()
    
    def L_callback(self, msg):
        if len(msg.data) >= 48:
            # Row-major: reshape to 8x6
            self.current_L = np.array(msg.data[:48]).reshape(8, 6)
    
    def B_callback(self, msg):
        if len(msg.data) >= 48:
            self.current_B = np.array(msg.data[:48]).reshape(8, 6)
    
    def dt_callback(self, msg):
        if len(msg.data) >= 1:
            self.current_dt = msg.data[0]
            self.dt_buffer.append(self.current_dt)
    
    def s_callback(self, msg):
        if len(msg.data) >= 8:
            self.current_s = np.array(msg.data[:8])
    
    def s_star_callback(self, msg):
        if len(msg.data) >= 8:
            self.current_s_star = np.array(msg.data[:8])
    
    def e_pred_callback(self, msg):
        if len(msg.data) >= 8:
            self.current_e_pred = np.array(msg.data[:8])
            self.e_pred_buffer.append(self.current_e_pred.copy())
            self.e_pred_norm_buffer.append(np.linalg.norm(self.current_e_pred))
    
    def setup_figure(self):
        plt.style.use('dark_background')
        self.fig = plt.figure(figsize=(16, 10))
        self.fig.suptitle('Discrete-Time IBVS Model Monitor', fontsize=14, fontweight='bold')
        
        # Create subplots
        gs = self.fig.add_gridspec(3, 3, hspace=0.35, wspace=0.3)
        
        # Plot 1: Error norm over time
        self.ax_e_norm = self.fig.add_subplot(gs[0, 0])
        self.ax_e_norm.set_title('Error Norm ||e(k)||')
        self.ax_e_norm.set_xlabel('Time [s]')
        self.ax_e_norm.set_ylabel('||e||')
        self.line_e_norm, = self.ax_e_norm.plot([], [], 'c-', linewidth=1.5, label='||e(k)||')
        self.line_e_pred_norm, = self.ax_e_norm.plot([], [], 'r--', linewidth=1, label='||e_pred||')
        self.ax_e_norm.legend(loc='upper right', fontsize=8)
        self.ax_e_norm.grid(True, alpha=0.3)
        
        # Plot 2: Error components
        self.ax_e_comp = self.fig.add_subplot(gs[0, 1])
        self.ax_e_comp.set_title('Error Components e(k)')
        self.ax_e_comp.set_xlabel('Time [s]')
        self.ax_e_comp.set_ylabel('Error')
        self.e_lines = []
        colors = plt.cm.tab10(np.linspace(0, 1, 8))
        for i in range(8):
            line, = self.ax_e_comp.plot([], [], color=colors[i], linewidth=1, label=f'e{i}')
            self.e_lines.append(line)
        self.ax_e_comp.legend(loc='upper right', fontsize=7, ncol=2)
        self.ax_e_comp.grid(True, alpha=0.3)
        
        # Plot 3: Sampling period dt
        self.ax_dt = self.fig.add_subplot(gs[0, 2])
        self.ax_dt.set_title('Sampling Period T_s')
        self.ax_dt.set_xlabel('Sample')
        self.ax_dt.set_ylabel('dt [s]')
        self.line_dt, = self.ax_dt.plot([], [], 'g-', linewidth=1)
        self.ax_dt.axhline(y=0.0333, color='yellow', linestyle='--', alpha=0.5, label='30 Hz')
        self.ax_dt.legend(loc='upper right', fontsize=8)
        self.ax_dt.grid(True, alpha=0.3)
        
        # Plot 4: Interaction matrix L(k) heatmap
        self.ax_L = self.fig.add_subplot(gs[1, 0])
        self.ax_L.set_title('Interaction Matrix L(k) [8×6]')
        self.im_L = self.ax_L.imshow(np.zeros((8, 6)), cmap='RdBu', aspect='auto', 
                                      vmin=-5, vmax=5)
        self.ax_L.set_xlabel('Column (v_x, v_y, v_z, ω_x, ω_y, ω_z)')
        self.ax_L.set_ylabel('Row (features)')
        self.ax_L.set_xticks(range(6))
        self.ax_L.set_xticklabels(['vx', 'vy', 'vz', 'ωx', 'ωy', 'ωz'], fontsize=8)
        self.cb_L = self.fig.colorbar(self.im_L, ax=self.ax_L, shrink=0.8)
        
        # Plot 5: Input matrix B(k) = T_s * L(k) heatmap
        self.ax_B = self.fig.add_subplot(gs[1, 1])
        self.ax_B.set_title('Input Matrix B(k) = T_s·L(k) [8×6]')
        self.im_B = self.ax_B.imshow(np.zeros((8, 6)), cmap='RdBu', aspect='auto',
                                      vmin=-0.2, vmax=0.2)
        self.ax_B.set_xlabel('Column (v_x, v_y, v_z, ω_x, ω_y, ω_z)')
        self.ax_B.set_ylabel('Row (features)')
        self.ax_B.set_xticks(range(6))
        self.ax_B.set_xticklabels(['vx', 'vy', 'vz', 'ωx', 'ωy', 'ωz'], fontsize=8)
        self.cb_B = self.fig.colorbar(self.im_B, ax=self.ax_B, shrink=0.8)
        
        # Plot 6: Feature space (s vs s*)
        self.ax_features = self.fig.add_subplot(gs[1, 2])
        self.ax_features.set_title('Feature Space: s(k) vs s*')
        self.ax_features.set_xlabel('x (normalized)')
        self.ax_features.set_ylabel('y (normalized)')
        self.ax_features.set_xlim(-0.15, 0.15)
        self.ax_features.set_ylim(-0.15, 0.15)
        self.ax_features.grid(True, alpha=0.3)
        self.ax_features.set_aspect('equal')
        # Will update scatter plots
        self.scatter_s = None
        self.scatter_s_star = None
        
        # Plot 7: State-space info (text)
        self.ax_info = self.fig.add_subplot(gs[2, :])
        self.ax_info.axis('off')
        self.info_text = self.ax_info.text(0.02, 0.95, '', transform=self.ax_info.transAxes,
                                            fontsize=10, verticalalignment='top',
                                            family='monospace',
                                            bbox=dict(boxstyle='round', facecolor='#1a1a2e', alpha=0.8))
        
    def update_plot(self, frame):
        # Check for timeout
        if (rospy.Time.now() - self.last_update).to_sec() > 2.0:
            return
        
        if len(self.time_buffer) < 2:
            return
        
        times = np.array(self.time_buffer)
        
        # Update error norm plot
        e_norms = np.array(self.e_norm_buffer)
        self.line_e_norm.set_data(times, e_norms)
        if len(self.e_pred_norm_buffer) > 0:
            e_pred_norms = np.array(self.e_pred_norm_buffer)
            # Shift prediction by one step
            if len(e_pred_norms) > 1:
                self.line_e_pred_norm.set_data(times[:-1], e_pred_norms[1:])
        
        self.ax_e_norm.set_xlim(times[0], times[-1] + 0.1)
        self.ax_e_norm.set_ylim(0, max(0.1, np.max(e_norms) * 1.1))
        
        # Update error components plot
        e_array = np.array(self.e_buffer)
        for i in range(8):
            self.e_lines[i].set_data(times, e_array[:, i])
        self.ax_e_comp.set_xlim(times[0], times[-1] + 0.1)
        if len(e_array) > 0:
            y_max = np.max(np.abs(e_array)) * 1.1
            self.ax_e_comp.set_ylim(-y_max, y_max)
        
        # Update dt plot
        if len(self.dt_buffer) > 0:
            dts = np.array(self.dt_buffer)
            self.line_dt.set_data(range(len(dts)), dts)
            self.ax_dt.set_xlim(0, len(dts) + 1)
            self.ax_dt.set_ylim(0, max(0.05, np.max(dts) * 1.1))
        
        # Update L heatmap
        self.im_L.set_data(self.current_L)
        
        # Update B heatmap
        self.im_B.set_data(self.current_B)
        
        # Update feature space scatter
        if self.scatter_s is not None:
            self.scatter_s.remove()
        if self.scatter_s_star is not None:
            self.scatter_s_star.remove()
        
        # Extract (x, y) pairs from s and s*
        s_x = self.current_s[0::2]  # x1, x2, x3, x4
        s_y = self.current_s[1::2]  # y1, y2, y3, y4
        s_star_x = self.current_s_star[0::2]
        s_star_y = self.current_s_star[1::2]
        
        self.scatter_s_star = self.ax_features.scatter(s_star_x, s_star_y, 
                                                        c='green', s=100, marker='s',
                                                        label='s*', zorder=5)
        self.scatter_s = self.ax_features.scatter(s_x, s_y, 
                                                   c='red', s=80, marker='o',
                                                   label='s(k)', zorder=6)
        
        # Draw lines connecting s to s*
        for i in range(4):
            self.ax_features.plot([s_x[i], s_star_x[i]], [s_y[i], s_star_y[i]], 
                                  'y-', alpha=0.5, linewidth=1)
        
        # Update info text
        info_str = self._format_info()
        self.info_text.set_text(info_str)
        
        return (self.line_e_norm, self.line_e_pred_norm, *self.e_lines, 
                self.line_dt, self.im_L, self.im_B, self.info_text)
    
    def _format_info(self):
        lines = [
            "═══════════════════════════════════════════════════════════════════════════════════════════════",
            "                           DISCRETE-TIME IBVS STATE-SPACE MODEL",
            "═══════════════════════════════════════════════════════════════════════════════════════════════",
            "",
            "  State-space form:  x(k+1) = A·x(k) + B(k)·u(k)",
            "",
            f"  x(k) = e(k) ∈ ℝ⁸:  [{self.current_e[0]:+.5f}, {self.current_e[1]:+.5f}, {self.current_e[2]:+.5f}, {self.current_e[3]:+.5f}, {self.current_e[4]:+.5f}, {self.current_e[5]:+.5f}, {self.current_e[6]:+.5f}, {self.current_e[7]:+.5f}]",
            f"  ||e(k)||:          {np.linalg.norm(self.current_e):.6f}",
            "",
            f"  A = I₈            (identity matrix - state transition is unity)",
            f"  B(k) = T_s·L(k)   where T_s = {self.current_dt:.6f} s",
            "",
            f"  s(k) =  [{self.current_s[0]:+.5f}, {self.current_s[1]:+.5f}, {self.current_s[2]:+.5f}, {self.current_s[3]:+.5f}, {self.current_s[4]:+.5f}, {self.current_s[5]:+.5f}, {self.current_s[6]:+.5f}, {self.current_s[7]:+.5f}]",
            f"  s*   =  [{self.current_s_star[0]:+.5f}, {self.current_s_star[1]:+.5f}, {self.current_s_star[2]:+.5f}, {self.current_s_star[3]:+.5f}, {self.current_s_star[4]:+.5f}, {self.current_s_star[5]:+.5f}, {self.current_s_star[6]:+.5f}, {self.current_s_star[7]:+.5f}]",
            "",
            "  L(k) structure (8×6): Each 2 rows = one point's interaction matrix L_i(x_i, y_i, Z)",
            "                        Columns: [vx, vy, vz, ωx, ωy, ωz]",
            "═══════════════════════════════════════════════════════════════════════════════════════════════"
        ]
        return '\n'.join(lines)
    
    def run(self):
        ani = FuncAnimation(self.fig, self.update_plot, interval=100, blit=False)
        plt.tight_layout()
        plt.show()


if __name__ == '__main__':
    try:
        plotter = DiscreteIBVSPlotter()
        plotter.run()
    except rospy.ROSInterruptException:
        pass
