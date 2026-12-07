#!/usr/bin/env python3
"""
Enhanced TS-PDC-LMI IBVS Plotter - Real-time visualization for the
Takagi-Sugeno PDC visual servoing node with LMI-designed gains.

Subscribes to all debug topics from ur5e_ts_ibvs_lmi_node:
  /ts_ibvs_lmi/error          - Raw feature error e (8D)
  /ts_ibvs_lmi/reduced_state  - Reduced state x (6D) + norm
  /ts_ibvs_lmi/ts_weights     - Z, h_close, h_far, velocities, norms
  /ts_ibvs_lmi/lyapunov       - V, dV/dt, ||x||, decreasing flag

Displays 8 subplots:
  1. Error norms ||e|| and ||x|| (log scale)
  2. Lyapunov function V(t) (log scale) with stability indicator
  3. Lyapunov derivative dV/dt (should stay negative)
  4. TS membership weights h_far, h_close
  5. Estimated depth Z(t) with Z_min/Z_max bounds
  6. Linear camera velocities (vx, vy, vz)
  7. Angular camera velocities (wx, wy, wz)
  8. Reduced state components x_1..x_6

Features:
  - ViSP-style dark theme with color-coded plots
  - Real-time text annotations with current values
  - CSV/PNG export on exit
  - Offline re-plotting from saved CSV

Usage:
    rosrun ur5e_ibvs ts_lmi_plotter_enhanced.py               # Real-time
    rosrun ur5e_ibvs ts_lmi_plotter_enhanced.py --save         # Save on exit
    python3 ts_lmi_plotter_enhanced.py --plot data.csv         # From file

Author: UR5e IBVS Project
"""

import rospy
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from std_msgs.msg import Float64MultiArray
from collections import deque
import threading
import signal
import sys
import os
from datetime import datetime


class TSLMIPlotterEnhanced:
    """
    Enhanced real-time plotter for the TS-PDC-LMI IBVS node.
    """

    def __init__(self, max_points=1000, save_data=False):
        self.max_points = max_points
        self.save_data = save_data
        self.lock = threading.Lock()
        self.t0 = None

        # ── Time buffer ──────────────────────────────────────
        self.time_buf = deque(maxlen=max_points)

        # ── Error norms ──────────────────────────────────────
        self.e_norm_buf = deque(maxlen=max_points)   # ||e|| raw 8D
        self.x_norm_buf = deque(maxlen=max_points)   # ||x|| reduced 6D

        # ── Lyapunov ─────────────────────────────────────────
        self.V_buf = deque(maxlen=max_points)
        self.V_dot_buf = deque(maxlen=max_points)
        self.V_decreasing_buf = deque(maxlen=max_points)

        # ── TS membership + depth ────────────────────────────
        self.h_close_buf = deque(maxlen=max_points)
        self.h_far_buf = deque(maxlen=max_points)
        self.Z_buf = deque(maxlen=max_points)
        self.Z_min = 0.2
        self.Z_max = 1.0

        # ── Velocities ───────────────────────────────────────
        self.vx_buf = deque(maxlen=max_points)
        self.vy_buf = deque(maxlen=max_points)
        self.vz_buf = deque(maxlen=max_points)
        self.wx_buf = deque(maxlen=max_points)
        self.wy_buf = deque(maxlen=max_points)
        self.wz_buf = deque(maxlen=max_points)

        # ── Reduced state components ─────────────────────────
        self.x_components = {i: deque(maxlen=max_points) for i in range(6)}

        # ── Raw error components ─────────────────────────────
        self.e_components = {i: deque(maxlen=max_points) for i in range(8)}

        # ── Setup ────────────────────────────────────────────
        self.setup_figure()

        # ── ROS ──────────────────────────────────────────────
        rospy.init_node('ts_lmi_plotter_enhanced', anonymous=True)

        rospy.Subscriber('/ts_ibvs_lmi/ts_weights', Float64MultiArray,
                         self.ts_cb, queue_size=10)
        rospy.Subscriber('/ts_ibvs_lmi/lyapunov', Float64MultiArray,
                         self.lyap_cb, queue_size=10)
        rospy.Subscriber('/ts_ibvs_lmi/reduced_state', Float64MultiArray,
                         self.state_cb, queue_size=10)
        rospy.Subscriber('/ts_ibvs_lmi/error', Float64MultiArray,
                         self.error_cb, queue_size=10)

        rospy.loginfo("[TS-LMI-Plotter] Enhanced plotter started")
        rospy.loginfo("[TS-LMI-Plotter] Subscribing to /ts_ibvs_lmi/* topics")
        rospy.loginfo("[TS-LMI-Plotter] Press Ctrl+C to stop%s",
                      " and save data" if save_data else "")

    # ================================================================
    #  FIGURE SETUP
    # ================================================================
    def setup_figure(self):
        plt.style.use('dark_background')

        self.fig = plt.figure(figsize=(18, 12))
        self.fig.suptitle(
            'TS-PDC-LMI  IBVS  Monitor\n'
            'Chaumette Reduced Error  ·  LMI-Verified Stability',
            fontsize=15, fontweight='bold', color='white')

        # 4 rows × 2 cols
        gs = self.fig.add_gridspec(4, 2, hspace=0.40, wspace=0.28)

        # ─── Row 0, Col 0 : Error norms (log) ────────────────
        self.ax_err = self.fig.add_subplot(gs[0, 0])
        self.ax_err.set_title('Error Norms', fontsize=11, color='cyan')
        self.ax_err.set_ylabel('Norm')
        self.ax_err.set_yscale('log')
        self.ax_err.grid(True, alpha=0.3, linestyle='--')
        self.ln_e, = self.ax_err.plot([], [], 'c-', lw=1.8, label='||e|| (8D raw)')
        self.ln_x, = self.ax_err.plot([], [], '#ff6666', lw=2, label='||x|| (6D reduced)')
        self.ax_err.legend(loc='upper right', fontsize=8, framealpha=0.6)
        self.txt_err = self.ax_err.text(
            0.02, 0.92, '', transform=self.ax_err.transAxes, fontsize=9,
            va='top', color='white',
            bbox=dict(boxstyle='round,pad=0.3', fc='black', alpha=0.7, ec='cyan'))

        # ─── Row 0, Col 1 : Lyapunov V (log) ─────────────────
        self.ax_V = self.fig.add_subplot(gs[0, 1])
        self.ax_V.set_title('Lyapunov  V = xᵀPx', fontsize=11, color='cyan')
        self.ax_V.set_ylabel('V')
        self.ax_V.set_yscale('log')
        self.ax_V.grid(True, alpha=0.3, linestyle='--')
        self.ln_V, = self.ax_V.plot([], [], '#00ff88', lw=2, label='V(t)')
        self.ax_V.legend(loc='upper right', fontsize=8, framealpha=0.6)
        self.txt_V = self.ax_V.text(
            0.02, 0.92, '', transform=self.ax_V.transAxes, fontsize=9,
            va='top', color='white',
            bbox=dict(boxstyle='round,pad=0.3', fc='black', alpha=0.7, ec='#00ff88'))

        # ─── Row 1, Col 0 : dV/dt ────────────────────────────
        self.ax_Vdot = self.fig.add_subplot(gs[1, 0])
        self.ax_Vdot.set_title('Lyapunov Derivative  dV/dt  (should be < 0)',
                               fontsize=11, color='cyan')
        self.ax_Vdot.set_ylabel('dV/dt')
        self.ax_Vdot.grid(True, alpha=0.3, linestyle='--')
        self.ax_Vdot.axhline(y=0, color='white', ls='--', alpha=0.5, lw=1)
        self.ln_Vdot, = self.ax_Vdot.plot([], [], '#ff44ff', lw=1.8, label='dV/dt (est)')
        self.ax_Vdot.legend(loc='upper right', fontsize=8, framealpha=0.6)
        self.txt_Vdot = self.ax_Vdot.text(
            0.02, 0.92, '', transform=self.ax_Vdot.transAxes, fontsize=9,
            va='top', color='white',
            bbox=dict(boxstyle='round,pad=0.3', fc='black', alpha=0.7, ec='#ff44ff'))

        # ─── Row 1, Col 1 : TS weights + depth ───────────────
        self.ax_ts = self.fig.add_subplot(gs[1, 1])
        self.ax_ts.set_title('TS Memberships  &  Depth', fontsize=11, color='cyan')
        self.ax_ts.set_ylabel('Weight / Z (m)')
        self.ax_ts.grid(True, alpha=0.3, linestyle='--')
        self.ln_hc, = self.ax_ts.plot([], [], '#00cc00', lw=1.8, label='h_close')
        self.ln_hf, = self.ax_ts.plot([], [], '#ff8800', lw=1.8, label='h_far')
        self.ax_ts_Z = self.ax_ts.twinx()
        self.ln_Z, = self.ax_ts_Z.plot([], [], '#00ccff', lw=2, ls='--', label='Z (m)')
        self.ax_ts_Z.set_ylabel('Z (m)', color='#00ccff')
        # Combined legend
        lines = [self.ln_hc, self.ln_hf, self.ln_Z]
        labels = [l.get_label() for l in lines]
        self.ax_ts.legend(lines, labels, loc='upper right', fontsize=8, framealpha=0.6)
        self.txt_ts = self.ax_ts.text(
            0.02, 0.92, '', transform=self.ax_ts.transAxes, fontsize=9,
            va='top', color='white',
            bbox=dict(boxstyle='round,pad=0.3', fc='black', alpha=0.7, ec='#ff8800'))

        # ─── Row 2, Col 0+1 : Linear velocities ──────────────
        self.ax_linv = self.fig.add_subplot(gs[2, :])
        self.ax_linv.set_title('Camera Linear Velocities  v_c', fontsize=11, color='cyan')
        self.ax_linv.set_ylabel('Velocity (m/s)')
        self.ax_linv.grid(True, alpha=0.3, linestyle='--')
        self.ax_linv.axhline(y=0, color='white', ls='-', alpha=0.4, lw=0.8)
        self.ln_vx, = self.ax_linv.plot([], [], 'r-', lw=1.8, label='vx')
        self.ln_vy, = self.ax_linv.plot([], [], 'g-', lw=1.8, label='vy')
        self.ln_vz, = self.ax_linv.plot([], [], '#4488ff', lw=1.8, label='vz')
        self.ax_linv.legend(loc='upper right', fontsize=8, framealpha=0.6)

        # ─── Row 3, Col 0+1 : Angular velocities ─────────────
        self.ax_angv = self.fig.add_subplot(gs[3, :])
        self.ax_angv.set_title('Camera Angular Velocities  ω_c', fontsize=11, color='cyan')
        self.ax_angv.set_xlabel('Time (s)')
        self.ax_angv.set_ylabel('Angular vel. (rad/s)')
        self.ax_angv.grid(True, alpha=0.3, linestyle='--')
        self.ax_angv.axhline(y=0, color='white', ls='-', alpha=0.4, lw=0.8)
        self.ln_wx, = self.ax_angv.plot([], [], 'r-', lw=1.8, label='ωx')
        self.ln_wy, = self.ax_angv.plot([], [], 'g-', lw=1.8, label='ωy')
        self.ln_wz, = self.ax_angv.plot([], [], '#4488ff', lw=1.8, label='ωz')
        self.ax_angv.legend(loc='upper right', fontsize=8, framealpha=0.6)

        plt.tight_layout(rect=[0, 0.01, 1, 0.94])

    # ================================================================
    #  ROS CALLBACKS
    # ================================================================
    def _stamp(self):
        """Return elapsed time since first message."""
        t = rospy.Time.now().to_sec()
        if self.t0 is None:
            self.t0 = t
        return t - self.t0

    def ts_cb(self, msg):
        """
        /ts_ibvs_lmi/ts_weights  (15 floats)
        [0] Z  [1] h_close  [2] h_far
        [3-8] vx vy vz wx wy wz
        [9] ||u||  [10] ||e||  [11] ||x||
        [12] alpha  [13] Z_min  [14] Z_max
        """
        if len(msg.data) < 15:
            return
        with self.lock:
            t = self._stamp()
            self.time_buf.append(t)

            self.Z_buf.append(msg.data[0])
            self.h_close_buf.append(msg.data[1])
            self.h_far_buf.append(msg.data[2])

            self.vx_buf.append(msg.data[3])
            self.vy_buf.append(msg.data[4])
            self.vz_buf.append(msg.data[5])
            self.wx_buf.append(msg.data[6])
            self.wy_buf.append(msg.data[7])
            self.wz_buf.append(msg.data[8])

            self.e_norm_buf.append(msg.data[10])
            self.x_norm_buf.append(msg.data[11])

            self.Z_min = msg.data[13]
            self.Z_max = msg.data[14]

    def lyap_cb(self, msg):
        """
        /ts_ibvs_lmi/lyapunov  (4 floats)
        [0] V  [1] dV/dt  [2] ||x||  [3] decreasing_flag
        """
        if len(msg.data) < 4:
            return
        with self.lock:
            self.V_buf.append(msg.data[0])
            self.V_dot_buf.append(msg.data[1])
            self.V_decreasing_buf.append(msg.data[3])

    def state_cb(self, msg):
        """
        /ts_ibvs_lmi/reduced_state  (7 floats)
        [0-5] x_1..x_6   [6] ||x||
        """
        if len(msg.data) < 7:
            return
        with self.lock:
            for i in range(6):
                self.x_components[i].append(msg.data[i])

    def error_cb(self, msg):
        """
        /ts_ibvs_lmi/error  (8 floats)
        [0-7] e_1..e_8  (raw feature errors)
        """
        if len(msg.data) < 8:
            return
        with self.lock:
            for i in range(8):
                self.e_components[i].append(msg.data[i])

    # ================================================================
    #  ANIMATION UPDATE
    # ================================================================
    def update_plot(self, frame):
        with self.lock:
            n = len(self.time_buf)
            if n < 2:
                return

            t = np.array(self.time_buf)

            # Helper: safe array conversion, trim to length n
            def to_arr(buf):
                arr = np.array(buf)
                return arr[:n] if len(arr) >= n else arr

            e_norm = to_arr(self.e_norm_buf)
            x_norm = to_arr(self.x_norm_buf)
            V_arr = to_arr(self.V_buf)
            Vd_arr = to_arr(self.V_dot_buf)
            hc = to_arr(self.h_close_buf)
            hf = to_arr(self.h_far_buf)
            Z = to_arr(self.Z_buf)
            vx = to_arr(self.vx_buf)
            vy = to_arr(self.vy_buf)
            vz = to_arr(self.vz_buf)
            wx = to_arr(self.wx_buf)
            wy = to_arr(self.wy_buf)
            wz = to_arr(self.wz_buf)

        # ── Axis limits helper ────────────────────────────────
        t_max = t[-1]
        t_margin = max(1.0, t_max * 0.03)

        def set_xlim(ax):
            ax.set_xlim(-t_margin * 0.5, t_max + t_margin)

        # ── 1. Error norms ────────────────────────────────────
        if len(e_norm) == n:
            self.ln_e.set_data(t, np.maximum(e_norm, 1e-10))
        if len(x_norm) == n:
            self.ln_x.set_data(t, np.maximum(x_norm, 1e-10))
        set_xlim(self.ax_err)
        combined = np.concatenate([e_norm[e_norm > 0], x_norm[x_norm > 0]]) \
            if (len(e_norm) > 0 and len(x_norm) > 0) else np.array([1e-3])
        if len(combined) > 0:
            self.ax_err.set_ylim(max(combined.min() * 0.3, 1e-8),
                                 combined.max() * 3)
        if len(x_norm) > 0:
            self.txt_err.set_text(f'||e||={e_norm[-1]:.5f}\n||x||={x_norm[-1]:.6f}')

        # ── 2. Lyapunov V ────────────────────────────────────
        if len(V_arr) == n:
            self.ln_V.set_data(t, np.maximum(V_arr, 1e-12))
            set_xlim(self.ax_V)
            pos = V_arr[V_arr > 0]
            if len(pos) > 0:
                self.ax_V.set_ylim(max(pos.min() * 0.3, 1e-12), pos.max() * 3)
            self.txt_V.set_text(f'V = {V_arr[-1]:.6f}')

        # ── 3. dV/dt ─────────────────────────────────────────
        if len(Vd_arr) == n:
            self.ln_Vdot.set_data(t, Vd_arr)
            set_xlim(self.ax_Vdot)
            self.ax_Vdot.relim()
            self.ax_Vdot.autoscale_view()
            color = '#00ff88' if Vd_arr[-1] < 0 else '#ff4444'
            sign = '✓ < 0' if Vd_arr[-1] < 0 else '✗ ≥ 0'
            self.txt_Vdot.set_text(f'dV/dt = {Vd_arr[-1]:.5f}  {sign}')
            self.txt_Vdot.get_bbox_patch().set_edgecolor(color)

        # ── 4. TS weights + depth ────────────────────────────
        if len(hc) == n:
            self.ln_hc.set_data(t, hc)
        if len(hf) == n:
            self.ln_hf.set_data(t, hf)
        self.ax_ts.set_ylim(-0.05, 1.15)
        set_xlim(self.ax_ts)

        if len(Z) == n:
            self.ln_Z.set_data(t, Z)
            z_lo = max(0, min(Z.min(), self.Z_min) - 0.1)
            z_hi = max(Z.max(), self.Z_max) + 0.1
            self.ax_ts_Z.set_ylim(z_lo, z_hi)
            set_xlim(self.ax_ts_Z)
            self.txt_ts.set_text(
                f'Z={Z[-1]:.3f}m  h_c={hc[-1]:.2f}  h_f={hf[-1]:.2f}')

        # ── 5. Linear velocities ─────────────────────────────
        if len(vx) == n:
            self.ln_vx.set_data(t, vx)
            self.ln_vy.set_data(t, vy)
            self.ln_vz.set_data(t, vz)
            set_xlim(self.ax_linv)
            all_v = np.concatenate([vx, vy, vz])
            vm = max(np.abs(all_v).max(), 0.005)
            self.ax_linv.set_ylim(-vm * 1.3, vm * 1.3)

        # ── 6. Angular velocities ────────────────────────────
        if len(wx) == n:
            self.ln_wx.set_data(t, wx)
            self.ln_wy.set_data(t, wy)
            self.ln_wz.set_data(t, wz)
            set_xlim(self.ax_angv)
            all_w = np.concatenate([wx, wy, wz])
            wm = max(np.abs(all_w).max(), 0.005)
            self.ax_angv.set_ylim(-wm * 1.3, wm * 1.3)

    # ================================================================
    #  RUN
    # ================================================================
    def run(self):
        self.anim = FuncAnimation(self.fig, self.update_plot,
                                  interval=100, blit=False,
                                  cache_frame_data=False)
        plt.show()

    # ================================================================
    #  DATA EXPORT
    # ================================================================
    def export_data(self, prefix='ts_lmi_ibvs'):
        with self.lock:
            n = len(self.time_buf)
            if n == 0:
                rospy.logwarn("[TS-LMI-Plotter] No data to export")
                return

            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

            # ── CSV ──────────────────────────────────────────
            csv_file = f'{prefix}_data_{timestamp}.csv'
            with open(csv_file, 'w') as f:
                f.write('time,e_norm,x_norm,V,V_dot,h_close,h_far,Z,'
                        'vx,vy,vz,wx,wy,wz\n')
                for i in range(n):
                    def g(buf, idx):
                        return buf[idx] if idx < len(buf) else 0.0
                    f.write(f'{self.time_buf[i]:.4f},'
                            f'{g(self.e_norm_buf,i):.6f},'
                            f'{g(self.x_norm_buf,i):.6f},'
                            f'{g(self.V_buf,i):.8f},'
                            f'{g(self.V_dot_buf,i):.8f},'
                            f'{g(self.h_close_buf,i):.4f},'
                            f'{g(self.h_far_buf,i):.4f},'
                            f'{g(self.Z_buf,i):.4f},'
                            f'{g(self.vx_buf,i):.6f},'
                            f'{g(self.vy_buf,i):.6f},'
                            f'{g(self.vz_buf,i):.6f},'
                            f'{g(self.wx_buf,i):.6f},'
                            f'{g(self.wy_buf,i):.6f},'
                            f'{g(self.wz_buf,i):.6f}\n')
            rospy.loginfo(f"[TS-LMI-Plotter] Data saved to {csv_file}")

            # ── PNG ──────────────────────────────────────────
            png_file = f'{prefix}_plot_{timestamp}.png'
            self.fig.savefig(png_file, dpi=150, facecolor='black',
                             edgecolor='none', bbox_inches='tight')
            rospy.loginfo(f"[TS-LMI-Plotter] Plot saved to {png_file}")

            return csv_file, png_file


# ================================================================
#  OFFLINE PLOTTING FROM CSV
# ================================================================
def plot_from_csv(csv_file):
    """Regenerate the full dashboard from a saved CSV."""
    import pandas as pd

    df = pd.read_csv(csv_file)
    t = df['time'].values

    plt.style.use('dark_background')
    fig = plt.figure(figsize=(18, 12))
    fig.suptitle(
        f'TS-PDC-LMI  IBVS  Results\n{os.path.basename(csv_file)}',
        fontsize=14, fontweight='bold')

    gs = fig.add_gridspec(4, 2, hspace=0.40, wspace=0.28)

    # 1. Error norms
    ax = fig.add_subplot(gs[0, 0])
    ax.semilogy(t, df['e_norm'], 'c-', lw=1.8, label='||e|| (8D)')
    ax.semilogy(t, df['x_norm'], '#ff6666', lw=2, label='||x|| (6D)')
    ax.set_title('Error Norms', color='cyan')
    ax.set_ylabel('Norm')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, ls='--')

    # 2. Lyapunov V
    ax = fig.add_subplot(gs[0, 1])
    ax.semilogy(t, np.maximum(df['V'], 1e-12), '#00ff88', lw=2, label='V(t)')
    ax.set_title('Lyapunov  V = xᵀPx', color='cyan')
    ax.set_ylabel('V')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, ls='--')

    # 3. dV/dt
    ax = fig.add_subplot(gs[1, 0])
    ax.plot(t, df['V_dot'], '#ff44ff', lw=1.8, label='dV/dt')
    ax.axhline(y=0, color='white', ls='--', alpha=0.5)
    ax.set_title('Lyapunov Derivative', color='cyan')
    ax.set_ylabel('dV/dt')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, ls='--')

    # 4. TS weights + depth
    ax = fig.add_subplot(gs[1, 1])
    ax.plot(t, df['h_close'], '#00cc00', lw=1.8, label='h_close')
    ax.plot(t, df['h_far'], '#ff8800', lw=1.8, label='h_far')
    ax.set_ylim(-0.05, 1.15)
    ax2 = ax.twinx()
    ax2.plot(t, df['Z'], '#00ccff', lw=2, ls='--', label='Z (m)')
    ax2.set_ylabel('Z (m)', color='#00ccff')
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, fontsize=8)
    ax.set_title('TS Memberships & Depth', color='cyan')
    ax.set_ylabel('Weight')
    ax.grid(True, alpha=0.3, ls='--')

    # 5. Linear velocities
    ax = fig.add_subplot(gs[2, :])
    ax.plot(t, df['vx'], 'r-', lw=1.8, label='vx')
    ax.plot(t, df['vy'], 'g-', lw=1.8, label='vy')
    ax.plot(t, df['vz'], '#4488ff', lw=1.8, label='vz')
    ax.axhline(y=0, color='white', ls='-', alpha=0.4)
    ax.set_title('Camera Linear Velocities  v_c', color='cyan')
    ax.set_ylabel('m/s')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, ls='--')

    # 6. Angular velocities
    ax = fig.add_subplot(gs[3, :])
    ax.plot(t, df['wx'], 'r-', lw=1.8, label='ωx')
    ax.plot(t, df['wy'], 'g-', lw=1.8, label='ωy')
    ax.plot(t, df['wz'], '#4488ff', lw=1.8, label='ωz')
    ax.axhline(y=0, color='white', ls='-', alpha=0.4)
    ax.set_title('Camera Angular Velocities  ω_c', color='cyan')
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('rad/s')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, ls='--')

    plt.tight_layout(rect=[0, 0.01, 1, 0.94])

    out = csv_file.replace('.csv', '_analysis.png')
    fig.savefig(out, dpi=150, facecolor='black', bbox_inches='tight')
    print(f"Saved analysis plot to {out}")
    plt.show()


# ================================================================
#  SIGNAL HANDLER
# ================================================================
def signal_handler(sig, frame):
    print("\n[TS-LMI-Plotter] Shutting down...")
    plt.close('all')
    sys.exit(0)


# ================================================================
#  MAIN
# ================================================================
if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(
        description='Enhanced TS-PDC-LMI IBVS Plotter',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
Examples:
  rosrun ur5e_ibvs ts_lmi_plotter_enhanced.py               # Real-time
  rosrun ur5e_ibvs ts_lmi_plotter_enhanced.py --save         # + export
  python3 ts_lmi_plotter_enhanced.py --plot data.csv         # Offline
        ''')
    parser.add_argument('--save', action='store_true',
                        help='Save CSV + PNG on exit')
    parser.add_argument('--plot', type=str, metavar='CSV',
                        help='Plot from a previously saved CSV')
    parser.add_argument('--max-points', type=int, default=1000,
                        help='Max data points in buffer (default: 1000)')

    args, _ = parser.parse_known_args()
    signal.signal(signal.SIGINT, signal_handler)

    try:
        if args.plot:
            plot_from_csv(args.plot)
        else:
            plotter = TSLMIPlotterEnhanced(
                max_points=args.max_points, save_data=args.save)
            if args.save:
                rospy.on_shutdown(plotter.export_data)
            plotter.run()
    except rospy.ROSInterruptException:
        pass
    except Exception as e:
        print(f"[TS-LMI-Plotter] Error: {e}")
        import traceback
        traceback.print_exc()
