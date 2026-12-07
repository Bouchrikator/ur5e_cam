#!/usr/bin/env python3
"""
Real-time plotter + offline comparison for TS-PDC-IBVS-LMI (continuous & discrete).

Usage:
  REAL-TIME (run while controller is active):
    python3 plot_compare_cont_disc.py --mode cont     # continuous controller
    python3 plot_compare_cont_disc.py --mode disc     # discrete controller

  OFFLINE (compare two saved CSV files):
    python3 plot_compare_cont_disc.py --cont cont_data.csv --disc disc_data.csv
"""

import argparse
import csv
import os
import sys
import signal
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from collections import deque

BUFFER_SIZE = 1000

# ---------------------------------------------------------------------------
# Real-time plotter
# ---------------------------------------------------------------------------
class RealtimePlotter:
    """Live plot: 1 velocity plot (all 6 components) + 1 Lyapunov plot."""

    def __init__(self, mode):
        import rospy
        from std_msgs.msg import Float64MultiArray

        self.mode = mode
        if mode == "cont":
            prefix = "/ts_ibvs_lmi"
            self.title = "Continuous TS-PDC-LMI IBVS"
            self.csv_file = "cont_data.csv"
            self.dV_label = r"$\dot{V}$"
        else:
            prefix = "/ts_ibvs_lmi_discrete"
            self.title = "Discrete TS-PDC-LMI IBVS"
            self.csv_file = "disc_data.csv"
            self.dV_label = r"$\Delta V$"

        rospy.init_node("ibvs_realtime_plotter", anonymous=True)

        # Buffers
        self.t_buf = deque(maxlen=BUFFER_SIZE)
        self.t0 = None
        self.V_buf = deque(maxlen=BUFFER_SIZE)
        self.dV_buf = deque(maxlen=BUFFER_SIZE)
        self.x_norm_buf = deque(maxlen=BUFFER_SIZE)
        self.vel_bufs = {k: deque(maxlen=BUFFER_SIZE)
                         for k in ["vx", "vy", "vz", "wx", "wy", "wz"]}

        # CSV storage (for saving on exit)
        self.csv_rows = []

        # Subscribers
        rospy.Subscriber(f"{prefix}/lyapunov", Float64MultiArray, self._lyap_cb)
        rospy.Subscriber(f"{prefix}/ts_weights", Float64MultiArray, self._ts_cb)

        self._setup_plots()

        # Save CSV on shutdown
        rospy.on_shutdown(self._save_csv)

    # --- callbacks ---
    def _get_t(self):
        import rospy
        t = rospy.Time.now().to_sec()
        if self.t0 is None:
            self.t0 = t
        return t - self.t0

    def _lyap_cb(self, msg):
        if len(msg.data) < 4:
            return
        self.V_buf.append(msg.data[0])
        self.dV_buf.append(msg.data[1])
        self.x_norm_buf.append(msg.data[2])

    def _ts_cb(self, msg):
        if len(msg.data) < 15:
            return
        t = self._get_t()
        self.t_buf.append(t)
        vels = {
            "vx": msg.data[3], "vy": msg.data[4], "vz": msg.data[5],
            "wx": msg.data[6], "wy": msg.data[7], "wz": msg.data[8],
        }
        for k, v in vels.items():
            self.vel_bufs[k].append(v)

        # Store for CSV
        V = self.V_buf[-1] if self.V_buf else 0.0
        dV = self.dV_buf[-1] if self.dV_buf else 0.0
        xn = self.x_norm_buf[-1] if self.x_norm_buf else 0.0
        self.csv_rows.append([t, V, dV, xn,
                              vels["vx"], vels["vy"], vels["vz"],
                              vels["wx"], vels["wy"], vels["wz"]])

    # --- plot setup ---
    def _setup_plots(self):
        plt.style.use("default")
        plt.rcParams.update({
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "axes.grid": True,
            "grid.alpha": 0.3,
            "font.size": 11,
        })

        self.fig, self.axes = plt.subplots(1, 2, figsize=(16, 6))
        self.fig.suptitle(self.title, fontsize=15, fontweight="bold")
        self.fig.patch.set_facecolor("white")

        # --- Left: All velocities in one plot ---
        ax_vel = self.axes[0]
        ax_vel.set_title("Velocity Commands")
        ax_vel.set_xlabel("Time (s)")
        ax_vel.set_ylabel("Velocity")

        colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]
        labels = ["$v_x$", "$v_y$", "$v_z$", "$\\omega_x$", "$\\omega_y$", "$\\omega_z$"]
        styles = ["-", "-", "-", "--", "--", "--"]
        self.vel_lines = {}
        for i, key in enumerate(["vx", "vy", "vz", "wx", "wy", "wz"]):
            line, = ax_vel.plot([], [], color=colors[i], linestyle=styles[i],
                                label=labels[i], linewidth=1.5)
            self.vel_lines[key] = line
        ax_vel.legend(loc="upper right", fontsize=9, ncol=2)

        # --- Right: Lyapunov ---
        ax_lyap = self.axes[1]
        ax_lyap.set_title("Lyapunov Function")
        ax_lyap.set_xlabel("Time (s)")

        self.line_V, = ax_lyap.plot([], [], "b-", linewidth=2, label="$V$")
        self.ax_lyap = ax_lyap

        # Secondary y-axis for dV
        self.ax_dV = ax_lyap.twinx()
        self.line_dV, = self.ax_dV.plot([], [], "r-", linewidth=1, alpha=0.7,
                                         label=self.dV_label)
        self.ax_dV.axhline(y=0, color="black", linewidth=0.5, linestyle="--")

        # Combined legend
        lines = [self.line_V, self.line_dV]
        labels_leg = [l.get_label() for l in lines]
        ax_lyap.legend(lines, labels_leg, loc="upper right", fontsize=10)

        plt.tight_layout(rect=[0, 0, 1, 0.94])

    # --- animation update ---
    def _update(self, frame):
        if len(self.t_buf) < 2:
            return

        t = np.array(self.t_buf)
        n = len(t)

        # Velocities
        ax_vel = self.axes[0]
        for key, line in self.vel_lines.items():
            buf = self.vel_bufs[key]
            if len(buf) >= n:
                line.set_data(t, np.array(buf)[:n])
        ax_vel.relim()
        ax_vel.autoscale_view()

        # Lyapunov V
        if len(self.V_buf) >= n:
            self.line_V.set_data(t, np.array(self.V_buf)[:n])
        self.ax_lyap.relim()
        self.ax_lyap.autoscale_view()

        # dV
        if len(self.dV_buf) >= n:
            self.line_dV.set_data(t, np.array(self.dV_buf)[:n])
        self.ax_dV.relim()
        self.ax_dV.autoscale_view()

    # --- save CSV on exit ---
    def _save_csv(self):
        if not self.csv_rows:
            return
        with open(self.csv_file, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["time", "V", "dV", "x_norm",
                             "vx", "vy", "vz", "wx", "wy", "wz"])
            for row in self.csv_rows:
                writer.writerow([f"{v:.6e}" for v in row])
        print(f"\n[Plotter] Saved {len(self.csv_rows)} samples to {self.csv_file}")

    # --- run ---
    def run(self):
        ani = FuncAnimation(self.fig, self._update, interval=100, cache_frame_data=False)
        plt.show(block=True)


# ---------------------------------------------------------------------------
# Offline comparison
# ---------------------------------------------------------------------------
def load_csv(filepath):
    data = {"time": [], "V": [], "dV": [], "x_norm": [],
            "vx": [], "vy": [], "vz": [], "wx": [], "wy": [], "wz": []}
    with open(filepath, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            for key in data:
                data[key].append(float(row[key]))
    for key in data:
        data[key] = np.array(data[key])
    return data


def plot_comparison(cont_file, disc_file, output_dir="."):
    """Generate comparison plots from two CSV files."""
    cont = load_csv(cont_file)
    disc = load_csv(disc_file)

    plt.style.use("default")
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "axes.grid": True,
        "grid.alpha": 0.3,
        "font.size": 12,
        "lines.linewidth": 1.5,
    })

    c_color = "#2196F3"
    d_color = "#F44336"

    # =====================================================================
    # PLOT 1: Velocities — single plot, all 6 components
    # =====================================================================
    fig1, ax1 = plt.subplots(figsize=(12, 6))
    fig1.patch.set_facecolor("white")
    ax1.set_facecolor("white")
    ax1.set_title("Velocity Commands: Continuous vs Discrete",
                  fontsize=14, fontweight="bold")
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("Velocity")

    vel_keys = ["vx", "vy", "vz", "wx", "wy", "wz"]
    vel_labels = ["$v_x$", "$v_y$", "$v_z$", "$\\omega_x$", "$\\omega_y$", "$\\omega_z$"]
    # Use a colormap for the 6 components
    cmap = plt.cm.tab10
    styles_cont = ["-", "-", "-", "-", "-", "-"]
    styles_disc = ["--", "--", "--", "--", "--", "--"]

    for i, (key, lab) in enumerate(zip(vel_keys, vel_labels)):
        color = cmap(i)
        ax1.plot(cont["time"], cont[key], color=color, linestyle="-",
                 alpha=0.85, label=f"{lab} cont")
        ax1.plot(disc["time"], disc[key], color=color, linestyle="--",
                 alpha=0.85, label=f"{lab} disc")

    ax1.legend(loc="upper right", fontsize=9, ncol=3)
    ax1.grid(True, alpha=0.3)

    fig1.tight_layout()
    vel_path = os.path.join(output_dir, "compare_velocities.png")
    fig1.savefig(vel_path, dpi=150, bbox_inches="tight", facecolor="white")
    print(f"[Plot] Saved: {vel_path}")

    # =====================================================================
    # PLOT 2: Lyapunov — V, dV, ||x||
    # =====================================================================
    fig2, axes2 = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
    fig2.patch.set_facecolor("white")
    fig2.suptitle("Lyapunov Analysis: Continuous vs Discrete",
                  fontsize=14, fontweight="bold")

    for ax in axes2:
        ax.set_facecolor("white")

    # V
    axes2[0].plot(cont["time"], cont["V"], color=c_color, linewidth=2,
                  label="$V(t)$ Continuous")
    axes2[0].plot(disc["time"], disc["V"], color=d_color, linewidth=2,
                  label="$V(k)$ Discrete")
    axes2[0].set_ylabel("$V$")
    axes2[0].set_yscale("log")
    axes2[0].legend(fontsize=11)
    axes2[0].set_title("$V = \\mathbf{x}^T \\mathbf{P} \\mathbf{x}$")

    # dV
    axes2[1].plot(cont["time"], cont["dV"], color=c_color, alpha=0.8,
                  label="$\\dot{V}$ Continuous")
    axes2[1].plot(disc["time"], disc["dV"], color=d_color, alpha=0.8,
                  label="$\\Delta V$ Discrete")
    axes2[1].axhline(y=0, color="black", linewidth=0.8, linestyle="--")
    axes2[1].set_ylabel("$\\dot{V}$ / $\\Delta V$")
    axes2[1].legend(fontsize=10)
    axes2[1].set_title("Lyapunov Derivative / Difference (must be $< 0$)")

    # ||x||
    axes2[2].plot(cont["time"], cont["x_norm"], color=c_color, linewidth=1.5,
                  label="$\\|\\mathbf{x}\\|$ Continuous")
    axes2[2].plot(disc["time"], disc["x_norm"], color=d_color, linewidth=1.5,
                  label="$\\|\\mathbf{x}\\|$ Discrete")
    axes2[2].set_ylabel("$\\|\\mathbf{x}\\|$")
    axes2[2].set_xlabel("Time (s)")
    axes2[2].legend(fontsize=10)
    axes2[2].set_title("Reduced Error Norm")

    fig2.tight_layout(rect=[0, 0, 1, 0.95])
    lyap_path = os.path.join(output_dir, "compare_lyapunov.png")
    fig2.savefig(lyap_path, dpi=150, bbox_inches="tight", facecolor="white")
    print(f"[Plot] Saved: {lyap_path}")

    # Summary
    print("\n=== Summary ===")
    for name, d in [("Continuous", cont), ("Discrete", disc)]:
        print(f"  {name}:")
        print(f"    Duration:       {d['time'][-1]:.1f} s  ({len(d['time'])} samples)")
        print(f"    V(0):           {d['V'][0]:.4e}")
        print(f"    V(end):         {d['V'][-1]:.4e}")
        print(f"    ||x||(0):       {d['x_norm'][0]:.4e}")
        print(f"    ||x||(end):     {d['x_norm'][-1]:.4e}")
        threshold = 0.05 * d["x_norm"][0]
        settled = np.where(d["x_norm"] < threshold)[0]
        if len(settled) > 0:
            print(f"    Settling (5%%):  {d['time'][settled[0]]:.2f} s")
        else:
            print(f"    Settling (5%%):  not reached")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Real-time plotter + offline comparison for TS-PDC-IBVS-LMI")
    parser.add_argument("--mode", choices=["cont", "disc"],
                        help="Real-time mode: 'cont' or 'disc'")
    parser.add_argument("--cont", type=str, help="Path to continuous CSV (offline)")
    parser.add_argument("--disc", type=str, help="Path to discrete CSV (offline)")
    parser.add_argument("--output", type=str, default=".",
                        help="Output directory for plots (default: current dir)")

    args = parser.parse_args()

    if args.mode:
        plotter = RealtimePlotter(args.mode)
        plotter.run()
    elif args.cont and args.disc:
        if not os.path.exists(args.cont):
            print(f"Error: {args.cont} not found"); sys.exit(1)
        if not os.path.exists(args.disc):
            print(f"Error: {args.disc} not found"); sys.exit(1)
        plot_comparison(args.cont, args.disc, args.output)
    else:
        parser.print_help()
        print("\nExamples:")
        print("  # Real-time (while controller runs):")
        print("  python3 plot_compare_cont_disc.py --mode cont")
        print("  python3 plot_compare_cont_disc.py --mode disc")
        print("")
        print("  # Offline comparison:")
        print("  python3 plot_compare_cont_disc.py --cont cont_data.csv --disc disc_data.csv")
