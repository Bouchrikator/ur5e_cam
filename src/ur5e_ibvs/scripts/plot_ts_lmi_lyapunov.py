#!/usr/bin/env python3
"""
Plot Lyapunov function V(t) and membership functions h1, h2 for TS-IBVS-LMI.

Subscribes to:
  - /ts_ibvs_lmi/lyapunov: [V, dV, error_norm, ...]
  - /ts_ibvs_lmi/ts_weights: [Z, h_close, h_far, ...]
"""

import rospy
import numpy as np
import matplotlib.pyplot as plt
from std_msgs.msg import Float64MultiArray
import threading
import signal
from datetime import datetime

class TSLMILyapunovPlotter:
    def __init__(self, max_duration=30.0):
        rospy.init_node('ts_lmi_lyapunov_plotter', anonymous=True)
        
        self.max_duration = max_duration
        self.recording = True
        
        # Data storage
        self.times = []
        self.V_values = []      # Lyapunov V
        self.dV_values = []     # dV/dt
        self.h1_values = []     # h_far
        self.h2_values = []     # h_close
        self.Z_values = []
        self.error_norms = []
        
        self.start_time = None
        self.lock = threading.Lock()
        
        # Handle Ctrl+C
        signal.signal(signal.SIGINT, self.signal_handler)
        
        # Subscribe to topics
        self.lyap_sub = rospy.Subscriber(
            '/ts_ibvs_lmi/lyapunov',
            Float64MultiArray,
            self.lyapunov_callback,
            queue_size=10
        )
        
        self.ts_sub = rospy.Subscriber(
            '/ts_ibvs_lmi/ts_weights',
            Float64MultiArray,
            self.ts_weights_callback,
            queue_size=10
        )
        
        rospy.loginfo("=" * 60)
        rospy.loginfo("TS-LMI Lyapunov Plotter")
        rospy.loginfo(f"Max duration: {max_duration}s")
        rospy.loginfo("Subscribing to /ts_ibvs_lmi/lyapunov and /ts_ibvs_lmi/ts_weights")
        rospy.loginfo("Press Ctrl+C to stop and plot")
        rospy.loginfo("=" * 60)
    
    def signal_handler(self, sig, frame):
        rospy.loginfo("\n[Lyapunov] Ctrl+C - stopping...")
        self.recording = False
    
    def lyapunov_callback(self, msg):
        if not self.recording or len(msg.data) < 3:
            return
        
        # Format: [V, dV, error_norm, ...]
        V = msg.data[0]
        dV = msg.data[1]
        error_norm = msg.data[2]
        
        with self.lock:
            if self.start_time is None:
                self.start_time = rospy.Time.now()
            
            t = (rospy.Time.now() - self.start_time).to_sec()
            
            if t > self.max_duration:
                self.recording = False
                return
            
            self.times.append(t)
            self.V_values.append(V)
            self.dV_values.append(dV)
            self.error_norms.append(error_norm)
            
            if len(self.times) % 50 == 0:
                rospy.loginfo(f"[Lyapunov] t={t:.1f}s, V={V:.6f}, dV={dV:.6f}")
    
    def ts_weights_callback(self, msg):
        if not self.recording or len(msg.data) < 3:
            return
        
        # Format: [Z, h_close, h_far, ...]
        Z = msg.data[0]
        h_close = msg.data[1]  # h2
        h_far = msg.data[2]    # h1
        
        with self.lock:
            self.Z_values.append(Z)
            self.h1_values.append(h_far)
            self.h2_values.append(h_close)
    
    def plot_results(self):
        with self.lock:
            times = np.array(self.times)
            V_vals = np.array(self.V_values)
            
            # Synchronize h1, h2 with times
            n = min(len(times), len(self.h1_values))
            h1_vals = np.array(self.h1_values[:n])
            h2_vals = np.array(self.h2_values[:n])
            times_h = times[:n]
        
        if len(times) < 2:
            rospy.logerr("[Lyapunov] Not enough data!")
            return
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # =====================================================
        # FIGURE 1: Lyapunov V(t) - SEUL
        # =====================================================
        fig1, ax1 = plt.subplots(figsize=(10, 6))
        
        ax1.fill_between(times, V_vals, alpha=0.3, color='blue')
        ax1.plot(times, V_vals, 'b-', linewidth=2, label=r"$V(t) = x'Px$")
        ax1.set_xlabel('Temps (s)', fontsize=12)
        ax1.set_ylabel(r'Fonction de Lyapunov $V(x)$', fontsize=12)
        ax1.set_title('TS-IBVS-LMI Fonction de Lyapunov', fontsize=14, fontweight='bold')
        ax1.grid(True, alpha=0.3)
        ax1.legend(loc='upper right', fontsize=11)
        ax1.set_xlim([0, times[-1]])
        
        # Stats
        V0 = V_vals[0]
        V_final = V_vals[-1]
        reduction = (1 - V_final/V0) * 100 if V0 > 0 else 0
        
        stats = f'$V_0$ = {V0:.6f}\n$V_{{final}}$ = {V_final:.8f}\nRéduction: {reduction:.1f}%'
        ax1.text(0.02, 0.95, stats, transform=ax1.transAxes, fontsize=10,
                verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        
        plt.tight_layout()
        fig1.savefig(f'/home/boucherikator/ur5e_cam/ts_lmi_lyapunov_{timestamp}.png', dpi=150)
        rospy.loginfo(f"[Lyapunov] Saved: ts_lmi_lyapunov_{timestamp}.png")
        
        # =====================================================
        # FIGURE 2: h1 et h2 - ENSEMBLE
        # =====================================================
        if len(h1_vals) > 1:
            fig2, ax2 = plt.subplots(figsize=(10, 6))
            
            ax2.plot(times_h, h1_vals, 'r-', linewidth=2, label=r'$h_1 = h_{far}$ (Z $\rightarrow$ Z$_{max}$)')
            ax2.plot(times_h, h2_vals, 'g-', linewidth=2, label=r'$h_2 = h_{close}$ (Z $\rightarrow$ Z$_{min}$)')
            ax2.set_xlabel('Temps (s)', fontsize=12)
            ax2.set_ylabel('Valeur de membership', fontsize=12)
            ax2.set_title('Fonctions de Membership TS', fontsize=14, fontweight='bold')
            ax2.grid(True, alpha=0.3)
            ax2.set_ylim(-0.05, 1.05)
            ax2.set_xlim([0, times_h[-1]])
            ax2.legend(loc='right', fontsize=11)
            ax2.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5)
            
            ax2.text(0.02, 0.95, r'$h_1 + h_2 = 1$', transform=ax2.transAxes, fontsize=10,
                    verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
            
            plt.tight_layout()
            fig2.savefig(f'/home/boucherikator/ur5e_cam/ts_lmi_membership_{timestamp}.png', dpi=150)
            rospy.loginfo(f"[Lyapunov] Saved: ts_lmi_membership_{timestamp}.png")
        
        # Save CSV
        csv_file = f'/home/boucherikator/ur5e_cam/ts_lmi_lyapunov_data_{timestamp}.csv'
        n = min(len(times), len(self.h1_values), len(self.error_norms))
        with open(csv_file, 'w') as f:
            f.write('time,V,h1_far,h2_close,error_norm\n')
            for i in range(n):
                f.write(f'{times[i]:.4f},{V_vals[i]:.8f},{self.h1_values[i]:.4f},{self.h2_values[i]:.4f},{self.error_norms[i]:.6f}\n')
        rospy.loginfo(f"[Lyapunov] Data saved: {csv_file}")
        
        plt.show()
    
    def run(self):
        rate = rospy.Rate(10)
        while not rospy.is_shutdown() and self.recording:
            rate.sleep()
        
        rospy.loginfo(f"[Lyapunov] Collected {len(self.times)} samples")
        self.plot_results()


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--duration', type=float, default=30.0)
    args, _ = parser.parse_known_args()
    
    try:
        plotter = TSLMILyapunovPlotter(max_duration=args.duration)
        plotter.run()
    except rospy.ROSInterruptException:
        pass


if __name__ == '__main__':
    main()
