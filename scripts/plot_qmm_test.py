#!/usr/bin/env python3
"""Plot QMM-MPC test trajectory from a rosbag.

Usage: plot_qmm_test.py <bag_file>
"""
import sys
import numpy as np
import matplotlib.pyplot as plt
import rosbag

def main(bag_path):
    times, e_norm, max_ej, vc, Z, gamma = [], [], [], [], [], []
    t0 = None
    with rosbag.Bag(bag_path, 'r') as bag:
        for _, msg, t in bag.read_messages(topics=['/qmm_ibvs_mpc/mpc_info']):
            d = msg.data
            if t0 is None:
                t0 = t.to_sec()
            times.append(t.to_sec() - t0)
            Z.append(d[0]); gamma.append(d[1])
            vc.append(d[3:9])
            e_norm.append(d[10]); max_ej.append(d[11])

    times = np.array(times)
    e_norm = np.array(e_norm); max_ej = np.array(max_ej)
    vc = np.array(vc); Z = np.array(Z); gamma = np.array(gamma)
    print(f"Samples: {len(times)}, duration: {times[-1]:.1f}s")
    print(f"||e||: start={e_norm[0]:.1f}, end={e_norm[-1]:.2f}px")
    print(f"max_ej: start={max_ej[0]:.1f}, end={max_ej[-1]:.2f}px")

    # Oscillation diagnostics
    de = np.diff(e_norm)
    sign_flips_e = int(np.sum(np.diff(np.sign(de)) != 0))
    sign_flips_vc = [int(np.sum(np.diff(np.sign(vc[:, i])) != 0)) for i in range(6)]
    sat_steps = int(np.sum(np.any(np.abs(vc[:, :3]) >= 0.149, axis=1)))
    print(f"Sign flips of d||e||/dt: {sign_flips_e}")
    print(f"Sign flips per vc axis  : {sign_flips_vc}")
    print(f"Steps with linear vel saturated (>=0.149): {sat_steps}/{len(times)}")

    fig, ax = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
    ax[0].plot(times, e_norm, label='||e|| stacked (8D)')
    ax[0].plot(times, max_ej, label='max ||e_j|| (per-point)')
    ax[0].axhline(5.0, color='r', ls=':', lw=1, label='5 px conv. threshold')
    ax[0].set_ylabel('Pixel error'); ax[0].legend(); ax[0].grid(alpha=0.3)
    ax[0].set_title('QMM-MPC IBVS trajectory')

    labels = ['vx', 'vy', 'vz', 'wx', 'wy', 'wz']
    for i in range(3):
        ax[1].plot(times, vc[:, i], label=labels[i])
    ax[1].axhline(0.15, color='k', ls=':', lw=0.5); ax[1].axhline(-0.15, color='k', ls=':', lw=0.5)
    ax[1].set_ylabel('Linear vel (m/s)'); ax[1].legend(); ax[1].grid(alpha=0.3)

    ax[2].plot(times, Z, label='Z (depth)')
    ax[2].axhline(0.4, color='g', ls=':', lw=1, label='Z* desired')
    ax[2].set_ylabel('Depth (m)'); ax[2].set_xlabel('Time (s)')
    ax[2].legend(); ax[2].grid(alpha=0.3)

    plt.tight_layout()
    out = bag_path.replace('.bag', '_plot.png')
    plt.savefig(out, dpi=120)
    print(f"Saved: {out}")

if __name__ == '__main__':
    main(sys.argv[1])
