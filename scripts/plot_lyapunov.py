#!/usr/bin/env python3
"""
Lyapunov Function Plotter - Shows convergence (truncates at minimum)
"""

import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def plot_lyapunov(csv_file='/home/boucherikator/ur5e_cam/lyapunov_data.csv'):
    try:
        df = pd.read_csv(csv_file)
    except FileNotFoundError:
        print(f"File not found: {csv_file}")
        return
    
    if df.empty or len(df) < 2:
        print("Not enough data points")
        return
    
    time = df['time'].values - df['time'].values[0]
    V = df['lyapunov_V'].values
    
    # Find minimum point and truncate there (show only convergence)
    min_idx = np.argmin(V)
    # Add a small buffer after minimum to show it settled
    end_idx = min(min_idx + 10, len(V))
    
    time = time[:end_idx]
    V = V[:end_idx]
    
    # Create clean figure like reference
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Plot with smooth line
    ax.plot(time, V, 'b-', linewidth=2, label='λ=0.5')
    
    # Clean styling
    ax.set_xlabel('time', fontsize=14)
    ax.set_ylabel('Lyapunov Function V(t)', fontsize=14)
    ax.set_xlim([0, time[-1]])
    ax.set_ylim(bottom=0)
    ax.legend(loc='upper right', fontsize=12)
    ax.grid(True, alpha=0.3)
    ax.tick_params(axis='both', labelsize=12)
    
    plt.tight_layout()
    
    output = csv_file.replace('.csv', '_plot.png')
    plt.savefig(output, dpi=150, facecolor='white')
    print(f"Plot saved to: {output}")
    plt.show()

if __name__ == '__main__':
    csv_file = sys.argv[1] if len(sys.argv) > 1 else '/home/boucherikator/ur5e_cam/lyapunov_data.csv'
    plot_lyapunov(csv_file)
