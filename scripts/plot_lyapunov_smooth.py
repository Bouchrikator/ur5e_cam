#!/usr/bin/env python3
"""
Lyapunov Function Plotter for IBVS Control - Publication Quality

Plots the Lyapunov function V(t) = (1/2) * e^T * e showing how it
decreases and stabilizes over time for visual servoing.

Usage:
    python3 plot_lyapunov_smooth.py [csv_file1] [csv_file2] ...
    
To generate data with different lambda values, run:
    roslaunch ur5e_ibvs ur5e_ibvs_demo.launch lambda:=0.25
    roslaunch ur5e_ibvs ur5e_ibvs_demo.launch lambda:=0.50
    roslaunch ur5e_ibvs ur5e_ibvs_demo.launch lambda:=0.75
"""

import sys
import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d

def smooth_data(data, sigma=2):
    """Apply Gaussian smoothing to data."""
    return gaussian_filter1d(data, sigma=sigma)

def plot_lyapunov_curves(csv_files, labels=None, output_file=None):
    """Plot multiple Lyapunov curves in publication-quality style like MATLAB."""
    
    # Set up matplotlib for publication quality (MATLAB-like style)
    plt.rcParams.update({
        'font.size': 12,
        'font.family': 'serif',
        'axes.labelsize': 14,
        'axes.titlesize': 14,
        'legend.fontsize': 11,
        'xtick.labelsize': 11,
        'ytick.labelsize': 11,
        'lines.linewidth': 2,
        'figure.figsize': (10, 7),
        'figure.dpi': 100,
        'axes.grid': True,
        'grid.alpha': 0.3,
        'axes.facecolor': 'white',
        'figure.facecolor': 'white',
    })
    
    # Colors matching the reference image (red, blue, green)
    colors = ['#E74C3C', '#3498DB', '#27AE60', '#9B59B6', '#F39C12']
    
    fig, ax = plt.subplots(figsize=(10, 7))
    
    max_time = 0
    max_V = 0
    
    for i, csv_file in enumerate(csv_files):
        try:
            # Read CSV data
            data = np.genfromtxt(csv_file, delimiter=',', skip_header=1)
            
            if data.ndim == 1:
                print(f"Warning: Only one row in {csv_file}, skipping")
                continue
                
            time = data[:, 0]
            lyapunov_V = data[:, 1]
            
            # Normalize time to start at 0
            time = time - time[0]
            
            # Smooth the data for nicer curves
            lyapunov_smooth = smooth_data(lyapunov_V, sigma=3)
            
            # Track max values for axis limits
            max_time = max(max_time, time[-1])
            max_V = max(max_V, lyapunov_smooth[0])
            
            # Generate label - extract lambda from filename if possible
            if labels and i < len(labels):
                label = labels[i]
            else:
                # Try to extract lambda from filename
                import re
                match = re.search(r'lambda[_]?(\d+)[_]?(\d+)?', csv_file)
                if match:
                    if match.group(2):
                        lam = f"{match.group(1)}.{match.group(2)}"
                    else:
                        lam = match.group(1)
                    label = f'λ={lam}'
                else:
                    # Default labels
                    default_lambdas = ['0.75', '0.50', '0.25']
                    label = f'λ={default_lambdas[i]}' if i < 3 else os.path.basename(csv_file)
            
            # Plot the curve
            color = colors[i % len(colors)]
            ax.plot(time, lyapunov_smooth, color=color, label=label, linewidth=2.5)
            
            print(f"Loaded {csv_file}: {len(time)} points, V_initial={lyapunov_V[0]:.4f}, V_final={lyapunov_V[-1]:.6f}")
            
        except Exception as e:
            print(f"Error loading {csv_file}: {e}")
            continue
    
    # Labels matching reference style
    ax.set_xlabel('time', fontsize=14)
    ax.set_ylabel('Lyapunov Function V(t)', fontsize=14)
    
    # Legend in upper right like the reference image (boxed)
    ax.legend(loc='upper right', framealpha=1.0, edgecolor='black', fancybox=False)
    
    # Set axis limits
    ax.set_xlim(0, max_time * 1.02)
    ax.set_ylim(0, max_V * 1.1)
    
    # Grid
    ax.grid(True, alpha=0.4, linestyle='-')
    
    # Make spines visible (like MATLAB)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.5)
    
    plt.tight_layout()
    
    # Save if output file specified
    if output_file:
        plt.savefig(output_file, dpi=150, bbox_inches='tight', facecolor='white')
        print(f"Plot saved to: {output_file}")
    
    plt.show()


def plot_single_lyapunov(csv_file, output_file=None):
    """Plot a single Lyapunov curve with detailed analysis."""
    
    plt.rcParams.update({
        'font.size': 12,
        'axes.labelsize': 14,
        'lines.linewidth': 2,
    })
    
    # Read data
    try:
        data = np.genfromtxt(csv_file, delimiter=',', skip_header=1)
        time = data[:, 0] - data[0, 0]  # Normalize to start at 0
        lyapunov_V = data[:, 1]
        error_norm = data[:, 2]
    except Exception as e:
        print(f"Error reading {csv_file}: {e}")
        return
    
    # Smooth data
    lyapunov_smooth = smooth_data(lyapunov_V, sigma=3)
    error_smooth = smooth_data(error_norm, sigma=3)
    
    # Create figure with two subplots
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    
    # Plot 1: Lyapunov function
    ax1.plot(time, lyapunov_smooth, color='#2E86AB', linewidth=2.5, label='V(t) = ½eᵀe')
    ax1.fill_between(time, 0, lyapunov_smooth, alpha=0.2, color='#2E86AB')
    ax1.set_ylabel('Lyapunov Function V(t)', fontsize=14)
    ax1.set_title('IBVS Lyapunov Stability Analysis', fontsize=14, fontweight='bold')
    ax1.legend(loc='upper right')
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(bottom=0)
    
    # Add convergence info
    initial_V = lyapunov_V[0]
    final_V = lyapunov_V[-1]
    reduction = (1 - final_V/initial_V) * 100 if initial_V > 0 else 0
    ax1.text(0.02, 0.95, f'V₀ = {initial_V:.4f}\nV_final = {final_V:.6f}\nReduction: {reduction:.1f}%',
             transform=ax1.transAxes, fontsize=10, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    # Plot 2: Error norm
    ax2.plot(time, error_smooth, color='#A23B72', linewidth=2.5, label='||e||')
    ax2.fill_between(time, 0, error_smooth, alpha=0.2, color='#A23B72')
    ax2.set_xlabel('time (s)', fontsize=14)
    ax2.set_ylabel('Error Norm ||e||', fontsize=14)
    ax2.legend(loc='upper right')
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(bottom=0)
    ax2.set_xlim(left=0)
    
    plt.tight_layout()
    
    if output_file:
        plt.savefig(output_file, dpi=150, bbox_inches='tight', facecolor='white')
        print(f"Plot saved to: {output_file}")
    
    plt.show()
    
    # Print analysis
    print("\n" + "="*50)
    print("LYAPUNOV STABILITY ANALYSIS")
    print("="*50)
    print(f"Duration: {time[-1]:.2f} s")
    print(f"Initial V(0): {initial_V:.6f}")
    print(f"Final V(T): {final_V:.6f}")
    print(f"Reduction: {reduction:.2f}%")
    print(f"Initial ||e||: {error_norm[0]:.6f}")
    print(f"Final ||e||: {error_norm[-1]:.6f}")
    
    # Check monotonic decrease
    dV = np.diff(lyapunov_smooth)
    negative_ratio = np.sum(dV < 0) / len(dV) * 100
    print(f"dV/dt < 0: {negative_ratio:.1f}% of samples")
    
    if reduction > 90 and negative_ratio > 80:
        print("✓ System shows good Lyapunov stability!")
    elif reduction > 50:
        print("~ System is converging but with some oscillations")
    else:
        print("✗ System may not be converging properly - check control parameters")
    print("="*50)


def main():
    default_path = '/home/boucherikator/ur5e_cam/lyapunov_data.csv'
    
    if len(sys.argv) > 1:
        csv_files = sys.argv[1:]
        
        if len(csv_files) == 1:
            # Single file - detailed analysis
            plot_single_lyapunov(csv_files[0], 
                               output_file=csv_files[0].replace('.csv', '_lyapunov_plot.png'))
        else:
            # Multiple files - comparison plot
            plot_lyapunov_curves(csv_files,
                               output_file='/home/boucherikator/ur5e_cam/lyapunov_comparison.png')
    else:
        # Use default file
        if os.path.exists(default_path):
            plot_single_lyapunov(default_path,
                               output_file=default_path.replace('.csv', '_plot.png'))
        else:
            print(f"No data file found at {default_path}")
            print("\nUsage:")
            print("  python3 plot_lyapunov_smooth.py                    # Use default file")
            print("  python3 plot_lyapunov_smooth.py data.csv           # Single file")
            print("  python3 plot_lyapunov_smooth.py l025.csv l050.csv  # Compare multiple")


if __name__ == '__main__':
    main()
