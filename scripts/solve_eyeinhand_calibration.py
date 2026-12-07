#!/usr/bin/env python3
"""
Standalone eye-in-hand calibration solver (no ROS2 required).

Reimplements the Ceres-based solver from ros_eyeinhand_calibration_solver
using scipy.optimize so it runs natively in your ROS1 Noetic environment.

Solves for:
  - Qx, Tx: Camera-to-end-effector transform (T_CG = T_x)
  - Tb:     Base-to-calibration-object translation (T_BO)

from the equation:  T_x @ T_i @ T_b = T_j
  where T_i = gripper pose in base frame, T_j = target pose in camera frame

Usage:
  python3 solve_eyeinhand_calibration.py <calibration_data.yaml>
  python3 solve_eyeinhand_calibration.py config/calibration_data_20260410_120000.yaml

Output:
  - Updates src/ur5e_ibvs/config/eMc.yaml with the calibrated transform
  - Prints the transform for manual verification
"""

import numpy as np
from scipy.optimize import least_squares
import yaml
import sys
import os


def quaternion_to_rotation_matrix(q):
    """Convert quaternion [qw, qx, qy, qz] to 3x3 rotation matrix."""
    qw, qx, qy, qz = q
    return np.array([
        [1 - 2*(qy**2 + qz**2),   2*(qx*qy - qz*qw),     2*(qx*qz + qy*qw)],
        [2*(qx*qy + qz*qw),       1 - 2*(qx**2 + qz**2),  2*(qy*qz - qx*qw)],
        [2*(qx*qz - qy*qw),       2*(qy*qz + qx*qw),      1 - 2*(qx**2 + qy**2)]
    ])


def sigma_functions(qi):
    """Compute the 9 sigma functions from the calibration solver."""
    q0, q1, q2, q3 = qi
    return [
        q0**2 - q1**2 - q2**2 + q3**2,  # sigma1
        q0**2 - q1**2 + q2**2 - q3**2,  # sigma2
        q0**2 + q1**2 - q2**2 - q3**2,  # sigma3
        2*q0*q3 - 2*q1*q2,               # sigma4
        2*q0*q2 - 2*q1*q3,               # sigma5
        2*q0*q1 - 2*q2*q3,               # sigma6
        2*q0*q3 + 2*q1*q2,               # sigma7
        2*q0*q2 + 2*q1*q3,               # sigma8
        2*q0*q1 + 2*q2*q3,               # sigma9
    ]


def compute_residuals(x, tis, tjs, qis):
    """
    Compute residuals matching the Ceres cost functions f1-f4 + quaternion penalty.
    
    x = [qx_w, qx_x, qx_y, qx_z, tx_x, tx_y, tx_z, tb_x, tb_y, tb_z]
    """
    qx = x[0:4]
    tx = np.array([0.0, x[4], x[5], x[6]])
    tb = np.array([0.0, x[7], x[8], x[9]])
    
    residuals = []
    
    for i in range(len(tis)):
        ti = np.array([0.0, tis[i][0], tis[i][1], tis[i][2]])
        tj = np.array([0.0, tjs[i][0], tjs[i][1], tjs[i][2]])
        qi = qis[i]
        s = sigma_functions(qi)
        
        # f1 residual
        r1 = (- qx[1]*(ti[1]-tj[1]) - qx[2]*(ti[2]-tj[2]) - qx[3]*(ti[3]-tj[3])
               - qx[1]*tx[1] - qx[2]*tx[2] - qx[3]*tx[3]
               - tb[1]*(qx[1]*s[2] + qx[2]*s[6] - qx[3]*s[4])
               - tb[2]*(qx[2]*s[1] - qx[1]*s[3] + qx[3]*s[8])
               - tb[3]*(qx[3]*s[0] + qx[1]*s[7] - qx[2]*s[5]))
        
        # f2 residual
        r2 = (qx[0]*(ti[1]-tj[1]) + qx[0]*tx[1] - qx[2]*tx[3] + qx[3]*tx[2]
              - qx[3]*(ti[2]+tj[2]) + qx[2]*(ti[3]+tj[3])
              - tb[1]*(qx[2]*s[4] - qx[0]*s[2] + qx[3]*s[6])
              - tb[2]*(qx[3]*s[1] + qx[0]*s[3] - qx[2]*s[8])
              + tb[3]*(qx[2]*s[0] + qx[0]*s[7] + qx[3]*s[5]))
        
        # f3 residual
        r3 = (qx[0]*(ti[2]-tj[2]) + qx[0]*tx[2] + qx[1]*tx[3] - qx[3]*tx[1]
              + qx[3]*(ti[1]+tj[1]) - qx[1]*(ti[3]+tj[3])
              + tb[1]*(qx[3]*s[2] + qx[0]*s[6] + qx[1]*s[4])
              - tb[2]*(qx[1]*s[8] - qx[0]*s[1] + qx[3]*s[3])
              - tb[3]*(qx[1]*s[0] + qx[0]*s[5] - qx[3]*s[7]))
        
        # f4 residual
        r4 = (qx[0]*(ti[3]-tj[3]) + qx[0]*tx[3] - qx[1]*tx[2] + qx[2]*tx[1]
              - qx[2]*(ti[1]+tj[1]) + qx[1]*(ti[2]+tj[2])
              - tb[1]*(qx[2]*s[2] + qx[0]*s[4] - qx[1]*s[6])
              + tb[2]*(qx[1]*s[1] + qx[0]*s[8] + qx[2]*s[3])
              - tb[3]*(qx[1]*s[5] - qx[0]*s[0] + qx[2]*s[7]))
        
        residuals.extend([r1, r2, r3, r4])
    
    # Quaternion unit-norm penalty (lambda = 1e6)
    qnorm_penalty = np.sqrt(1e6) * (1.0 - (qx[0]**2 + qx[1]**2 + qx[2]**2 + qx[3]**2))
    residuals.append(qnorm_penalty)
    
    return np.array(residuals)


def solve_calibration(data_file):
    """Load calibration data and solve the optimization problem."""
    
    # Load data
    with open(data_file, 'r') as f:
        raw = yaml.safe_load(f)
    
    cal = raw['calibration_data']
    tis = cal['tis']
    qis = cal['qis']
    tjs = cal['tjs']
    n = cal['num_samples']
    
    print(f"Loaded {n} calibration samples from {data_file}")
    
    if n < 11:
        print(f"WARNING: Only {n} samples. Need at least 11 for reliable calibration!")
    
    # Initial guess: identity rotation, zero translations
    # x = [qw, qx, qy, qz, tx_x, tx_y, tx_z, tb_x, tb_y, tb_z]
    x0 = np.array([1.0, 0.0, 0.0, 0.0,   # Qx (identity)
                    0.0, 0.0, 0.1,          # Tx (small Z offset guess)
                    0.0, 0.0, 0.0])         # Tb (unknown)
    
    print("\nSolving calibration (Levenberg-Marquardt)...")
    result = least_squares(
        compute_residuals,
        x0,
        args=(tis, tjs, qis),
        method='lm',
        max_nfev=10000,
        verbose=1
    )
    
    if not result.success:
        print(f"\nWARNING: Solver did not converge: {result.message}")
    else:
        print(f"\nSolver converged! Cost: {result.cost:.6e}")
    
    # Extract results
    qx = result.x[0:4]
    qx = qx / np.linalg.norm(qx)  # Normalize quaternion
    tx = result.x[4:7]
    tb = result.x[7:10]
    
    # Build 4x4 homogeneous transform (camera-to-end-effector: eMc)
    R = quaternion_to_rotation_matrix(qx)
    eMc = np.eye(4)
    eMc[:3, :3] = R
    eMc[:3, 3] = tx
    
    print("\n" + "=" * 60)
    print("CALIBRATION RESULTS")
    print("=" * 60)
    print(f"\nQx (camera rotation, [qw,qx,qy,qz]): [{qx[0]:.6f}, {qx[1]:.6f}, {qx[2]:.6f}, {qx[3]:.6f}]")
    print(f"Tx (camera translation):  [{tx[0]:.6f}, {tx[1]:.6f}, {tx[2]:.6f}]")
    print(f"Tb (base-to-object):      [{tb[0]:.6f}, {tb[1]:.6f}, {tb[2]:.6f}]")
    print(f"\neMc (end-effector to camera) 4x4 transform:")
    for row in eMc:
        print(f"  [{row[0]:10.6f}, {row[1]:10.6f}, {row[2]:10.6f}, {row[3]:10.6f}]")
    
    # Compute Euler angles for human-readable output
    sy = np.sqrt(R[0, 0]**2 + R[1, 0]**2)
    if sy > 1e-6:
        roll = np.arctan2(R[2, 1], R[2, 2])
        pitch = np.arctan2(-R[2, 0], sy)
        yaw = np.arctan2(R[1, 0], R[0, 0])
    else:
        roll = np.arctan2(-R[1, 2], R[1, 1])
        pitch = np.arctan2(-R[2, 0], sy)
        yaw = 0

    print(f"\nEuler angles (RPY, rad): [{roll:.4f}, {pitch:.4f}, {yaw:.4f}]")
    print(f"Euler angles (RPY, deg): [{np.degrees(roll):.2f}, {np.degrees(pitch):.2f}, {np.degrees(yaw):.2f}]")
    print(f"Translation norm: {np.linalg.norm(tx):.4f} m")
    
    return eMc, qx, tx, tb


def update_eMc_yaml(eMc, output_path):
    """Write the calibrated eMc transform to the YAML config file."""
    data = eMc.flatten().tolist()
    content = {
        'eMc': {
            'rows': 4,
            'cols': 4,
            'data': [round(v, 8) for v in data]
        }
    }
    
    with open(output_path, 'w') as f:
        f.write("# Calibrated end-effector to camera transform (eMc)\n")
        f.write("# Generated by solve_eyeinhand_calibration.py\n")
        f.write(f"# Date: {__import__('datetime').datetime.now().isoformat()}\n")
        yaml.dump(content, f, default_flow_style=False)
    
    print(f"\neMc transform saved to: {output_path}")


def main():
    if len(sys.argv) < 2:
        print("Usage: python3 solve_eyeinhand_calibration.py <calibration_data.yaml>")
        print("\nThis solver reimplements the Ceres-based ros_eyeinhand_calibration_solver")
        print("using scipy.optimize.least_squares (Levenberg-Marquardt).")
        print("\nSteps:")
        print("  1. Collect data: rosrun ur5e_ibvs collect_calibration_data.py")
        print("  2. Solve:        python3 solve_eyeinhand_calibration.py calibration_data.yaml")
        sys.exit(1)
    
    data_file = sys.argv[1]
    if not os.path.exists(data_file):
        print(f"Error: File not found: {data_file}")
        sys.exit(1)
    
    eMc, qx, tx, tb = solve_calibration(data_file)
    
    # Determine output path for eMc.yaml
    script_dir = os.path.dirname(os.path.abspath(__file__))
    workspace_root = os.path.dirname(script_dir)
    eMc_path = os.path.join(workspace_root, 'src', 'ur5e_ibvs', 'config', 'eMc.yaml')
    
    print(f"\nUpdate {eMc_path} with calibrated transform? [y/N]: ", end='')
    answer = input().strip().lower()
    if answer == 'y':
        update_eMc_yaml(eMc, eMc_path)
    else:
        print("Skipped. You can manually update eMc.yaml with the values above.")


if __name__ == '__main__':
    main()
