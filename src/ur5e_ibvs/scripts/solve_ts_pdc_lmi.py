#!/usr/bin/env python3
"""
TS-PDC IBVS LMI Gain Solver

Solves the convex LMI synthesis problem for Takagi-Sugeno PDC visual servoing
with 4 point features (k=8) using Chaumette's reduced error formulation.

The reduced state is x = L_hat_pinv @ e ∈ R^6, giving a square system.

Convex LMI conditions for r=2 rules:
1. sym(B1 @ M1) > 0
2. sym(B2 @ M2) > 0  
3. sym((B1 @ M2 + B2 @ M1)/2) > 0

Recovery: F_i = M_i @ inv(X), P = inv(X)

Author: Generated for UR5e IBVS Project
"""

import numpy as np
import cvxpy as cp
from typing import Tuple, Optional
import yaml
import os

def build_interaction_matrix_point(x: float, y: float, Z: float) -> np.ndarray:
    """
    Build the 2x6 interaction matrix for a single point feature.
    
    Following Chaumette 2006:
    L = [[-1/Z,    0, x/Z,  xy, -(1+x²),  y],
         [   0, -1/Z, y/Z, 1+y²,   -xy, -x]]
    
    Args:
        x: Normalized x coordinate
        y: Normalized y coordinate
        Z: Depth
    
    Returns:
        2x6 interaction matrix
    """
    L = np.array([
        [-1.0/Z,     0.0, x/Z,      x*y, -(1+x*x),  y],
        [    0.0, -1.0/Z, y/Z,  1+y*y,     -x*y, -x]
    ])
    return L


def build_stacked_interaction_matrix(points: np.ndarray, Z: float) -> np.ndarray:
    """
    Build the 8x6 stacked interaction matrix for 4 point features.
    
    Args:
        points: 4x2 array of (x, y) normalized coordinates
        Z: Depth (scalar, same for all points)
    
    Returns:
        8x6 interaction matrix L_e
    """
    L_e = np.zeros((8, 6))
    for i in range(4):
        x, y = points[i]
        L_e[2*i:2*i+2, :] = build_interaction_matrix_point(x, y, Z)
    return L_e


def compute_vertex_matrices(
    s_star: np.ndarray,
    Z0: float,
    Z_min: float,
    Z_max: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute the constant matrices for TS-PDC design.
    
    Args:
        s_star: 4x2 array of desired feature coordinates
        Z0: Nominal depth for computing L_hat
        Z_min: Minimum depth (close vertex)
        Z_max: Maximum depth (far vertex)
    
    Returns:
        L_hat: 8x6 interaction matrix at (s*, Z0)
        L_hat_pinv: 6x8 pseudo-inverse of L_hat
        B1: 6x6 projected input matrix at far vertex (Z_max)
        B2: 6x6 projected input matrix at close vertex (Z_min)
    """
    # Compute L_hat at nominal depth
    L_hat = build_stacked_interaction_matrix(s_star, Z0)
    
    # Compute pseudo-inverse
    L_hat_pinv = np.linalg.pinv(L_hat)  # 6x8
    
    # Compute vertex interaction matrices
    L_far = build_stacked_interaction_matrix(s_star, Z_max)   # 8x6
    L_close = build_stacked_interaction_matrix(s_star, Z_min) # 8x6
    
    # Projected input matrices: B = L_hat_pinv @ L
    B1 = L_hat_pinv @ L_far    # 6x6, far vertex
    B2 = L_hat_pinv @ L_close  # 6x6, close vertex
    
    return L_hat, L_hat_pinv, B1, B2


def solve_ts_pdc_lmi(
    B1: np.ndarray,
    B2: np.ndarray,
    eps: float = 1e-6,
    verbose: bool = True
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], bool]:
    """
    Solve the convex LMI synthesis problem for TS-PDC gains.
    
    Variables: X ≻ 0, M1, M2 ∈ R^{6×6}
    
    LMI Conditions:
    1. sym(B1 @ M1) ≻ eps*I
    2. sym(B2 @ M2) ≻ eps*I
    3. sym((B1 @ M2 + B2 @ M1)/2) ≻ eps*I
    
    Args:
        B1: 6x6 projected input matrix at far vertex
        B2: 6x6 projected input matrix at close vertex
        eps: Small positive margin for strict inequality
        verbose: Print solver output
    
    Returns:
        F1: 6x6 gain matrix for far rule (or None if infeasible)
        F2: 6x6 gain matrix for close rule (or None if infeasible)
        P: 6x6 Lyapunov matrix (or None if infeasible)
        feasible: True if LMIs are feasible
    """
    n = 6  # State dimension
    
    # Decision variables
    X = cp.Variable((n, n), symmetric=True)
    M1 = cp.Variable((n, n))
    M2 = cp.Variable((n, n))
    
    # Constraints
    constraints = []
    
    # X ≻ eps*I (positive definite)
    constraints.append(X >> eps * np.eye(n))
    
    # Condition 1: sym(B1 @ M1) ≻ eps*I
    Q1 = B1 @ M1 + M1.T @ B1.T
    constraints.append(Q1 >> eps * np.eye(n))
    
    # Condition 2: sym(B2 @ M2) ≻ eps*I
    Q2 = B2 @ M2 + M2.T @ B2.T
    constraints.append(Q2 >> eps * np.eye(n))
    
    # Condition 3: sym((B1 @ M2 + B2 @ M1)/2) ≻ eps*I
    Q3 = 0.5 * (B1 @ M2 + B2 @ M1 + M2.T @ B1.T + M1.T @ B2.T)
    constraints.append(Q3 >> eps * np.eye(n))
    
    # Objective: Minimize trace(X) to get a "balanced" solution
    # Alternative: maximize minimum eigenvalue, or use trace(M1.T @ M1 + M2.T @ M2) to minimize gains
    objective = cp.Minimize(cp.trace(X) + 0.01 * (cp.norm(M1, 'fro') + cp.norm(M2, 'fro')))
    
    # Solve
    prob = cp.Problem(objective, constraints)
    
    try:
        prob.solve(solver=cp.MOSEK, verbose=verbose)
    except cp.error.SolverError:
        try:
            prob.solve(solver=cp.SCS, verbose=verbose, max_iters=10000)
        except cp.error.SolverError:
            prob.solve(solver=cp.CVXOPT, verbose=verbose)
    
    if prob.status in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE]:
        X_val = X.value
        M1_val = M1.value
        M2_val = M2.value
        
        # Recover gains: F_i = M_i @ inv(X)
        X_inv = np.linalg.inv(X_val)
        F1 = M1_val @ X_inv
        F2 = M2_val @ X_inv
        
        # Lyapunov matrix: P = inv(X)
        P = X_inv
        
        return F1, F2, P, True
    else:
        print(f"LMI problem status: {prob.status}")
        return None, None, None, False


def verify_stability(
    B1: np.ndarray, B2: np.ndarray,
    F1: np.ndarray, F2: np.ndarray,
    P: np.ndarray,
    Z_min: float, Z_max: float,
    n_samples: int = 50
) -> Tuple[float, np.ndarray]:
    """
    Verify closed-loop stability by checking eigenvalues across depth range.
    
    Args:
        B1, B2: Vertex input matrices
        F1, F2: PDC gains
        P: Lyapunov matrix
        Z_min, Z_max: Depth range
        n_samples: Number of depth samples
    
    Returns:
        max_real_eig: Maximum real part of eigenvalues across all Z
        all_eigs: Array of all eigenvalues for each Z sample
    """
    alpha_min = 1.0 / Z_max
    alpha_max = 1.0 / Z_min
    
    max_real_eig = -np.inf
    all_eigs = []
    
    Z_samples = np.linspace(Z_min, Z_max, n_samples)
    
    print("\n" + "="*70)
    print("STABILITY VERIFICATION")
    print("="*70)
    
    for Z in Z_samples:
        alpha = 1.0 / Z
        
        # Membership functions
        h_far = (alpha_max - alpha) / (alpha_max - alpha_min)
        h_close = (alpha - alpha_min) / (alpha_max - alpha_min)
        
        # Clamp
        h_far = np.clip(h_far, 0, 1)
        h_close = np.clip(h_close, 0, 1)
        
        # TS model and controller
        B_z = h_far * B1 + h_close * B2
        F_z = h_far * F1 + h_close * F2
        
        # Closed-loop: dx/dt = -B(Z) @ F(Z) @ x
        A_cl = -B_z @ F_z
        
        eigs = np.linalg.eigvals(A_cl)
        max_real = np.max(np.real(eigs))
        
        all_eigs.append(eigs)
        
        if max_real > max_real_eig:
            max_real_eig = max_real
    
    print(f"Depth range: [{Z_min}, {Z_max}] m")
    print(f"Maximum real part of eigenvalues: {max_real_eig:.6e}")
    
    if max_real_eig < 0:
        print("✓ All closed-loop eigenvalues have NEGATIVE real parts.")
        print("✓ System is STABLE across entire depth range.")
    else:
        print("✗ WARNING: Some eigenvalues have non-negative real parts!")
        print("✗ Stability NOT guaranteed!")
    
    return max_real_eig, np.array(all_eigs)


def verify_lyapunov_conditions(
    B1: np.ndarray, B2: np.ndarray,
    F1: np.ndarray, F2: np.ndarray,
    P: np.ndarray
) -> bool:
    """
    Verify the three Lyapunov LMI conditions numerically.
    """
    print("\n" + "="*70)
    print("LYAPUNOV LMI VERIFICATION")
    print("="*70)
    
    # G_ij = -B_i @ F_j
    G11 = -B1 @ F1
    G22 = -B2 @ F2
    G12 = -B1 @ F2
    G21 = -B2 @ F1
    
    # Condition 1: sym(P @ G11) < 0
    Q1 = P @ G11 + G11.T @ P
    eigs1 = np.linalg.eigvalsh(Q1)
    max_eig1 = np.max(eigs1)
    print(f"Condition 1: sym(P @ G11)")
    print(f"  Eigenvalues: {eigs1}")
    print(f"  Max eigenvalue: {max_eig1:.6e} {'< 0 ✓' if max_eig1 < 0 else '>= 0 ✗'}")
    
    # Condition 2: sym(P @ G22) < 0
    Q2 = P @ G22 + G22.T @ P
    eigs2 = np.linalg.eigvalsh(Q2)
    max_eig2 = np.max(eigs2)
    print(f"\nCondition 2: sym(P @ G22)")
    print(f"  Eigenvalues: {eigs2}")
    print(f"  Max eigenvalue: {max_eig2:.6e} {'< 0 ✓' if max_eig2 < 0 else '>= 0 ✗'}")
    
    # Condition 3: sym(P @ (G12+G21)/2) < 0
    G_cross = 0.5 * (G12 + G21)
    Q3 = P @ G_cross + G_cross.T @ P
    eigs3 = np.linalg.eigvalsh(Q3)
    max_eig3 = np.max(eigs3)
    print(f"\nCondition 3: sym(P @ (G12+G21)/2)")
    print(f"  Eigenvalues: {eigs3}")
    print(f"  Max eigenvalue: {max_eig3:.6e} {'< 0 ✓' if max_eig3 < 0 else '>= 0 ✗'}")
    
    all_satisfied = (max_eig1 < 0) and (max_eig2 < 0) and (max_eig3 < 0)
    
    print("\n" + "-"*70)
    if all_satisfied:
        print("✓ ALL THREE LYAPUNOV CONDITIONS SATISFIED")
    else:
        print("✗ SOME CONDITIONS NOT SATISFIED")
    
    return all_satisfied


def save_gains_to_yaml(
    F1: np.ndarray, F2: np.ndarray, P: np.ndarray,
    L_hat_pinv: np.ndarray,
    B1: np.ndarray, B2: np.ndarray,
    s_star: np.ndarray,
    Z0: float, Z_min: float, Z_max: float,
    filepath: str
):
    """Save LMI-solved gains to YAML file for ROS node loading."""
    
    data = {
        'ts_pdc_lmi_gains': {
            # Depth parameters
            'Z0': float(Z0),
            'Z_min': float(Z_min),
            'Z_max': float(Z_max),
            
            # Desired features (flattened)
            's_star': s_star.flatten().tolist(),
            
            # PDC gains (row-major flattened)
            'F1': F1.flatten().tolist(),
            'F2': F2.flatten().tolist(),
            
            # Lyapunov matrix
            'P': P.flatten().tolist(),
            
            # Constant pseudo-inverse matrix (for computing x = L_hat_pinv @ e)
            'L_hat_pinv': L_hat_pinv.flatten().tolist(),
            
            # Vertex matrices (for verification)
            'B1': B1.flatten().tolist(),
            'B2': B2.flatten().tolist(),
            
            # Matrix dimensions
            'n_features': 4,
            'state_dim': 6,
            'error_dim': 8,
        }
    }
    
    with open(filepath, 'w') as f:
        yaml.dump(data, f, default_flow_style=False, width=200)
    
    print(f"\nGains saved to: {filepath}")


def save_gains_to_npz(
    F1: np.ndarray, F2: np.ndarray, P: np.ndarray,
    L_hat_pinv: np.ndarray,
    B1: np.ndarray, B2: np.ndarray,
    s_star: np.ndarray,
    Z0: float, Z_min: float, Z_max: float,
    filepath: str
):
    """Save LMI-solved gains to NPZ file for Python/NumPy loading."""
    
    np.savez(
        filepath,
        F1=F1, F2=F2, P=P,
        L_hat_pinv=L_hat_pinv,
        B1=B1, B2=B2,
        s_star=s_star,
        Z0=np.array([Z0]),
        Z_min=np.array([Z_min]),
        Z_max=np.array([Z_max])
    )
    
    print(f"Gains saved to: {filepath}")


def print_matrices_for_cpp(
    F1: np.ndarray, F2: np.ndarray, P: np.ndarray,
    L_hat_pinv: np.ndarray
):
    """Print matrices in C++ array initialization format."""
    
    print("\n" + "="*70)
    print("C++ MATRIX INITIALIZATION CODE")
    print("="*70)
    
    def format_matrix_cpp(name: str, M: np.ndarray, var_type: str = "double"):
        rows, cols = M.shape
        print(f"\n// {name}: {rows}x{cols}")
        print(f"const {var_type} {name}[{rows}][{cols}] = {{")
        for i in range(rows):
            row_str = ", ".join([f"{M[i,j]:+.10e}" for j in range(cols)])
            comma = "," if i < rows - 1 else ""
            print(f"    {{{row_str}}}{comma}")
        print("};")
    
    format_matrix_cpp("F1", F1)
    format_matrix_cpp("F2", F2)
    format_matrix_cpp("P", P)
    format_matrix_cpp("L_hat_pinv", L_hat_pinv)


def main():
    """Main function to solve LMIs and generate gains."""
    
    print("="*70)
    print("TS-PDC IBVS LMI GAIN SOLVER")
    print("4 Point Features (k=8) → Reduced State (n=6)")
    print("="*70)
    
    # ============================================
    # CONFIGURATION - Match your simulation setup
    # ============================================
    
    # Desired features in normalized image coordinates
    # These should match your visual servoing target (cube corners)
    # For a 5cm cube at Z=0.4m with camera f=554.25:
    # half_size = 0.025m, in normalized coords: 0.025/0.4 = 0.0625
    half_norm = 0.0625  # Adjust based on your cube_size and desired_Z
    
    s_star = np.array([
        [-half_norm, -half_norm],  # Point 0: top-left
        [ half_norm, -half_norm],  # Point 1: top-right
        [ half_norm,  half_norm],  # Point 2: bottom-right
        [-half_norm,  half_norm],  # Point 3: bottom-left
    ])
    
    # Depth parameters
    Z0 = 0.5      # Nominal depth for L_hat computation
    Z_min = 0.2   # Minimum expected depth
    Z_max = 1.0   # Maximum expected depth
    
    print(f"\nConfiguration:")
    print(f"  Desired features s*:\n{s_star}")
    print(f"  Nominal depth Z0: {Z0} m")
    print(f"  Depth range: [{Z_min}, {Z_max}] m")
    
    # ============================================
    # COMPUTE VERTEX MATRICES
    # ============================================
    
    L_hat, L_hat_pinv, B1, B2 = compute_vertex_matrices(s_star, Z0, Z_min, Z_max)
    
    print(f"\nL_hat (8x6) at s*, Z0={Z0}:")
    print(L_hat)
    
    print(f"\nL_hat_pinv (6x8):")
    print(L_hat_pinv)
    
    print(f"\nB1 = L_hat_pinv @ L(s*, Z_max) [far vertex, 6x6]:")
    print(B1)
    print(f"  Eigenvalues: {np.linalg.eigvals(B1)}")
    
    print(f"\nB2 = L_hat_pinv @ L(s*, Z_min) [close vertex, 6x6]:")
    print(B2)
    print(f"  Eigenvalues: {np.linalg.eigvals(B2)}")
    
    # ============================================
    # SOLVE LMIs
    # ============================================
    
    print("\n" + "="*70)
    print("SOLVING LMI SYNTHESIS PROBLEM")
    print("="*70)
    
    F1, F2, P, feasible = solve_ts_pdc_lmi(B1, B2, eps=1e-6, verbose=True)
    
    if not feasible:
        print("\n✗ LMI problem is INFEASIBLE!")
        print("  Check your depth range and feature configuration.")
        return
    
    print("\n✓ LMI problem SOLVED!")
    
    print(f"\nF1 (6x6) - Far vertex gain:")
    print(F1)
    
    print(f"\nF2 (6x6) - Close vertex gain:")
    print(F2)
    
    print(f"\nP (6x6) - Lyapunov matrix:")
    print(P)
    print(f"  Eigenvalues: {np.linalg.eigvalsh(P)}")
    print(f"  Condition number: {np.linalg.cond(P):.2e}")
    
    # ============================================
    # VERIFY CONDITIONS
    # ============================================
    
    verify_lyapunov_conditions(B1, B2, F1, F2, P)
    
    max_real_eig, _ = verify_stability(B1, B2, F1, F2, P, Z_min, Z_max)
    
    # ============================================
    # SAVE RESULTS
    # ============================================
    
    # Get the script directory
    script_dir = os.path.dirname(os.path.abspath(__file__))
    config_dir = os.path.join(script_dir, '..', 'config')
    os.makedirs(config_dir, exist_ok=True)
    
    yaml_path = os.path.join(config_dir, 'ts_pdc_lmi_gains.yaml')
    npz_path = os.path.join(config_dir, 'ts_pdc_lmi_gains.npz')
    
    save_gains_to_yaml(F1, F2, P, L_hat_pinv, B1, B2, s_star, Z0, Z_min, Z_max, yaml_path)
    save_gains_to_npz(F1, F2, P, L_hat_pinv, B1, B2, s_star, Z0, Z_min, Z_max, npz_path)
    
    # Print C++ code
    print_matrices_for_cpp(F1, F2, P, L_hat_pinv)
    
    print("\n" + "="*70)
    print("DONE")
    print("="*70)


if __name__ == "__main__":
    main()
