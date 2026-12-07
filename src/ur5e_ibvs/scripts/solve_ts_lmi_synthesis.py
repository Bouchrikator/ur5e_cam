#!/usr/bin/env python3
"""
TS-PDC IBVS LMI Synthesis

This script performs TRUE LMI synthesis to find stabilizing controller gains
K1 and K2 for a 2-rule Takagi-Sugeno IBVS controller.

Theory:
  TS Model: ė = Σ_i h_i(Z) * B_i * v  where B_i = Le(Z_i)
  PDC Control: v = -Σ_j h_j(Z) * K_j * e
  Closed-loop: ė = -Σ_{i,j} h_i*h_j * B_i*K_j * e

  Lyapunov stability with V = e'Pe requires:
    (B_i*K_j)' P + P B_i*K_j < 0  for all i,j

  Change of variables: X = P^{-1}, M_j = K_j * X
  LMI becomes: Sym(B_i * M_j) < 0

  Decision variables:
    X ∈ R^{8×8} symmetric positive definite
    M1, M2 ∈ R^{6×8}

  Constraints:
    X >> ε*I
    Sym(B1*M1) << -ε*I
    Sym(B2*M2) << -ε*I
    Sym(B1*M2 + B2*M1) << -ε*I

  Recovery: K_i = M_i * X^{-1}

Dimensions:
  B1, B2: 8×6 (interaction matrices)
  X: 8×8 (inverse Lyapunov matrix)
  M1, M2: 6×8 (controller × X)
  K1, K2: 6×8 (controller gains)
  e: 8×1 (error vector)
  v: 6×1 (velocity command)

Author: TS-IBVS Project
"""

import numpy as np
import cvxpy as cp
from typing import Tuple, Optional
import sys


def build_interaction_matrix(points: np.ndarray, Z: float) -> np.ndarray:
    """
    Build the stacked interaction matrix for N point features.
    
    For each point (x, y) at depth Z, the interaction matrix block is:
    L = [[-1/Z,    0,  x/Z,   xy,    -(1+x²),  y  ],
         [  0,  -1/Z,  y/Z, 1+y²,     -xy,   -x  ]]
    
    Args:
        points: Nx2 array of normalized image coordinates [[x1,y1], [x2,y2], ...]
        Z: depth value
        
    Returns:
        Le: (2N)×6 interaction matrix
    """
    N = points.shape[0]
    Le = np.zeros((2*N, 6))
    
    for i, (x, y) in enumerate(points):
        # Row for x-coordinate
        Le[2*i, :] = [-1/Z, 0, x/Z, x*y, -(1 + x**2), y]
        # Row for y-coordinate
        Le[2*i+1, :] = [0, -1/Z, y/Z, 1 + y**2, -x*y, -x]
    
    return Le


def solve_ts_pdc_lmi(B1: np.ndarray, B2: np.ndarray, 
                     eps: float = 1e-4,
                     solver: str = 'SCS',
                     verbose: bool = True) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], dict]:
    """
    Solve TS-PDC LMI synthesis problem.
    
    Find X, M1, M2 such that:
      X >> eps*I
      Sym(B1*M1) << -eps*I
      Sym(B2*M2) << -eps*I
      Sym(B1*M2 + B2*M1) << -eps*I
    
    Then recover K1 = M1 * X^{-1}, K2 = M2 * X^{-1}
    
    Args:
        B1: 8×6 interaction matrix at Z_min
        B2: 8×6 interaction matrix at Z_max
        eps: small positive constant for strict inequalities
        solver: CVXPY solver name ('SCS', 'MOSEK', 'ECOS', 'CVXOPT')
        verbose: print progress
        
    Returns:
        K1: 6×8 controller gain for rule 1 (close), or None if infeasible
        K2: 6×8 controller gain for rule 2 (far), or None if infeasible
        info: dictionary with solver info and LMI eigenvalues
    """
    n = B1.shape[0]  # 8 (error dimension)
    m = B1.shape[1]  # 6 (velocity dimension)
    
    if verbose:
        print("=" * 70)
        print("TS-PDC LMI Synthesis (X = I)")
        print("=" * 70)
        print(f"\nDimensions: n={n} (error), m={m} (velocity)")
        print(f"B1 shape: {B1.shape}, B2 shape: {B2.shape}")
        print(f"Solver: {solver}, eps: {eps}")
        print(f"X is fixed to identity matrix I_{n}x{n}")
    
    # Decision variables
    # X is fixed to identity matrix: X = I
    # This means P = X^{-1} = I and K_i = M_i @ X^{-1} = M_i
    M1 = cp.Variable((m, n))  # 6×8 (this IS K1 since X=I)
    M2 = cp.Variable((m, n))  # 6×8 (this IS K2 since X=I)
    
    # Helper: Sym(Q) = Q + Q.T
    def Sym(Q):
        return Q + Q.T
    
    # Constraints (with X = I, so M_i = K_i directly)
    constraints = [
        # LMI_1: Sym(B1*M1) << -eps*I
        Sym(B1 @ M1) << -eps * np.eye(n),
        
        # LMI_2: Sym(B2*M2) << -eps*I
        Sym(B2 @ M2) << -eps * np.eye(n),
        
        # LMI_12: Sym(B1*M2 + B2*M1) << -eps*I
        Sym(B1 @ M2 + B2 @ M1) << -eps * np.eye(n),
    ]
    
    # Objective: feasibility problem (minimize 0)
    # Alternatively, can maximize minimum eigenvalue margin
    objective = cp.Minimize(0)
    
    # Solve
    problem = cp.Problem(objective, constraints)
    
    # Try different solvers if needed
    solvers_to_try = [solver]
    if solver != 'SCS':
        solvers_to_try.append('SCS')
    if solver != 'ECOS':
        solvers_to_try.append('ECOS')
    
    solved = False
    for slv in solvers_to_try:
        try:
            if verbose:
                print(f"\nTrying solver: {slv}...")
            problem.solve(solver=slv, verbose=False)
            if problem.status in ['optimal', 'optimal_inaccurate']:
                solved = True
                if verbose:
                    print(f"  Status: {problem.status}")
                break
            else:
                if verbose:
                    print(f"  Status: {problem.status}")
        except Exception as e:
            if verbose:
                print(f"  Error: {e}")
    
    info = {
        'status': problem.status,
        'solver': slv if solved else None,
        'eps': eps,
    }
    
    if not solved or problem.status not in ['optimal', 'optimal_inaccurate']:
        if verbose:
            print("\n" + "=" * 70)
            print("INFEASIBLE - No stabilizing controller found!")
            print("=" * 70)
            print("\nPossible solutions:")
            print("  1. Reduce Z_max/Z_min ratio (currently this affects the LMI cross-term)")
            print("  2. Try smaller eps (e.g., 1e-6)")
            print("  3. Add scaling/normalization to B1, B2")
            print("  4. Use relaxed LMI conditions")
        return None, None, info
    
    # Extract solution
    # Since X = I (identity), K_i = M_i directly
    X_val = np.eye(n)  # X is fixed to identity
    M1_val = M1.value
    M2_val = M2.value
    
    # With X = I: K_i = M_i @ X^{-1} = M_i @ I = M_i
    K1 = M1_val
    K2 = M2_val
    
    # Verify LMIs with recovered gains
    P = np.eye(n)  # Lyapunov matrix P = X^{-1} = I
    
    LMI1 = (B1 @ K1).T @ P + P @ B1 @ K1
    LMI2 = (B2 @ K2).T @ P + P @ B2 @ K2
    LMI12 = (B1 @ K2).T @ P + P @ B1 @ K2 + (B2 @ K1).T @ P + P @ B2 @ K1
    
    # Alternative verification using M directly
    LMI1_M = B1 @ M1_val + M1_val.T @ B1.T
    LMI2_M = B2 @ M2_val + M2_val.T @ B2.T
    LMI12_M = B1 @ M2_val + M2_val.T @ B1.T + B2 @ M1_val + M1_val.T @ B2.T
    
    info['X'] = X_val
    info['M1'] = M1_val
    info['M2'] = M2_val
    info['P'] = P
    info['LMI1_eigs'] = np.linalg.eigvalsh(LMI1_M)
    info['LMI2_eigs'] = np.linalg.eigvalsh(LMI2_M)
    info['LMI12_eigs'] = np.linalg.eigvalsh(LMI12_M)
    
    if verbose:
        print("\n" + "=" * 70)
        print("SUCCESS - Stabilizing controller found!")
        print("=" * 70)
        
        print("\n--- Lyapunov Matrix P = X^{-1} ---")
        print(f"  P eigenvalues: {np.sort(np.linalg.eigvalsh(P))}")
        print(f"  P condition number: {np.linalg.cond(P):.2e}")
        
        print("\n--- LMI Verification (should all be < 0) ---")
        print(f"  LMI_1  max eigenvalue: {np.max(info['LMI1_eigs']):.6e}")
        print(f"  LMI_2  max eigenvalue: {np.max(info['LMI2_eigs']):.6e}")
        print(f"  LMI_12 max eigenvalue: {np.max(info['LMI12_eigs']):.6e}")
        
        print("\n--- Controller Gains ---")
        print(f"  K1 shape: {K1.shape}")
        print(f"  K2 shape: {K2.shape}")
        print(f"  K1 Frobenius norm: {np.linalg.norm(K1, 'fro'):.4f}")
        print(f"  K2 Frobenius norm: {np.linalg.norm(K2, 'fro'):.4f}")
    
    return K1, K2, info


def format_matrix_for_cpp(name: str, matrix: np.ndarray, precision: int = 8) -> str:
    """Format a matrix as C++ code."""
    rows, cols = matrix.shape
    lines = [f"// {name}: {rows}×{cols} matrix (row-major)"]
    lines.append(f"const double {name}[{rows}][{cols}] = {{")
    
    for i in range(rows):
        row_str = "    {" + ", ".join(f"{matrix[i,j]:.{precision}e}" for j in range(cols)) + "}"
        if i < rows - 1:
            row_str += ","
        lines.append(row_str)
    
    lines.append("};")
    return "\n".join(lines)


def format_matrix_flat_for_cpp(name: str, matrix: np.ndarray, precision: int = 8) -> str:
    """Format a matrix as a flat C++ array (row-major)."""
    rows, cols = matrix.shape
    flat = matrix.flatten()
    lines = [f"// {name}: {rows}×{cols} matrix as flat array (row-major)"]
    lines.append(f"const std::array<double, {rows*cols}> {name} = {{")
    
    # Format in groups of cols for readability
    for i in range(rows):
        start = i * cols
        end = start + cols
        row_str = "    " + ", ".join(f"{flat[j]:.{precision}e}" for j in range(start, end))
        if i < rows - 1:
            row_str += ","
        lines.append(row_str)
    
    lines.append("};")
    return "\n".join(lines)


def main():
    print("=" * 70)
    print("TS-PDC IBVS LMI Synthesis for UR5e Visual Servoing")
    print("=" * 70)
    
    # ========================================
    # Configuration
    # ========================================
    
    # Desired feature points (normalized image coordinates)
    # These should match your target configuration
    # For a square pattern centered at origin with half-width 0.0625
    half_size = 0.0625  # In normalized coordinates
    desired_points = np.array([
        [-half_size, -half_size],  # top-left
        [+half_size, -half_size],  # top-right
        [+half_size, +half_size],  # bottom-right
        [-half_size, +half_size],  # bottom-left
    ])
    
    # Depth bounds
    Z_min = 0.2   # Close to camera (minimum expected depth)
    Z_max = 1.0   # Far from camera (maximum expected depth)
    
    print(f"\n--- Configuration ---")
    print(f"Desired feature points (normalized):")
    for i, (x, y) in enumerate(desired_points):
        print(f"  Point {i+1}: ({x:.4f}, {y:.4f})")
    print(f"Depth range: Z_min={Z_min}m, Z_max={Z_max}m (ratio={Z_max/Z_min:.1f})")
    
    # ========================================
    # Build Interaction Matrices
    # ========================================
    
    B1 = build_interaction_matrix(desired_points, Z_min)  # Close (8×6)
    B2 = build_interaction_matrix(desired_points, Z_max)  # Far (8×6)
    
    print(f"\n--- Interaction Matrices ---")
    print(f"B1 = Le(Z_min={Z_min}) shape: {B1.shape}")
    print(f"B2 = Le(Z_max={Z_max}) shape: {B2.shape}")
    
    print("\nB1 (Z_min, close):")
    print(B1)
    print("\nB2 (Z_max, far):")
    print(B2)
    
    # ========================================
    # Solve LMI Synthesis
    # ========================================
    
    # Try different eps values if needed
    eps_values = [1e-3, 1e-4, 1e-5, 1e-6]
    
    K1, K2, info = None, None, {}
    
    for eps in eps_values:
        print(f"\n{'='*70}")
        print(f"Attempting synthesis with eps = {eps}")
        print(f"{'='*70}")
        
        K1, K2, info = solve_ts_pdc_lmi(B1, B2, eps=eps, solver='SCS', verbose=True)
        
        if K1 is not None:
            break
        print(f"\nFailed with eps={eps}, trying smaller value...")
    
    if K1 is None:
        print("\n" + "!" * 70)
        print("SYNTHESIS FAILED FOR ALL EPS VALUES")
        print("!" * 70)
        print("\nThe LMI problem is infeasible. This typically happens when:")
        print("  1. The Z_max/Z_min ratio is too large")
        print("  2. The system structure prevents finding a common Lyapunov function")
        print("\nFallback options:")
        print("  A. Use a single Le+ at reference depth (no true TS-PDC)")
        print("  B. Use different Lyapunov functions per rule (more complex)")
        print("  C. Use practical stability arguments (controller works empirically)")
        
        # Provide fallback: pseudoinverse-based gains
        print("\n--- FALLBACK: Pseudoinverse-based gains ---")
        K1_fallback = np.linalg.pinv(B1)
        K2_fallback = np.linalg.pinv(B2)
        print(f"K1 (pinv) shape: {K1_fallback.shape}")
        print(f"K2 (pinv) shape: {K2_fallback.shape}")
        
        # Export fallback gains
        print("\n" + "=" * 70)
        print("C++ Code for FALLBACK Gains (Pseudoinverse-based)")
        print("WARNING: Cross-term LMI not satisfied!")
        print("=" * 70)
        print(format_matrix_for_cpp("K1_close", K1_fallback))
        print()
        print(format_matrix_for_cpp("K2_far", K2_fallback))
        
        return
    
    # ========================================
    # Export Results
    # ========================================
    
    print("\n" + "=" * 70)
    print("C++ Code for Synthesized Controller Gains")
    print("=" * 70)
    
    print("\n// TS-PDC IBVS Controller Gains")
    print(f"// Synthesized for Z_min={Z_min}m, Z_max={Z_max}m")
    print(f"// LMI synthesis epsilon: {info['eps']}")
    print(f"// LMI_1  max eigenvalue: {np.max(info['LMI1_eigs']):.6e}")
    print(f"// LMI_2  max eigenvalue: {np.max(info['LMI2_eigs']):.6e}")
    print(f"// LMI_12 max eigenvalue: {np.max(info['LMI12_eigs']):.6e}")
    print()
    
    print(format_matrix_for_cpp("K1_close", K1))
    print()
    print(format_matrix_for_cpp("K2_far", K2))
    
    print("\n" + "=" * 70)
    print("Alternative: Flat Array Format")
    print("=" * 70)
    print()
    print(format_matrix_flat_for_cpp("K1_close_flat", K1))
    print()
    print(format_matrix_flat_for_cpp("K2_far_flat", K2))
    
    # ========================================
    # Comparison with Pseudoinverse
    # ========================================
    
    print("\n" + "=" * 70)
    print("Comparison with Pseudoinverse Gains")
    print("=" * 70)
    
    K1_pinv = np.linalg.pinv(B1)
    K2_pinv = np.linalg.pinv(B2)
    
    print(f"\nK1 (synthesized) vs K1 (pinv):")
    print(f"  Frobenius norm difference: {np.linalg.norm(K1 - K1_pinv, 'fro'):.6f}")
    print(f"  Max element difference: {np.max(np.abs(K1 - K1_pinv)):.6f}")
    
    print(f"\nK2 (synthesized) vs K2 (pinv):")
    print(f"  Frobenius norm difference: {np.linalg.norm(K2 - K2_pinv, 'fro'):.6f}")
    print(f"  Max element difference: {np.max(np.abs(K2 - K2_pinv)):.6f}")
    
    # ========================================
    # Save to file for easy loading
    # ========================================
    
    output_file = "/home/boucherikator/ur5e_cam/src/ur5e_ibvs/config/ts_pdc_gains.npz"
    np.savez(output_file, 
             K1=K1, K2=K2, 
             B1=B1, B2=B2,
             Z_min=Z_min, Z_max=Z_max,
             desired_points=desired_points,
             P=info['P'],
             LMI1_eigs=info['LMI1_eigs'],
             LMI2_eigs=info['LMI2_eigs'],
             LMI12_eigs=info['LMI12_eigs'])
    print(f"\nGains saved to: {output_file}")
    
    # ========================================
    # Generate C++ Integration Code
    # ========================================
    
    print("\n" + "=" * 70)
    print("C++ INTEGRATION CODE SNIPPET")
    print("=" * 70)
    
    cpp_code = generate_cpp_integration_code(K1, K2, Z_min, Z_max, info)
    print(cpp_code)


def generate_cpp_integration_code(K1: np.ndarray, K2: np.ndarray, 
                                   Z_min: float, Z_max: float,
                                   info: dict) -> str:
    """Generate complete C++ integration code snippet."""
    
    code = '''
// ============================================================
// TS-PDC IBVS Controller Integration Code
// Paste this into ur5e_ts_ibvs_node.cpp
// ============================================================

// Add to class member declarations:
private:
    // TS-PDC Controller Gains (synthesized via LMI)
    static constexpr int ERROR_DIM = 8;   // 4 points × 2 coords
    static constexpr int VEL_DIM = 6;     // 6 DOF velocity
    
'''
    
    # Add K1 matrix
    code += f"    // K1: Controller gain for close (Z ≈ Z_min = {Z_min}m)\n"
    code += "    const double K1_[VEL_DIM][ERROR_DIM] = {\n"
    for i in range(6):
        row = "        {" + ", ".join(f"{K1[i,j]:.10e}" for j in range(8)) + "}"
        if i < 5:
            row += ","
        code += row + "\n"
    code += "    };\n\n"
    
    # Add K2 matrix
    code += f"    // K2: Controller gain for far (Z ≈ Z_max = {Z_max}m)\n"
    code += "    const double K2_[VEL_DIM][ERROR_DIM] = {\n"
    for i in range(6):
        row = "        {" + ", ".join(f"{K2[i,j]:.10e}" for j in range(8)) + "}"
        if i < 5:
            row += ","
        code += row + "\n"
    code += "    };\n"
    
    code += '''

// ============================================================
// Replace the velocity computation in imageCallback() with this:
// ============================================================

void computeTsPdcVelocity(const std::vector<vpImagePoint>& current_points,
                          const std::vector<vpImagePoint>& desired_points,
                          double Z_measured,
                          vpColVector& v_out)
{
    // 1. Build error vector e (8×1)
    // e = [x1-x1*, y1-y1*, x2-x2*, y2-y2*, x3-x3*, y3-y3*, x4-x4*, y4-y4*]
    vpColVector e(ERROR_DIM);
    for (int i = 0; i < 4; i++) {
        // Convert to normalized coordinates
        double x_curr = (current_points[i].get_u() - cam_.get_u0()) / cam_.get_px();
        double y_curr = (current_points[i].get_v() - cam_.get_v0()) / cam_.get_py();
        double x_des = (desired_points[i].get_u() - cam_.get_u0()) / cam_.get_px();
        double y_des = (desired_points[i].get_v() - cam_.get_v0()) / cam_.get_py();
        
        e[2*i]     = x_curr - x_des;
        e[2*i + 1] = y_curr - y_des;
    }
    
    // 2. Compute membership functions
    double Z_used = std::clamp(Z_measured, Z_min_, Z_max_);
    double alpha = 1.0 / Z_used;  // Premise variable
    double alpha_min = 1.0 / Z_max_;
    double alpha_max = 1.0 / Z_min_;
    
    // Linear membership (sector nonlinearity)
    double h_close = (alpha - alpha_min) / (alpha_max - alpha_min);
    double h_far = 1.0 - h_close;
    h_close = std::clamp(h_close, 0.0, 1.0);
    h_far = std::clamp(h_far, 0.0, 1.0);
    
    // 3. Compute control velocities using TS-PDC gains
    // v_close = -lambda_close * K1 * e
    // v_far   = -lambda_far   * K2 * e
    vpColVector v_close(VEL_DIM, 0.0);
    vpColVector v_far(VEL_DIM, 0.0);
    
    for (int i = 0; i < VEL_DIM; i++) {
        for (int j = 0; j < ERROR_DIM; j++) {
            v_close[i] -= lambda_1_ * K1_[i][j] * e[j];
            v_far[i]   -= lambda_2_ * K2_[i][j] * e[j];
        }
    }
    
    // 4. Blend velocities
    v_out = h_close * v_close + h_far * v_far;
    
    // 5. Apply velocity saturation
    saturateVelocity(v_out);
    
    // Debug output
    ROS_INFO_THROTTLE(2.0, "[TS-PDC] Z=%.2f h_close=%.2f h_far=%.2f err=%.4f",
                      Z_used, h_close, h_far, e.frobeniusNorm());
}

// Helper: Matrix-vector multiplication K*e
vpColVector matVecMult(const double K[][ERROR_DIM], const vpColVector& e) {
    vpColVector result(VEL_DIM, 0.0);
    for (int i = 0; i < VEL_DIM; i++) {
        for (int j = 0; j < ERROR_DIM; j++) {
            result[i] += K[i][j] * e[j];
        }
    }
    return result;
}

// ============================================================
// Alternative: Use ViSP's vpMatrix for cleaner code
// ============================================================

void initTsPdcGains() {
    // Convert K1_, K2_ arrays to vpMatrix
    K1_matrix_.resize(VEL_DIM, ERROR_DIM);
    K2_matrix_.resize(VEL_DIM, ERROR_DIM);
    
    for (int i = 0; i < VEL_DIM; i++) {
        for (int j = 0; j < ERROR_DIM; j++) {
            K1_matrix_[i][j] = K1_[i][j];
            K2_matrix_[i][j] = K2_[i][j];
        }
    }
}

void computeTsPdcVelocityVisp(double Z_measured, vpColVector& v_out) {
    // Get error from ViSP task (at reference Z, lambda=0 for error-only)
    vpColVector e = task_.getError();
    
    // Membership functions (same as before)
    double Z_used = std::clamp(Z_measured, Z_min_, Z_max_);
    double h_close = (1.0/Z_used - 1.0/Z_max_) / (1.0/Z_min_ - 1.0/Z_max_);
    double h_far = 1.0 - h_close;
    
    // Compute velocities
    vpColVector v_close = -lambda_1_ * K1_matrix_ * e;
    vpColVector v_far   = -lambda_2_ * K2_matrix_ * e;
    
    // Blend
    v_out = h_close * v_close + h_far * v_far;
    
    saturateVelocity(v_out);
}

// ============================================================
// LMI Synthesis Info (for documentation)
// ============================================================
/*
'''
    
    code += f" * LMI synthesis epsilon: {info['eps']}\n"
    code += f" * LMI_1  max eigenvalue: {np.max(info['LMI1_eigs']):.6e} (should be < 0)\n"
    code += f" * LMI_2  max eigenvalue: {np.max(info['LMI2_eigs']):.6e} (should be < 0)\n"
    code += f" * LMI_12 max eigenvalue: {np.max(info['LMI12_eigs']):.6e} (should be < 0)\n"
    code += f" * Z_min = {Z_min}m, Z_max = {Z_max}m\n"
    code += " */\n"
    
    return code


if __name__ == "__main__":
    main()
