#!/usr/bin/env python3
"""
Solve TS-IBVS LMI Feasibility Problem

Based on Takagi-Sugeno sector nonlinearity approach with PDC control.

LMI Conditions (from PDF):
  Pour i=1:   -M1^T B1^T - B1 M1 < 0
  Pour i=2:   -M2^T B2^T - B2 M2 < 0
  Pour (1,2): -M2^T B1^T - M1^T B2^T - B1 M2 - B2 M1 < 0

Where:
  B_i = Le_i   (interaction matrix, 8×6)
  M_i = F_i    (pseudo-inverse Le+, 6×8)
  X = P^{-1} = I (identity 8×8)

Dimensions:
  B_i: 8×6
  M_i: 6×8
  B_i @ M_i: 8×8
  M_i^T @ B_i^T: 8×8
  LMI: 8×8
"""

import numpy as np

# ============================================================
# F matrices from ViSP (Le+ pseudo-inverse at each vertex)
# Z_max = 1.0m, Z_min = 0.5m (ratio = 2 for LMI stability)
# ============================================================

# F_far = Le+ at Z_max = 1.0m (6×8 matrix) = M1
# Values from ViSP with x*=y*=±0.0625 (4 corners of 0.125m square in normalized coords)
F_far = np.array([
    [-0.2500, +64.2500, -0.2500, -64.2500, -0.2500, +64.2500, -0.2500, -64.2500],  # vx
    [+64.2500, -0.2500, -64.2500, -0.2500, +64.2500, -0.2500, -64.2500, -0.2500],  # vy
    [-2.0000, -2.0000, +2.0000, -2.0000, +2.0000, +2.0000, -2.0000, +2.0000],      # vz (scales as 1/Z)
    [+64.0000, +0.0000, -64.0000, +0.0000, +64.0000, -0.0000, -64.0000, -0.0000],  # wx
    [+0.0000, -64.0000, -0.0000, +64.0000, +0.0000, -64.0000, -0.0000, +64.0000],  # wy
    [-2.0000, +2.0000, -2.0000, -2.0000, +2.0000, -2.0000, +2.0000, +2.0000]       # wz
])

# F_close = Le+ at Z_min = 0.5m (6×8 matrix) = M2
# Translation terms (vx, vy, vz) scale as Z, rotation terms stay constant
# At Z=0.5: vx,vy scale by 0.5, vz scales by 0.5
F_close = np.array([
    [-0.1250, +32.1250, -0.1250, -32.1250, -0.1250, +32.1250, -0.1250, -32.1250],  # vx (×0.5)
    [+32.1250, -0.1250, -32.1250, -0.1250, +32.1250, -0.1250, -32.1250, -0.1250],  # vy (×0.5)
    [-1.0000, -1.0000, +1.0000, -1.0000, +1.0000, +1.0000, -1.0000, +1.0000],      # vz (×0.5)
    [+64.0000, +0.0000, -64.0000, -0.0000, +64.0000, +0.0000, -64.0000, -0.0000],  # wx (same)
    [+0.0000, -64.0000, -0.0000, +64.0000, -0.0000, -64.0000, -0.0000, +64.0000],  # wy (same)
    [-2.0000, +2.0000, -2.0000, -2.0000, +2.0000, -2.0000, +2.0000, +2.0000]       # wz (same)
])

# M_i = F_i (6×8)
M1 = F_far    # M1 = Le+_far
M2 = F_close  # M2 = Le+_close

# B_i = Le_i (8×6) - EXACT values from ViSP getInteractionMatrix()
# Le_far (B1) at Z_max = 1.0m
# Le = [[-1/Z, 0, x/Z, xy, -(1+x²), y], [0, -1/Z, y/Z, 1+y², -xy, -x]] for each point
B1 = np.array([
    [-1.0000,  0.0000, -0.0625,  0.0039, -1.0039, -0.0625],
    [ 0.0000, -1.0000, -0.0625,  1.0039, -0.0039,  0.0625],
    [-1.0000,  0.0000,  0.0625, -0.0039, -1.0039, -0.0625],
    [ 0.0000, -1.0000, -0.0625,  1.0039,  0.0039, -0.0625],
    [-1.0000,  0.0000,  0.0625,  0.0039, -1.0039,  0.0625],
    [ 0.0000, -1.0000,  0.0625,  1.0039, -0.0039, -0.0625],
    [-1.0000,  0.0000, -0.0625, -0.0039, -1.0039,  0.0625],
    [ 0.0000, -1.0000,  0.0625,  1.0039,  0.0039,  0.0625]
])

# Le_close (B2) at Z_min = 0.5m (ratio = 2)
# First 3 columns scale as 1/Z: at Z=0.5, multiply by 2
B2 = np.array([
    [-2.0000,  0.0000, -0.1250,  0.0039, -1.0039, -0.0625],
    [ 0.0000, -2.0000, -0.1250,  1.0039, -0.0039,  0.0625],
    [-2.0000,  0.0000,  0.1250, -0.0039, -1.0039, -0.0625],
    [ 0.0000, -2.0000, -0.1250,  1.0039,  0.0039, -0.0625],
    [-2.0000,  0.0000,  0.1250,  0.0039, -1.0039,  0.0625],
    [ 0.0000, -2.0000,  0.1250,  1.0039, -0.0039, -0.0625],
    [-2.0000,  0.0000, -0.1250, -0.0039, -1.0039,  0.0625],
    [ 0.0000, -2.0000,  0.1250,  1.0039,  0.0039,  0.0625]
])

print("=" * 70)
print("TS-IBVS LMI Verification")
print("=" * 70)
print(f"\nMatrix dimensions:")
print(f"  M1 = F_far  (Le+_far):  {M1.shape}")
print(f"  M2 = F_close (Le+_close): {M2.shape}")
print(f"  B1 = Le_far:  {B1.shape}")
print(f"  B2 = Le_close: {B2.shape}")


def check_lmi(name, matrix):
    """Check if LMI < 0 (negative definite)."""
    eigvals = np.linalg.eigvalsh(matrix)
    max_eig = np.max(eigvals)
    min_eig = np.min(eigvals)
    
    # Check for negative semi-definite (≤ 0) vs negative definite (< 0)
    is_neg_semidef = max_eig <= 1e-10
    is_neg_def = max_eig < -1e-10
    
    status = "< 0 ✓" if is_neg_def else ("≤ 0 ~" if is_neg_semidef else "> 0 ✗")
    print(f"  {name}:")
    print(f"    eigenvalues: min={min_eig:.6f}, max={max_eig:.6f}")
    print(f"    status: {status}")
    return is_neg_def, is_neg_semidef, eigvals


def main():
    print("\n" + "=" * 70)
    print("Computing LMIs with X = I, M_i = F_i, B_i = Le_i")
    print("=" * 70)
    
    # Compute LMIs
    # LMI_1: -M1^T @ B1^T - B1 @ M1
    LMI_1 = -M1.T @ B1.T - B1 @ M1
    
    # LMI_2: -M2^T @ B2^T - B2 @ M2
    LMI_2 = -M2.T @ B2.T - B2 @ M2
    
    # LMI_12: -M2^T @ B1^T - M1^T @ B2^T - B1 @ M2 - B2 @ M1
    LMI_12 = -M2.T @ B1.T - M1.T @ B2.T - B1 @ M2 - B2 @ M1
    
    print(f"\nLMI dimensions:")
    print(f"  LMI_1:  {LMI_1.shape}")
    print(f"  LMI_2:  {LMI_2.shape}")
    print(f"  LMI_12: {LMI_12.shape}")
    
    print("\n" + "-" * 70)
    print("LMI Verification:")
    print("-" * 70)
    
    ok1, semi1, eig1 = check_lmi("LMI_1  (-M1^T B1^T - B1 M1)", LMI_1)
    ok2, semi2, eig2 = check_lmi("LMI_2  (-M2^T B2^T - B2 M2)", LMI_2)
    ok12, semi12, eig12 = check_lmi("LMI_12 (cross term)", LMI_12)
    
    # Note: LMI_i = -M_i^T @ B_i^T - B_i @ M_i = -(Le @ Le+)^T - (Le @ Le+) = -2 * Projector
    # The projector Le @ Le+ has eigenvalues 0 (null space) and 1 (range space)
    # So -2 * Projector has eigenvalues 0 and -2
    
    print("\n" + "=" * 70)
    print("Analysis:")
    print("=" * 70)
    
    print("\nLMI_i = -M_i^T B_i^T - B_i M_i = -2 * (Le_i @ Le_i+)")
    print("      = -2 * Projector")
    print("\nProjector eigenvalues: 0 (null space, dim=2) and 1 (range, dim=6)")
    print("=> LMI eigenvalues: 0 (dim=2) and -2 (dim=6)")
    
    print("\n" + "-" * 70)
    
    if semi1 and semi2 and semi12:
        print("✓ All LMIs are NEGATIVE SEMI-DEFINITE (≤ 0)")
        print("\nThe system is MARGINALLY STABLE.")
        print("  - 6 eigenvalues at -2 (stable modes)")
        print("  - 2 eigenvalues at 0 (null space - uncontrollable)")
    else:
        print("✗ Some LMI conditions are NOT satisfied")
    
    # Show the projector structure
    print("\n" + "=" * 70)
    print("Projector Analysis (Le @ Le+):")
    print("=" * 70)
    
    P1 = B1 @ M1  # Le_far @ Le+_far
    P2 = B2 @ M2  # Le_close @ Le+_close
    
    print(f"\nP1 = Le_far @ Le+_far:")
    print(f"  eigenvalues: {np.sort(np.linalg.eigvalsh(P1))}")
    print(f"  trace (= rank): {np.trace(P1):.1f}")
    
    print(f"\nP2 = Le_close @ Le+_close:")
    print(f"  eigenvalues: {np.sort(np.linalg.eigvalsh(P2))}")
    print(f"  trace (= rank): {np.trace(P2):.1f}")
    
    # ================================================================
    # DETAILED CALCULATION STEPS FOR LMI_12
    # ================================================================
    print("\n" + "=" * 70)
    print("DETAILED CALCULATION STEPS FOR LMI_12")
    print("=" * 70)
    
    print("\nLMI_12 = -M2^T @ B1^T - M1^T @ B2^T - B1 @ M2 - B2 @ M1")
    print("\nBreaking down into 4 terms:")
    
    # Term 1: -M2^T @ B1^T
    term1 = -M2.T @ B1.T
    print(f"\n1) -M2^T @ B1^T:")
    print(f"   M2^T: {M2.T.shape} (Le+_close transposed)")
    print(f"   B1^T: {B1.T.shape} (Le_far transposed)")
    print(f"   Result: {term1.shape}")
    print(f"   = -(Le+_close)^T @ (Le_far)^T")
    print(f"   = -(Le_far @ Le+_close)^T")
    
    # Term 2: -M1^T @ B2^T  
    term2 = -M1.T @ B2.T
    print(f"\n2) -M1^T @ B2^T:")
    print(f"   M1^T: {M1.T.shape} (Le+_far transposed)")
    print(f"   B2^T: {B2.T.shape} (Le_close transposed)")
    print(f"   Result: {term2.shape}")
    print(f"   = -(Le+_far)^T @ (Le_close)^T")
    print(f"   = -(Le_close @ Le+_far)^T")
    
    # Term 3: -B1 @ M2
    term3 = -B1 @ M2
    print(f"\n3) -B1 @ M2:")
    print(f"   B1: {B1.shape} (Le_far)")
    print(f"   M2: {M2.shape} (Le+_close)")
    print(f"   Result: {term3.shape}")
    print(f"   = -Le_far @ Le+_close")
    
    # Term 4: -B2 @ M1
    term4 = -B2 @ M1
    print(f"\n4) -B2 @ M1:")
    print(f"   B2: {B2.shape} (Le_close)")
    print(f"   M1: {M1.shape} (Le+_far)")
    print(f"   Result: {term4.shape}")
    print(f"   = -Le_close @ Le+_far")
    
    print("\n" + "-" * 70)
    print("CROSS PRODUCTS (the problem!):")
    print("-" * 70)
    
    # Cross products
    cross1 = B1 @ M2  # Le_far @ Le+_close
    cross2 = B2 @ M1  # Le_close @ Le+_far
    
    print(f"\nCross1 = Le_far @ Le+_close (8×8):")
    eig_cross1 = np.linalg.eigvals(cross1)
    print(f"  eigenvalues (real): {np.sort(eig_cross1.real)}")
    print(f"  eigenvalues (imag): {np.sort(eig_cross1.imag)}")
    print(f"  trace: {np.trace(cross1):.4f}")
    
    print(f"\nCross2 = Le_close @ Le+_far (8×8):")
    eig_cross2 = np.linalg.eigvals(cross2)
    print(f"  eigenvalues (real): {np.sort(eig_cross2.real)}")
    print(f"  eigenvalues (imag): {np.sort(eig_cross2.imag)}")
    print(f"  trace: {np.trace(cross2):.4f}")
    
    print("\n" + "-" * 70)
    print("WHY LMI_12 FAILS:")
    print("-" * 70)
    
    print("\nFor LMI_1 and LMI_2, we have:")
    print("  LMI_i = -2 * (Le_i @ Le_i+) = -2 * Projector_i")
    print("  Projector eigenvalues: 0 (null space) and 1 (range)")
    print("  => LMI eigenvalues: 0 and -2 (≤ 0) ✓")
    
    print("\nFor LMI_12, we have CROSS products:")
    print("  LMI_12 = -(Le_far @ Le+_close)^T - (Le_close @ Le+_far)^T")
    print("         - (Le_far @ Le+_close) - (Le_close @ Le+_far)")
    
    print("\n  Le_far @ Le+_close ≠ Projector!")
    print("  Because Le_far and Le+_close use DIFFERENT Z values:")
    print(f"    - Le_far uses Z_max = 1.0m")
    print(f"    - Le+_close uses Z_min = 0.2m")
    
    print("\n  The vx, vy, vz rows scale as 1/Z:")
    print(f"    - F_far[vz,:]:   {F_far[2,:]}")
    print(f"    - F_close[vz,:]: {F_close[2,:]}")
    print(f"    - Ratio: {F_far[2,0]/F_close[2,0]:.1f} (= Z_max/Z_min = {1.0/0.2:.1f})")
    
    # Simplify: show that cross terms are NOT symmetric
    print("\n" + "-" * 70)
    print("THE MATHEMATICAL ISSUE:")
    print("-" * 70)
    
    print("\nLMI_12 = -(Cross1^T + Cross2^T + Cross1 + Cross2)")
    print("       = -(Cross1 + Cross1^T) - (Cross2 + Cross2^T)")
    
    sym_cross1 = cross1 + cross1.T
    sym_cross2 = cross2 + cross2.T
    
    print(f"\nCross1 + Cross1^T eigenvalues: {np.sort(np.linalg.eigvalsh(sym_cross1))}")
    print(f"Cross2 + Cross2^T eigenvalues: {np.sort(np.linalg.eigvalsh(sym_cross2))}")
    
    print("\nFor LMI_12 < 0, we need:")
    print("  (Cross1 + Cross1^T) + (Cross2 + Cross2^T) > 0  (positive definite)")
    
    sum_sym = sym_cross1 + sym_cross2
    print(f"\nSum eigenvalues: {np.sort(np.linalg.eigvalsh(sum_sym))}")
    print(f"Min eigenvalue: {np.min(np.linalg.eigvalsh(sum_sym)):.4f}")
    
    if np.min(np.linalg.eigvalsh(sum_sym)) < 0:
        print("\n=> Sum has NEGATIVE eigenvalues, so LMI_12 has POSITIVE eigenvalues!")
        print("=> LMI_12 FAILS because Le_far and Le_close are incompatible")


if __name__ == "__main__":
    main()
    
