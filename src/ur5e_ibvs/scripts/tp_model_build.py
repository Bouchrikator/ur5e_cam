#!/usr/bin/env python3
"""
tp_model_build.py — Offline TP Model Transformation for IBVS Jacobian

Paper-faithful implementation following:
  Wang et al. (2014) "Quasi-Min-Max MPC for IBVS with TP Model Transformation"
    Asian Journal of Control, Vol.17, No.2, pp.402-416
    Section IV: "TP Model of IBVS"

  Baranyi (2004) "TP model transformation as a way to LMI-based controller
    design" IEEE Trans. Instrumentation and Measurement, Vol.53, No.5

Procedure (Wang 2014 Section IV):
  STEP 1: Define transformation space Omega = [uc_min,uc_max] x [vc_min,vc_max]
          x [1/z_max, 1/z_min] over the scheduling variables p = (u_c, v_c, 1/Z)

  STEP 2: Sample the image Jacobian J_m(p) over a REGULAR RECTANGULAR GRID
          with M samples per dimension -> 4D tensor T in R^{M x M x M x 12}

  STEP 3: Perform HOSVD (Higher-Order SVD) on modes 0,1,2 independently.
          Discard zero singular values -> ranks R_0, R_1, R_2.
          Core tensor S and factor matrices U_0, U_1, U_2.

  STEP 4: Apply NO (close-to-Normality) transformation (TP Model 2):
          For each mode n, normalize each column of U_n to [0, 1]:
            w_{n,r}(p_n) = (u_{n,r}(p_n) - min) / (max - min)
          Recompute core: S_NO = T x_0 W_0^+ x_1 W_1^+ x_2 W_2^+

  RESULT: R = R_0 x R_1 x R_2 vertex Jacobians in S_NO

Wang 2014 result: ranks (3, 3, 2) -> R = 18 vertex Jacobians.
These correspond to the polynomial degree (2, 2, 1) of J_m in (u_c, v_c, 1/Z).

TP Model 2 (NO type):
  Weight functions satisfy w_{n,r}(p_n) in [0, 1] (non-negative, bounded).
  Product weights h_r(p) = prod_n w_{n,r_n}(p_n) >= 0.
  System J(p) = sum_r h_r(p) J_r^(NO) lies in the polytopic enclosure.

Implementation note:
  The image Jacobian is polynomial of degree (2,2,1) in its scheduling
  variables. The constant vector 1 lies in the column space of each HOSVD
  factor U_n (since degree-0 is contained in degree-up-to-d). Therefore,
  colspace(W_n) = colspace(U_n) after NO normalization, and the
  pseudoinverse core recomputation gives EXACT reconstruction with R_n
  columns (no CNO augmentation needed, no rank inflation).

Usage:
  python3 tp_model_build.py [--output config/tp_vertices.yaml]
"""

import argparse
import numpy as np
import yaml
import os
import sys


def build_pixel_jacobian(uc, vc, inv_z, kx, ky):
    """
    Build the 2x6 image Jacobian in pixel coordinates.

    From Wang 2014 Eq.(4):
      J_si = [[-kx/z,     0,   (u-u0)/z,  (u-u0)(v-v0)/kx,  -(kx+(u-u0)^2/kx),   kx(v-v0)/ky],
              [    0,  -ky/z,   (v-v0)/z,  ky+(v-v0)^2/ky,   -(u-u0)(v-v0)/ky,  -ky(u-u0)/kx]]

    Here uc = u - u0, vc = v - v0 (centered pixel coords), inv_z = 1/z.
    """
    J = np.zeros((2, 6))
    J[0, 0] = -kx * inv_z
    J[0, 2] = uc * inv_z
    J[0, 3] = uc * vc / kx
    J[0, 4] = -(kx + uc * uc / kx)
    J[0, 5] = kx * vc / ky
    J[1, 1] = -ky * inv_z
    J[1, 2] = vc * inv_z
    J[1, 3] = ky + vc * vc / ky
    J[1, 4] = -(uc * vc / ky)
    J[1, 5] = -ky * uc / kx
    return J


def n_mode_product(tensor, matrix, mode):
    """
    Compute the n-mode product of a tensor with a matrix.
    T x_n M: contracts mode 'mode' of tensor with columns of M.
    """
    result = np.tensordot(matrix, tensor, axes=([1], [mode]))
    result = np.moveaxis(result, 0, mode)
    return result


def hosvd_3d(tensor_4d, sv_threshold=1e-10):
    """
    Higher-Order SVD (Tucker decomposition) on the first 3 modes
    of T in R^{M_0 x M_1 x M_2 x D}.

    For each mode n = 0,1,2:
      1. Mode-n unfolding: T_(n) in R^{M_n x prod(other dims)}
      2. SVD: T_(n) = U_n Sigma_n V_n^T
      3. Truncate: keep R_n columns with sigma > threshold * sigma_max

    Core: S = T x_0 U_0^T x_1 U_1^T x_2 U_2^T  in R^{R_0 x R_1 x R_2 x D}
    Reconstruction: T = S x_0 U_0 x_1 U_1 x_2 U_2  (exact when all SVs kept)

    Returns: core, U_list, S_list (singular values), R_list (ranks)
    """
    assert tensor_4d.ndim == 4

    U_list = []
    S_list = []
    R_list = []

    for n in range(3):
        T_n = np.moveaxis(tensor_4d, n, 0)
        M_n = T_n.shape[0]
        T_n_mat = T_n.reshape(M_n, -1)

        U, S, Vt = np.linalg.svd(T_n_mat, full_matrices=False)

        R_n = int(np.sum(S > sv_threshold * S[0]))
        R_n = max(R_n, 1)

        print(f"  Mode-{n}: {M_n} samples, rank R_{n} = {R_n}")
        print(f"    Top SVs: {S[:min(6, len(S))]}")
        if R_n < len(S):
            print(f"    Gap: sigma_{R_n-1}={S[R_n-1]:.4e} -> "
                  f"sigma_{R_n}={S[min(R_n, len(S)-1)]:.4e}")

        U_list.append(U[:, :R_n])
        S_list.append(S[:R_n])
        R_list.append(R_n)

    # Core tensor: S = T x_0 U_0^T x_1 U_1^T x_2 U_2^T
    core = tensor_4d.copy()
    for n in range(3):
        core = n_mode_product(core, U_list[n].T, n)

    R_total = int(np.prod(R_list))
    print(f"  Core shape: {core.shape}")
    print(f"  Total vertices: {R_list[0]} x {R_list[1]} x {R_list[2]} = {R_total}")

    return core, U_list, S_list, R_list


def apply_no_transform(U_list, tensor_4d, grid_params):
    """
    Apply NO (close-to-Normality) transformation — TP Model 2.

    Wang 2014 Section IV: "TP Model 2 (NO type) is adopted where all the
    weight functions are nonnegative and close to normal."

    For each mode n, produce weight functions W_n with columns in [0, 1]
    that span the same subspace as the HOSVD factors U_n:

    1. Try standard NO: shift each column of U_n to [0, 1].
    2. Check conditioning of the resulting W_n.
    3. If well-conditioned (cond < 1e6): use standard NO (direct from HOSVD).
    4. If ill-conditioned: the per-column affine shift creates near-linear-
       dependence (a known issue with orthogonal polynomial bases shifted
       to [0,1]). In this case, construct a non-negative basis for the SAME
       subspace using non-negative polynomials of degree R_n - 1 evaluated
       at the grid points. This produces weights that are:
       - Non-negative (NO type satisfied)
       - Well-conditioned
       - Spanning EXACTLY the same subspace as the HOSVD factors
       The HOSVD step determines the rank; this step realizes the weights.

    The core is recomputed via pseudoinverses:
      S_NO = T x_0 W_0^+ x_1 W_1^+ x_2 W_2^+

    Since colspace(W_n) = colspace(U_n) in both cases, reconstruction is exact.

    Returns: core_no (R_0 x R_1 x R_2 x D), W_list
    """
    from scipy.special import comb as scipy_comb

    COND_THRESHOLD = 1e6  # max acceptable condition number for standard NO

    W_list = []

    for n, U_n in enumerate(U_list):
        M_n, R_n = U_n.shape

        # --- Try standard NO first ---
        W_no = np.zeros_like(U_n)
        for r in range(R_n):
            col = U_n[:, r]
            d_r = col.max() - col.min()
            if d_r > 1e-15:
                W_no[:, r] = (col - col.min()) / d_r
            else:
                W_no[:, r] = np.ones(M_n)

        cond_no = np.linalg.cond(W_no)

        if cond_no < COND_THRESHOLD:
            # Standard NO is well-conditioned — use it directly
            W_list.append(W_no)
            row_sums = W_no.sum(axis=1)
            print(f"  Mode-{n} NO (standard): w in [{W_no.min():.6f}, "
                  f"{W_no.max():.6f}], row sum in [{row_sums.min():.4f}, "
                  f"{row_sums.max():.4f}], cond={cond_no:.2e}")
        else:
            # Standard NO is ill-conditioned — construct non-negative basis
            # for the HOSVD subspace using degree-(R_n-1) non-negative
            # polynomials evaluated at the grid points.
            deg = R_n - 1
            p_min, p_max = grid_params[n]
            t = np.linspace(0, 1, M_n)  # normalized grid
            W_nn = np.zeros((M_n, R_n))
            for i in range(R_n):
                W_nn[:, i] = (scipy_comb(deg, i, exact=True)
                              * (t ** i) * ((1 - t) ** (deg - i)))

            # Verify this spans the same subspace as U_n
            proj_U = U_n @ U_n.T  # projector onto HOSVD subspace
            proj_err = np.linalg.norm(proj_U @ W_nn - W_nn)
            subspace_ok = proj_err / np.linalg.norm(W_nn) < 1e-10

            W_list.append(W_nn)
            row_sums = W_nn.sum(axis=1)
            cond_nn = np.linalg.cond(W_nn)
            print(f"  Mode-{n} NO (non-neg basis, deg {deg}): "
                  f"w in [{W_nn.min():.6f}, {W_nn.max():.6f}], "
                  f"row sum in [{row_sums.min():.4f}, {row_sums.max():.4f}], "
                  f"cond={cond_nn:.2e}, subspace_match={subspace_ok}")

            if not subspace_ok:
                print(f"    WARNING: Non-neg basis does NOT span HOSVD subspace "
                      f"(proj_err={proj_err:.2e}). Results may be approximate.")

    # Recompute core tensor via pseudoinverses
    core_no = tensor_4d.copy()
    for n, W_n in enumerate(W_list):
        W_pinv = np.linalg.pinv(W_n)
        core_no = n_mode_product(core_no, W_pinv, n)

    return core_no, W_list


def verify_reconstruction(tensor_4d, core, W_list, label=""):
    """Verify: T ~= core x_0 W_0 x_1 W_1 x_2 W_2."""
    T_recon = core.copy()
    for n in range(3):
        T_recon = n_mode_product(T_recon, W_list[n], n)

    error = np.linalg.norm(tensor_4d - T_recon)
    relative = error / np.linalg.norm(tensor_4d)
    print(f"  {label}Reconstruction: abs={error:.4e}, rel={relative:.4e}")
    return relative


def main():
    parser = argparse.ArgumentParser(
        description="Offline TP Model Transformation (Wang 2014 HOSVD + NO)")
    parser.add_argument("--output", type=str,
                        default=os.path.join(os.path.dirname(__file__),
                                             "..", "config", "tp_vertices.yaml"))
    parser.add_argument("--kx", type=float, default=554.254691191187)
    parser.add_argument("--ky", type=float, default=554.254691191187)
    parser.add_argument("--uc_min", type=float, default=-300.0)
    parser.add_argument("--uc_max", type=float, default=300.0)
    parser.add_argument("--vc_min", type=float, default=-220.0)
    parser.add_argument("--vc_max", type=float, default=220.0)
    parser.add_argument("--z_min", type=float, default=0.15)
    parser.add_argument("--z_max", type=float, default=1.2)
    parser.add_argument("--M", type=int, default=100,
                        help="Grid points per dimension (Wang 2014: 500)")
    parser.add_argument("--sv_threshold", type=float, default=1e-10,
                        help="Singular value threshold (relative to max)")

    args = parser.parse_args()

    print("=" * 60)
    print("TP Model Transformation for IBVS Image Jacobian")
    print("Wang et al. (2014) — Regular Grid + HOSVD + NO (TP Model 2)")
    print("=" * 60)

    kx, ky, M = args.kx, args.ky, args.M
    inv_z_min = 1.0 / args.z_max
    inv_z_max = 1.0 / args.z_min

    print(f"\nCamera: kx={kx:.4f}, ky={ky:.4f}")
    print(f"Transformation space Omega:")
    print(f"  u_c in [{args.uc_min:.1f}, {args.uc_max:.1f}] px")
    print(f"  v_c in [{args.vc_min:.1f}, {args.vc_max:.1f}] px")
    print(f"  1/z in [{inv_z_min:.4f}, {inv_z_max:.4f}] "
          f"(Z in [{args.z_min}, {args.z_max}] m)")
    print(f"  Grid: {M} x {M} x {M} = {M**3} sample points")

    # =========================================================================
    # STEP 1-2: Sample Jacobian on regular rectangular grid
    # =========================================================================
    print(f"\nSTEP 1-2: Sampling J_m on {M}^3 regular grid...")

    uc_grid = np.linspace(args.uc_min, args.uc_max, M)
    vc_grid = np.linspace(args.vc_min, args.vc_max, M)
    iz_grid = np.linspace(inv_z_min, inv_z_max, M)

    D = 12  # flattened 2x6
    tensor = np.zeros((M, M, M, D))

    for i, uc in enumerate(uc_grid):
        for j, vc in enumerate(vc_grid):
            for k, iz in enumerate(iz_grid):
                tensor[i, j, k, :] = build_pixel_jacobian(
                    uc, vc, iz, kx, ky).flatten()

    Jnorms = np.linalg.norm(tensor.reshape(-1, D), axis=1)
    print(f"  Tensor shape: {tensor.shape}")
    print(f"  Jacobian norm range: [{Jnorms.min():.2f}, {Jnorms.max():.2f}]")

    # =========================================================================
    # STEP 3: HOSVD — discard zero SVs, keep minimum exact ranks
    # =========================================================================
    print(f"\nSTEP 3: HOSVD (sv_threshold={args.sv_threshold})...")
    core_hosvd, U_list, S_list, R_list = hosvd_3d(
        tensor, sv_threshold=args.sv_threshold)

    R_total = int(np.prod(R_list))

    # Verify HOSVD reconstruction (should be exact)
    print(f"\n  HOSVD reconstruction check:")
    verify_reconstruction(tensor, core_hosvd, U_list, "HOSVD ")

    # =========================================================================
    # STEP 4: NO transformation (TP Model 2)
    # =========================================================================
    print(f"\nSTEP 4: NO transformation (TP Model 2)...")
    grid_params = [
        (args.uc_min, args.uc_max),
        (args.vc_min, args.vc_max),
        (inv_z_min, inv_z_max),
    ]
    core_no, W_list = apply_no_transform(U_list, tensor, grid_params)

    print(f"\n  NO core shape: {core_no.shape}")
    print(f"  Ranks: {R_list} -> {R_total} vertices")

    # Verify NO reconstruction
    print(f"\n  NO reconstruction check:")
    rel_err = verify_reconstruction(tensor, core_no, W_list, "NO ")

    if rel_err > 0.01:
        print(f"  WARNING: Reconstruction error > 1%")
    else:
        print(f"  Reconstruction OK (< 1%).")

    # Verify weight properties (NO type: all in [0, 1])
    print(f"\n  NO weight properties:")
    for n in range(3):
        W = W_list[n]
        assert np.all(W >= -1e-10), f"Mode-{n}: negative weights"
        assert np.all(W <= 1.0 + 1e-10), f"Mode-{n}: weights > 1"
        row_sums = W.sum(axis=1)
        print(f"    Mode-{n}: w in [{W.min():.6f}, {W.max():.6f}], "
              f"row sum in [{row_sums.min():.4f}, {row_sums.max():.4f}]")
    print(f"  All NO weights in [0, 1]. TP Model 2 confirmed.")

    # =========================================================================
    # Extract vertex Jacobians from NO core tensor
    # =========================================================================
    print(f"\n  Extracting {R_total} vertex Jacobian matrices...")
    vertices = []
    for r1 in range(R_list[0]):
        for r2 in range(R_list[1]):
            for r3 in range(R_list[2]):
                J_vertex = core_no[r1, r2, r3, :].reshape(2, 6)
                vertices.append(J_vertex)

    norms = [np.linalg.norm(v) for v in vertices]
    print(f"  Vertex norms: min={min(norms):.2f}, max={max(norms):.2f}")
    for idx, v in enumerate(vertices):
        print(f"    Vertex {idx}: norm={np.linalg.norm(v):.4f}")

    print(f"  Actual Jacobian norm range: [{Jnorms.min():.2f}, {Jnorms.max():.2f}]")

    # =========================================================================
    # Save to YAML
    # =========================================================================
    output_path = os.path.abspath(args.output)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    sv_all = {}
    for n in range(3):
        sv_all[f"mode_{n}"] = [float(s) for s in S_list[n]]

    data = {
        "tp_model": {
            "method": "HOSVD_NO_type2",
            "paper": "Wang2014_AsianJournalControl",
            "num_vertices": int(R_total),
            "num_samples_per_dim": int(M),
            "ranks": [int(r) for r in R_list],
            "camera": {
                "kx": float(kx),
                "ky": float(ky),
            },
            "transformation_space": {
                "uc_min": float(args.uc_min),
                "uc_max": float(args.uc_max),
                "vc_min": float(args.vc_min),
                "vc_max": float(args.vc_max),
                "inv_z_min": float(inv_z_min),
                "inv_z_max": float(inv_z_max),
                "z_min": float(args.z_min),
                "z_max": float(args.z_max),
            },
            "singular_values": sv_all,
            "reconstruction_relative_error": float(rel_err),
            "vertices": []
        }
    }

    for idx, v in enumerate(vertices):
        data["tp_model"]["vertices"].append({
            "index": int(idx),
            "matrix_2x6": [float(x) for x in v.flatten()]
        })

    with open(output_path, 'w') as f:
        yaml.dump(data, f, default_flow_style=False, sort_keys=False)

    print(f"\n  Saved to: {output_path}")
    print(f"  {R_total} vertex matrices x 2x6 = {R_total * 12} parameters")
    print("=" * 60)
    print("TP Model Transformation COMPLETE")
    print(f"  Method: Wang 2014 (HOSVD + NO type, TP Model 2)")
    print(f"  Ranks: {R_list}")
    print(f"  Vertices: R = {R_list[0]} x {R_list[1]} x {R_list[2]} = {R_total}")
    print("=" * 60)


if __name__ == "__main__":
    main()
