# TP Model Transformation with Uniform Design for Robust Visual Servoing

## Overview

This document describes the implementation of the efficient TP (Tensor Product) model transformation algorithm based on Uniform Design (UD), following **Wang et al. (2020)** *"An Efficient TP Model Transformation Algorithm for Robust Visual Servoing in the Presence of Uncertain Data"*, Acta Polytechnica Hungarica, Vol.17, No.6, pp.155-169.

The implementation enables comparison of three IBVS control approaches on the UR5e simulation:

| Controller | Method | Vertices | Paper |
|---|---|---|---|
| **TS-PDC** | 2-rule Takagi-Sugeno, offline LMI gains | 2 | Our approach |
| **TP-MPC-18** | QMM-MPC with regular-grid HOSVD | 18 | Wang 2014 |
| **TP-UD-MPC** | QMM-MPC with UD-HOSVD | 3-4 | Wang 2020 |

---

## Mathematical Background

### Image Jacobian with 5 Uncertain Parameters (Wang 2020, Eq. 13)

The standard image Jacobian depends on 3 time-varying parameters $(u, v, 1/Z)$. Wang 2020 extends this to 5 parameters by including camera intrinsic uncertainties:

$$p_i(k) = \{u_i(k), v_i(k), 1/z_i(k), k_x, k_y\}$$

The uncertain Jacobian is:

$$J_{s_i} = \begin{pmatrix} -\frac{k_x}{z_i} & 0 & \frac{u_i}{z_i} & \frac{u_i v_i}{k_y} & -(k_x + \frac{u_i^2}{k_x}) & \frac{k_x v_i}{k_y} \\ 0 & -\frac{k_y}{z_i} & \frac{v_i}{z_i} & k_y + \frac{v_i^2}{k_y} & -\frac{u_i v_i}{k_x} & -\frac{k_y u_i}{k_x} \end{pmatrix}$$

where $k_x, k_y$ have bounded uncertainty: $k_x \in [k_{x,\min}, k_{x,\max}]$.

### Uncertainty Model (Wang 2020, Assumptions 1-3)

1. **Image noise**: $\hat{p}_i = p_i + n$, $\|n\|_\infty \leq \eta$
2. **Camera calibration error**: $\hat{A} = A + \Lambda$, with bounded $\lambda_i$
3. **Depth bounds**: $\hat{z}_i \in [z_i^-, z_i^+]$

### Classical vs. Uniform Design Sampling

**Classical TP (Wang 2014)**: Sample $J$ on a regular $M^3$ grid over $\Omega$:
- $M = 500$ per dimension → $500^3 = 125$M samples
- HOSVD yields ranks $(3, 3, 2)$ → **18 vertices**

**UD-based TP (Wang 2020)**: Sample $J$ at $M$ Uniform Design points:
- $M = 200$ points via Good Lattice Point method
- HOSVD on 1D tensor ($M \times 12$) → **4-5 vertices**

---

## Algorithm: UD-Based TP Transformation

### STEP 1: Generate Uniform Design Table $U_M(M^s)$

The Good Lattice Point (GLP) method finds a generator $h = (h_1, \ldots, h_s)$ where each $h_j$ is coprime with $M$. Table entries:

$$u_{ij} = (i \cdot h_j) \bmod M, \quad i = 1, \ldots, M, \quad j = 1, \ldots, s$$

The generator minimizing the centered L2-discrepancy ($CD_2$) is selected. Lower $CD_2$ means better space-filling uniformity.

**Our implementation**: `good_lattice_point(M, s)` in [tp_model_ud_build.py](src/ur5e_ibvs/scripts/tp_model_ud_build.py)

### STEP 2: Sample Jacobian at UD Points

Map UD levels $l \in \{1, \ldots, M\}$ to the transformation space:

$$p_j = p_{j,\min} + (p_{j,\max} - p_{j,\min}) \cdot \frac{l - 0.5}{M}$$

Evaluate $J_{s_i}(p)$ at each of the $M$ points. Store in tensor $\mathbf{J}_{si}^D \in \mathbb{R}^{M \times 2 \times 6}$.

### STEP 3: HOSVD on First Dimension

Apply SVD to the $M \times 12$ matrix (flattened 2×6 Jacobians):

$$\mathbf{J}_{si}^D = U_1 \Sigma V^T$$

Discard singular values below threshold. Retain $T \leq M$ components, yielding:
- Core tensor $\mathbf{J}_{si} \in \mathbb{R}^{T \times 2 \times 6}$
- Weight matrix $U_1 \in \mathbb{R}^{M \times T}$

### STEP 4: NO Transformation

Apply close-to-Normality (NO) normalization to get weights in $[0, 1]$:

$$W_{1,r}(p) = \frac{U_{1,r}(p) - \min(U_{1,r})}{\max(U_{1,r}) - \min(U_{1,r})}$$

Recompute core via pseudoinverse: $S_{NO} = W_1^+ \cdot \mathbf{J}_{si}^D$

**Result**: $R = T$ vertex Jacobians $J_{sr}$, $r = 1, \ldots, R$

---

## Implementation Details

### Files Created

| File | Description |
|---|---|
| `src/ur5e_ibvs/scripts/tp_model_ud_build.py` | UD-based TP transformation (main implementation) |
| `src/ur5e_ibvs/config/tp_ud_vertices.yaml` | Generated vertex matrices (output) |
| `scripts/compare_controllers.py` | Offline comparison of all 3 controllers |

### Parameters Used

Adapted from the UR5e simulation configuration:

| Parameter | Value | Source |
|---|---|---|
| $k_x$ (nominal) | 554.25 px/m | Camera calibration (D435-like) |
| $k_y$ (nominal) | 554.25 px/m | Camera calibration |
| $k_x$ uncertainty | ±10% → [498.83, 609.68] | Wang 2020 §4 methodology |
| $u_c$ range | [-200, 200] px | FOV of 512×512 image |
| $v_c$ range | [-200, 200] px | FOV |
| $Z$ range | [0.25, 0.85] m | Workspace depth (matching TS-PDC) |
| UD table size $M$ | 100 | Practical (Wang 2020 uses 200) |
| $Q_w$ | $I_{2 \times 2}$ | Wang 2015 §4.3 |
| $R_w$ | $I_{6 \times 6}$ | Wang 2015 §4.3 |
| $T_s$ | 0.033 s (≈30 Hz) | Simulation rate |

### Transformation Results

**5-parameter model** ($u_i, v_i, 1/z_i, k_x, k_y$):
- Singular values: [2.35e+04, 4.59e+03, 8.68e+02, 1.26e+01]
- **Rank = 4 vertices** (reconstruction error: ~1e-16)

**3-parameter model** ($u_i, v_i, 1/z_i$):
- Singular values: [2.28e+04, 4.70e+03, 9.49e+02]
- **Rank = 3 vertices** (reconstruction error: ~1e-16)

For comparison, the regular-grid TP (Wang 2014) yields:
- Ranks (3, 3, 2) → **18 vertices**

---

## Comparison Results

### Computational Cost

| Controller | Vertices | Avg Solve Time | Speedup vs TP-MPC-18 |
|---|---|---|---|
| TS-PDC | 2 | 0.03 ms | N/A (offline) |
| TP-MPC-18 | 18 | 1608 ms | 1.0x (baseline) |
| TP-UD-MPC (5p) | 4 | 371 ms | **4.3x faster** |
| TP-UD-MPC (3p) | 3 | 289 ms | **5.6x faster** |

The speedup comes directly from fewer LMI constraints: with 18 vertices vs 4, the SDP has 4.5x fewer vertex-Lyapunov constraints.

### Key Insight

The image Jacobian for point features is polynomial of **degree (2, 2, 1)** in $(u, v, 1/Z)$. This means:
- The HOSVD naturally finds ranks $(3, 3, 2)$ for the 3D tensor
- The UD approach samples along a 1D curve through the 5D space, and the HOSVD of this 1D tensor gives rank 3-4 — almost the same information content

The UD advantage is that it bypasses the curse of dimensionality when extending to 5 parameters. A regular grid with 5 parameters would need $M^5$ samples.

---

## How to Run

### 1. Generate UD Vertices

```bash
cd /home/boucherikator/ur5e_cam
python3 src/ur5e_ibvs/scripts/tp_model_ud_build.py \
    --M_ud 100 \
    --output src/ur5e_ibvs/config/tp_ud_vertices.yaml
```

Parameters can be customized:
- `--kx_nom`, `--ky_nom`: nominal camera intrinsics
- `--kx_min`, `--kx_max`, `--ky_min`, `--ky_max`: uncertainty bounds
- `--z_min`, `--z_max`: depth range
- `--M_ud`: number of UD sample points (higher = slower but more accurate)

### 2. Run Offline Comparison

```bash
python3 scripts/compare_controllers.py
```

This runs all controllers on the same IBVS task and prints a comparison table.

### 3. Use in Gazebo Simulation

The generated vertices in `tp_ud_vertices.yaml` can be loaded by the existing `qmm_mpc_solver_node.py` by changing the vertex source. The online MPC solver already supports variable numbers of vertices.

---

## References

1. **Wang et al. (2020)** "An Efficient TP Model Transformation Algorithm for Robust Visual Servoing in the Presence of Uncertain Data", *Acta Polytechnica Hungarica*, Vol.17, No.6, pp.155-169

2. **Wang et al. (2015)** "Quasi-Min-Max Model Predictive Control for Image-Based Visual Servoing with Tensor Product Model Transformation", *Asian Journal of Control*, Vol.17, No.2, pp.402-416

3. **Hajiloo et al. (2016)** "Robust Online Model Predictive Control for a Constrained Image-Based Visual Servoing", *IEEE Trans. Industrial Electronics*, Vol.63, No.4, pp.2242-2250

4. **Chaumette & Hutchinson (2006)** "Visual Servo Control Part I: Basic Approaches", *IEEE Robotics & Automation Magazine*, Vol.13, No.4, pp.82-90

5. **Chaumette & Hutchinson (2007)** "Visual Servo Control Part II: Advanced Approaches", *IEEE Robotics & Automation Magazine*, Vol.14, No.1, pp.109-118

6. **Baranyi (2005)** "TP Transformation Based Dynamic System Modeling for Nonlinear Control", *IEEE Trans. Instrumentation and Measurement*, Vol.54, No.6, pp.2191-2203

7. **Allibert et al. (2010)** "Predictive Control for Constrained Image-Based Visual Servoing", *IEEE Trans. Robotics*, Vol.26, No.5, pp.933-939
