# TS-PDC IBVS with LMI-Designed Gains: Rigorous Derivation

## 1. Problem Statement

We have a 4-point Image-Based Visual Servoing (IBVS) system with 8 scalar features (k=8).
The goal is to design a Takagi-Sugeno (TS) Parallel Distributed Compensation (PDC) controller 
with stability guaranteed by Linear Matrix Inequalities (LMIs).

---

## 2. IBVS Dynamics (Chaumette 2006)

### 2.1 Single Point Interaction Matrix

For a point feature at normalized coordinates $(x, y)$ with depth $Z$:

$$
L(x,y,Z) = \begin{bmatrix}
-\frac{1}{Z} & 0 & \frac{x}{Z} & xy & -(1+x^2) & y \\
0 & -\frac{1}{Z} & \frac{y}{Z} & 1+y^2 & -xy & -x
\end{bmatrix} \in \mathbb{R}^{2 \times 6}
$$

### 2.2 Stacked Interaction Matrix for 4 Points

For 4 points, stack the individual matrices:

$$
L_e(Z) = \begin{bmatrix} L(x_1,y_1,Z) \\ L(x_2,y_2,Z) \\ L(x_3,y_3,Z) \\ L(x_4,y_4,Z) \end{bmatrix} \in \mathbb{R}^{8 \times 6}
$$

### 2.3 Error Dynamics

The feature error is $e = s - s^* \in \mathbb{R}^8$, and its dynamics:

$$
\dot{e} = L_e(Z) \cdot v_c
$$

where $v_c \in \mathbb{R}^6$ is the camera velocity screw (control input).

---

## 3. Why LMI Design on $e \in \mathbb{R}^8$ Fails

### 3.1 The Structural Issue

The open-loop system has $A = 0$ (no drift) and $B(Z) = L_e(Z) \in \mathbb{R}^{8 \times 6}$.

**Key observation:** $\text{rank}(B(Z)) \leq 6 < 8$

This means:
- The image of $B(Z)$ spans at most 6 dimensions in $\mathbb{R}^8$
- At least 2 directions in $\mathbb{R}^8$ are **uncontrollable** (null space of $B^T$)
- These are the "kernel modes" — directions in which no control input $v_c$ can affect $\dot{e}$

### 3.2 Lyapunov LMI Failure

For stability via quadratic Lyapunov function $V = e^T P e$ with $P \succ 0$:

$$
\dot{V} = \dot{e}^T P e + e^T P \dot{e} = e^T (L_e^T P + P L_e) u < 0
$$

This requires finding $P \succ 0$ and feedback gain $F$ such that the closed-loop matrix 
$A_{cl} = -B F$ satisfies:

$$
\text{sym}(P A_{cl}) = P A_{cl} + A_{cl}^T P \prec 0
$$

**Problem:** Since $A_{cl} = -L_e F$ has rank at most 6, it has at least 2 zero eigenvalues.
Therefore, $\text{sym}(P A_{cl})$ cannot be strictly negative definite — it will have at least 
2 zero eigenvalues corresponding to the kernel modes.

**Conclusion:** Standard Lyapunov LMIs are **infeasible** on the full 8D error space.

---

## 4. Chaumette's "New Error" for k > 6 Features

### 4.1 The Reduction Approach

Chaumette (2006, Section III-C) proposes a **reduced error** for systems with $k > 6$ features:

$$
\bar{e} = \hat{L}_e^+ e \in \mathbb{R}^6
$$

where:
- $\hat{L}_e = L_e(s^*, Z_0) \in \mathbb{R}^{8 \times 6}$ is the interaction matrix at **desired features** $s^*$ and **nominal depth** $Z_0$
- $\hat{L}_e^+ = (\hat{L}_e^T \hat{L}_e)^{-1} \hat{L}_e^T \in \mathbb{R}^{6 \times 8}$ is the Moore-Penrose pseudo-inverse

### 4.2 Reduced State Dynamics

Define $x = \bar{e} = \hat{L}_e^+ e \in \mathbb{R}^6$. The dynamics become:

$$
\dot{x} = \hat{L}_e^+ \dot{e} = \hat{L}_e^+ L_e(Z) v_c
$$

Let $B(Z) = \hat{L}_e^+ L_e(Z) \in \mathbb{R}^{6 \times 6}$.

**Key property:** $B(Z)$ is now a **square matrix** in $\mathbb{R}^{6 \times 6}$.

Near the desired pose:
- $L_e(Z) \approx \hat{L}_e$ 
- $B(Z) \approx \hat{L}_e^+ \hat{L}_e = I_6$

This means the system is locally **fully controllable** and the Lyapunov LMIs become feasible!

### 4.3 Physical Interpretation

The reduced error $x = \hat{L}_e^+ e$ can be interpreted as the **task-space velocity command** 
that would bring the current features to the desired features if the interaction matrix 
were exactly $\hat{L}_e$. It represents the 6 DoF camera motion needed.

---

## 5. TS Modeling on Depth

### 5.1 Premise Variable

The nonlinearity is parameterized by depth $Z \in [Z_{min}, Z_{max}]$.

Define premise variable: $\alpha = 1/Z \in [\alpha_{min}, \alpha_{max}]$ where:
- $\alpha_{min} = 1/Z_{max}$ (far vertex)
- $\alpha_{max} = 1/Z_{min}$ (close vertex)

With $Z_{min} = 0.2$ m and $Z_{max} = 1.0$ m: $\alpha \in [1, 5]$.

### 5.2 Membership Functions (Sector Nonlinearity)

Linear memberships ensuring convex hull property:

$$
h_{far}(\alpha) = \frac{\alpha_{max} - \alpha}{\alpha_{max} - \alpha_{min}} = \frac{5 - \alpha}{4}
$$

$$
h_{close}(\alpha) = \frac{\alpha - \alpha_{min}}{\alpha_{max} - \alpha_{min}} = \frac{\alpha - 1}{4}
$$

Properties:
- $h_{far} + h_{close} = 1$
- $h_{far}, h_{close} \in [0, 1]$
- $h_{far} = 1$ when $Z = Z_{max}$ (far)
- $h_{close} = 1$ when $Z = Z_{min}$ (close)

### 5.3 Vertex Systems

Evaluate the projected input matrix at the two depth vertices:

$$
B_1 = \hat{L}_e^+ L_e(s^*, Z_{max}) \in \mathbb{R}^{6 \times 6} \quad \text{(far vertex)}
$$

$$
B_2 = \hat{L}_e^+ L_e(s^*, Z_{min}) \in \mathbb{R}^{6 \times 6} \quad \text{(close vertex)}
$$

**Note:** We evaluate $L_e$ at **desired features** $s^*$ (not current features) to get 
constant vertex matrices. This is valid near the equilibrium.

### 5.4 TS Model

The reduced system is represented as:

$$
\dot{x} = \left( h_{far} B_1 + h_{close} B_2 \right) u
$$

where $u = v_c \in \mathbb{R}^6$ is the control input.

---

## 6. TS-PDC Control Law

The Parallel Distributed Compensation (PDC) control law mirrors the TS model structure:

$$
u = -\left( h_{far} F_1 + h_{close} F_2 \right) x
$$

where $F_1, F_2 \in \mathbb{R}^{6 \times 6}$ are constant state-feedback gains to be designed.

---

## 7. Closed-Loop Analysis and the Three LMI Conditions

### 7.1 Closed-Loop Dynamics

Substituting PDC into the TS model:

$$
\dot{x} = \left( h_1 B_1 + h_2 B_2 \right) \left( -h_1 F_1 - h_2 F_2 \right) x
$$

where $h_1 = h_{far}$, $h_2 = h_{close}$.

Expanding:

$$
\dot{x} = -\sum_{i=1}^{2} \sum_{j=1}^{2} h_i h_j B_i F_j x = \sum_{i=1}^{2} \sum_{j=1}^{2} h_i h_j G_{ij} x
$$

where $G_{ij} = -B_i F_j$.

Explicitly for $r=2$ rules:

$$
\dot{x} = \left( h_1^2 G_{11} + h_1 h_2 G_{12} + h_2 h_1 G_{21} + h_2^2 G_{22} \right) x
$$

Since $h_1 h_2 = h_2 h_1$:

$$
\dot{x} = \left( h_1^2 G_{11} + h_2^2 G_{22} + h_1 h_2 (G_{12} + G_{21}) \right) x
$$

### 7.2 Lyapunov Analysis

Use a common quadratic Lyapunov function:

$$
V(x) = x^T P x, \quad P \succ 0
$$

Time derivative:

$$
\dot{V} = x^T \left( P \dot{x} + \dot{x}^T P \right) = x^T \left( P A_{cl} + A_{cl}^T P \right) x
$$

where $A_{cl} = h_1^2 G_{11} + h_2^2 G_{22} + h_1 h_2 (G_{12} + G_{21})$.

For $\dot{V} < 0$ for all nonzero $x$ and all valid $(h_1, h_2)$:

$$
h_1^2 \text{sym}(P G_{11}) + h_2^2 \text{sym}(P G_{22}) + h_1 h_2 \text{sym}(P (G_{12} + G_{21})) \prec 0
$$

where $\text{sym}(M) = M + M^T$.

### 7.3 The Three LMI Conditions

**Theorem (Standard TS-PDC Stability, r=2):**  
The closed-loop TS system is globally asymptotically stable if there exists $P \succ 0$ such that:

1. **Diagonal condition 1 (rule 1):**
$$
\text{sym}(P G_{11}) = P G_{11} + G_{11}^T P \prec 0
$$

2. **Diagonal condition 2 (rule 2):**
$$
\text{sym}(P G_{22}) = P G_{22} + G_{22}^T P \prec 0
$$

3. **Cross-term condition:**
$$
\text{sym}\left( P \frac{G_{12} + G_{21}}{2} \right) = P \frac{G_{12} + G_{21}}{2} + \frac{G_{12}^T + G_{21}^T}{2} P \prec 0
$$

**Why three conditions?**

Since $(h_1, h_2)$ satisfy $h_1 + h_2 = 1$, $h_1, h_2 \geq 0$, the "extreme" combinations are:
- Pure rule 1: $(h_1, h_2) = (1, 0) \Rightarrow$ need $\text{sym}(P G_{11}) \prec 0$
- Pure rule 2: $(h_1, h_2) = (0, 1) \Rightarrow$ need $\text{sym}(P G_{22}) \prec 0$
- Equal blend: $(h_1, h_2) = (0.5, 0.5) \Rightarrow$ involves all terms including cross-terms

The third condition ensures that the cross-terms don't destabilize the system for any 
convex combination. For $r=2$, the three conditions are necessary and sufficient.

---

## 8. Convex LMI Synthesis via Change of Variables

### 8.1 The Bilinearity Problem

The conditions involve products $P F_i$ which are bilinear in the unknowns $(P, F_1, F_2)$.

### 8.2 Standard Change of Variables

Define:
$$
X = P^{-1}, \quad M_i = F_i X = F_i P^{-1}
$$

Then:
$$
G_{ij} = -B_i F_j
$$

$$
\text{sym}(P G_{ij}) = P G_{ij} + G_{ij}^T P = -P B_i F_j - F_j^T B_i^T P
$$

Left-multiply by $X = P^{-1}$ and right-multiply by $X$:

$$
X \text{sym}(P G_{ij}) X = -X P B_i F_j X - X F_j^T B_i^T P X = -B_i F_j X - X F_j^T B_i^T
$$

Since $F_j X = M_j$:

$$
X \text{sym}(P G_{ij}) X = -B_i M_j - M_j^T B_i^T = -\text{sym}(B_i M_j)
$$

**Key insight:** By congruence, $\text{sym}(P G_{ij}) \prec 0$ is equivalent to $\text{sym}(B_i M_j) \succ 0$.

### 8.3 Final Convex LMIs

**LMI Synthesis Problem:**

Find $X \succ 0$ and $M_1, M_2 \in \mathbb{R}^{6 \times 6}$ such that:

1. **Condition 1:**
$$
\text{sym}(B_1 M_1) = B_1 M_1 + M_1^T B_1^T \succ 0
$$

2. **Condition 2:**
$$
\text{sym}(B_2 M_2) = B_2 M_2 + M_2^T B_2^T \succ 0
$$

3. **Cross-term condition:**
$$
\text{sym}\left( \frac{B_1 M_2 + B_2 M_1}{2} \right) = \frac{B_1 M_2 + B_2 M_1 + M_2^T B_1^T + M_1^T B_2^T}{2} \succ 0
$$

**Recovery:**
$$
F_i = M_i X^{-1}, \quad P = X^{-1}
$$

### 8.4 Implementation Notes

- The LMIs are **linear** in $(X, M_1, M_2)$
- Standard SDP solvers (MOSEK, SCS, CVXOPT) can solve this efficiently
- Adding a small margin $\epsilon I$ (e.g., $\succ \epsilon I$ with $\epsilon = 10^{-6}$) improves numerical conditioning

---

## 9. Locality Caveat

**Important:** The guarantee is **local** because:

1. The reduced error $x = \hat{L}_e^+ e$ assumes $\hat{L}_e$ is constant (computed at $s^*$, $Z_0$)
2. Near equilibrium: $L_e(s, Z) \approx L_e(s^*, Z)$, so $B(Z) = \hat{L}_e^+ L_e(Z)$ is well-defined
3. Far from equilibrium: the relationship $\dot{x} = B(Z) u$ is only approximate

**In practice:** The exponential stability from LMIs provides robustness, and the domain of 
attraction is typically large enough for practical visual servoing tasks.

---

## 10. Summary

| Aspect | Raw Error (Fails) | Reduced Error (Works) |
|--------|-------------------|----------------------|
| State dimension | $e \in \mathbb{R}^8$ | $x = \hat{L}_e^+ e \in \mathbb{R}^6$ |
| Input matrix | $L_e(Z) \in \mathbb{R}^{8 \times 6}$ | $B(Z) = \hat{L}_e^+ L_e(Z) \in \mathbb{R}^{6 \times 6}$ |
| Rank | $\leq 6$ (deficient) | Full rank 6 (square) |
| LMI feasibility | **Infeasible** | **Feasible** |
| Stability guarantee | None | Quadratic Lyapunov via LMIs |

---

## References

1. F. Chaumette, S. Hutchinson, "Visual Servo Control Part I: Basic Approaches," IEEE Robotics & Automation Magazine, 2006.
2. K. Tanaka, H.O. Wang, "Fuzzy Control Systems Design and Analysis: A Linear Matrix Inequality Approach," Wiley, 2001.
3. M. Bueno-López et al., "Fuzzy vs Non-fuzzy in 2D Visual Servoing," IEEE Latin America Transactions, 2012.
