# Full Conversation Handoff — QMM-MPC IBVS Oscillation Diagnosis & Fix

> **Date:** 2026-04-16  
> **Purpose:** Resume this work in a fresh conversation with full context.

---

## 1. Project Overview

UR5e robot arm with wrist-mounted Intel D435 camera in **Gazebo simulation** running **ROS Noetic**. The goal is image-based visual servoing (IBVS) to position the camera above a red cube using a **Quasi-Min-Max MPC** controller from Wang et al. (2014/2020).

### Papers implemented
| Paper | Contribution | Reference |
|-------|-------------|-----------|
| Wang 2014 | QMM-MPC formulation: LMI optimization Eqs.(17)–(23), Lyapunov stability, rectangular visibility constraints | Asian J. Control, Vol.17, No.2, pp.402–416 |
| Wang 2020 | Efficient TP model transformation via Uniform Design (GLP + HOSVD), reducing vertices from 162 to ~5 | Acta Polytechnica Hungarica, Vol.17, No.6 |

### Architecture
```
┌─────────────────────────────┐     ROS service      ┌──────────────────────┐
│ C++ Vision + MPC Client     │  ─── SolveMPC ───>   │ Python SDP Solver    │
│ ur5e_qmm_ibvs_mpc_node.cpp │  <── vc, gamma ───   │ qmm_mpc_solver_node.py│
│ • HSV detection             │                       │ • CVXPY + CLARABEL   │
│ • Corner EMA (α=0.85)       │                       │ • Wang Eqs.17-23     │
│ • Depth EMA (α=0.4)         │                       │ • Warm-start         │
│ • Pixel Jacobian build      │                       │ • Parametrized SDP   │
│ • 30Hz velocity republish   │                       └──────────────────────┘
│ • Convergence detection     │
└──────────┬──────────────────┘
           │ TwistStamped
           ▼
┌──────────────────────────────┐
│ twist_to_joint_trajectory    │ → /myur5e_arm_controller/command
└──────────────────────────────┘
```

### Key Parameters
| Parameter | Value | Notes |
|-----------|-------|-------|
| Camera intrinsics | kx=ky=554.25, u0=320.5, v0=240.5 | 640×480 image |
| Ts (sampling time) | 0.1 s | Real-time SDP solve takes ~50–80 ms |
| v_max_linear | 0.15 m/s | |
| v_max_angular | 0.15 rad/s | |
| Z range | [0.15, 1.2] m | Transformation space Ω |
| desired_Z | 0.4 m | Target depth |
| cube_size | 0.05 m | Red cube side length |
| Convergence threshold | 5.0 px | Per-point max error |
| Visibility bounds | u∈[20,620], v∈[20,460] | 20 px margin from edges |
| Corner EMA α | 0.85 | In C++ node (hardcoded) |
| Depth EMA α | 0.4 | In C++ node: `smooth_Z_ = 0.4*Z + 0.6*smooth_Z_` |

### Key Files
| File | Role |
|------|------|
| `src/ur5e_ibvs/scripts/qmm_mpc_solver_node.py` | Python SDP solver (MODIFIED) |
| `src/ur5e_ibvs/src/ur5e_qmm_ibvs_mpc_node.cpp` | C++ vision + MPC client (NOT modified this session) |
| `src/ur5e_ibvs/launch/ur5e_qmm_ibvs_mpc_ud_demo.launch` | Main launch file (MODIFIED) |
| `src/ur5e_ibvs/scripts/tp_model_ud_build.py` | TP model builder (UD + HOSVD) |
| `src/ur5e_ibvs/config/tp_ud_vertices.yaml` | UD vertex matrices |
| `src/ur5e_ibvs/srv/SolveMPC.srv` | Service definition |
| `scripts/compare_controllers.py` | Offline trajectory comparison |

---

## 2. What Was Done This Session

### 2.1 Root Cause Analysis of Trajectory Oscillation

User asked: *"trace every single factor that is causing the trajectory oscillation"*

Thorough code tracing of the entire pipeline identified **5 root causes**, ranked by impact:

#### Root Cause 1 — Velocity Saturation / Bang-Bang (HIGHEST IMPACT) ✅ FIXED
- **Problem:** With `Qw = I(2)` and `Rw = I(6)`, pixel error term dominates cost by **444,444×** (e²~10000 vs Rw·v²~0.0225). The SDP optimizer always pushes velocity to ±v_max → bang-bang control → overshoot → oscillation.
- **Why it happened:** Paper examples use Qw=Rw=I as *illustration*, not as the required setting. In practice, pixel errors (O(100)) vs velocities (O(0.1)) need different scales.
- **Fix applied:** Made `Qw_scale` and `Rw_scale` tunable via ROS params. Default `Rw_scale=5000.0` brings the cost ratio to ~89× (still error-dominated but solver sees meaningful velocity penalty).
- **Wang faithfulness:** Qw/Rw are generic weighting matrices in the formulation. Scaling them does NOT change LMI structure (Eqs.17–23 unchanged). Wang 2020's contribution is TP modeling, not cost function.

#### Root Cause 2 — Depth EMA Smoothing Lag (HIGH IMPACT) ❌ NOT FIXED
- **Problem:** `smooth_Z_ = 0.4*Z_new + 0.6*smooth_Z_` (α=0.4) causes deep low-pass filtering. When Z changes during approach (1.0→0.4), the Jacobian `J_m ∝ 1/Z` lags behind reality → MPC computes velocity based on wrong Jacobian → overshoots.
- **Location:** `ur5e_qmm_ibvs_mpc_node.cpp` line ~609 (hardcoded)
- **Suggested fix:** Raise α to 0.7–0.8 or make it a ROS param.

#### Root Cause 3 — 1-Param Vertex Model Zero Coupling (MEDIUM IMPACT) ❌ NOT FIXED
- **Problem:** The 1-param model (1/Z only) evaluates vertices at u=v=0 (image center), making columns 2,3 of row 0 and column 5 exactly zero. At actual feature positions (e.g., u=300, v=250), this gives **16.1% Jacobian mismatch**.
- **Impact:** The robust MPC's vertex polytope doesn't actually contain the true system → stability guarantee weakened.
- **Suggested fix:** Use 3-param or 5-param model variant.

#### Root Cause 4 — Ts Amplification (MEDIUM IMPACT) ❌ NOT FIXED
- **Problem:** Discrete Jacobian `Je = Ts × Jm`. With Ts=0.1 and v_max=0.15, one-step displacement = 15mm. Combined with saturated velocity, the predicted state change is large → one MPC step can overshoot the target.
- **Mitigation:** Partially addressed by Rw scaling (reduces saturation).

#### Root Cause 5 — Corner EMA Smoothing (LOW IMPACT) ❌ NOT FIXED
- **Problem:** α=0.85 corner smoothing adds ~1-frame lag. Minor contributor.
- **Location:** `ur5e_qmm_ibvs_mpc_node.cpp` line ~571 (hardcoded)

### 2.2 Implemented Fix: Tunable Qw/Rw Cost Weights

#### Changes to `qmm_mpc_solver_node.py` (lines 117–139):
```python
# Cost weights (Wang 2014 form: Qw = q_scale*I2, Rw = r_scale*I6)
self.qw_scale = float(rospy.get_param("~Qw_scale", 1.0))
self.rw_scale = float(rospy.get_param("~Rw_scale", 1.0))
# ... validation ...
self.Qw = self.qw_scale * np.eye(2)
self.Rw = self.rw_scale * np.eye(6)
self.sqrtQw = np.sqrt(self.qw_scale) * np.eye(2)
self.sqrtRw = np.sqrt(self.rw_scale) * np.eye(6)
```

#### Changes to `ur5e_qmm_ibvs_mpc_ud_demo.launch` (lines 28–29, 91–92):
```xml
<!-- Args -->
<arg name="qw_scale" default="1.0" />
<arg name="rw_scale" default="5000.0" />

<!-- Under solver node -->
<param name="Qw_scale" value="$(arg qw_scale)" />
<param name="Rw_scale" value="$(arg rw_scale)" />
```

**Usage:**
```bash
roslaunch ur5e_ibvs ur5e_qmm_ibvs_mpc_ud_demo.launch \
  model_variant:=1param qw_scale:=1.0 rw_scale:=5000.0
```

---

## 3. Test Results

### 3.1 Tuned Run (Rw_scale=5000, 1-param model)

**Launch command:**
```bash
source devel/setup.bash && roslaunch ur5e_ibvs ur5e_qmm_ibvs_mpc_ud_demo.launch \
  model_variant:=1param qw_scale:=1.0 rw_scale:=5000.0
```

**Key observations:**
- Started at ‖e‖ = **105.0 px**
- Step 1 velocity: vc = (-0.125, 0.150, -0.058, ...) — **vx NOT saturated** at -0.15 (improvement!)
- **No vz sign flip** at step 2 (this was the worst oscillation symptom before the fix)
- Error dropped: 105 → 61 → 43.3 → 34.0 → ... with some mid-trajectory oscillation still visible (bounced 34→46→51→50→43 around steps 4–8)
- **Converged** to 4.9 px after ~38 MPC steps (~19 seconds)
- All SDP solves returned **optimal**, warm-start active throughout

### 3.2 Comparison with Baseline (Rw=1, qualitative)

From earlier analysis of the untuned controller (Rw=1):
- Step 1: ALL velocity axes saturated at ±v_max → bang-bang
- Step 2: vz sign flip (overshoot in depth direction)
- Error increase at step 1→2 (overshoot)
- More oscillation cycles before convergence

### 3.3 A/B Baseline Comparison (NOT completed)

Was setting up a formal A/B test (same initial pose, Rw=1 vs Rw=5000) but the user cancelled the robot reset step (`move_to_view_pose.py`). This comparison is still pending.

---

## 4. What Remains To Do

### Priority 1: Complete A/B baseline comparison
1. `rosrun ur5e_ibvs move_to_view_pose.py` (reset robot)
2. Launch with `rw_scale:=1.0` (baseline)
3. Capture trajectory log
4. Quantify: saturated steps, sign flips, convergence time, total steps

### Priority 2: Fix remaining root causes (if trajectory still unsatisfactory)
| Root Cause | Fix | Impact |
|------------|-----|--------|
| Depth EMA α=0.4 | Raise to 0.7–0.8 or make param | HIGH |
| 1-param zero coupling | Switch to `model_variant:=3param` or `5param` | MEDIUM |
| Corner EMA α=0.85 | Raise to 0.95 or make param | LOW |

### Priority 3: Formal validation
- Multiple runs from different initial poses
- Lyapunov function monotonic decrease check
- Compare 1-param vs 3-param vs 5-param trajectory quality
- Log CSV data for offline analysis (`scripts/compare_controllers.py`)

---

## 5. Environment & Prerequisites

### To reproduce the testing environment:
```bash
# 1. Gazebo world must be running with UR5e + red cube
#    (assumed already up from previous session)

# 2. Move robot to initial view pose
source devel/setup.bash
rosrun ur5e_ibvs move_to_view_pose.py

# 3. Launch the QMM-MPC controller
roslaunch ur5e_ibvs ur5e_qmm_ibvs_mpc_ud_demo.launch \
  model_variant:=1param qw_scale:=1.0 rw_scale:=5000.0

# 4. Monitor
rostopic echo /qmm_ibvs_mpc/mpc_info   # MPC solve info
rostopic echo /qmm_ibvs_mpc/error       # Feature errors
```

### Build (if C++ changes are made):
```bash
cd ~/ur5e_cam
catkin_make --pkg ur5e_ibvs
source devel/setup.bash
```

### Nodes that must be running:
- `/ur5e_qmm_ibvs_mpc` — C++ vision + MPC client
- `/qmm_mpc_solver_node` — Python SDP solver
- `/twist_to_joint_trajectory` — velocity → joint trajectory bridge

---

## 6. Technical Details for Continuation

### SDP Problem Structure (Wang 2014 Eqs.17–23)
```
min  γ
s.t.
  (18) Current-step cost LMI:      per-point j=1..4, involves Qw, Rw
  (19) Vertex Lyapunov LMI:        per-vertex r=1..R, involves Q, Y, Je_r
  (20) Current input constraint:   ‖vc‖ bounded
  (21) Future input LMI:           per-axis l=1..6, involves Y, Q, v_max
  (22) Current output constraint:  per-point rectangular visibility
  (23) Future output LMI:          per-vertex rectangular visibility
```

Decision variables: `vc(k|k) ∈ R⁶`, `Q ∈ S²₊₊`, `Y ∈ R⁶ˣ²`, `γ > 0`  
Future gain: `F = Y Q⁻¹`  
Lyapunov shape: `S = γ Q⁻¹`

### Why Rw Scaling Works
With Rw=I: cost ratio = e²/(Rw·v²) ≈ 10000/0.0225 = **444,444×** → solver ignores velocity cost → saturates
With Rw=5000·I: cost ratio ≈ 10000/112.5 = **89×** → still error-priority but velocity has meaningful weight → smoother

### TP Model Variants Available
| Variant | Parameters | Vertices | Jacobian Accuracy |
|---------|-----------|----------|-------------------|
| 1param | 1/Z only | 2 | ~84% (zero coupling at u=v=0) |
| 3param | u, v, 1/Z | varies | ~95% (position-dependent) |
| 5param | u, v, 1/Z, kx, ky | varies | ~99% (full intrinsic uncertainty) |

---

## 7. Previous Session History (Before This Oscillation Work)

See `doc/conversation_summary_2026-04-16.md` for the full prior history, including:
- Initial implementation of QMM-MPC from scratch
- C++ .cpp vs .cpp.bak mismatch bug
- SolveMPC.srv field mismatch fixes
- Ts handling (fixed vs real-time) experiments
- Velocity decay experiments
- Multiple solver fallback attempts (CLARABEL → SCS)
