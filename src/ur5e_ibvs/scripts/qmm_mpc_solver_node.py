#!/usr/bin/env python3
"""
qmm_mpc_solver_node.py — Online Quasi-Min-Max MPC Solver for IBVS

Paper-faithful implementation of:
  Wang et al. (2014) "Quasi-Min-Max MPC for IBVS with TP Model Transformation"
  Asian Journal of Control, Vol.17, No.2, pp.402-416

Equations (17)-(23) from this paper.

Decision variables (all in PHYSICAL units, no internal scaling):
  v_c(k|k) in R^6      — current camera velocity screw
  Q in S^2_{++}         — Lyapunov shape matrix (common to all 4 points)
  Y in R^{6x2}          — future gain variable (F = Y Q^{-1})
  gamma > 0              — worst-case cost bound

  min  gamma
  s.t. (a) Current step cost LMI     — Eq.(18) for j=1,...,4
       (b) Vertex Lyapunov LMI        — Eq.(19) for r=1,...,R
       (e) Current output constraint  — Eq.(22) for j=1,...,4 [RECTANGULAR]
       (f) Future output LMI          — Eq.(23) for r=1,...,R [RECTANGULAR]

  NOTE: The input-saturation constraints (Eq.20 current input bound and
  Eq.21 future input LMI) have been intentionally removed. Camera velocity
  is now shaped solely by the Rw input-cost weight, not by hard limits.

Outputs: v_c(k|k), gamma, Q, Y, feasibility, solver time.
Future gain: F(k) = Y Q^{-1}.  Lyapunov shape: S(k) = gamma Q^{-1}.

VISIBILITY CONSTRAINTS (rectangular, paper-faithful):
  Current (e): per-point, per-dimension linear bounds on z_j = e_j + J_e,j v_c
  Future  (f): per-dimension Schur-complement LMI ensuring the invariant
               ellipsoid {x: x^T Q^{-1} x <= 1} stays within rectangular bounds
               after applying any vertex dynamics (I + J_r F).

PERFORMANCE: Uses cp.Parameter for one-time CVXPY compilation. On each service
call only parameter data is updated -> fast re-solve without recompilation.

NO INTERNAL SCALING: All variables are in physical (pixel/m/s) units.
The optimization problem is solved EXACTLY as written in Wang 2014.
"""

import rospy
import numpy as np
import cvxpy as cp
import yaml
import time
import os

from ur5e_ibvs.srv import SolveMPC, SolveMPCResponse


class QMMSolverNode:
    """ROS service node wrapping the CVXPY SDP solver (Wang 2014)."""

    def __init__(self):
        rospy.init_node("qmm_mpc_solver_node")

        # =====================================================================
        # Load TP vertex matrices
        # =====================================================================
        vertex_file = rospy.get_param("~vertex_file", "")
        if not vertex_file:
            import rospkg
            pkg_path = rospkg.RosPack().get_path("ur5e_ibvs")
            vertex_file = os.path.join(pkg_path, "config", "tp_vertices.yaml")

        rospy.loginfo(f"[QMM-MPC] Loading vertices from: {vertex_file}")
        self.vertex_matrices = []  # List of R numpy arrays (2x6)
        self.vertex_matrices_by_point = []
        self.per_point_vertices = False
        self.tp_metadata = {}

        try:
            with open(vertex_file, 'r') as f:
                data = yaml.safe_load(f)

            # Support both TP (Wang 2014) and UD (Wang 2020) vertex formats
            if "tp_model" in data:
                tp = data["tp_model"]
                vertices_key = "vertices"
            elif "tp_ud_model" in data:
                tp = data["tp_ud_model"]
                # Check for model selection parameter
                model_variant = rospy.get_param("~model_variant", "1param")
                rospy.loginfo(f"[QMM-MPC] Model variant requested: {model_variant}")

                if model_variant == "1param" and "model_1param" in tp:
                    tp = tp["model_1param"]
                    vertices_key = "vertices_1param"
                    rospy.loginfo("[QMM-MPC] Using 1-param model (1/Z only)")
                elif model_variant == "3param" and "model_3param" in tp:
                    tp = tp["model_3param"]
                    vertices_key = "vertices_3param"
                    rospy.loginfo("[QMM-MPC] Using 3-param model (u, v, 1/Z)")
                elif "vertices_5param" in tp:
                    vertices_key = "vertices_5param"
                    rospy.loginfo("[QMM-MPC] Using 5-param model (u, v, 1/Z, kx, ky)")
                elif "model_3param" in tp:
                    tp = tp["model_3param"]
                    vertices_key = "vertices_3param"
                else:
                    vertices_key = "vertices_5param"
            else:
                raise ValueError("YAML has neither 'tp_model' nor 'tp_ud_model' key")

            self.tp_metadata = tp
            R = tp["num_vertices"]
            if vertices_key == "vertices_1param" and "vertices_1param_per_point" in tp:
                self.per_point_vertices = True
                entries = sorted(tp["vertices_1param_per_point"],
                                 key=lambda item: item["point_index"])
                if len(entries) != 4:
                    raise ValueError("1-param per-point vertex model must contain 4 points")
                for point_entry in entries:
                    point_vertices = []
                    vertices = sorted(point_entry["vertices"], key=lambda item: item["index"])
                    if len(vertices) != R:
                        raise ValueError("Each point must contain num_vertices matrices")
                    for v in vertices:
                        mat = np.array(v["matrix_2x6"]).reshape(2, 6)
                        point_vertices.append(mat)
                    self.vertex_matrices_by_point.append(point_vertices)
                self.vertex_matrices = list(self.vertex_matrices_by_point[0])
                rospy.loginfo(f"[QMM-MPC] Loaded {R} per-point vertex matrices for 4 points (1/Z only)")
            else:
                for v in tp[vertices_key]:
                    mat = np.array(v["matrix_2x6"]).reshape(2, 6)
                    self.vertex_matrices.append(mat)
                self.vertex_matrices_by_point = [list(self.vertex_matrices) for _ in range(4)]
                rospy.loginfo(f"[QMM-MPC] Loaded {R} shared vertex matrices (2x6)")
        except Exception as e:
            rospy.logerr(f"[QMM-MPC] Failed to load vertices: {e}")
            rospy.signal_shutdown("No vertex matrices")
            return

        self.R = R

        # =====================================================================
        # Cost weights (Wang 2014 form: Qw = q_scale*I2, Rw = r_scale*I6)
        #
        # Paper examples often use q_scale=r_scale=1.0. In real systems,
        # pixel errors and m/s velocities have very different magnitudes, so
        # exposing the scales helps avoid bang-bang saturation while preserving
        # the exact LMI structure (Eqs.17-23).
        # =====================================================================
        self.qw_scale = float(rospy.get_param("~Qw_scale", 1.0))
        # Rw is a paper design weight. Keep the old scalar Rw_scale as a
        # fallback, but allow a diagonal split between translation and rotation.
        # This stays within Wang's LMI structure because Rw remains positive
        # definite; it only changes the user-selected input cost matrix.
        self.rw_scale = float(rospy.get_param("~Rw_scale", 1.0))
        self.rw_linear_scale = float(rospy.get_param("~Rw_linear_scale", self.rw_scale))
        self.rw_angular_scale = float(rospy.get_param("~Rw_angular_scale", self.rw_scale))
        # Optical-axis (wz) angular weight. Decoupled from wx/wy so the solver
        # can prefer wrist-spin (rotation about the camera optical axis) over
        # camera tilt for in-plane alignment. Defaults to Rw_angular_scale, so
        # behaviour is unchanged unless this is set lower than the wx/wy weight.
        self.rw_wz_scale = float(rospy.get_param("~Rw_wz_scale", self.rw_angular_scale))
        if self.qw_scale <= 0.0:
            rospy.logwarn("[QMM-MPC] Qw_scale must be > 0. Using 1.0")
            self.qw_scale = 1.0
        if self.rw_scale <= 0.0:
            rospy.logwarn("[QMM-MPC] Rw_scale must be > 0. Using 1.0")
            self.rw_scale = 1.0
        if self.rw_linear_scale <= 0.0:
            rospy.logwarn("[QMM-MPC] Rw_linear_scale must be > 0. Using Rw_scale")
            self.rw_linear_scale = self.rw_scale
        if self.rw_angular_scale <= 0.0:
            rospy.logwarn("[QMM-MPC] Rw_angular_scale must be > 0. Using Rw_scale")
            self.rw_angular_scale = self.rw_scale
        if self.rw_wz_scale <= 0.0:
            rospy.logwarn("[QMM-MPC] Rw_wz_scale must be > 0. Using Rw_angular_scale")
            self.rw_wz_scale = self.rw_angular_scale

        self.Qw = self.qw_scale * np.eye(2)
        self.Rw_diag = np.array([
            self.rw_linear_scale, self.rw_linear_scale, self.rw_linear_scale,
            self.rw_angular_scale, self.rw_angular_scale, self.rw_wz_scale
        ], dtype=float)
        self.Rw = np.diag(self.Rw_diag)
        self.sqrtQw = np.sqrt(self.qw_scale) * np.eye(2)
        self.sqrtRw = np.diag(np.sqrt(self.Rw_diag))

        rospy.loginfo(f"[QMM-MPC] Cost weights: Qw={self.qw_scale:.3g}*I2, "
                      f"Rw=diag([{self.rw_linear_scale:.3g}]x3, "
                      f"[{self.rw_angular_scale:.3g}]x2(wx,wy), "
                      f"[{self.rw_wz_scale:.3g}](wz))")

        # Solver settings
        self.solver = rospy.get_param("~solver", "CLARABEL")
        self.solver_max_iters = int(rospy.get_param("~solver_max_iters", 5000))
        self.solver_eps = float(rospy.get_param("~solver_eps", 1e-6))

        rospy.loginfo(f"[QMM-MPC] Solver: {self.solver}, "
                      f"max_iters={self.solver_max_iters}, eps={self.solver_eps}")

        # =====================================================================
        # Build PARAMETRIZED SDP (compiled once, data updated each call)
        # =====================================================================
        self._build_parametrized_problem()

        # Warm-start: store previous solution in PHYSICAL variables
        self._prev_vc = None
        self._prev_Q = None
        self._prev_Y = None
        self._prev_gamma = None

        # =====================================================================
        # ROS service
        # =====================================================================
        self.srv = rospy.Service("~solve_mpc", SolveMPC, self.handle_solve)
        rospy.loginfo("[QMM-MPC] Service ready: ~solve_mpc (Wang 2014, physical variables)")

    def _build_parametrized_problem(self):
        """
        Build the CVXPY problem ONCE with cp.Parameter placeholders.
        On each service call, only the parameter .value is updated.

        ALL variables and parameters are in PHYSICAL units (pixels, m/s).
        No internal scaling is applied.
        """
        R = self.R
        rospy.loginfo(f"[QMM-MPC] Building parametrized SDP with R={R} vertices...")
        t0 = time.time()

        # =====================================================================
        # Parameters (updated each call)
        # =====================================================================
        # Per-point errors (4 points x 2) — physical pixel errors
        self.p_errors = [cp.Parameter(2, name=f"e_{j}") for j in range(4)]

        # Per-point discrete Jacobians J_e,j = Ts * J_m,j (4 points x 2x6)
        self.p_J_current = [cp.Parameter((2, 6), name=f"Je_{j}") for j in range(4)]

        # Vertex discrete Jacobians J_e,j,r = Ts * J_vertex_j,r.
        # Shared Wang-style polytopes are duplicated over j. In the depth-only
        # comparison, each feature point has its own two depth vertices because
        # u_i and v_i are fixed per point.
        self.p_J_vertex = [
            [cp.Parameter((2, 6), name=f"Jv_{j}_{r}") for r in range(R)]
            for j in range(4)
        ]

        # Rectangular visibility bounds (per-point, per-dimension)
        # Current output: lb_{d,j} <= z_{j,d} <= ub_{d,j}
        self.p_current_lb = [cp.Parameter(2, name=f"lb_{j}") for j in range(4)]
        self.p_current_ub = [cp.Parameter(2, name=f"ub_{j}") for j in range(4)]

        # Future output: pre-squared per-point symmetric bounds (DPP-compliant)
        # One 2D bound-squared per feature point (4 points x 2 dimensions)
        self.p_future_bound_sq = [cp.Parameter(2, nonneg=True, name=f"fut_sq_{j}")
                                  for j in range(4)]

        # =====================================================================
        # Decision variables (all in physical units)
        # =====================================================================
        self.var_vc = cp.Variable(6, name="vc")
        self.var_Q = cp.Variable((2, 2), symmetric=True, name="Q")
        self.var_Y = cp.Variable((6, 2), name="Y")
        self.var_gamma = cp.Variable(name="gamma")

        vc = self.var_vc
        Q = self.var_Q
        Y = self.var_Y
        gamma = self.var_gamma

        constraints = []

        # Q >> epsilon * I
        constraints.append(Q >> 1e-4 * np.eye(2))

        # gamma > 0
        constraints.append(gamma >= 1e-6)

        # =================================================================
        # (a) Current step cost LMI — Wang 2014 Eq.(18), j=1,...,4
        # =================================================================
        for j in range(4):
            ej = self.p_errors[j]
            Jej = self.p_J_current[j]
            zj = ej + Jej @ vc

            sqQw_ej = self.sqrtQw @ ej
            sqRw_vc = self.sqrtRw @ vc

            M_a = cp.bmat([
                [np.ones((1, 1)),
                 cp.reshape(zj, (1, 2)),
                 cp.reshape(sqQw_ej, (1, 2)),
                 cp.reshape(sqRw_vc, (1, 6))],

                [cp.reshape(zj, (2, 1)),
                 Q,
                 np.zeros((2, 2)),
                 np.zeros((2, 6))],

                [cp.reshape(sqQw_ej, (2, 1)),
                 np.zeros((2, 2)),
                 gamma * np.eye(2),
                 np.zeros((2, 6))],

                [cp.reshape(sqRw_vc, (6, 1)),
                 np.zeros((6, 2)),
                 np.zeros((6, 2)),
                 gamma * np.eye(6)]
            ])
            constraints.append(M_a >> 0)

        # =================================================================
        # (b) Vertex Lyapunov LMI — Wang 2014 Eq.(19), j=1,...,4, r=1,...,R
        # =================================================================
        for j in range(4):
            for r in range(R):
                Jer = self.p_J_vertex[j][r]
                G_r = Q + Jer @ Y
                sqQw_Q = self.sqrtQw @ Q
                sqRw_Y = self.sqrtRw @ Y

                M_b = cp.bmat([
                    [Q,       G_r.T,             sqQw_Q.T,            sqRw_Y.T],
                    [G_r,     Q,                 np.zeros((2, 2)),    np.zeros((2, 6))],
                    [sqQw_Q,  np.zeros((2, 2)),  gamma * np.eye(2),   np.zeros((2, 6))],
                    [sqRw_Y,  np.zeros((6, 2)),  np.zeros((6, 2)),    gamma * np.eye(6)]
                ])
                constraints.append(M_b >> 0)

        # =================================================================
        # (e) Current output constraint — Wang 2014 Eq.(22) [RECTANGULAR]
        #
        # For each point j, dimension d:
        #   lb_{d,j} <= [e_j + J_e,j * vc]_d <= ub_{d,j}
        # =================================================================
        for j in range(4):
            ej = self.p_errors[j]
            Jej = self.p_J_current[j]
            zj = ej + Jej @ vc

            for d in range(2):
                constraints.append(zj[d] >= self.p_current_lb[j][d])
                constraints.append(zj[d] <= self.p_current_ub[j][d])

        # =================================================================
        # (f) Future output LMI — Wang 2014 Eq.(23) [RECTANGULAR, PER-POINT]
        #
        # For each point j, vertex r, dimension d:
        #   [bound_{d,j}^2       row_d(Q + J_{j,r} Y)  ]
        #   [row_d(Q + J_{j,r} Y)^T          Q          ]  >= 0
        #
        # Per-point bounds: each feature point has its own symmetric
        # visibility bound. The invariant ellipsoid (shared Q) must fit
        # within every point's constraint rectangle.
        # =================================================================
        for j in range(4):
            for r in range(R):
                Jer = self.p_J_vertex[j][r]
                G_r = Q + Jer @ Y

                for d in range(2):
                    g_d_row = cp.reshape(G_r[d, :], (1, 2))
                    g_d_col = cp.reshape(G_r[d, :], (2, 1))

                    M_f = cp.bmat([
                        [cp.reshape(self.p_future_bound_sq[j][d], (1, 1)), g_d_row],
                        [g_d_col, Q]
                    ])
                    constraints.append(M_f >> 0)

        # =================================================================
        # Objective: min gamma
        # =================================================================
        objective = cp.Minimize(gamma)

        # =================================================================
        # Compile the problem ONCE
        # =================================================================
        self.prob = cp.Problem(objective, constraints)

        # Force compilation by solving with dummy data
        self._set_dummy_parameters()
        try:
            self.prob.solve(solver=self.solver, verbose=False, warm_start=False)
            rospy.loginfo(f"[QMM-MPC] Problem compiled OK (status={self.prob.status})")
        except Exception as e:
            rospy.logwarn(f"[QMM-MPC] Dummy solve warning (expected): {e}")

        t_build = (time.time() - t0) * 1000
        rospy.loginfo(f"[QMM-MPC] Parametrized SDP built and compiled in {t_build:.0f}ms")
        rospy.loginfo(f"[QMM-MPC]   Constraints: {len(constraints)}, "
                      f"Variables: vc(6), Q(2x2), Y(6x2), gamma(1)")
        rospy.loginfo(f"[QMM-MPC]   Current output: 16 linear (rectangular)")
        rospy.loginfo(f"[QMM-MPC]   Future output: {8*self.R} LMIs of size 3x3 (per-point rectangular)")

    def _set_dummy_parameters(self):
        """Set parameters to valid dummy values for initial compilation."""
        for j in range(4):
            self.p_errors[j].value = np.array([10.0, 10.0])
            self.p_J_current[j].value = np.eye(2, 6) * 0.01
            self.p_current_lb[j].value = np.array([-200.0, -200.0])
            self.p_current_ub[j].value = np.array([200.0, 200.0])
        for j in range(4):
            for r in range(self.R):
                self.p_J_vertex[j][r].value = np.eye(2, 6) * 0.01
        for j in range(4):
            self.p_future_bound_sq[j].value = np.array([150.0**2, 150.0**2])

    def handle_solve(self, req):
        """Handle a single MPC solve request."""
        resp = SolveMPCResponse()
        t_start = time.time()

        try:
            result = self._solve_sdp(req)
        except Exception as e:
            rospy.logwarn(f"[QMM-MPC] Solver exception: {e}")
            import traceback
            traceback.print_exc()
            resp.vc = [0.0] * 6
            resp.gamma = -1.0
            resp.feasible = False
            resp.solver_time_ms = (time.time() - t_start) * 1000.0
            resp.lyapunov_V = 0.0
            resp.Q_flat = [0.0] * 4
            resp.Y_flat = [0.0] * 12
            resp.solver_status = f"exception: {e}"
            return resp

        resp.vc = result["vc"].tolist()
        resp.gamma = float(result["gamma"])
        resp.feasible = result["feasible"]
        resp.solver_time_ms = (time.time() - t_start) * 1000.0
        resp.lyapunov_V = float(result["lyapunov_V"])
        resp.Q_flat = result["Q"].flatten().tolist()
        resp.Y_flat = result["Y"].flatten().tolist()
        resp.solver_status = result["status"]

        return resp

    def _solve_sdp(self, req):
        """
        Update parameter values and re-solve the pre-compiled SDP.

        ALL computations are in PHYSICAL UNITS (pixels, m/s).
        No internal scaling is applied — the optimization problem is solved
        exactly as written in Wang 2014 Eqs.(17)-(23).
        """
        Ts = req.Ts

        # Rectangular image-plane bounds
        u_min = req.u_min
        u_max = req.u_max
        v_min = req.v_min
        v_max = req.v_max

        # Unpack per-point errors: 4 points x 2
        errors = np.array(req.errors_flat).reshape(4, 2)

        # Unpack per-point Jacobians J_m(P_j): 4 points x 2 x 6
        jacobians = np.array(req.jacobians_flat).reshape(4, 2, 6)

        # Unpack desired positions s_j*: 4 points x 2
        desired = np.array(req.desired_positions_flat).reshape(4, 2)

        R = self.R

        # =================================================================
        # Compute discrete Jacobians: J_e,j = Ts * J_m,j  (Wang 2014 Eq.6)
        # =================================================================
        J_current = [Ts * jacobians[j] for j in range(4)]
        J_vertices = [
            [Ts * self.vertex_matrices_by_point[j][r] for r in range(R)]
            for j in range(4)
        ]

        # =================================================================
        # Compute per-point rectangular error bounds
        # =================================================================
        current_lb = np.zeros((4, 2))
        current_ub = np.zeros((4, 2))
        for j in range(4):
            current_lb[j, 0] = u_min - desired[j, 0]
            current_ub[j, 0] = u_max - desired[j, 0]
            current_lb[j, 1] = v_min - desired[j, 1]
            current_ub[j, 1] = v_max - desired[j, 1]

        # Per-point symmetric bounds for future output LMI
        # Each point j has its own bound per dimension d:
        #   beta_{d,j} = min(ub_{d,j}, -lb_{d,j})
        # This is the largest symmetric region centered at s_j* that fits
        # within the image-plane visibility rectangle.
        future_bound = np.zeros((4, 2))
        for j in range(4):
            for d in range(2):
                future_bound[j, d] = max(
                    min(current_ub[j, d], -current_lb[j, d]), 1.0)

        # =================================================================
        # UPDATE PARAMETERS
        # =================================================================
        for j in range(4):
            self.p_errors[j].value = errors[j]
            self.p_J_current[j].value = J_current[j]
            self.p_current_lb[j].value = current_lb[j]
            self.p_current_ub[j].value = current_ub[j]
        for j in range(4):
            for r in range(R):
                self.p_J_vertex[j][r].value = J_vertices[j][r]
        for j in range(4):
            self.p_future_bound_sq[j].value = future_bound[j] ** 2

        # =================================================================
        # Warm-start from previous solution (same physical variables)
        # =================================================================
        use_warm = False
        if self._prev_vc is not None:
            try:
                self.var_vc.value = self._prev_vc.copy()
                self.var_Q.value = self._prev_Q.copy()
                self.var_Y.value = self._prev_Y.copy()
                self.var_gamma.value = float(self._prev_gamma)
                use_warm = True
            except Exception:
                pass

        # =================================================================
        # Solve
        # =================================================================
        solver_kwargs = {
            "solver": self.solver,
            "verbose": False,
            "warm_start": use_warm,
        }
        if self.solver == "CLARABEL":
            solver_kwargs["tol_gap_abs"] = self.solver_eps
            solver_kwargs["tol_gap_rel"] = self.solver_eps
            solver_kwargs["tol_feas"]    = self.solver_eps
            solver_kwargs["max_iter"]    = self.solver_max_iters
        elif self.solver == "SCS":
            solver_kwargs["max_iters"] = self.solver_max_iters
            solver_kwargs["eps"] = self.solver_eps

        t_pre = time.time()

        try:
            self.prob.solve(**solver_kwargs)
        except cp.SolverError as e:
            rospy.logwarn(f"[QMM-MPC] SolverError with {self.solver}: {e}")
            if self.solver == "CLARABEL":
                rospy.logwarn("[QMM-MPC] Falling back to SCS...")
                try:
                    self.prob.solve(solver="SCS", max_iters=self.solver_max_iters,
                                   eps=self.solver_eps, verbose=False,
                                   warm_start=False)
                except cp.SolverError as e2:
                    return self._infeasible_result(f"both_failed: {e2}")
            else:
                return self._infeasible_result(str(e))

        # =================================================================
        # Extract results (no input saturation: Eq.20/21 removed)
        # =================================================================
        t_solve = (time.time() - t_pre) * 1000.0
        rospy.loginfo_throttle(1.0,
            f"[QMM-MPC] solve={t_solve:.0f}ms status={self.prob.status} warm={use_warm}")

        if self.prob.status in ("optimal", "optimal_inaccurate"):
            vc_val = self.var_vc.value.copy()
            Q_val = self.var_Q.value.copy()
            Y_val = self.var_Y.value.copy()
            gamma_val = float(self.var_gamma.value)

            # Store for warm-starting next call
            self._prev_vc = vc_val.copy()
            self._prev_Q = Q_val.copy()
            self._prev_Y = Y_val.copy()
            self._prev_gamma = gamma_val

            # Compute Lyapunov V(k) = sum_j V_j(k)
            S_val = gamma_val * np.linalg.inv(Q_val)
            V = 0.0
            for j in range(4):
                ej = errors[j]
                zj = ej + J_current[j] @ vc_val
                Vj = (ej @ self.Qw @ ej
                      + vc_val @ self.Rw @ vc_val
                      + zj @ S_val @ zj)
                V += Vj

            return {
                "vc": vc_val,
                "gamma": gamma_val,
                "Q": Q_val,
                "Y": Y_val,
                "feasible": True,
                "lyapunov_V": V,
                "status": self.prob.status,
            }
        else:
            rospy.logwarn(f"[QMM-MPC] Problem status: {self.prob.status}")
            self._prev_vc = None
            return self._infeasible_result(self.prob.status)

    def _infeasible_result(self, status_str):
        return {
            "vc": np.zeros(6),
            "gamma": -1.0,
            "Q": np.eye(2),
            "Y": np.zeros((6, 2)),
            "feasible": False,
            "lyapunov_V": 0.0,
            "status": status_str,
        }


def main():
    try:
        node = QMMSolverNode()
        rospy.loginfo("[QMM-MPC] Solver node spinning...")
        rospy.spin()
    except rospy.ROSInterruptException:
        pass


if __name__ == "__main__":
    main()
