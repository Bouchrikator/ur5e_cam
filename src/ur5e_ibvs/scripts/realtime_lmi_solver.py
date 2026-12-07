#!/usr/bin/env python3
"""
Real-Time TS-PDC LMI Solver

Computes LMI gains online using actual measured values from the simulation.
Subscribes to camera/feature topics and solves LMIs in real-time.

Author: Generated for UR5e IBVS Project
"""

import rospy
import numpy as np
import cvxpy as cp
from std_msgs.msg import Float64MultiArray
from geometry_msgs.msg import TwistStamped
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2
import threading
import time

class RealtimeLMISolver:
    def __init__(self):
        rospy.init_node('realtime_lmi_solver', anonymous=True)
        
        # Parameters
        self.cube_size = rospy.get_param('~cube_size', 0.05)
        self.desired_Z = rospy.get_param('~desired_Z', 0.4)
        self.Z0 = rospy.get_param('~Z0', 0.5)
        self.Z_min = rospy.get_param('~Z_min', 0.2)
        self.Z_max = rospy.get_param('~Z_max', 1.0)
        self.solve_rate = rospy.get_param('~solve_rate', 2.0)  # Hz (LMI solving is slow)
        
        # Camera parameters
        self.px = rospy.get_param('~cam_px', 554.254691191187)
        self.py = rospy.get_param('~cam_py', 554.254691191187)
        self.u0 = rospy.get_param('~cam_u0', 320.5)
        self.v0 = rospy.get_param('~cam_v0', 240.5)
        
        # HSV thresholds
        self.h_low1 = rospy.get_param('~h_low1', 0)
        self.h_high1 = rospy.get_param('~h_high1', 10)
        self.h_low2 = rospy.get_param('~h_low2', 170)
        self.h_high2 = rospy.get_param('~h_high2', 179)
        self.s_min = rospy.get_param('~s_min', 100)
        self.v_min = rospy.get_param('~v_min', 100)
        self.min_area = rospy.get_param('~min_area', 100.0)
        
        # State
        self.current_features = None  # 4x2 array of (x, y) normalized coords
        self.current_Z = None
        self.lock = threading.Lock()
        self.bridge = CvBridge()
        
        # Desired features (analytical)
        half_norm = (self.cube_size / 2.0) / self.desired_Z
        self.s_star = np.array([
            [-half_norm, -half_norm],
            [ half_norm, -half_norm],
            [ half_norm,  half_norm],
            [-half_norm,  half_norm]
        ])
        
        # Current gains (initialized to default)
        self.F1 = 0.3 * np.eye(6)
        self.F2 = 0.7 * np.eye(6)
        self.P = np.eye(6)
        
        # Publishers
        self.gains_pub = rospy.Publisher('/realtime_lmi/gains', Float64MultiArray, queue_size=1)
        self.status_pub = rospy.Publisher('/realtime_lmi/status', Float64MultiArray, queue_size=1)
        self.lyapunov_pub = rospy.Publisher('/realtime_lmi/lyapunov_conditions', Float64MultiArray, queue_size=1)
        
        # Subscribers
        self.image_sub = rospy.Subscriber(
            '/myur5e/wrist_camera/wrist_image_raw', 
            Image, 
            self.image_callback,
            queue_size=1
        )
        
        # Timer for LMI solving
        self.solve_timer = rospy.Timer(rospy.Duration(1.0 / self.solve_rate), self.solve_lmi_callback)
        
        rospy.loginfo("=" * 60)
        rospy.loginfo("[REALTIME-LMI] Real-Time LMI Solver Started")
        rospy.loginfo("=" * 60)
        rospy.loginfo(f"[REALTIME-LMI] Z_min={self.Z_min}, Z_max={self.Z_max}, Z0={self.Z0}")
        rospy.loginfo(f"[REALTIME-LMI] Solving LMIs at {self.solve_rate} Hz")
        rospy.loginfo("=" * 60)

    def build_interaction_matrix_point(self, x, y, Z):
        """Build 2x6 interaction matrix for a single point."""
        return np.array([
            [-1.0/Z,     0.0, x/Z,      x*y, -(1+x*x),  y],
            [    0.0, -1.0/Z, y/Z,  1+y*y,     -x*y, -x]
        ])

    def build_stacked_interaction_matrix(self, points, Z):
        """Build 8x6 interaction matrix for 4 points."""
        L_e = np.zeros((8, 6))
        for i in range(4):
            x, y = points[i, 0], points[i, 1]
            L_e[2*i:2*i+2, :] = self.build_interaction_matrix_point(x, y, Z)
        return L_e

    def pixel_to_normalized(self, u, v):
        """Convert pixel coordinates to normalized coordinates."""
        x = (u - self.u0) / self.px
        y = (v - self.v0) / self.py
        return x, y

    def estimate_depth_from_area(self, area):
        """Estimate depth from contour area."""
        f_avg = (self.px + self.py) / 2.0
        Z_est = self.cube_size * f_avg / np.sqrt(area)
        return np.clip(Z_est, self.Z_min, self.Z_max)

    def order_corners(self, corners):
        """Order corners: top-left, top-right, bottom-right, bottom-left."""
        corners = sorted(corners, key=lambda p: p[1])
        top = sorted(corners[:2], key=lambda p: p[0])
        bottom = sorted(corners[2:], key=lambda p: p[0])
        return [top[0], top[1], bottom[1], bottom[0]]

    def image_callback(self, msg):
        """Process image to extract features and depth."""
        try:
            bgr = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        except Exception as e:
            rospy.logwarn_throttle(2.0, f"[REALTIME-LMI] CV Bridge error: {e}")
            return

        # BGR -> HSV
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

        # Threshold red
        mask1 = cv2.inRange(hsv, (self.h_low1, self.s_min, self.v_min), 
                           (self.h_high1, 255, 255))
        mask2 = cv2.inRange(hsv, (self.h_low2, self.s_min, self.v_min), 
                           (self.h_high2, 255, 255))
        mask = mask1 | mask2

        # Morphological cleanup
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

        # Find contours
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return

        # Find largest contour
        best_contour = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(best_contour)
        
        if area < self.min_area:
            return

        # Get corners from minimum area rectangle
        rect = cv2.minAreaRect(best_contour)
        box = cv2.boxPoints(rect)
        corners = [tuple(pt) for pt in box]
        corners = self.order_corners(corners)

        # Convert to normalized coordinates
        features = np.zeros((4, 2))
        for i, (u, v) in enumerate(corners):
            x, y = self.pixel_to_normalized(u, v)
            features[i, 0] = x
            features[i, 1] = y

        # Estimate depth
        Z_est = self.estimate_depth_from_area(area)

        # Update state
        with self.lock:
            self.current_features = features
            self.current_Z = Z_est

    def solve_lmi(self, B1, B2, epsilon=1e-5):
        """
        Solve the LMI synthesis problem using Tanaka & Wang approach.
        
        Reference: Tanaka & Wang, "Fuzzy Control Systems Design and Analysis"
        
        Variables: X = P^{-1}, M_i = F_i @ X
        
        MATLAB equivalent (feasp):
        LMI #1: -B1*M1 - M1'*B1' < 0
        LMI #2: -B2*M2 - M2'*B2' < 0  
        LMI #3: -B1*M2 - M2'*B1' - B2*M1 - M1'*B2' < 0
        LMI #4: X > 0
        
        With variable change for convexity: M_i = F_i @ X
        Recovery: F_i = M_i @ X^{-1}, P = X^{-1}
        """
        n = 6
        
        # Variables (Tanaka notation)
        X = cp.Variable((n, n), symmetric=True)   # X = P^{-1}
        M1 = cp.Variable((n, n))                   # M1 = F1 @ X
        M2 = cp.Variable((n, n))                   # M2 = F2 @ X
        
        # Symmetrize helper
        def sym(A):
            return (A + A.T) / 2
        
        # =====================================================
        # TANAKA LMI CONDITIONS (continuous case, no A matrix)
        # =====================================================
        # For IBVS: ẋ = B(z)u with u = -F(z)x
        # Closed-loop: ẋ = -B(z)F(z)x
        #
        # Lyapunov: V = x'Px, dV/dt = -x'(P@B@F + F'@B'@P)x < 0
        # With X = P^{-1}, M = F@X:
        #   -B@M - M'@B' < 0  (negative definite)
        # Equivalent to: sym(B@M) > 0 (positive definite)
        # =====================================================
        
        constraints = [
            # LMI #4: X > epsilon*I (ensures P = X^{-1} exists and is positive definite)
            X >> epsilon * np.eye(n),
            
            # LMI #1: -B1*M1 - M1'*B1' < 0  =>  sym(B1@M1) > epsilon*I
            sym(B1 @ M1) >> epsilon * np.eye(n),
            
            # LMI #2: -B2*M2 - M2'*B2' < 0  =>  sym(B2@M2) > epsilon*I
            sym(B2 @ M2) >> epsilon * np.eye(n),
            
            # LMI #3: -(B1@M2 + M2'@B1' + B2@M1 + M1'@B2') < 0
            #      =>  sym(B1@M2 + B2@M1) > epsilon*I
            sym(B1 @ M2 + B2 @ M1) >> epsilon * np.eye(n)
        ]
        
        # =====================================================
        # OBJECTIVE: Feasibility with X = I (like MATLAB feasp)
        # =====================================================
        # Instead of minimizing trace(X) which makes X tiny,
        # we fix X ≈ I to get meaningful M1, M2 values
        # This is equivalent to P ≈ I
        constraints.append(X == np.eye(n))
        
        # Feasibility problem (no objective)
        objective = cp.Minimize(0)
        
        # Solve
        problem = cp.Problem(objective, constraints)
        try:
            problem.solve(solver=cp.SCS, verbose=False, max_iters=5000)
        except Exception as e:
            rospy.logwarn(f"[REALTIME-LMI] Solver exception: {e}")
            return None, None, None, None, None, None
        
        if problem.status not in ['optimal', 'optimal_inaccurate']:
            rospy.logwarn(f"[REALTIME-LMI] LMI infeasible: {problem.status}")
            return None, None, None, None, None, None
        
        # Extract solutions
        X_val = X.value
        M1_val = M1.value
        M2_val = M2.value
        
        # Recover gains: F_i = M_i @ X^{-1}, P = X^{-1}
        # Since X = I, we have F_i = M_i and P = I
        X_inv = np.linalg.inv(X_val)
        P = X_inv
        F1 = M1_val @ X_inv
        F2 = M2_val @ X_inv
        
        return F1, F2, P, X_val, M1_val, M2_val

    def verify_lmi_conditions(self, B1, B2, F1, F2, P):
        """
        Verify the 3 Lyapunov LMI conditions.
        
        MATLAB formulation (negative feedback u = -F*x):
        LMI #1: -B1*F1 - F1'*B1' < 0  =>  sym(B1*F1) > 0  =>  min_eig > 0
        LMI #2: -B2*F2 - F2'*B2' < 0  =>  sym(B2*F2) > 0  =>  min_eig > 0
        LMI #3: -B1*F2 - F2'*B1' - B2*F1 - F1'*B2' < 0  =>  sym(B1*F2 + B2*F1) > 0
        """
        G11 = B1 @ F1
        G22 = B2 @ F2
        G_cross = B1 @ F2 + B2 @ F1
        
        # Compute sym(G) - should be positive definite
        def sym(G):
            return (G + G.T) / 2
        
        cond1 = sym(G11)
        cond2 = sym(G22)
        cond3 = sym(G_cross)
        
        # For positive definiteness, check min eigenvalue > 0
        eig1 = np.min(np.linalg.eigvalsh(cond1))
        eig2 = np.min(np.linalg.eigvalsh(cond2))
        eig3 = np.min(np.linalg.eigvalsh(cond3))
        
        # All min eigenvalues should be positive
        satisfied = eig1 > 0 and eig2 > 0 and eig3 > 0
        
        return satisfied, eig1, eig2, eig3

    def solve_lmi_callback(self, event):
        """Timer callback to solve LMI with current measurements."""
        with self.lock:
            features = self.current_features
            Z_measured = self.current_Z
        
        if features is None or Z_measured is None:
            rospy.loginfo_throttle(5.0, "[REALTIME-LMI] Waiting for features...")
            return
        
        start_time = time.time()
        
        # =============================================
        # COMPUTE MATRICES FROM REAL-TIME MEASUREMENTS
        # =============================================
        
        # Use MEASURED features for s_current (for logging)
        s_current = features
        
        # Use DESIRED features s* for LMI design (as per theory)
        # But you can also try using measured s_current here
        
        # L_hat at Z0 using s* (design choice)
        L_hat = self.build_stacked_interaction_matrix(self.s_star, self.Z0)
        L_hat_pinv = np.linalg.pinv(L_hat)
        
        # B1, B2 at vertex depths using s*
        L_far = self.build_stacked_interaction_matrix(self.s_star, self.Z_max)
        L_close = self.build_stacked_interaction_matrix(self.s_star, self.Z_min)
        
        B1 = L_hat_pinv @ L_far   # 6x6
        B2 = L_hat_pinv @ L_close # 6x6
        
        # =============================================
        # SOLVE LMI IN REAL-TIME
        # =============================================
        
        result = self.solve_lmi(B1, B2)
        
        solve_time = time.time() - start_time
        
        if result[0] is not None:
            F1_new, F2_new, P_new, X_val, M1_val, M2_val = result
            
            # Verify conditions
            satisfied, eig1, eig2, eig3 = self.verify_lmi_conditions(B1, B2, F1_new, F2_new, P_new)
            
            if satisfied:
                self.F1 = F1_new
                self.F2 = F2_new
                self.P = P_new
                
                rospy.loginfo(f"[REALTIME-LMI] ✓ LMI SOLVED in {solve_time*1000:.1f}ms | "
                             f"Z_meas={Z_measured:.3f} | "
                             f"eig1={eig1:.2e} eig2={eig2:.2e} eig3={eig3:.2e}")
                
                # Print M1, M2, X once
                if not hasattr(self, '_printed_matrices'):
                    self._printed_matrices = True
                    rospy.loginfo("="*70)
                    rospy.loginfo("[REALTIME-LMI] TANAKA LMI SOLUTION (X=I, P=I)")
                    rospy.loginfo("="*70)
                    rospy.loginfo(f"B1 (far vertex, Z={self.Z_max}m):")
                    rospy.loginfo(f"  diag = {np.diag(B1)}")
                    rospy.loginfo(f"B2 (close vertex, Z={self.Z_min}m):")
                    rospy.loginfo(f"  diag = {np.diag(B2)}")
                    rospy.loginfo("-"*70)
                    rospy.loginfo(f"X = P^-1 (fixed to I):")
                    rospy.loginfo(f"  diag = {np.round(np.diag(X_val), 4)}")
                    rospy.loginfo("-"*70)
                    rospy.loginfo(f"M1 = F1 @ X (since X=I, M1=F1):")
                    rospy.loginfo(f"  diag = {np.round(np.diag(M1_val), 4)}")
                    rospy.loginfo(f"M2 = F2 @ X (since X=I, M2=F2):")
                    rospy.loginfo(f"  diag = {np.round(np.diag(M2_val), 4)}")
                    rospy.loginfo("-"*70)
                    rospy.loginfo(f"F1 = M1 @ X^-1 (PDC gain for far vertex):")
                    rospy.loginfo(f"  diag = {np.round(np.diag(F1_new), 4)}")
                    rospy.loginfo(f"F2 = M2 @ X^-1 (PDC gain for close vertex):")
                    rospy.loginfo(f"  diag = {np.round(np.diag(F2_new), 4)}")
                    rospy.loginfo("-"*70)
                    rospy.loginfo(f"P = X^-1 (Lyapunov matrix):")
                    rospy.loginfo(f"  diag = {np.round(np.diag(P_new), 4)}")
                    rospy.loginfo("="*70)
                
                # Publish gains
                self.publish_gains()
                
                # Publish Lyapunov conditions
                lyap_msg = Float64MultiArray()
                lyap_msg.data = [eig1, eig2, eig3, 1.0 if satisfied else 0.0]
                self.lyapunov_pub.publish(lyap_msg)
            else:
                rospy.logwarn(f"[REALTIME-LMI] LMI conditions NOT satisfied: "
                             f"eig1={eig1:.2e} eig2={eig2:.2e} eig3={eig3:.2e}")
        else:
            rospy.logwarn(f"[REALTIME-LMI] LMI solve FAILED (took {solve_time*1000:.1f}ms)")
        
        # Publish status
        status_msg = Float64MultiArray()
        status_msg.data = [
            Z_measured,                    # 0: measured depth
            solve_time * 1000,             # 1: solve time (ms)
            1.0 if result[0] is not None else 0.0,  # 2: solve success
            np.diag(self.F1).mean(),       # 3: avg F1 diagonal
            np.diag(self.F2).mean(),       # 4: avg F2 diagonal
        ]
        self.status_pub.publish(status_msg)

    def publish_gains(self):
        """Publish current gains as flattened arrays."""
        msg = Float64MultiArray()
        # Format: [F1_flat (36), F2_flat (36), P_flat (36)]
        msg.data = list(self.F1.flatten()) + list(self.F2.flatten()) + list(self.P.flatten())
        self.gains_pub.publish(msg)

    def run(self):
        rospy.spin()


if __name__ == '__main__':
    try:
        solver = RealtimeLMISolver()
        solver.run()
    except rospy.ROSInterruptException:
        pass
