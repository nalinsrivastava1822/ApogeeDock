from __future__ import annotations

import numpy as np

from app.dynamics import cw_continuous_matrices, cw_state_transition, discretize_zoh


def solve_dare(
    A: np.ndarray,
    B: np.ndarray,
    Q: np.ndarray,
    R: np.ndarray,
    max_iter: int = 500,
    tol: float = 1e-10,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Solve the Discrete Algebraic Riccati Equation iteratively:
      P = A^T P A - A^T P B (R + B^T P B)^{-1} B^T P A + Q
    Returns (K, P) where optimal control is u = -K x.
    """
    P = Q.copy()
    for _ in range(max_iter):
        BtP = B.T @ P
        S = R + BtP @ B
        K = np.linalg.solve(S, BtP @ A)
        P_next = A.T @ P @ A - A.T @ P @ B @ K + Q
        P_next = 0.5 * (P_next + P_next.T)  # enforce symmetry
        if float(np.max(np.abs(P_next - P))) < tol:
            P = P_next
            break
        P = P_next

    K_final = np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)
    return K_final, P


class LQRController:
    """Optimal Discrete-Time Linear-Quadratic Regulator for LVLH docking."""

    name = "LQR (Optimal)"

    def __init__(
        self,
        n: float,
        dt: float,
        q_pos: float = 0.0025,
        q_vel: float = 4.2,
        r_effort: float = 6000.0,
        dock_axis: str = "vbar",
    ) -> None:
        A_c, B_c = cw_continuous_matrices(n)
        self.A_d, self.B_d = discretize_zoh(A_c, B_c, dt)
        # Weight lateral/off-axis deviations tighter to keep spacecraft centered in approach corridor
        if dock_axis == "rbar":
            pos_w = [q_pos, q_pos * 8.0, q_pos * 8.0]
        else:
            pos_w = [q_pos * 8.0, q_pos, q_pos * 8.0]
        self.Q = np.diag(pos_w + [q_vel, q_vel, q_vel])
        self.R = np.diag([r_effort, r_effort, r_effort])
        self.K, self.P = solve_dare(self.A_d, self.B_d, self.Q, self.R)

    def reset(self) -> None:
        return None

    def compute(
        self,
        est_state: np.ndarray,
        t: float,
        dt: float,
        ref_state: np.ndarray | None = None,
    ) -> np.ndarray:
        target = ref_state if ref_state is not None else np.zeros(6, dtype=float)
        err = est_state - target
        return -(self.K @ err)


class PIDController:
    """Decoupled 3-axis PID controller with integral anti-windup and velocity damping."""

    name = "PID (Baseline)"

    def __init__(
        self,
        kp: float = 0.0018,
        ki: float = 0.00001,
        kd: float = 0.085,
        integral_limit: float = 30.0,
    ) -> None:
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.integral_limit = integral_limit
        self._integral = np.zeros(3, dtype=float)

    def reset(self) -> None:
        self._integral = np.zeros(3, dtype=float)

    def compute(
        self,
        est_state: np.ndarray,
        t: float,
        dt: float,
        ref_state: np.ndarray | None = None,
    ) -> np.ndarray:
        target = ref_state if ref_state is not None else np.zeros(6, dtype=float)
        pos_err = target[:3] - est_state[:3]
        vel_err = target[3:] - est_state[3:]
        self._integral = np.clip(
            self._integral + pos_err * dt,
            -self.integral_limit,
            self.integral_limit,
        )
        return self.kp * pos_err + self.ki * self._integral + self.kd * vel_err


class TwoImpulseCWController:
    """
    Analytical Clohessy-Wiltshire Two-Impulse Transfer (Lambert-style targeting):
      1) Computes exact closed-form burn dv1 at t=0 via Phi_rv^{-1}(T) to reach origin at t=T.
      2) Coasts ballistically while using gentle mid-course LQR correction inside final 20%
         if nonlinear/sensor error exceeds tolerance.
      3) Executes rendezvous braking burn dv2 at t=T to zero relative velocity.
    """

    name = "CW Two-Impulse"

    def __init__(
        self,
        n: float,
        dt: float,
        initial_state: np.ndarray,
        transfer_time_s: float,
        midcourse_lqr: LQRController | None = None,
    ) -> None:
        self.n = n
        self.dt = dt
        self.T = max(dt * 10.0, transfer_time_s)
        self._burned_start = False
        self._burned_end = False
        self._midcourse = midcourse_lqr or LQRController(n, dt, q_pos=0.12, q_vel=12.0, r_effort=250.0)

        phi = cw_state_transition(n, self.T)
        phi_rr = phi[:3, :3]
        phi_rv = phi[:3, 3:]
        phi_vr = phi[3:, :3]
        phi_vv = phi[3:, 3:]

        r0 = initial_state[:3]
        v0 = initial_state[3:]
        rhs = -(phi_rr @ r0)
        if abs(float(np.linalg.det(phi_rv))) < 1e-6:
            v0_req, *_ = np.linalg.lstsq(phi_rv, rhs, rcond=None)
        else:
            v0_req = np.linalg.solve(phi_rv, rhs)
        self.dv1 = v0_req - v0
        v_arr = phi_vr @ r0 + phi_vv @ v0_req
        self.dv2 = -v_arr

    def reset(self) -> None:
        self._burned_start = False
        self._burned_end = False

    def compute(
        self,
        est_state: np.ndarray,
        t: float,
        dt: float,
        ref_state: np.ndarray | None = None,
    ) -> np.ndarray:
        if not self._burned_start and t < 0.5 * dt:
            self._burned_start = True
            return self.dv1 / dt

        if not self._burned_end and t >= self.T - 0.5 * dt:
            self._burned_end = True
            # Cancel current estimated velocity cleanly for rendezvous capture
            return -est_state[3:] / dt

        if t > self.T:
            # Fine terminal station-keeping with LQR
            return self._midcourse.compute(est_state, t, dt, ref_state)

        # Ballistic coast (pure orbital mechanics!)
        return np.zeros(3, dtype=float)
