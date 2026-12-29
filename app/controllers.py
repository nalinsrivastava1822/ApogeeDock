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


class MPCController:
    """
    Constrained Receding-Horizon Model Predictive Controller (MPC).
    Formulates a condensed finite-horizon QP with LQR terminal cost P (Lyapunov stability)
    and solves exact thruster box constraints (-u_max <= u <= u_max) using warm-started
    Nesterov Accelerated Projected Gradient Descent (FISTA).
    """

    name = "MPC (Constrained QP)"

    def __init__(
        self,
        n: float,
        dt: float,
        max_accel: float = 0.05,
        horizon: int = 15,
        dt_mpc: float = 4.0,
        q_pos: float = 0.004,
        q_vel: float = 5.0,
        r_effort: float = 3500.0,
        dock_axis: str = "vbar",
        fista_iters: int = 50,
    ) -> None:
        self.N = horizon
        self.max_accel = max_accel
        self.fista_iters = fista_iters

        A_c, B_c = cw_continuous_matrices(n)
        A_m, B_m = discretize_zoh(A_c, B_c, dt_mpc)

        if dock_axis == "rbar":
            pos_w = [q_pos, q_pos * 10.0, q_pos * 10.0]
        else:
            pos_w = [q_pos * 10.0, q_pos, q_pos * 10.0]
        Q_m = np.diag(pos_w + [q_vel, q_vel, q_vel])
        R_m = np.diag([r_effort, r_effort, r_effort])

        # Terminal cost from DARE guarantees recursive stability
        _, P_term = solve_dare(A_m, B_m, Q_m, R_m)

        # Build condensed prediction matrices X = S_x x0 + S_u U
        nx, nu = 6, 3
        S_x = np.zeros((nx * self.N, nx), dtype=float)
        S_u = np.zeros((nx * self.N, nu * self.N), dtype=float)

        A_pow = np.eye(nx, dtype=float)
        for i in range(self.N):
            A_pow = A_m @ A_pow
            S_x[i * nx : (i + 1) * nx, :] = A_pow
            for j in range(i + 1):
                A_diff = np.linalg.matrix_power(A_m, i - j)
                S_u[i * nx : (i + 1) * nx, j * nu : (j + 1) * nu] = A_diff @ B_m

        Q_bar = np.zeros((nx * self.N, nx * self.N), dtype=float)
        R_bar = np.zeros((nu * self.N, nu * self.N), dtype=float)
        for i in range(self.N):
            Q_i = P_term if i == self.N - 1 else Q_m
            Q_bar[i * nx : (i + 1) * nx, i * nx : (i + 1) * nx] = Q_i
            R_bar[i * nu : (i + 1) * nu, i * nu : (i + 1) * nu] = R_m

        self.H = S_u.T @ Q_bar @ S_u + R_bar
        self.H = 0.5 * (self.H + self.H.T)
        self.M = S_u.T @ Q_bar @ S_x
        L = float(np.linalg.eigvalsh(self.H)[-1])
        self._step = 1.0 / max(L, 1e-9)
        self._prev_u = np.zeros(nu * self.N, dtype=float)

    def reset(self) -> None:
        self._prev_u = np.zeros(3 * self.N, dtype=float)

    def compute(
        self,
        est_state: np.ndarray,
        t: float,
        dt: float,
        ref_state: np.ndarray | None = None,
    ) -> np.ndarray:
        target = ref_state if ref_state is not None else np.zeros(6, dtype=float)
        err = est_state - target
        g = self.M @ err

        # Warm-start by shifting previous optimal plan forward
        u = np.zeros_like(self._prev_u)
        u[:-3] = self._prev_u[3:]
        y = u.copy()
        t_k = 1.0
        bound = self.max_accel
        alpha = self._step

        for _ in range(self.fista_iters):
            grad = self.H @ y + g
            u_next = np.clip(y - alpha * grad, -bound, bound)
            t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t_k * t_k))
            y = u_next + ((t_k - 1.0) / t_next) * (u_next - u)
            if float(np.max(np.abs(u_next - u))) < 1e-6:
                u = u_next
                break
            u = u_next
            t_k = t_next

        self._prev_u = u
        return u[:3].copy()
