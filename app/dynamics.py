from __future__ import annotations

import math
import numpy as np

from app.config import MU_EARTH


def cw_continuous_matrices(n: float) -> tuple[np.ndarray, np.ndarray]:
    """Return continuous-time Clohessy-Wiltshire (A, B) matrices for state [x, y, z, vx, vy, vz]."""
    A = np.array(
        [
            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            [3.0 * n * n, 0.0, 0.0, 0.0, 2.0 * n, 0.0],
            [0.0, 0.0, 0.0, -2.0 * n, 0.0, 0.0],
            [0.0, 0.0, -n * n, 0.0, 0.0, 0.0],
        ],
        dtype=float,
    )
    B = np.vstack([np.zeros((3, 3), dtype=float), np.eye(3, dtype=float)])
    return A, B


def _matrix_exp_taylor(M: np.ndarray, order: int = 14) -> np.ndarray:
    """Compute matrix exponential exp(M) via scaled-and-squared Taylor series."""
    norm = float(np.linalg.norm(M, ord=np.inf))
    s = max(0, int(math.ceil(math.log2(max(1.0, norm / 0.5)))))
    M_scaled = M / (2**s)

    n = M.shape[0]
    res = np.eye(n, dtype=float)
    term = np.eye(n, dtype=float)
    for k in range(1, order + 1):
        term = (term @ M_scaled) / k
        res = res + term

    for _ in range(s):
        res = res @ res
    return res


def discretize_zoh(A: np.ndarray, B: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray]:
    """Exact Zero-Order Hold discretization (A_d, B_d) via augmented matrix exponential."""
    n = A.shape[0]
    m = B.shape[1]
    aug = np.zeros((n + m, n + m), dtype=float)
    aug[:n, :n] = A * dt
    aug[:n, n:] = B * dt
    exp_aug = _matrix_exp_taylor(aug)
    return exp_aug[:n, :n], exp_aug[:n, n:]


def cw_state_transition(n: float, t: float) -> np.ndarray:
    """Closed-form analytical Clohessy-Wiltshire state transition matrix Phi(t)."""
    nt = n * t
    s = math.sin(nt)
    c = math.cos(nt)
    return np.array(
        [
            [4.0 - 3.0 * c, 0.0, 0.0, s / n, 2.0 * (1.0 - c) / n, 0.0],
            [6.0 * (s - nt), 1.0, 0.0, -2.0 * (1.0 - c) / n, (4.0 * s - 3.0 * nt) / n, 0.0],
            [0.0, 0.0, c, 0.0, 0.0, s / n],
            [3.0 * n * s, 0.0, 0.0, c, 2.0 * s, 0.0],
            [-6.0 * n * (1.0 - c), 0.0, 0.0, -2.0 * s, 4.0 * c - 3.0, 0.0],
            [0.0, 0.0, -n * s, 0.0, 0.0, c],
        ],
        dtype=float,
    )


def cw_derivative(
    state: np.ndarray,
    accel: np.ndarray,
    n: float,
    disturbance: np.ndarray | None = None,
) -> np.ndarray:
    """Linearized Clohessy-Wiltshire derivative in rotating LVLH frame."""
    x, y, z, vx, vy, vz = state
    ux, uy, uz = accel
    dx, dy, dz = disturbance if disturbance is not None else (0.0, 0.0, 0.0)
    ax = 2.0 * n * vy + 3.0 * n * n * x + ux + dx
    ay = -2.0 * n * vx + uy + dy
    az = -n * n * z + uz + dz
    return np.array([vx, vy, vz, ax, ay, az], dtype=float)


def nonlinear_lvlh_derivative(
    state: np.ndarray,
    accel: np.ndarray,
    r0: float,
    n: float,
    disturbance: np.ndarray | None = None,
) -> np.ndarray:
    """Nonlinear two-body relative motion derivative in circular target LVLH frame."""
    x, y, z, vx, vy, vz = state
    ux, uy, uz = accel
    dx, dy, dz = disturbance if disturbance is not None else (0.0, 0.0, 0.0)

    rc_x = r0 + x
    rc_norm3 = math.pow(rc_x * rc_x + y * y + z * z, 1.5)
    inv_rc3 = MU_EARTH / rc_norm3

    ax = 2.0 * n * vy + n * n * rc_x - inv_rc3 * rc_x + ux + dx
    ay = -2.0 * n * vx + n * n * y - inv_rc3 * y + uy + dy
    az = -inv_rc3 * z + uz + dz
    return np.array([vx, vy, vz, ax, ay, az], dtype=float)


def rk4_step(
    state: np.ndarray,
    accel: np.ndarray,
    dt: float,
    r0: float,
    n: float,
    model: str = "cw",
    disturbance: np.ndarray | None = None,
) -> np.ndarray:
    """Advance state by dt using classical 4th-order Runge-Kutta integration."""
    def _deriv(s: np.ndarray) -> np.ndarray:
        if model == "nonlinear":
            return nonlinear_lvlh_derivative(s, accel, r0=r0, n=n, disturbance=disturbance)
        return cw_derivative(s, accel, n=n, disturbance=disturbance)

    k1 = _deriv(state)
    k2 = _deriv(state + 0.5 * dt * k1)
    k3 = _deriv(state + 0.5 * dt * k2)
    k4 = _deriv(state + dt * k3)
    return state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
