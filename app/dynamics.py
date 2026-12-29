from __future__ import annotations

import math
import numpy as np

from app.config import MU_EARTH, R_EARTH

J2_EARTH: float = 1.08262668e-3
G0_STANDARD: float = 9.80665  # m/s^2


def j2_accel_eci(r: np.ndarray) -> np.ndarray:
    """Earth J2 oblateness gravitational perturbation acceleration in ECI frame."""
    x, y, z = float(r[0]), float(r[1]), float(r[2])
    r2 = x * x + y * y + z * z
    r_norm = math.sqrt(r2)
    z2_over_r2 = (z * z) / r2
    factor = -1.5 * J2_EARTH * MU_EARTH * (R_EARTH**2) / (r2 * r2 * r_norm)
    return np.array(
        [
            factor * x * (1.0 - 5.0 * z2_over_r2),
            factor * y * (1.0 - 5.0 * z2_over_r2),
            factor * z * (3.0 - 5.0 * z2_over_r2),
        ],
        dtype=float,
    )


def differential_j2_lvlh(
    state: np.ndarray,
    r0: float,
    inclination_deg: float = 51.6,
    arg_lat_rad: float = 0.0,
) -> np.ndarray:
    """
    Compute differential J2 acceleration (chaser - target) projected into LVLH frame.
    Maps LVLH [x=radial, y=along-track, z=cross-track] to ECI via target argument of latitude
    and inclination (ISS-like 51.6 deg by default).
    """
    inc = math.radians(inclination_deg)
    cu, su = math.cos(arg_lat_rad), math.sin(arg_lat_rad)
    ci, si = math.cos(inc), math.sin(inc)

    # Basis vectors of LVLH expressed in ECI (ascending node Omega = 0)
    r_hat = np.array([cu, su * ci, su * si], dtype=float)
    t_hat = np.array([-su, cu * ci, cu * si], dtype=float)
    n_hat = np.array([0.0, -si, ci], dtype=float)
    R_lvlh_to_eci = np.column_stack([r_hat, t_hat, n_hat])

    r_target_eci = r0 * r_hat
    r_chaser_eci = r_target_eci + R_lvlh_to_eci @ state[:3]
    da_eci = j2_accel_eci(r_chaser_eci) - j2_accel_eci(r_target_eci)
    return R_lvlh_to_eci.T @ da_eci


def atmospheric_density_kg_m3(altitude_km: float) -> float:
    """Piecewise exponential standard atmosphere density model for LEO/MEO drag."""
    if altitude_km > 1200.0:
        return 0.0
    if altitude_km >= 500.0:
        return 6.967e-13 * math.exp(-(altitude_km - 500.0) / 70.0)
    if altitude_km >= 300.0:
        return 2.418e-11 * math.exp(-(altitude_km - 300.0) / 53.6)
    return 1.225 * math.exp(-max(0.0, altitude_km) / 8.5)


def differential_drag_lvlh(
    state: np.ndarray,
    r0: float,
    n: float,
    ballistic_diff: float = 0.004,
) -> np.ndarray:
    """Differential atmospheric drag acceleration along the relative velocity vector in LVLH."""
    alt_km = (r0 + float(state[0]) - R_EARTH) / 1000.0
    rho = atmospheric_density_kg_m3(alt_km)
    if rho <= 0.0:
        return np.zeros(3, dtype=float)
    v_orb = n * r0
    v_rel = np.array([float(state[3]), v_orb + float(state[4]), float(state[5])], dtype=float)
    v_mag = float(np.linalg.norm(v_rel))
    return -0.5 * rho * ballistic_diff * v_mag * v_rel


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
    enable_j2_drag: bool = False,
    t: float = 0.0,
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

    if enable_j2_drag:
        a_j2 = differential_j2_lvlh(state, r0=r0, arg_lat_rad=n * t)
        a_drag = differential_drag_lvlh(state, r0=r0, n=n)
        ax += float(a_j2[0] + a_drag[0])
        ay += float(a_j2[1] + a_drag[1])
        az += float(a_j2[2] + a_drag[2])

    return np.array([vx, vy, vz, ax, ay, az], dtype=float)


def rk4_step(
    state: np.ndarray,
    accel: np.ndarray,
    dt: float,
    r0: float,
    n: float,
    model: str = "cw",
    disturbance: np.ndarray | None = None,
    enable_j2_drag: bool = False,
    t: float = 0.0,
) -> np.ndarray:
    """Advance state by dt using classical 4th-order Runge-Kutta integration."""
    def _deriv(s: np.ndarray, curr_t: float) -> np.ndarray:
        if model == "nonlinear":
            return nonlinear_lvlh_derivative(
                s, accel, r0=r0, n=n, disturbance=disturbance, enable_j2_drag=enable_j2_drag, t=curr_t
            )
        return cw_derivative(s, accel, n=n, disturbance=disturbance)

    k1 = _deriv(state, t)
    k2 = _deriv(state + 0.5 * dt * k1, t + 0.5 * dt)
    k3 = _deriv(state + 0.5 * dt * k2, t + 0.5 * dt)
    k4 = _deriv(state + dt * k3, t + dt)
    return state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
