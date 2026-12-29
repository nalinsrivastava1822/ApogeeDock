from __future__ import annotations

import math
import numpy as np

from app.dynamics import cw_continuous_matrices, discretize_zoh


def measurement_model(state: np.ndarray) -> np.ndarray:
    """
    Nonlinear sensor measurement vector:
      z = [range, azimuth, elevation, vx, vy, vz]
    """
    x, y, z_pos, vx, vy, vz = state
    rng = math.sqrt(max(1e-6, x * x + y * y + z_pos * z_pos))
    az = math.atan2(y, x)
    el = math.asin(max(-1.0, min(1.0, z_pos / rng)))
    return np.array([rng, az, el, vx, vy, vz], dtype=float)


def measurement_to_cartesian(z: np.ndarray) -> np.ndarray:
    """Convert raw noisy lidar/radar measurement back to Cartesian position for display."""
    rng, az, el = float(z[0]), float(z[1]), float(z[2])
    cos_el = math.cos(el)
    return np.array(
        [
            rng * cos_el * math.cos(az),
            rng * cos_el * math.sin(az),
            rng * math.sin(el),
            float(z[3]),
            float(z[4]),
            float(z[5]),
        ],
        dtype=float,
    )


def measurement_jacobian(state: np.ndarray) -> np.ndarray:
    """Analytical Jacobian H = dz/dx (6x6) for range/azimuth/elevation + velocity sensors."""
    x, y, z_pos = float(state[0]), float(state[1]), float(state[2])
    rho_xy2 = max(1e-6, x * x + y * y)
    rho_xy = math.sqrt(rho_xy2)
    r2 = max(1e-6, rho_xy2 + z_pos * z_pos)
    r = math.sqrt(r2)

    H = np.zeros((6, 6), dtype=float)
    # d(range)/d(x,y,z)
    H[0, 0] = x / r
    H[0, 1] = y / r
    H[0, 2] = z_pos / r
    # d(azimuth)/d(x,y,z)
    H[1, 0] = -y / rho_xy2
    H[1, 1] = x / rho_xy2
    # d(elevation)/d(x,y,z)
    denom = r2 * rho_xy
    H[2, 0] = -(x * z_pos) / denom
    H[2, 1] = -(y * z_pos) / denom
    H[2, 2] = rho_xy / r2
    # d(velocity)/d(velocity)
    H[3, 3] = 1.0
    H[4, 4] = 1.0
    H[5, 5] = 1.0
    return H


def _wrap_angle(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


class RelativeNavEKF:
    """Discrete-time Extended Kalman Filter for LVLH relative rendezvous navigation."""

    def __init__(
        self,
        initial_state: np.ndarray,
        n: float,
        dt: float,
        range_sigma_m: float = 0.6,
        angle_sigma_deg: float = 0.25,
        vel_sigma_ms: float = 0.025,
        process_accel_sigma: float = 0.002,
    ) -> None:
        self.x = np.array(initial_state, dtype=float).copy()
        A_c, B_c = cw_continuous_matrices(n)
        self.F, self.B = discretize_zoh(A_c, B_c, dt)

        # Initial covariance P0
        self.P = np.diag([4.0, 4.0, 4.0, 0.04, 0.04, 0.04])

        # Process noise Q from continuous white-noise acceleration mapped via B
        q_pos = 0.25 * (dt**4) * (process_accel_sigma**2)
        q_vel = (dt**2) * (process_accel_sigma**2)
        q_cov = 0.5 * (dt**3) * (process_accel_sigma**2)
        Q = np.zeros((6, 6), dtype=float)
        for i in range(3):
            Q[i, i] = q_pos
            Q[i + 3, i + 3] = q_vel
            Q[i, i + 3] = q_cov
            Q[i + 3, i] = q_cov
        self.Q = Q

        ang_rad = math.radians(max(angle_sigma_deg, 1e-4))
        rng_sig = max(range_sigma_m, 1e-4)
        vel_sig = max(vel_sigma_ms, 1e-5)
        self.R = np.diag(
            [
                rng_sig**2,
                ang_rad**2,
                ang_rad**2,
                vel_sig**2,
                vel_sig**2,
                vel_sig**2,
            ]
        )

        self.last_nis: float = 0.0
        self.rejected_count: int = 0

    def predict(self, accel_cmd: np.ndarray) -> None:
        self.x = self.F @ self.x + self.B @ accel_cmd
        self.P = self.F @ self.P @ self.F.T + self.Q

    def update(self, measurement: np.ndarray, nis_gate: float = 25.0) -> bool:
        z_pred = measurement_model(self.x)
        innovation = measurement - z_pred
        innovation[1] = _wrap_angle(float(innovation[1]))
        innovation[2] = _wrap_angle(float(innovation[2]))

        H = measurement_jacobian(self.x)
        S = H @ self.P @ H.T + self.R
        try:
            S_inv_nu = np.linalg.solve(S, innovation)
        except np.linalg.LinAlgError:
            S_inv_nu = np.linalg.pinv(S) @ innovation
        nis = float(innovation.T @ S_inv_nu)
        self.last_nis = nis

        # FDIR Chi-Squared Innovation Gate (reject corrupted sensor glitches/outliers)
        if nis_gate > 0.0 and nis > nis_gate:
            self.rejected_count += 1
            return False

        PHt = self.P @ H.T
        try:
            K = np.linalg.solve(S, PHt.T).T
        except np.linalg.LinAlgError:
            K = PHt @ np.linalg.pinv(S)

        self.x = self.x + K @ innovation
        I_KH = np.eye(6) - K @ H
        # Joseph-form covariance update for numerical stability & positive-definiteness
        self.P = I_KH @ self.P @ I_KH.T + K @ self.R @ K.T
        return True

    def update_cartesian(
        self,
        measurement: np.ndarray,
        pos_sigma_m: float = 0.06,
        vel_sigma_ms: float = 0.008,
        nis_gate: float = 25.0,
    ) -> bool:
        """Close-range optical docking sensor update (avoids spherical bearing singularity near origin)."""
        R_cart = np.diag(
            [
                pos_sigma_m**2,
                pos_sigma_m**2,
                pos_sigma_m**2,
                vel_sigma_ms**2,
                vel_sigma_ms**2,
                vel_sigma_ms**2,
            ]
        )
        innovation = measurement - self.x
        S = self.P + R_cart
        try:
            S_inv_nu = np.linalg.solve(S, innovation)
        except np.linalg.LinAlgError:
            S_inv_nu = np.linalg.pinv(S) @ innovation
        nis = float(innovation.T @ S_inv_nu)
        self.last_nis = nis
        if nis_gate > 0.0 and nis > nis_gate:
            self.rejected_count += 1
            return False

        try:
            K = np.linalg.solve(S, self.P.T).T
        except np.linalg.LinAlgError:
            K = self.P @ np.linalg.pinv(S)
        self.x = self.x + K @ innovation
        I_K = np.eye(6) - K
        self.P = I_K @ self.P @ I_K.T + K @ R_cart @ K.T
        return True

    def position_3sigma(self) -> float:
        pos_var = float(np.trace(self.P[:3, :3]))
        return 3.0 * math.sqrt(max(0.0, pos_var))


class RelativeNavUKF:
    """
    Sigma-Point Unscented Kalman Filter (Merwe scaled sigma points) for LVLH navigation.
    Propagates nonlinear spherical lidar measurements without linearizing via a Jacobian.
    """

    def __init__(
        self,
        initial_state: np.ndarray,
        n: float,
        dt: float,
        range_sigma_m: float = 0.6,
        angle_sigma_deg: float = 0.25,
        vel_sigma_ms: float = 0.025,
        process_accel_sigma: float = 0.002,
    ) -> None:
        self.x = np.array(initial_state, dtype=float).copy()
        A_c, B_c = cw_continuous_matrices(n)
        self.F, self.B = discretize_zoh(A_c, B_c, dt)
        self.P = np.diag([4.0, 4.0, 4.0, 0.04, 0.04, 0.04])

        q_pos = 0.25 * (dt**4) * (process_accel_sigma**2)
        q_vel = (dt**2) * (process_accel_sigma**2)
        q_cov = 0.5 * (dt**3) * (process_accel_sigma**2)
        Q = np.zeros((6, 6), dtype=float)
        for i in range(3):
            Q[i, i] = q_pos
            Q[i + 3, i + 3] = q_vel
            Q[i, i + 3] = q_cov
            Q[i + 3, i] = q_cov
        self.Q = Q

        ang_rad = math.radians(max(angle_sigma_deg, 1e-4))
        rng_sig = max(range_sigma_m, 1e-4)
        vel_sig = max(vel_sigma_ms, 1e-5)
        self.R = np.diag([rng_sig**2, ang_rad**2, ang_rad**2, vel_sig**2, vel_sig**2, vel_sig**2])

        # Merwe scaled sigma-point weights (dim=6)
        dim = 6
        alpha = 0.3
        beta = 2.0
        kappa = 0.0
        lam = alpha * alpha * (dim + kappa) - dim
        self._gamma = math.sqrt(dim + lam)
        self._Wm = np.full(2 * dim + 1, 0.5 / (dim + lam))
        self._Wc = np.full(2 * dim + 1, 0.5 / (dim + lam))
        self._Wm[0] = lam / (dim + lam)
        self._Wc[0] = lam / (dim + lam) + (1.0 - alpha * alpha + beta)
        self.last_nis: float = 0.0
        self.rejected_count: int = 0

    def _sigma_points(self) -> np.ndarray:
        dim = 6
        P_sym = 0.5 * (self.P + self.P.T) + 1e-9 * np.eye(dim)
        try:
            sqrtP = np.linalg.cholesky(P_sym)
        except np.linalg.LinAlgError:
            vals, vecs = np.linalg.eigh(P_sym)
            vals = np.maximum(vals, 1e-9)
            sqrtP = vecs @ np.diag(np.sqrt(vals))
        sigmas = np.zeros((2 * dim + 1, dim), dtype=float)
        sigmas[0] = self.x
        scaled = self._gamma * sqrtP
        for i in range(dim):
            sigmas[i + 1] = self.x + scaled[:, i]
            sigmas[dim + i + 1] = self.x - scaled[:, i]
        return sigmas

    def predict(self, accel_cmd: np.ndarray) -> None:
        self.x = self.F @ self.x + self.B @ accel_cmd
        self.P = 0.5 * (self.F @ self.P @ self.F.T + (self.F @ self.P @ self.F.T).T) + self.Q

    def update(self, measurement: np.ndarray, nis_gate: float = 25.0) -> bool:
        sigmas = self._sigma_points()
        Z = np.array([measurement_model(s) for s in sigmas], dtype=float)
        # Circular mean alignment for azimuth/elevation angles
        z0 = Z[0]
        for k in range(1, len(Z)):
            Z[k, 1] = z0[1] + _wrap_angle(float(Z[k, 1] - z0[1]))
            Z[k, 2] = z0[2] + _wrap_angle(float(Z[k, 2] - z0[2]))
        z_mean = self._Wm @ Z

        innovation = measurement - z_mean
        innovation[1] = _wrap_angle(float(innovation[1]))
        innovation[2] = _wrap_angle(float(innovation[2]))

        S = self.R.copy()
        Pxz = np.zeros((6, 6), dtype=float)
        for k in range(len(Z)):
            dz = Z[k] - z_mean
            dz[1] = _wrap_angle(float(dz[1]))
            dz[2] = _wrap_angle(float(dz[2]))
            dx = sigmas[k] - self.x
            S += self._Wc[k] * np.outer(dz, dz)
            Pxz += self._Wc[k] * np.outer(dx, dz)

        S = 0.5 * (S + S.T)
        try:
            S_inv_nu = np.linalg.solve(S, innovation)
        except np.linalg.LinAlgError:
            S_inv_nu = np.linalg.pinv(S) @ innovation
        nis = float(innovation.T @ S_inv_nu)
        self.last_nis = nis
        if nis_gate > 0.0 and nis > nis_gate:
            self.rejected_count += 1
            return False

        try:
            K = np.linalg.solve(S, Pxz.T).T
        except np.linalg.LinAlgError:
            K = Pxz @ np.linalg.pinv(S)

        self.x = self.x + K @ innovation
        self.P = self.P - K @ S @ K.T
        self.P = 0.5 * (self.P + self.P.T)
        return True

    def update_cartesian(
        self,
        measurement: np.ndarray,
        pos_sigma_m: float = 0.06,
        vel_sigma_ms: float = 0.008,
        nis_gate: float = 25.0,
    ) -> bool:
        R_cart = np.diag([pos_sigma_m**2] * 3 + [vel_sigma_ms**2] * 3)
        innovation = measurement - self.x
        S = self.P + R_cart
        try:
            S_inv_nu = np.linalg.solve(S, innovation)
        except np.linalg.LinAlgError:
            S_inv_nu = np.linalg.pinv(S) @ innovation
        nis = float(innovation.T @ S_inv_nu)
        self.last_nis = nis
        if nis_gate > 0.0 and nis > nis_gate:
            self.rejected_count += 1
            return False

        try:
            K = np.linalg.solve(S, self.P.T).T
        except np.linalg.LinAlgError:
            K = self.P @ np.linalg.pinv(S)
        self.x = self.x + K @ innovation
        I_K = np.eye(6) - K
        self.P = I_K @ self.P @ I_K.T + K @ R_cart @ K.T
        return True

    def position_3sigma(self) -> float:
        pos_var = float(np.trace(self.P[:3, :3]))
        return 3.0 * math.sqrt(max(0.0, pos_var))
