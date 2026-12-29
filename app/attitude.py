from __future__ import annotations

import math
import numpy as np


def quat_normalize(q: np.ndarray) -> np.ndarray:
    """Return unit-length quaternion [qw, qx, qy, qz]."""
    norm = float(np.linalg.norm(q))
    if norm < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
    return np.asarray(q, dtype=float) / norm


def quat_conjugate(q: np.ndarray) -> np.ndarray:
    """Inverse of a unit quaternion."""
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=float)


def quat_multiply(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product q1 ⊗ q2 for scalar-first quaternions [w, x, y, z]."""
    w1, x1, y1, z1 = float(q1[0]), float(q1[1]), float(q1[2]), float(q1[3])
    w2, x2, y2, z2 = float(q2[0]), float(q2[1]), float(q2[2]), float(q2[3])
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=float,
    )


def quat_error(q_target: np.ndarray, q_curr: np.ndarray) -> np.ndarray:
    """
    Shortest-path attitude error quaternion q_err = q_target^{-1} ⊗ q_curr.
    Flips sign when qw < 0 to prevent the 360-degree unwinding phenomenon.
    """
    q_err = quat_multiply(quat_conjugate(quat_normalize(q_target)), quat_normalize(q_curr))
    if q_err[0] < 0.0:
        q_err = -q_err
    return q_err


def quat_error_angle_deg(q_target: np.ndarray, q_curr: np.ndarray) -> float:
    """Geodesic angular error (degrees) between current and target attitude."""
    q_err = quat_error(q_target, q_curr)
    cw = max(-1.0, min(1.0, abs(float(q_err[0]))))
    return math.degrees(2.0 * math.acos(cw))


def euler_to_quat(roll_deg: float = 0.0, pitch_deg: float = 0.0, yaw_deg: float = 0.0) -> np.ndarray:
    """ZYX (yaw-pitch-roll) intrinsic Euler angles in degrees to scalar-first unit quaternion."""
    r = math.radians(roll_deg) * 0.5
    p = math.radians(pitch_deg) * 0.5
    y = math.radians(yaw_deg) * 0.5
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    return quat_normalize(
        np.array(
            [
                cr * cp * cy + sr * sp * sy,
                sr * cp * cy - cr * sp * sy,
                cr * sp * cy + sr * cp * sy,
                cr * cp * sy - sr * sp * cy,
            ],
            dtype=float,
        )
    )


def quat_to_yaw_deg(q: np.ndarray) -> float:
    """Extract yaw angle around LVLH cross-track (+z) axis in degrees."""
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return math.degrees(math.atan2(siny_cosp, cosy_cosp))


def quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    """Convert unit quaternion (body -> LVLH) into a 3x3 direction cosine matrix."""
    w, x, y, z = quat_normalize(q)
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=float,
    )


def attitude_derivative(
    att_state: np.ndarray,
    torque_nm: np.ndarray,
    inertia: np.ndarray,
    inv_inertia: np.ndarray,
) -> np.ndarray:
    """
    7-state rigid-body rotational derivative for [qw, qx, qy, qz, wx, wy, wz]:
      q_dot = 0.5 * q ⊗ [0, omega]
      I * omega_dot = tau - omega × (I * omega)
    """
    q = quat_normalize(att_state[:4])
    omega = att_state[4:7]
    omega_quat = np.array([0.0, omega[0], omega[1], omega[2]], dtype=float)
    q_dot = 0.5 * quat_multiply(q, omega_quat)
    gyro = np.cross(omega, inertia @ omega)
    omega_dot = inv_inertia @ (torque_nm - gyro)
    return np.concatenate([q_dot, omega_dot])


def rk4_attitude_step(
    att_state: np.ndarray,
    torque_nm: np.ndarray,
    dt: float,
    inertia: np.ndarray,
    inv_inertia: np.ndarray,
) -> np.ndarray:
    """Integrate quaternion attitude and body angular rates via RK4 with unit-norm projection."""
    k1 = attitude_derivative(att_state, torque_nm, inertia, inv_inertia)
    k2 = attitude_derivative(att_state + 0.5 * dt * k1, torque_nm, inertia, inv_inertia)
    k3 = attitude_derivative(att_state + 0.5 * dt * k2, torque_nm, inertia, inv_inertia)
    k4 = attitude_derivative(att_state + dt * k3, torque_nm, inertia, inv_inertia)
    nxt = att_state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    nxt[:4] = quat_normalize(nxt[:4])
    return nxt


class AttitudeController:
    """
    Quaternion error PD reaction-wheel / CMG attitude controller with gyroscopic
    feed-forward decoupling and torque saturation (shortest-path, unwinding-free).
    """

    def __init__(
        self,
        inertia_diag: tuple[float, float, float] = (4200.0, 6800.0, 7400.0),
        max_torque_nm: float = 12.0,
        omega_n: float = 0.14,
        zeta: float = 0.92,
    ) -> None:
        self.inertia = np.diag(np.array(inertia_diag, dtype=float))
        self.inv_inertia = np.diag(1.0 / np.array(inertia_diag, dtype=float))
        self.max_torque_nm = max_torque_nm
        # Per-axis critically damped PD gains scaled by principal inertia
        diag = np.array(inertia_diag, dtype=float)
        self.kp = 2.0 * (omega_n**2) * diag
        self.kd = 2.0 * zeta * omega_n * diag

    def compute(
        self,
        q_est: np.ndarray,
        omega_est: np.ndarray,
        q_target: np.ndarray,
    ) -> tuple[np.ndarray, bool]:
        q_err = quat_error(q_target, q_est)
        gyro_ff = np.cross(omega_est, self.inertia @ omega_est)
        tau_raw = -self.kp * q_err[1:4] - self.kd * omega_est + gyro_ff
        saturated = bool(np.any(np.abs(tau_raw) > self.max_torque_nm + 1e-12))
        tau_cmd = np.clip(tau_raw, -self.max_torque_nm, self.max_torque_nm)
        return tau_cmd, saturated


class RCSThrusterMixer:
    """
    Models a redundant 12-jet body-frame RCS thruster pod (2 opposing jets per ±axis).
    Supports:
      - Fault allocation: redistributes demand to healthy redundant jets when a jet fails.
      - Minimum Impulse Bit (MIB) PWM deadband quantization (realistic pulsed thruster firing).
    """

    def __init__(self, mib_accel: float = 0.0005, max_accel_per_axis: float = 0.05) -> None:
        self.mib_accel = mib_accel
        self.max_accel_per_axis = max_accel_per_axis
        # Jet health factors for [+X1, +X2, -X1, -X2, +Y1, +Y2, -Y1, -Y2, +Z1, +Z2, -Z1, -Z2]
        self.health = np.ones(12, dtype=float)
        self.pulse_count = 0

    def inject_fault(self, jet_indices: tuple[int, ...] = (0, 4)) -> None:
        """Disable specified redundant RCS jets (0..11) to simulate stuck-closed valves."""
        for idx in jet_indices:
            if 0 <= idx < 12:
                self.health[idx] = 0.0

    def clear_faults(self) -> None:
        self.health[:] = 1.0

    def allocate(
        self,
        u_lvlh_cmd: np.ndarray,
        q_body_to_lvlh: np.ndarray,
        enable_mib: bool = False,
        max_accel_cap: float | None = None,
    ) -> tuple[np.ndarray, int]:
        """
        Convert desired LVLH acceleration into body-frame RCS jet firings, apply thruster
        health and optional MIB quantization, and return realized LVLH acceleration + pulses.
        """
        cap = self.max_accel_per_axis if max_accel_cap is None else max_accel_cap
        R_b2l = quat_to_rotmat(q_body_to_lvlh)
        u_body_des = R_b2l.T @ u_lvlh_cmd

        u_body_real = np.zeros(3, dtype=float)
        pulses_step = 0
        for axis in range(3):
            demand = float(u_body_des[axis])
            if abs(demand) < 1e-12:
                continue
            if enable_mib:
                # Deadband + quantized discrete valve firing
                if abs(demand) < 0.5 * self.mib_accel:
                    demand = 0.0
                else:
                    demand = round(demand / self.mib_accel) * self.mib_accel
                    pulses_step += 1
            elif abs(demand) > 1e-5:
                pulses_step += 1

            pos_idx = axis * 4
            neg_idx = axis * 4 + 2
            if demand > 0.0:
                eff = 0.5 * float(self.health[pos_idx] + self.health[pos_idx + 1])
                max_avail = cap * eff
                real = min(demand, max_avail) if eff > 0.0 else 0.0
            elif demand < 0.0:
                eff = 0.5 * float(self.health[neg_idx] + self.health[neg_idx + 1])
                max_avail = cap * eff
                real = -min(abs(demand), max_avail) if eff > 0.0 else 0.0
            else:
                real = 0.0
            u_body_real[axis] = real

        self.pulse_count += pulses_step
        return R_b2l @ u_body_real, pulses_step
