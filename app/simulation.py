from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from app.attitude import (
    AttitudeController,
    RCSThrusterMixer,
    euler_to_quat,
    quat_error_angle_deg,
    quat_normalize,
    quat_to_yaw_deg,
    rk4_attitude_step,
)
from app.config import ORBIT_PRESETS, SCENARIO_PRESETS
from app.controllers import LQRController, MPCController, PIDController, TwoImpulseCWController
from app.dynamics import G0_STANDARD, rk4_step
from app.estimators import RelativeNavEKF, RelativeNavUKF, measurement_model, measurement_to_cartesian
from app.safety import clamp_thrust, evaluate_safety


@dataclass
class SimulationConfig:
    scenario_key: str = "vbar_approach"
    orbit_key: str = "iss_leo"
    controller_type: str = "lqr"  # lqr | mpc | pid | two_impulse
    dynamics_model: str = "nonlinear"  # cw | nonlinear
    estimator_type: str = "ekf"  # ekf | ukf
    enable_j2_drag: bool = False
    inject_glitches: bool = False
    enable_6dof: bool = True
    enable_flight_modes: bool = False
    inject_dropout: bool = False
    inject_rcs_fault: bool = False
    inject_abort: bool = False
    nis_gate: float = 25.0
    initial_state: list[float] | None = None
    duration_s: float | None = None
    dt_s: float | None = None
    max_accel: float | None = None
    range_sigma_m: float = 0.6
    angle_sigma_deg: float = 0.25
    vel_sigma_ms: float = 0.025
    disturbance_accel: float = 0.0
    q_pos: float = 0.0025
    q_vel: float = 4.2
    r_effort: float = 6000.0
    kp: float = 0.0018
    ki: float = 0.00001
    kd: float = 0.085
    thruster_scale: float = 1.0
    dry_mass_kg: float = 4500.0
    initial_propellant_kg: float = 250.0
    isp_s: float = 220.0
    use_ekf: bool = True
    seed: int = 42


def _resolve_params(cfg: SimulationConfig) -> dict[str, Any]:
    scen = SCENARIO_PRESETS.get(cfg.scenario_key, SCENARIO_PRESETS["vbar_approach"])
    orbit_key = cfg.orbit_key if cfg.orbit_key in ORBIT_PRESETS else scen.orbit_key
    orbit = ORBIT_PRESETS[orbit_key]
    init = np.array(cfg.initial_state if cfg.initial_state is not None else scen.initial_state, dtype=float)
    dock_axis = "rbar" if cfg.scenario_key == "rbar_flyaround" else "vbar"
    return {
        "scenario": scen,
        "orbit": orbit,
        "initial_state": init,
        "duration_s": float(cfg.duration_s if cfg.duration_s is not None else scen.duration_s),
        "dt_s": float(cfg.dt_s if cfg.dt_s is not None else scen.dt_s),
        "max_accel": float(cfg.max_accel if cfg.max_accel is not None else scen.max_accel),
        "dock_axis": dock_axis,
    }


def _build_controller(
    cfg: SimulationConfig,
    n: float,
    dt: float,
    init_state: np.ndarray,
    duration_s: float,
    max_accel: float,
    dock_axis: str = "vbar",
):
    ctype = cfg.controller_type.lower()
    if ctype == "mpc":
        return MPCController(n=n, dt=dt, max_accel=max_accel, dock_axis=dock_axis)
    if ctype == "pid":
        return PIDController(kp=cfg.kp, ki=cfg.ki, kd=cfg.kd)
    if ctype == "two_impulse":
        return TwoImpulseCWController(n=n, dt=dt, initial_state=init_state, transfer_time_s=0.82 * duration_s)
    return LQRController(n=n, dt=dt, q_pos=cfg.q_pos, q_vel=cfg.q_vel, r_effort=cfg.r_effort, dock_axis=dock_axis)


def _build_estimator(cfg: SimulationConfig, init_est: np.ndarray, n: float, dt: float):
    if cfg.estimator_type.lower() == "ukf":
        return RelativeNavUKF(
            initial_state=init_est,
            n=n,
            dt=dt,
            range_sigma_m=cfg.range_sigma_m,
            angle_sigma_deg=cfg.angle_sigma_deg,
            vel_sigma_ms=cfg.vel_sigma_ms,
        )
    return RelativeNavEKF(
        initial_state=init_est,
        n=n,
        dt=dt,
        range_sigma_m=cfg.range_sigma_m,
        angle_sigma_deg=cfg.angle_sigma_deg,
        vel_sigma_ms=cfg.vel_sigma_ms,
    )


def _axis_waypoint(dist_m: float, dock_axis: str) -> np.ndarray:
    if dock_axis == "rbar":
        return np.array([-dist_m, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=float)
    return np.array([0.0, -dist_m, 0.0, 0.0, 0.0, 0.0], dtype=float)


def _cam_abort_target(dock_axis: str) -> np.ndarray:
    if dock_axis == "rbar":
        return np.array([-170.0, -110.0, 20.0, 0.0, -0.05, 0.0], dtype=float)
    return np.array([85.0, -210.0, 20.0, 0.02, -0.08, 0.0], dtype=float)


def run_simulation(cfg: SimulationConfig, include_history: bool = True) -> dict[str, Any]:
    """Run a fixed-timestep closed-loop 6-DOF spacecraft rendezvous simulation."""
    params = _resolve_params(cfg)
    scen = params["scenario"]
    orbit = params["orbit"]
    r0 = orbit.radius_m
    n = orbit.mean_motion
    dt = params["dt_s"]
    duration_s = params["duration_s"]
    max_accel = params["max_accel"]
    dock_axis = params["dock_axis"]

    rng = np.random.default_rng(cfg.seed)
    x_true = params["initial_state"].copy()
    ang_rad = math.radians(cfg.angle_sigma_deg)
    meas_sigmas = np.array(
        [
            cfg.range_sigma_m,
            ang_rad,
            ang_rad,
            cfg.vel_sigma_ms,
            cfg.vel_sigma_ms,
            cfg.vel_sigma_ms,
        ],
        dtype=float,
    )

    init_est = x_true + rng.normal(0.0, [0.5, 0.5, 0.5, 0.01, 0.01, 0.01])
    estimator = _build_estimator(cfg, init_est=init_est, n=n, dt=dt)
    controller = _build_controller(
        cfg, n=n, dt=dt, init_state=x_true, duration_s=duration_s, max_accel=max_accel, dock_axis=dock_axis
    )
    att_ctrl = AttitudeController()
    rcs_mixer = RCSThrusterMixer(mib_accel=0.0005, max_accel_per_axis=max_accel)

    # Initial spacecraft attitude (6-DOF docking port starts misaligned & tumbling gently)
    q_target = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
    if cfg.enable_6dof:
        q_init = euler_to_quat(roll_deg=9.0, pitch_deg=-14.0, yaw_deg=28.0)
        omega_init = np.radians([0.6, -0.4, 0.9])
    else:
        q_init = q_target.copy()
        omega_init = np.zeros(3, dtype=float)
    att_state = np.concatenate([q_init, omega_init])

    steps = max(1, int(round(duration_s / dt)))
    delta_v = 0.0
    curr_mass = cfg.dry_mass_kg + cfg.initial_propellant_kg
    prop_used_kg = 0.0
    sat_steps = 0
    corridor_violations = 0
    ekf_sq_err_sum = 0.0
    raw_sq_err_sum = 0.0
    docked_time_s: float | None = None
    glitch_steps = {45, 110, 185, 260} if cfg.inject_glitches else set()
    dropout_steps = 0
    rcs_fault_active = False
    cam_triggered = False
    min_post_abort_range_m: float | None = None

    # Autonomous multi-hold-point flight sequencer
    hp1 = _axis_waypoint(120.0, dock_axis)
    hp2 = _axis_waypoint(30.0, dock_axis)
    cam_target = _cam_abort_target(dock_axis)
    flight_mode = "FAR_APPROACH" if cfg.enable_flight_modes else "FINAL_APPROACH"
    modes_visited: list[str] = [flight_mode]
    hold_timer_s = 0.0
    hold_count = 0
    history: list[dict[str, Any]] = []

    def _transition(new_mode: str) -> None:
        nonlocal flight_mode, hold_timer_s, hold_count
        if new_mode != flight_mode:
            flight_mode = new_mode
            hold_timer_s = 0.0
            if new_mode not in modes_visited:
                modes_visited.append(new_mode)
            if new_mode in {"HOLD_1", "HOLD_2"}:
                hold_count += 1

    # Dropout window (solar blinding / plume impingement blackout)
    dropout_start_s = 0.32 * duration_s
    dropout_end_s = dropout_start_s + min(35.0, 0.10 * duration_s)
    fault_start_s = 0.24 * duration_s

    for step in range(steps + 1):
        t = step * dt
        is_glitch = step in glitch_steps
        is_dropout = bool(cfg.inject_dropout and (dropout_start_s <= t <= dropout_end_s))
        if is_dropout:
            dropout_steps += 1

        if cfg.inject_rcs_fault and not rcs_fault_active and t >= fault_start_s:
            rcs_fault_active = True
            # Fail one redundant jet on +X and +Y body banks (50% bank authority loss)
            rcs_mixer.inject_fault((0, 4))

        true_range = float(np.linalg.norm(x_true[:3]))

        if true_range < 8.0:
            opt_sigmas = np.array([0.06, 0.06, 0.06, 0.008, 0.008, 0.008], dtype=float)
            raw_cart = x_true + rng.normal(0.0, opt_sigmas)
            if is_glitch and not is_dropout:
                raw_cart[0] += 8.0
            if step > 0 and cfg.use_ekf and not is_dropout:
                estimator.update_cartesian(
                    raw_cart, pos_sigma_m=0.06, vel_sigma_ms=0.008, nis_gate=cfg.nis_gate
                )
        else:
            z_meas = measurement_model(x_true) + rng.normal(0.0, meas_sigmas)
            if is_glitch and not is_dropout:
                z_meas[0] += 35.0  # simulated corrupted lidar range spike
            if step > 0 and cfg.use_ekf and not is_dropout:
                estimator.update(z_meas, nis_gate=cfg.nis_gate)
            raw_cart = measurement_to_cartesian(z_meas)

        if is_dropout and cfg.use_ekf:
            x_est = estimator.x.copy()
            # Keep raw_cart at last predicted position during blackout (sensor offline)
            raw_cart_display = x_est
        else:
            x_est = estimator.x.copy() if cfg.use_ekf else raw_cart
            raw_cart_display = raw_cart

        ekf_pos_err = float(np.linalg.norm(x_est[:3] - x_true[:3]))
        raw_pos_err = float(np.linalg.norm(raw_cart[:3] - x_true[:3]))
        ekf_sq_err_sum += ekf_pos_err * ekf_pos_err
        raw_sq_err_sum += raw_pos_err * raw_pos_err

        safety = evaluate_safety(x_true[:3], dock_axis=dock_axis, kos_radius_m=scen.kos_radius_m)
        if safety["corridor_violation"] and not cam_triggered:
            corridor_violations += 1

        # Trigger autonomous Collision Avoidance Maneuver (CAM) abort if enabled
        if cfg.inject_abort and not cam_triggered and (true_range < 55.0 or t >= 0.36 * duration_s):
            cam_triggered = True
            _transition("ABORT_CAM")
        if cam_triggered:
            min_post_abort_range_m = (
                true_range if min_post_abort_range_m is None else min(min_post_abort_range_m, true_range)
            )

        # Determine active guidance waypoint from flight-mode state machine
        ref_state: np.ndarray | None = None
        if cam_triggered:
            ref_state = cam_target
        elif cfg.enable_flight_modes and cfg.controller_type != "two_impulse":
            if flight_mode == "FAR_APPROACH":
                ref_state = hp1
                if float(np.linalg.norm(x_est[:3] - hp1[:3])) < 8.0:
                    _transition("HOLD_1")
            elif flight_mode == "HOLD_1":
                ref_state = hp1
                hold_timer_s += dt
                if hold_timer_s >= 18.0:
                    _transition("CORRIDOR_ENTRY")
            elif flight_mode == "CORRIDOR_ENTRY":
                ref_state = hp2
                if float(np.linalg.norm(x_est[:3] - hp2[:3])) < 5.0:
                    _transition("HOLD_2")
            elif flight_mode == "HOLD_2":
                ref_state = hp2
                hold_timer_s += dt
                if hold_timer_s >= 10.0:
                    _transition("FINAL_APPROACH")
            elif flight_mode in {"FINAL_APPROACH", "CAPTURE"}:
                ref_state = np.zeros(6, dtype=float)

        # 6-DOF Attitude sensor reading & torque control
        if cfg.enable_6dof:
            q_meas = quat_normalize(att_state[:4] + rng.normal(0.0, 0.0005, size=4))
            omega_meas = att_state[4:7] + rng.normal(0.0, math.radians(0.02), size=3)
            tau_cmd, _att_sat = att_ctrl.compute(q_meas, omega_meas, q_target)
            att_err_deg = quat_error_angle_deg(q_target, att_state[:4])
            omega_deg_s = math.degrees(float(np.linalg.norm(att_state[4:7])))
            yaw_deg = quat_to_yaw_deg(att_state[:4])
        else:
            tau_cmd = np.zeros(3, dtype=float)
            att_err_deg = 0.0
            omega_deg_s = 0.0
            yaw_deg = 0.0

        # Translation guidance & RCS thruster allocation
        if cam_triggered:
            # Emergency CAM safe-retreat burn (uses feedback controller toward safe drift ellipse)
            err_cam = cam_target[:3] - x_est[:3]
            vel_cam = cam_target[3:] - x_est[3:]
            raw_u = 0.006 * err_cam + 0.14 * vel_cam
        else:
            raw_u = controller.compute(x_est, t=t, dt=dt, ref_state=ref_state)

        step_cap = max_accel if cfg.controller_type != "two_impulse" else max(max_accel, 5.0)
        u_cmd, saturated = clamp_thrust(raw_u, step_cap)
        if saturated:
            sat_steps += 1

        # Apply RCS thruster allocation / fault / MIB quantization when active
        if cfg.inject_rcs_fault and cfg.controller_type != "two_impulse":
            u_realized, _ = rcs_mixer.allocate(
                u_cmd, att_state[:4], enable_mib=True, max_accel_cap=step_cap
            )
        else:
            u_realized = u_cmd

        pos_norm = float(np.linalg.norm(x_true[:3]))
        vel_norm = float(np.linalg.norm(x_true[3:]))
        range_rate = float(np.dot(x_true[:3], x_true[3:]) / max(pos_norm, 1e-6))

        att_ok = (not cfg.enable_6dof) or (att_err_deg <= 5.0 and omega_deg_s <= 0.5)
        if (
            not cam_triggered
            and docked_time_s is None
            and pos_norm <= scen.dock_pos_tol_m
            and vel_norm <= scen.dock_vel_tol_ms
            and att_ok
        ):
            docked_time_s = t
            if cfg.enable_flight_modes:
                _transition("CAPTURE")

        if include_history:
            history.append(
                {
                    "t": round(t, 2),
                    "x": round(float(x_true[0]), 3),
                    "y": round(float(x_true[1]), 3),
                    "z": round(float(x_true[2]), 3),
                    "vx": round(float(x_true[3]), 4),
                    "vy": round(float(x_true[4]), 4),
                    "vz": round(float(x_true[5]), 4),
                    "est_x": round(float(x_est[0]), 3),
                    "est_y": round(float(x_est[1]), 3),
                    "est_z": round(float(x_est[2]), 3),
                    "raw_x": round(float(raw_cart_display[0]), 3),
                    "raw_y": round(float(raw_cart_display[1]), 3),
                    "raw_z": round(float(raw_cart_display[2]), 3),
                    "ux": round(float(u_realized[0]), 5),
                    "uy": round(float(u_realized[1]), 5),
                    "uz": round(float(u_realized[2]), 5),
                    "range_m": round(pos_norm, 3),
                    "range_rate_ms": round(range_rate, 4),
                    "speed_ms": round(vel_norm, 4),
                    "delta_v": round(delta_v, 4),
                    "propellant_used_kg": round(prop_used_kg, 3),
                    "ekf_err_m": round(ekf_pos_err, 3),
                    "sigma3_m": round(estimator.position_3sigma(), 3),
                    "nis": round(float(estimator.last_nis), 2),
                    "glitch_injected": is_glitch,
                    "sensor_dropout": is_dropout,
                    "rcs_fault_active": rcs_fault_active,
                    "flight_mode": flight_mode,
                    "att_err_deg": round(att_err_deg, 3),
                    "omega_deg_s": round(omega_deg_s, 3),
                    "yaw_deg": round(yaw_deg, 2),
                    "torque_nm": round(float(np.linalg.norm(tau_cmd)), 3),
                    "in_corridor": safety["in_corridor"],
                }
            )

        if step < steps:
            u_actual = u_realized * cfg.thruster_scale
            dist = rng.normal(0.0, cfg.disturbance_accel, size=3) if cfg.disturbance_accel > 0.0 else None
            x_true = rk4_step(
                x_true,
                u_actual,
                dt=dt,
                r0=r0,
                n=n,
                model=cfg.dynamics_model,
                disturbance=dist,
                enable_j2_drag=cfg.enable_j2_drag,
                t=t,
            )
            if cfg.enable_6dof:
                att_state = rk4_attitude_step(
                    att_state, tau_cmd, dt=dt, inertia=att_ctrl.inertia, inv_inertia=att_ctrl.inv_inertia
                )
            step_dv = float(np.linalg.norm(u_realized)) * dt
            delta_v += step_dv
            # Tsiolkovsky rocket equation propellant mass depletion
            next_mass = curr_mass * math.exp(-step_dv / (cfg.isp_s * G0_STANDARD))
            prop_used_kg += max(0.0, curr_mass - next_mass)
            curr_mass = max(cfg.dry_mass_kg, next_mass)
            if cfg.use_ekf:
                estimator.predict(u_cmd)

    final_pos_err = float(np.linalg.norm(x_true[:3]))
    final_vel_err = float(np.linalg.norm(x_true[3:]))
    final_att_err_deg = quat_error_angle_deg(q_target, att_state[:4]) if cfg.enable_6dof else 0.0
    final_omega_deg_s = math.degrees(float(np.linalg.norm(att_state[4:7]))) if cfg.enable_6dof else 0.0
    attitude_locked = (not cfg.enable_6dof) or (final_att_err_deg <= 5.0 and final_omega_deg_s <= 0.5)
    docked = (
        not cam_triggered
        and final_pos_err <= max(scen.dock_pos_tol_m, 1.5)
        and final_vel_err <= max(scen.dock_vel_tol_ms, 0.15)
        and attitude_locked
    )
    n_pts = steps + 1
    ekf_rmse = math.sqrt(ekf_sq_err_sum / n_pts)
    raw_rmse = math.sqrt(raw_sq_err_sum / n_pts)
    noise_reduction_pct = ((raw_rmse - ekf_rmse) / raw_rmse * 100.0) if raw_rmse > 1e-9 else 0.0

    summary = {
        "controller": controller.name,
        "controller_type": cfg.controller_type,
        "estimator_type": cfg.estimator_type.upper() if cfg.use_ekf else "NONE",
        "scenario_key": scen.key,
        "orbit_name": orbit.name,
        "dynamics_model": cfg.dynamics_model,
        "j2_drag_enabled": cfg.enable_j2_drag,
        "enable_6dof": cfg.enable_6dof,
        "enable_flight_modes": cfg.enable_flight_modes,
        "duration_s": duration_s,
        "docked": docked,
        "docked_time_s": round(docked_time_s, 1) if docked_time_s is not None else None,
        "final_pos_error_m": round(final_pos_err, 4),
        "final_vel_error_ms": round(final_vel_err, 4),
        "final_att_err_deg": round(final_att_err_deg, 3),
        "final_omega_deg_s": round(final_omega_deg_s, 3),
        "attitude_locked": attitude_locked,
        "flight_modes_visited": modes_visited,
        "hold_count": hold_count,
        "dropout_steps": dropout_steps,
        "rcs_fault_injected": rcs_fault_active,
        "mib_pulses": rcs_mixer.pulse_count,
        "aborted_cam": cam_triggered,
        "min_post_abort_range_m": round(min_post_abort_range_m, 2) if min_post_abort_range_m is not None else None,
        "total_delta_v_ms": round(delta_v, 4),
        "propellant_used_kg": round(prop_used_kg, 3),
        "ekf_rmse_m": round(ekf_rmse, 4),
        "raw_sensor_rmse_m": round(raw_rmse, 4),
        "noise_reduction_pct": round(noise_reduction_pct, 1),
        "nis_rejected_count": estimator.rejected_count,
        "corridor_violation_steps": corridor_violations,
        "saturation_pct": round(sat_steps / n_pts * 100.0, 1),
        "kos_radius_m": scen.kos_radius_m,
        "dock_axis": dock_axis,
        "final_x": round(float(x_true[0]), 4),
        "final_y": round(float(x_true[1]), 4),
        "final_z": round(float(x_true[2]), 4),
    }
    return {"summary": summary, "history": history}


def compare_controllers(base_cfg: SimulationConfig) -> dict[str, Any]:
    """Run MPC, LQR, PID, and Two-Impulse CW controllers identically on the same scenario."""
    order = ("mpc", "lqr", "pid", "two_impulse")
    results: dict[str, Any] = {}
    for ctype in order:
        cfg = SimulationConfig(**{**base_cfg.__dict__, "controller_type": ctype})
        results[ctype] = run_simulation(cfg, include_history=True)
    return {
        "scenario_key": base_cfg.scenario_key,
        "comparisons": [results[k]["summary"] for k in order],
        "trajectories": {k: results[k]["history"] for k in order},
    }


def run_monte_carlo(
    base_cfg: SimulationConfig,
    trials: int = 80,
    pos_disp_m: float = 12.0,
    vel_disp_ms: float = 0.04,
    thruster_disp_pct: float = 5.0,
) -> dict[str, Any]:
    """Run randomized dispersion Monte Carlo trials over initial state, sensor noise, and thruster scale."""
    params = _resolve_params(base_cfg)
    base_init = params["initial_state"]
    rng = np.random.default_rng(base_cfg.seed + 999)

    clamped_trials = max(10, min(trials, 250))
    samples: list[dict[str, Any]] = []
    pos_errors: list[float] = []
    vel_errors: list[float] = []
    dvs: list[float] = []
    dock_count = 0

    for i in range(clamped_trials):
        perturbed = base_init.copy()
        perturbed[:3] += rng.normal(0.0, pos_disp_m, size=3)
        perturbed[3:] += rng.normal(0.0, vel_disp_ms, size=3)
        t_scale = 1.0 + float(rng.normal(0.0, thruster_disp_pct / 100.0))

        t_cfg = SimulationConfig(
            **{
                **base_cfg.__dict__,
                "initial_state": perturbed.tolist(),
                "thruster_scale": max(0.7, min(1.3, t_scale)),
                "seed": base_cfg.seed + i * 17,
            }
        )
        res = run_simulation(t_cfg, include_history=False)["summary"]
        pos_errors.append(res["final_pos_error_m"])
        vel_errors.append(res["final_vel_error_ms"])
        dvs.append(res["total_delta_v_ms"])
        if res["docked"]:
            dock_count += 1

        samples.append(
            {
                "trial": i + 1,
                "final_x": res["final_x"],
                "final_y": res["final_y"],
                "final_pos_error_m": res["final_pos_error_m"],
                "total_delta_v_ms": res["total_delta_v_ms"],
                "docked": res["docked"],
            }
        )

    pos_arr = np.array(pos_errors)
    dv_arr = np.array(dvs)
    return {
        "trials": clamped_trials,
        "controller_type": base_cfg.controller_type,
        "scenario_key": base_cfg.scenario_key,
        "success_rate_pct": round(dock_count / clamped_trials * 100.0, 1),
        "pos_error_mean_m": round(float(np.mean(pos_arr)), 4),
        "pos_error_p95_m": round(float(np.percentile(pos_arr, 95)), 4),
        "vel_error_mean_ms": round(float(np.mean(vel_errors)), 4),
        "delta_v_mean_ms": round(float(np.mean(dv_arr)), 4),
        "delta_v_p95_ms": round(float(np.percentile(dv_arr, 95)), 4),
        "samples": samples,
    }
