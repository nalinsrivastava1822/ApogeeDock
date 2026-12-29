from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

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


def run_simulation(cfg: SimulationConfig, include_history: bool = True) -> dict[str, Any]:
    """Run a fixed-timestep closed-loop spacecraft rendezvous simulation."""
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
    history: list[dict[str, Any]] = []

    for step in range(steps + 1):
        t = step * dt
        is_glitch = step in glitch_steps
        true_range = float(np.linalg.norm(x_true[:3]))

        if true_range < 8.0:
            opt_sigmas = np.array([0.06, 0.06, 0.06, 0.008, 0.008, 0.008], dtype=float)
            raw_cart = x_true + rng.normal(0.0, opt_sigmas)
            if is_glitch:
                raw_cart[0] += 8.0
            if step > 0 and cfg.use_ekf:
                estimator.update_cartesian(
                    raw_cart, pos_sigma_m=0.06, vel_sigma_ms=0.008, nis_gate=cfg.nis_gate
                )
        else:
            z_meas = measurement_model(x_true) + rng.normal(0.0, meas_sigmas)
            if is_glitch:
                z_meas[0] += 35.0  # simulated corrupted lidar range spike
            if step > 0 and cfg.use_ekf:
                estimator.update(z_meas, nis_gate=cfg.nis_gate)
            raw_cart = measurement_to_cartesian(z_meas)

        x_est = estimator.x.copy() if cfg.use_ekf else raw_cart
        ekf_pos_err = float(np.linalg.norm(x_est[:3] - x_true[:3]))
        raw_pos_err = float(np.linalg.norm(raw_cart[:3] - x_true[:3]))
        ekf_sq_err_sum += ekf_pos_err * ekf_pos_err
        raw_sq_err_sum += raw_pos_err * raw_pos_err

        safety = evaluate_safety(x_true[:3], dock_axis=dock_axis, kos_radius_m=scen.kos_radius_m)
        if safety["corridor_violation"]:
            corridor_violations += 1

        raw_u = controller.compute(x_est, t=t, dt=dt)
        step_cap = max_accel if cfg.controller_type != "two_impulse" else max(max_accel, 5.0)
        u_cmd, saturated = clamp_thrust(raw_u, step_cap)
        if saturated:
            sat_steps += 1

        pos_norm = float(np.linalg.norm(x_true[:3]))
        vel_norm = float(np.linalg.norm(x_true[3:]))
        # Closing range-rate (negative when approaching target)
        range_rate = float(np.dot(x_true[:3], x_true[3:]) / max(pos_norm, 1e-6))

        if docked_time_s is None and pos_norm <= scen.dock_pos_tol_m and vel_norm <= scen.dock_vel_tol_ms:
            docked_time_s = t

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
                    "raw_x": round(float(raw_cart[0]), 3),
                    "raw_y": round(float(raw_cart[1]), 3),
                    "raw_z": round(float(raw_cart[2]), 3),
                    "ux": round(float(u_cmd[0]), 5),
                    "uy": round(float(u_cmd[1]), 5),
                    "uz": round(float(u_cmd[2]), 5),
                    "range_m": round(pos_norm, 3),
                    "range_rate_ms": round(range_rate, 4),
                    "speed_ms": round(vel_norm, 4),
                    "delta_v": round(delta_v, 4),
                    "propellant_used_kg": round(prop_used_kg, 3),
                    "ekf_err_m": round(ekf_pos_err, 3),
                    "sigma3_m": round(estimator.position_3sigma(), 3),
                    "nis": round(float(estimator.last_nis), 2),
                    "glitch_injected": is_glitch,
                    "in_corridor": safety["in_corridor"],
                }
            )

        if step < steps:
            u_actual = u_cmd * cfg.thruster_scale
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
            step_dv = float(np.linalg.norm(u_cmd)) * dt
            delta_v += step_dv
            # Tsiolkovsky rocket equation propellant mass depletion
            next_mass = curr_mass * math.exp(-step_dv / (cfg.isp_s * G0_STANDARD))
            prop_used_kg += max(0.0, curr_mass - next_mass)
            curr_mass = max(cfg.dry_mass_kg, next_mass)
            if cfg.use_ekf:
                estimator.predict(u_cmd)

    final_pos_err = float(np.linalg.norm(x_true[:3]))
    final_vel_err = float(np.linalg.norm(x_true[3:]))
    docked = final_pos_err <= max(scen.dock_pos_tol_m, 1.5) and final_vel_err <= max(scen.dock_vel_tol_ms, 0.15)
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
        "duration_s": duration_s,
        "docked": docked,
        "docked_time_s": round(docked_time_s, 1) if docked_time_s is not None else None,
        "final_pos_error_m": round(final_pos_err, 4),
        "final_vel_error_ms": round(final_vel_err, 4),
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
