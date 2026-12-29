from __future__ import annotations

import numpy as np

from app.config import ORBIT_PRESETS
from app.controllers import LQRController
from app.safety import clamp_thrust, evaluate_safety
from app.simulation import SimulationConfig, compare_controllers, run_monte_carlo, run_simulation


def test_lqr_closed_loop_eigenvalues_strictly_stable() -> None:
    n = ORBIT_PRESETS["iss_leo"].mean_motion
    lqr = LQRController(n=n, dt=1.0)
    A_cl = lqr.A_d - lqr.B_d @ lqr.K
    eigs = np.linalg.eigvals(A_cl)
    assert np.all(np.abs(eigs) < 1.0)


def test_lqr_docks_accurately_and_comparison_runs() -> None:
    cfg = SimulationConfig(
        scenario_key="vbar_approach",
        controller_type="lqr",
        dynamics_model="nonlinear",
        use_ekf=True,
        seed=42,
    )
    res = run_simulation(cfg, include_history=True)
    assert res["summary"]["docked"] is True
    assert res["summary"]["final_pos_error_m"] < 1.5

    comp = compare_controllers(cfg)
    assert len(comp["comparisons"]) == 4
    assert set(comp["trajectories"].keys()) == {"mpc", "lqr", "pid", "two_impulse"}


def test_thrust_clamp_and_corridor_safety() -> None:
    u_clamped, sat = clamp_thrust(np.array([0.2, -0.01, 0.05]), max_accel=0.05)
    assert sat is True
    assert np.allclose(u_clamped, np.array([0.05, -0.01, 0.05]))

    safe = evaluate_safety(np.array([2.0, -100.0, 0.0]), dock_axis="vbar", kos_radius_m=200.0)
    assert safe["inside_kos"] is True
    assert safe["in_corridor"] is True
    assert safe["corridor_violation"] is False

    bad = evaluate_safety(np.array([80.0, -40.0, 0.0]), dock_axis="vbar", kos_radius_m=200.0)
    assert bad["corridor_violation"] is True


def test_monte_carlo_dispersion_statistics() -> None:
    cfg = SimulationConfig(scenario_key="vbar_approach", controller_type="lqr", seed=12)
    mc = run_monte_carlo(cfg, trials=20, pos_disp_m=10.0, vel_disp_ms=0.03, thruster_disp_pct=5.0)
    assert mc["trials"] == 20
    assert len(mc["samples"]) == 20
    assert mc["success_rate_pct"] >= 80.0
    assert mc["pos_error_p95_m"] >= mc["pos_error_mean_m"]
