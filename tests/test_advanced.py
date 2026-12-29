from __future__ import annotations

import numpy as np

from app.config import ORBIT_PRESETS, SCENARIO_PRESETS
from app.controllers import MPCController
from app.dynamics import (
    atmospheric_density_kg_m3,
    differential_drag_lvlh,
    differential_j2_lvlh,
)
from app.simulation import SimulationConfig, run_simulation


def test_j2_and_atmospheric_drag_physics() -> None:
    leo = ORBIT_PRESETS["iss_leo"]
    state = np.array([40.0, -250.0, 15.0, 0.05, 0.10, -0.02], dtype=float)

    j2_acc = differential_j2_lvlh(state, r0=leo.radius_m, arg_lat_rad=leo.mean_motion * 120.0)
    assert j2_acc.shape == (3,)
    assert np.all(np.isfinite(j2_acc))
    assert np.linalg.norm(j2_acc) > 0.0

    rho_leo = atmospheric_density_kg_m3(408_000.0 / 1000.0)
    assert rho_leo > 0.0
    drag_leo = differential_drag_lvlh(state, r0=leo.radius_m, n=leo.mean_motion)
    assert drag_leo.shape == (3,)
    assert np.all(np.isfinite(drag_leo))
    assert np.linalg.norm(drag_leo) > 0.0

    # Above 1200 km exosphere cutoff drag should vanish
    assert atmospheric_density_kg_m3(2000.0) == 0.0
    drag_meo = differential_drag_lvlh(state, r0=ORBIT_PRESETS["meo"].radius_m, n=ORBIT_PRESETS["meo"].mean_motion)
    assert np.allclose(drag_meo, 0.0)


def test_mpc_respects_box_bounds_and_docks_under_j2_drag() -> None:
    n = ORBIT_PRESETS["iss_leo"].mean_motion
    max_u = 0.04
    mpc = MPCController(n=n, dt=1.0, max_accel=max_u)
    x_far = np.array([80.0, -500.0, -35.0, 0.5, 1.2, -0.3], dtype=float)
    u_cmd = mpc.compute(x_far, t=0.0, dt=1.0, ref_state=np.zeros(6, dtype=float))
    assert u_cmd.shape == (3,)
    assert np.all(np.isfinite(u_cmd))
    assert np.all(np.abs(u_cmd) <= max_u + 1e-12)

    for scenario in ("vbar_approach", "rbar_flyaround", "long_range_phase"):
        cfg = SimulationConfig(
            scenario_key=scenario,
            controller_type="mpc",
            estimator_type="ukf",
            dynamics_model="nonlinear",
            enable_j2_drag=True,
            use_ekf=True,
            seed=42,
        )
        res = run_simulation(cfg, include_history=True)
        assert res["summary"]["docked"] is True, f"MPC failed to dock on {scenario}: {res['summary']}"
        assert res["summary"]["propellant_used_kg"] > 0.0
        max_hist_u = max(
            max(abs(pt["ux"]), abs(pt["uy"]), abs(pt["uz"]))
            for pt in res["history"]
        )
        scenario_max_accel = SCENARIO_PRESETS[scenario].max_accel
        assert max_hist_u <= scenario_max_accel + 1e-9


def test_ukf_reduces_noise_and_handles_zero_noise() -> None:
    cfg = SimulationConfig(
        scenario_key="vbar_approach",
        controller_type="mpc",
        estimator_type="ukf",
        range_sigma_m=1.2,
        angle_sigma_deg=0.4,
        enable_j2_drag=True,
        use_ekf=True,
        seed=7,
    )
    summary = run_simulation(cfg, include_history=False)["summary"]
    assert summary["estimator_type"] == "UKF"
    assert summary["noise_reduction_pct"] > 20.0
    assert summary["docked"] is True

    zero_cfg = SimulationConfig(
        scenario_key="vbar_approach",
        controller_type="mpc",
        estimator_type="ukf",
        range_sigma_m=0.0,
        angle_sigma_deg=0.0,
        vel_sigma_ms=0.0,
        use_ekf=True,
        seed=1,
    )
    zero_sum = run_simulation(zero_cfg, include_history=False)["summary"]
    assert zero_sum["docked"] is True


def test_nis_fdir_rejects_injected_glitches_and_docks() -> None:
    for estimator in ("ukf", "ekf"):
        cfg = SimulationConfig(
            scenario_key="vbar_approach",
            controller_type="mpc",
            estimator_type=estimator,
            enable_j2_drag=True,
            inject_glitches=True,
            use_ekf=True,
            seed=42,
        )
        res = run_simulation(cfg, include_history=True)
        summary = res["summary"]
        assert summary["nis_rejected_count"] >= 3, f"{estimator} rejected too few glitches: {summary}"
        assert summary["docked"] is True, f"{estimator} failed to dock with glitches: {summary}"


def test_tsiolkovsky_propellant_depletion_monotonic() -> None:
    cfg = SimulationConfig(
        scenario_key="vbar_approach",
        controller_type="mpc",
        estimator_type="ukf",
        enable_j2_drag=True,
        seed=42,
    )
    res = run_simulation(cfg, include_history=True)
    props = [pt["propellant_used_kg"] for pt in res["history"]]
    dvs = [pt["delta_v"] for pt in res["history"]]
    assert props[-1] > 0.0
    assert np.isclose(props[-1], res["summary"]["propellant_used_kg"], atol=1e-6)
    assert all(props[i + 1] >= props[i] - 1e-12 for i in range(len(props) - 1))
    assert all(dvs[i + 1] >= dvs[i] - 1e-12 for i in range(len(dvs) - 1))
