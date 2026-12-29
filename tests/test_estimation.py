from __future__ import annotations

import numpy as np

from app.config import ORBIT_PRESETS
from app.estimators import measurement_jacobian, measurement_model
from app.simulation import SimulationConfig, run_simulation


def test_ekf_jacobian_matches_finite_differences() -> None:
    x = np.array([22.5, -185.0, 11.3, 0.14, -0.22, 0.05], dtype=float)
    H_ana = measurement_jacobian(x)
    H_num = np.zeros_like(H_ana)
    eps = 1e-6

    for j in range(6):
        dx = np.zeros(6)
        dx[j] = eps
        H_num[:, j] = (measurement_model(x + dx) - measurement_model(x - dx)) / (2.0 * eps)

    assert np.max(np.abs(H_ana - H_num)) < 1e-6


def test_ekf_significantly_reduces_sensor_noise() -> None:
    cfg = SimulationConfig(
        scenario_key="vbar_approach",
        controller_type="lqr",
        range_sigma_m=1.2,
        angle_sigma_deg=0.4,
        use_ekf=True,
        seed=7,
    )
    summary = run_simulation(cfg, include_history=False)["summary"]
    assert summary["ekf_rmse_m"] < summary["raw_sensor_rmse_m"]
    assert summary["noise_reduction_pct"] > 20.0


def test_ekf_handles_zero_noise_without_singular_matrix() -> None:
    cfg = SimulationConfig(
        scenario_key="vbar_approach",
        controller_type="lqr",
        range_sigma_m=0.0,
        angle_sigma_deg=0.0,
        vel_sigma_ms=0.0,
        use_ekf=True,
        seed=1,
    )
    summary = run_simulation(cfg, include_history=False)["summary"]
    assert summary["docked"] is True
