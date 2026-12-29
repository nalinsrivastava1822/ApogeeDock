from __future__ import annotations

import numpy as np

from app.config import ORBIT_PRESETS
from app.dynamics import cw_continuous_matrices, cw_state_transition, discretize_zoh, rk4_step


def test_rk4_matches_analytical_cw_state_transition() -> None:
    orbit = ORBIT_PRESETS["iss_leo"]
    n = orbit.mean_motion
    r0 = orbit.radius_m
    dt = 1.0
    total_time = 600.0

    x0 = np.array([25.0, -300.0, 15.0, 0.08, 0.12, -0.03], dtype=float)
    zero_u = np.zeros(3, dtype=float)

    # Propagate numerically with RK4
    x_num = x0.copy()
    for _ in range(int(total_time / dt)):
        x_num = rk4_step(x_num, zero_u, dt=dt, r0=r0, n=n, model="cw")

    # Compare against exact closed-form analytical Phi(t)
    x_exact = cw_state_transition(n, total_time) @ x0
    assert np.linalg.norm(x_num[:3] - x_exact[:3]) < 1e-4
    assert np.linalg.norm(x_num[3:] - x_exact[3:]) < 1e-6


def test_zoh_discretization_matches_analytical_phi() -> None:
    n = ORBIT_PRESETS["iss_leo"].mean_motion
    dt = 2.0
    A_c, B_c = cw_continuous_matrices(n)
    A_d, _B_d = discretize_zoh(A_c, B_c, dt)
    phi_dt = cw_state_transition(n, dt)
    assert np.max(np.abs(A_d - phi_dt)) < 1e-10


def test_nonlinear_close_range_matches_linear_cw() -> None:
    orbit = ORBIT_PRESETS["iss_leo"]
    n = orbit.mean_motion
    r0 = orbit.radius_m
    x0 = np.array([10.0, -50.0, 5.0, 0.02, 0.05, -0.01], dtype=float)
    u = np.array([0.001, -0.002, 0.0005], dtype=float)

    x_lin = x0.copy()
    x_nl = x0.copy()
    for _ in range(120):
        x_lin = rk4_step(x_lin, u, dt=1.0, r0=r0, n=n, model="cw")
        x_nl = rk4_step(x_nl, u, dt=1.0, r0=r0, n=n, model="nonlinear")

    # Linear CW and nonlinear two-body should stay tightly consistent at close range
    assert np.linalg.norm(x_lin[:3] - x_nl[:3]) < 0.05
