from __future__ import annotations

import numpy as np

from app.attitude import (
    AttitudeController,
    RCSThrusterMixer,
    euler_to_quat,
    quat_error,
    quat_error_angle_deg,
    rk4_attitude_step,
)
from app.simulation import SimulationConfig, run_simulation


def test_quaternion_math_and_unwinding_prevention() -> None:
    q_t = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
    q_neg = -q_t.copy()
    q_err = quat_error(q_t, q_neg)
    assert q_err[0] >= 0.0
    assert quat_error_angle_deg(q_t, q_neg) < 1e-9

    ctrl = AttitudeController()
    att = np.concatenate([euler_to_quat(9.0, -14.0, 28.0), np.radians([0.6, -0.4, 0.9])])
    for _ in range(120):
        tau, _ = ctrl.compute(att[:4], att[4:7], q_t)
        att = rk4_attitude_step(att, tau, dt=1.0, inertia=ctrl.inertia, inv_inertia=ctrl.inv_inertia)
        assert abs(float(np.linalg.norm(att[:4])) - 1.0) < 1e-10
    assert quat_error_angle_deg(q_t, att[:4]) < 1.0
    assert np.degrees(np.linalg.norm(att[4:7])) < 0.1


def test_rcs_mixer_fault_and_mib_quantization() -> None:
    q_id = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
    mixer = RCSThrusterMixer(mib_accel=0.002, max_accel_per_axis=0.05)

    # Sub-deadband command gets zeroed by MIB
    u_zero, pulses = mixer.allocate(np.array([0.0005, 0.0, 0.0]), q_id, enable_mib=True)
    assert np.allclose(u_zero, 0.0)
    assert pulses == 0

    # Faulting one of two +X jets caps peak +X thrust at 50%
    mixer.inject_fault((0,))
    u_fault, _ = mixer.allocate(np.array([0.05, 0.0, 0.0]), q_id, enable_mib=False)
    assert np.isclose(u_fault[0], 0.025, atol=1e-9)

    # Healthy -X bank retains 100% authority
    u_neg, _ = mixer.allocate(np.array([-0.05, 0.0, 0.0]), q_id, enable_mib=False)
    assert np.isclose(u_neg[0], -0.05, atol=1e-9)


def test_6dof_flight_modes_sequence_and_capture() -> None:
    cfg = SimulationConfig(
        scenario_key="vbar_approach",
        controller_type="mpc",
        estimator_type="ukf",
        enable_j2_drag=True,
        enable_6dof=True,
        enable_flight_modes=True,
        duration_s=620.0,
        seed=42,
    )
    res = run_simulation(cfg, include_history=True)
    s = res["summary"]
    assert s["attitude_locked"] is True
    assert s["final_att_err_deg"] < 1.0
    assert "HOLD_1" in s["flight_modes_visited"]
    assert "CORRIDOR_ENTRY" in s["flight_modes_visited"]
    assert "HOLD_2" in s["flight_modes_visited"]
    assert "FINAL_APPROACH" in s["flight_modes_visited"]
    assert s["docked"] is True, f"Failed to dock with flight modes: {s}"


def test_lidar_dropout_covariance_grows_and_recovers() -> None:
    cfg = SimulationConfig(
        scenario_key="vbar_approach",
        controller_type="mpc",
        estimator_type="ukf",
        enable_j2_drag=True,
        inject_dropout=True,
        seed=42,
    )
    res = run_simulation(cfg, include_history=True)
    s = res["summary"]
    hist = res["history"]
    assert s["dropout_steps"] >= 20
    pre = [p["sigma3_m"] for p in hist if not p["sensor_dropout"] and 100.0 <= p["t"] <= 155.0]
    during = [p["sigma3_m"] for p in hist if p["sensor_dropout"]]
    assert max(during) > max(pre) * 1.15
    assert s["docked"] is True


def test_rcs_fault_and_mib_still_docks() -> None:
    cfg = SimulationConfig(
        scenario_key="vbar_approach",
        controller_type="mpc",
        estimator_type="ukf",
        enable_j2_drag=True,
        inject_rcs_fault=True,
        seed=42,
    )
    res = run_simulation(cfg, include_history=False)
    s = res["summary"]
    assert s["rcs_fault_injected"] is True
    assert s["mib_pulses"] > 50
    assert s["docked"] is True, f"Failed to dock under RCS fault: {s}"


def test_autonomous_cam_abort_retreats_safely() -> None:
    cfg = SimulationConfig(
        scenario_key="vbar_approach",
        controller_type="mpc",
        estimator_type="ukf",
        enable_j2_drag=True,
        inject_abort=True,
        seed=42,
    )
    res = run_simulation(cfg, include_history=True)
    s = res["summary"]
    assert s["aborted_cam"] is True
    assert s["docked"] is False
    assert "ABORT_CAM" in s["flight_modes_visited"]
    assert s["min_post_abort_range_m"] is not None and s["min_post_abort_range_m"] > 30.0
    assert res["history"][-1]["range_m"] > 120.0
