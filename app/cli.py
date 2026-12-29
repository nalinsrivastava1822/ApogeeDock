from __future__ import annotations

import argparse
import json

from app.simulation import SimulationConfig, compare_controllers, run_monte_carlo, run_simulation


def main() -> None:
    parser = argparse.ArgumentParser(
        description="ApogeeDock — Autonomous Spacecraft Rendezvous & Docking CLI"
    )
    parser.add_argument(
        "--scenario",
        choices=["vbar_approach", "rbar_flyaround", "long_range_phase"],
        default="vbar_approach",
    )
    parser.add_argument(
        "--controller",
        choices=["mpc", "lqr", "pid", "two_impulse"],
        default="mpc",
    )
    parser.add_argument("--estimator", choices=["ekf", "ukf"], default="ukf")
    parser.add_argument("--j2-drag", action="store_true", help="Enable J2 oblateness & atmospheric drag")
    parser.add_argument("--glitches", action="store_true", help="Inject lidar outliers to test NIS FDIR gating")
    parser.add_argument("--flight-modes", action="store_true", help="Enable multi-hold-point sequencer (HP1 -> HP2)")
    parser.add_argument("--dropout", action="store_true", help="Inject 35s solar-blinding lidar blackout")
    parser.add_argument("--rcs-fault", action="store_true", help="Inject redundant RCS jet failure + MIB PWM")
    parser.add_argument("--abort-cam", action="store_true", help="Trigger autonomous CAM safe-retreat abort")
    parser.add_argument("--no-6dof", action="store_true", help="Disable 6-DOF quaternion attitude simulation")
    parser.add_argument("--model", choices=["cw", "nonlinear"], default="nonlinear")
    parser.add_argument("--compare", action="store_true", help="Compare MPC, LQR, PID, and Two-Impulse CW")
    parser.add_argument("--monte-carlo", type=int, default=0, help="Run N Monte Carlo dispersion trials")
    parser.add_argument("--json", action="store_true", help="Output JSON")
    args = parser.parse_args()

    cfg = SimulationConfig(
        scenario_key=args.scenario,
        controller_type=args.controller,
        estimator_type=args.estimator,
        dynamics_model=args.model,
        enable_j2_drag=args.j2_drag,
        inject_glitches=args.glitches,
        enable_6dof=not args.no_6dof,
        enable_flight_modes=args.flight_modes,
        inject_dropout=args.dropout,
        inject_rcs_fault=args.rcs_fault,
        inject_abort=args.abort_cam,
    )

    if args.monte_carlo > 0:
        out = run_monte_carlo(cfg, trials=args.monte_carlo)
        if args.json:
            print(json.dumps(out, indent=2))
            return
        print(f"=== ApogeeDock Monte Carlo ({out['trials']} trials, {out['controller_type'].upper()}) ===")
        print(f"Success Rate     : {out['success_rate_pct']:.1f}%")
        print(f"Pos Error Mean/P95: {out['pos_error_mean_m']:.3f} m / {out['pos_error_p95_m']:.3f} m")
        print(f"Delta-v Mean/P95 : {out['delta_v_mean_ms']:.3f} m/s / {out['delta_v_p95_ms']:.3f} m/s")
        return

    if args.compare:
        out = compare_controllers(cfg)
        if args.json:
            print(json.dumps(out["comparisons"], indent=2))
            return
        print(f"=== ApogeeDock Controller Comparison ({args.scenario}, {args.model}) ===")
        print(f"{'Controller':<22} {'Docked':<7} {'Pos Err(m)':>10} {'Vel(m/s)':>10} {'Delta-v':>9} {'Prop(kg)':>9} {'CorrViol':>9} {'FDIR Rej':>9}")
        for c in out["comparisons"]:
            print(
                f"{c['controller']:<22} {str(c['docked']):<7} {c['final_pos_error_m']:>10.4f} "
                f"{c['final_vel_error_ms']:>10.4f} {c['total_delta_v_ms']:>9.3f} {c['propellant_used_kg']:>9.2f} "
                f"{c['corridor_violation_steps']:>9d} {c['nis_rejected_count']:>9d}"
            )
        return

    res = run_simulation(cfg, include_history=False)["summary"]
    if args.json:
        print(json.dumps(res, indent=2))
        return
    print(f"=== ApogeeDock Summary: {res['controller']} ({res['scenario_key']}) ===")
    print(f"Orbit             : {res['orbit_name']} ({res['dynamics_model']})")
    print(f"Docked            : {res['docked']} (t={res['docked_time_s']}s)")
    print(f"Final Pos Error   : {res['final_pos_error_m']:.4f} m")
    print(f"Final Vel Error   : {res['final_vel_error_ms']:.4f} m/s")
    print(f"Attitude Err/Rate : {res['final_att_err_deg']:.3f} deg / {res['final_omega_deg_s']:.3f} deg/s (locked={res['attitude_locked']})")
    print(f"Flight Modes      : {' -> '.join(res['flight_modes_visited'])}")
    print(f"Total Delta-v     : {res['total_delta_v_ms']:.4f} m/s ({res['propellant_used_kg']:.2f} kg prop)")
    print(f"EKF vs Raw RMSE   : {res['ekf_rmse_m']:.3f} m vs {res['raw_sensor_rmse_m']:.3f} m ({res['noise_reduction_pct']:.1f}% reduction)")
    if res["dropout_steps"] or res["rcs_fault_injected"] or res["aborted_cam"]:
        print(f"Anomalies         : dropout_steps={res['dropout_steps']}, rcs_fault={res['rcs_fault_injected']}, mib_pulses={res['mib_pulses']}, aborted_cam={res['aborted_cam']} (min_range={res['min_post_abort_range_m']} m)")


if __name__ == "__main__":
    main()
