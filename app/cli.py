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
        choices=["lqr", "pid", "two_impulse"],
        default="lqr",
    )
    parser.add_argument("--model", choices=["cw", "nonlinear"], default="nonlinear")
    parser.add_argument("--compare", action="store_true", help="Compare LQR, PID, and Two-Impulse CW")
    parser.add_argument("--monte-carlo", type=int, default=0, help="Run N Monte Carlo dispersion trials")
    parser.add_argument("--json", action="store_true", help="Output JSON")
    args = parser.parse_args()

    cfg = SimulationConfig(
        scenario_key=args.scenario,
        controller_type=args.controller,
        dynamics_model=args.model,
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
        print(f"{'Controller':<18} {'Docked':<7} {'Pos Err(m)':>10} {'Vel(m/s)':>10} {'Delta-v':>9} {'EKF Red.%':>10}")
        for c in out["comparisons"]:
            print(
                f"{c['controller']:<18} {str(c['docked']):<7} {c['final_pos_error_m']:>10.4f} "
                f"{c['final_vel_error_ms']:>10.4f} {c['total_delta_v_ms']:>9.3f} {c['noise_reduction_pct']:>9.1f}%"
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
    print(f"Total Delta-v     : {res['total_delta_v_ms']:.4f} m/s")
    print(f"EKF vs Raw RMSE   : {res['ekf_rmse_m']:.3f} m vs {res['raw_sensor_rmse_m']:.3f} m ({res['noise_reduction_pct']:.1f}% reduction)")


if __name__ == "__main__":
    main()
