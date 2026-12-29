# ApogeeDock — Autonomous Spacecraft Rendezvous & Docking Simulator

**Author:** Nalin

ApogeeDock is a full-stack aerospace guidance, navigation, and control (GNC) simulator modeling **autonomous spacecraft rendezvous and docking** in Low-Earth and Medium-Earth orbit. It combines **Clohessy-Wiltshire (Hill) & nonlinear two-body relative orbital dynamics**, an **Extended Kalman Filter (EKF)** fusing noisy range/azimuth/elevation lidar sensors, a **Discrete Algebraic Riccati Equation (DARE) LQR optimal controller** benchmarked against **PID** and **analytical Two-Impulse CW targeting**, **Monte Carlo dispersion analysis**, and a live **WebSocket mission-control dashboard**.

## System Architecture

```mermaid
flowchart LR
    CTRL["LQR (DARE) / PID / CW Two-Impulse"] -->|"u_cmd (clamped + Δv)"| DYN["RK4 Integrator: CW & Nonlinear LVLH"]
    DYN -->|"True State x(t)"| SENS["Noisy Lidar (r, az, el) + Vel Sensor"]
    SENS -->|"z(t)"| EKF["Extended Kalman Filter (Joseph Form)"]
    EKF -->|"x̂(t), 3σ P"| CTRL
    DYN --> SAFE["Keep-Out Sphere & ±15° Corridor Monitor"]
    DYN --> WS["FastAPI + WebSocket Telemetry Stream"]
    WS --> UI["Mission Control UI (Canvas + SVG + Monte Carlo)"]
```

## Key Engineering Highlights

- **Exact & Nonlinear Orbital Physics ([dynamics.py](app/dynamics.py)):**
  - Clohessy-Wiltshire (Hill) relative equations in the rotating LVLH frame (`R-bar`, `V-bar`, `H-bar`).
  - Nonlinear circular two-body relative gravity truth model (tests controller robustness to model mismatch & unmodeled perturbations).
  - Classical 4th-order Runge-Kutta (`RK4`) integrator verified against the closed-form analytical CW State Transition Matrix `Φ(t)`.
  - Zero-Order-Hold (`ZOH`) discretization via scaled-and-squared matrix exponential.
- **Nonlinear Sensor Fusion ([estimators.py](app/estimators.py)):**
  - Discrete-time **Extended Kalman Filter (EKF)** with analytical Jacobian for nonlinear range/azimuth/elevation lidar + velocity sensors.
  - Joseph-form covariance update for numerical positive-definiteness and live `3σ` uncertainty bounds.
- **Three Pluggable Guidance & Control Laws ([controllers.py](app/controllers.py)):**
  - **LQR (Optimal):** Iterative `DARE` solver minimizing state error vs. fuel effort `∑(xᵀQx + uᵀRu)`.
  - **PID (Baseline):** 3-axis decoupled PID with integral anti-windup and velocity damping.
  - **CW Two-Impulse:** Closed-form Lambert-style transfer solving `Φ_rv⁻¹(T)` for initial burn `Δv₁`, ballistic coast, braking burn `Δv₂`, and fine LQR station-keeping.
- **Safety Constraints & Monte Carlo Dispersion ([safety.py](app/safety.py), [simulation.py](app/simulation.py)):**
  - Tracks Keep-Out Sphere (`200 m`) entry, `±15°` approach cone corridor compliance, thruster saturation, and cumulative `Δv` fuel budget.
  - Runs randomized 10–250 trial Monte Carlo sweeps over initial state, sensor noise, and thruster scale mismatch to report docking success rate and P95 error/`Δv`.
- **Interactive Mission-Control UI ([static/](app/static/)):**
  - High-DPI HTML5 Canvas animating the LVLH `V-bar` vs `R-bar` approach, raw lidar dots, EKF path, true path, keep-out sphere, corridor cone, and live thrust vector arrow.
  - Playback scrubber, SVG telemetry charts (`Range`, `EKF Error vs 3σ`, `Δv`), Controller Comparison tab, Monte Carlo dispersion scatter plot, and CSV telemetry export.

## Quick Start

1. **Create and activate a virtual environment:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
2. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```
3. **Start the Mission-Control Web App:**
   ```powershell
   uvicorn app.main:app --reload
   ```
   Open `http://127.0.0.1:8000/`.
4. **Or run via CLI:**
   ```powershell
   python -m app.cli --scenario vbar_approach --controller lqr
   python -m app.cli --scenario vbar_approach --compare
   python -m app.cli --scenario vbar_approach --monte-carlo 100
   ```

## Verified Benchmark Results (`vbar_approach`, Nonlinear Two-Body Truth)

| Controller | Docked | Pos Err (m) | Vel Err (m/s) | Total `Δv` (m/s) | EKF Noise Reduction | Corridor Violations |
|---|---|---:|---:|---:|---:|---:|
| **LQR (Optimal DARE)** | `True` | `0.0401` | `0.0020` | `4.708` | `80.6%` | `0` |
| **PID (Baseline)** | `True` | `0.1130` | `0.0022` | `6.104` | `80.2%` | `2` |
| **CW Two-Impulse** | `True` | `0.0225` | `0.0072` | `1.240` | `82.2%` | `110` |

- **Tests (`pytest -v`):** `11 passed` (including zero-noise EKF singular-matrix guard, RK4 vs analytical `Φ(t)`, finite-difference Jacobian, and DARE eigenvalue stability).

## Running Tests

```powershell
pytest -v
```

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
