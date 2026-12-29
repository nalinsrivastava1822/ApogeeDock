# ApogeeDock — Autonomous Spacecraft Rendezvous & Docking Simulator

**Author:** Nalin

ApogeeDock is a full-stack aerospace guidance, navigation, and control (GNC) simulator modeling **autonomous spacecraft rendezvous and docking** in Low-Earth and Medium-Earth orbit. It combines **Clohessy-Wiltshire (Hill) & nonlinear two-body relative orbital dynamics with Earth `J2` oblateness and atmospheric drag**, **Unscented (UKF) and Extended Kalman Filter (EKF) sensor fusion** with **chi-squared NIS Fault Detection, Isolation, and Recovery (FDIR)**, **Constrained Receding-Horizon MPC (FISTA QP)** benchmarked against **DARE LQR**, **PID**, and **analytical Two-Impulse CW targeting**, **Tsiolkovsky propellant mass depletion**, **Monte Carlo dispersion analysis**, and a live **WebSocket mission-control dashboard**.

## System Architecture

```mermaid
flowchart LR
    CTRL["MPC (FISTA QP) / LQR (DARE) / PID / CW Two-Impulse"] -->|"u_cmd (clamped + Δv + fuel mass)"| DYN["RK4: CW / Nonlinear LVLH + J2 + Drag"]
    DYN -->|"True State x(t)"| SENS["Lidar (r, az, el) + Close-Range Optical + Glitches"]
    SENS -->|"z(t)"| FDIR["Chi-Squared NIS Gate (FDIR Outlier Rejection)"]
    FDIR -->|"Valid z(t)"| EST["UKF (Sigma-Points) / EKF (Joseph Form)"]
    EST -->|"x̂(t), 3σ P"| CTRL
    DYN --> SAFE["Keep-Out Sphere & ±15° Corridor Monitor"]
    DYN --> WS["FastAPI + WebSocket Telemetry Stream"]
    WS --> UI["Mission Control UI (Canvas + SVG + Phase-Plane + NIS)"]
```

## Key Engineering Highlights

- **High-Fidelity Orbital Physics ([dynamics.py](app/dynamics.py)):**
  - Clohessy-Wiltshire (Hill) relative equations in the rotating LVLH frame (`R-bar`, `V-bar`, `H-bar`).
  - Nonlinear circular two-body relative gravity truth model with toggleable **Earth `J2` oblateness perturbation** (ISS-like `51.6°` inclination rotated into LVLH) and **piecewise exponential atmospheric drag** (`0` above the `1,200 km` exosphere cutoff).
  - Classical 4th-order Runge-Kutta (`RK4`) integrator verified against the closed-form analytical CW State Transition Matrix `Φ(t)`, plus exact Zero-Order-Hold (`ZOH`) discretization via scaled-and-squared matrix exponential.
- **Nonlinear Navigation & FDIR ([estimators.py](app/estimators.py)):**
  - **Unscented Kalman Filter (`RelativeNavUKF`):** Merwe scaled sigma-point filter with circular angle wrapping and Cholesky/eigenvalue square-root fallback—propagates spherical lidar nonlinearities without Jacobian linearization.
  - **Extended Kalman Filter (`RelativeNavEKF`):** Analytical Jacobian `H` with Joseph-form covariance update and close-range Cartesian optical docking handoff (`< 8 m`) to eliminate spherical bearing singularities near the origin.
  - **Chi-Squared NIS FDIR Gate:** Computes Normalized Innovation Squared (`νᵀ S⁻¹ ν`) on every measurement and rejects corrupted sensor spikes (`nis > 25.0`, toggleable `+35 m` lidar / `+8 m` optical glitch injection).
- **Four Pluggable Guidance & Control Laws ([controllers.py](app/controllers.py)):**
  - **MPC (Constrained QP):** Condensed finite-horizon receding-horizon QP (`N = 15`, `dt_mpc = 4.0 s`) with anisotropic corridor-centering weights, Lyapunov-stabilizing DARE terminal cost `P`, and warm-started **FISTA** (Nesterov Accelerated Projected Gradient Descent) enforcing exact `[-u_max, u_max]` box thrust constraints.
  - **LQR (Optimal):** Iterative `DARE` solver with `8×` lateral corridor weighting minimizing state error vs. fuel effort `∑(xᵀQx + uᵀRu)`.
  - **PID (Baseline):** 3-axis decoupled PID with integral anti-windup and velocity damping.
  - **CW Two-Impulse:** Closed-form Lambert-style transfer solving `Φ_rv⁻¹(T)` for initial burn `Δv₁`, ballistic coast, braking burn `Δv₂`, and fine LQR station-keeping.
- **Fuel Budget, Safety Constraints & Monte Carlo ([safety.py](app/safety.py), [simulation.py](app/simulation.py)):**
  - Tracks **Tsiolkovsky rocket equation propellant depletion** (`m_dry = 4,500 kg`, `m_prop = 250 kg`, `I_sp = 220 s`), Keep-Out Sphere (`200 m`) entry, `±15°` approach cone corridor compliance, and thruster saturation.
  - Runs randomized 10–250 trial Monte Carlo dispersion sweeps over initial state, sensor noise, and thruster scale mismatch.
- **Interactive Mission-Control UI ([static/](app/static/)):**
  - High-DPI HTML5 Canvas animating LVLH `V-bar` vs `R-bar` approach, raw lidar dots, filter estimate, true path, keep-out sphere, corridor cone, and live thrust vector arrow.
  - Playback scrubber, SVG telemetry charts (`Range`, `Filter Error vs 3σ`, `Δv`, **`Phase-Plane Range vs Range-Rate`**, **`FDIR NIS vs χ²=25 Gate`**), 4-way Controller Comparison table & overlay chart, Monte Carlo scatter plot, and CSV telemetry export.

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
   python -m app.cli --scenario vbar_approach --controller mpc --estimator ukf --j2-drag
   python -m app.cli --scenario vbar_approach --compare --j2-drag --glitches
   python -m app.cli --scenario vbar_approach --controller mpc --estimator ukf --j2-drag --monte-carlo 50
   ```

## Verified Benchmark Results

### `vbar_approach` (Nonlinear Two-Body + `J2` + Drag, Clean Sensors)

| Controller | Docked | Pos Err (m) | Vel Err (m/s) | Total `Δv` (m/s) | Propellant (kg) | Corridor Violations | False FDIR Rej. |
|---|---|---:|---:|---:|---:|---:|---:|
| **MPC (Constrained QP)** | `True` | `0.0349` | `0.0021` | `5.444` | `11.97` | `0` | `0` |
| **LQR (Optimal)** | `True` | `0.0403` | `0.0020` | `4.708` | `10.36` | `0` | `0` |
| **PID (Baseline)** | `True` | `0.1130` | `0.0022` | `6.104` | `13.42` | `2` | `0` |
| **CW Two-Impulse** | `True` | `0.0225` | `0.0072` | `1.240` | `2.73` | `110` | `0` |

### `vbar_approach` with 4 Injected Lidar Glitches (`+35 m` Range / `+8 m` Optical)

| Controller | Docked | Pos Err (m) | Corridor Violations | FDIR Spikes Rejected |
|---|---|---:|---:|---:|
| **MPC (Constrained QP)** | `True` | `0.0349` | `0` | `4 / 4` |
| **LQR (Optimal)** | `True` | `0.0403` | `0` | `4 / 4` |
| **PID (Baseline)** | `True` | `0.1121` | `0` | `4 / 4` |
| **CW Two-Impulse** | `True` | `0.0225` | `110` | `4 / 4` |

### Additional Verified Checks

- **`rbar_flyaround` (Nonlinear + `J2` + Drag):** MPC docked at `0.0571 m` with `0` corridor violations (`PID`: `40` violations).
- **Monte Carlo (`50` trials, `MPC` + `UKF` + `J2` + Drag, `vbar_approach`):** `100.0%` docking success, Mean / P95 pos error `0.048 m / 0.089 m`, Mean / P95 `Δv` `5.588 / 6.129 m/s`.
- **High-Noise Filter Check (`long_range_phase`, `σ_r = 2.0 m`, `σ_ang = 1.5°`, `J2` + Drag):** `UKF` reduced raw sensor RMSE from `12.9834 m` to `0.4855 m` (`96.3%` cut); `EKF` achieved `0.4857 m` (`96.3%` cut), both with `0` false rejections.
- **Full Matrix Sweep (`3 orbits × 3 scenarios × 4 controllers × 2 estimators`, `J2` + Drag):** `72 / 72` docked cleanly, `0` false NIS rejections.
- **Automated Test Suite (`python -m pytest -v`):** `17 passed` (RK4 vs `Φ(t)`, ZOH, `J2`/drag physics, MPC box bounds & docking, UKF/EKF noise reduction & zero-noise guards, NIS glitch rejection, Tsiolkovsky monotonicity, REST/WS API & error bounds).

## Running Tests

```powershell
python -m pytest -v
```

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
