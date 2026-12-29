# ApogeeDock — Autonomous 6-DOF Spacecraft Rendezvous & Docking Simulator

**Author:** Nalin

ApogeeDock is a full-stack aerospace guidance, navigation, and control (GNC) simulator modeling **6-DOF autonomous spacecraft rendezvous and docking** in Low-Earth and Medium-Earth orbit. It combines **Clohessy-Wiltshire (Hill) & nonlinear two-body relative dynamics with Earth `J2` oblateness and atmospheric drag**, **quaternion rigid-body attitude & reaction-wheel PD control**, **12-jet redundant RCS thruster allocation with fault injection & PWM/MIB quantization**, **Unscented (UKF) and Extended Kalman Filter (EKF) sensor fusion** with **chi-squared NIS FDIR gating & blackout coasting**, **Constrained Receding-Horizon MPC (FISTA QP)** vs **DARE LQR / PID / Two-Impulse CW**, an **autonomous multi-hold-point flight sequencer (`HP1 → HP2 → CAPTURE` or `ABORT_CAM`)**, **Tsiolkovsky propellant depletion**, **Monte Carlo dispersion analysis**, and a live **WebSocket mission-control dashboard**.

## System Architecture

```mermaid
flowchart LR
    SEQ["Flight Sequencer (FAR → HOLD 1 → CORRIDOR → HOLD 2 → FINAL / ABORT_CAM)"] --> CTRL["MPC (FISTA QP) / LQR / PID / CW Two-Impulse"]
    ATT["6-DOF Quaternion PD + Gyro Feed-Forward"] -->|"τ_cmd (N·m)"| DYN["RK4: 6-DOF Translation (CW / NL + J2 + Drag) & Attitude"]
    CTRL -->|"u_cmd"| RCS["12-Jet RCS Mixer (Fault Re-alloc + PWM/MIB)"]
    RCS -->|"u_realized + Δv + fuel mass"| DYN
    DYN -->|"True State"| SENS["Lidar (r, az, el) + Optical + Glitches + Blackout"]
    SENS -->|"z(t)"| FDIR["Chi-Squared NIS Gate (FDIR Outlier Rejection)"]
    FDIR -->|"Valid z(t)"| EST["UKF (Sigma-Points) / EKF (Joseph Form)"]
    EST -->|"x̂(t), 3σ P"| CTRL
    DYN --> WS["FastAPI + WebSocket Telemetry Stream"]
    WS --> UI["Mission Control UI (Rotating 6-DOF Canvas + SVG + Mode Strip)"]
```

## Key Engineering Highlights

- **High-Fidelity Orbital Physics ([dynamics.py](app/dynamics.py)):**
  - Clohessy-Wiltshire (Hill) equations and nonlinear circular two-body relative gravity in the rotating LVLH frame (`R-bar`, `V-bar`, `H-bar`).
  - Toggleable **Earth `J2` oblateness perturbation** (`51.6°` ISS-like inclination rotated into LVLH) and **piecewise exponential atmospheric drag** (`0` above `1,200 km`).
  - Classical 4th-order Runge-Kutta (`RK4`) integrator verified against the analytical CW State Transition Matrix `Φ(t)`, plus exact `ZOH` discretization.
- **6-DOF Quaternion Attitude & Fault-Tolerant RCS Mixer ([attitude.py](app/attitude.py)):**
  - Unit-quaternion kinematics (`q = [qw, qx, qy, qz]`, renormalized per RK4 substep) and Euler's rigid-body dynamics with asymmetric inertia `J = diag(4200, 6800, 7400) kg·m²`.
  - Shortest-path **unwinding-free quaternion error PD controller** with gyroscopic feed-forward decoupling (`ω × Jω`) and `12 N·m` reaction-wheel torque saturation.
  - **12-Jet Redundant Body-Frame RCS Allocation (`RCSThrusterMixer`):** models opposing `±X/±Y/±Z` jet pairs, single-jet failure injection (`50%` bank authority loss on `+X/+Y`), and **Minimum Impulse Bit (MIB) PWM deadband quantization**.
  - Docking capture strictly requires **attitude lock** (`≤ 5.0°` error and `≤ 0.5°/s` body rate) alongside position and velocity tolerances.
- **Autonomous Flight Sequencer & CAM Abort ([simulation.py](app/simulation.py)):**
  - Multi-hold-point visiting-vehicle state machine: `FAR_APPROACH → HOLD_1 (120 m, 18 s) → CORRIDOR_ENTRY → HOLD_2 (30 m, 10 s) → FINAL_APPROACH → CAPTURE`.
  - Autonomous **Collision Avoidance Maneuver (`ABORT_CAM`)** safe-retreat burn away from the station upon anomaly trigger.
- **Nonlinear Navigation, FDIR & Blackout Resilience ([estimators.py](app/estimators.py)):**
  - **Unscented Kalman Filter (`RelativeNavUKF`)** with Merwe scaled sigma points + circular angle wrapping, selectable alongside **Joseph-form `RelativeNavEKF`** with close-range Cartesian optical handoff (`< 8 m`).
  - **Chi-Squared NIS FDIR Gate** (`nis > 25.0`) rejecting corrupted lidar spikes (`+35 m` range / `+8 m` optical).
  - **Lidar Blackout / Sun-Glare Dropout (`35 s`):** prediction-only filter coasting where the `3σ` covariance envelope visibly balloons and snaps back upon reacquisition.
- **Four Pluggable Guidance & Control Laws ([controllers.py](app/controllers.py)):**
  - **MPC (Constrained QP):** condensed horizon (`N = 15`, `dt_mpc = 4.0 s`) with `10×` lateral corridor weights, DARE terminal cost `P`, and warm-started **FISTA** enforcing exact `[-u_max, u_max]` box thrust bounds.
  - **LQR (Optimal DARE)**, **PID (Anti-Windup Baseline)**, and **CW Two-Impulse (Lambert-Style Targeting)**.
- **Propellant Budget, Safety & Interactive UI ([safety.py](app/safety.py), [static/](app/static/)):**
  - **Tsiolkovsky rocket equation** propellant depletion (`m_dry = 4,500 kg`, `m_prop = 250 kg`, `I_sp = 220 s`), Keep-Out Sphere (`200 m`), and `±15°` approach cone monitoring.
  - High-DPI HTML5 Canvas displaying a **rotating 6-DOF spacecraft hull with solar wings, docking probe, thruster plume, hold-point markers (`HP1`, `HP2`), and live anomaly alerts**, plus `mode-strip` timeline, **Phase-Plane**, **FDIR NIS**, **Attitude Error/Rate**, **Torque**, and **Blackout-shaded `3σ`** SVG charts, 4-way benchmark, Monte Carlo scatter plot, and CSV export.

## Quick Start

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app.main:app --reload
```
Open `http://127.0.0.1:8000/`.

**CLI Examples:**
```powershell
python -m app.cli --scenario vbar_approach --controller mpc --estimator ukf --j2-drag --flight-modes
python -m app.cli --scenario vbar_approach --controller mpc --estimator ukf --j2-drag --glitches --dropout --rcs-fault
python -m app.cli --scenario vbar_approach --controller mpc --estimator ukf --j2-drag --abort-cam
python -m app.cli --scenario vbar_approach --compare --j2-drag --glitches
python -m app.cli --scenario vbar_approach --controller mpc --estimator ukf --j2-drag --monte-carlo 50
```

## Verified Benchmark Results

### `vbar_approach` (Nonlinear Two-Body + `J2` + Drag, Clean Sensors)

| Controller | Docked | Pos Err (m) | Vel Err (m/s) | Total `Δv` (m/s) | Propellant (kg) | Corridor Viol. | False FDIR Rej. |
|---|---|---:|---:|---:|---:|---:|---:|
| **MPC (Constrained QP)** | `True` | `0.0349` | `0.0021` | `5.444` | `11.97` | `0` | `0` |
| **LQR (Optimal)** | `True` | `0.0403` | `0.0020` | `4.708` | `10.36` | `0` | `0` |
| **PID (Baseline)** | `True` | `0.1130` | `0.0022` | `6.104` | `13.42` | `2` | `0` |
| **CW Two-Impulse** | `True` | `0.0225` | `0.0072` | `1.240` | `2.73` | `110` | `0` |

### 6-DOF Mission Sequencer & Fault-Resilience Results (`MPC` + `UKF` + `J2` + Drag)

| Scenario Mode | Outcome | Pos Err / Range | Attitude Err / Rate | `Δv` (Prop.) | Key Verification |
|---|---|---:|---:|---:|---|
| **Multi-Hold-Point (`--flight-modes`)** | `Docked (t=438.0 s)` | `0.0400 m` | `0.053° / 0.008°/s` | `5.647 m/s (12.42 kg)` | `FAR → HOLD_1 → CORRIDOR → HOLD_2 → FINAL → CAPTURE` |
| **Triple Fault (`--glitches --dropout --rcs-fault`)** | `Docked (t=210.0 s)` | `0.0225 m` | `0.053° / 0.008°/s` | `5.461 m/s (12.01 kg)` | `94.1%` noise cut, `36` blackout steps, `813` MIB pulses |
| **Autonomous Abort (`--abort-cam`)** | `ABORT_CAM` | `229.24 m` final | `0.053° / 0.008°/s` | `15.529 m/s (34.07 kg)` | Min post-abort clearance `37.22 m` |
| **Lidar Glitches Only (4 spikes, all 4 controllers)** | `4 / 4 Docked` | `MPC: 0.0349 m` | Locked | — | `4 / 4` spikes rejected by NIS gate |
| **Monte Carlo (`50` trials, `MPC` + `UKF`)** | `100.0%` Success | `0.048 / 0.089 m` | Locked | `5.588 / 6.129 m/s` | Mean / P95 across initial & thruster dispersions |
| **72-Run Matrix Sweep (`3×3×4×2`, `J2` + Drag)** | `72 / 72 Docked` | `0` failures | Locked | — | `0` false NIS rejections |

- **Automated Test Suite (`python -m pytest -v`):** **`23 passed`** (RK4 vs `Φ(t)`, ZOH, `J2`/drag, MPC bounds, UKF/EKF noise cut & zero-noise guards, NIS FDIR, Tsiolkovsky monotonicity, quaternion unwinding, RCS fault/MIB allocation, flight-mode sequence, lidar blackout `3σ` growth, CAM abort safe retreat, REST/WS API & error bounds).

## Running Tests

```powershell
python -m pytest -v
```

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
