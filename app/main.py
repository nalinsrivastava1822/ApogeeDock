from __future__ import annotations

import asyncio
import csv
import io
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect, status
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.config import ORBIT_PRESETS, SCENARIO_PRESETS
from app.simulation import SimulationConfig, compare_controllers, run_monte_carlo, run_simulation

STATIC_DIR = Path(__file__).resolve().parent / "static"


class SimRequest(BaseModel):
    scenario_key: str = "vbar_approach"
    orbit_key: str = "iss_leo"
    controller_type: str = "lqr"
    dynamics_model: str = "nonlinear"
    estimator_type: str = "ekf"
    enable_j2_drag: bool = False
    inject_glitches: bool = False
    enable_6dof: bool = True
    enable_flight_modes: bool = False
    inject_dropout: bool = False
    inject_rcs_fault: bool = False
    inject_abort: bool = False
    nis_gate: float = Field(default=25.0, ge=0.0, le=1000.0)
    duration_s: float | None = Field(default=None, ge=30.0, le=3600.0)
    dt_s: float | None = Field(default=None, ge=0.2, le=10.0)
    max_accel: float | None = Field(default=None, ge=0.005, le=2.0)
    range_sigma_m: float = Field(default=0.6, ge=0.0, le=20.0)
    angle_sigma_deg: float = Field(default=0.25, ge=0.0, le=5.0)
    vel_sigma_ms: float = Field(default=0.025, ge=0.0, le=1.0)
    disturbance_accel: float = Field(default=0.0, ge=0.0, le=0.02)
    q_pos: float = Field(default=0.0025, ge=0.0001, le=10.0)
    q_vel: float = Field(default=4.2, ge=0.01, le=200.0)
    r_effort: float = Field(default=6000.0, ge=1.0, le=50000.0)
    kp: float = Field(default=0.0018, ge=0.0001, le=1.0)
    ki: float = Field(default=0.00001, ge=0.0, le=0.05)
    kd: float = Field(default=0.085, ge=0.001, le=5.0)
    use_ekf: bool = True
    seed: int = 42


class MonteCarloRequest(SimRequest):
    trials: int = Field(default=80, ge=10, le=250)
    pos_disp_m: float = Field(default=12.0, ge=0.5, le=100.0)
    vel_disp_ms: float = Field(default=0.04, ge=0.001, le=0.5)
    thruster_disp_pct: float = Field(default=5.0, ge=0.0, le=25.0)


def _to_sim_config(req: SimRequest) -> SimulationConfig:
    if req.controller_type not in {"lqr", "mpc", "pid", "two_impulse"}:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="controller_type must be 'lqr', 'mpc', 'pid', or 'two_impulse'.",
        )
    if req.dynamics_model not in {"cw", "nonlinear"}:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="dynamics_model must be 'cw' or 'nonlinear'.",
        )
    if req.estimator_type not in {"ekf", "ukf"}:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="estimator_type must be 'ekf' or 'ukf'.",
        )
    return SimulationConfig(
        scenario_key=req.scenario_key,
        orbit_key=req.orbit_key,
        controller_type=req.controller_type,
        dynamics_model=req.dynamics_model,
        estimator_type=req.estimator_type,
        enable_j2_drag=req.enable_j2_drag,
        inject_glitches=req.inject_glitches,
        enable_6dof=req.enable_6dof,
        enable_flight_modes=req.enable_flight_modes,
        inject_dropout=req.inject_dropout,
        inject_rcs_fault=req.inject_rcs_fault,
        inject_abort=req.inject_abort,
        nis_gate=req.nis_gate,
        duration_s=req.duration_s,
        dt_s=req.dt_s,
        max_accel=req.max_accel,
        range_sigma_m=req.range_sigma_m,
        angle_sigma_deg=req.angle_sigma_deg,
        vel_sigma_ms=req.vel_sigma_ms,
        disturbance_accel=req.disturbance_accel,
        q_pos=req.q_pos,
        q_vel=req.q_vel,
        r_effort=req.r_effort,
        kp=req.kp,
        ki=req.ki,
        kd=req.kd,
        use_ekf=req.use_ekf,
        seed=req.seed,
    )


def create_app() -> FastAPI:
    app = FastAPI(
        title="ApogeeDock — Spacecraft Rendezvous & Docking Simulator",
        version="1.0.0",
    )

    @app.middleware("http")
    async def security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        response.headers["Permissions-Policy"] = "camera=(), geolocation=(), microphone=()"
        response.headers["Cross-Origin-Resource-Policy"] = "same-origin"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; "
            "script-src 'self'; "
            "style-src 'self'; "
            "img-src 'self' data:; "
            "object-src 'none'; "
            "base-uri 'none'; "
            "frame-ancestors 'none'; "
            "form-action 'self'; "
            "connect-src 'self' ws: wss:"
        )
        return response

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/presets")
    async def presets() -> dict[str, Any]:
        return {
            "orbits": [
                {
                    "key": o.key,
                    "name": o.name,
                    "altitude_km": o.altitude_km,
                    "period_min": round(o.period_s / 60.0, 1),
                    "mean_motion": round(o.mean_motion, 6),
                    "description": o.description,
                }
                for o in ORBIT_PRESETS.values()
            ],
            "scenarios": [
                {
                    "key": s.key,
                    "name": s.name,
                    "orbit_key": s.orbit_key,
                    "initial_state": list(s.initial_state),
                    "duration_s": s.duration_s,
                    "dt_s": s.dt_s,
                    "max_accel": s.max_accel,
                    "kos_radius_m": s.kos_radius_m,
                    "description": s.description,
                }
                for s in SCENARIO_PRESETS.values()
            ],
        }

    @app.post("/api/simulate")
    async def simulate(req: SimRequest) -> dict[str, Any]:
        return run_simulation(_to_sim_config(req), include_history=True)

    @app.post("/api/compare")
    async def compare(req: SimRequest) -> dict[str, Any]:
        return compare_controllers(_to_sim_config(req))

    @app.post("/api/monte-carlo")
    async def monte_carlo(req: MonteCarloRequest) -> dict[str, Any]:
        return run_monte_carlo(
            _to_sim_config(req),
            trials=req.trials,
            pos_disp_m=req.pos_disp_m,
            vel_disp_ms=req.vel_disp_ms,
            thruster_disp_pct=req.thruster_disp_pct,
        )

    @app.post("/api/export/telemetry.csv")
    async def export_csv(req: SimRequest) -> StreamingResponse:
        res = run_simulation(_to_sim_config(req), include_history=True)
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=list(res["history"][0].keys()))
        writer.writeheader()
        writer.writerows(res["history"])
        buf.seek(0)
        fname = f"apogeedock_{req.scenario_key}_{req.controller_type}.csv"
        return StreamingResponse(
            iter([buf.getvalue()]),
            media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="{fname}"'},
        )

    @app.websocket("/ws/simulate")
    async def ws_simulate(websocket: WebSocket) -> None:
        origin = websocket.headers.get("origin")
        host = websocket.headers.get("host")
        if origin and host and urlparse(origin).netloc != host:
            await websocket.close(code=1008)
            return

        await websocket.accept()
        try:
            raw = await websocket.receive_json()
            req = SimRequest.model_validate(raw)
            res = run_simulation(_to_sim_config(req), include_history=True)
            history = res["history"]
            # Stream downsampled batches smoothly (~60 frames over ~1.5s)
            stride = max(1, len(history) // 60)
            for idx in range(0, len(history), stride):
                await websocket.send_json({"type": "frame", "point": history[idx], "progress_pct": round(idx / max(1, len(history) - 1) * 100.0, 1)})
                await asyncio.sleep(0.02)
            await websocket.send_json({"type": "complete", "summary": res["summary"], "history": history})
        except WebSocketDisconnect:
            pass
        except Exception as exc:
            await websocket.send_json({"type": "error", "detail": str(exc)})
            await websocket.close(code=1011)

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    return app


app = create_app()
