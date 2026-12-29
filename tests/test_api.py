from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import app


def test_rest_and_websocket_endpoints() -> None:
    with TestClient(app) as client:
        home = client.get("/")
        assert home.status_code == 200
        assert home.headers["x-content-type-options"] == "nosniff"
        assert home.headers["x-frame-options"] == "DENY"

        assert client.get("/api/health").json() == {"status": "ok"}
        presets = client.get("/api/presets").json()
        assert len(presets["orbits"]) == 3
        assert len(presets["scenarios"]) == 3

        sim = client.post(
            "/api/simulate",
            json={"scenario_key": "vbar_approach", "controller_type": "lqr"},
        )
        assert sim.status_code == 200
        assert "summary" in sim.json() and len(sim.json()["history"]) > 100

        comp = client.post("/api/compare", json={"scenario_key": "vbar_approach"})
        assert comp.status_code == 200
        assert len(comp.json()["comparisons"]) == 4

        mc = client.post(
            "/api/monte-carlo",
            json={"scenario_key": "vbar_approach", "controller_type": "lqr", "trials": 15},
        )
        assert mc.status_code == 200
        assert mc.json()["trials"] == 15

        csv_res = client.post(
            "/api/export/telemetry.csv",
            json={"scenario_key": "vbar_approach", "controller_type": "lqr"},
        )
        assert csv_res.status_code == 200
        assert "delta_v" in csv_res.text

        with client.websocket_connect("/ws/simulate") as ws:
            ws.send_json({"scenario_key": "vbar_approach", "controller_type": "lqr"})
            saw_frame = False
            saw_complete = False
            for _ in range(120):
                msg = ws.receive_json()
                if msg["type"] == "frame":
                    saw_frame = True
                elif msg["type"] == "complete":
                    saw_complete = True
                    break
            assert saw_frame and saw_complete


def test_api_error_handling_and_extreme_bounds() -> None:
    with TestClient(app) as client:
        assert client.post("/api/simulate", json={"controller_type": "invalid"}).status_code == 400
        assert client.post("/api/simulate", json={"estimator_type": "invalid"}).status_code == 400
        assert client.post("/api/simulate", json={"dynamics_model": "invalid"}).status_code == 400
        assert client.post("/api/simulate", json={"duration_s": 5}).status_code == 422
        assert client.post("/api/monte-carlo", json={"trials": 2}).status_code == 422

        for payload in (
            {"scenario_key": "vbar_approach", "duration_s": 30.0, "dt_s": 0.2},
            {"scenario_key": "vbar_approach", "duration_s": 3600.0, "dt_s": 10.0, "controller_type": "two_impulse"},
            {"scenario_key": "vbar_approach", "range_sigma_m": 20.0, "angle_sigma_deg": 5.0, "vel_sigma_ms": 1.0},
            {"scenario_key": "vbar_approach", "range_sigma_m": 0.0, "angle_sigma_deg": 0.0, "vel_sigma_ms": 0.0},
            {"scenario_key": "vbar_approach", "max_accel": 0.005, "disturbance_accel": 0.02},
        ):
            assert client.post("/api/simulate", json=payload).status_code == 200

        with client.websocket_connect("/ws/simulate") as ws:
            ws.send_json({"controller_type": "bogus"})
            msg = ws.receive_json()
            assert msg["type"] == "error"
