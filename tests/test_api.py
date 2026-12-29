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
        assert len(comp.json()["comparisons"]) == 3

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
