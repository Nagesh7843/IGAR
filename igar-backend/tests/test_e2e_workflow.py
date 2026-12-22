"""End-to-end IGAR workflow test: detect -> investigate -> adaptively test -> self-learn -> verify recovery."""

from __future__ import annotations

import sys
from pathlib import Path

from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR / "igar-ranker-core"))
sys.path.insert(0, str(ROOT_DIR / "target-lab"))
sys.path.insert(0, str(ROOT_DIR / "igar-backend"))

from app.main import app as igar_app, set_target_client
from gateway_app.main import app as target_app


def test_full_incident_lifecycle_and_offline_self_learning() -> None:
    target_client = TestClient(target_app)
    set_target_client(target_client)
    igar_client = TestClient(igar_app)

    # 1. Inject deterministic fault (blindly via target-lab control endpoint)
    target_client.post("/_faults/activate", json={"fault": "EXTERNAL_API_TIMEOUT", "db_delay_ms": 15})

    # 2. IGAR probes target API and detects anomaly
    probe_resp = igar_client.post("/api/telemetry/probe")
    assert probe_resp.status_code == 200
    assert probe_resp.json()["telemetry"]["anomalous"] is True

    detect_resp = igar_client.post("/api/incidents/detect", json={"title": "Partner API degradation"})
    assert detect_resp.status_code == 200
    detect_data = detect_resp.json()
    assert detect_data["anomaly_detected"] is True
    incident_id = detect_data["incident_id"]

    # 3. Run Evidence-Aware Adaptive diagnosis (never reading /_faults)
    diag_resp = igar_client.post(
        f"/api/incidents/{incident_id}/diagnose",
        json={"strategy": "Evidence-Aware Adaptive", "risk_penalty_lambda": 1.0},
    )
    assert diag_resp.status_code == 200
    diag = diag_resp.json()
    assert diag["predicted_cause_id"] == "EXTERNAL_API_TIMEOUT"
    assert diag["total_risk_incurred"] == 0
    assert diag["final_confidence"] >= 0.90

    # 4. Pure-CPU offline self-learning from verified resolution
    before_obs = igar_client.get("/health").json()["observed_episodes"]
    learn_resp = igar_client.post(
        f"/api/incidents/{incident_id}/learn",
        json={"confirmed_cause_id": "EXTERNAL_API_TIMEOUT"},
    )
    assert learn_resp.status_code == 200
    assert learn_resp.json()["observed_episodes"] == before_obs + 1

    # 5. Fault is fixed -> IGAR verifies recovery -> VERIFIED_RECOVERED
    target_client.post("/_faults/reset")
    rec_resp = igar_client.post(f"/api/incidents/{incident_id}/verify-recovery")
    assert rec_resp.status_code == 200
    assert rec_resp.json()["status"] == "VERIFIED_RECOVERED"


def test_openapi_import_and_benchmark_endpoint() -> None:
    target_client = TestClient(target_app)
    set_target_client(target_client)
    igar_client = TestClient(igar_app)

    spec = target_client.get("/openapi.json").json()
    imp1 = igar_client.post("/api/openapi/import", json={"spec": spec})
    assert imp1.status_code == 200
    imp2 = igar_client.post("/api/openapi/import", json={"spec": spec})
    assert imp2.status_code == 200
    assert imp2.json()["imported_count"] == 0

    bench = igar_client.post("/api/benchmarks/run")
    assert bench.status_code == 200
    data = bench.json()
    assert data["zero_data_leakage"] is True
    assert data["strategies"]["Evidence-Aware Adaptive"]["top1_accuracy"] >= 0.65


def test_ssrf_and_api_key_guards(monkeypatch) -> None:
    target_client = TestClient(target_app)
    set_target_client(target_client)
    igar_client = TestClient(igar_app)

    spec = target_client.get("/openapi.json").json()
    # SSRF: metadata IP and unallowlisted external URLs must be rejected
    bad_meta = igar_client.post(
        "/api/openapi/import",
        json={"spec": spec, "base_url": "http://169.254.169.254/latest/meta-data"},
    )
    assert bad_meta.status_code == 400

    bad_lan = igar_client.post(
        "/api/openapi/import",
        json={"spec": spec, "base_url": "http://10.0.0.5:8080"},
    )
    assert bad_lan.status_code == 400

    bad_ext = igar_client.post(
        "/api/openapi/import",
        json={"spec": spec, "base_url": "https://example.com"},
    )
    assert bad_ext.status_code == 400

    # API key guard when IGAR_API_KEY is configured
    monkeypatch.setenv("IGAR_API_KEY", "secret-dev-key")
    unauth = igar_client.post("/api/telemetry/reset")
    assert unauth.status_code == 401
    auth = igar_client.post("/api/telemetry/reset", headers={"X-IGAR-API-Key": "secret-dev-key"})
    assert auth.status_code == 200
