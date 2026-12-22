"""Integration tests for the 6-fault Target Lab and 4-strategy benchmark."""

from __future__ import annotations

import sys
from pathlib import Path

from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR / "target-lab"))

from benchmark.run_benchmark import run_full_benchmark
from gateway_app.main import app


def test_five_http_methods_and_openapi_spec() -> None:
    client = TestClient(app)
    client.post("/_faults/reset")
    headers = {"Authorization": "Bearer igar-valid-token"}

    spec = client.get("/openapi.json")
    assert spec.status_code == 200
    assert spec.json()["openapi"].startswith("3.")

    assert client.get("/orders", headers=headers).status_code == 200
    created = client.post("/orders", headers=headers, json={"id": "ord-test", "sku": "api-pro", "quantity": 1})
    assert created.status_code == 201
    assert client.put("/orders/ord-test", headers=headers, json={"sku": "api-pro", "quantity": 2}).status_code == 200
    assert client.patch("/orders/ord-test", headers=headers, json={"quantity": 3}).status_code == 200
    assert client.delete("/orders/ord-test", headers=headers).status_code == 200


def test_all_six_faults_and_benchmark() -> None:
    client = TestClient(app)
    report = run_full_benchmark(client=client, repeats_per_fault=8, num_seeds=3, probe_noise_rate=0.12)

    assert report["zero_data_leakage"] is True
    assert report["measured_recovery_telemetry"]["error_rate"] == 0.0
    assert report["recovery_verification"]["status"] == "VERIFIED_RECOVERED"
    assert "paired_95ci_vs_baselines" in report
    assert "confidence_threshold_sweep" in report
    assert "Lowest-Risk-Cheapest" in report["strategies"]
    assert "Ablation: Pure IG" in report["strategies"]
    assert len(report["unseen_fault_open_set"]["per_held_out_fault"]) == 6
    assert report["unseen_fault_open_set"]["unknown_abstention_rate"] >= 0.50

    adaptive = report["strategies"]["Evidence-Aware Adaptive"]
    fixed = report["strategies"]["Fixed"]

    assert adaptive["top1_accuracy"] >= 0.65
    assert adaptive["avg_cost_seconds"] < fixed["avg_cost_seconds"]
    assert adaptive["avg_risk_incurred"] < fixed["avg_risk_incurred"]
