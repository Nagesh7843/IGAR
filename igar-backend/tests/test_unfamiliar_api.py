"""Black-box integration test against an independent, unfamiliar Inventory API."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient
from pydantic import BaseModel, Field

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR / "igar-ranker-core"))
sys.path.insert(0, str(ROOT_DIR / "target-lab"))
sys.path.insert(0, str(ROOT_DIR / "igar-backend"))

from app.main import app as igar_app, set_target_client


class InventoryItem(BaseModel):
    sku: str
    stock: int = Field(..., ge=0)


class ReserveRequest(BaseModel):
    sku: str = Field(..., min_length=1)
    quantity: int = Field(..., ge=1)


class ReserveResponse(BaseModel):
    reserved: bool
    sku: str
    quantity: int


def build_inventory_api() -> tuple[FastAPI, dict[str, str]]:
    """Create a completely separate Inventory API (no Redis, own API key, OpenAPI 3.x)."""
    inv_app = FastAPI(title="Warehouse Inventory API", version="1.0.0")
    mode = {"fault": "none"}  # none | 503 | slow | bad_data | reserve_500

    def _auth(x_inventory_key: str | None) -> None:
        if x_inventory_key != "inv-secret-99":
            raise HTTPException(status_code=401, detail="Missing or invalid X-Inventory-Key")

    @inv_app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @inv_app.get("/suppliers")
    async def suppliers(x_inventory_key: str | None = Header(default=None)) -> dict[str, Any]:
        _auth(x_inventory_key)
        if mode["fault"] == "503":
            raise HTTPException(status_code=503, detail="Supplier upstream unavailable")
        if mode["fault"] == "slow":
            await asyncio.sleep(0.9)
        return {"suppliers": ["acme-warehouse"]}

    @inv_app.get("/inventory", response_model=list[InventoryItem])
    async def get_inventory(x_inventory_key: str | None = Header(default=None)) -> Any:
        _auth(x_inventory_key)
        if mode["fault"] == "bad_data":
            # Returns HTTP 200 with impossible stock=-999 violating Field(..., ge=0)
            return JSONResponse(status_code=200, content=[{"sku": "widget-1", "stock": -999}])
        return [{"sku": "widget-1", "stock": 42}]

    @inv_app.post("/inventory/reserve", response_model=ReserveResponse)
    async def reserve(
        payload: ReserveRequest, x_inventory_key: str | None = Header(default=None)
    ) -> dict[str, Any]:
        _auth(x_inventory_key)
        if mode["fault"] == "reserve_500":
            raise HTTPException(status_code=500, detail="Inventory reservation DB lock failure")
        return {"reserved": True, "sku": payload.sku, "quantity": payload.quantity}

    return inv_app, mode


def test_unfamiliar_inventory_api_all_scenarios() -> None:
    inv_app, mode = build_inventory_api()
    inv_client = TestClient(inv_app)
    set_target_client(inv_client)
    igar_client = TestClient(igar_app)

    spec = inv_client.get("/openapi.json").json()
    pid = "proj-inventory-test"

    # Clean up if previous run existed in local sqlite DB (or use unique project id)
    import uuid
    pid = f"proj-inv-{uuid.uuid4().hex[:6]}"

    imp = igar_client.post(
        "/api/openapi/import",
        json={
            "spec": spec,
            "project_id": pid,
            "project_name": "Warehouse Inventory API",
            "base_url": "http://127.0.0.1:9009",
            "auth_type": "api_key",
            "auth_header_name": "X-Inventory-Key",
            "auth_token": "inv-secret-99",
        },
    )
    assert imp.status_code == 200
    assert imp.json()["imported_count"] == 4

    ov = igar_client.get(f"/api/overview?project_id={pid}").json()
    test_paths = {t["path"] for t in ov["tests"]}
    # 1. Zero lab probe leakage!
    assert "/health/cache" not in test_paths
    assert "/health/db" not in test_paths
    assert test_paths == {"/health", "/suppliers", "/inventory", "/inventory/reserve"}

    # 2. Healthy API with its own auth + auto-generated POST body -> NO false incident, NO 422
    mode["fault"] = "none"
    sim_ok = igar_client.post(f"/api/telemetry/simulate-traffic?project_id={pid}")
    assert sim_ok.status_code == 200
    assert sim_ok.json()["telemetry"]["anomalous"] is False
    assert all(item["status_code"] == 200 for item in sim_ok.json()["traffic"])
    det_ok = igar_client.post("/api/incidents/detect", json={"project_id": pid})
    assert det_ok.json()["anomaly_detected"] is False

    # 3. 503 outage -> detected and diagnosed as UNKNOWN_CAUSE (never Redis)
    igar_client.post(f"/api/telemetry/reset?project_id={pid}")
    mode["fault"] = "503"
    igar_client.post(f"/api/telemetry/probe?project_id={pid}")
    det_503 = igar_client.post("/api/incidents/detect", json={"project_id": pid}).json()
    assert det_503["anomaly_detected"] is True
    diag_503 = igar_client.post(f"/api/incidents/{det_503['incident_id']}/diagnose", json={}).json()
    assert diag_503["predicted_cause_id"] == "UNKNOWN_CAUSE"

    # 4. 900ms latency (> 800ms anomaly threshold) -> detected & UNKNOWN_CAUSE
    igar_client.post(f"/api/telemetry/reset?project_id={pid}")
    mode["fault"] = "slow"
    igar_client.post(f"/api/telemetry/probe?project_id={pid}")
    det_slow = igar_client.post("/api/incidents/detect", json={"project_id": pid}).json()
    assert det_slow["anomaly_detected"] is True
    assert det_slow["top_cause"] == "UNKNOWN_CAUSE"

    # 5. Impossible data (stock = -999 violating minimum: 0) -> detected via OpenAPI value rule!
    igar_client.post(f"/api/telemetry/reset?project_id={pid}")
    mode["fault"] = "bad_data"
    igar_client.post(f"/api/telemetry/probe?project_id={pid}")
    det_bad = igar_client.post("/api/incidents/detect", json={"project_id": pid}).json()
    assert det_bad["anomaly_detected"] is True
    assert det_bad["telemetry"]["schema_drift_count"] >= 1
    assert det_bad["top_cause"] == "UNKNOWN_CAUSE"

    # 6. Write failure (POST /inventory/reserve -> 500) -> detected via write monitoring!
    igar_client.post(f"/api/telemetry/reset?project_id={pid}")
    mode["fault"] = "reserve_500"
    igar_client.post(f"/api/telemetry/probe?project_id={pid}&include_writes=true")
    det_write = igar_client.post("/api/incidents/detect", json={"project_id": pid}).json()
    assert det_write["anomaly_detected"] is True
    assert det_write["telemetry"]["write_error_rate"] == 1.0
    assert det_write["top_cause"] == "UNKNOWN_CAUSE"


def test_unsafe_ssrf_targets_blocked_before_storage() -> None:
    igar_client = TestClient(igar_app)
    for bad_url in ("http://169.254.169.254", "http://10.0.0.5", "http://192.168.1.10"):
        res = igar_client.post(
            "/api/projects",
            json={"name": "Unsafe Target", "base_url": bad_url},
        )
        assert res.status_code == 400

    projects = igar_client.get("/api/projects").json()["projects"]
    urls = {p["base_url"] for p in projects}
    assert "http://169.254.169.254" not in urls
    assert "http://10.0.0.5" not in urls
    assert "http://192.168.1.10" not in urls
