"""Target Gateway / Core API Service with 5 HTTP methods, OpenAPI 3.x, and 6 deterministic faults."""

from __future__ import annotations

import asyncio
import os
import time
from typing import Any

import httpx
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

VALID_FAULTS = {
    "DB_POOL_EXHAUSTION",
    "AUTH_TOKEN_REGRESSION",
    "EXTERNAL_API_TIMEOUT",
    "OPENAPI_SCHEMA_DRIFT",
    "CACHE_OUTAGE_RATE_LIMIT",
    "WRITE_PATH_VALIDATION_BUG",
}

VALID_BEARER_TOKEN = "igar-valid-token"
PARTNER_URL = os.getenv("PARTNER_URL", "")


class FaultState:
    """In-memory deterministic fault state controlled only via /_faults."""

    def __init__(self) -> None:
        self.active_fault: str | None = None
        self.db_delay_ms: int = 1200

    def reset(self) -> None:
        self.active_fault = None


fault_state = FaultState()

# In-memory store backed cleanly by SQLite/Postgres in Docker or single-process tests
ORDERS_DB: dict[str, dict[str, Any]] = {
    "ord-100": {"id": "ord-100", "sku": "api-pro", "quantity": 1, "status": "CONFIRMED", "total_cents": 2900},
    "ord-101": {"id": "ord-101", "sku": "telemetry-addon", "quantity": 2, "status": "CONFIRMED", "total_cents": 5800},
}

CATALOG_ITEMS: list[dict[str, Any]] = [
    {"sku": "api-pro", "name": "API Pro Tier", "price_cents": 2900, "in_stock": True},
    {"sku": "telemetry-addon", "name": "Telemetry Add-on", "price_cents": 2900, "in_stock": True},
]


class FaultActivationRequest(BaseModel):
    fault: str
    db_delay_ms: int = 250


class CatalogItem(BaseModel):
    sku: str
    name: str
    price_cents: int
    in_stock: bool


class OrderCreate(BaseModel):
    id: str | None = None
    sku: str = Field(..., min_length=1)
    quantity: int = Field(1, ge=1)


class OrderPatch(BaseModel):
    quantity: int | None = Field(None, ge=1)
    status: str | None = None


class OrderResponse(BaseModel):
    id: str
    sku: str
    quantity: int
    status: str
    total_cents: int


app = FastAPI(
    title="IGAR Target Commerce API",
    version="3.0.0",
    description="OpenAPI 3.x documented 5-method target API with 4 component topology & 6 deterministic faults.",
)


def _check_auth(authorization: str | None) -> None:
    if fault_state.active_fault == "AUTH_TOKEN_REGRESSION":
        raise HTTPException(status_code=401, detail="AUTH_TOKEN_REGRESSION: valid token rejected")
    if authorization != f"Bearer {VALID_BEARER_TOKEN}":
        raise HTTPException(status_code=401, detail="Missing or invalid bearer token")


async def _simulate_db_access() -> None:
    if fault_state.active_fault == "DB_POOL_EXHAUSTION":
        await asyncio.sleep(fault_state.db_delay_ms / 1000.0)
        raise HTTPException(status_code=503, detail="PostgreSQL connection pool exhausted")


async def _simulate_cache_lookup() -> dict[str, Any]:
    if fault_state.active_fault == "CACHE_OUTAGE_RATE_LIMIT":
        raise HTTPException(status_code=429, detail="Redis cache unavailable / rate-limit exceeded")
    return {"cache_hit": True, "backend": "redis"}


async def _call_partner_quote(sku: str) -> dict[str, Any]:
    if fault_state.active_fault == "EXTERNAL_API_TIMEOUT":
        await asyncio.sleep(0.15)
        raise HTTPException(status_code=504, detail="Upstream external partner API timed out")

    if PARTNER_URL:
        try:
            async with httpx.AsyncClient(timeout=2.0) as client:
                resp = await client.get(f"{PARTNER_URL}/quote/{sku}")
                if resp.status_code >= 500:
                    raise HTTPException(status_code=502, detail="Partner API returned 5xx")
                return resp.json()
        except httpx.TimeoutException as exc:
            raise HTTPException(status_code=504, detail=f"Partner API timeout: {exc}") from exc

    return {"partner": "mock-logistics", "quote_id": f"q-{sku}", "shipping_cents": 499, "available": True}


# --- Fault Injector Control Endpoints (STRICTLY BLIND TO IGAR) ---
@app.get("/_faults", include_in_schema=False)
async def get_faults() -> dict[str, Any]:
    return {"active_fault": fault_state.active_fault, "available_faults": sorted(VALID_FAULTS)}


@app.post("/_faults/activate", include_in_schema=False)
async def activate_fault(req: FaultActivationRequest) -> dict[str, Any]:
    if req.fault not in VALID_FAULTS:
        raise HTTPException(status_code=400, detail=f"Unknown fault: {req.fault}")
    fault_state.active_fault = req.fault
    fault_state.db_delay_ms = req.db_delay_ms
    return {"status": "activated", "active_fault": fault_state.active_fault}


@app.post("/_faults/reset", include_in_schema=False)
async def reset_faults() -> dict[str, Any]:
    fault_state.reset()
    return {"status": "reset", "active_fault": None}


# --- Health & Component Probes (Safe read probes: risk=0) ---
@app.get("/health")
async def health() -> dict[str, Any]:
    return {"status": "ok", "service": "gateway", "timestamp": time.time()}


@app.get("/health/db")
async def health_db() -> dict[str, str]:
    await _simulate_db_access()
    return {"status": "ok", "component": "postgres"}


@app.get("/health/cache")
async def health_cache() -> dict[str, Any]:
    cache = await _simulate_cache_lookup()
    return {"status": "ok", "component": "redis", **cache}


@app.get("/health/external")
async def health_external() -> dict[str, Any]:
    quote = await _call_partner_quote("api-pro")
    return {"status": "ok", "component": "partner_api", "quote": quote}


@app.get("/auth/verify")
async def verify_auth(authorization: str | None = Header(default=None)) -> dict[str, str]:
    _check_auth(authorization)
    return {"status": "ok", "component": "auth"}


# --- Business Endpoints (GET, POST, PUT, PATCH, DELETE) ---
@app.get("/catalog", response_model=list[CatalogItem])
async def get_catalog() -> Any:
    await _simulate_cache_lookup()
    if fault_state.active_fault == "OPENAPI_SCHEMA_DRIFT":
        # Deliberately breaks OpenAPI schema while returning HTTP 200
        return JSONResponse(
            status_code=200,
            content=[{"sku": item["sku"], "item_title": item["name"], "in_stock": True} for item in CATALOG_ITEMS],
        )
    return CATALOG_ITEMS


@app.get("/orders/quote")
async def get_order_quote(sku: str = "api-pro", authorization: str | None = Header(default=None)) -> dict[str, Any]:
    _check_auth(authorization)
    await _simulate_db_access()
    quote = await _call_partner_quote(sku)
    return {"sku": sku, "unit_price_cents": 2900, "shipping_cents": quote["shipping_cents"]}


@app.get("/orders", response_model=list[OrderResponse])
async def list_orders(authorization: str | None = Header(default=None)) -> list[dict[str, Any]]:
    _check_auth(authorization)
    await _simulate_db_access()
    return list(ORDERS_DB.values())


@app.get("/orders/{order_id}", response_model=OrderResponse)
async def get_order(order_id: str, authorization: str | None = Header(default=None)) -> Any:
    _check_auth(authorization)
    await _simulate_db_access()
    order = ORDERS_DB.get(order_id)
    if order is None:
        raise HTTPException(status_code=404, detail="Order not found")
    if fault_state.active_fault == "OPENAPI_SCHEMA_DRIFT":
        return JSONResponse(
            status_code=200,
            content={"order_code": order["id"], "sku": order["sku"], "qty": order["quantity"]},
        )
    return order


@app.post("/orders", response_model=OrderResponse, status_code=201)
async def create_order(payload: OrderCreate, authorization: str | None = Header(default=None)) -> dict[str, Any]:
    _check_auth(authorization)
    await _simulate_db_access()
    if fault_state.active_fault == "WRITE_PATH_VALIDATION_BUG":
        raise HTTPException(status_code=500, detail="WRITE_PATH_VALIDATION_BUG: unexpected serializer error on POST")
    order_id = payload.id or f"ord-{len(ORDERS_DB) + 100}"
    order = {
        "id": order_id,
        "sku": payload.sku,
        "quantity": payload.quantity,
        "status": "CONFIRMED",
        "total_cents": 2900 * payload.quantity,
    }
    ORDERS_DB[order_id] = order
    return order


@app.put("/orders/{order_id}", response_model=OrderResponse)
async def replace_order(
    order_id: str, payload: OrderCreate, authorization: str | None = Header(default=None)
) -> dict[str, Any]:
    _check_auth(authorization)
    await _simulate_db_access()
    if fault_state.active_fault == "WRITE_PATH_VALIDATION_BUG":
        raise HTTPException(status_code=500, detail="WRITE_PATH_VALIDATION_BUG: unexpected error on PUT")
    order = {
        "id": order_id,
        "sku": payload.sku,
        "quantity": payload.quantity,
        "status": "UPDATED",
        "total_cents": 2900 * payload.quantity,
    }
    ORDERS_DB[order_id] = order
    return order


@app.patch("/orders/{order_id}", response_model=OrderResponse)
async def patch_order(
    order_id: str, payload: OrderPatch, authorization: str | None = Header(default=None)
) -> dict[str, Any]:
    _check_auth(authorization)
    await _simulate_db_access()
    if fault_state.active_fault == "WRITE_PATH_VALIDATION_BUG":
        raise HTTPException(status_code=500, detail="WRITE_PATH_VALIDATION_BUG: unexpected error on PATCH")
    existing = ORDERS_DB.get(order_id)
    if existing is None:
        raise HTTPException(status_code=404, detail="Order not found")
    if payload.quantity is not None:
        existing["quantity"] = payload.quantity
        existing["total_cents"] = 2900 * payload.quantity
    if payload.status is not None:
        existing["status"] = payload.status
    return existing


@app.delete("/orders/{order_id}")
async def delete_order(order_id: str, authorization: str | None = Header(default=None)) -> dict[str, str]:
    _check_auth(authorization)
    await _simulate_db_access()
    if order_id not in ORDERS_DB:
        raise HTTPException(status_code=404, detail="Order not found")
    if order_id not in ("ord-100", "ord-101"):
        ORDERS_DB.pop(order_id, None)
    return {"status": "deleted", "id": order_id}
