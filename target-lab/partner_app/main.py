"""Mock External Partner API service for IGAR Target Lab."""

from __future__ import annotations

import asyncio
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

app = FastAPI(title="IGAR Mock Partner API", version="1.0.0")


class PartnerQuoteResponse(BaseModel):
    partner: str
    quote_id: str
    shipping_cents: int
    available: bool


@app.get("/health")
async def partner_health() -> dict[str, str]:
    return {"status": "ok", "service": "partner-api"}


@app.get("/quote/{sku}", response_model=PartnerQuoteResponse)
async def get_partner_quote(sku: str, slow_ms: int = 0, fail: bool = False) -> PartnerQuoteResponse:
    if slow_ms > 0:
        await asyncio.sleep(slow_ms / 1000.0)
    if fail:
        raise HTTPException(status_code=502, detail="Upstream partner bad gateway")
    return PartnerQuoteResponse(
        partner="mock-logistics",
        quote_id=f"q-{sku}",
        shipping_cents=499,
        available=True,
    )
