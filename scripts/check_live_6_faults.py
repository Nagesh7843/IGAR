"""Live HTTP end-to-end verification across all 6 Target Lab fault scenarios.

Prerequisites:
  - Target Lab running on http://127.0.0.1:8010
  - IGAR Backend running on http://127.0.0.1:8000
"""

from __future__ import annotations

import sys
import httpx

TARGET_URL = "http://127.0.0.1:8010"
BACKEND_URL = "http://127.0.0.1:8000"

FAULTS = [
    "DB_POOL_EXHAUSTION",
    "AUTH_TOKEN_REGRESSION",
    "EXTERNAL_API_TIMEOUT",
    "OPENAPI_SCHEMA_DRIFT",
    "CACHE_OUTAGE_RATE_LIMIT",
    "WRITE_PATH_VALIDATION_BUG",
]


def main() -> int:
    t = httpx.Client(base_url=TARGET_URL, timeout=10.0)
    b = httpx.Client(base_url=BACKEND_URL, timeout=10.0)

    # Verify idempotent OpenAPI import
    spec = t.get("/openapi.json").json()
    imp1 = b.post("/api/openapi/import", json={"spec": spec}).json()
    imp2 = b.post("/api/openapi/import", json={"spec": spec}).json()
    print(f"OpenAPI import added={imp1['imported_count']} (re-import added={imp2['imported_count']})")
    assert imp2["imported_count"] == 0, "OpenAPI import produced duplicate tests"

    failures = 0
    for fault in FAULTS:
        b.post("/api/telemetry/reset")
        t.post("/_faults/activate", json={"fault": fault, "db_delay_ms": 50})
        if fault == "WRITE_PATH_VALIDATION_BUG":
            b.post("/api/telemetry/simulate-traffic")
        else:
            b.post("/api/telemetry/probe")

        d = b.post("/api/incidents/detect", json={"title": fault}).json()
        inc_id = d.get("incident_id")
        diag = b.post(
            f"/api/incidents/{inc_id}/diagnose",
            json={"strategy": "Evidence-Aware Adaptive", "risk_penalty_lambda": 1.0},
        ).json()
        t.post("/_faults/reset")
        rec = b.post(f"/api/incidents/{inc_id}/verify-recovery").json()

        ok = (
            bool(d.get("anomaly_detected"))
            and diag["predicted_cause_id"] == fault
            and rec["status"] == "VERIFIED_RECOVERED"
        )
        if not ok:
            failures += 1
        print(
            f"{fault}: detected={d.get('anomaly_detected')} pred={diag['predicted_cause_id']} "
            f"conf={diag['final_confidence']} tests={diag['tests_executed']} "
            f"risk={diag['total_risk_incurred']} recovery={rec['status']}"
        )

    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
