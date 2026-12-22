"""IGAR Reliability Backend FastAPI server."""

from __future__ import annotations

import json
import os
import sys
import uuid
from pathlib import Path
from typing import Any

import httpx
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sqlalchemy.orm import Session

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR / "target-lab") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / "target-lab"))

from .db import Base, SessionLocal, engine, get_db
from .engine import (
    DEFAULT_CAUSES,
    DEFAULT_PROJECT_ID,
    OfflineLearningState,
    build_evidence_bundle,
    compute_telemetry_summary,
    execute_http_test,
    open_incident_from_telemetry,
    run_adaptive_diagnosis,
    seed_default_project,
    validate_target_url,
    verify_incident_recovery,
)
from .models import (
    ApiRequestModel,
    DependencyEdge,
    DiagnosticRun,
    ExperimentBenchmark,
    Incident,
    InvestigationHypothesis,
    Project,
    SelectedTestExecution,
    ServiceNode,
    TelemetrySample,
    TestCaseModel,
)

TARGET_BASE_URL = os.getenv("TARGET_BASE_URL", "http://127.0.0.1:8010")
LEARNED_STATE_PATH = Path(__file__).resolve().parents[1] / "learned_state.json"

Base.metadata.create_all(bind=engine)
learning_state = OfflineLearningState(LEARNED_STATE_PATH)

with SessionLocal() as _init_db:
    seed_default_project(_init_db, TARGET_BASE_URL)

# Optional dependency injection override for in-process testing against target-lab
_custom_target_client: Any = None


def set_target_client(client: Any) -> None:
    global _custom_target_client
    _custom_target_client = client


def _get_target_client() -> httpx.Client | Any:
    if _custom_target_client is not None:
        return _custom_target_client
    return httpx.Client(timeout=5.0)


app = FastAPI(
    title="IGAR Reliability Engine API",
    version="0.1.0",
    description="Telemetry, Topology, Adaptive Diagnostic Selection, Pure-CPU Offline Learning & Recovery Verification",
)

allowed_origins = [
    o.strip()
    for o in os.getenv(
        "CORS_ALLOWED_ORIGINS",
        "http://localhost:1420,http://127.0.0.1:1420,tauri://localhost",
    ).split(",")
    if o.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "PATCH"],
    allow_headers=["Content-Type", "X-IGAR-API-Key"],
)


def verify_api_key(x_igar_api_key: str | None = Header(default=None)) -> None:
    """Enforce X-IGAR-API-Key on mutating routes when IGAR_API_KEY is configured."""
    expected = os.getenv("IGAR_API_KEY", "")
    if expected and x_igar_api_key != expected:
        raise HTTPException(status_code=401, detail="Invalid or missing X-IGAR-API-Key")


class TrafficSampleIn(BaseModel):
    method: str = "GET"
    path: str
    component: str = "gateway"
    status_code: int
    latency_ms: float
    is_timeout: bool = False
    schema_drift: bool = False
    source: str = "manual"


class OpenApiImportIn(BaseModel):
    spec: dict[str, Any]
    base_url: str | None = None


class TestLabelUpdateIn(BaseModel):
    cost_seconds: float | None = None
    risk: int | None = None
    target_component: str | None = None
    enabled: bool | None = None


class OpenIncidentIn(BaseModel):
    title: str | None = None


class DiagnoseIn(BaseModel):
    strategy: str = "Evidence-Aware Adaptive"
    risk_penalty_lambda: float = 1.0


class LearnIncidentIn(BaseModel):
    confirmed_cause_id: str


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "service": "igar-backend",
        "offline_mode": "pure_cpu",
        "observed_episodes": learning_state.learner.observed_episodes,
        "classifier_updates": learning_state.classifier.updates_count,
    }


@app.get("/api/overview")
def get_overview(db: Session = Depends(get_db)) -> dict[str, Any]:
    project = db.get(Project, DEFAULT_PROJECT_ID)
    summary = compute_telemetry_summary(db, DEFAULT_PROJECT_ID)
    nodes = db.query(ServiceNode).filter_by(project_id=DEFAULT_PROJECT_ID).all()
    edges = db.query(DependencyEdge).filter_by(project_id=DEFAULT_PROJECT_ID).all()
    tests = db.query(TestCaseModel).filter_by(project_id=DEFAULT_PROJECT_ID).all()
    incidents = (
        db.query(Incident)
        .filter_by(project_id=DEFAULT_PROJECT_ID)
        .order_by(Incident.created_at.desc())
        .limit(10)
        .all()
    )
    latest_bench = (
        db.query(ExperimentBenchmark).order_by(ExperimentBenchmark.created_at.desc()).first()
    )
    return {
        "project": {
            "id": project.id if project else DEFAULT_PROJECT_ID,
            "name": project.name if project else "IGAR Target",
            "base_url": project.base_url if project else TARGET_BASE_URL,
        },
        "telemetry": summary,
        "topology": {
            "nodes": [{"id": n.id, "label": n.label, "kind": n.kind, "status": n.status} for n in nodes],
            "edges": [
                {"source": e.source_node, "target": e.target_node, "relation": e.relation} for e in edges
            ],
        },
        "tests": [
            {
                "id": t.id,
                "name": t.name,
                "method": t.method,
                "path": t.path,
                "target_component": t.target_component,
                "cost_seconds": t.cost_seconds,
                "risk": t.risk,
                "enabled": t.enabled,
            }
            for t in tests
        ],
        "incidents": [
            {
                "id": i.id,
                "title": i.title,
                "status": i.status,
                "top_hypothesis_cause": i.top_hypothesis_cause,
                "top_confidence": i.top_confidence,
                "confirmed_cause_id": i.confirmed_cause_id,
                "learned_from": i.learned_from,
            }
            for i in incidents
        ],
        "causes": [{"id": c.id, "name": c.name, "component": c.component} for c in DEFAULT_CAUSES],
        "learning_stats": {
            "observed_episodes": learning_state.learner.observed_episodes,
            "classifier_updates": learning_state.classifier.updates_count,
        },
        "latest_benchmark": json.loads(latest_bench.report_json) if latest_bench else None,
    }


@app.post("/api/openapi/import", dependencies=[Depends(verify_api_key)])
def import_openapi(payload: OpenApiImportIn, db: Session = Depends(get_db)) -> dict[str, Any]:
    spec = payload.spec
    paths = spec.get("paths", {})
    if payload.base_url:
        try:
            validated = validate_target_url(payload.base_url)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        project = db.get(Project, DEFAULT_PROJECT_ID)
        if project:
            project.base_url = validated
            db.commit()

    existing_pairs = {
        (t.method.upper(), t.path)
        for t in db.query(TestCaseModel).filter_by(project_id=DEFAULT_PROJECT_ID).all()
    }
    imported = 0
    for path, ops in paths.items():
        if not isinstance(ops, dict):
            continue
        resolved_path = path.replace("{order_id}", "ord-100")
        if "{" in resolved_path:
            continue
        for method_raw, op_obj in ops.items():
            method = method_raw.upper()
            if method not in ("GET", "POST", "PUT", "PATCH", "DELETE"):
                continue
            if (method, resolved_path) in existing_pairs or (method, path) in existing_pairs:
                continue
            tid = f"oa_{method.lower()}_{resolved_path.strip('/').replace('/', '_') or 'root'}"
            if db.get(TestCaseModel, tid) is not None:
                continue
            existing_pairs.add((method, resolved_path))
            risk = 0 if method == "GET" else 2
            comp = "gateway"
            if "db" in resolved_path:
                comp = "postgres"
            elif "cache" in resolved_path:
                comp = "redis"
            elif "external" in resolved_path or "quote" in resolved_path:
                comp = "partner_api"
            elif "auth" in resolved_path:
                comp = "auth"
            elif method != "GET":
                comp = "write_pipeline"

            name = (op_obj or {}).get("summary") or f"{method} {resolved_path}"
            req_id = f"req_{tid}"
            db.add(
                ApiRequestModel(
                    id=req_id,
                    project_id=DEFAULT_PROJECT_ID,
                    name=name[:128],
                    method=method,
                    path=resolved_path,
                    target_component=comp,
                )
            )
            db.add(
                TestCaseModel(
                    id=tid,
                    project_id=DEFAULT_PROJECT_ID,
                    request_id=req_id,
                    name=name[:128],
                    method=method,
                    path=resolved_path,
                    target_component=comp,
                    cost_seconds=0.5,
                    risk=risk,
                )
            )
            imported += 1
    db.commit()
    return {"imported_count": imported}


@app.patch("/api/tests/{test_id}", dependencies=[Depends(verify_api_key)])
def update_test_labels(test_id: str, payload: TestLabelUpdateIn, db: Session = Depends(get_db)) -> dict[str, Any]:
    test = db.get(TestCaseModel, test_id)
    if test is None:
        raise HTTPException(status_code=404, detail="Test not found")
    if payload.cost_seconds is not None:
        if payload.cost_seconds <= 0:
            raise HTTPException(status_code=400, detail="cost_seconds must be > 0")
        test.cost_seconds = payload.cost_seconds
    if payload.risk is not None:
        if payload.risk not in (0, 1, 2):
            raise HTTPException(status_code=400, detail="risk must be 0, 1, or 2")
        test.risk = payload.risk
    if payload.target_component is not None:
        test.target_component = payload.target_component
    if payload.enabled is not None:
        test.enabled = payload.enabled
    db.commit()
    return {"status": "updated", "test_id": test_id, "cost_seconds": test.cost_seconds, "risk": test.risk}


@app.post("/api/telemetry", dependencies=[Depends(verify_api_key)])
def ingest_telemetry(sample: TrafficSampleIn, db: Session = Depends(get_db)) -> dict[str, Any]:
    db.add(
        TelemetrySample(
            project_id=DEFAULT_PROJECT_ID,
            method=sample.method.upper(),
            path=sample.path,
            component=sample.component,
            status_code=sample.status_code,
            latency_ms=sample.latency_ms,
            is_timeout=sample.is_timeout,
            schema_drift=sample.schema_drift,
            source=sample.source,
        )
    )
    db.commit()
    return compute_telemetry_summary(db, DEFAULT_PROJECT_ID)


@app.post("/api/telemetry/reset", dependencies=[Depends(verify_api_key)])
def reset_telemetry_window(db: Session = Depends(get_db)) -> dict[str, Any]:
    """Advance the telemetry watermark so subsequent incident detection sees only fresh samples."""
    project = db.get(Project, DEFAULT_PROJECT_ID)
    latest = (
        db.query(TelemetrySample)
        .filter_by(project_id=DEFAULT_PROJECT_ID)
        .order_by(TelemetrySample.id.desc())
        .first()
    )
    watermark = latest.id if latest else 0
    if project:
        project.telemetry_watermark_id = watermark
        db.commit()
    return {"status": "reset", "telemetry_watermark_id": watermark}


@app.post("/api/telemetry/simulate-traffic", dependencies=[Depends(verify_api_key)])
def simulate_mixed_traffic(db: Session = Depends(get_db)) -> dict[str, Any]:
    """Run a representative read+write traffic burst (including POST /orders) against target API."""
    project = db.get(Project, DEFAULT_PROJECT_ID)
    assert project is not None
    client = _get_target_client()
    try:
        tests = db.query(TestCaseModel).filter_by(project_id=DEFAULT_PROJECT_ID, enabled=True).all()
        traffic_paths = [("/catalog", "GET"), ("/orders", "GET"), ("/orders", "POST"), ("/health/external", "GET")]
        by_key = {(t.path, t.method): t for t in tests}
        results = []
        for path, method in traffic_paths:
            t = by_key.get((path, method))
            if t is None:
                continue
            outcome, cost, status_code, drift = execute_http_test(
                db, t, project.base_url, client, source="traffic"
            )
            results.append(
                {
                    "test_id": t.id,
                    "method": t.method,
                    "path": t.path,
                    "outcome": outcome,
                    "status_code": status_code,
                    "cost_seconds": cost,
                    "schema_drift": drift,
                }
            )
        return {"traffic": results, "telemetry": compute_telemetry_summary(db, DEFAULT_PROJECT_ID)}
    finally:
        if _custom_target_client is None:
            client.close()


@app.post("/api/telemetry/probe", dependencies=[Depends(verify_api_key)])
def probe_target_traffic(db: Session = Depends(get_db)) -> dict[str, Any]:
    """Send safe read probes to collect fresh telemetry from target API."""
    project = db.get(Project, DEFAULT_PROJECT_ID)
    assert project is not None
    client = _get_target_client()
    try:
        safe_tests = (
            db.query(TestCaseModel)
            .filter_by(project_id=DEFAULT_PROJECT_ID, enabled=True, risk=0)
            .all()
        )
        results = []
        for t in safe_tests:
            outcome, cost, status_code, drift = execute_http_test(
                db, t, project.base_url, client, source="probe"
            )
            results.append(
                {
                    "test_id": t.id,
                    "path": t.path,
                    "outcome": outcome,
                    "status_code": status_code,
                    "cost_seconds": cost,
                    "schema_drift": drift,
                }
            )
        summary = compute_telemetry_summary(db, DEFAULT_PROJECT_ID)
        return {"probes": results, "telemetry": summary}
    finally:
        if _custom_target_client is None:
            client.close()


@app.post("/api/incidents/detect", dependencies=[Depends(verify_api_key)])
def detect_and_open_incident(payload: OpenIncidentIn | None = None, db: Session = Depends(get_db)) -> dict[str, Any]:
    summary = compute_telemetry_summary(db, DEFAULT_PROJECT_ID)
    if not summary["anomalous"]:
        return {"anomaly_detected": False, "telemetry": summary}
    result = open_incident_from_telemetry(
        db=db,
        learning_state=learning_state,
        project_id=DEFAULT_PROJECT_ID,
        title=payload.title if payload else None,
    )
    return {"anomaly_detected": True, "telemetry": summary, **result}


@app.get("/api/incidents/{incident_id}")
def get_incident_detail(incident_id: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    inc = db.get(Incident, incident_id)
    if inc is None:
        raise HTTPException(status_code=404, detail="Incident not found")
    hyps = db.query(InvestigationHypothesis).filter_by(incident_id=incident_id).all()
    runs = db.query(DiagnosticRun).filter_by(incident_id=incident_id).all()
    execs = []
    for r in runs:
        rows = (
            db.query(SelectedTestExecution)
            .filter_by(run_id=r.id)
            .order_by(SelectedTestExecution.step.asc())
            .all()
        )
        execs.append(
            {
                "run_id": r.id,
                "strategy_name": r.strategy_name,
                "predicted_cause_id": r.predicted_cause_id,
                "final_confidence": r.final_confidence,
                "tests_executed": r.tests_executed,
                "total_cost_seconds": r.total_cost_seconds,
                "total_risk_incurred": r.total_risk_incurred,
                "stop_reason": r.stop_reason,
                "steps": [
                    {
                        "step": s.step,
                        "test_id": s.test_id,
                        "test_name": s.test_name,
                        "outcome": s.outcome,
                        "cost_seconds": s.cost_seconds,
                        "risk": s.risk,
                        "expected_ig_bits": s.expected_ig_bits,
                        "score": s.score,
                        "top_cause_after": s.top_cause_after,
                        "top_probability_after": s.top_probability_after,
                    }
                    for s in rows
                ],
            }
        )
    return {
        "incident": {
            "id": inc.id,
            "title": inc.title,
            "status": inc.status,
            "top_hypothesis_cause": inc.top_hypothesis_cause,
            "top_confidence": inc.top_confidence,
            "confirmed_cause_id": inc.confirmed_cause_id,
            "learned_from": inc.learned_from,
        },
        "hypotheses": [
            {
                "cause_id": h.cause_id,
                "cause_name": h.cause_name,
                "component": h.component,
                "posterior_probability": h.posterior_probability,
                "supporting_evidence": json.loads(h.evidence_json),
                "recommended_action": h.recommended_action,
            }
            for h in hyps
        ],
        "diagnostic_runs": execs,
    }


@app.post("/api/incidents/{incident_id}/diagnose", dependencies=[Depends(verify_api_key)])
def diagnose_incident(incident_id: str, payload: DiagnoseIn, db: Session = Depends(get_db)) -> dict[str, Any]:
    client = _get_target_client()
    try:
        return run_adaptive_diagnosis(
            db=db,
            learning_state=learning_state,
            incident_id=incident_id,
            http_client=client,
            strategy_name=payload.strategy,
            risk_penalty_lambda=payload.risk_penalty_lambda,
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    finally:
        if _custom_target_client is None:
            client.close()


@app.post("/api/incidents/{incident_id}/learn", dependencies=[Depends(verify_api_key)])
def learn_from_verified_incident(
    incident_id: str, payload: LearnIncidentIn, db: Session = Depends(get_db)
) -> dict[str, Any]:
    inc = db.get(Incident, incident_id)
    if inc is None:
        raise HTTPException(status_code=404, detail="Incident not found")
    runs = db.query(DiagnosticRun).filter_by(incident_id=incident_id).all()
    observed_outcomes: dict[str, str] = {}
    for r in runs:
        for step in db.query(SelectedTestExecution).filter_by(run_id=r.id).all():
            observed_outcomes[step.test_id] = step.outcome

    evidence = build_evidence_bundle(db, inc.project_id, incident_id)
    stats = learning_state.learn_from_incident(
        true_cause_id=payload.confirmed_cause_id,
        evidence=evidence,
        test_outcomes=observed_outcomes,
    )
    inc.confirmed_cause_id = payload.confirmed_cause_id
    inc.learned_from = True
    db.commit()
    return {"incident_id": incident_id, "confirmed_cause_id": payload.confirmed_cause_id, **stats}


@app.post("/api/incidents/{incident_id}/verify-recovery", dependencies=[Depends(verify_api_key)])
def verify_recovery_endpoint(incident_id: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    client = _get_target_client()
    try:
        return verify_incident_recovery(db=db, incident_id=incident_id, http_client=client)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    finally:
        if _custom_target_client is None:
            client.close()


@app.post("/api/benchmarks/run", dependencies=[Depends(verify_api_key)])
def run_benchmark_endpoint(db: Session = Depends(get_db)) -> dict[str, Any]:
    from benchmark.run_benchmark import run_full_benchmark

    client = _get_target_client() if _custom_target_client is not None else None
    report = run_full_benchmark(client=client, repeats_per_fault=8, num_seeds=3)
    bench_id = f"bench-{uuid.uuid4().hex[:8]}"
    db.add(ExperimentBenchmark(id=bench_id, report_json=json.dumps(report)))
    db.commit()
    return {"benchmark_id": bench_id, **report}
