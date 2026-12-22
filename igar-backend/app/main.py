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
from .openapi_utils import extract_operation_schemas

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
    project_id: str = DEFAULT_PROJECT_ID
    method: str = "GET"
    path: str
    component: str = "gateway"
    status_code: int
    latency_ms: float
    is_timeout: bool = False
    schema_drift: bool = False
    source: str = "manual"


class ProjectCreateIn(BaseModel):
    id: str | None = None
    name: str
    base_url: str
    auth_type: str = "none"  # none | bearer | api_key
    auth_header_name: str = "Authorization"
    auth_token: str = ""


class OpenApiImportIn(BaseModel):
    spec: dict[str, Any]
    project_id: str | None = None
    project_name: str | None = None
    base_url: str | None = None
    auth_type: str | None = None
    auth_header_name: str | None = None
    auth_token: str | None = None


class TestLabelUpdateIn(BaseModel):
    cost_seconds: float | None = None
    risk: int | None = None
    target_component: str | None = None
    enabled: bool | None = None
    sample_body_json: str | None = None


class OpenIncidentIn(BaseModel):
    project_id: str = DEFAULT_PROJECT_ID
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


@app.get("/api/projects")
def list_projects(db: Session = Depends(get_db)) -> dict[str, Any]:
    rows = db.query(Project).order_by(Project.created_at.asc()).all()
    return {
        "projects": [
            {
                "id": p.id,
                "name": p.name,
                "base_url": p.base_url,
                "is_lab_project": p.is_lab_project,
                "auth_type": p.auth_type,
                "auth_header_name": p.auth_header_name,
                "has_auth_token": bool(p.auth_token),
            }
            for p in rows
        ]
    }


@app.post("/api/projects", dependencies=[Depends(verify_api_key)])
def create_project(payload: ProjectCreateIn, db: Session = Depends(get_db)) -> dict[str, Any]:
    try:
        validated = validate_target_url(payload.base_url)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if payload.auth_type not in ("none", "bearer", "api_key"):
        raise HTTPException(status_code=400, detail="auth_type must be none, bearer, or api_key")

    pid = payload.id or f"proj-{uuid.uuid4().hex[:8]}"
    if db.get(Project, pid) is not None:
        raise HTTPException(status_code=409, detail=f"Project '{pid}' already exists")

    proj = Project(
        id=pid,
        name=payload.name,
        base_url=validated,
        openapi_url=f"{validated}/openapi.json",
        is_lab_project=False,
        auth_type=payload.auth_type,
        auth_header_name=payload.auth_header_name,
        auth_token=payload.auth_token,
    )
    db.add(proj)
    db.add(ServiceNode(id=f"{pid}_gateway", project_id=pid, label=payload.name, kind="service"))
    db.commit()
    return {
        "id": proj.id,
        "name": proj.name,
        "base_url": proj.base_url,
        "is_lab_project": proj.is_lab_project,
        "auth_type": proj.auth_type,
        "has_auth_token": bool(proj.auth_token),
    }


@app.get("/api/overview")
def get_overview(project_id: str = DEFAULT_PROJECT_ID, db: Session = Depends(get_db)) -> dict[str, Any]:
    project = db.get(Project, project_id)
    if project is None:
        raise HTTPException(status_code=404, detail=f"Project '{project_id}' not found")
    summary = compute_telemetry_summary(db, project_id)
    nodes = db.query(ServiceNode).filter_by(project_id=project_id).all()
    edges = db.query(DependencyEdge).filter_by(project_id=project_id).all()
    tests = db.query(TestCaseModel).filter_by(project_id=project_id).all()
    incidents = (
        db.query(Incident)
        .filter_by(project_id=project_id)
        .order_by(Incident.created_at.desc())
        .limit(10)
        .all()
    )
    latest_bench = (
        db.query(ExperimentBenchmark).order_by(ExperimentBenchmark.created_at.desc()).first()
    )
    return {
        "project": {
            "id": project.id,
            "name": project.name,
            "base_url": project.base_url,
            "is_lab_project": project.is_lab_project,
            "auth_type": project.auth_type,
            "has_auth_token": bool(project.auth_token),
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

    validated_base: str | None = None
    if payload.base_url:
        try:
            validated_base = validate_target_url(payload.base_url)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    if payload.project_id:
        target_pid = payload.project_id
    elif payload.project_name or validated_base:
        target_pid = f"proj-{uuid.uuid4().hex[:8]}"
    else:
        target_pid = DEFAULT_PROJECT_ID

    project = db.get(Project, target_pid)
    if project is None:
        if not validated_base:
            raise HTTPException(status_code=400, detail="base_url is required when creating a new project")
        project = Project(
            id=target_pid,
            name=payload.project_name or spec.get("info", {}).get("title") or target_pid,
            base_url=validated_base,
            openapi_url=f"{validated_base}/openapi.json",
            is_lab_project=False,
            auth_type=payload.auth_type or "none",
            auth_header_name=payload.auth_header_name or "Authorization",
            auth_token=payload.auth_token or "",
        )
        db.add(project)
        db.add(ServiceNode(id=f"{target_pid}_gateway", project_id=target_pid, label=project.name, kind="service"))
        db.commit()
    else:
        if validated_base:
            project.base_url = validated_base
        if payload.auth_type is not None:
            project.auth_type = payload.auth_type
        if payload.auth_header_name is not None:
            project.auth_header_name = payload.auth_header_name
        if payload.auth_token is not None:
            project.auth_token = payload.auth_token
        db.commit()

    existing_pairs = {
        (t.method.upper(), t.path)
        for t in db.query(TestCaseModel).filter_by(project_id=target_pid).all()
    }
    imported = 0
    for path, ops in paths.items():
        if not isinstance(ops, dict):
            continue
        resolved_path = path.replace("{order_id}", "ord-100") if project.is_lab_project else path
        if "{" in resolved_path:
            continue
        for method_raw, op_obj in ops.items():
            method = method_raw.upper()
            if method not in ("GET", "POST", "PUT", "PATCH", "DELETE"):
                continue
            if (method, resolved_path) in existing_pairs or (method, path) in existing_pairs:
                continue
            slug = resolved_path.strip("/").replace("/", "_") or "root"
            tid = f"oa_{target_pid}_{method.lower()}_{slug}"[:128]
            if db.get(TestCaseModel, tid) is not None:
                continue
            existing_pairs.add((method, resolved_path))
            risk = 0 if method == "GET" else 2
            comp = "gateway"
            if project.is_lab_project:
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

            op_dict = op_obj if isinstance(op_obj, dict) else {}
            sample_body, resp_schema = extract_operation_schemas(spec, op_dict)
            name = op_dict.get("summary") or f"{method} {resolved_path}"
            req_id = f"req_{tid}"[:128]
            db.add(
                ApiRequestModel(
                    id=req_id,
                    project_id=target_pid,
                    name=name[:128],
                    method=method,
                    path=resolved_path,
                    target_component=comp,
                    sample_body_json=json.dumps(sample_body) if sample_body is not None else "",
                    response_schema_json=json.dumps(resp_schema) if resp_schema else "{}",
                )
            )
            db.add(
                TestCaseModel(
                    id=tid,
                    project_id=target_pid,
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
    return {"project_id": target_pid, "imported_count": imported}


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
    if payload.sample_body_json is not None:
        req_model = db.get(ApiRequestModel, test.request_id)
        if req_model is not None:
            req_model.sample_body_json = payload.sample_body_json
    db.commit()
    return {"status": "updated", "test_id": test_id, "cost_seconds": test.cost_seconds, "risk": test.risk}


@app.post("/api/telemetry", dependencies=[Depends(verify_api_key)])
def ingest_telemetry(sample: TrafficSampleIn, db: Session = Depends(get_db)) -> dict[str, Any]:
    db.add(
        TelemetrySample(
            project_id=sample.project_id,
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
    return compute_telemetry_summary(db, sample.project_id)


@app.post("/api/telemetry/reset", dependencies=[Depends(verify_api_key)])
def reset_telemetry_window(project_id: str = DEFAULT_PROJECT_ID, db: Session = Depends(get_db)) -> dict[str, Any]:
    """Advance the telemetry watermark so subsequent incident detection sees only fresh samples."""
    project = db.get(Project, project_id)
    latest = (
        db.query(TelemetrySample)
        .filter_by(project_id=project_id)
        .order_by(TelemetrySample.id.desc())
        .first()
    )
    watermark = latest.id if latest else 0
    if project:
        project.telemetry_watermark_id = watermark
        db.commit()
    return {"status": "reset", "project_id": project_id, "telemetry_watermark_id": watermark}


@app.post("/api/telemetry/simulate-traffic", dependencies=[Depends(verify_api_key)])
def simulate_mixed_traffic(project_id: str = DEFAULT_PROJECT_ID, db: Session = Depends(get_db)) -> dict[str, Any]:
    """Run a representative read+write traffic burst against the project's own endpoints."""
    project = db.get(Project, project_id)
    if project is None:
        raise HTTPException(status_code=404, detail=f"Project '{project_id}' not found")
    client = _get_target_client()
    try:
        tests = db.query(TestCaseModel).filter_by(project_id=project_id, enabled=True).all()
        if project.is_lab_project:
            traffic_paths = {("/catalog", "GET"), ("/orders", "GET"), ("/orders", "POST"), ("/health/external", "GET")}
            selected = [t for t in tests if (t.path, t.method) in traffic_paths]
        else:
            selected = tests
        results = []
        for t in selected:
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
        return {"project_id": project_id, "traffic": results, "telemetry": compute_telemetry_summary(db, project_id)}
    finally:
        if _custom_target_client is None:
            client.close()


@app.post("/api/telemetry/probe", dependencies=[Depends(verify_api_key)])
def probe_target_traffic(
    project_id: str = DEFAULT_PROJECT_ID,
    include_writes: bool = False,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Send safe read probes (or read+write if include_writes=True) for a specific project."""
    project = db.get(Project, project_id)
    if project is None:
        raise HTTPException(status_code=404, detail=f"Project '{project_id}' not found")
    client = _get_target_client()
    try:
        query = db.query(TestCaseModel).filter_by(project_id=project_id, enabled=True)
        if not include_writes:
            query = query.filter_by(risk=0)
        tests = query.all()
        results = []
        for t in tests:
            outcome, cost, status_code, drift = execute_http_test(
                db, t, project.base_url, client, source="probe"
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
        summary = compute_telemetry_summary(db, project_id)
        return {"project_id": project_id, "probes": results, "telemetry": summary}
    finally:
        if _custom_target_client is None:
            client.close()


@app.post("/api/incidents/detect", dependencies=[Depends(verify_api_key)])
def detect_and_open_incident(
    payload: OpenIncidentIn | None = None,
    project_id: str | None = None,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    pid = project_id or (payload.project_id if payload else DEFAULT_PROJECT_ID)
    summary = compute_telemetry_summary(db, pid)
    if not summary["anomalous"]:
        return {"anomaly_detected": False, "project_id": pid, "telemetry": summary}
    result = open_incident_from_telemetry(
        db=db,
        learning_state=learning_state,
        project_id=pid,
        title=payload.title if payload else None,
    )
    return {"anomaly_detected": True, "project_id": pid, "telemetry": summary, **result}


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
