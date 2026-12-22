"""IGAR Reliability Backend core engine: telemetry, topology, offline learner, adaptive diagnosis, recovery."""

from __future__ import annotations

import ipaddress
import json
import os
import sys
import time
import uuid
from collections import deque
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
from sqlalchemy.orm import Session

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR / "igar-ranker-core") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / "igar-ranker-core"))

from igar_ranker import (
    AdaptiveStrategy,
    DiagnosticTest,
    EvidenceBundle,
    EvidenceInvestigator,
    FixedStrategy,
    IncidentEpisode,
    LikelihoodLearner,
    OnlineTelemetryClassifier,
    RandomStrategy,
    RootCause,
    RuleBasedStrategy,
    priors_from_evidence,
    rank_tests,
    run_strategy,
    verify_recovery,
)

from .models import (
    ApiRequestModel,
    DependencyEdge,
    DiagnosticRun,
    Incident,
    IncidentEvidence,
    InvestigationHypothesis,
    Project,
    SelectedTestExecution,
    ServiceNode,
    TelemetrySample,
    TestCaseModel,
)
from .openapi_utils import validate_json_against_schema

DEFAULT_PROJECT_ID = "target-lab-default"
LOCAL_LAB_HOSTS = {"127.0.0.1", "localhost", "target-lab"}


def validate_target_url(base_url: str) -> str:
    """Validate target base URL against SSRF rules and IGAR_ALLOWED_HOSTS allowlist.

    Blocks link-local/cloud metadata (169.254.0.0/16), RFC1918 private LAN IPs
    (10.0.0.0/8, 172.16.0.0/12, 192.168.0.0/16), unspecified/multicast IPs, and
    non-allowlisted hosts unless explicitly permitted via IGAR_ALLOWED_HOSTS.
    """
    parsed = urlparse(base_url.strip())
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError(f"Invalid target URL scheme or host: {base_url}")

    host = parsed.hostname.lower()
    allowed_hosts_env = os.getenv("IGAR_ALLOWED_HOSTS", "127.0.0.1,localhost,target-lab")
    allowed_hosts = {h.strip().lower() for h in allowed_hosts_env.split(",") if h.strip()}

    try:
        ip = ipaddress.ip_address(host)
        if ip.is_link_local or ip.is_multicast or ip.is_reserved or ip.is_unspecified:
            raise ValueError(f"Blocked unsafe target IP: {host}")
        if ip.is_private and not ip.is_loopback and host not in allowed_hosts:
            raise ValueError(f"Blocked private network IP: {host}")
        if not ip.is_loopback and host not in allowed_hosts:
            raise ValueError(f"Blocked non-allowlisted target IP: {host}")
    except ValueError as exc:
        msg = str(exc)
        if msg.startswith("Blocked "):
            raise
        if host not in allowed_hosts:
            raise ValueError(f"Target host '{host}' is not in IGAR_ALLOWED_HOSTS ({sorted(allowed_hosts)})")
    return base_url.rstrip("/")


def get_project_auth_headers(project: Project | None) -> dict[str, str]:
    """Return per-project authentication headers without leaking lab tokens."""
    if project is None:
        return {}
    if project.auth_type == "bearer" and project.auth_token:
        return {"Authorization": f"Bearer {project.auth_token}"}
    if project.auth_type == "api_key" and project.auth_token:
        header_name = project.auth_header_name or "X-API-Key"
        return {header_name: project.auth_token}
    return {}

DEFAULT_CAUSES: list[RootCause] = [
    RootCause("DB_POOL_EXHAUSTION", "PostgreSQL Pool Exhaustion", "postgres"),
    RootCause("AUTH_TOKEN_REGRESSION", "Auth Token Validation Regression", "auth"),
    RootCause("EXTERNAL_API_TIMEOUT", "External Partner API Timeout", "partner_api"),
    RootCause("OPENAPI_SCHEMA_DRIFT", "OpenAPI 3.x Response Schema Drift", "gateway"),
    RootCause("CACHE_OUTAGE_RATE_LIMIT", "Redis Cache Outage / Rate Limit", "redis"),
    RootCause("WRITE_PATH_VALIDATION_BUG", "Write-Path Validation Bug", "write_pipeline"),
]

# Bootstrap initial P(r | c) prior counts from verified offline lab knowledge;
# updated incrementally via LikelihoodLearner.observe_verified_incident() as new incidents resolve.
INITIAL_SIGNATURES: dict[str, dict[str, str]] = {
    "DB_POOL_EXHAUSTION": {
        "probe_db": "FAIL",
        "probe_cache": "PASS",
        "probe_external": "PASS",
        "probe_auth": "PASS",
        "probe_catalog_schema": "PASS",
        "probe_orders_read": "FAIL",
        "probe_order_write": "FAIL",
    },
    "AUTH_TOKEN_REGRESSION": {
        "probe_db": "PASS",
        "probe_cache": "PASS",
        "probe_external": "PASS",
        "probe_auth": "FAIL",
        "probe_catalog_schema": "PASS",
        "probe_orders_read": "FAIL",
        "probe_order_write": "FAIL",
    },
    "EXTERNAL_API_TIMEOUT": {
        "probe_db": "PASS",
        "probe_cache": "PASS",
        "probe_external": "TIMEOUT",
        "probe_auth": "PASS",
        "probe_catalog_schema": "PASS",
        "probe_orders_read": "PASS",
        "probe_order_write": "PASS",
    },
    "OPENAPI_SCHEMA_DRIFT": {
        "probe_db": "PASS",
        "probe_cache": "PASS",
        "probe_external": "PASS",
        "probe_auth": "PASS",
        "probe_catalog_schema": "FAIL",
        "probe_orders_read": "PASS",
        "probe_order_write": "PASS",
    },
    "CACHE_OUTAGE_RATE_LIMIT": {
        "probe_db": "PASS",
        "probe_cache": "FAIL",
        "probe_external": "PASS",
        "probe_auth": "PASS",
        "probe_catalog_schema": "FAIL",
        "probe_orders_read": "PASS",
        "probe_order_write": "PASS",
    },
    "WRITE_PATH_VALIDATION_BUG": {
        "probe_db": "PASS",
        "probe_cache": "PASS",
        "probe_external": "PASS",
        "probe_auth": "PASS",
        "probe_catalog_schema": "PASS",
        "probe_orders_read": "PASS",
        "probe_order_write": "FAIL",
    },
}


class OfflineLearningState:
    """Persistent pure-CPU offline self-learning state for IGAR."""

    def __init__(self, state_path: Path) -> None:
        self.state_path = state_path
        self.test_ids = [
            "probe_db",
            "probe_cache",
            "probe_external",
            "probe_auth",
            "probe_catalog_schema",
            "probe_orders_read",
            "probe_order_write",
        ]
        if state_path.exists():
            self.learner = LikelihoodLearner.load(state_path)
        else:
            self.learner = LikelihoodLearner(
                cause_ids=[c.id for c in DEFAULT_CAUSES],
                test_ids=self.test_ids,
                laplace_alpha=0.05,
            )
            for _ in range(3):
                for cause_id, outcomes in INITIAL_SIGNATURES.items():
                    self.learner.observe_verified_incident(cause_id, outcomes)
            self.save()

        self.classifier = OnlineTelemetryClassifier(DEFAULT_CAUSES)
        self._bootstrap_classifier()

    def _bootstrap_classifier(self) -> None:
        seed_features = {
            "DB_POOL_EXHAUSTION": EvidenceBundle("seed_db", error_5xx_rate=0.5, p95_latency_ms=1400.0, read_error_rate=0.33),
            "AUTH_TOKEN_REGRESSION": EvidenceBundle("seed_auth", error_4xx_rate=0.75, auth_error_rate=0.75, write_error_rate=1.0),
            "EXTERNAL_API_TIMEOUT": EvidenceBundle("seed_ext", error_5xx_rate=0.25, timeout_rate=0.25),
            "OPENAPI_SCHEMA_DRIFT": EvidenceBundle("seed_schema", schema_drift_count=1),
            "CACHE_OUTAGE_RATE_LIMIT": EvidenceBundle("seed_cache", error_4xx_rate=0.25, rate_limit_429_rate=0.25, read_error_rate=0.33),
            "WRITE_PATH_VALIDATION_BUG": EvidenceBundle("seed_write", error_5xx_rate=0.25, write_error_rate=1.0, read_error_rate=0.0),
        }
        for cid, ev in seed_features.items():
            self.classifier.partial_fit_episode(
                IncidentEpisode(
                    episode_id=f"seed_{cid}",
                    true_cause_id=cid,
                    evidence=ev,
                    test_outcomes=INITIAL_SIGNATURES[cid],  # type: ignore[arg-type]
                )
            )

    def learn_from_incident(
        self,
        true_cause_id: str,
        evidence: EvidenceBundle,
        test_outcomes: dict[str, str],
    ) -> dict[str, Any]:
        self.learner.observe_verified_incident(true_cause_id, test_outcomes)
        self.classifier.partial_fit_episode(
            IncidentEpisode(
                episode_id=evidence.incident_id,
                true_cause_id=true_cause_id,
                evidence=evidence,
                test_outcomes=test_outcomes,  # type: ignore[arg-type]
            )
        )
        self.save()
        return {
            "observed_episodes": self.learner.observed_episodes,
            "classifier_updates": self.classifier.updates_count,
        }

    def save(self) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self.learner.save(self.state_path)


def seed_default_project(db: Session, target_base_url: str = "http://127.0.0.1:8010") -> None:
    """Ensure the default IGAR project, topology graph, and diagnostic test catalog exist."""
    project = db.get(Project, DEFAULT_PROJECT_ID)
    if project is None:
        lab_token = os.getenv("IGAR_LOCAL_LAB_TOKEN", "igar-valid-token")
        project = Project(
            id=DEFAULT_PROJECT_ID,
            name="IGAR Target Commerce API",
            base_url=target_base_url,
            openapi_url=f"{target_base_url}/openapi.json",
            is_lab_project=True,
            auth_type="bearer",
            auth_header_name="Authorization",
            auth_token=lab_token,
        )
        db.add(project)
        db.commit()

    if not db.query(ServiceNode).filter_by(project_id=DEFAULT_PROJECT_ID).first():
        nodes = [
            ServiceNode(id="gateway", project_id=DEFAULT_PROJECT_ID, label="Commerce API Gateway", kind="service"),
            ServiceNode(id="auth", project_id=DEFAULT_PROJECT_ID, label="Auth Token Middleware", kind="service"),
            ServiceNode(id="postgres", project_id=DEFAULT_PROJECT_ID, label="PostgreSQL DB", kind="database"),
            ServiceNode(id="redis", project_id=DEFAULT_PROJECT_ID, label="Redis Cache", kind="cache"),
            ServiceNode(id="partner_api", project_id=DEFAULT_PROJECT_ID, label="External Partner API", kind="external"),
            ServiceNode(id="write_pipeline", project_id=DEFAULT_PROJECT_ID, label="Order Write Pipeline", kind="service"),
        ]
        edges = [
            DependencyEdge(project_id=DEFAULT_PROJECT_ID, source_node="gateway", target_node="auth", relation="validates_via"),
            DependencyEdge(project_id=DEFAULT_PROJECT_ID, source_node="gateway", target_node="postgres", relation="queries"),
            DependencyEdge(project_id=DEFAULT_PROJECT_ID, source_node="gateway", target_node="redis", relation="caches_in"),
            DependencyEdge(project_id=DEFAULT_PROJECT_ID, source_node="gateway", target_node="write_pipeline", relation="routes_writes"),
            DependencyEdge(project_id=DEFAULT_PROJECT_ID, source_node="write_pipeline", target_node="postgres", relation="persists_to"),
            DependencyEdge(project_id=DEFAULT_PROJECT_ID, source_node="gateway", target_node="partner_api", relation="calls_external"),
        ]
        db.add_all(nodes + edges)
        db.commit()

    if not db.query(TestCaseModel).filter_by(project_id=DEFAULT_PROJECT_ID).first():
        catalog_items = [
            ("probe_db", "Check Database Health", "GET", "/health/db", "postgres", 1.5, 0, "", "[]"),
            ("probe_cache", "Check Redis Cache", "GET", "/health/cache", "redis", 0.3, 0, "", "[]"),
            ("probe_external", "Check External Partner API", "GET", "/health/external", "partner_api", 0.5, 0, "", "[]"),
            ("probe_auth", "Verify Protected Auth Token", "GET", "/auth/verify", "auth", 0.3, 0, "", "[]"),
            (
                "probe_catalog_schema",
                "Validate Catalog OpenAPI Contract",
                "GET",
                "/catalog",
                "gateway",
                0.4,
                0,
                "",
                json.dumps(["sku", "name", "price_cents", "in_stock"]),
            ),
            ("probe_orders_read", "Read Orders List", "GET", "/orders", "postgres", 0.6, 0, "", "[]"),
            (
                "probe_order_write",
                "Create Order (Write Path)",
                "POST",
                "/orders",
                "write_pipeline",
                1.2,
                2,
                json.dumps({"sku": "api-pro", "quantity": 1}),
                "[]",
            ),
        ]
        for tid, name, method, path, comp, cost, risk, body, fields in catalog_items:
            req_id = f"req_{tid}"
            db.add(
                ApiRequestModel(
                    id=req_id,
                    project_id=DEFAULT_PROJECT_ID,
                    name=name,
                    method=method,
                    path=path,
                    target_component=comp,
                    sample_body_json=body,
                    expected_fields_json=fields,
                )
            )
            db.add(
                TestCaseModel(
                    id=tid,
                    project_id=DEFAULT_PROJECT_ID,
                    request_id=req_id,
                    name=name,
                    method=method,
                    path=path,
                    target_component=comp,
                    cost_seconds=cost,
                    risk=risk,
                )
            )
        db.commit()


def compute_topology_distances(db: Session, project_id: str, start_node: str = "gateway") -> dict[str, int]:
    """Compute shortest-path distance from failing entry node using BFS on dependency_edges."""
    edges = db.query(DependencyEdge).filter_by(project_id=project_id).all()
    adj: dict[str, list[str]] = {}
    for e in edges:
        adj.setdefault(e.source_node, []).append(e.target_node)
        adj.setdefault(e.target_node, []).append(e.source_node)

    dist: dict[str, int] = {start_node: 0}
    queue: deque[str] = deque([start_node])
    while queue:
        cur = queue.popleft()
        for nxt in adj.get(cur, []):
            if nxt not in dist:
                dist[nxt] = dist[cur] + 1
                queue.append(nxt)
    return dist


def execute_http_test(
    db: Session,
    test: TestCaseModel,
    base_url: str,
    http_client: httpx.Client | Any,
    source: str = "probe",
) -> tuple[str, float, int, bool]:
    """Execute one HTTP diagnostic test/request and log telemetry into telemetry_samples."""
    req_model = db.get(ApiRequestModel, test.request_id)
    project = db.get(Project, test.project_id)
    expected_fields: list[str] = json.loads(req_model.expected_fields_json) if req_model else []
    response_schema: dict[str, Any] = (
        json.loads(req_model.response_schema_json)
        if (req_model and req_model.response_schema_json)
        else {}
    )
    has_sample_body = bool(req_model and req_model.sample_body_json and req_model.sample_body_json.strip() not in ("", "{}"))
    body_json = json.loads(req_model.sample_body_json) if (req_model and req_model.sample_body_json) else None

    url = test.path if hasattr(http_client, "app") else f"{validate_target_url(base_url)}{test.path}"
    headers = get_project_auth_headers(project)
    t0 = time.perf_counter()
    status_code = 500
    is_timeout = False
    schema_drift = False

    try:
        if test.method == "GET":
            resp = http_client.get(url, headers=headers)
        elif test.method in ("POST", "PUT", "PATCH"):
            resp = http_client.request(test.method, url, headers=headers, json=body_json if body_json is not None else {})
        else:
            resp = http_client.request(test.method, url, headers=headers)
        status_code = int(resp.status_code)
        if status_code in (408, 504):
            is_timeout = True
        if status_code in (200, 201) and (expected_fields or response_schema):
            data = resp.json()
            if expected_fields:
                sample = data[0] if isinstance(data, list) and data else data
                if not isinstance(sample, dict) or not set(expected_fields).issubset(sample.keys()):
                    schema_drift = True
            if response_schema and validate_json_against_schema(data, response_schema):
                schema_drift = True
    except httpx.TimeoutException:
        is_timeout = True
        status_code = 504

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    # Do not blame the target API for a 422 caused by IGAR sending an empty write payload
    client_payload_422 = status_code == 422 and test.method in ("POST", "PUT", "PATCH") and not has_sample_body
    recorded_source = "probe_invalid_payload" if client_payload_422 else source
    db.add(
        TelemetrySample(
            project_id=test.project_id,
            method=test.method,
            path=test.path,
            component=test.target_component,
            status_code=status_code,
            latency_ms=latency_ms,
            is_timeout=is_timeout,
            schema_drift=schema_drift,
            source=recorded_source,
        )
    )
    db.commit()

    if client_payload_422:
        outcome = "PASS"
    elif is_timeout:
        outcome = "TIMEOUT"
    elif status_code >= 400 or schema_drift:
        outcome = "FAIL"
    else:
        outcome = "PASS"

    measured_cost = max(round(latency_ms / 1000.0, 4), test.cost_seconds)
    return outcome, measured_cost, status_code, schema_drift


def compute_telemetry_summary(db: Session, project_id: str, limit: int = 30) -> dict[str, Any]:
    """Summarize recent telemetry (p50, p95, p99, 4xx, 5xx, timeouts, schema drift)."""
    project = db.get(Project, project_id)
    watermark = project.telemetry_watermark_id if project else 0
    samples = (
        db.query(TelemetrySample)
        .filter(
            TelemetrySample.project_id == project_id,
            TelemetrySample.id > watermark,
            TelemetrySample.source != "probe_invalid_payload",
        )
        .order_by(TelemetrySample.id.desc())
        .limit(limit)
        .all()
    )
    if not samples:
        return {
            "count": 0,
            "p50_ms": 0.0,
            "p95_ms": 0.0,
            "p99_ms": 0.0,
            "error_4xx_rate": 0.0,
            "error_5xx_rate": 0.0,
            "auth_error_rate": 0.0,
            "rate_limit_429_rate": 0.0,
            "timeout_rate": 0.0,
            "schema_drift_count": 0,
            "write_error_rate": 0.0,
            "read_error_rate": 0.0,
            "anomalous": False,
        }

    latencies = sorted(s.latency_ms for s in samples)
    n = len(samples)

    def pct(p: float) -> float:
        idx = min(n - 1, max(0, int(round(p * (n - 1)))))
        return round(latencies[idx], 2)

    c4xx = sum(1 for s in samples if 400 <= s.status_code < 500)
    c5xx = sum(1 for s in samples if s.status_code >= 500)
    c_auth = sum(1 for s in samples if s.status_code in (401, 403))
    c_429 = sum(1 for s in samples if s.status_code == 429)
    c_to = sum(1 for s in samples if s.is_timeout)
    c_drift = sum(1 for s in samples if s.schema_drift)
    writes = [s for s in samples if s.method in ("POST", "PUT", "PATCH", "DELETE")]
    reads = [s for s in samples if s.method == "GET"]
    write_errs = sum(1 for s in writes if s.status_code >= 400 or s.schema_drift)
    read_errs = sum(1 for s in reads if s.status_code >= 400 or s.schema_drift)

    p95 = pct(0.95)
    anomalous = (c4xx + c5xx + c_to + c_drift) > 0 or p95 > 800.0

    return {
        "count": n,
        "p50_ms": pct(0.50),
        "p95_ms": p95,
        "p99_ms": pct(0.99),
        "error_4xx_rate": round(c4xx / n, 4),
        "error_5xx_rate": round(c5xx / n, 4),
        "auth_error_rate": round(c_auth / n, 4),
        "rate_limit_429_rate": round(c_429 / n, 4),
        "timeout_rate": round(c_to / n, 4),
        "schema_drift_count": c_drift,
        "write_error_rate": round(write_errs / len(writes), 4) if writes else 0.0,
        "read_error_rate": round(read_errs / len(reads), 4) if reads else 0.0,
        "anomalous": anomalous,
    }


def build_evidence_bundle(db: Session, project_id: str, incident_id: str, window_size: int = 20) -> EvidenceBundle:
    summary = compute_telemetry_summary(db, project_id, limit=window_size)
    project = db.get(Project, project_id)
    watermark = project.telemetry_watermark_id if project else 0
    samples = (
        db.query(TelemetrySample)
        .filter(TelemetrySample.project_id == project_id, TelemetrySample.id > watermark)
        .order_by(TelemetrySample.id.desc())
        .limit(window_size)
        .all()
    )
    failing_paths = tuple(sorted({s.path for s in samples if s.status_code >= 400 or s.schema_drift}))
    distances = compute_topology_distances(db, project_id, "gateway")

    comp_scores: dict[str, float] = {}
    for s in samples:
        if s.status_code >= 400 or s.is_timeout or s.schema_drift:
            comp_scores[s.component] = comp_scores.get(s.component, 0.0) + 0.5

    return EvidenceBundle(
        incident_id=incident_id,
        failing_endpoints=failing_paths,
        error_4xx_rate=summary["error_4xx_rate"],
        error_5xx_rate=summary["error_5xx_rate"],
        auth_error_rate=summary["auth_error_rate"],
        rate_limit_429_rate=summary["rate_limit_429_rate"],
        timeout_rate=summary["timeout_rate"],
        p95_latency_ms=summary["p95_ms"],
        schema_drift_count=summary["schema_drift_count"],
        write_error_rate=summary["write_error_rate"],
        read_error_rate=summary["read_error_rate"],
        component_distances=distances,
        component_anomaly_scores=comp_scores,
    )


def open_incident_from_telemetry(
    db: Session,
    learning_state: OfflineLearningState,
    project_id: str = DEFAULT_PROJECT_ID,
    title: str | None = None,
) -> dict[str, Any]:
    """Detect anomaly from recent telemetry, create Incident + EvidenceBundle + Hypotheses."""
    project = db.get(Project, project_id)
    is_lab = bool(project.is_lab_project) if project else False
    inc_id = f"inc-{uuid.uuid4().hex[:8]}"
    evidence = build_evidence_bundle(db, project_id, inc_id)

    if is_lab:
        clf_probs = learning_state.classifier.predict_priors(evidence.to_feature_vector())
        priors = priors_from_evidence(DEFAULT_CAUSES, evidence, classifier_probs=clf_probs)
        top_c = max(priors, key=lambda cid: priors[cid])
        top_conf = round(priors[top_c], 4)
        hyps_payload = [
            {
                "cause_id": h.cause_id,
                "cause_name": h.cause_name,
                "component": h.component,
                "posterior_probability": h.posterior_probability,
                "supporting_evidence": list(h.supporting_evidence),
                "recommended_action": h.recommended_action,
            }
            for h in EvidenceInvestigator().generate_hypotheses(DEFAULT_CAUSES, priors, evidence)
        ]
    else:
        # Unfamiliar API: report UNKNOWN_CAUSE grounded in observed endpoint failures
        top_c = "UNKNOWN_CAUSE"
        top_conf = 1.0
        priors = {"UNKNOWN_CAUSE": 1.0}
        reasons = [
            f"Failing endpoints: {', '.join(evidence.failing_endpoints) or 'none'}",
            f"4xx={evidence.error_4xx_rate:.1%}, 5xx={evidence.error_5xx_rate:.1%}, timeout={evidence.timeout_rate:.1%}",
            f"p95 latency={evidence.p95_latency_ms:.0f} ms, schema/value violations={evidence.schema_drift_count}",
        ]
        hyps_payload = [
            {
                "cause_id": "UNKNOWN_CAUSE",
                "cause_name": "Unfamiliar API Failure (No Trained Fault Model)",
                "component": "gateway",
                "posterior_probability": 1.0,
                "supporting_evidence": reasons,
                "recommended_action": "Inspect failing endpoint logs, response schema violations, and auth configuration.",
            }
        ]

    incident = Incident(
        id=inc_id,
        project_id=project_id,
        title=title or f"API Reliability Anomaly ({', '.join(evidence.failing_endpoints) or 'latency/errors'})",
        status="OPEN",
        top_hypothesis_cause=top_c,
        top_confidence=top_conf,
    )
    db.add(incident)
    db.add(
        IncidentEvidence(
            incident_id=inc_id,
            payload_json=json.dumps(
                {
                    "failing_endpoints": list(evidence.failing_endpoints),
                    "error_4xx_rate": evidence.error_4xx_rate,
                    "error_5xx_rate": evidence.error_5xx_rate,
                    "auth_error_rate": evidence.auth_error_rate,
                    "rate_limit_429_rate": evidence.rate_limit_429_rate,
                    "timeout_rate": evidence.timeout_rate,
                    "p95_latency_ms": evidence.p95_latency_ms,
                    "schema_drift_count": evidence.schema_drift_count,
                    "write_error_rate": evidence.write_error_rate,
                    "read_error_rate": evidence.read_error_rate,
                    "component_distances": evidence.component_distances,
                }
            ),
        )
    )

    for h in hyps_payload:
        db.add(
            InvestigationHypothesis(
                incident_id=inc_id,
                cause_id=h["cause_id"],
                cause_name=h["cause_name"],
                component=h["component"],
                posterior_probability=h["posterior_probability"],
                evidence_json=json.dumps(h["supporting_evidence"]),
                recommended_action=h["recommended_action"],
            )
        )
    db.commit()

    return {
        "incident_id": inc_id,
        "status": incident.status,
        "top_cause": top_c,
        "top_confidence": incident.top_confidence,
        "priors": priors,
        "hypotheses": hyps_payload,
    }


def run_adaptive_diagnosis(
    db: Session,
    learning_state: OfflineLearningState,
    incident_id: str,
    http_client: httpx.Client | Any,
    strategy_name: str = "Evidence-Aware Adaptive",
    risk_penalty_lambda: float = 1.0,
) -> dict[str, Any]:
    """Run adaptive (or baseline) diagnostic tests against target API and update incident."""
    incident = db.get(Incident, incident_id)
    if incident is None:
        raise ValueError(f"Incident {incident_id} not found")
    project = db.get(Project, incident.project_id)
    assert project is not None

    test_rows = db.query(TestCaseModel).filter_by(project_id=incident.project_id, enabled=True).all()
    if not project.is_lab_project:
        # Unfamiliar API: run this project's own probes safely (never commerce lab causes)
        ordered = sorted(test_rows, key=lambda r: (r.risk, r.cost_seconds, r.id))
        run_id = f"run-{uuid.uuid4().hex[:8]}"
        executions = []
        total_cost = 0.0
        total_risk = 0
        failing_msgs = []
        for idx, row in enumerate(ordered, start=1):
            outcome, measured_cost, code, drift = execute_http_test(
                db, row, project.base_url, http_client, source="diagnostic"
            )
            total_cost += measured_cost
            total_risk += row.risk
            if outcome != "PASS":
                failing_msgs.append(f"{row.method} {row.path} -> HTTP {code}{' (schema/value violation)' if drift else ''}")
            executions.append(
                {
                    "step": idx,
                    "test_id": row.id,
                    "test_name": row.name,
                    "method": row.method,
                    "path": row.path,
                    "outcome": outcome,
                    "cost_seconds": measured_cost,
                    "risk": row.risk,
                    "expected_ig_bits": 0.0,
                    "score": 0.0,
                    "top_cause_after": "UNKNOWN_CAUSE",
                    "top_probability_after": 1.0,
                }
            )
        db.add(
            DiagnosticRun(
                id=run_id,
                incident_id=incident_id,
                strategy_name="Open-Set Probe Sweep",
                predicted_cause_id="UNKNOWN_CAUSE",
                final_confidence=1.0,
                tests_executed=len(executions),
                total_cost_seconds=round(total_cost, 4),
                total_risk_incurred=total_risk,
                stop_reason="UNFAMILIAR_API_UNKNOWN_CAUSE",
            )
        )
        incident.status = "INVESTIGATING"
        incident.top_hypothesis_cause = "UNKNOWN_CAUSE"
        incident.top_confidence = 1.0
        db.commit()
        return {
            "run_id": run_id,
            "incident_id": incident_id,
            "strategy": "Open-Set Probe Sweep",
            "predicted_cause_id": "UNKNOWN_CAUSE",
            "final_confidence": 1.0,
            "tests_executed": len(executions),
            "total_cost_seconds": round(total_cost, 4),
            "total_risk_incurred": total_risk,
            "stop_reason": "UNFAMILIAR_API_UNKNOWN_CAUSE",
            "initial_ranking": [],
            "executions": executions,
            "posteriors": {"UNKNOWN_CAUSE": 1.0},
            "hypotheses": [
                {
                    "cause_id": "UNKNOWN_CAUSE",
                    "cause_name": "Unfamiliar API Failure (No Trained Fault Model)",
                    "component": "gateway",
                    "posterior_probability": 1.0,
                    "supporting_evidence": failing_msgs or ["Latency anomaly observed on unfamiliar API."],
                    "recommended_action": "Inspect failing endpoint logs and OpenAPI contract violations.",
                }
            ],
        }
    diag_tests = [
        DiagnosticTest(
            id=t.id,
            name=t.name,
            method=t.method,
            path=t.path,
            target_component=t.target_component,
            cost=t.cost_seconds,
            risk=t.risk,
        )
        for t in test_rows
    ]
    test_row_map = {t.id: t for t in test_rows}
    evidence = build_evidence_bundle(db, incident.project_id, incident_id)
    clf_probs = learning_state.classifier.predict_priors(evidence.to_feature_vector())
    likelihood_table = learning_state.learner.likelihood_table()

    # Initial rankings preview before execution
    init_priors = priors_from_evidence(DEFAULT_CAUSES, evidence, classifier_probs=clf_probs)
    initial_ranking = rank_tests(init_priors, diag_tests, likelihood_table, risk_penalty_lambda)

    strategy_map = {
        "Fixed": FixedStrategy(),
        "Random": RandomStrategy(seed=42),
        "Rule-Based": RuleBasedStrategy(),
        "Evidence-Aware Adaptive": AdaptiveStrategy(),
    }
    strategy = strategy_map.get(strategy_name, AdaptiveStrategy())

    def executor(dt: DiagnosticTest) -> tuple[str, float]:
        row = test_row_map[dt.id]
        outcome, measured_cost, _, _ = execute_http_test(db, row, project.base_url, http_client, source="diagnostic")
        return outcome, measured_cost

    dummy_episode = IncidentEpisode(
        episode_id=incident_id,
        true_cause_id=incident.top_hypothesis_cause or "UNKNOWN",
        evidence=evidence,
        test_outcomes={},
    )
    run_res = run_strategy(
        strategy=strategy,
        episode=dummy_episode,
        causes=DEFAULT_CAUSES,
        tests=diag_tests,
        likelihood_table=likelihood_table,
        confidence_threshold=0.90,
        max_cost_budget=25.0,
        max_risk_budget=10,
        risk_penalty_lambda=risk_penalty_lambda,
        use_evidence_priors=(strategy.name in ("Rule-Based", "Evidence-Aware Adaptive")),
        classifier_probs=clf_probs if strategy.name == "Evidence-Aware Adaptive" else None,
        executor=executor,  # type: ignore[arg-type]
        unknown_prior=0.10,
    )

    run_id = f"run-{uuid.uuid4().hex[:8]}"
    db.add(
        DiagnosticRun(
            id=run_id,
            incident_id=incident_id,
            strategy_name=strategy.name,
            predicted_cause_id=run_res.predicted_cause_id,
            final_confidence=round(run_res.final_confidence, 4),
            tests_executed=run_res.tests_executed,
            total_cost_seconds=run_res.total_cost_seconds,
            total_risk_incurred=run_res.total_risk_incurred,
            stop_reason=run_res.stop_reason,
        )
    )
    for rec in run_res.trace:
        db.add(
            SelectedTestExecution(
                run_id=run_id,
                step=rec.step,
                test_id=rec.test_id,
                test_name=rec.test_name,
                outcome=rec.outcome,
                cost_seconds=rec.cost_seconds,
                risk=rec.risk,
                expected_ig_bits=round(rec.expected_ig_bits, 4),
                score=round(rec.score, 4),
                top_cause_after=rec.top_cause_after,
                top_probability_after=round(rec.top_probability_after, 4),
            )
        )

    incident.status = "INVESTIGATING"
    incident.top_hypothesis_cause = run_res.predicted_cause_id
    incident.top_confidence = round(run_res.final_confidence, 4)

    # Refresh hypotheses grounded in executed probe trace
    db.query(InvestigationHypothesis).filter_by(incident_id=incident_id).delete()
    investigator = EvidenceInvestigator()
    hyps = investigator.generate_hypotheses(DEFAULT_CAUSES, run_res.final_posteriors, evidence, run_res.trace)
    for h in hyps:
        db.add(
            InvestigationHypothesis(
                incident_id=incident_id,
                cause_id=h.cause_id,
                cause_name=h.cause_name,
                component=h.component,
                posterior_probability=h.posterior_probability,
                evidence_json=json.dumps(list(h.supporting_evidence)),
                recommended_action=h.recommended_action,
            )
        )

    # Update node health statuses based on executed probe outcomes
    executed_by_comp = {test_row_map[rec.test_id].target_component: rec.outcome for rec in run_res.trace}
    for node in db.query(ServiceNode).filter_by(project_id=incident.project_id).all():
        if node.id in executed_by_comp:
            node.status = "DEGRADED" if executed_by_comp[node.id] != "PASS" else "HEALTHY"
    db.commit()

    return {
        "run_id": run_id,
        "incident_id": incident_id,
        "strategy": strategy.name,
        "predicted_cause_id": run_res.predicted_cause_id,
        "final_confidence": round(run_res.final_confidence, 4),
        "tests_executed": run_res.tests_executed,
        "total_cost_seconds": run_res.total_cost_seconds,
        "total_risk_incurred": run_res.total_risk_incurred,
        "stop_reason": run_res.stop_reason,
        "initial_ranking": [
            {
                "test_id": r.test.id,
                "name": r.test.name,
                "method": r.test.method,
                "path": r.test.path,
                "cost": r.test.cost,
                "risk": r.test.risk,
                "expected_ig_bits": round(r.expected_ig_bits, 4),
                "score": round(r.score, 4),
            }
            for r in initial_ranking
        ],
        "executions": [
            {
                "step": r.step,
                "test_id": r.test_id,
                "test_name": r.test_name,
                "method": r.method,
                "path": r.path,
                "outcome": r.outcome,
                "cost_seconds": r.cost_seconds,
                "risk": r.risk,
                "expected_ig_bits": round(r.expected_ig_bits, 4),
                "score": round(r.score, 4),
                "top_cause_after": r.top_cause_after,
                "top_probability_after": round(r.top_probability_after, 4),
            }
            for r in run_res.trace
        ],
        "posteriors": {k: round(v, 4) for k, v in run_res.final_posteriors.items()},
        "hypotheses": [
            {
                "cause_id": h.cause_id,
                "cause_name": h.cause_name,
                "component": h.component,
                "posterior_probability": h.posterior_probability,
                "supporting_evidence": list(h.supporting_evidence),
                "recommended_action": h.recommended_action,
            }
            for h in hyps
        ],
    }


def verify_incident_recovery(
    db: Session,
    incident_id: str,
    http_client: httpx.Client | Any,
) -> dict[str, Any]:
    """Run safe targeted verification probes + post-fix telemetry check to mark VERIFIED_RECOVERED."""
    incident = db.get(Incident, incident_id)
    if incident is None:
        raise ValueError(f"Incident {incident_id} not found")
    project = db.get(Project, incident.project_id)
    assert project is not None

    safe_tests = (
        db.query(TestCaseModel)
        .filter_by(project_id=incident.project_id, enabled=True, risk=0)
        .all()
    )
    probe_outcomes: list[tuple[str, str]] = []
    latencies: list[float] = []
    errors = 0
    drifts = 0

    for t in safe_tests:
        outcome, _, status_code, drift = execute_http_test(
            db, t, project.base_url, http_client, source="recovery"
        )
        probe_outcomes.append((t.name, outcome))
        latest_sample = (
            db.query(TelemetrySample)
            .filter_by(project_id=incident.project_id, path=t.path, source="recovery")
            .order_by(TelemetrySample.id.desc())
            .first()
        )
        latencies.append(latest_sample.latency_ms if latest_sample else 10.0)
        if status_code >= 400:
            errors += 1
        if drift:
            drifts += 1

    post_err_rate = errors / len(safe_tests) if safe_tests else 1.0
    latencies.sort()
    post_p95 = latencies[min(len(latencies) - 1, int(0.95 * (len(latencies) - 1)))] if latencies else 0.0

    verdict = verify_recovery(
        probe_outcomes=probe_outcomes,
        post_fix_error_rate=post_err_rate,
        post_fix_p95_ms=post_p95,
        post_fix_schema_drift=drifts,
    )

    incident.status = verdict.status
    if verdict.status == "VERIFIED_RECOVERED":
        for node in db.query(ServiceNode).filter_by(project_id=incident.project_id).all():
            node.status = "HEALTHY"
        latest_any = (
            db.query(TelemetrySample)
            .filter_by(project_id=incident.project_id)
            .order_by(TelemetrySample.id.desc())
            .first()
        )
        if latest_any is not None:
            project.telemetry_watermark_id = latest_any.id
    db.commit()

    return {
        "incident_id": incident_id,
        "status": verdict.status,
        "all_probes_passed": verdict.all_probes_passed,
        "telemetry_healthy": verdict.telemetry_healthy,
        "reasons": list(verdict.reasons),
        "probe_outcomes": [{"test": name, "outcome": out} for name, out in probe_outcomes],
    }
