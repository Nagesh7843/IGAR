"""SQLAlchemy ORM models covering IGAR catalog, topology, incidents, and adaptive research."""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from .db import Base


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Project(Base):
    __tablename__ = "projects"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(128))
    base_url: Mapped[str] = mapped_column(String(256))
    openapi_url: Mapped[str] = mapped_column(String(256), default="")
    is_lab_project: Mapped[bool] = mapped_column(Boolean, default=False)
    auth_type: Mapped[str] = mapped_column(String(32), default="none")  # none | bearer | api_key
    auth_header_name: Mapped[str] = mapped_column(String(64), default="Authorization")
    auth_token: Mapped[str] = mapped_column(String(256), default="")
    telemetry_watermark_id: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class ApiRequestModel(Base):
    __tablename__ = "api_requests"

    id: Mapped[str] = mapped_column(String(128), primary_key=True)
    project_id: Mapped[str] = mapped_column(String(64), ForeignKey("projects.id"))
    name: Mapped[str] = mapped_column(String(128))
    method: Mapped[str] = mapped_column(String(16))
    path: Mapped[str] = mapped_column(String(256))
    target_component: Mapped[str] = mapped_column(String(64), default="gateway")
    expected_status: Mapped[int] = mapped_column(Integer, default=200)
    sample_body_json: Mapped[str] = mapped_column(Text, default="")
    expected_fields_json: Mapped[str] = mapped_column(Text, default="[]")
    response_schema_json: Mapped[str] = mapped_column(Text, default="{}")


class TestCaseModel(Base):
    __tablename__ = "test_cases"

    id: Mapped[str] = mapped_column(String(128), primary_key=True)
    project_id: Mapped[str] = mapped_column(String(64), ForeignKey("projects.id"))
    request_id: Mapped[str] = mapped_column(String(128), ForeignKey("api_requests.id"))
    name: Mapped[str] = mapped_column(String(128))
    method: Mapped[str] = mapped_column(String(16))
    path: Mapped[str] = mapped_column(String(256))
    target_component: Mapped[str] = mapped_column(String(64))
    cost_seconds: Mapped[float] = mapped_column(Float, default=0.5)
    risk: Mapped[int] = mapped_column(Integer, default=0)  # 0=read, 1=heavy, 2=mutating
    enabled: Mapped[bool] = mapped_column(Boolean, default=True)


class ServiceNode(Base):
    __tablename__ = "service_nodes"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    project_id: Mapped[str] = mapped_column(String(64), ForeignKey("projects.id"))
    label: Mapped[str] = mapped_column(String(128))
    kind: Mapped[str] = mapped_column(String(32))  # endpoint, service, database, cache, external
    status: Mapped[str] = mapped_column(String(32), default="HEALTHY")


class DependencyEdge(Base):
    __tablename__ = "dependency_edges"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    project_id: Mapped[str] = mapped_column(String(64), ForeignKey("projects.id"))
    source_node: Mapped[str] = mapped_column(String(64))
    target_node: Mapped[str] = mapped_column(String(64))
    relation: Mapped[str] = mapped_column(String(64), default="depends_on")


class TelemetrySample(Base):
    __tablename__ = "telemetry_samples"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    project_id: Mapped[str] = mapped_column(String(64), ForeignKey("projects.id"))
    method: Mapped[str] = mapped_column(String(16))
    path: Mapped[str] = mapped_column(String(256))
    component: Mapped[str] = mapped_column(String(64))
    status_code: Mapped[int] = mapped_column(Integer)
    latency_ms: Mapped[float] = mapped_column(Float)
    is_timeout: Mapped[bool] = mapped_column(Boolean, default=False)
    schema_drift: Mapped[bool] = mapped_column(Boolean, default=False)
    source: Mapped[str] = mapped_column(String(32), default="probe")  # manual | probe | traffic
    recorded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class Incident(Base):
    __tablename__ = "incidents"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    project_id: Mapped[str] = mapped_column(String(64), ForeignKey("projects.id"))
    title: Mapped[str] = mapped_column(String(256))
    status: Mapped[str] = mapped_column(String(32), default="OPEN")  # OPEN | INVESTIGATING | VERIFIED_RECOVERED | RECOVERY_FAILED
    top_hypothesis_cause: Mapped[str] = mapped_column(String(128), default="")
    top_confidence: Mapped[float] = mapped_column(Float, default=0.0)
    confirmed_cause_id: Mapped[str] = mapped_column(String(128), default="")
    learned_from: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class IncidentEvidence(Base):
    __tablename__ = "incident_evidence"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    incident_id: Mapped[str] = mapped_column(String(64), ForeignKey("incidents.id"))
    payload_json: Mapped[str] = mapped_column(Text)


class InvestigationHypothesis(Base):
    __tablename__ = "investigation_hypotheses"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    incident_id: Mapped[str] = mapped_column(String(64), ForeignKey("incidents.id"))
    cause_id: Mapped[str] = mapped_column(String(128))
    cause_name: Mapped[str] = mapped_column(String(128))
    component: Mapped[str] = mapped_column(String(64))
    posterior_probability: Mapped[float] = mapped_column(Float)
    evidence_json: Mapped[str] = mapped_column(Text)
    recommended_action: Mapped[str] = mapped_column(Text)


class DiagnosticRun(Base):
    __tablename__ = "diagnostic_runs"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    incident_id: Mapped[str] = mapped_column(String(64), ForeignKey("incidents.id"))
    strategy_name: Mapped[str] = mapped_column(String(64))
    predicted_cause_id: Mapped[str] = mapped_column(String(128))
    final_confidence: Mapped[float] = mapped_column(Float)
    tests_executed: Mapped[int] = mapped_column(Integer)
    total_cost_seconds: Mapped[float] = mapped_column(Float)
    total_risk_incurred: Mapped[int] = mapped_column(Integer)
    stop_reason: Mapped[str] = mapped_column(String(64))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class SelectedTestExecution(Base):
    __tablename__ = "selected_test_executions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(String(64), ForeignKey("diagnostic_runs.id"))
    step: Mapped[int] = mapped_column(Integer)
    test_id: Mapped[str] = mapped_column(String(128))
    test_name: Mapped[str] = mapped_column(String(128))
    outcome: Mapped[str] = mapped_column(String(16))
    cost_seconds: Mapped[float] = mapped_column(Float)
    risk: Mapped[int] = mapped_column(Integer)
    expected_ig_bits: Mapped[float] = mapped_column(Float)
    score: Mapped[float] = mapped_column(Float)
    top_cause_after: Mapped[str] = mapped_column(String(128))
    top_probability_after: Mapped[float] = mapped_column(Float)


class ExperimentBenchmark(Base):
    __tablename__ = "experiment_benchmarks"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    report_json: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
