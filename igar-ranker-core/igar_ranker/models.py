"""Core data models for IGAR adaptive diagnostic test selection."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

TestOutcome = Literal["PASS", "FAIL", "TIMEOUT"]


@dataclass(frozen=True)
class RootCause:
    """Candidate root cause mapped to a service/component in the topology."""

    id: str
    name: str
    component: str
    description: str = ""


@dataclass(frozen=True)
class DiagnosticTest:
    """Diagnostic API probe or endpoint test with measured cost and explicit risk."""

    id: str
    name: str
    method: str
    path: str
    target_component: str
    cost: float  # Expected execution duration in seconds (> 0)
    risk: int    # Explicit manual side-effect label: 0=safe read, 1=heavy, 2=mutating
    description: str = ""

    def __post_init__(self) -> None:
        if self.cost <= 0:
            raise ValueError(f"DiagnosticTest.cost must be > 0, got {self.cost}")
        if self.risk not in (0, 1, 2):
            raise ValueError(f"DiagnosticTest.risk must be 0, 1, or 2, got {self.risk}")


@dataclass(frozen=True)
class EvidenceBundle:
    """Operational telemetry & topology signals collected for an incident."""

    incident_id: str
    failing_endpoints: tuple[str, ...] = ()
    error_4xx_rate: float = 0.0
    error_5xx_rate: float = 0.0
    auth_error_rate: float = 0.0
    rate_limit_429_rate: float = 0.0
    timeout_rate: float = 0.0
    p95_latency_ms: float = 0.0
    schema_drift_count: int = 0
    write_error_rate: float = 0.0
    read_error_rate: float = 0.0
    component_distances: dict[str, int] = field(default_factory=dict)
    component_anomaly_scores: dict[str, float] = field(default_factory=dict)

    def to_feature_vector(self) -> list[float]:
        """Return a fixed-order numeric feature vector for pure-CPU online learning."""
        return [
            float(self.error_4xx_rate),
            float(self.error_5xx_rate),
            float(self.auth_error_rate),
            float(self.rate_limit_429_rate),
            float(self.timeout_rate),
            min(float(self.p95_latency_ms) / 5000.0, 2.0),
            min(float(self.schema_drift_count) / 5.0, 2.0),
            float(self.write_error_rate),
            float(self.read_error_rate),
        ]


@dataclass(frozen=True)
class RankedTest:
    """Scored candidate test produced by the Adaptive Ranker."""

    test: DiagnosticTest
    expected_ig_bits: float
    score: float
    outcome_probabilities: dict[str, float]


@dataclass(frozen=True)
class TestExecutionRecord:
    """Single executed diagnostic test within an incident run."""

    step: int
    test_id: str
    test_name: str
    method: str
    path: str
    outcome: TestOutcome
    cost_seconds: float
    risk: int
    expected_ig_bits: float
    score: float
    top_cause_after: str
    top_probability_after: float
    entropy_after: float


@dataclass(frozen=True)
class IncidentEpisode:
    """Labeled incident episode used for strict train/test benchmark evaluation."""

    episode_id: str
    true_cause_id: str
    evidence: EvidenceBundle
    test_outcomes: dict[str, TestOutcome]
    test_costs: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class StrategyRunResult:
    """Outcome and efficiency metrics for one diagnostic strategy run."""

    strategy_name: str
    episode_id: str
    true_cause_id: str
    predicted_cause_id: str
    top1_correct: bool
    final_confidence: float
    tests_executed: int
    total_cost_seconds: float
    total_risk_incurred: int
    stop_reason: str
    trace: tuple[TestExecutionRecord, ...]
    final_posteriors: dict[str, float]
