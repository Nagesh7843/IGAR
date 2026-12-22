"""Evidence-grounded deterministic root-cause investigator and recovery verifier."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

from .models import EvidenceBundle, RootCause, TestExecutionRecord


@dataclass(frozen=True)
class HypothesisReport:
    """Grounded investigation hypothesis derived strictly from observed evidence."""

    cause_id: str
    cause_name: str
    component: str
    posterior_probability: float
    supporting_evidence: tuple[str, ...]
    recommended_action: str


@dataclass(frozen=True)
class RecoveryVerdict:
    """Structured post-fix recovery verification result."""

    status: str  # "VERIFIED_RECOVERED" or "RECOVERY_FAILED"
    all_probes_passed: bool
    telemetry_healthy: bool
    reasons: tuple[str, ...]


REMEDIATION_HINTS: dict[str, str] = {
    "DB_POOL_EXHAUSTION": "Inspect PostgreSQL connection pool size, slow queries, and leaked connections; reset/scale pool.",
    "AUTH_TOKEN_REGRESSION": "Verify JWT/signing key configuration and token middleware on protected routes.",
    "EXTERNAL_API_TIMEOUT": "Check partner API latency/circuit-breaker timeouts and upstream connectivity.",
    "OPENAPI_SCHEMA_DRIFT": "Compare response payload fields against OpenAPI 3.x contract and restore breaking schema fields.",
    "CACHE_OUTAGE_RATE_LIMIT": "Restore Redis connectivity or tune rate-limit/cache-fallback behavior.",
    "WRITE_PATH_VALIDATION_BUG": "Inspect request validation and persistence handlers on POST/PUT/PATCH routes.",
}


class EvidenceInvestigator:
    """Pure-CPU offline investigator generating evidence-grounded hypotheses."""

    def generate_hypotheses(
        self,
        causes: Sequence[RootCause],
        posteriors: Mapping[str, float],
        evidence: EvidenceBundle,
        executed_traces: Sequence[TestExecutionRecord] = (),
        top_k: int = 3,
    ) -> list[HypothesisReport]:
        cause_map = {c.id: c for c in causes}
        sorted_ids = sorted(posteriors, key=lambda cid: posteriors[cid], reverse=True)[:top_k]

        reports: list[HypothesisReport] = []
        for cid in sorted_ids:
            if cid == "UNKNOWN_CAUSE":
                reports.append(
                    HypothesisReport(
                        cause_id="UNKNOWN_CAUSE",
                        cause_name="Unrecognized / Novel Root Cause",
                        component="unknown",
                        posterior_probability=round(float(posteriors[cid]), 4),
                        supporting_evidence=(
                            "Observed probe outcomes conflict with all known fault signatures.",
                            "Consider inspecting recent deployments, logs, and dependencies manually.",
                        ),
                        recommended_action="Triage manually and confirm the true root cause to teach the offline learner.",
                    )
                )
                continue
            cause = cause_map.get(cid)
            if cause is None:
                continue
            reasons: list[str] = []
            dist = evidence.component_distances.get(cause.component)
            if dist is not None:
                reasons.append(f"Topology distance to '{cause.component}' = {dist}")

            if evidence.error_5xx_rate > 0:
                reasons.append(f"Observed 5xx rate = {evidence.error_5xx_rate:.1%}")
            if evidence.auth_error_rate > 0:
                reasons.append(f"Observed 401/403 auth error rate = {evidence.auth_error_rate:.1%}")
            if evidence.rate_limit_429_rate > 0:
                reasons.append(f"Observed 429 rate-limit rate = {evidence.rate_limit_429_rate:.1%}")
            if evidence.timeout_rate > 0:
                reasons.append(f"Observed timeout rate = {evidence.timeout_rate:.1%}")
            if evidence.p95_latency_ms > 0:
                reasons.append(f"Observed p95 latency = {evidence.p95_latency_ms:.0f} ms")
            if evidence.schema_drift_count > 0:
                reasons.append(f"Detected {evidence.schema_drift_count} OpenAPI schema drift mismatch(es)")
            if evidence.write_error_rate > 0:
                reasons.append(f"Write-path error rate = {evidence.write_error_rate:.1%}")

            for tr in executed_traces:
                if tr.outcome != "PASS":
                    reasons.append(f"Probe '{tr.test_name}' ({tr.method} {tr.path}) returned {tr.outcome}")

            reports.append(
                HypothesisReport(
                    cause_id=cause.id,
                    cause_name=cause.name,
                    component=cause.component,
                    posterior_probability=round(float(posteriors[cid]), 4),
                    supporting_evidence=tuple(reasons[:6]),
                    recommended_action=REMEDIATION_HINTS.get(
                        cause.id,
                        f"Inspect component '{cause.component}' logs, dependencies, and configuration.",
                    ),
                )
            )
        return reports


def verify_recovery(
    probe_outcomes: Sequence[tuple[str, str]],
    post_fix_error_rate: float,
    post_fix_p95_ms: float,
    post_fix_schema_drift: int = 0,
    max_error_rate: float = 0.02,
    max_p95_ms: float = 500.0,
) -> RecoveryVerdict:
    """Verify recovery using both targeted probe passes and post-fix telemetry."""
    failed_probes = [name for name, outcome in probe_outcomes if outcome != "PASS"]
    all_probes_passed = len(probe_outcomes) > 0 and len(failed_probes) == 0

    reasons: list[str] = []
    if not probe_outcomes:
        reasons.append("No verification probes were executed.")
    elif failed_probes:
        reasons.append(f"Failed verification probe(s): {', '.join(failed_probes)}")
    else:
        reasons.append(f"All {len(probe_outcomes)} targeted verification probes passed.")

    telemetry_healthy = (
        post_fix_error_rate <= max_error_rate
        and post_fix_p95_ms <= max_p95_ms
        and post_fix_schema_drift == 0
    )
    if post_fix_error_rate > max_error_rate:
        reasons.append(f"Post-fix error rate {post_fix_error_rate:.1%} exceeds {max_error_rate:.1%}")
    if post_fix_p95_ms > max_p95_ms:
        reasons.append(f"Post-fix p95 latency {post_fix_p95_ms:.0f} ms exceeds {max_p95_ms:.0f} ms")
    if post_fix_schema_drift > 0:
        reasons.append(f"Post-fix OpenAPI schema drift count is {post_fix_schema_drift}")
    if telemetry_healthy:
        reasons.append(
            f"Telemetry window healthy (error={post_fix_error_rate:.1%}, p95={post_fix_p95_ms:.0f} ms, drift=0)."
        )

    status = "VERIFIED_RECOVERED" if (all_probes_passed and telemetry_healthy) else "RECOVERY_FAILED"
    return RecoveryVerdict(
        status=status,
        all_probes_passed=all_probes_passed,
        telemetry_healthy=telemetry_healthy,
        reasons=tuple(reasons),
    )
