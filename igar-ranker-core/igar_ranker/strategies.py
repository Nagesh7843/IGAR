"""Diagnostic test selection strategies with identical stopping rules."""

from __future__ import annotations

import random
from typing import Callable, Mapping, Protocol, Sequence

from .math_core import (
    adaptive_score,
    expected_information_gain,
    normalize_distribution,
    posterior_update,
    priors_from_evidence,
    rank_tests,
    shannon_entropy,
)
from .models import (
    DiagnosticTest,
    EvidenceBundle,
    IncidentEpisode,
    RootCause,
    StrategyRunResult,
    TestExecutionRecord,
    TestOutcome,
)

TestExecutor = Callable[[DiagnosticTest], tuple[TestOutcome, float]]


class DiagnosticStrategy(Protocol):
    name: str

    def select_next_test(
        self,
        remaining_tests: Sequence[DiagnosticTest],
        current_posteriors: Mapping[str, float],
        evidence: EvidenceBundle,
        likelihood_table: Mapping[str, Mapping[str, Mapping[str, float]]],
        risk_penalty_lambda: float,
    ) -> tuple[DiagnosticTest, float, float]:
        ...


class FixedStrategy:
    """Runs tests in a fixed canonical order regardless of evidence."""

    name = "Fixed"

    def select_next_test(
        self,
        remaining_tests: Sequence[DiagnosticTest],
        current_posteriors: Mapping[str, float],
        evidence: EvidenceBundle,
        likelihood_table: Mapping[str, Mapping[str, Mapping[str, float]]],
        risk_penalty_lambda: float,
    ) -> tuple[DiagnosticTest, float, float]:
        chosen = remaining_tests[0]
        ig, _ = expected_information_gain(current_posteriors, likelihood_table.get(chosen.id, {}))
        score = adaptive_score(ig, chosen.cost, chosen.risk, risk_penalty_lambda)
        return chosen, ig, score


class RandomStrategy:
    """Selects tests uniformly at random using a reproducible seed."""

    name = "Random"

    def __init__(self, seed: int = 42) -> None:
        self._rng = random.Random(seed)

    def select_next_test(
        self,
        remaining_tests: Sequence[DiagnosticTest],
        current_posteriors: Mapping[str, float],
        evidence: EvidenceBundle,
        likelihood_table: Mapping[str, Mapping[str, Mapping[str, float]]],
        risk_penalty_lambda: float,
    ) -> tuple[DiagnosticTest, float, float]:
        chosen = self._rng.choice(list(remaining_tests))
        ig, _ = expected_information_gain(current_posteriors, likelihood_table.get(chosen.id, {}))
        score = adaptive_score(ig, chosen.cost, chosen.risk, risk_penalty_lambda)
        return chosen, ig, score


class RuleBasedStrategy:
    """Static symptom-to-probe heuristic ordering without entropy scoring."""

    name = "Rule-Based"

    def select_next_test(
        self,
        remaining_tests: Sequence[DiagnosticTest],
        current_posteriors: Mapping[str, float],
        evidence: EvidenceBundle,
        likelihood_table: Mapping[str, Mapping[str, Mapping[str, float]]],
        risk_penalty_lambda: float,
    ) -> tuple[DiagnosticTest, float, float]:
        preferred_keywords: list[str] = []
        if evidence.auth_error_rate >= 0.05:
            preferred_keywords.append("auth")
        if evidence.schema_drift_count > 0:
            preferred_keywords.append("schema")
        if evidence.rate_limit_429_rate >= 0.02:
            preferred_keywords.append("cache")
        if evidence.timeout_rate >= 0.05:
            preferred_keywords.append("external")
        if evidence.p95_latency_ms >= 800 or evidence.error_5xx_rate >= 0.05:
            preferred_keywords.append("db")
        if evidence.write_error_rate >= 0.05:
            preferred_keywords.append("write")

        chosen = remaining_tests[0]
        for kw in preferred_keywords:
            match = next(
                (
                    t
                    for t in remaining_tests
                    if kw in t.id.lower() or kw in t.target_component.lower() or kw in t.path.lower()
                ),
                None,
            )
            if match is not None:
                chosen = match
                break

        ig, _ = expected_information_gain(current_posteriors, likelihood_table.get(chosen.id, {}))
        score = adaptive_score(ig, chosen.cost, chosen.risk, risk_penalty_lambda)
        return chosen, ig, score


class AdaptiveStrategy:
    """IGAR Evidence-Aware Adaptive Selector: EIG / (Cost + lambda * Risk)."""

    name = "Evidence-Aware Adaptive"

    def select_next_test(
        self,
        remaining_tests: Sequence[DiagnosticTest],
        current_posteriors: Mapping[str, float],
        evidence: EvidenceBundle,
        likelihood_table: Mapping[str, Mapping[str, Mapping[str, float]]],
        risk_penalty_lambda: float,
    ) -> tuple[DiagnosticTest, float, float]:
        ranked = rank_tests(
            priors=current_posteriors,
            tests=remaining_tests,
            likelihood_table=likelihood_table,
            risk_penalty_lambda=risk_penalty_lambda,
        )
        top = ranked[0]
        return top.test, top.expected_ig_bits, top.score


def run_strategy(
    strategy: DiagnosticStrategy,
    episode: IncidentEpisode,
    causes: Sequence[RootCause],
    tests: Sequence[DiagnosticTest],
    likelihood_table: Mapping[str, Mapping[str, Mapping[str, float]]],
    confidence_threshold: float = 0.90,
    max_cost_budget: float = 30.0,
    max_risk_budget: int = 10,
    risk_penalty_lambda: float = 1.0,
    use_evidence_priors: bool = True,
    classifier_probs: Mapping[str, float] | None = None,
    executor: TestExecutor | None = None,
) -> StrategyRunResult:
    """Run one diagnostic strategy with identical stopping criteria for fair comparison."""
    if use_evidence_priors:
        posteriors = priors_from_evidence(
            causes=causes,
            evidence=episode.evidence,
            classifier_probs=classifier_probs,
        )
    else:
        uniform = 1.0 / len(causes)
        posteriors = {c.id: uniform for c in causes}

    remaining = list(tests)
    total_cost = 0.0
    total_risk = 0
    trace: list[TestExecutionRecord] = []
    stop_reason = "EXHAUSTED_TESTS"

    def top_cause(dist: Mapping[str, float]) -> tuple[str, float]:
        best_c = max(sorted(dist), key=lambda cid: dist[cid])
        return best_c, dist[best_c]

    cur_top_c, cur_top_p = top_cause(posteriors)
    if cur_top_p >= confidence_threshold:
        stop_reason = "CONFIDENCE_THRESHOLD_REACHED"

    step = 0
    while remaining and stop_reason == "EXHAUSTED_TESTS":
        affordable = [
            t
            for t in remaining
            if (total_cost + t.cost <= max_cost_budget) and (total_risk + t.risk <= max_risk_budget)
        ]
        if not affordable:
            stop_reason = "BUDGET_EXHAUSTED"
            break

        chosen, ig_bits, score = strategy.select_next_test(
            remaining_tests=affordable,
            current_posteriors=posteriors,
            evidence=episode.evidence,
            likelihood_table=likelihood_table,
            risk_penalty_lambda=risk_penalty_lambda,
        )
        remaining.remove(chosen)
        step += 1

        if executor is not None:
            outcome, measured_cost = executor(chosen)
        else:
            outcome = episode.test_outcomes.get(chosen.id, "PASS")
            measured_cost = episode.test_costs.get(chosen.id, chosen.cost)

        test_likelihoods = likelihood_table.get(chosen.id, {})
        outcome_likelihoods = {
            c.id: test_likelihoods.get(c.id, {}).get(outcome, 1e-6) for c in causes
        }
        posteriors = normalize_distribution(posterior_update(posteriors, outcome_likelihoods))

        total_cost += measured_cost
        total_risk += chosen.risk
        cur_top_c, cur_top_p = top_cause(posteriors)
        cur_entropy = shannon_entropy(posteriors)

        trace.append(
            TestExecutionRecord(
                step=step,
                test_id=chosen.id,
                test_name=chosen.name,
                method=chosen.method,
                path=chosen.path,
                outcome=outcome,
                cost_seconds=measured_cost,
                risk=chosen.risk,
                expected_ig_bits=ig_bits,
                score=score,
                top_cause_after=cur_top_c,
                top_probability_after=cur_top_p,
                entropy_after=cur_entropy,
            )
        )

        if cur_top_p >= confidence_threshold:
            stop_reason = "CONFIDENCE_THRESHOLD_REACHED"
            break

    return StrategyRunResult(
        strategy_name=strategy.name,
        episode_id=episode.episode_id,
        true_cause_id=episode.true_cause_id,
        predicted_cause_id=cur_top_c,
        top1_correct=(cur_top_c == episode.true_cause_id),
        final_confidence=cur_top_p,
        tests_executed=len(trace),
        total_cost_seconds=round(total_cost, 4),
        total_risk_incurred=total_risk,
        stop_reason=stop_reason,
        trace=tuple(trace),
        final_posteriors=dict(posteriors),
    )
