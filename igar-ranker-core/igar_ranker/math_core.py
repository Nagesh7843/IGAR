"""Exact information-theoretic and Bayesian math core for IGAR."""

from __future__ import annotations

import math
from typing import Mapping, Sequence

from .models import DiagnosticTest, EvidenceBundle, RankedTest, RootCause


def normalize_distribution(weights: Mapping[str, float]) -> dict[str, float]:
    """Normalize non-negative cause weights into a valid probability distribution."""
    cleaned = {k: max(0.0, float(v)) for k, v in weights.items()}
    total = sum(cleaned.values())
    if total <= 0.0:
        if not cleaned:
            return {}
        uniform = 1.0 / len(cleaned)
        return {k: uniform for k in cleaned}
    return {k: v / total for k, v in cleaned.items()}


def shannon_entropy(distribution: Mapping[str, float]) -> float:
    """Compute Shannon entropy H(C) in bits: -sum(p * log2(p))."""
    total = 0.0
    for prob in distribution.values():
        if prob > 0.0:
            total -= prob * math.log2(prob)
    return total


def posterior_update(
    priors: Mapping[str, float],
    outcome_likelihoods: Mapping[str, float],
) -> dict[str, float]:
    """Apply Bayes' rule P(c | r) = P(c) * P(r | c) / P(r)."""
    unnormalized: dict[str, float] = {}
    marginal_r = 0.0
    for cause_id, prior in priors.items():
        likelihood = max(0.0, float(outcome_likelihoods.get(cause_id, 0.0)))
        val = max(0.0, float(prior)) * likelihood
        unnormalized[cause_id] = val
        marginal_r += val

    if marginal_r <= 0.0:
        # Degenerate zero-evidence guard: preserve priors instead of NaN
        return normalize_distribution(priors)
    return {cause_id: val / marginal_r for cause_id, val in unnormalized.items()}


def expected_information_gain(
    priors: Mapping[str, float],
    test_likelihoods: Mapping[str, Mapping[str, float]],
) -> tuple[float, dict[str, float]]:
    """Compute IG(T) = H(C) - H(C | T) and outcome marginals P(r)."""
    norm_priors = normalize_distribution(priors)
    base_entropy = shannon_entropy(norm_priors)

    # Collect all possible outcomes r defined for this test
    outcomes: set[str] = set()
    for cause_id in norm_priors:
        outcomes.update(test_likelihoods.get(cause_id, {}).keys())

    expected_conditional_entropy = 0.0
    outcome_marginals: dict[str, float] = {}

    for outcome in sorted(outcomes):
        likelihoods_for_r = {
            cause_id: float(test_likelihoods.get(cause_id, {}).get(outcome, 0.0))
            for cause_id in norm_priors
        }
        p_r = sum(norm_priors[c] * likelihoods_for_r[c] for c in norm_priors)
        outcome_marginals[outcome] = p_r
        if p_r > 0.0:
            post = posterior_update(norm_priors, likelihoods_for_r)
            expected_conditional_entropy += p_r * shannon_entropy(post)

    ig = max(0.0, base_entropy - expected_conditional_entropy)
    return ig, outcome_marginals


def adaptive_score(
    ig_bits: float,
    cost_seconds: float,
    risk: int,
    risk_penalty_lambda: float = 1.0,
    use_cost: bool = True,
    use_risk: bool = True,
) -> float:
    """Compute Score(T) = IG(T) / (effective_cost + lambda * effective_risk)."""
    eff_cost = float(cost_seconds) if use_cost else 1.0
    eff_risk = float(risk) if use_risk else 0.0
    denom = eff_cost + float(risk_penalty_lambda) * eff_risk
    if denom <= 0.0:
        raise ValueError(f"Denominator Cost + lambda*Risk must be > 0, got {denom}")
    return float(ig_bits) / denom


def priors_from_evidence(
    causes: Sequence[RootCause],
    evidence: EvidenceBundle,
    classifier_probs: Mapping[str, float] | None = None,
    classifier_weight: float = 0.35,
) -> dict[str, float]:
    """Derive starting cause priors P_0(c) from evidence + dependency distance.

    Closer / directly failing components receive higher starting weight; distant
    healthy components receive lower weight. If a trained online pure-CPU
    classifier is provided, its probabilities are smoothly blended in.
    """
    raw_weights: dict[str, float] = {}
    for cause in causes:
        distance = evidence.component_distances.get(cause.component, 2)
        proximity_score = 1.0 / (1.0 + max(0, distance))
        anomaly_boost = 1.0 + max(0.0, evidence.component_anomaly_scores.get(cause.component, 0.0))

        # Lightweight evidence-to-cause affinity priors
        cid = cause.id.upper()
        symptom_boost = 1.0
        if "DB" in cid and (evidence.p95_latency_ms >= 800 or evidence.error_5xx_rate >= 0.05):
            symptom_boost += 0.8
        if "AUTH" in cid and evidence.auth_error_rate >= 0.05:
            symptom_boost += 1.6
        if "EXTERNAL" in cid and (evidence.timeout_rate >= 0.05 or evidence.error_5xx_rate >= 0.05):
            symptom_boost += 1.1
        if "SCHEMA" in cid and evidence.schema_drift_count > 0:
            symptom_boost += 2.0
        if "CACHE" in cid and (evidence.rate_limit_429_rate >= 0.02 or evidence.read_error_rate >= 0.05):
            symptom_boost += 1.2
        if "WRITE" in cid and evidence.write_error_rate >= 0.05 and evidence.read_error_rate < 0.02:
            symptom_boost += 1.7

        raw_weights[cause.id] = proximity_score * anomaly_boost * symptom_boost

    evidence_priors = normalize_distribution(raw_weights)
    if not classifier_probs:
        return evidence_priors

    norm_clf = normalize_distribution({c.id: classifier_probs.get(c.id, 0.0) for c in causes})
    w = min(max(classifier_weight, 0.0), 1.0)
    blended = {
        c.id: (1.0 - w) * evidence_priors[c.id] + w * norm_clf.get(c.id, 0.0)
        for c in causes
    }
    return normalize_distribution(blended)


def rank_tests(
    priors: Mapping[str, float],
    tests: Sequence[DiagnosticTest],
    likelihood_table: Mapping[str, Mapping[str, Mapping[str, float]]],
    risk_penalty_lambda: float = 1.0,
    use_cost: bool = True,
    use_risk: bool = True,
) -> list[RankedTest]:
    """Rank candidate diagnostic tests by descending Score(T)."""
    ranked: list[RankedTest] = []
    for test in tests:
        test_likelihoods = likelihood_table.get(test.id, {})
        ig_bits, outcome_probs = expected_information_gain(priors, test_likelihoods)
        score = adaptive_score(
            ig_bits,
            test.cost,
            test.risk,
            risk_penalty_lambda,
            use_cost=use_cost,
            use_risk=use_risk,
        )
        ranked.append(
            RankedTest(
                test=test,
                expected_ig_bits=ig_bits,
                score=score,
                outcome_probabilities=outcome_probs,
            )
        )

    ranked.sort(
        key=lambda item: (-item.score, -item.expected_ig_bits, item.test.risk, item.test.cost, item.test.id)
    )
    return ranked
