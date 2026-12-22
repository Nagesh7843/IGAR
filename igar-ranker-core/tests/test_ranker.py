"""Unit tests for IGAR Adaptive Ranker math, zero leakage, and 4-strategy evaluation."""

from __future__ import annotations

import math
import pytest

from igar_ranker import (
    UNKNOWN_CAUSE_ID,
    AdaptiveStrategy,
    DiagnosticTest,
    EvidenceBundle,
    FixedStrategy,
    IncidentEpisode,
    LikelihoodLearner,
    LowestRiskCheapestStrategy,
    OnlineTelemetryClassifier,
    RandomStrategy,
    RootCause,
    RuleBasedStrategy,
    adaptive_score,
    expected_information_gain,
    posterior_update,
    rank_tests,
    run_strategy,
    shannon_entropy,
    split_episodes,
    split_train_val_test,
    verify_recovery,
)


def test_reference_hand_calculation_from_plan() -> None:
    """Verify exact IGAR_PLAN.md hand calculation:
    Priors: DB=0.50, Cache=0.30, External API=0.20
    H(C) ~= 1.4855 bits
    Check DB (cost=2.0, risk=0): IG = 1.00 bit, Score = 0.50 bits/s
    Check External API (cost=0.5, risk=0): IG ~= 0.72 bit, Score ~= 1.44 bits/s
    If External API PASSes: posteriors become DB=62.5%, Cache=37.5%, API=0%.
    """
    priors = {"DB": 0.50, "Cache": 0.30, "ExternalAPI": 0.20}
    assert shannon_entropy(priors) == pytest.approx(1.4854752972, abs=1e-4)

    t_db = DiagnosticTest(
        id="check_db",
        name="Check database",
        method="GET",
        path="/health/db",
        target_component="postgres",
        cost=2.0,
        risk=0,
    )
    t_api = DiagnosticTest(
        id="check_api",
        name="Check external API",
        method="GET",
        path="/health/external",
        target_component="partner_api",
        cost=0.5,
        risk=0,
    )

    likelihoods = {
        "check_db": {
            "DB": {"PASS": 0.0, "FAIL": 1.0},
            "Cache": {"PASS": 1.0, "FAIL": 0.0},
            "ExternalAPI": {"PASS": 1.0, "FAIL": 0.0},
        },
        "check_api": {
            "DB": {"PASS": 1.0, "FAIL": 0.0},
            "Cache": {"PASS": 1.0, "FAIL": 0.0},
            "ExternalAPI": {"PASS": 0.0, "FAIL": 1.0},
        },
    }

    ig_db, _ = expected_information_gain(priors, likelihoods["check_db"])
    ig_api, _ = expected_information_gain(priors, likelihoods["check_api"])
    assert ig_db == pytest.approx(1.00, abs=1e-4)
    assert ig_api == pytest.approx(0.7219, abs=1e-2)

    score_db = adaptive_score(ig_db, t_db.cost, t_db.risk, risk_penalty_lambda=1.0)
    score_api = adaptive_score(ig_api, t_api.cost, t_api.risk, risk_penalty_lambda=1.0)
    assert score_db == pytest.approx(0.50, abs=1e-3)
    assert score_api == pytest.approx(1.4438, abs=1e-2)

    ranked = rank_tests(priors, [t_db, t_api], likelihoods, risk_penalty_lambda=1.0)
    assert ranked[0].test.id == "check_api"
    assert ranked[1].test.id == "check_db"

    # Sequential Bayesian update after check_api PASSes
    post_after_api_pass = posterior_update(
        priors, {c: likelihoods["check_api"][c]["PASS"] for c in priors}
    )
    assert post_after_api_pass["DB"] == pytest.approx(0.625, abs=1e-4)
    assert post_after_api_pass["Cache"] == pytest.approx(0.375, abs=1e-4)
    assert post_after_api_pass["ExternalAPI"] == pytest.approx(0.0, abs=1e-4)


def test_risk_penalty_avoids_mutating_test_when_read_probe_exists() -> None:
    """High-risk mutating test (risk=2) must rank below safe read probe (risk=0)."""
    priors = {"C1": 0.5, "C2": 0.5}
    safe_read = DiagnosticTest(
        id="safe_read",
        name="Safe Read",
        method="GET",
        path="/items",
        target_component="gateway",
        cost=0.5,
        risk=0,
    )
    mutating_write = DiagnosticTest(
        id="mutating_write",
        name="Mutating Write",
        method="POST",
        path="/items",
        target_component="gateway",
        cost=0.5,
        risk=2,
    )
    likelihoods = {
        "safe_read": {"C1": {"PASS": 1.0, "FAIL": 0.0}, "C2": {"PASS": 0.0, "FAIL": 1.0}},
        "mutating_write": {"C1": {"PASS": 1.0, "FAIL": 0.0}, "C2": {"PASS": 0.0, "FAIL": 1.0}},
    }
    ranked = rank_tests(priors, [mutating_write, safe_read], likelihoods, risk_penalty_lambda=1.0)
    assert ranked[0].test.id == "safe_read"
    assert ranked[0].score > ranked[1].score


def test_zero_leakage_split_and_four_strategy_comparison() -> None:
    """Verify strict train/test split, online self-learning, and 4-strategy comparison."""
    causes = [
        RootCause(id="DB_POOL_EXHAUSTION", name="DB Pool", component="postgres"),
        RootCause(id="CACHE_OUTAGE_RATE_LIMIT", name="Cache Limit", component="redis"),
        RootCause(id="EXTERNAL_API_TIMEOUT", name="Partner Timeout", component="partner_api"),
    ]
    tests = [
        DiagnosticTest("t_write_heavy", "Heavy Mutating Test", "POST", "/orders", "gateway", cost=3.0, risk=2),
        DiagnosticTest("t_db", "DB Probe", "GET", "/health/db", "postgres", cost=1.5, risk=0),
        DiagnosticTest("t_cache", "Cache Probe", "GET", "/health/cache", "redis", cost=0.4, risk=0),
        DiagnosticTest("t_ext", "External Probe", "GET", "/health/external", "partner_api", cost=0.5, risk=0),
    ]

    episodes: list[IncidentEpisode] = []
    for idx in range(6):
        episodes.append(
            IncidentEpisode(
                episode_id=f"db_{idx}",
                true_cause_id="DB_POOL_EXHAUSTION",
                evidence=EvidenceBundle(
                    incident_id=f"db_{idx}",
                    p95_latency_ms=2500.0,
                    error_5xx_rate=0.4,
                    component_distances={"postgres": 0, "redis": 1, "partner_api": 2},
                ),
                test_outcomes={
                    "t_write_heavy": "FAIL",
                    "t_db": "FAIL",
                    "t_cache": "PASS",
                    "t_ext": "PASS",
                },
            )
        )
        episodes.append(
            IncidentEpisode(
                episode_id=f"cache_{idx}",
                true_cause_id="CACHE_OUTAGE_RATE_LIMIT",
                evidence=EvidenceBundle(
                    incident_id=f"cache_{idx}",
                    rate_limit_429_rate=0.35,
                    read_error_rate=0.25,
                    component_distances={"redis": 0, "postgres": 1, "partner_api": 2},
                ),
                test_outcomes={
                    "t_write_heavy": "PASS",
                    "t_db": "PASS",
                    "t_cache": "FAIL",
                    "t_ext": "PASS",
                },
            )
        )
        episodes.append(
            IncidentEpisode(
                episode_id=f"ext_{idx}",
                true_cause_id="EXTERNAL_API_TIMEOUT",
                evidence=EvidenceBundle(
                    incident_id=f"ext_{idx}",
                    timeout_rate=0.5,
                    error_5xx_rate=0.3,
                    component_distances={"partner_api": 0, "postgres": 2, "redis": 2},
                ),
                test_outcomes={
                    "t_write_heavy": "PASS",
                    "t_db": "PASS",
                    "t_cache": "PASS",
                    "t_ext": "TIMEOUT",
                },
            )
        )

    train_eps, test_eps = split_episodes(episodes, train_ratio=0.6, seed=7)
    assert {e.episode_id for e in train_eps}.isdisjoint({e.episode_id for e in test_eps})
    assert len(train_eps) > 0 and len(test_eps) > 0

    learner = LikelihoodLearner(
        cause_ids=[c.id for c in causes],
        test_ids=[t.id for t in tests],
        laplace_alpha=0.5,
    ).fit(train_eps)
    clf = OnlineTelemetryClassifier(causes).fit(train_eps)
    table = learner.likelihood_table()

    strategies = [
        FixedStrategy(),
        RandomStrategy(seed=99),
        RuleBasedStrategy(),
        AdaptiveStrategy(),
    ]

    results_by_strategy = {s.name: [] for s in strategies}
    for ep in test_eps:
        clf_probs = clf.predict_priors(ep.evidence.to_feature_vector())
        for strat in strategies:
            use_ev = strat.name in ("Rule-Based", "Evidence-Aware Adaptive")
            res = run_strategy(
                strategy=strat,
                episode=ep,
                causes=causes,
                tests=tests,
                likelihood_table=table,
                confidence_threshold=0.90,
                use_evidence_priors=use_ev,
                classifier_probs=clf_probs if strat.name == "Evidence-Aware Adaptive" else None,
            )
            results_by_strategy[strat.name].append(res)

    adaptive_results = results_by_strategy["Evidence-Aware Adaptive"]
    fixed_results = results_by_strategy["Fixed"]

    assert all(r.top1_correct for r in adaptive_results)
    assert sum(r.total_risk_incurred for r in adaptive_results) < sum(
        r.total_risk_incurred for r in fixed_results
    )
    assert sum(r.total_cost_seconds for r in adaptive_results) < sum(
        r.total_cost_seconds for r in fixed_results
    )


def test_recovery_verifier() -> None:
    ok = verify_recovery(
        probe_outcomes=[("DB Probe", "PASS"), ("Cache Probe", "PASS")],
        post_fix_error_rate=0.0,
        post_fix_p95_ms=85.0,
        post_fix_schema_drift=0,
    )
    assert ok.status == "VERIFIED_RECOVERED"

    bad = verify_recovery(
        probe_outcomes=[("DB Probe", "FAIL")],
        post_fix_error_rate=0.0,
        post_fix_p95_ms=85.0,
        post_fix_schema_drift=0,
    )
    assert bad.status == "RECOVERY_FAILED"


def test_unknown_cause_and_dumb_baseline_and_ablations() -> None:
    """Verify UNKNOWN_CAUSE prevents 97% false confidence on unseen faults, plus dumb baseline & ablations."""
    known_causes = [
        RootCause("C_CACHE", "Cache Outage", "redis"),
        RootCause("C_EXT", "External Timeout", "partner_api"),
    ]
    tests = [
        DiagnosticTest("t_cache", "Cache Probe", "GET", "/health/cache", "redis", cost=0.3, risk=0),
        DiagnosticTest("t_ext", "External Probe", "GET", "/health/external", "partner_api", cost=0.5, risk=0),
        DiagnosticTest("t_db", "DB Probe", "GET", "/health/db", "postgres", cost=1.5, risk=0),
        DiagnosticTest("t_write", "Write Probe", "POST", "/orders", "write_pipeline", cost=1.0, risk=2),
    ]
    # Train on ONLY Cache and External causes (DB never seen!)
    train_eps = [
        IncidentEpisode(
            f"c_{i}",
            "C_CACHE",
            EvidenceBundle(f"c_{i}"),
            {"t_cache": "FAIL", "t_ext": "PASS", "t_db": "PASS", "t_write": "PASS"},
        )
        for i in range(4)
    ] + [
        IncidentEpisode(
            f"e_{i}",
            "C_EXT",
            EvidenceBundle(f"e_{i}"),
            {"t_cache": "PASS", "t_ext": "TIMEOUT", "t_db": "PASS", "t_write": "PASS"},
        )
        for i in range(4)
    ]
    learner = LikelihoodLearner([c.id for c in known_causes], [t.id for t in tests], laplace_alpha=0.1).fit(train_eps)
    table = learner.likelihood_table()

    # Unseen DB fault fails ONLY t_db (conflicts with both C_CACHE and C_EXT)
    unseen_ep = IncidentEpisode(
        "unseen_db",
        "UNSEEN_DB",
        EvidenceBundle("unseen_db"),
        {"t_cache": "PASS", "t_ext": "PASS", "t_db": "FAIL", "t_write": "PASS"},
    )
    res_open = run_strategy(
        AdaptiveStrategy(),
        unseen_ep,
        known_causes,
        tests,
        table,
        confidence_threshold=0.90,
        unknown_prior=0.15,
    )
    assert res_open.predicted_cause_id == UNKNOWN_CAUSE_ID

    # Verify dumb baseline & ablation modes run cleanly
    dumb = LowestRiskCheapestStrategy()
    no_risk = AdaptiveStrategy(name="Adaptive-No-Risk", use_cost=True, use_risk=False)
    no_cost = AdaptiveStrategy(name="Adaptive-No-Cost", use_cost=False, use_risk=True)
    pure_ig = AdaptiveStrategy(name="Adaptive-Pure-IG", use_cost=False, use_risk=False)
    for strat in (dumb, no_risk, no_cost, pure_ig):
        r = run_strategy(strat, train_eps[0], known_causes, tests, table, unknown_prior=0.05)
        assert r.tests_executed >= 1

    tr, val, te = split_train_val_test(train_eps, train_ratio=0.5, val_ratio=0.25, seed=1)
    s_tr = {e.episode_id for e in tr}
    s_val = {e.episode_id for e in val}
    s_te = {e.episode_id for e in te}
    assert s_tr.isdisjoint(s_val) and s_tr.isdisjoint(s_te) and s_val.isdisjoint(s_te)
