"""Reproducible multi-seed benchmark: UNKNOWN_CAUSE tuning, dumb baseline, ablations, paired 95% CIs, and threshold sweep."""

from __future__ import annotations

import json
import math
import random
import statistics
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import httpx

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR / "igar-ranker-core") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / "igar-ranker-core"))
if str(ROOT_DIR / "target-lab") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / "target-lab"))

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
    run_strategy,
    split_train_val_test,
    verify_recovery,
)

AUTH_HEADERS = {"Authorization": "Bearer igar-valid-token"}

TARGET_CAUSES: list[RootCause] = [
    RootCause("DB_POOL_EXHAUSTION", "PostgreSQL Pool Exhaustion", "postgres"),
    RootCause("AUTH_TOKEN_REGRESSION", "Auth Token Validation Regression", "auth"),
    RootCause("EXTERNAL_API_TIMEOUT", "External Partner API Timeout", "partner_api"),
    RootCause("OPENAPI_SCHEMA_DRIFT", "OpenAPI 3.x Response Schema Drift", "gateway"),
    RootCause("CACHE_OUTAGE_RATE_LIMIT", "Redis Cache Outage / Rate Limit", "redis"),
    RootCause("WRITE_PATH_VALIDATION_BUG", "Write-Path Validation Bug", "write_pipeline"),
]

TARGET_TESTS: list[DiagnosticTest] = [
    DiagnosticTest("probe_orders_read", "Read Orders List", "GET", "/orders", "postgres", cost=0.6, risk=0),
    DiagnosticTest("probe_order_write", "Create Order (Write Path)", "POST", "/orders", "write_pipeline", cost=1.2, risk=2),
    DiagnosticTest("probe_db", "Check Database Health", "GET", "/health/db", "postgres", cost=1.5, risk=0),
    DiagnosticTest("probe_cache", "Check Redis Cache", "GET", "/health/cache", "redis", cost=0.3, risk=0),
    DiagnosticTest("probe_external", "Check External Partner API", "GET", "/health/external", "partner_api", cost=0.5, risk=0),
    DiagnosticTest("probe_auth", "Verify Protected Auth Token", "GET", "/auth/verify", "auth", cost=0.3, risk=0),
    DiagnosticTest("probe_catalog_schema", "Validate Catalog OpenAPI Contract", "GET", "/catalog", "gateway", cost=0.4, risk=0),
]

SCENARIO_LIST = [c.id for c in TARGET_CAUSES]

COMBINED_PAIRS: list[tuple[str, str]] = [
    ("DB_POOL_EXHAUSTION", "CACHE_OUTAGE_RATE_LIMIT"),
    ("EXTERNAL_API_TIMEOUT", "OPENAPI_SCHEMA_DRIFT"),
    ("AUTH_TOKEN_REGRESSION", "WRITE_PATH_VALIDATION_BUG"),
]


def _check_catalog_schema(payload: Any) -> bool:
    if not isinstance(payload, list) or not payload:
        return False
    required = {"sku", "name", "price_cents", "in_stock"}
    return all(isinstance(item, dict) and required.issubset(item.keys()) for item in payload)


def execute_diagnostic_probe(client: Any, test: DiagnosticTest) -> tuple[str, float]:
    """Execute a real HTTP probe against target-lab without reading /_faults."""
    start = time.perf_counter()
    try:
        if test.method == "GET":
            resp = client.get(test.path, headers=AUTH_HEADERS)
        elif test.method == "POST":
            resp = client.post(
                test.path,
                headers=AUTH_HEADERS,
                json={"sku": "api-pro", "quantity": 1},
            )
        else:
            resp = client.request(test.method, test.path, headers=AUTH_HEADERS)
        elapsed = max(0.05, round(time.perf_counter() - start, 4))
    except httpx.TimeoutException:
        return "TIMEOUT", max(0.5, round(time.perf_counter() - start, 4))

    if resp.status_code in (504, 408):
        return "TIMEOUT", max(elapsed, test.cost)
    if resp.status_code >= 400:
        return "FAIL", max(elapsed, test.cost)
    if test.id == "probe_catalog_schema" and not _check_catalog_schema(resp.json()):
        return "FAIL", max(elapsed, test.cost)
    return "PASS", max(elapsed, test.cost)


def collect_blind_evidence(client: Any, episode_id: str) -> EvidenceBundle:
    """Observe normal traffic endpoints (never /_faults) to build an EvidenceBundle."""
    traffic_calls = [
        ("GET", "/catalog", None),
        ("GET", "/orders", None),
        ("GET", "/orders/quote?sku=api-pro", None),
        ("POST", "/orders", {"sku": "api-pro", "quantity": 1}),
    ]
    total = len(traffic_calls)
    err_4xx = err_5xx = auth_err = rl_429 = timeouts = schema_drift = write_errs = read_errs = 0
    latencies: list[float] = []

    for method, path, body in traffic_calls:
        t0 = time.perf_counter()
        if method == "GET":
            resp = client.get(path, headers=AUTH_HEADERS)
        else:
            resp = client.post(path, headers=AUTH_HEADERS, json=body)
        lat_ms = (time.perf_counter() - t0) * 1000.0
        latencies.append(lat_ms)

        if resp.status_code in (401, 403):
            auth_err += 1
        if resp.status_code == 429:
            rl_429 += 1
        if 400 <= resp.status_code < 500:
            err_4xx += 1
        if resp.status_code == 504:
            timeouts += 1
        if resp.status_code >= 500:
            err_5xx += 1
        if method == "POST" and resp.status_code >= 400:
            write_errs += 1
        if method == "GET" and resp.status_code >= 400:
            read_errs += 1
        if path == "/catalog" and resp.status_code == 200 and not _check_catalog_schema(resp.json()):
            schema_drift += 1

    latencies.sort()
    p95 = latencies[min(len(latencies) - 1, int(0.95 * len(latencies)))]

    distances = {
        "gateway": 0,
        "auth": 1,
        "postgres": 1,
        "redis": 1,
        "write_pipeline": 1,
        "partner_api": 2,
    }
    return EvidenceBundle(
        incident_id=episode_id,
        failing_endpoints=("/orders", "/catalog"),
        error_4xx_rate=err_4xx / total,
        error_5xx_rate=err_5xx / total,
        auth_error_rate=auth_err / total,
        rate_limit_429_rate=rl_429 / total,
        timeout_rate=timeouts / total,
        p95_latency_ms=p95,
        schema_drift_count=schema_drift,
        write_error_rate=float(write_errs),
        read_error_rate=read_errs / 3.0,
        component_distances=distances,
    )


def _capture_base_observations(client: Any) -> dict[str, tuple[EvidenceBundle, dict[str, str], dict[str, float]]]:
    base: dict[str, tuple[EvidenceBundle, dict[str, str], dict[str, float]]] = {}
    for fault in SCENARIO_LIST:
        client.post("/_faults/activate", json={"fault": fault, "db_delay_ms": 20})
        ev = collect_blind_evidence(client, f"base_{fault.lower()}")
        outcomes: dict[str, str] = {}
        costs: dict[str, float] = {}
        for test in TARGET_TESTS:
            out, cost = execute_diagnostic_probe(client, test)
            outcomes[test.id] = out
            costs[test.id] = cost
        base[fault] = (ev, outcomes, costs)
        client.post("/_faults/reset")
    return base


def _perturb_episode(
    ep_id: str,
    cause_id: str,
    base_ev: EvidenceBundle,
    base_outcomes: dict[str, str],
    base_costs: dict[str, float],
    rng: random.Random,
    probe_noise_rate: float,
) -> IncidentEpisode:
    noisy_outcomes: dict[str, str] = {}
    noisy_costs: dict[str, float] = {}
    for tid, out in base_outcomes.items():
        if rng.random() < probe_noise_rate:
            noisy_outcomes[tid] = "FAIL" if out == "PASS" else "PASS"
        else:
            noisy_outcomes[tid] = out
        noisy_costs[tid] = round(max(0.1, base_costs[tid] * rng.uniform(0.85, 1.25)), 3)

    def clip01(val: float) -> float:
        return round(min(1.0, max(0.0, val + rng.uniform(-0.08, 0.08))), 4)

    noisy_ev = EvidenceBundle(
        incident_id=ep_id,
        failing_endpoints=base_ev.failing_endpoints,
        error_4xx_rate=clip01(base_ev.error_4xx_rate),
        error_5xx_rate=clip01(base_ev.error_5xx_rate),
        auth_error_rate=clip01(base_ev.auth_error_rate),
        rate_limit_429_rate=clip01(base_ev.rate_limit_429_rate),
        timeout_rate=clip01(base_ev.timeout_rate),
        p95_latency_ms=round(max(20.0, base_ev.p95_latency_ms * rng.uniform(0.8, 1.3)), 1),
        schema_drift_count=base_ev.schema_drift_count,
        write_error_rate=clip01(base_ev.write_error_rate),
        read_error_rate=clip01(base_ev.read_error_rate),
        component_distances=base_ev.component_distances,
    )
    return IncidentEpisode(
        episode_id=ep_id,
        true_cause_id=cause_id,
        evidence=noisy_ev,
        test_outcomes=noisy_outcomes,  # type: ignore[arg-type]
        test_costs=noisy_costs,
    )


def _build_combined_episode(
    ep_id: str,
    fault_a: str,
    fault_b: str,
    base: dict[str, tuple[EvidenceBundle, dict[str, str], dict[str, float]]],
    rng: random.Random,
    probe_noise_rate: float,
) -> tuple[IncidentEpisode, set[str]]:
    ev_a, out_a, cost_a = base[fault_a]
    ev_b, out_b, _ = base[fault_b]
    merged_outcomes: dict[str, str] = {}
    for t in TARGET_TESTS:
        oa, ob = out_a[t.id], out_b[t.id]
        if "TIMEOUT" in (oa, ob):
            merged = "TIMEOUT"
        elif "FAIL" in (oa, ob):
            merged = "FAIL"
        else:
            merged = "PASS"
        if rng.random() < probe_noise_rate:
            merged = "FAIL" if merged == "PASS" else "PASS"
        merged_outcomes[t.id] = merged

    merged_ev = EvidenceBundle(
        incident_id=ep_id,
        failing_endpoints=ev_a.failing_endpoints,
        error_4xx_rate=max(ev_a.error_4xx_rate, ev_b.error_4xx_rate),
        error_5xx_rate=max(ev_a.error_5xx_rate, ev_b.error_5xx_rate),
        auth_error_rate=max(ev_a.auth_error_rate, ev_b.auth_error_rate),
        rate_limit_429_rate=max(ev_a.rate_limit_429_rate, ev_b.rate_limit_429_rate),
        timeout_rate=max(ev_a.timeout_rate, ev_b.timeout_rate),
        p95_latency_ms=max(ev_a.p95_latency_ms, ev_b.p95_latency_ms),
        schema_drift_count=max(ev_a.schema_drift_count, ev_b.schema_drift_count),
        write_error_rate=max(ev_a.write_error_rate, ev_b.write_error_rate),
        read_error_rate=max(ev_a.read_error_rate, ev_b.read_error_rate),
        component_distances=ev_a.component_distances,
    )
    ep = IncidentEpisode(
        episode_id=ep_id,
        true_cause_id=fault_a,
        evidence=merged_ev,
        test_outcomes=merged_outcomes,  # type: ignore[arg-type]
        test_costs=cost_a,
    )
    return ep, {fault_a, fault_b}


def _tune_unknown_prior_on_validation(
    val_episodes: list[IncidentEpisode],
    causes: list[RootCause],
    likelihood_table: dict[str, dict[str, dict[str, float]]],
    clf: OnlineTelemetryClassifier,
    rng: random.Random,
) -> float:
    """Tune unknown_prior on validation data separate from the test set.

    Includes synthetic out-of-distribution validation probes alongside known
    validation episodes so unknown_prior balances known accuracy vs open-set
    abstention.
    """
    candidates = [0.03, 0.06, 0.12, 0.20]
    best_prior = 0.06
    best_score = -1.0

    # Synthetic OOD validation episodes (unrelated probe failures)
    ood_val: list[IncidentEpisode] = []
    for idx in range(min(4, len(val_episodes))):
        outs = {t.id: ("FAIL" if idx % 2 == i % 2 else "PASS") for i, t in enumerate(TARGET_TESTS)}
        ood_val.append(
            IncidentEpisode(
                episode_id=f"val_ood_{idx}",
                true_cause_id=UNKNOWN_CAUSE_ID,
                evidence=EvidenceBundle(f"val_ood_{idx}"),
                test_outcomes=outs,  # type: ignore[arg-type]
            )
        )

    for cand in candidates:
        known_ok = 0
        for ep in val_episodes:
            res = run_strategy(
                AdaptiveStrategy(),
                ep,
                causes,
                TARGET_TESTS,
                likelihood_table,
                confidence_threshold=0.90,
                use_evidence_priors=True,
                classifier_probs=clf.predict_priors(ep.evidence.to_feature_vector()),
                unknown_prior=cand,
            )
            if res.top1_correct:
                known_ok += 1
        ood_ok = 0
        for ep in ood_val:
            res = run_strategy(
                AdaptiveStrategy(),
                ep,
                causes,
                TARGET_TESTS,
                likelihood_table,
                confidence_threshold=0.90,
                use_evidence_priors=False,
                unknown_prior=cand,
            )
            if res.predicted_cause_id == UNKNOWN_CAUSE_ID:
                ood_ok += 1

        known_acc = known_ok / max(1, len(val_episodes))
        ood_acc = ood_ok / max(1, len(ood_val))
        balanced = 0.80 * known_acc + 0.20 * ood_acc
        if balanced > best_score:
            best_score = balanced
            best_prior = cand
    return best_prior


def _paired_ci95(diffs: list[float]) -> dict[str, float]:
    """Compute paired mean difference and 95% confidence interval (normal/t approx)."""
    n = len(diffs)
    if n == 0:
        return {"mean_diff": 0.0, "ci95_low": 0.0, "ci95_high": 0.0, "n": 0}
    mean_d = statistics.mean(diffs)
    if n == 1:
        return {"mean_diff": round(mean_d, 4), "ci95_low": round(mean_d, 4), "ci95_high": round(mean_d, 4), "n": 1}
    sd = statistics.stdev(diffs)
    # Use t_0.975 ~ 1.96 for large paired episode counts (n >= 30)
    t_crit = 1.96 if n >= 30 else 2.093
    margin = t_crit * (sd / math.sqrt(n))
    return {
        "mean_diff": round(mean_d, 4),
        "ci95_low": round(mean_d - margin, 4),
        "ci95_high": round(mean_d + margin, 4),
        "n": n,
    }


def run_full_benchmark(
    client: Any | None = None,
    repeats_per_fault: int = 8,
    num_seeds: int = 10,
    probe_noise_rate: float = 0.12,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Run paired comparisons (with ablations + dumb baseline), threshold sweep, combined & unseen faults."""
    if client is None:
        from fastapi.testclient import TestClient
        from gateway_app.main import app as target_app

        client = TestClient(target_app)

    base = _capture_base_observations(client)

    def make_strategies(seed: int) -> list[Any]:
        return [
            FixedStrategy(),
            RandomStrategy(seed=seed),
            RuleBasedStrategy(),
            LowestRiskCheapestStrategy(),
            AdaptiveStrategy(name="Evidence-Aware Adaptive", use_cost=True, use_risk=True),
            AdaptiveStrategy(name="Ablation: No Risk Penalty", use_cost=True, use_risk=False),
            AdaptiveStrategy(name="Ablation: No Cost Weight", use_cost=False, use_risk=True),
            AdaptiveStrategy(name="Ablation: Pure IG", use_cost=False, use_risk=False),
        ]

    strategy_names = [s.name for s in make_strategies(0)]
    paired_records: dict[str, list[dict[str, float]]] = {name: [] for name in strategy_names}
    tuned_priors: list[float] = []
    split_counts = {"train": 0, "val": 0, "test": 0}
    leakage_free_all_seeds = True

    # --- 1. Paired Multi-Seed Evaluation (Train / Val / Test strict 3-way split) ---
    for seed in range(num_seeds):
        rng = random.Random(1000 + seed)
        episodes: list[IncidentEpisode] = []
        for fault in SCENARIO_LIST:
            ev, outs, costs = base[fault]
            for rep in range(repeats_per_fault):
                episodes.append(
                    _perturb_episode(
                        f"s{seed}_{fault.lower()}_{rep}",
                        fault,
                        ev,
                        outs,
                        costs,
                        rng,
                        probe_noise_rate=probe_noise_rate,
                    )
                )

        train_eps, val_eps, test_eps = split_train_val_test(
            episodes, train_ratio=0.50, val_ratio=0.25, seed=seed
        )
        tr_ids = {e.episode_id for e in train_eps}
        val_ids = {e.episode_id for e in val_eps}
        te_ids = {e.episode_id for e in test_eps}
        seed_disjoint = tr_ids.isdisjoint(val_ids) and tr_ids.isdisjoint(te_ids) and val_ids.isdisjoint(te_ids)
        leakage_free_all_seeds = leakage_free_all_seeds and seed_disjoint
        split_counts = {"train": len(train_eps), "val": len(val_eps), "test": len(test_eps)}

        learner = LikelihoodLearner(
            cause_ids=[c.id for c in TARGET_CAUSES],
            test_ids=[t.id for t in TARGET_TESTS],
            laplace_alpha=0.2,
        ).fit(train_eps)
        clf = OnlineTelemetryClassifier(TARGET_CAUSES).fit(train_eps)
        table = learner.likelihood_table()

        unknown_prior = _tune_unknown_prior_on_validation(val_eps, TARGET_CAUSES, table, clf, rng)
        tuned_priors.append(unknown_prior)

        strat_list = make_strategies(seed)
        for ep in test_eps:
            clf_probs = clf.predict_priors(ep.evidence.to_feature_vector())
            for strat in strat_list:
                use_ev = strat.name in (
                    "Rule-Based",
                    "Evidence-Aware Adaptive",
                    "Ablation: No Risk Penalty",
                    "Ablation: No Cost Weight",
                    "Ablation: Pure IG",
                )
                res = run_strategy(
                    strategy=strat,
                    episode=ep,
                    causes=TARGET_CAUSES,
                    tests=TARGET_TESTS,
                    likelihood_table=table,
                    confidence_threshold=0.90,
                    max_cost_budget=25.0,
                    max_risk_budget=10,
                    risk_penalty_lambda=1.0,
                    use_evidence_priors=use_ev,
                    classifier_probs=clf_probs if use_ev and strat.name != "Rule-Based" else None,
                    unknown_prior=unknown_prior,
                )
                paired_records[strat.name].append(
                    {
                        "acc": 1.0 if res.top1_correct else 0.0,
                        "tests": float(res.tests_executed),
                        "cost": float(res.total_cost_seconds),
                        "risk": float(res.total_risk_incurred),
                    }
                )

    strategies_summary: dict[str, dict[str, Any]] = {}
    for name, recs in paired_records.items():
        n = len(recs)
        strategies_summary[name] = {
            "episodes_evaluated": n,
            "top1_accuracy": round(statistics.mean(r["acc"] for r in recs), 4),
            "avg_tests_executed": round(statistics.mean(r["tests"] for r in recs), 3),
            "avg_cost_seconds": round(statistics.mean(r["cost"] for r in recs), 3),
            "avg_risk_incurred": round(statistics.mean(r["risk"] for r in recs), 3),
            "total_risk_incurred": round(sum(r["risk"] for r in recs), 2),
        }

    # Paired 95% CIs on identical held-out episodes: Adaptive - Baseline
    adaptive_recs = paired_records["Evidence-Aware Adaptive"]
    paired_vs_baselines: dict[str, dict[str, Any]] = {}
    for baseline in ("Fixed", "Rule-Based", "Lowest-Risk-Cheapest", "Ablation: No Risk Penalty", "Ablation: No Cost Weight", "Ablation: Pure IG"):
        base_recs = paired_records[baseline]
        paired_vs_baselines[f"Adaptive_minus_{baseline}"] = {
            "accuracy_diff": _paired_ci95([a["acc"] - b["acc"] for a, b in zip(adaptive_recs, base_recs)]),
            "tests_diff": _paired_ci95([a["tests"] - b["tests"] for a, b in zip(adaptive_recs, base_recs)]),
            "cost_seconds_diff": _paired_ci95([a["cost"] - b["cost"] for a, b in zip(adaptive_recs, base_recs)]),
            "risk_diff": _paired_ci95([a["risk"] - b["risk"] for a, b in zip(adaptive_recs, base_recs)]),
        }

    # --- 2. Confidence Threshold Sweep (Testing early-stopping hypothesis empirically) ---
    sweep_thresholds = [0.75, 0.80, 0.85, 0.90, 0.95]
    sweep_results: dict[str, dict[str, Any]] = {}
    rng_sw = random.Random(555)
    sw_episodes = [
        _perturb_episode(f"sw_{f}_{rep}", f, *base[f], rng_sw, probe_noise_rate=probe_noise_rate)
        for f in SCENARIO_LIST
        for rep in range(10)
    ]
    sw_tr, sw_val, sw_te = split_train_val_test(sw_episodes, train_ratio=0.5, val_ratio=0.25, seed=55)
    sw_learner = LikelihoodLearner(
        cause_ids=[c.id for c in TARGET_CAUSES],
        test_ids=[t.id for t in TARGET_TESTS],
        laplace_alpha=0.2,
    ).fit(sw_tr)
    sw_clf = OnlineTelemetryClassifier(TARGET_CAUSES).fit(sw_tr)
    sw_table = sw_learner.likelihood_table()
    sw_unknown_p = _tune_unknown_prior_on_validation(sw_val, TARGET_CAUSES, sw_table, sw_clf, rng_sw)

    for thresh in sweep_thresholds:
        thresh_key = f"conf_{thresh:.2f}"
        sweep_results[thresh_key] = {}
        for strat in (FixedStrategy(), RuleBasedStrategy(), LowestRiskCheapestStrategy(), AdaptiveStrategy()):
            runs = [
                run_strategy(
                    strategy=strat,
                    episode=ep,
                    causes=TARGET_CAUSES,
                    tests=TARGET_TESTS,
                    likelihood_table=sw_table,
                    confidence_threshold=thresh,
                    use_evidence_priors=(strat.name in ("Rule-Based", "Evidence-Aware Adaptive")),
                    classifier_probs=sw_clf.predict_priors(ep.evidence.to_feature_vector())
                    if strat.name == "Evidence-Aware Adaptive"
                    else None,
                    unknown_prior=sw_unknown_p,
                )
                for ep in sw_te
            ]
            sweep_results[thresh_key][strat.name] = {
                "accuracy": round(sum(1 for r in runs if r.top1_correct) / len(runs), 4),
                "avg_tests": round(statistics.mean(r.tests_executed for r in runs), 3),
                "avg_cost_s": round(statistics.mean(r.total_cost_seconds for r in runs), 3),
                "avg_risk": round(statistics.mean(r.total_risk_incurred for r in runs), 3),
            }

    # --- 3. Combined / Concurrent Faults Evaluation ---
    comb_recs: dict[str, list[dict[str, float]]] = {
        s.name: [] for s in (FixedStrategy(), RuleBasedStrategy(), LowestRiskCheapestStrategy(), AdaptiveStrategy())
    }
    for seed in range(num_seeds):
        rng = random.Random(2000 + seed)
        train_single = [
            _perturb_episode(f"cs{seed}_{f}_{rep}", f, *base[f], rng, probe_noise_rate=probe_noise_rate)
            for f in SCENARIO_LIST
            for rep in range(4)
        ]
        learner = LikelihoodLearner(
            cause_ids=[c.id for c in TARGET_CAUSES],
            test_ids=[t.id for t in TARGET_TESTS],
            laplace_alpha=0.2,
        ).fit(train_single)
        clf = OnlineTelemetryClassifier(TARGET_CAUSES).fit(train_single)
        table = learner.likelihood_table()

        for strat in (FixedStrategy(), RuleBasedStrategy(), LowestRiskCheapestStrategy(), AdaptiveStrategy()):
            for idx, (fa, fb) in enumerate(COMBINED_PAIRS):
                ep, truth_set = _build_combined_episode(f"comb_{seed}_{idx}", fa, fb, base, rng, probe_noise_rate)
                res = run_strategy(
                    strategy=strat,
                    episode=ep,
                    causes=TARGET_CAUSES,
                    tests=TARGET_TESTS,
                    likelihood_table=table,
                    confidence_threshold=0.90,
                    use_evidence_priors=(strat.name in ("Rule-Based", "Evidence-Aware Adaptive")),
                    classifier_probs=clf.predict_priors(ep.evidence.to_feature_vector())
                    if strat.name == "Evidence-Aware Adaptive"
                    else None,
                    unknown_prior=0.10,
                )
                top2 = {
                    cid
                    for cid, _ in sorted(res.final_posteriors.items(), key=lambda kv: kv[1], reverse=True)[:2]
                }
                comb_recs[strat.name].append(
                    {
                        "top1_hit": 1.0 if res.predicted_cause_id in truth_set else 0.0,
                        "top2_recall": len(top2 & truth_set) / 2.0,
                        "tests": float(res.tests_executed),
                        "cost": float(res.total_cost_seconds),
                        "risk": float(res.total_risk_incurred),
                    }
                )

    combined_summary = {
        name: {
            "episodes_evaluated": len(recs),
            "top1_any_active_fault": round(statistics.mean(r["top1_hit"] for r in recs), 4),
            "top2_both_faults_recall": round(statistics.mean(r["top2_recall"] for r in recs), 4),
            "avg_tests_executed": round(statistics.mean(r["tests"] for r in recs), 3),
            "avg_cost_seconds": round(statistics.mean(r["cost"] for r in recs), 3),
            "avg_risk_incurred": round(statistics.mean(r["risk"] for r in recs), 3),
        }
        for name, recs in comb_recs.items()
    }

    # --- 4. Unseen Fault Open-Set Abstention (Leave-One-Fault-Out with UNKNOWN_CAUSE) ---
    unseen_results: dict[str, dict[str, Any]] = {}
    rng_unseen = random.Random(3000)
    for held_out_fault in SCENARIO_LIST:
        seen_causes = [c for c in TARGET_CAUSES if c.id != held_out_fault]
        all_seen = [
            _perturb_episode(f"lo_{held_out_fault}_{f}_{rep}", f, *base[f], rng_unseen, probe_noise_rate=0.05)
            for f in SCENARIO_LIST
            if f != held_out_fault
            for rep in range(6)
        ]
        tr_seen, val_seen, _ = split_train_val_test(all_seen, train_ratio=0.6, val_ratio=0.25, seed=30)
        learner_5 = LikelihoodLearner(
            cause_ids=[c.id for c in seen_causes],
            test_ids=[t.id for t in TARGET_TESTS],
            laplace_alpha=0.2,
        ).fit(tr_seen)
        clf_5 = OnlineTelemetryClassifier(seen_causes).fit(tr_seen)
        table_5 = learner_5.likelihood_table()
        tuned_up = _tune_unknown_prior_on_validation(val_seen, seen_causes, table_5, clf_5, rng_unseen)

        unseen_ep = _perturb_episode(
            f"unseen_{held_out_fault}", held_out_fault, *base[held_out_fault], rng_unseen, probe_noise_rate=0.05
        )
        res_open = run_strategy(
            strategy=AdaptiveStrategy(),
            episode=unseen_ep,
            causes=seen_causes,
            tests=TARGET_TESTS,
            likelihood_table=table_5,
            confidence_threshold=0.90,
            use_evidence_priors=True,
            classifier_probs=clf_5.predict_priors(unseen_ep.evidence.to_feature_vector()),
            unknown_prior=tuned_up,
        )
        unseen_results[held_out_fault] = {
            "flagged_unknown": res_open.predicted_cause_id == UNKNOWN_CAUSE_ID,
            "predicted_cause": res_open.predicted_cause_id,
            "confidence": round(res_open.final_confidence, 4),
            "unknown_posterior": round(res_open.final_posteriors.get(UNKNOWN_CAUSE_ID, 0.0), 4),
            "tuned_unknown_prior": tuned_up,
            "tests_executed": res_open.tests_executed,
            "cost_seconds": res_open.total_cost_seconds,
            "risk_incurred": res_open.total_risk_incurred,
        }

    unknown_flagged_rate = round(
        sum(1 for v in unseen_results.values() if v["flagged_unknown"]) / len(unseen_results), 4
    )

    # --- 5. Recovery verification (measured from real post-reset HTTP probes) ---
    client.post("/_faults/reset")
    probe_checks: list[tuple[str, str]] = []
    rec_latencies_ms: list[float] = []
    rec_errors = 0
    rec_drift = 0
    for t in TARGET_TESTS:
        if t.risk != 0:
            continue
        t0 = time.perf_counter()
        resp = client.get(t.path, headers=AUTH_HEADERS)
        rec_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        drift_hit = t.id == "probe_catalog_schema" and resp.status_code == 200 and not _check_catalog_schema(resp.json())
        if drift_hit:
            rec_drift += 1
        if resp.status_code >= 400 or drift_hit:
            rec_errors += 1
            probe_checks.append((t.name, "FAIL"))
        else:
            probe_checks.append((t.name, "PASS"))

    rec_latencies_ms.sort()
    measured_rec_error_rate = round(rec_errors / max(1, len(probe_checks)), 4)
    measured_rec_p95_ms = round(
        rec_latencies_ms[min(len(rec_latencies_ms) - 1, int(0.95 * (len(rec_latencies_ms) - 1)))]
        if rec_latencies_ms
        else 0.0,
        2,
    )
    recovery = verify_recovery(
        probe_outcomes=probe_checks,
        post_fix_error_rate=measured_rec_error_rate,
        post_fix_p95_ms=measured_rec_p95_ms,
        post_fix_schema_drift=rec_drift,
    )

    report = {
        "benchmark_config": {
            "num_seeds": num_seeds,
            "repeats_per_fault": repeats_per_fault,
            "probe_noise_rate": probe_noise_rate,
            "tuned_unknown_priors_mean": round(statistics.mean(tuned_priors), 3),
        },
        "split_audit": {
            "function": "igar_ranker.learner.split_train_val_test",
            "per_seed_counts": split_counts,
            "zero_episode_overlap_verified": leakage_free_all_seeds,
            "limitation_note": "Single-fault episodes are perturbed from 6 deterministic target-lab base signatures with 12% probe flips and latency/rate jitter.",
        },
        "train_episodes": split_counts["train"],
        "test_episodes": split_counts["test"],
        "zero_data_leakage": leakage_free_all_seeds,
        "strategies": strategies_summary,
        "paired_95ci_vs_baselines": paired_vs_baselines,
        "confidence_threshold_sweep": sweep_results,
        "combined_faults": combined_summary,
        "unseen_fault_open_set": {
            "unknown_abstention_rate": unknown_flagged_rate,
            "per_held_out_fault": unseen_results,
        },
        "live_vs_benchmark_reconciliation": (
            "Live target-lab HTTP runs execute with 0% probe noise and laplace_alpha=0.05, so safe read probes "
            "(plus write_error_rate evidence from simulate-traffic) exceed 0.90 confidence without executing POST /orders (risk=0). "
            "The noisy benchmark flips 12% of probe outcomes and uses laplace_alpha=0.2, preventing safe probes alone from "
            "reaching 0.90 on noisy runs and forcing fallback onto higher-risk probes (avg risk > 0)."
        ),
        "measured_recovery_telemetry": {
            "error_rate": measured_rec_error_rate,
            "p95_ms": measured_rec_p95_ms,
            "schema_drift": rec_drift,
        },
        "recovery_verification": asdict(recovery),
    }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report


if __name__ == "__main__":
    out_file = ROOT_DIR / "target-lab" / "benchmark" / "latest_benchmark.json"
    result = run_full_benchmark(
        repeats_per_fault=8, num_seeds=10, probe_noise_rate=0.12, output_path=out_file
    )
    print(json.dumps(result, indent=2))
