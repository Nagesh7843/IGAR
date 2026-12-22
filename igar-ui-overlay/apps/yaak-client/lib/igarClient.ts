export interface IgarTelemetrySummary {
  count: number;
  p50_ms: number;
  p95_ms: number;
  p99_ms: number;
  error_4xx_rate: number;
  error_5xx_rate: number;
  auth_error_rate: number;
  rate_limit_429_rate: number;
  timeout_rate: number;
  schema_drift_count: number;
  write_error_rate: number;
  read_error_rate: number;
  anomalous: boolean;
}

export interface IgarTopologyNode {
  id: string;
  label: string;
  kind: string;
  status: string;
}

export interface IgarTopologyEdge {
  source: string;
  target: string;
  relation: string;
}

export interface IgarDiagnosticTest {
  id: string;
  name: string;
  method: string;
  path: string;
  target_component: string;
  cost_seconds: number;
  risk: number;
  enabled: boolean;
}

export interface IgarIncidentSummary {
  id: string;
  title: string;
  status: string;
  top_hypothesis_cause: string;
  top_confidence: number;
  confirmed_cause_id: string;
  learned_from: boolean;
}

export interface IgarHypothesis {
  cause_id: string;
  cause_name: string;
  component: string;
  posterior_probability: number;
  supporting_evidence: string[];
  recommended_action: string;
}

export interface IgarExecutionStep {
  step: number;
  test_id: string;
  test_name: string;
  outcome: string;
  cost_seconds: number;
  risk: number;
  expected_ig_bits: number;
  score: number;
  top_cause_after: string;
  top_probability_after: number;
}

export interface IgarDiagnosticRun {
  run_id: string;
  strategy_name: string;
  predicted_cause_id: string;
  final_confidence: number;
  tests_executed: number;
  total_cost_seconds: number;
  total_risk_incurred: number;
  stop_reason: string;
  steps: IgarExecutionStep[];
}

export interface IgarIncidentDetail {
  incident: IgarIncidentSummary;
  hypotheses: IgarHypothesis[];
  diagnostic_runs: IgarDiagnosticRun[];
}

export interface IgarStrategyMetrics {
  episodes_evaluated: number;
  top1_accuracy: number;
  avg_tests_executed: number;
  avg_cost_seconds: number;
  avg_risk_incurred: number;
  total_risk_incurred: number;
}

export interface IgarBenchmarkReport {
  benchmark_id?: string;
  train_episodes: number;
  test_episodes: number;
  zero_data_leakage: boolean;
  strategies: Record<string, IgarStrategyMetrics>;
  recovery_verification: {
    status: string;
    all_probes_passed: boolean;
    telemetry_healthy: boolean;
    reasons: string[];
  };
}

export interface IgarOverview {
  project: { id: string; name: string; base_url: string };
  telemetry: IgarTelemetrySummary;
  topology: { nodes: IgarTopologyNode[]; edges: IgarTopologyEdge[] };
  tests: IgarDiagnosticTest[];
  incidents: IgarIncidentSummary[];
  causes: { id: string; name: string; component: string }[];
  learning_stats: { observed_episodes: number; classifier_updates: number };
  latest_benchmark: IgarBenchmarkReport | null;
}

async function requestJson<T>(baseUrl: string, path: string, init?: RequestInit): Promise<T> {
  const url = `${baseUrl.replace(/\/$/, "")}${path}`;
  const resp = await fetch(url, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers ?? {}),
    },
  });
  if (!resp.ok) {
    const text = await resp.text();
    throw new Error(`${resp.status} ${resp.statusText}: ${text}`);
  }
  return (await resp.json()) as T;
}

export const igarApi = {
  overview: (baseUrl: string) => requestJson<IgarOverview>(baseUrl, "/api/overview"),
  probeTelemetry: (baseUrl: string) =>
    requestJson<{ telemetry: IgarTelemetrySummary }>(baseUrl, "/api/telemetry/probe", {
      method: "POST",
    }),
  simulateTraffic: (baseUrl: string) =>
    requestJson<{ telemetry: IgarTelemetrySummary }>(
      baseUrl,
      "/api/telemetry/simulate-traffic",
      { method: "POST" },
    ),
  resetTelemetry: (baseUrl: string) =>
    requestJson<{ status: string }>(baseUrl, "/api/telemetry/reset", { method: "POST" }),
  detectIncident: (baseUrl: string, title?: string) =>
    requestJson<{ anomaly_detected: boolean; incident_id?: string }>(
      baseUrl,
      "/api/incidents/detect",
      { method: "POST", body: JSON.stringify({ title: title ?? null }) },
    ),
  incidentDetail: (baseUrl: string, incidentId: string) =>
    requestJson<IgarIncidentDetail>(baseUrl, `/api/incidents/${incidentId}`),
  diagnose: (baseUrl: string, incidentId: string, strategy: string, riskPenaltyLambda: number) =>
    requestJson(baseUrl, `/api/incidents/${incidentId}/diagnose`, {
      method: "POST",
      body: JSON.stringify({ strategy, risk_penalty_lambda: riskPenaltyLambda }),
    }),
  learn: (baseUrl: string, incidentId: string, confirmedCauseId: string) =>
    requestJson(baseUrl, `/api/incidents/${incidentId}/learn`, {
      method: "POST",
      body: JSON.stringify({ confirmed_cause_id: confirmedCauseId }),
    }),
  verifyRecovery: (baseUrl: string, incidentId: string) =>
    requestJson<{ status: string; reasons: string[] }>(
      baseUrl,
      `/api/incidents/${incidentId}/verify-recovery`,
      { method: "POST" },
    ),
  updateTestLabels: (
    baseUrl: string,
    testId: string,
    payload: { cost_seconds?: number; risk?: number; enabled?: boolean },
  ) =>
    requestJson(baseUrl, `/api/tests/${testId}`, {
      method: "PATCH",
      body: JSON.stringify(payload),
    }),
  runBenchmark: (baseUrl: string) =>
    requestJson<IgarBenchmarkReport>(baseUrl, "/api/benchmarks/run", { method: "POST" }),
};
