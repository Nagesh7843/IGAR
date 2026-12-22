import { Banner, Button, HStack, PillButton } from "@yaakapp-internal/ui";
import classNames from "classnames";
import { useAtom } from "jotai";
import {
  Activity,
  AlertTriangle,
  Brain,
  CheckCircle2,
  FlaskConical,
  Network,
  Play,
  RefreshCw,
  ShieldCheck,
} from "lucide-react";
import { useCallback, useEffect, useState } from "react";
import { igarBackendUrlAtom } from "../lib/igarAtoms";
import type { IgarIncidentDetail, IgarOverview, IgarTopologyNode } from "../lib/igarClient";
import { igarApi } from "../lib/igarClient";

const NODE_POSITIONS: Record<string, { x: number; y: number }> = {
  gateway: { x: 250, y: 45 },
  auth: { x: 75, y: 145 },
  postgres: { x: 195, y: 185 },
  redis: { x: 325, y: 185 },
  write_pipeline: { x: 430, y: 120 },
  partner_api: { x: 445, y: 215 },
};

const STRATEGIES = [
  "Evidence-Aware Adaptive",
  "Rule-Based",
  "Fixed",
  "Random",
];

function RiskBadge({ risk }: { risk: number }) {
  const label = risk === 0 ? "0: Safe Read" : risk === 1 ? "1: Heavy" : "2: Mutating";
  const color =
    risk === 0
      ? "bg-success/15 text-success border-success/30"
      : risk === 1
        ? "bg-warning/15 text-warning border-warning/30"
        : "bg-danger/15 text-danger border-danger/30";
  return (
    <span className={classNames("px-1.5 py-0.5 text-[11px] rounded border font-medium", color)}>
      {label}
    </span>
  );
}

export function IgarReliabilityCenter() {
  const [backendUrl, setBackendUrl] = useAtom(igarBackendUrlAtom);
  const [overview, setOverview] = useState<IgarOverview | null>(null);
  const [selectedIncidentId, setSelectedIncidentId] = useState<string | null>(null);
  const [incidentDetail, setIncidentDetail] = useState<IgarIncidentDetail | null>(null);
  const [strategy, setStrategy] = useState<string>("Evidence-Aware Adaptive");
  const [lambdaPenalty, setLambdaPenalty] = useState<number>(1.0);
  const [confirmCause, setConfirmCause] = useState<string>("");
  const [selectedNode, setSelectedNode] = useState<string | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  const loadOverview = useCallback(async () => {
    try {
      setError(null);
      const data = await igarApi.overview(backendUrl);
      setOverview(data);
      if (data.incidents.length > 0 && !selectedIncidentId) {
        setSelectedIncidentId(data.incidents[0]!.id);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  }, [backendUrl, selectedIncidentId]);

  const loadIncident = useCallback(
    async (incId: string) => {
      try {
        const detail = await igarApi.incidentDetail(backendUrl, incId);
        setIncidentDetail(detail);
        setConfirmCause(
          detail.incident.confirmed_cause_id || detail.incident.top_hypothesis_cause || "",
        );
      } catch (err) {
        setError(err instanceof Error ? err.message : String(err));
      }
    },
    [backendUrl],
  );

  useEffect(() => {
    void loadOverview();
  }, [loadOverview]);

  useEffect(() => {
    if (selectedIncidentId) {
      void loadIncident(selectedIncidentId);
    } else {
      setIncidentDetail(null);
    }
  }, [selectedIncidentId, loadIncident]);

  async function runAction(label: string, fn: () => Promise<void>) {
    setBusy(label);
    setError(null);
    setNotice(null);
    try {
      await fn();
      await loadOverview();
      if (selectedIncidentId) {
        await loadIncident(selectedIncidentId);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(null);
    }
  }

  const telemetry = overview?.telemetry;
  const nodes: IgarTopologyNode[] = overview?.topology.nodes ?? [];
  const edges = overview?.topology.edges ?? [];
  const visibleTests = (overview?.tests ?? []).filter(
    (t) => !selectedNode || t.target_component === selectedNode,
  );

  return (
    <div className="h-full overflow-y-auto p-4 space-y-4 bg-surface text-text">
      {/* Header Bar */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-border-subtle pb-3">
        <div>
          <HStack space={1.5}>
            <ShieldCheck className="w-5 h-5 text-primary" />
            <h1 className="text-base font-semibold">IGAR API Reliability Center</h1>
            <PillButton color={telemetry?.anomalous ? "danger" : "success"}>
              {telemetry?.anomalous ? "ANOMALY DETECTED" : "HEALTHY"}
            </PillButton>
            {overview && (
              <PillButton color="info">
                Offline Learner: {overview.learning_stats.observed_episodes} episodes
              </PillButton>
            )}
          </HStack>
          <p className="text-xs text-text-subtle mt-1">
            Target: {overview?.project.base_url ?? "http://127.0.0.1:8010"} • Backend:{" "}
            <input
              value={backendUrl}
              onChange={(e) => setBackendUrl(e.target.value)}
              className="bg-surface-highlight border border-border-subtle rounded px-1.5 py-0.5 text-xs w-48"
            />
          </p>
        </div>

        <HStack space={1.5}>
          <Button
            size="sm"
            variant="border"
            disabled={busy != null}
            onClick={() => runAction("refresh", async () => {})}
          >
            <RefreshCw className="w-3.5 h-3.5 mr-1" />
            Refresh
          </Button>
          <Button
            size="sm"
            variant="border"
            disabled={busy != null}
            onClick={() =>
              runAction("probe", async () => {
                await igarApi.probeTelemetry(backendUrl);
                setNotice("Executed safe probes and recorded telemetry.");
              })
            }
          >
            <Activity className="w-3.5 h-3.5 mr-1" />
            Probe Target
          </Button>
          <Button
            size="sm"
            variant="border"
            disabled={busy != null}
            onClick={() =>
              runAction("traffic", async () => {
                await igarApi.simulateTraffic(backendUrl);
                setNotice("Simulated mixed read+write API traffic.");
              })
            }
          >
            Simulate Traffic
          </Button>
          <Button
            size="sm"
            variant="border"
            disabled={busy != null}
            onClick={() =>
              runAction("reset-telemetry", async () => {
                await igarApi.resetTelemetry(backendUrl);
                setNotice("Cleared telemetry window watermark.");
              })
            }
          >
            Reset Window
          </Button>
          <Button
            size="sm"
            color="primary"
            disabled={busy != null}
            onClick={() =>
              runAction("detect", async () => {
                const res = await igarApi.detectIncident(backendUrl);
                if (res.anomaly_detected && res.incident_id) {
                  setSelectedIncidentId(res.incident_id);
                  setNotice(`Opened incident ${res.incident_id} from operational evidence.`);
                } else {
                  setNotice("No anomaly detected in recent telemetry window.");
                }
              })
            }
          >
            <AlertTriangle className="w-3.5 h-3.5 mr-1" />
            Detect Incident
          </Button>
          <Button
            size="sm"
            variant="border"
            disabled={busy != null}
            onClick={() =>
              runAction("benchmark", async () => {
                await igarApi.runBenchmark(backendUrl);
                setNotice("Completed 6-fault zero-leakage 4-strategy benchmark.");
              })
            }
          >
            <FlaskConical className="w-3.5 h-3.5 mr-1" />
            Run Benchmark
          </Button>
        </HStack>
      </div>

      {error && (
        <Banner color="danger">
          IGAR Backend unreachable or error ({error}). Start `igar-backend` on {backendUrl}.
        </Banner>
      )}
      {notice && <Banner color="success">{notice}</Banner>}

      {/* Telemetry Summary Strip */}
      {telemetry && (
        <div className="grid grid-cols-2 md:grid-cols-6 gap-2.5">
          {[
            { label: "Samples", value: String(telemetry.count) },
            { label: "p50 / p95", value: `${telemetry.p50_ms} / ${telemetry.p95_ms} ms` },
            { label: "p99 Latency", value: `${telemetry.p99_ms} ms` },
            { label: "4xx Rate", value: `${(telemetry.error_4xx_rate * 100).toFixed(1)}%` },
            { label: "5xx / Timeout", value: `${(telemetry.error_5xx_rate * 100).toFixed(1)}% / ${(telemetry.timeout_rate * 100).toFixed(1)}%` },
            { label: "Schema Drift", value: String(telemetry.schema_drift_count) },
          ].map((card) => (
            <div
              key={card.label}
              className="rounded-md border border-border-subtle bg-surface-highlight/40 p-2.5"
            >
              <div className="text-[11px] text-text-subtle">{card.label}</div>
              <div className="text-sm font-semibold mt-0.5">{card.value}</div>
            </div>
          ))}
        </div>
      )}

      {/* Topology + Incidents Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        {/* Interactive Service Dependency Graph */}
        <div className="rounded-md border border-border-subtle p-3 space-y-2">
          <div className="flex items-center justify-between">
            <HStack space={1}>
              <Network className="w-4 h-4 text-primary" />
              <h2 className="text-sm font-semibold">Service Dependency Graph</h2>
            </HStack>
            {selectedNode && (
              <Button size="xs" variant="border" onClick={() => setSelectedNode(null)}>
                Clear Filter ({selectedNode})
              </Button>
            )}
          </div>
          <svg viewBox="0 0 540 250" className="w-full h-56 rounded bg-surface-highlight/30 border border-border-subtle">
            {edges.map((e, i) => {
              const p1 = NODE_POSITIONS[e.source] ?? { x: 80, y: 80 };
              const p2 = NODE_POSITIONS[e.target] ?? { x: 200, y: 160 };
              return (
                <g key={`${e.source}-${e.target}-${i}`}>
                  <line
                    x1={p1.x}
                    y1={p1.y}
                    x2={p2.x}
                    y2={p2.y}
                    stroke="currentColor"
                    strokeOpacity={0.28}
                    strokeWidth={1.5}
                  />
                </g>
              );
            })}
            {nodes.map((n) => {
              const pos = NODE_POSITIONS[n.id] ?? { x: 120, y: 120 };
              const degraded = n.status !== "HEALTHY";
              const isSelected = selectedNode === n.id;
              return (
                <g
                  key={n.id}
                  onClick={() => setSelectedNode(isSelected ? null : n.id)}
                  className="cursor-pointer"
                >
                  <rect
                    x={pos.x - 56}
                    y={pos.y - 20}
                    width={112}
                    height={40}
                    rx={8}
                    fill={degraded ? "rgba(239,68,68,0.16)" : "rgba(34,197,94,0.12)"}
                    stroke={isSelected ? "#3b82f6" : degraded ? "#ef4444" : "#22c55e"}
                    strokeWidth={isSelected ? 2.5 : 1.5}
                  />
                  <text
                    x={pos.x}
                    y={pos.y - 2}
                    textAnchor="middle"
                    fontSize="11"
                    fontWeight="600"
                    fill="currentColor"
                  >
                    {n.id}
                  </text>
                  <text
                    x={pos.x}
                    y={pos.y + 12}
                    textAnchor="middle"
                    fontSize="9"
                    fill="currentColor"
                    opacity={0.7}
                  >
                    {n.kind} • {n.status}
                  </text>
                </g>
              );
            })}
          </svg>
        </div>

        {/* Incident Investigation & Adaptive Diagnosis */}
        <div className="rounded-md border border-border-subtle p-3 space-y-3">
          <div className="flex items-center justify-between gap-2">
            <HStack space={1}>
              <Brain className="w-4 h-4 text-primary" />
              <h2 className="text-sm font-semibold">Incident Investigation & Adaptive Selector</h2>
            </HStack>
            <select
              value={selectedIncidentId ?? ""}
              onChange={(e) => setSelectedIncidentId(e.target.value || null)}
              className="bg-surface-highlight border border-border-subtle rounded px-2 py-1 text-xs max-w-56"
            >
              {(overview?.incidents ?? []).map((inc) => (
                <option key={inc.id} value={inc.id}>
                  {inc.id} ({inc.status}) — {inc.top_hypothesis_cause}
                </option>
              ))}
            </select>
          </div>

          {incidentDetail ? (
            <div className="space-y-3">
              <div className="flex flex-wrap items-center gap-2">
                <select
                  value={strategy}
                  onChange={(e) => setStrategy(e.target.value)}
                  className="bg-surface-highlight border border-border-subtle rounded px-2 py-1 text-xs"
                >
                  {STRATEGIES.map((s) => (
                    <option key={s} value={s}>
                      {s}
                    </option>
                  ))}
                </select>
                <label className="text-xs text-text-subtle flex items-center gap-1">
                  λ Risk:
                  <input
                    type="number"
                    step="0.5"
                    min="0"
                    value={lambdaPenalty}
                    onChange={(e) => setLambdaPenalty(Number(e.target.value))}
                    className="bg-surface-highlight border border-border-subtle rounded px-1.5 py-0.5 w-14 text-xs"
                  />
                </label>
                <Button
                  size="xs"
                  color="primary"
                  disabled={busy != null}
                  onClick={() =>
                    runAction("diagnose", async () => {
                      await igarApi.diagnose(
                        backendUrl,
                        incidentDetail.incident.id,
                        strategy,
                        lambdaPenalty,
                      );
                      setNotice(`Completed ${strategy} diagnostic run.`);
                    })
                  }
                >
                  <Play className="w-3 h-3 mr-1" />
                  Run Diagnosis
                </Button>
                <Button
                  size="xs"
                  variant="border"
                  disabled={busy != null}
                  onClick={() =>
                    runAction("verify", async () => {
                      const res = await igarApi.verifyRecovery(
                        backendUrl,
                        incidentDetail.incident.id,
                      );
                      setNotice(`Recovery verdict: ${res.status}`);
                    })
                  }
                >
                  <CheckCircle2 className="w-3 h-3 mr-1" />
                  Verify Recovery
                </Button>
              </div>

              {/* Grounded Hypotheses */}
              <div className="space-y-1.5">
                <div className="text-xs font-medium text-text-subtle">
                  Root-Cause Hypotheses ({incidentDetail.incident.status})
                </div>
                {incidentDetail.hypotheses.map((h) => (
                  <div
                    key={h.cause_id}
                    className="rounded border border-border-subtle bg-surface-highlight/30 p-2 text-xs"
                  >
                    <div className="flex justify-between font-semibold">
                      <span>
                        {h.cause_name} ({h.component})
                      </span>
                      <span>{(h.posterior_probability * 100).toFixed(1)}%</span>
                    </div>
                    <div className="text-[11px] text-text-subtle mt-1">
                      {h.supporting_evidence.join(" • ")}
                    </div>
                    <div className="text-[11px] text-primary mt-0.5">{h.recommended_action}</div>
                  </div>
                ))}
              </div>

              {/* Pure-CPU Self-Learning Confirmation */}
              <div className="flex flex-wrap items-center gap-2 pt-1 border-t border-border-subtle">
                <select
                  value={confirmCause}
                  onChange={(e) => setConfirmCause(e.target.value)}
                  className="bg-surface-highlight border border-border-subtle rounded px-2 py-1 text-xs"
                >
                  {(overview?.causes ?? []).map((c) => (
                    <option key={c.id} value={c.id}>
                      {c.id}
                    </option>
                  ))}
                </select>
                <Button
                  size="xs"
                  variant="border"
                  disabled={busy != null || !confirmCause}
                  onClick={() =>
                    runAction("learn", async () => {
                      await igarApi.learn(backendUrl, incidentDetail.incident.id, confirmCause);
                      setNotice(`Self-learned from ${incidentDetail.incident.id} (${confirmCause}).`);
                    })
                  }
                >
                  Confirm & Train Offline Learner
                </Button>
              </div>
            </div>
          ) : (
            <p className="text-xs text-text-subtle">
              No active incident selected. Inject a fault in Target Lab and click Probe Target + Detect Incident.
            </p>
          )}
        </div>
      </div>

      {/* Diagnostic Run Steps */}
      {incidentDetail && incidentDetail.diagnostic_runs.length > 0 && (
        <div className="rounded-md border border-border-subtle p-3 space-y-2">
          <h2 className="text-sm font-semibold">
            Latest Adaptive Selection Trace ({incidentDetail.diagnostic_runs[0]!.strategy_name} •{" "}
            {incidentDetail.diagnostic_runs[0]!.tests_executed} tests •{" "}
            {incidentDetail.diagnostic_runs[0]!.total_cost_seconds}s • Risk{" "}
            {incidentDetail.diagnostic_runs[0]!.total_risk_incurred})
          </h2>
          <table className="w-full text-xs">
            <thead className="text-text-subtle border-b border-border-subtle">
              <tr>
                <th className="py-1">#</th>
                <th className="py-1">Test</th>
                <th className="py-1">IG (bits)</th>
                <th className="py-1">Score</th>
                <th className="py-1">Risk</th>
                <th className="py-1">Outcome</th>
                <th className="py-1">Top Cause After</th>
              </tr>
            </thead>
            <tbody>
              {incidentDetail.diagnostic_runs[0]!.steps.map((s) => (
                <tr key={s.step} className="border-b border-border-subtle/50">
                  <td className="py-1">{s.step}</td>
                  <td className="py-1 font-medium">{s.test_name}</td>
                  <td className="py-1">{s.expected_ig_bits.toFixed(3)}</td>
                  <td className="py-1 font-semibold">{s.score.toFixed(3)}</td>
                  <td className="py-1">
                    <RiskBadge risk={s.risk} />
                  </td>
                  <td className="py-1">{s.outcome}</td>
                  <td className="py-1">
                    {s.top_cause_after} ({(s.top_probability_after * 100).toFixed(1)}%)
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {/* Shared Test Catalog with Risk/Cost Labels */}
      <div className="rounded-md border border-border-subtle p-3 space-y-2">
        <h2 className="text-sm font-semibold">Shared Diagnostic Test Catalog (Cost & Risk Labels)</h2>
        <table className="w-full text-xs">
          <thead className="text-text-subtle border-b border-border-subtle">
            <tr>
              <th className="py-1">Method</th>
              <th className="py-1">Path</th>
              <th className="py-1">Component</th>
              <th className="py-1">Cost (s)</th>
              <th className="py-1">Side-Effect Risk</th>
            </tr>
          </thead>
          <tbody>
            {visibleTests.map((t) => (
              <tr key={t.id} className="border-b border-border-subtle/50">
                <td className="py-1 font-mono font-semibold">{t.method}</td>
                <td className="py-1 font-mono">{t.path}</td>
                <td className="py-1">{t.target_component}</td>
                <td className="py-1">{t.cost_seconds}s</td>
                <td className="py-1">
                  <select
                    value={t.risk}
                    onChange={(e) =>
                      void runAction("label", async () => {
                        await igarApi.updateTestLabels(backendUrl, t.id, {
                          risk: Number(e.target.value),
                        });
                      })
                    }
                    className="bg-surface-highlight border border-border-subtle rounded px-1.5 py-0.5 text-xs"
                  >
                    <option value={0}>0: Safe Read Probe</option>
                    <option value={1}>1: Heavy / Cache-Perturbing</option>
                    <option value={2}>2: State-Mutating</option>
                  </select>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {/* 4-Strategy Benchmark Results */}
      {overview?.latest_benchmark && (
        <div className="rounded-md border border-border-subtle p-3 space-y-2">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-semibold">
              4-Strategy Benchmark Comparison (Train: {overview.latest_benchmark.train_episodes} / Test:{" "}
              {overview.latest_benchmark.test_episodes})
            </h2>
            <PillButton color={overview.latest_benchmark.zero_data_leakage ? "success" : "danger"}>
              Zero Data Leakage: {String(overview.latest_benchmark.zero_data_leakage)}
            </PillButton>
          </div>
          <table className="w-full text-xs">
            <thead className="text-text-subtle border-b border-border-subtle">
              <tr>
                <th className="py-1">Strategy</th>
                <th className="py-1">Top-1 Accuracy</th>
                <th className="py-1">Avg Tests</th>
                <th className="py-1">Avg Cost (s)</th>
                <th className="py-1">Total Risk</th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(overview.latest_benchmark.strategies).map(([name, m]) => (
                <tr key={name} className="border-b border-border-subtle/50">
                  <td className="py-1 font-semibold">{name}</td>
                  <td className="py-1">{(m.top1_accuracy * 100).toFixed(1)}%</td>
                  <td className="py-1">{m.avg_tests_executed}</td>
                  <td className="py-1">{m.avg_cost_seconds}s</td>
                  <td className="py-1">{m.total_risk_incurred}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
