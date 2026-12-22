# IGAR — Incident-Guided Adaptive API Reliability Engine (Finalized Plan)

## 1. Vision, Goal & Research Objective
- **Vision**: Combine the API development experience of Postman with the monitoring and reliability-management experience of Azure, while introducing an intelligent incident investigation and adaptive diagnostic testing engine — delivered as a **unified PC Desktop Application backed by Dockerized reliability services**.
- **Primary Goal**: Automatically detect API failures, investigate probable root causes using operational evidence, intelligently select diagnostic tests, and verify recovery.
- **Core Research Question**:
  > *How can incident evidence guide the intelligent selection of diagnostic API tests to improve root-cause identification while reducing unnecessary test execution, diagnostic time, and execution risk?*
- **Proposed Contribution**: **Evidence-Aware Adaptive Test Selection Framework**, experimentally evaluated against **Fixed**, **Random**, and **Rule-Based** baselines against ground truth.
- **Execution Principle**: *Build the product. Prove the research.* Success is measured by whether IGAR can detect a real simulated failure, investigate it using evidence, select useful tests intelligently, and verify recovery.

### Engineering & Research Targets
- **API methods supported**: 5 (`GET`, `POST`, `PUT`, `PATCH`, `DELETE`)
- **API import**: OpenAPI `3.x`
- **Fault scenarios**: At least 6 deterministic scenarios with known ground truth
- **Diagnostic test strategies**: At least 4 (`Fixed`, `Random`, `Rule-Based`, `Evidence-Aware Adaptive`)
- **Root-cause evaluation**: Measured against ground truth (strict train/test split, no data leakage)
- **End-to-end incident workflow**: Fully functional (detect -> investigate -> adaptively test -> verify recovery)
- **Research experiments**: Reproducible
- **Deployment**: PC Desktop App + Docker Compose backend/lab

---

## 2. Final Component Ownership Map (Copy vs. Build)

| Part | Source | Role in IGAR |
| :--- | :--- | :--- |
| **Environment 1: API Development Workspace** | Fork/adapt **Bruno** (`https://github.com/usebruno/bruno`, Electron + React, MIT) | Desktop UI shell, OpenAPI `3.x` import, 5 HTTP methods, collections, environment variables, assertion runner, manual test `risk` & `cost` labels |
| **Environment 2: API Reliability Center** | Adapt chosen GitHub SRE repo (exact URLs TBD) + custom React views inside PC app | Telemetry collector, anomaly detector, service dependency graph, evidence-grounded AI investigation panel, recovery verifier, reliability reports |
| **Part C: Adaptive Ranker Engine** | **Built from scratch by us** (pure Python math core first; no LLM/DB/UI) | Starting priors from evidence + dependency distance, Bayesian posterior updates, exact Shannon Entropy / Expected Information Gain, cost- and risk-aware scoring |
| **Part D: Fault-Injection Lab & Benchmark Harness** | **Built from scratch by us** (Dockerized microservices + evaluation runner) | 6+ reproducible fault scenarios, OpenAPI-documented target APIs, strict train/test benchmark comparing all 4 strategies against ground truth |

---

## 3. System Architecture (PC Desktop App + Docker Backend)

1. **IGAR PC App (Electron + React Desktop Window)**
   - **Workspace 1 — API Development Workspace** (Bruno-based):
     - Manage collections, import OpenAPI `3.x`, execute HTTP requests, write/run assertions, and manually tag tests with **side-effect risk** (`0` = safe read probe, `1` = heavy/cache-perturbing, `2` = state-mutating) and target endpoint/dependency.
   - **Workspace 2 — API Reliability Center** (Azure-inspired):
     - Live API health & anomaly alerts (p50, p95, p99, `4xx`/`5xx`, timeouts, contract drift).
     - Interactive **Service Dependency Graph** (`Endpoints -> Internal Services -> Databases / Caches / External APIs`).
     - Incident Evidence Bundle viewer & grounded AI Root-Cause Hypotheses panel.
     - **Adaptive Test Selector** showing rankings, explanations, and Fixed / Random / Rule-Based / Adaptive comparisons.
     - Recovery verification workflow (`VERIFIED_RECOVERED` after targeted checks + post-fix telemetry window) and benchmark/reliability report exports.

2. **Dockerized IGAR Reliability Engine & Lab (`docker compose`)**
   - **IGAR Core Backend** (Python/FastAPI):
     - Collects live request/probe telemetry, opens structured Incidents with Evidence Bundles, runs the Adaptive Test Selection Engine, commands Workspace 1's test runner, and runs automated benchmarks across all 4 strategies.
   - **PostgreSQL**:
     - Workspace: `projects`, `collections`, `api_requests`, `environments`, `openapi_specs`, `test_cases`
     - Topology: `service_nodes`, `dependency_edges`
     - Monitoring & Incidents: `telemetry_samples`, `incidents`, `incident_evidence`, `investigation_hypotheses`
     - Adaptive Testing & Research: `diagnostic_test_stats`, `diagnostic_runs`, `selected_test_executions`, `experiment_benchmarks`
   - **6-Fault Sandbox Service (`target-lab`)**: Dockerized target APIs with deterministic, toggleable faults.

> **Integration Rule**: Environment 1 and Environment 2 must share one catalog and execution bridge—OpenAPI endpoints and test cases in Workspace 1 form the exact diagnostic test pool used by Workspace 2, and all manual and diagnostic executions log telemetry into the same database.

---

## 4. Part C — Exact Mathematical Formulation (Adaptive Ranker)

1. **Starting Cause Priors $P_0(c)$**:
   - Derived from **Incident Evidence** + **Dependency Graph Proximity** (directly failing / closer nodes receive higher starting probability; distant healthy nodes receive lower probability).
2. **Test Outcome Likelihoods $P(r \mid c)$**:
   - Estimated from **historical verified training incidents** (with Laplace smoothing so unseen combinations are non-zero): probability that test $T$ returns outcome $r$ (e.g., `PASS`, `FAIL`, `TIMEOUT`) given root cause $c$ is active.
3. **Expected Information Gain $IG(T)$**:
   - Current Shannon entropy over root causes $c \in C$:
     $$H(C) = -\sum_{c \in C} P(c)\log_2 P(c)$$
   - Marginal outcome probability:
     $$P(r) = \sum_{c \in C} P(c)\,P(r \mid c)$$
   - Bayesian posterior update after observing outcome $r$:
     $$P(c \mid r) = \frac{P(c)\,P(r \mid c)}{P(r)}$$
   - Expected remaining entropy after running $T$:
     $$H(C \mid T) = \sum_{r} P(r)\,H(C \mid T = r)$$
   - Expected Information Gain:
     $$IG(T) = H(C) - H(C \mid T)$$
4. **Adaptive Selection Score**:
   $$\text{Score}(T) = \frac{IG(T)}{\text{Cost}(T) + \lambda \cdot \text{Risk}(T)}$$
   - $\text{Cost}(T)$: measured execution time in seconds ($> 0$).
   - $\text{Risk}(T)$: **explicit manually-labeled side-effect risk** on each test (never inferred solely from HTTP method).
   - $\lambda$: tunable risk-aversion penalty parameter.

### Reference Hand Calculation (Unit-Test Benchmark)
For priors $P(\text{DB}) = 0.50$, $P(\text{Cache}) = 0.30$, $P(\text{External API}) = 0.20$ with noiseless read-only tests ($\text{Risk} = 0$):
- Initial uncertainty: $H(C) \approx 1.4855\text{ bits}$
- **Check database** ($\text{Cost} = 2.0\text{ s}$): $IG = 1.00\text{ bit}$, $\text{Score} = 1.00 / 2.0 = \mathbf{0.50\text{ bits/s}}$
- **Check external API** ($\text{Cost} = 0.5\text{ s}$): $IG \approx 0.72\text{ bit}$, $\text{Score} = 0.72 / 0.5 = \mathbf{1.44\text{ bits/s}}$
- **Sequential Update**: `Check external API` runs first; if it `PASS`es, Bayes' rule updates posteriors to $(\text{DB}: 62.5\%,\; \text{Cache}: 37.5\%,\; \text{API}: 0\%)$ and remaining tests are re-scored.

### Experimental Fairness Rules
- **Equal-Budget / Same Stopping Criterion**: All 4 strategies (`Fixed`, `Random`, `Rule-Based`, `Evidence-Aware Adaptive`) are evaluated under the same stopping condition (e.g., $P(c^*) \ge 0.90$ or equal max cost/risk budget).
- **Zero Data Leakage**: Split episodes strictly into **training incidents** (used to estimate $P(r \mid c)$) and **held-out test incidents** (used solely for evaluation).

---

## 5. Part D — Controlled Fault-Injection Benchmark Lab

Standalone Docker Compose stack (`target-lab`) with an **OpenAPI `3.x` spec** (importable into Workspace 1):
- **4 Target Components**:
  1. **Gateway / Core API Service** (`GET`, `POST`, `PUT`, `PATCH`, `DELETE`)
  2. **PostgreSQL Database**
  3. **Redis / Cache Service**
  4. **Mock External Partner API**
- **Fault Injector Control Endpoint (`/_faults`)**:
  - Used **only** by the benchmark harness to toggle faults and reset clean state.
  - **Strict Blindness Rule**: IGAR's detector, AI investigator, and Adaptive Ranker must **never** read `/_faults`.

### Minimum 6 Deterministic Fault Scenarios (with Ground Truth)
1. `DB_POOL_EXHAUSTION`: DB-backed endpoints stall (`2–5s`) or return `503`; `/health/db` fails while cache/external probes pass.
2. `AUTH_TOKEN_REGRESSION`: Protected endpoints return `401`/`403` for valid tokens; `/health` and public `GET` routes pass.
3. `EXTERNAL_API_TIMEOUT`: Dependent workflows return `502`/`504`; external dependency probe fails while DB and cache remain healthy.
4. `OPENAPI_SCHEMA_DRIFT`: Endpoint returns `200` with missing/renamed JSON fields; caught only by OpenAPI/JSON schema assertions.
5. `CACHE_OUTAGE_RATE_LIMIT`: Cache lookup fails or triggers `429`; read latency rises and `/health/cache` fails while `/health/db` passes.
6. `WRITE_PATH_VALIDATION_BUG`: `GET` endpoints succeed while `POST`/`PUT`/`PATCH` write paths return `500` (tests whether the ranker avoids high-risk mutating tests until cheap read-only checks point to writes).

### Metrics Recorded & Exported
- Top-1 Root-Cause Accuracy
- Tests Executed
- Diagnostic Time (Cost)
- Total Side-Effect Risk Incurred
- Recovery Verification Result

---

## 6. Recommended Build Order & Open Decisions

### Build Sequence
1. **Step 1 (Phase 0 — `igar-ranker-core`)**: Build & test the standalone pure-Python Ranker (3 causes, 4 tests, zero LLM/DB/UI), compare all 4 strategies side by side, and assert the `1.00 bit` / `0.72 bit` / `1.44` / `0.50` hand calculations and zero train/test leakage.
2. **Step 2 (Part D — `target-lab`)**: Build the 6-Fault Docker Target Lab + benchmark harness and lock down baseline vs. adaptive experimental numbers.
3. **Step 3 (PC App + Integration)**: Set up the Bruno-based Electron + React PC shell wired to the Dockerized Telemetry, Dependency Graph, Grounded AI Investigator, Adaptive Ranker, and Recovery Verification backend.

### Open Decisions to Confirm Before Coding
1. **Environment 1 base**: Fork full Bruno (`usebruno/bruno`) or extract only its UI/collection/OpenAPI runner model into a cleaner Electron + React shell.
2. **Environment 2 repo**: Exact `github.com/<owner>/<repo>` URL(s) to inspect and adapt for telemetry/incident/AI investigation.
3. **Target PC OS & packaging**: Windows (`.exe`/NSIS) or cross-platform (Windows + macOS + Linux).
4. **Proposal text alignment**: Update *"unified web application"* to *"unified PC desktop application backed by Dockerized reliability services"* if exact wording alignment is required.
