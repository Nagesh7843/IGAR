# Credits, Attribution & Licenses

## 1. Custom Code Written for IGAR
- `igar-ranker-core/` — Bayesian Expected Information Gain Adaptive Ranker, 4-strategy evaluation harness, pure-CPU incremental `LikelihoodLearner` & `OnlineTelemetryClassifier`, deterministic `EvidenceInvestigator`, and `verify_recovery`.
- `igar-backend/` — FastAPI reliability engine, SQLAlchemy schema, telemetry collector, topology BFS distances, incident workflow, and benchmark API.
- `target-lab/` — 5-method OpenAPI `3.x` target Commerce API, mock partner API, `/_faults` fault injector, and multi-seed noisy/combined/unseen-fault benchmark harness.
- `igar-ui-overlay/` — Custom React Reliability Center UI (`IgarReliabilityCenter.tsx`, `igarClient.ts`, `igarAtoms.ts`) and header/workspace switcher edits applied to Yaak.

> **Diagnosis Method Note:** The currently integrated diagnosis engine uses **Bayesian posterior updates + online `SGDClassifier` (pure-CPU statistical ML)** and deterministic evidence templates. It does **not** run an LLM.

---

## 2. Integrated Open-Source Software
- **Yaak (`mountain-loop/yaak`)** — **MIT License** ([vendor/yaak/LICENSE](vendor/yaak/LICENSE), Copyright (c) 2024 Yaak).
  - Used as the desktop/React API Client UI shell (`apps/yaak-client`), extended via `igar-ui-overlay/`.
  - Note: Official prebuilt commercial binaries distributed by Yaak carry a separate commercial license; source builds here use the MIT-licensed repository.

---

## 3. Downloaded Reference Repositories (Not Integrated into Runtime)
The following repositories exist in `vendor/` for reference/exploration only and are **not** executed or bundled into the running IGAR system:
- **Bruno (`usebruno/bruno`)** — **MIT License** ([vendor/bruno/license.md](vendor/bruno/license.md))
- **Keep (`keephq/keep`)** — **MIT License** outside `ee/` ([vendor/keep/LICENSE](vendor/keep/LICENSE))
- **HolmesGPT (`robusta-dev/holmesgpt`)** — **Apache License 2.0** ([vendor/holmesgpt/LICENSE](vendor/holmesgpt/LICENSE))
- **PyRCA (`salesforce/PyRCA`)** — **BSD 3-Clause License** ([vendor/PyRCA/LICENSE](vendor/PyRCA/LICENSE))
