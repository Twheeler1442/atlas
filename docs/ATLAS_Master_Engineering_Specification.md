# ATLAS
## AUTONOMOUS MACHINE LEARNING ENGINEERING SYSTEM

**Master development specification — Version 2.0**  
**Product category:** Agentic AI, automated experimentation, applied machine learning, MLOps, and research engineering  
**Design philosophy:** Scientific control. Transparent automation. Measurable intelligence.  
**Implementation posture:** Local-first, modular, independently reproducible, and built in progressively complete releases.

> ATLAS transforms a raw dataset and an analytical objective into a defensible machine learning project. It investigates the data, challenges assumptions, designs experiments, conducts computation, compares models, documents evidence, packages an approved model, and monitors its performance—while keeping the engineer in control of budgets and consequential actions.

This document is a proposed development blueprint for an original application. It is not a claim that the described software, benchmarks, metrics, or integrations have already been implemented. Illustrative values, schemas, and commands are examples to implement and validate. All live product statistics must come from measured execution. The specification can be supplied directly to a coding agent as the governing implementation brief.

---

## BUILDER'S DIRECTIVE

Create ATLAS as a complete computational engineering platform, not a chatbot theme, a superficial AutoML dashboard, or a collection of disconnected visualizations. The language-model layer interprets goals and proposes actions. Deterministic software and appropriately seeded machine learning programs carry out statistical analysis, feature processing, training, evaluation, registry operations, and monitoring. An independent policy boundary validates every consequential action. Every event, plot, metric, warning, recommendation, model, and explanation has a traceable source. When the software cannot support a claim, it must state that uncertainty rather than manufacture an impressive answer.

Build a working vertical slice before adding ambitious infrastructure. The criteria for completion are functionality, statistical validity, reproducibility, observability, security, and usability—not merely the presence of screens. The visual command center is a signature feature, but every visual representation must be connected to a real system entity, event, or measured artifact.

## CONTENTS

1. Product vision and identity
2. Product capabilities and autonomy modes
3. Complete visual and interaction design
4. End-to-end user experience
5. System architecture and service boundaries
6. Agent architecture and governance
7. Data engineering and dataset intelligence
8. Problem contracts and validation methodology
9. Feature engineering and experiment design
10. Model training and optimization engine
11. Evaluation, decision science, and model selection
12. Explainability and model risk analysis
13. Model lifecycle, deployment, and monitoring
14. Evidence, artifacts, memory, and reports
15. Database, events, and API contracts
16. Providers, privacy, execution, and security
17. Installation, repository, and development roadmap
18. Test strategy, benchmarks, and release gates
19. Flagship demonstration and portfolio package
20. Expansion roadmap and final acceptance checklist

---

# 1. PRODUCT VISION AND IDENTITY

## 1.1 What ATLAS should become

ATLAS is the digital equivalent of a multidisciplinary machine learning engineering team operating around a powerful computational laboratory. A user can approach the system with an incomplete analytical idea, such as “predict which subscribers will churn,” “forecast demand over the next month,” or “identify when a piece of equipment is likely to fail.” The system helps define the target, real-world decision, prediction timing, available evidence, validation constraints, and output requirements before it begins training models.

Once a mission is approved, ATLAS can process the data, perform a structured investigation, define a baseline, build feature pipelines, schedule reproducible experiments, compare candidate models, critique flawed results, and recommend a defensible outcome. It delivers artifacts another engineer can inspect and reproduce. When explicitly approved, it can deploy the selected artifact to a controlled prediction service and evaluate its behavior using new observations.

The user experiences an intelligent workspace where the AI is continuously aware of the project’s current state, but it is not allowed to hide the difference between a proposed action, a measured observation, an inference, an assumption, and an approved decision.

## 1.2 The practical engineering philosophy

The product is organized around four principles:

| Principle | Consequence for implementation |
|---|---|
| Evidence over assertion | Exact quantitative claims originate in structured results, not generated prose. Each claim links to an artifact or computation. |
| Autonomy with a boundary | Agents may propose and execute authorized work within a fixed mission contract. They cannot expand permissions, budgets, or deployment authority on their own. |
| Scientific rigor over leaderboard theater | Baselines, suitable splits, leakage prevention, uncertainty, and sample limitations are first-class requirements. A seductive metric calculated incorrectly is rejected. |
| Reproducibility before scale | Data versions, environment fingerprint, transformation scope, configuration, split, seeds, and metrics are retained. Scale is added only after meaningful correctness is established. |

ATLAS should be useful even without an external LLM provider. Deterministic templates can define straightforward objectives, plan standard experiments, and generate evidence reports. Optional LLM reasoning improves flexibility, explanation, and investigative planning without becoming a prerequisite for mathematical correctness.

## 1.3 What makes ATLAS different

| Typical analytical tool | ATLAS distinction |
|---|---|
| Requires the user to specify all technical details | Helps clarify an ambiguous objective and builds a versioned problem contract |
| Produces charts or fits a model | Executes a connected dataset-to-deployment lifecycle |
| Optimizes a single score | Considers predictive performance, confidence, cost, latency, interpretability, and decision constraints |
| Treats validation as a configuration choice | Explicitly audits the prediction timestamp, sample independence, label horizon, transformations, and data leakage |
| Presents only successful trials | Records failures, dismissed hypotheses, rejected plans, budget exhaustion, and recovery behavior |
| Uses a generic conversational assistant | Context-aware agents work through narrowly scoped, validated tools and inspectable evidence |
| Exports a model file | Produces model cards, fitted preprocessing, code/configuration, signatures, lineage, evaluation, and deployment readiness information |

The intended flagship demonstration is a project that survives a deliberate analytical trap. ATLAS should detect the suspicious condition, explain why it matters, revise the plan, run a valid comparison, preserve a prior baseline, and refuse to call a model successful when the evidence does not support it.

## 1.4 Target users and profiles

- **Analyst:** wants guided setup, understandable metrics, quality findings, and report generation.
- **Data scientist:** wants control of validation, feature engineering, model selection, thresholds, uncertainty, and comparison.
- **ML engineer:** wants reproducible execution, queues, artifacts, deployment signatures, monitoring, rollback, and resource budgets.
- **Research engineer:** wants hypothesis testing, experiment branching, repeatable benchmarks, failure injection, sensitivity analysis, and reproducible evidence.
- **Portfolio reviewer:** wants an immediately understandable live demonstration that opens into real architecture and source-level implementation details.

The initial release is a personal workstation for one engineer. Design for eventual multi-user access without incurring a full enterprise infrastructure burden at the start. Do not include physical-device control or automatic real-world decisions. The first release should use synthetic or legitimately reusable datasets rather than confidential employer or customer records.

## 1.5 Scope boundaries

ATLAS does not train a frontier foundation model from scratch. It does not automatically discover causal effects from observational data. It does not grant itself shell, filesystem, cloud, network, or production access. It does not guarantee an optimal prediction model, universal fairness, or universally secure isolation. It does not repeatedly inspect the locked test set to obtain a favorable result. It does not claim that simulated data represents real-world commercial results. These boundaries are product requirements, not limitations to conceal.

# 2. PRODUCT CAPABILITIES AND AUTONOMY MODES

## 2.1 Capability matrix

| Capability | First public release | Later research-grade expansion |
|---|---|---|
| Data ingestion | CSV, Parquet, synthetic demo generator | Excel, approved SQL sources, streaming and versioned connectors |
| Problem definition | Guided binary classification contract | Multiclass, regression, forecasting, survival, anomaly detection, segmentation |
| Profiling | Schema, quality, distributions, sampling, duplicate and leakage checks | Larger-scale scans, schema contracts, temporal feature audits, automated data tests |
| Experiments | Baseline, logistic regression, random forest, bounded tuning | Boosted trees, neural models, ensembles, multi-objective search and research workflows |
| Validation | Random/group/temporal approaches as supported and appropriate, locked holdout | Nested cross-validation, time-aware backtests, advanced censoring and uncertainty protocols |
| Agents | Typed planning, profiling, leakage audit, experiment design, critique, report | Additional specialist roles, independent recommendations, reusable hypotheses and provider routing |
| Deployment | Local schema-validated inference and batch replay | Remote approval-gated deployment, canary/shadow release, multi-tenant model infrastructure |
| Monitoring | Schema, distribution drift and delayed labels | Scheduled windows, alerts, retraining experiments and richer service observability |
| Interface | Original event-driven research command center, 2D workflow, comparison dashboards | Optional immersive 3D computational graph and historical timeline replay |

## 2.2 Interaction modes

The user chooses how much autonomy ATLAS receives for each mission. The chosen mode is visible beside the project name and in every approval dialog.

| Mode | Permissions and experience |
|---|---|
| **Observer** | Read approved artifacts, explain findings, draft plans, and suggest experiments. No job execution or model changes. |
| **Copilot** | Guide the engineer stage by stage. The user approves material decisions and individual experiment plans before execution. |
| **Mission** | Execute a fully approved DAG within declared compute, time, provider, action, and data boundaries. Pause when ambiguity or a gate occurs. |
| **Research Sandbox** | Explore experimental features and candidate adapters in isolated fixtures with explicitly scoped developer authorization. Not a route around security or data policy. |

Changing autonomy mode is an explicit user action. Moving from Observer to Mission is not interpreted merely from conversational enthusiasm. The coordinator checks privileges for each proposed tool action. Jobs already running may be paused or canceled according to their execution semantics, and the UI must clearly explain whether a change affects only future tasks.

## 2.3 A single source of truth

ATLAS maintains a durable run ledger and artifact registry. The frontend does not decide that an experiment succeeded based on elapsed time or animation. The LLM does not decide that a model passed a test based on its written explanation. Backend state transitions occur only after validated events and outcomes. If the user reloads the application, the current state is restored from persisted evidence. The interface must be honest when disconnected, stale, partially complete, or waiting for approval.

## 2.4 Mission commands

Example natural-language commands:

- “Investigate this dataset before training anything.”
- “Predict subscription churn over the next 30 days; intervention cost matters.”
- “Compare the fixed logistic baseline with tree models on exactly the same split.”
- “Explain why this feature was flagged as possibly leaking target information.”
- “Run three additional bounded trials for the two strongest eligible candidates.”
- “Show how the precision/recall trade-off changes if we raise the operating threshold.”
- “Do not send raw records to any external provider.”
- “Evaluate a new challenger using the newest approved training window; do not replace the deployed model.”
- “Generate the model card, reproducibility package, and an executive-level summary.”

Commands become typed proposals. Destructive, external, or deployment actions stay gated. If a request conflicts with the mission contract, the assistant proposes a versioned change and explains why existing artifacts may become invalid.

# 3. COMPLETE VISUAL AND INTERACTION DESIGN

## 3.1 Signature aesthetic: the machine learning mission-control laboratory

Design an original, premium engineering interface. It should feel like a dark computational observatory with an intelligence system that is actively coordinating data, experiments, and models. It must never look like a generic chat window with a handful of statistics attached. Use a scientific aesthetic: a structured grid, dense analytical dashboards, thin borders, high contrast, measured glow, consistent iconography, clear axes, and disciplined hierarchy. Make the most important current task obvious within five seconds of entering any screen.

| Design token | Proposed value | Role |
|---|---|---|
| Background | `#080D16` | Deep graphite/indigo canvas |
| Secondary background | `#0D1522` | Chart and navigation surfaces |
| Card surface | `#111A29` | Inspector and operational cards |
| Borders | `#253248` | Structure without visual clutter |
| Primary text | `#E8F2FF` | Readable foreground |
| Secondary text | `#98ACC3` | Supporting labels |
| Data | `#45D7F5` | Datasets, signals, selection |
| Agent | `#A38CFF` | Cognitive/plan activity |
| Verified | `#43D89B` | Passed gates, registered artifacts |
| Review | `#F7B955` | Uncertain, disputed, waiting |
| Failed | `#F8717C` | Errors, rejected or unsafe state |

Use accessible typography, clear spacing, visible focus indicators, and non-color status labels. Reserve animation for actual activity. Offer reduced-motion mode, customizable chart/tooltips, readable table alternatives, and a 2D fallback for 3D views. Target a desktop research workstation with collapsible panels for smaller windows. Never require an expensive GPU merely to use the standard product.

## 3.2 Application shell

The app is a persistent shell whose center workspace changes according to the selected module.

- **Top command strip:** ATLAS identity; project and mission breadcrumb; autonomy mode; dataset version; compute profile; active jobs; estimated spend; service status; command palette; notifications and settings.
- **Left rail:** Command Center, Data Observatory, Mission Board, Pipeline, Agent Council, Experiment Laboratory, Model Arena, Explainability, Model Vault, Deployment, Monitoring, Evidence, Reports, Settings.
- **Central workstation:** data exploration, graphical workflow, experiment tables, model comparison, monitoring, or scientific reports.
- **Right intelligence inspector:** selected entity metadata, suspected issue, structured decision, supporting evidence, assistant, review/approval actions.
- **Bottom event console:** real-time events, structured logs, source filters, correlation IDs, task output, errors, replay controls.

Preserve active run, selected row/node, chart zoom, filter settings, and open tab as users navigate. Distinguish global project navigation from local screen navigation. Provide keyboard-accessible command palette, hierarchical breadcrumbs, compact/comfortable table modes, and permanent stop/cancel affordances while execution is active. A disconnected event stream displays a stale-state indicator and reconnects from the persisted cursor.

## 3.3 ATLAS Core — the signature living graph

The Core is an interactive topology of the real computational system. A central mission node radiates into dataset, investigation, planning, feature, trial, evaluation, and registry nodes. A graph edge is a typed dependency or an artifact relationship. The interface can expand from a high-level mission into individual tasks, model families, trials, and artifacts.

The optional 3D view presents the same graph using a dark spatial laboratory, luminous objects, moving particles along real event paths, and smooth camera movement. A particle traveling toward the Model Arena corresponds to a completed result becoming available for evaluation. A green node means a gate passed, not merely that a process sent a message. An amber node identifies a documented uncertainty, finding, or pending authorization. Failed jobs remain visible with a red marker and an attached error. A separate WebGL view may be developed after the equivalent 2D graph works reliably.

Interactive behavior:

- Hover displays summary, status, duration, resource use, and evidence count.
- Click opens the inspector with exact ID, configuration, input/output manifests, logs, and applicable approvals.
- Double-click or expand reveals children without losing the overall context.
- Filter by model family, agent, risk level, stage, or status.
- Select an edge to inspect the artifact or prerequisite relationship.
- Branch and compare plan versions or trial cohorts; obsolete artifacts are marked superseded rather than silently erased.
- Replay past events with a timestamp/sequence slider. The replay has its own read-only state and does not mutate the live run.
- Show measured progress where it exists, indeterminate activity where it does not, and clear timeouts/failures.

## 3.4 Command Center screen

The Command Center is the operational dashboard. Its first row contains the current mission, objective, dataset fingerprint, model task, mission mode, and run state. Immediately beneath it, linked KPI cards show row count and version, unresolved data findings, best eligible validation metric, baseline comparison, experiment completion, active workers, budget used, and deployment state. Each card opens the actual supporting data. Use “not measured” or “not applicable” rather than zero for absent metrics.

The center contains Core. A compact roster shows the active roles and task states. The right inspector highlights the most important blocker, choice, or completed milestone. The bottom console shows chronological events with filters. On an idle project, provide a clear New Mission CTA, last saved project state, and example demo launcher. On an active mission, prioritize the next required human action or reason ATLAS is waiting.

## 3.5 Mission Wizard and Mission Board

The guided wizard asks only what is needed at each stage: **dataset → objective → analytical definition → validation → compute → review**. Upload area shows file type, size, parsed schema, preview, ingestion errors, and checksum. A plain-language objective is converted into a draft mission contract; ambiguity choices are presented with concrete explanations. The user confirms target, prediction moment, entity grain, time horizon, permitted features, metric, split, compute, and privacy settings. The final review groups critical blockers, suggestions, assumptions, and resource estimates.

The Mission Board is the persistent detailed editor for the contract. It displays both the business outcome and its technical interpretation. A purpose field explains what the prediction will be used for. A decision cost section optionally accepts hypothetical or user-supplied cost assumptions. A constraints section captures latency, compute, interpretability, sensitive fields, prediction timing, and acceptance rules. Contract changes create versions; a warning lists downstream artifacts that must be regenerated. Expert users can edit precise configuration, but invalid combinations are blocked by the backend.

## 3.6 Data Observatory

Use a full-width investigative workstation with tabs: Overview, Schema, Distributions, Quality, Missingness, Relationships, Leakage Radar, Privacy, Transformations, Lineage.

- Overview includes real row/column counts, data source, fingerprint, inferred grain, target prevalence, parse errors, sample scope and dataset version.
- Schema lists inferred physical and logical types, cardinality, null fraction, uniqueness, min/max, semantic role and constraint warnings. Users confirm semantic types rather than relying entirely on inference.
- Distributions include histograms, quantiles, frequency bars, boxplots, time coverage and appropriate bivariate slices.
- Quality displays duplicate observations, suspected invalid values, inconsistent labels, cross-field constraints and missingness patterns with affected counts and examples under privacy rules.
- Relationships displays correlation, association, and mutual-information summaries where appropriate, with caveats for mixed data types and sampling. Association is not causal evidence.
- Leakage Radar shows actual suspect heuristics, evidence and unresolved semantic questions; the user can exclude, justify or challenge a feature.
- Privacy shows sensitive-column declarations, potential PII flags, local/external policy, redaction status, and authorized summaries.
- Transformations shows proposed versus approved pipeline, preview of transformed data under controlled sampling, fit scope, column origin and versioning.
- Lineage shows data and derived artifacts with immutable manifests.

Use virtualized tables for large data, scanner-friendly column filters, per-column inspection and clearly labeled sample size. Never mistake an impressive “data health” percentage for a universal statistical measure. If a composite health score is displayed, define its component checks and weights.

## 3.7 Experiment Pipeline Architect

This screen is a real DAG editor and executor view. A node has an action type, typed configuration, prerequisites, output artifacts, resource constraints and state. The user can expand stage boundaries, choose an existing template, inspect input/output contract compatibility, edit a draft node, preview the changed plan, and approve the scoped changes. A run can be paused at safe boundaries, canceled, or resumed. Selectively retry a failed node only if upstream manifests and permissions remain valid. Re-executing upstream work invalidates affected descendants rather than suggesting old results are still current.

Templates start with binary classification and add regression/multiclass once each task has a complete validator/evaluator. Separate future time-series and survival templates rather than applying classification defaults. The planned graph and actual execution are visibly distinct. A graph validator rejects unknown task types, cycles, incompatible inputs, missing dependencies, and budgets outside approved limits.

## 3.8 Agent Council / Operations

The Agent Council looks like a team of specialist engineers working around the mission. Each role has an icon, current assignment, status, scope, elapsed time, outputs and evidence. The role inspector includes its typed tool calls, concise rationale, assumptions, findings, proposed actions, approval dependencies, provider and usage. Do not expose fabricated hidden thought processes or market raw model chain-of-thought as internal observations.

Include a Challenge Room in which an investigator or architect proposes an experiment and an independent reviewer identifies competing explanations or methodological risks. Both proposals reference the same evidence. The Statistician uses actual metrics and methodology to assess them. A dispute can be resolved by more authorized evidence, a plan revision, or a human decision—not by an agent simply outvoting another.

## 3.9 Experiment Laboratory

This is a dynamic research lab for execution, not a static results page. Display candidate model families, current trials, queue depth, worker allocations, elapsed time, remaining budget, latest valid score, and historical events. Charts include optimization history by trial/time, per-fold metrics, training-vs-validation gap, model complexity vs performance, runtime, Pareto tradeoffs, and hyperparameter plots. Show confidence/variation correctly and distinguish folds from independent test replicates.

Each trial has a stable ID, model adapter, pipeline version, split ID, seed, hyperparameters, status, fold scores, metrics, duration, peak memory or resource information if measured, environment, and artifact references. Eligibility filters exclude failed, stale, incompatible or invalid trials from the comparison. The user can clone a configuration into a new trial, stop remaining trials, inspect errors, compare cohorts and export the manifest. Pruned trials have their own state and are not counted as completed successes.

## 3.10 Model Arena

The Model Arena is ATLAS's championship-style comparison interface. Eligible candidates stand beside a meaningful baseline, assessed under identical compatible validation conditions. Rather than crowning the highest number regardless of context, the ranking can show a Pareto frontier and policy gates. The winner is the approved choice under a declared objective, not an unconditional best model.

| Comparison lens | Example classification outputs | Example regression outputs |
|---|---|---|
| Core predictive quality | PR-AUC, ROC-AUC, precision/recall, log loss | MAE, RMSE, appropriate R², error quantiles |
| Reliability | Calibration, Brier score, threshold analysis | Residual diagnostics, coverage where justified |
| Error analysis | Confusion matrix, group/time slices, false positives/negatives | Residuals, bias, large-error slices and segments |
| Practical constraints | Inference latency, artifact bytes, runtime, memory | Same metrics with measured conditions |
| Evidential status | Split/version, validation scope, uncertainty, gates | Same provenance and gate information |

Views include leaderboard, side-by-side model cards, metrics details, threshold simulation, feature importance, cost/latency frontier, and reviewer findings. Keep the final held-out result sealed until selection and the associated protocol are locked. Do not encourage tuning on the final test by refreshing a public test-set leaderboard. Make validation/test scope visually distinct.

## 3.11 Explainability Studio

The analysis workstation supports global importance, local prediction inspection, error slices, sensitivity analysis, calibration, threshold decisions, and limitations. Use compatible methods and label assumptions. Permutation importance on the relevant evaluation subset provides a useful first baseline. Optional SHAP or model-native contributions are added when compatible, validated, and bounded by compute. Partial dependence/ICE plots display correlated-feature and non-causal caveats. Provide a “why not?” view comparing model errors rather than asserting causation.

For classification, the user can choose an operating threshold on appropriate validation predictions and inspect TP/FP/TN/FN counts, precision, recall, specificity and cost assumptions. The operating point must be frozen before the final locked evaluation when required. For regression, inspect systematic over/underprediction and error quantiles. Show group/time slices with minimum sample size and uncertainty or explicit limitations. Fairness analysis is optional and permission-scoped; sensitive attributes are not automatically used or inferred.

## 3.12 Model Vault

Every registered candidate has a versioned card containing task contract, dataset and split IDs, pipeline, signature, training experiment, selected hyperparameters, validation and final test scope, limitations, environment, artifact hash, approval stage, and deployment history. State labels include experimental, candidate, approved, staging/local deployed, retired, rejected, and superseded. A model can be compared, archived, exported, inspected, approved, promoted or rolled back according to permissions. A model is not usable merely because a binary exists in storage. Compatibility, provenance, approval and integrity checks precede serving.

## 3.13 Deployment Bay

The deployment workstation lets the user inspect a generated prediction service, submit validated sample requests, run batches, compare versions in shadow replay, and review readiness tests. Display model version, API schema, endpoint state, input restrictions, response type, warm/cold latency conditions, service health, recent errors, and package hash. The local demo can generate a reproducible container configuration and serving bundle. Production or cloud deployment is a distinct future workflow with explicit authorization and environment controls. Rollback is an approved load of a compatible prior model, not arbitrary editing of files.

## 3.14 Monitoring / Mission Control

Display the deployed version, baseline window, current observation window, sample count, schema violations, missingness, feature distribution shifts, prediction distribution, service errors, latency, throughput, and any realized performance once correctly joined ground truth arrives. Use a timeline of incidents, warnings, acknowledgments, decisions and proposed retraining runs. Clicking an alert opens the specific windows, method, threshold, affected variables, uncertainty and operational impact where known. Drift is an indicator for investigation, not automatic proof that a model is broken. ATLAS can propose a challenger run but must not silently promote it.

## 3.15 Evidence Vault, Reports and Ask ATLAS

The evidence browser indexes profiles, split manifests, transformations, plans, findings, decisions, metrics, code/configuration, model manifests, deployment and monitoring records. Each object has a source, version, validity, artifact ID, access policy, and dependency trail. Export a technical report, executive summary, model card, audit package or reproducibility bundle. Reports must state task definition, acceptance constraints, actual results, final/test scope, caveats, and exact artifact references.

Ask ATLAS is a contextual assistant embedded in the workspace. It answers from authorized evidence: “Why was Model 07 rejected?” “Which features shifted?” “What does this calibration problem mean?” It may suggest a bounded proposal, but it cannot silently alter the mission. Clearly distinguish observed metrics, inferred interpretations, user-provided assumptions, and unavailable evidence.

# 4. END-TO-END USER EXPERIENCE

## 4.1 The flagship mission

Imagine opening ATLAS with a synthetic telecom dataset and saying, “We need to identify customers at risk of canceling within the next 30 days so that we can prioritize a retention campaign.”

ATLAS first asks about the definition of cancellation, observation grain, prediction date, whether future billing/support activity is available at prediction time, and what business constraint matters. It generates a structured contract. The user reviews the proposed primary metric, grouping and temporal constraints, flags sensitive data, and sets a modest compute budget. The system profiles the dataset and discovers a termination-date field that may directly reveal the future outcome. It shows why this is suspicious and requests a disposition. The user excludes it; ATLAS creates a new feature plan and locks a defensible validation protocol.

ATLAS trains a naive or business baseline, then fits eligible candidates with transformations confined to the appropriate training folds. Actual worker events illuminate the Core graph as tasks execute. The Model Arena shows compatible results and uncertainty. The Challenger criticizes overfitting or weak calibration, and the engineer can authorize a bounded revision. The chosen model and threshold are frozen, the final holdout is evaluated under the registered protocol, and a model card documents both accomplishments and shortcomings. The approved local model receives schema-valid prediction requests. A subsequent batch with deliberately shifted synthetic feature values generates a monitoring finding and a controlled retraining proposal, not an automatic replacement.

## 4.2 User journey states

```mermaid
flowchart TD
  A["Objective and dataset"] --> B["Confirm mission contract"]
  B --> C["Investigate and audit"]
  C --> D["Approved experiment plan"]
  D --> E["Train and evaluate trials"]
  E --> F["Independent challenge"]
  F --> G{"Selection gates passed?"}
  G -->|Revise within authorization| D
  G -->|Yes| H["Locked final evaluation"]
  H --> I["Model registry and local approval"]
  I --> J["Inference and monitoring"]
```

The system always offers an explanation of why it cannot proceed. A blocked run can be resumed after a corrected contract or scoped approval. If a dataset cannot support a reliable experiment, the proper result may be an investigation report rather than a trained model. If a compute budget is exhausted, stop starting new work and report the completed evidence, unfinished work, and available choices. If a provider fails, deterministic templates or an authorized alternate provider can continue appropriate work without corrupting trial results.

# 5. SYSTEM ARCHITECTURE AND SERVICE BOUNDARIES

## 5.1 High-level architecture

```mermaid
flowchart TD
  UI["Command center"] --> API["API and policy boundary"]
  API --> CP["Run coordinator and planner"]
  CP --> Q["Bounded job scheduler"]
  Q --> W["Data and ML workers"]
  CP --> S["Evidence and metadata"]
  W --> S
  W --> EV["Ordered event stream"]
  CP --> EV
  EV --> UI
  S --> SERVE["Approved inference service"]
  SERVE --> MON["Monitoring worker"]
  MON --> S
```

ATLAS separates the control plane from the execution plane. The control plane interprets intent, versions missions, tracks permissions, validates plans, manages task dependencies, enforces budgets, emits decisions, and coordinates recovery. The execution plane reads assigned inputs, performs bounded data computations, trains models, produces measured outputs, and writes verified artifacts. The serving plane loads only approved compatible packages. Stored evidence is the durable communication layer; neither agent messages nor frontend state substitute for it.

## 5.2 Recommended stack

The proposed stack is an implementation choice, not a requirement to use every library. Select compatible versions, lock dependencies, verify platform support and measure actual resource usage during development. For a solo project, prioritize a modular monolith and separate workers before microservices.

| Layer | Recommended starting implementation | Expansion |
|---|---|---|
| Web app | React, TypeScript, Vite, Tailwind, accessible components | Desktop shell, more advanced offline/read-only views |
| Graph and charts | React Flow or equivalent, Plotly/ECharts, virtualized grid | Optional Three.js/WebGL graph and large-scale rendering |
| Backend | Python, FastAPI, Pydantic typed models | Independently scalable services only as needed |
| Metadata | SQLite with transactional writes and migrations | PostgreSQL for concurrent/multi-user deployments |
| Data processing | Polars or pandas, Arrow/Parquet, DuckDB | Spark/distributed processing only for justified scale |
| ML engine | scikit-learn pipelines and model adapters | Boosted tree libraries, PyTorch, forecasting/survival libraries |
| Optimization | Bounded search and Optuna or equivalent | Multi-objective and resource-aware scheduling |
| Coordinator | Durable explicit DAG/state machine/task ledger | Durable workflow system when requirements justify it |
| Worker queue | DB-backed local job queue/process worker | Redis-backed or distributed queue with proper leases |
| Artifacts | Local content-addressed store | Object storage with access boundaries |
| Tracking | Internal experiment ledger; optional MLflow integration | External registry/tracking where needed |
| Observability | Structured logs, event stream, run metrics, trace IDs | OpenTelemetry-compatible traces, dashboards/alerts |
| LLM gateway | Typed adapter, one configured provider, fake provider | Authorized local and remote multiple providers/routing |
| Testing | pytest, frontend tests, Playwright | Property/invariant, fault injection, rigorous benchmark suites |
| Packaging | Native local dev + optional Docker Compose | CI-built containers and explicit remote deployment options |

## 5.3 Service matrix

| Process/module | Responsibilities | Restricted access |
|---|---|---|
| Web UI | Data views, event-driven graph, commands, approval dialogs | Project API only; no raw provider secrets |
| API | Request/response schemas, ownership, commands, artifact download, SSE | Authorized metadata and controlled artifact access |
| Coordinator | DAG expansion, task leases, state transitions, retries, budgets and approvals | Typed tools, task ledger, manifests |
| Provider gateway | Structured model responses, redaction, usage, timeouts, fallback | Explicitly authorized context; no filesystem browsing |
| Data worker | Ingestion parsing, profiling, validation, transformation/split artifacts | Assigned immutable data/version paths |
| ML worker | Fit/predict/evaluate allowlisted pipelines and resource-limited trials | Assigned input artifacts and isolated run outputs |
| Evaluation engine | Metrics, comparisons, uncertainty, gate checks | Registered compatible prediction/evaluation artifacts |
| Artifact manager | Content hashes, safe paths, manifests, validation, registration | Artifact store only |
| Predictor | Serve selected approved model, validate schema, aggregate service metrics | One approved compatible package and runtime config |
| Monitor | Compute bounded windows, join authorized labels, detect changes, produce findings | Approved deployment logs/baselines/labels |

For v0, coordinator and API can share a codebase and runtime; training executes out of process. The system should be restartable without losing tasks or inventing completion. Separate a heavy profiler/training job from synchronous request handlers so the UI and cancel commands stay responsive.

## 5.4 Trust and authority diagram

```mermaid
flowchart TD
  U["User-approved contract"] --> P["Policy and budget checks"]
  L["LLM typed proposal"] --> P
  P -->|Allowed| R["Coordinator dispatch"]
  P -->|Denied| D["Recorded rejection"]
  R --> T["Validated deterministic tool"]
  T --> E["Measured result and artifact"]
  E --> V["Independent validation"]
  V --> A["Evidence-backed recommendation"]
```

Hard security policies override all other authority. An LLM may supply a proposal and concise explanation; it is not a permissions system. Authorization is checked again at execution time using immutable scope and version IDs. Never give a generic agent unrestricted operating-system execution, file enumeration, or access to secrets. In the first release, only allowlisted model adapters and transformation schemas may be executed. Developer-authored future plugins require separate review and isolation.

# 6. AGENT ARCHITECTURE AND GOVERNANCE

## 6.1 Specialist roles

An ATLAS agent is a role with a contract, context, tools, output schema, and limited authority. A role may be implemented as deterministic code, one configured language model, multiple authorized independent calls, or a hybrid. There is no requirement to run twelve expensive models at once. Use specialized reasoning only where it adds demonstrated value.

| Role | Core responsibility | Required deliverable |
|---|---|---|
| Mission Architect | Translate objective into task, target, timing, grain, decision and constraints | Versioned mission proposal with assumptions/questions |
| Data Investigator | Interpret real profiler results and identify quality risks | Evidence-linked dataset findings |
| Leakage Auditor | Challenge prediction-time availability, duplicate/group overlap, target proxies and preprocessing | Risk register and validated split recommendation |
| Feature Engineer | Propose valid transformations and feature alternatives | Typed, versioned feature pipeline |
| Experiment Designer | Define baseline, candidate families, search space, metrics and resource limits | Bounded experiment DAG |
| Model Trainer | Execute real deterministic/seeded training jobs | Fitted pipeline, metrics, logs and manifests |
| Statistician | Evaluate valid comparisons, variation, calibration, thresholds and uncertainty | Evaluation manifest and methodological caveats |
| Challenger | Identify contradictory evidence, confounding assumptions, overfit and failures | Critique and targeted revision proposal |
| Explainability Analyst | Analyze importance, prediction errors, slices and limitations | Structured analysis artifacts |
| Reliability Engineer | Assess packaging, health, signature, smoke tests and monitored behavior | Readiness report and deployment/recovery advice |
| Governance Reviewer | Enforce review gates, lineage, privacy, permissions and release requirements | Policy recommendation; cannot approve on user's behalf |
| Report Writer | Synthesize accurate business and technical narratives | Report with claim-to-evidence references |

## 6.2 Agent communication and decision contract

```json
{
  "message_id": "msg_202",
  "run_id": "run_telecom_01",
  "mission_version": "mission_v2",
  "agent_role": "leakage_auditor",
  "message_type": "finding",
  "severity": "high",
  "summary": "A termination date may reveal a post-prediction outcome",
  "evidence_ids": ["profile_09", "field_availability_03"],
  "assumptions": ["Termination occurs after the prediction cutoff"],
  "proposed_action": {
    "kind": "exclude_feature",
    "column": "termination_date"
  },
  "scope_hash": "generated-at-runtime",
  "approval": "required",
  "policy_state": "pending"
}
```

Schema validation rejects missing/unknown action kinds or unresolvable artifact IDs. A proposal, a permitted action, a completed action, and a verified outcome are separate objects. Each handoff identifies the upstream version and relevant artifacts. Store concise rationale and explicit assumptions rather than representing private model reasoning as available evidence. Validate numeric claims against structured outputs before report publication.

## 6.3 Agent operating sequence

1. Mission Architect drafts the objective; unresolved ambiguity becomes a question or blocker.
2. Data Investigator and Leakage Auditor inspect approved metadata and bounded profile outputs. Independent checks can run in parallel.
3. A proposed split, leakage disposition, feature plan and baseline are reviewed and versioned.
4. Experiment Designer constructs a typed DAG and estimates limits. Coordinator validates dependencies, allowed models, resource budgets, and authorization.
5. Workers perform actual training and metric computation. Statistician compares eligible results under compatible evaluation protocols.
6. Challenger reviews evidence, identifies weaknesses and, if justified, proposes a limited revision. Revisions need sufficient authorization and remaining budget.
7. Candidate selection and threshold are registered; final evaluation is locked and executed under the declared protocol.
8. Governance and Reliability review promotion requirements. User approves registry/deployment as required.
9. Report Writer uses evidence to explain what occurred. Monitoring creates future findings/retraining proposals without silently replacing models.

## 6.4 State machine and bounded loop

```mermaid
stateDiagram-v2
    [*] --> Draft
    Draft --> Investigating: Contract approved
    Investigating --> Review: Findings and plan ready
    Review --> Investigating: Revision required
    Review --> Running: Approved plan
    Running --> Evaluating: Jobs finished
    Evaluating --> Review: New bounded plan proposed
    Evaluating --> FinalTest: Selection locked
    FinalTest --> Registry: Required gates met
    Registry --> LocalDeployment: User approval
    LocalDeployment --> Monitoring
    Monitoring --> Review: Retraining proposed
    Running --> Canceled: Cancel requested
    Running --> Failed: Unrecoverable failure
```

The run state is complemented by individual task states: draft, queued, leased, running, waiting approval, blocked, succeeded, failed, pruned, canceled, skipped, superseded. Terminal-state transitions are enforced by a policy/state machine. Pause and cancel apply to all relevant active states, and resumed work is revalidated. A worker failure does not turn the whole run into “complete.” The coordinator establishes maximum task attempts, replan rounds, trial count, per-trial time, wall-clock time, worker concurrency, and LLM budget. Exhaustion returns an explicit incomplete result and stops work.

## 6.5 Agent evaluation

Judge the AI layer independently of ML model prediction quality. Build labeled prompts with unambiguous and ambiguous goals, privacy restrictions, corrupt data, temporal questions, contradictory constraints, and invalid tool proposals. Measure valid mission-contract rate, clarification accuracy, invalid proposals rejected, tool-policy adherence, explanation factuality, token cost and latency. Compare deterministic templates, a single model and a permitted specialist configuration. Multiple agents are justified only when they measurably improve the workflow or reliability.

# 7. DATA ENGINEERING AND DATASET INTELLIGENCE

## 7.1 Dataset ingestion and immutable versions

Accept CSV and Parquet first. On ingestion, validate format, size, parser bounds and safe filename; compute content fingerprint such as SHA-256; register source, schema, parser configuration, row counts, timestamps and ownership. Store raw bytes immutably in a project-scoped artifact location. Transformations, corrected data, derived views and appended labels are new artifacts or versions, never silent edits of the uploaded source. Each manifest records content hash, parent references, creator, data classification, and validity. Duplicate uploads can be detected by hash while respecting project permissions.

If parsing fails, show an intelligible error and retain the user's draft rather than pretending data is clean. For large files, favor streaming/columnar scans, configurable max upload size and memory limits. A preview may be sampled; label the sample method and count. Ensure required validation checks use an appropriate full scope when feasible. Do not execute spreadsheet macros, cell formulas as code, nested archives or arbitrary data-provided paths. Database connectors, when added, must be explicit, read-only by default, credential-scoped and reusable only under authorized access.

## 7.2 Schema and semantic profiling

The profiler produces typed results rather than prose alone. For numeric columns, include null counts, range, quantiles, mean/dispersion where useful, potential outliers and uniqueness. For categorical data, include cardinality, frequency, rare levels and missingness. For timestamps, include coverage, gaps, granularity, timezone assumptions and relation to prediction windows. Identify apparent identifiers, possible targets, free text, sensitive fields, mixed/unexpected types and semantic uncertainties. For unstructured content, initially limit processing to approved metadata; untrusted text may contain adversarial instructions.

Data quality tests include row and entity duplicates, unknown labels, contradictory outcomes, impossible values under declared domain constraints, missing group/timestamp fields, target missingness, inconsistent categories and train/inference schema mismatch. Outlier detection flags evidence for review rather than deleting data automatically. Derived quality scores are transparent combinations of defined tests, not claims of universal quality.

## 7.3 Leakage Radar

Leakage is not one algorithmic detection problem. The system combines statistical indicators with semantic validation and careful split rules:

| Possible leakage mechanism | Detection or mitigation |
|---|---|
| Post-outcome feature | Confirm feature availability relative to prediction time; compare timestamps where available |
| Direct target proxy | Flag suspiciously strong univariate signal, name patterns, near-deterministic relationships; require domain review |
| Repeated entity across split | Detect overlapping entity IDs and enforce group constraints where appropriate |
| Duplicate or near-duplicate observation | Calculate exact hashes or bounded similarity tests and inspect overlap |
| Preprocessing fitted on holdout | Require fit/transform pipeline executed inside each training fold |
| Temporal look-ahead | Validate feature windows, label horizons, event ordering, gap/embargo where justified |
| Test set reused for tuning | Separate protected test role and record selection protocol; forbid routine agent access |
| Training-serving skew | Compare input schemas and transformation behavior from the actual fitted pipeline |

Do not claim that absence of flags proves absence of leakage. A highly predictive feature can be legitimate. Provide the evidence, prediction-time assumption, affected data and recommended action. User may justify a flagged feature with provenance. A confirmed invalid feature is blocked from the approved pipeline. Record changes as versioned findings/decisions.

## 7.4 Privacy and data movement

The default policy is local-only raw data. Heuristic PII detection assists users but does not guarantee complete classification. Users can mark columns as sensitive, prohibited, externally shareable, restricted to aggregate summary or local-only. The system sends only explicitly permitted context to external language models—typically schema summaries, approved descriptive statistics, evidence references and user questions. Individual records, identifiers, secrets, proprietary data and raw files require separate explicit authorization and are denied when policy is uncertain. Include artifact access checks, scrubbed logs, export rules and a clear data retention/delete workflow.

## 7.5 Synthetic Data Laboratory

Build a deterministic synthetic-data generator as a major portfolio component. With user-configurable seed and parameters, it produces realistic but explicitly synthetic datasets containing planted feature signal, class imbalance, missingness, duplicates, leakage traps, group structures and drift. Record generator version, seed, known data-generating process and intended tests. This is more valuable than uploading a clean toy dataset because it makes it possible to verify that the system catches invalid methodology. Use it for engineering benchmarks, not to claim real commercial effectiveness.

# 8. PROBLEM CONTRACTS AND VALIDATION METHODOLOGY

## 8.1 Mission schema

Every mission must define:

- The business outcome, downstream decision, population and what can reasonably be predicted.
- Task family, target representation, unit of observation, entity grouping, event/prediction timestamp, outcome horizon and censoring rules where applicable.
- Feature availability at prediction time, prohibited features, data classification, permitted data source versions and transformations.
- Primary metric and direction, secondary metrics, baseline, evaluation protocol, acceptance gates, optional operating-point constraints and appropriately sourced cost assumptions.
- Compute budget, allowed model families, per-trial and total deadlines, maximum candidate count, worker caps, LLM limits, autonomy mode, deployment approval and reporting scope.

Example mission contract (illustrative):

```json
{
  "mission_id": "churn_mission",
  "version": 2,
  "dataset_version": "dataset_v3",
  "objective": "Predict cancellation over the next 30 days",
  "task_type": "binary_classification",
  "target": "churn_30d",
  "entity_key": "subscriber_id",
  "prediction_timestamp": "snapshot_date",
  "horizon_days": 30,
  "excluded_features": ["subscriber_id", "termination_date"],
  "validation": {"strategy": "temporal", "group_policy": "declared", "holdout": "locked"},
  "metric": {"name": "pr_auc", "direction": "maximize", "definition": "declared implementation"},
  "model_families": ["prior_baseline", "logistic", "random_forest"],
  "budget": {"max_trials": 20, "max_workers": 2, "max_run_seconds": 1800},
  "data_policy": {"raw_external_transfer": false},
  "deployment": {"requires_user_approval": true}
}
```

The actual split semantics must match the prediction task. A label named “temporal_grouped” does not by itself prove both requirements were met. A repeated-customer temporal prediction task may legitimately evaluate on future observations of previously known customers; a new-customer task may require group isolation. Document and validate the chosen design instead of blindly imposing constraints that invalidate the business question.

## 8.2 Validation families

| Validation design | When appropriate | Critical safeguards |
|---|---|---|
| Stratified random | Suitable independent observations with class balance concerns | No duplicate/related entity leakage; train-only fitting |
| Group holdout/CV | Multiple records per entity or grouped environments | Disjoint required groups, meaningful representative groups |
| Time-based split | Forecasting and time-dependent prediction | Chronological order, realistic information availability, label window overlap checks |
| Rolling/walk-forward | Forecasting or repeated forward-looking snapshots | Fixed horizon and consistent evaluation windows; no future features |
| Nested CV | Intensive model/search selection when defensible estimating generalization | Inner tuning separate from outer evaluation |
| Locked final holdout | Independent final evaluation under declared selection protocol | No iterative tuning/threshold changes against holdout |

Persist split manifests with dataset fingerprint, allowed IDs/indices, strategy, seed, implementation version, scope, timestamp range, grouping rules and tests. Store only safe identifiers/references as needed. Freeze once approved. Every candidate in a comparison must share a compatible split and metric scope. For small or sparse data, show the limitations and propose more data or a more appropriate experiment rather than presenting unstable scores as definitive.

## 8.3 Baseline and acceptance policy

Every mission begins with a meaningful baseline. Options include prior/majority predictor, business heuristic, simple regression, naive forecast, or seasonal naive benchmark. Baselines must be evaluated on the same compatible data and metric scope as candidates. Record why the baseline reflects a meaningful comparison rather than selecting an intentionally weak opponent. Define minimum improvement or decision constraint only when meaningful; unlike a fabricated target, the model is allowed to fail. A valid conclusion may be “no candidate demonstrated sufficient evidence of improvement.”

## 8.4 Task types and staged support

| Task | Output | Evaluation directions |
|---|---|---|
| Binary classification | Probability/class | PR-AUC or ROC-AUC when appropriate, log loss, calibration, threshold-specific metrics |
| Multiclass | Probability vector/class | Macro/weighted F1, per-class recall, log loss, confusion matrix |
| Regression | Numeric prediction | MAE, RMSE, bias, residuals, quantiles |
| Forecasting | Future path/horizon | Horizon-specific error, seasonal baseline, rolling backtests, interval evaluation |
| Survival/time-to-event | Event risk/survival | Censoring-aware metrics, calibration, defined time horizons |
| Anomaly detection | Score/alert | Validated labels or controlled planted anomaly tests, false alert burden |
| Clustering | Segment labels/structure | Stability, internal measures, sensible external/business interpretation |

Implement and validate one task family through the full lifecycle before offering it as supported. Do not apply random classification splitting to forecasting or ignore survival censoring. Later add model-specific and task-specific evaluation adapters.

# 9. FEATURE ENGINEERING AND EXPERIMENT DESIGN

## 9.1 Feature pipeline as a versioned asset

Feature engineering should be declarative, inspectable and reproducible. A transformation specification describes its input columns, output columns, algorithm, parameters, fit scope, missing-value behavior, compatible task/data types, expected schema, and implementation version. The engine validates transformations before a job is dispatched. Candidates must share the appropriate training/validation boundaries even when their feature pipelines differ.

Initial transformation library:

- Type coercion, explicitly defined invalid-value handling and missing indicators.
- Numeric imputation, bounded clipping/winsorization only when justified, standardization and robust scaling where relevant.
- Categorical imputation, one-hot/ordinal encodings with defined unknown-category behavior; target encoding only with a carefully validated fold-safe implementation.
- Date components, tenure, elapsed time and historical-window aggregates computed with appropriate prediction-time cutoff.
- Controlled interactions, feature filtering and dimensionality reduction fitted only within training scope.
- Optional domain transforms and safe feature selection under the registered protocol.

The fitted preprocessing pipeline is bundled with the model; serving must not independently reconstruct approximate transformations. Record learned transformation parameters, feature order and output schema. A rejected proposed feature may remain in the investigation record for transparency but not in a live fitted pipeline. If a feature is derived from multiple inputs, lineage traces every source, transformation and data version.

## 9.2 Feature hypothesis laboratory

The Feature Engineer proposes hypotheses rather than assuming more columns are automatically better. A hypothesis record includes the proposed feature/transform, reason it could improve the model, expected failure modes, compatible data availability, experiment configuration, and measured outcome. A controlled ablation compares an eligible baseline feature set against a candidate addition or removal under the same validation protocol. Save both positive and negative results. If many comparisons are made, acknowledge selection bias and avoid treating individual post-hoc differences as definitive evidence.

Useful first investigations include feature-only versus multivariate model, missingness indicators, simple numeric transformations, removal of suspected proxies, and temporal behavior of features. Later add appropriate feature-stability checks and structured interaction exploration. Track feature groups as well as individual columns so an engineer can distinguish overlapping signals. Provide a manual expert mode to enter approved transformation parameters and compare results.

## 9.3 Experiment configuration and plan validation

Each experiment is defined by task, dataset version, split manifest, transformation version, candidate model adapter, parameter space, primary and secondary metrics, resource budget, random seed strategy, evaluation scope, and artifact outputs. A model family adapter declares what it can support. The planner cannot schedule classification metrics for a regressor, a probability-dependent metric for an unsupported prediction output, or an unbounded hyperparameter search.

Before execution, the coordinator checks the plan for missing data, incompatible types, invalid ranges, feature leakage flags, unapproved actions, dependency cycles, redundant tasks where deduplication is safe, and resource limits. It presents a reviewable estimate of trials and compute, not an invented runtime prediction. Estimate from known past measurements only if the assumptions and uncertainty are shown. If the user modifies the plan, preserve the original plan and create a new version.

## 9.4 Example experiment contract

```json
{
  "experiment_id": "exp_logistic_v1",
  "run_id": "run_42",
  "dataset_version": "ds_15",
  "split_manifest": "split_07",
  "feature_pipeline": "features_02",
  "adapter": "logistic_regression",
  "search": {
    "method": "bounded",
    "parameters": {"C": [0.01, 0.1, 1.0, 10.0]},
    "max_trials": 4
  },
  "evaluation": {"primary": "average_precision", "scope": "validation"},
  "limits": {"trial_timeout_seconds": 120, "max_threads": 1},
  "seed_strategy": {"base_seed": 42, "record_each_trial": true}
}
```

Actual schemas should define allowed keys, supported adapters, compatible parameters and metric definitions. Use explicit definitions for metrics that have multiple conventions, e.g. average precision versus a trapezoidal area under a precision-recall curve. Never compare similarly named metrics if computed differently.

# 10. MODEL TRAINING AND OPTIMIZATION ENGINE

## 10.1 Model adapter interface

ATLAS should provide a small common interface around model families, not hard-code logic throughout the application. The interface declares the supported tasks and output methods, config schema, resource characteristics, dependencies, fit operation, prediction operation, artifact serialization, compatibility checks and optional explanation capabilities. A model adapter builds or loads its complete fitted feature pipeline. Model training runs outside the API request process and emits measured progress and structured outcomes.

First implemented adapters: prior/majority baseline, logistic regression, random forest, optional compatible gradient boosting implementation. After binary classification has passed end-to-end tests, add classification/regression variants of boosted trees, regularized linear models, calibrated models and other useful families. Deep learning is an optional research module for problems that justify its complexity; avoid adding a neural network merely to claim one exists.

| Adapter family | Why include it | Engineering considerations |
|---|---|---|
| Prior/majority/median baseline | Establish meaningful reference | Must share compatible evaluation scope |
| Logistic or regularized linear model | Interpretable, computationally modest baseline | Scaling, encoding, coefficient interpretation and convergence |
| Random forest | Nonlinearities and feature interactions | Resource caps, leakage-safe tuning, importance caveats |
| Boosted trees | Strong structured-data candidate | Inner validation/early stopping discipline and hyperparameter control |
| Calibrated predictor | Probability reliability when relevant | Fit calibration on appropriate non-test data; avoid leakage |
| Ensemble | Combine complementary candidates | Out-of-fold inputs and test isolation; added complexity justified by evidence |
| Neural model | Suitable complex/high-dimensional tasks | Training stability, data/compute needs, checkpointing and inference costs |

## 10.2 Model tournament and optimizer

The Experiment Designer chooses a bounded candidate pool and search budget. Start with fixed configurations and a small grid or seeded random search. Add Optuna-style optimization after all trials and scheduler invariants are reliable. Declare search space, parameter types/ranges, candidate family limits, seed strategy, early stopping policy, metric objective and maximum work. For pruning or early stopping, use the correct inner validation scope rather than exposing the final test.

For multiple workers, constrain CPU threads per trial and enforce total concurrency. Train only the number of jobs the workstation can support. A queue can prioritize baseline and essential validation before expensive experimental work. Display queued, running, completed, failed, timeout, canceled and pruned trials separately. Record failed parameter configurations for future analysis. A budget is a hard authorization limit, not a target to spend automatically; cost estimates and actual usage are separate.

## 10.3 Worker lifecycle

```mermaid
flowchart TD
  A["Task queued"] --> B["Lease and check scope"]
  B --> C["Load verified inputs"]
  C --> D["Fit bounded pipeline"]
  D --> E["Compute permitted metrics"]
  E --> F["Write temporary artifacts"]
  F --> G["Verify and register"]
  G --> H["Commit result and event"]
```

The worker reports heartbeats, resource limits, safe logs, exceptions and actual artifacts. An expired lease can be recovered after checking whether a prior attempt committed outputs. Use idempotency keys and compare-and-set state changes to prevent duplicate logical results. Temporary outputs are not valid registered artifacts. Cancellation stops new work and signals running isolated jobs; use defined deadlines and termination behavior. No canceled or failed trial is silently selected because a partial metric exists.

## 10.4 Reproducibility manifest

Store dataset and split fingerprints, input artifact IDs, feature spec and fitted preprocessing ID, adapter version, hyperparameters, seeds, dependency lock/environment fingerprint, code commit where available, runtime platform, training start/end, metric scope, result hashes and operational measurements. Record configurations that are not fully deterministic and declare expected tolerance. Reproducibility does not mean every floating-point computation across every CPU/GPU yields an identical bit pattern. Test exact equality where appropriate and a transparent numerical tolerance where necessary.

The UI offers Re-run Trial and Export Experiment. A re-run creates a new task and artifact; it does not overwrite history. It checks dependency and platform compatibility, identifies which environment differences could change results, and reports whether reproduction matched the registered tolerance.

# 11. EVALUATION, DECISION SCIENCE, AND MODEL SELECTION

## 11.1 Separate the questions

ATLAS distinguishes discrimination, calibration, operating threshold, generalization, operational feasibility, and business decision value. A model with high ROC-AUC may still be poorly calibrated or inappropriate for a rare-positive task. A high classification accuracy may hide failure on the minority class. A statistically improved candidate may be too slow, too expensive, or insufficiently interpretable for the mission. A model score is not a causal estimate of what an intervention will accomplish. The evaluator must frame metrics in relation to the stated objective.

Classification diagnostics include primary rank/decision metric, class counts, PR/ROC curves if meaningful, confusion matrix at a defined threshold, precision/recall/specificity, log loss, Brier score and calibration plot. Regression diagnostics include MAE/RMSE, bias, residual distribution, performance across groups/time, error quantiles and prediction intervals only when produced by a justified method. Forecasting diagnostics later include horizon-specific errors, naive/seasonal baselines and time-ordered backtests. Survival metrics must account for censoring and defined time horizons. Expose undefined/inapplicable results instead of returning arbitrary numeric defaults.

## 11.2 Statistical comparison and uncertainty

Use the same evaluation scope across comparable candidate models. Compute metrics on registered validation predictions. Store per-fold scores and observed variability, but avoid treating overlapping CV folds as independent samples. For paired comparisons, use a method appropriate to paired predictions and the data-generating structure. If bootstrapping is used, resample at the correct independent unit or use an appropriate blocked/time-aware procedure. Explain limitations when sample count or event count is insufficient. Intensive candidate search introduces selection bias; the final test is protected during development, and nested validation may be justified for some research designs. Confidence intervals communicate uncertainty, not guarantees.

## 11.3 Threshold and decision optimization

For a classification task with a valid probability/ranking output, select a decision threshold on approved validation data according to operational requirements. A simple illustrative cost function is:

```text
Expected validation cost = C_FP * FP + C_FN * FN
```

The cost values must be provided by the user or explicitly labeled hypothetical. A retention campaign may also have capacity constraints, varying contact cost, and uncertain intervention benefit. A predictive model alone does not establish causal uplift. Distinguish ranking/top-k targeting, threshold-based classification and actual treatment effectiveness. A threshold chosen on validation is frozen before the final protocol when required. Store the exact score/threshold policy and validation version. If precision targets and recall constraints conflict, present the infeasible tradeoff rather than silently relaxing policy.

## 11.4 Selection gates and Pareto comparison

Candidate eligibility is evaluated before ranking:

1. Dataset, split, feature and artifact versions match the approved contract.
2. Required leakage/data concerns are resolved or explicitly dispositioned according to policy.
3. Training/validation completed, metrics are valid and comparable, baseline exists.
4. Applicable operational constraints are measured on a documented environment.
5. Required model risk, privacy, compatibility and explainability gates are satisfied.
6. The selection recommendation reflects metric direction, uncertainty and trade-offs.

Only eligible candidates can be recommended for the next gate. For conflicting objectives, show a Pareto frontier rather than hiding arbitrary weights in a single magical score. If the user chooses a weighted score, version the normalization, weights and interpretation. A simple model may be preferred if the measured improvement of a complex model is small/uncertain and its operational burden is much higher. Selection reasons and rejected alternatives are recorded.

## 11.5 Locked final evaluation

Register the chosen candidate, preprocessing, threshold, metric definitions and final protocol before accessing the protected holdout. Restrict routine planning agents from retrieving final test predictions or scores while tuning. Fit the final model on the data permitted by the registered procedure, preserving any calibration/threshold requirements. Evaluate once under the frozen protocol. Record the genuine outcome even when it is disappointing. If the model fails and development resumes, explicitly account for the now-inspected holdout; obtain an appropriate new independent evaluation resource before making another unbiased final claim. Never reuse test-set feedback while pretending it remains unseen.

## 11.6 Example decision record

| Field | Example type, not a measured result |
|---|---|
| Recommended model | Candidate ID and fitted artifact reference |
| Baseline | Baseline ID, same compatible evaluation scope |
| Primary metric | Definition, value, scope, uncertainty |
| Secondary metrics | Calibration, operating-point performance, operational measures |
| Tradeoffs | Measured latency/complexity, limitations, sample size |
| Review | Challenger findings and disposition |
| Final evaluation | Registered protocol, holdout state and outcome |
| Authority | Approver, scope hash, time and decision |

# 12. EXPLAINABILITY AND MODEL RISK ANALYSIS

## 12.1 Global explanations

Produce global permutation importance or model-compatible alternatives against an appropriate evaluation subset. Store evaluation scope and uncertainty where available. Model-native importance and SHAP-style contributions may be useful, but method assumptions, correlated features, model type, baseline/background choice, output scale and computational limits must be explicit. If the user asks for “the most important feature,” the assistant should identify the exact method and avoid converting association into causal effect. Importance estimates can differ across methods and time slices.

## 12.2 Local prediction inspection

Given a valid, authorized prediction record, display model version, input schema, selected feature values where permitted, prediction probability/value, decision threshold, potentially relevant contribution explanation, missingness warnings and the prediction timestamp. Provide a reference baseline/expected value if the method uses one, with units and output scale. Do not expose sensitive input records by default. If local explanation is unavailable for a model family or computational limit, explain the limitation rather than generating a fictional feature narrative.

## 12.3 Slice and counterfactual exploration

Evaluate systematic errors for meaningful segments, time periods, feature ranges and missingness patterns. Include sample counts and uncertainty limitations. Use authorized sensitive attributes for fairness-related analysis only where legitimate/appropriate; do not infer protected traits or present one metric as a complete fairness assessment. Avoid reporting unstable small-cell statistics without minimum thresholds. A counterfactual simulator can alter input values within a declared feasible range and recalculate the model's prediction; it is a sensitivity analysis, not proof that changing that feature would causally improve the outcome. Record constraints and warn about impossible combinations and distribution shift.

## 12.4 Model limitations

Every model has a documented risk profile: target definition, intended users, supported population, training/evaluation periods, known missing data, feature availability, high-error segments, uncertainty, operational assumptions, model misuse boundaries, calibration status, and monitoring recommendations. The report must surface rejected alternatives, unresolved weaknesses and failure to outperform the baseline. In higher-risk applications, require independent domain review and do not present the platform as a substitute for professional judgment or formal regulatory assessment.

# 13. MODEL LIFECYCLE, DEPLOYMENT, AND MONITORING

## 13.1 Model registration and release stages

An artifact is registered only after its manifest is complete and verified. Registration creates a model version referencing the training trial, fitted preprocessing/model package, task contract, dataset/split, metric records, approved selection, model card, input/output signature, environment fingerprint, content hashes, and compatibility rules. It does not imply deployment. A typical state sequence is experimental → candidate → approved → locally deployed → retired. Rejected/superseded artifacts remain identifiable. Model stage changes are authorized, audited and idempotent; do not automatically promote a model simply because the primary metric improved.

Avoid loading arbitrary untrusted pickle/joblib artifacts or model packages from unknown sources. Supported serialization formats and trusted producer paths must be verified; if a particular adapter relies on executable serialization, limit loading to trusted system-generated artifacts within an isolated runtime. Hash integrity is useful but does not itself establish trust in a malicious artifact. Model compatibility tests validate library version constraints and expected feature signature.

## 13.2 Local prediction service

The v1 service serves one approved model package in a controlled local environment. Its request validation is derived from the registered schema. Inputs are type-checked, unknown/missing fields handled under the declared rules, units and category constraints documented, and predictions returned with model/version identifier and request outcome. Use the same fitted preprocessor as training. Health and readiness checks establish whether the model package loads correctly and can process smoke-test inputs. Batch inference returns valid results and explicit per-record errors; do not silently discard malformed records.

Suggested serving response:

```json
{
  "request_id": "pred_001",
  "model_version": "model_v3",
  "prediction": {"type": "binary_probability", "value": 0.63},
  "decision_policy": {"threshold": 0.45, "result": "positive"},
  "warnings": [],
  "schema_version": "signature_v2"
}
```

These values are illustrative. The live service derives output from the actual model and registered decision policy. Remote or cloud deployment, if implemented later, needs an explicit approval, credentials scoped to that environment, authenticated access, transport security, network and budget controls, deployment logs, rollback plan, and meaningful smoke tests. Default to localhost; do not publicly expose data and metadata services.

## 13.3 Shadow experiments and rollback

Before changing an approved model, compare the challenger and incumbent using a compatible held-out/replay dataset and relevant metrics. A shadow service can compute alternate predictions without changing downstream decisions. Store the exact input/version and privacy policy. A deployment promotion requires documented approval and readiness checks. Rollback loads a prior approved compatible version with state tracking and smoke tests. If a rollback fails, surface the error rather than falsely reporting healthy service. A local demo is enough to show the complete lifecycle; production cloud scope is not required for portfolio claims.

## 13.4 Monitoring architecture

Collect structured events/aggregates: schema validation failures, missing-value rates, out-of-range fields, unknown categories, feature and prediction distributions, request rates, inference latency, timeouts, errors, model version, and relevant resource measurements. Avoid logging raw sensitive inputs by default. Baseline windows are versioned and derived from an appropriate training/reference or historical serving distribution. Monitor clearly defined windows, minimum sample sizes and threshold policies.

Where appropriate, use PSI, KS, other distribution distances or categorical measures, with documented binning/smoothing and limitations. A statistically detected difference may be practically irrelevant, and sample size strongly affects significance. A drift alert can indicate change in covariates, prediction distribution, data quality or observed performance; do not label it concept drift unless there is relevant evidence about the relationship between features and target. Join ground-truth labels only when they become available under correct entity/timestamp definitions; track missing/delayed labels, lag, coverage and selection bias. Monitor performance only when valid ground truth exists.

## 13.5 Retraining proposal

When a defined monitor condition triggers, create a finding that links baseline, current window, method, threshold, sample count, change magnitude, affected variables, and known limitations. The system may recommend investigating data quality, revising thresholds, collecting labels, or training a challenger. A retraining plan specifies the candidate data version, observation horizon, validation protocol, baseline incumbent, compute budget, and approval. It must demonstrate valid comparison and compatibility before registry promotion. Retraining is an engineering experiment—not an automatic fix for every alert.

# 14. EVIDENCE, ARTIFACTS, MEMORY, AND REPORTS

## 14.1 ATLAS evidence graph

Every run builds a graph of immutable or explicitly versioned facts: source data, dataset profiles, source assumptions, split manifests, feature plans, task and model manifests, trial predictions, metrics, evaluation findings, decisions, model cards, deployment events and monitor windows. Each artifact stores stable ID, type, schema version, producer task, project/run, content hash, safe URI or internal location, byte size, timestamp, input dependencies, environment metadata, sensitivity category and validity. The graph lets a reviewer trace the selected model back to the exact observations and computations that produced it.

## 14.2 Project memory without uncontrolled context

ATLAS stores structured project knowledge: approved business definitions, mission assumptions, feature availability, decisions, documented user settings, rejected hypotheses, experiment outcomes and prior findings. It does not treat arbitrary LLM text as verified knowledge. Memory records have source/provenance, version, confidence or epistemic category, approval status and scope. Corrections supersede rather than silently altering prior scientific history; privacy deletion workflows respect appropriate retention requirements. Use project-filtered retrieval so the assistant cannot access another mission's private artifacts or unapproved holdout information. External provider context is constructed only from authorized summaries.

## 14.3 Reports and reproducibility export

Generate four report profiles:

- **Executive brief:** objective, outcome, baseline comparison, key limitations, recommendation, next steps; no unsupported business ROI claims.
- **Technical report:** data provenance, schema, validation, preprocessing, candidate configurations, metric definitions, uncertainty, selection reasoning, final holdout scope, errors and limitations.
- **Model card and risk summary:** intended use, evaluation population, model version, operational limitations, explainability, schema requirements, monitoring and review status.
- **Reproducibility/audit bundle:** manifest graph, configuration, environment lock, safe runnable code, split references, metrics, model package, benchmark results and instructions. Export private data only when explicitly authorized; otherwise include dataset provenance, fingerprint and a synthetic demonstration fixture.

Exports include machine-readable JSON/CSV manifests and human-readable Markdown or HTML reports, with PDF support added when reliable. Narrative claims are linked to actual artifact IDs and metric definitions. The Report Writer can adapt tone and detail but cannot change or invent measured numbers. Every report has generation time, version, data/evaluation scope and whether examples are synthetic or real.

# 15. DATABASE, EVENTS, AND API CONTRACTS

## 15.1 Metadata schema

Use stable IDs, project ownership, explicit status enums, foreign-key relationships, migrations and UTC timestamps. Keep binary payloads in artifact storage, not in a bloated relational event table. Transactions and unique constraints enforce identities, sequence ordering and terminal outcomes. SQLite is a reasonable local starting point; migration toward PostgreSQL should occur only when concurrent roles or query requirements justify it.

| Table | Required core fields |
|---|---|
| projects | id, owner, name, created_at, archived_at, policy_id |
| datasets | id, project_id, logical_name, source_type |
| dataset_versions | id, dataset_id, hash, source_artifact, physical/schema metadata, created_at |
| missions | id, project_id, current_version, status |
| mission_versions | id, mission_id, dataset_version_id, task, objective, target, timing, constraints |
| runs | id, mission_version_id, plan_version_id, state, budget, created/started/finished_at |
| plans | id, run_id, version, config_hash, status, proposed_by |
| tasks | id, run_id, plan_id, type, dependencies, status, attempt, lease_until, inputs |
| splits | id, dataset_version_id, strategy, seed, scope_hash, artifact_id |
| feature_plans | id, run_id, version, transform_specs, fit_scope, artifact_id |
| experiments | id, run_id, split_id, feature_plan_id, adapter, search_config, status |
| trials | id, experiment_id, seed, parameters, status, duration, resource_summary |
| metrics | id, trial_id, name, definition, value, scope, fold, unit, sample_count |
| artifacts | id, project_id, run_id, producer_task, type, schema_version, content_hash, safe_location, size, sensitivity |
| artifact_edges | input_id, output_id, relationship, producer_task |
| findings | id, run_id, agent_role, severity, evidence_ids, status, summary |
| decisions | id, run_id, actor, action, scope, evidence_ids, policy_outcome, rationale |
| approvals | id, run_id, scope_hash, approval_kind, status, actor, decided_at |
| model_versions | id, project_id, trial_id, package_artifact, model_card, stage, signature_hash |
| deployments | id, model_version_id, environment, state, endpoint_ref, activated_at |
| inference_batches | id, deployment_id, request_count, error_count, latency_summary, schema_errors |
| monitor_windows | id, deployment_id, baseline_ref, start/end, n, metric_artifacts |
| alerts | id, deployment_id, severity, type, evidence_id, disposition, acknowledged_at |
| memory | id, project_id, record_type, value_ref, provenance, scope, status |
| events | id, run_id, sequence, source, kind, payload, timestamp, correlation_id |
| provider_usage | id, run_id, role, provider, model, tokens, cost_estimate, latency, status |

```mermaid
erDiagram
    PROJECT ||--o{ DATASET : owns
    DATASET ||--o{ DATASET_VERSION : versions
    DATASET_VERSION ||--o{ RUN : supplies
    RUN ||--o{ TASK : schedules
    RUN ||--o{ EXPERIMENT : contains
    EXPERIMENT ||--o{ TRIAL : conducts
    TRIAL ||--o{ METRIC : measures
    TRIAL ||--o{ MODEL_VERSION : registers
    MODEL_VERSION ||--o{ DEPLOYMENT : serves
    DEPLOYMENT ||--o{ ALERT : produces
```

## 15.2 Structured event protocol

Status updates and UI animations are driven by persisted events. A representative event:

```json
{
  "event_id": "evt_00042",
  "run_id": "run_42",
  "sequence": 42,
  "type": "trial.completed",
  "source": "ml_worker",
  "timestamp": "2026-01-01T12:00:00Z",
  "correlation_id": "trial_07",
  "payload": {
    "trial_id": "trial_07",
    "metric_record_ids": ["metric_01", "metric_02"],
    "artifact_ids": ["model_artifact_07"],
    "status": "succeeded"
  }
}
```

Catalog events include dataset.ingested, dataset.profiled, finding.created, finding.dispositioned, mission.versioned, plan.proposed, plan.approved, task.queued, task.leased, task.started, task.progress, task.failed, task.canceled, trial.completed, trial.pruned, evaluation.completed, selection.locked, finaltest.completed, model.registered, approval.requested, approval.decided, deployment.activated, deployment.rolled_back, monitor.alert, run.completed and run.blocked. Validate a specific payload schema per event kind. Use atomic transaction/outbox semantics for state changes and events. Server-Sent Events are a reasonable initial streaming interface; provide cursor replay and reconnection. Client deduplicates events, avoids reordering, and reloads a current snapshot if a gap cannot be recovered. Treat raw logs as secondary; large results belong in artifacts referenced by events.

## 15.3 Proposed HTTP API surface

| Endpoint | Behavior |
|---|---|
| `POST /api/v1/projects` | Create a project |
| `GET /api/v1/projects/{id}` | Read project metadata and active runs |
| `POST /api/v1/datasets` | Register immutable uploaded data/version |
| `GET /api/v1/datasets/{id}/profile` | Fetch evidence-backed dataset profile |
| `POST /api/v1/missions` | Create mission draft/proposal |
| `POST /api/v1/missions/{id}/versions` | Create revised mission version |
| `POST /api/v1/runs` | Start approved bounded run |
| `GET /api/v1/runs/{id}` | Retrieve snapshot, state, task graph and findings |
| `GET /api/v1/runs/{id}/events` | Stream/replay ordered authorized events |
| `POST /api/v1/runs/{id}/cancel` | Idempotent cancel request |
| `POST /api/v1/runs/{id}/pause` | Pause scheduling at safe boundaries |
| `POST /api/v1/runs/{id}/approvals/{approval_id}` | Approve/reject exact proposed scope |
| `POST /api/v1/tasks/{id}/retry` | Retry eligible failure after validation |
| `GET /api/v1/experiments/{id}/trials` | Filter/paginate real trial results |
| `GET /api/v1/models/{id}/evaluation` | Retrieve compatible measured metrics and findings |
| `POST /api/v1/models/{id}/promote` | Apply gated stage transition |
| `POST /api/v1/deployments` | Local deployment of approved model |
| `POST /api/v1/deployments/{id}/predict` | Schema-validated prediction |
| `POST /api/v1/deployments/{id}/batch` | Submit bounded batch prediction |
| `GET /api/v1/deployments/{id}/monitor` | Retrieve monitoring windows and alerts |
| `POST /api/v1/deployments/{id}/rollback` | Approved compatible rollback |
| `GET /api/v1/artifacts/{id}` | Authorized manifest or safe artifact download |
| `POST /api/v1/reports` | Generate evidence-backed report |
| `POST /api/v1/assistant/query` | Authorized contextual evidence assistant |

Require schema validation, authorization, scoped approval, idempotency keys for consequential commands, request limits, stable error codes, correlation IDs, pagination, version checks, and audit. Do not expose raw storage paths or allow arbitrary file access. Treat frontend disabled controls as UX assistance only; backend enforces every rule independently.

## 15.4 Agent tool contracts

Allowed tool examples: `get_project_summary`, `get_mission_contract`, `inspect_profile`, `validate_split`, `get_quality_findings`, `propose_feature_plan`, `propose_experiment`, `estimate_budget`, `read_eligible_metrics`, `compute_error_slice`, `compare_eligible_models`, `create_model_card`, `request_approval`, `generate_report`. Tools receive project/run scope and valid IDs, reject incompatible states, record safe summaries, and return typed outputs. Do not offer unrestricted shell, generic filesystem reading, arbitrary URLs, credential access, upload to external storage, or test-set retrieval during iterative development. The tool surface is intentionally small enough to test exhaustively.

# 16. PROVIDERS, PRIVACY, EXECUTION, AND SECURITY

## 16.1 Provider architecture

Integrate one LLM provider initially through a contract for structured output, supported capabilities, timeouts, retry classification, redacted authorized context, usage reporting and error handling. Optional adapters may support configured OpenAI, Anthropic, Gemini or local inference; exact access, model support, rate limits and costs depend on the user's accounts and implementation. A fake provider makes the system testable in CI, and deterministic templates preserve functionality without network access. A future optional NEXUS integration may delegate approved high-level planning via a scoped API without exposing all project memory or raw datasets.

| LLM responsibility | Deterministic system responsibility |
|---|---|
| Parse ambiguous objectives into proposals | Validate contracts and schemas |
| Suggest questions, hypotheses and experiments | Profile actual data, compute tests and statistics |
| Explain measured outcomes and potential risks | Train models, evaluate predictions, register metrics |
| Challenge assumptions and summarize tradeoffs | Enforce splits, budgets, permissions, integrity and approvals |
| Create readable narrative reports | Verify report claim values against recorded evidence |

Use provider-specific secrets in server-side secret/environment configuration, never ship them to browsers or store them in model manifests. Redact requests and logs; maintain per-role usage. Bound call count, input/output tokens, total budget, retry attempts and deadline. Use backoff for transient errors; do not retry invalid authorization or policy failures indefinitely. Fall back to eligible configured provider or deterministic path when allowed. Track estimated spend separately from actual provider usage and compute resource measurements. Cost rates are configurable; avoid hardcoding prices that may change. Cache only safely with context, project, policy and version keys, and never across unauthorized data boundaries.

## 16.2 Execution isolation

Separate training jobs from the API process. Base implementation uses validated prebuilt adapters and restricted inputs. Where containers are used, mount only assigned immutable data and bounded writable run directory; apply memory, CPU, timeout, network and process limits; no privileged access, host home mount, unrestricted filesystem or Docker socket. Validate artifact paths and handle temporary files atomically. Process isolation alone is not a full security sandbox. Do not execute arbitrary generated Python in the MVP. A custom plugin extension is an explicitly authorized developer workflow with code review, dependency checks, tests and stronger isolation before it is allowed to access data.

## 16.3 Threat and failure model

| Risk | Expected safeguard |
|---|---|
| Prompt injection in dataset text | Treat content as untrusted, keep instructions separate, validate proposals and tool permissions |
| Accidental raw-data disclosure | Default-deny external raw data, explicit classification and context filtering, provider mock inspection |
| Cross-project access | Project-scoped metadata queries, ownership checks, safe artifact resolution and adversarial tests |
| Unauthorized deployment | Backend scope approval and compatibility verification; not a UI toggle |
| Artifact poisoning | Trust boundary for model producers, hash verification, safe loading policy, isolation |
| Malformed inputs or oversized upload | Type/size limits, parser isolation, safe filenames and structured errors |
| Worker crash or stale lease | Heartbeats, bounded recovery, idempotent commit and result validation |
| Agent loop or runaway spend | Maximum replans, task/trial/time/token/compute budgets enforced by coordinator |
| Test leakage through assistant | Separate protected test scope, access controls and protocol lock |
| Dangerous dependency or secret leak | Dependency review, configuration validation, log redaction, secret rotation and least privilege |

Default binding is localhost; if networking beyond localhost is explicitly configured, require appropriate authentication, encryption in transit, access isolation and environment review. Design secure retention and authorized deletion workflows, but do not claim compliance with a security framework or regulation without formal validation. Use a written threat model and publish the limits of the initial local architecture.

## 16.4 Reliability protocols

The coordinator persists every important state transition. Task retries are bounded and tied to immutable input versions. New mission versions invalidate only affected descendants. The system never double-commits a logical successful trial. On restart it reconciles task leases and artifact registration. On cancellation it stops future scheduling, signals running tasks, applies deadlines, and marks partial results appropriately. Pause/resume controls explain their semantics. Streaming disconnects do not modify backend execution; status reconnects from cursor/snapshot. Provider failures do not corrupt mathematical results. Health checks distinguish disconnected, degraded, busy, blocked, and healthy states. Every unexpected error has a correlation ID and a human-readable next step.

# 17. INSTALLATION, REPOSITORY, AND DEVELOPMENT ROADMAP

## 17.1 Solo development strategy

Develop ATLAS as a local-first modular application with a dependable backend and visually polished frontend. A CPU-only workstation can support the core tabular workflows using appropriately sized datasets. Around 16 GB RAM is a reasonable initial development target for modest datasets; 32 GB gives more headroom, and additional resources depend on data/model requirements. Use a reliable SSD for environment, data versions and artifacts. GPU acceleration is optional for deep learning and the advanced 3D UI, not a prerequisite for the core engine. Measure performance on actual hardware before promising scale or precise runtimes.

Start with a single local user, one API/coordinator process, separate training worker, SQLite metadata, content-addressed artifacts, and one optional LLM provider. Introduce distributed workers, container orchestration, PostgreSQL, remote storage, and separate services only where measured demand and engineering needs justify them. Do not sacrifice the first working dataset-to-inference flow to build unnecessary infrastructure.

## 17.2 Repository layout

```text
atlas/
  apps/
    web/                    # React UI, routes, components, event client
    api/                    # FastAPI routers, policy, schemas, commands
    worker/                 # leases, bounded jobs, artifacts, heartbeats
    inference/              # local prediction service and smoke tests
  packages/
    contracts/              # shared request/response/artifact/event schemas
    coordinator/           # state machine, DAG, approvals, retries, budgets
    agents/                # structured role modules and tool policy
    providers/             # provider adapter, templates, fake provider
    data_engine/           # parser, profiler, quality, splits, data contracts
    feature_engine/        # typed transforms and fitted pipelines
    experiment_engine/     # adapters, search, execution, trial tracking
    evaluation/            # metrics, calibration, uncertainty, comparison
    explainability/        # importance and failure-slice analysis
    registry/              # model manifest, stage transition, compatibility
    monitoring/            # baselines, windows, labels, alerts
    evidence/              # lineage, claims, artifacts, reports
    observability/         # structured events, traces, safe logging
  config/                  # example budgets, policy, allowed model adapters
  datasets/demo/           # synthetic/permissively licensed fixtures
  tests/
    unit/ integration/ e2e/ security/ invariants/ benchmark/ fixtures/
  docs/                    # architecture decisions, model cards, manuals
  scripts/                 # bootstrap, seed demo, replay, benchmark
  infra/                   # optional worker/container/CI configurations
  .env.example            # placeholders only, never live credentials
  .gitignore
  README.md
  pyproject.toml
  docker-compose.yml      # when container definitions are implemented
```

Private datasets, generated artifacts, secrets, provider logs and local databases belong in appropriately protected data paths, not tracked source control. Publish only synthetic/reusable demo assets with provenance and licensing. Pin dependencies and record code commit/version in generated artifacts. Include architecture decision records explaining trade-offs, particularly deterministic execution versus LLM reasoning, protected test evaluation, queue design and metadata/artifact storage.

## 17.3 Setup instructions (intended project commands)

Install compatible Python and Node runtimes, Git, and optional Docker. Select one dependency manager and a lockfile approach. Configure an isolated local development environment. The following commands are an intended setup for Windows after the project files and entry points have been implemented; they do not imply that an ATLAS repository is already installed.

```powershell
git init
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
npm --prefix apps/web install
Copy-Item .env.example .env
python -m pytest tests/unit tests/integration
# Start the implemented services in separate terminals:
python -m uvicorn apps.api.main:app --host 127.0.0.1 --port 8000
python -m apps.worker.main
npm --prefix apps/web run dev
```

On macOS/Linux, activate the virtual environment using `source .venv/bin/activate` and copy the example configuration using `cp .env.example .env`. Once actual container definitions exist, an optional local `docker compose up --build` can coordinate services. Default CPU-only development profile binds web/API to localhost and does not publish metadata/queue services. Avoid requiring remote cloud infrastructure or external provider credentials for deterministic fixtures.

Settings include `ATLAS_DATA_ROOT`, `ATLAS_ARTIFACT_ROOT`, `ATLAS_DB_PATH`, `ATLAS_ENV`, `ATLAS_MAX_UPLOAD_MB`, `ATLAS_MAX_WORKERS`, `ATLAS_MAX_TRIALS`, `ATLAS_LLM_PROVIDER`, `ATLAS_ALLOW_EXTERNAL_RAW_DATA=false`, approved provider configuration, log level, allowed origins, and resource ceilings. Validate settings at startup and fail safely. Provider secrets stay in server-side local configuration or a proper secret store. Offer explicit compute profiles (Laptop Eco with one worker, Workstation with bounded parallel CPU jobs, Research with larger explicitly approved resources). Profile limits are starting settings, not performance promises.

## 17.4 Milestones and definition of done

| Phase | Implement | Acceptance condition |
|---|---|---|
| 0 — Foundations | Repo, config, schemas, metadata, artifact hashing, state/event contracts, CI | Project persists; valid/invalid transitions tested; basic app launches |
| 1 — Data investigation | Parser, profiler, quality checks, synthetic generator, Dataset Observatory | Real findings from known planted traps visible; immutable versions and privacy rules validated |
| 2 — First ML vertical slice | Split, baseline, logistic model, metric calculation, fitted package, artifact registration | Upload → train → compare → reproducibility manifest works using real metrics |
| 3 — Mission control | Guided objective contract, validated plan, worker queue, leases/cancel, event-driven graph | Run recovers or stops safely after injected worker failure; UI reconnects correctly |
| 4 — Agent council | Typed role proposals, fake/provider adapter, tool authorization, leakage review, bounded critique | Agent proposals cannot bypass policy; deterministic fallback and real evidence link tested |
| 5 — Experiment lab | Additional eligible model family, bounded search, trial metrics, Model Arena, locked evaluation | Compatible comparison only, no iterative holdout access, uncertainty appropriately displayed |
| 6 — Model ops | Registry, model card, explicit local deployment, schema validation, rollback | Approved model predicts; invalid/unapproved packages rejected; rollback verified |
| 7 — Monitoring | Replay batches, baseline windows, schema/drift alerts, delayed labels, challenger proposal | Controlled shift and missing labels behave correctly; no silent model replacement |
| 8 — Flagship UI | Core graph refinements, optional 3D mode, timeline replay, reports, accessibility | Visual states derive from real events; full E2E demo and accessibility checks pass |
| 9 — Task expansion | Regression/multiclass, additional adapters, evaluation matrix | Each task passes distinct contracts, metrics, baseline and exclusive test fixtures |
| 10 — Research expansion | Forecasting/survival, plugins, advanced uncertainty, remote workers | Each new feature independently proven with task-specific evaluation and security tests |

### First weekend proof of concept

Generate a small synthetic binary classification CSV. Write a deterministic parser, explicit target, fixed split manifest, a prior-probability baseline and logistic regression pipeline. Save the measured results, dataset fingerprint, fitted model and reproducibility manifest. Build a simple screen showing those real results. Then reload and reproduce. This is the first successful engineering milestone; agents and animations can be added around a functioning core.

### First public MVP

The MVP must be a complete local single-user application for binary classification, not a collection of disconnected modules. It includes real data ingestion and quality investigation, mission and split configuration, leakage safeguards, baseline and at least two meaningful candidate families, bounded trials, event-driven UI, evidence-backed comparison, locked final evaluation, model registry, local prediction, monitoring demonstration, documentation, and automated tests. Optional LLM planning is useful but deterministic execution should work without it. A focused part-time build may take multiple weeks or months depending on experience and scope; the full research platform is naturally a longer project. Use phase gates rather than a fictional calendar deadline.

# 18. TEST STRATEGY, BENCHMARKS, AND RELEASE GATES

## 18.1 Test architecture

- **Unit tests:** metric definitions, parser behavior, schema inference, transforms, split generation, action schemas, authorization checks, budgets, state transitions, adapter config validation, hashes, report extraction.
- **Property/invariant tests:** no unauthorized test access; fit scope confined to training; split constraints respected; budget scheduling cannot exceed authorized limits; artifact hashes verified; terminal tasks cannot illegally transition; unapproved model cannot deploy; idempotent commits.
- **Integration tests:** uploaded fixture to profile, split, baseline, trained candidate, evaluation, registration; task lease recovery; fake provider structured output; data policy check; manifest chain; local predictor and batch monitoring.
- **End-to-end tests:** user creates mission, reviews findings, approves valid plan, sees actual events, compares trials, locks candidate, registers, deploys locally, predicts and views a monitoring alert. Include disconnect/reconnect and cancel.
- **Security tests:** injected spreadsheet/data instructions, path validation, cross-project artifact denial, invalid tool call, secret redaction, malformed provider response, untrusted model load, restricted external data request and unapproved deployment.
- **Scientific regression tests:** known synthetic signal, direct target proxy, group overlap, timestamp trap, severe class imbalance, missing target, single class, small-sample limitation, preprocessing scope, calibration, incompatible metric cohorts.
- **Performance tests:** measured profile/train times, memory usage where available, API latency, event rendering/load conditions and predictor throughput with named hardware/configuration.

## 18.2 Failure-mode test matrix

| Injection | Required observable outcome |
|---|---|
| Malformed CSV | Safe rejection with parse issue; no misleading profile |
| Ambiguous objective | Draft remains blocked pending clarification |
| Future target proxy | Suspicious finding and feature review; invalid feature not used |
| Entity overlap invalid for chosen task | Split check fails and requests correction |
| Provider returns invalid structure | Tool proposal rejected; bounded repair/fallback |
| Raw private-data request | Policy denies outgoing request and audits outcome |
| Worker terminated mid-trial | Lease/recovery logic marks incomplete and retries only within bounds |
| Trial budget exhausted | No new jobs scheduled; report partial evidence accurately |
| Corrupted model package | Hash/compatibility check rejects loading; previous model remains intact |
| Browser loses stream | Accurate snapshot and event replay after reconnect |
| Drifted batch | Defined alert with sample/window evidence; no auto-promotion |
| Ground truth delayed | Show unavailable performance and label coverage, not invented metric |

## 18.3 Benchmark suite

Develop a reproducible benchmark runner with fixed task definitions, documented datasets/seeds, versioned expected checks, environment information and measured outcomes. Distinguish model quality benchmarks from system reliability and agent decision quality. Publish negative results as well as successes.

| Benchmark | Comparator | Measurements |
|---|---|---|
| Ordinary classification | Prior baseline and fixed logistic pipeline | Validation/final performance, uncertainty, wall time |
| Imbalanced task | Majority/prior baseline | PR-oriented metrics, calibration, threshold constraints |
| Target proxy injected | Clean versus leaky configuration | Detection and valid remediation, observed misleading score if safely evaluated as a designated test fixture |
| Repeated entities | Inappropriate versus task-appropriate split in controlled fixture | Overlap counts, estimated bias and correctness checks |
| Temporal shift | Random/naive fixture versus correct chronological design | Future-window performance and protocol validity |
| Feature ablation | Fixed feature set versus approved candidate change | Paired performance and uncertainty limitations |
| Bounded optimization | Fixed candidate versus authorized search | Improvement, variability, search resources |
| Agent planner | Deterministic template versus configured LLM/specialist workflow | Valid contract rate, corrections, unsafe proposals rejected, usage and latency |
| Worker recovery | Normal run versus injected fault | Completion correctness, recovery behavior and attempts |
| Security/privacy | Benign/adversarial fixtures | Denied prohibited transfers, false blocks and observed scope |
| Reproduction | Pinned environment and same configuration | Split/config match, metric tolerance, manifest completeness |
| Inference and drift | Approved model, fixed and shifted replay data | p50/p95 latency, error rate, false alerts, detection behavior |

Pre-register benchmark protocol, evaluation scope, seeds, task definitions and acceptance criteria before optimizing based on observed results. Keep experimental benchmark comparisons distinct from production validation claims. Define where uncertainty estimates are meaningful. Use synthetic controlled datasets when confidential real data is not appropriate.

## 18.4 CI/CD

Each pull request runs formatting/linting, type checks, deterministic unit/integration/invariant tests, frontend build, selected UI smoke tests, policy tests, and basic dependency review. Use synthetic fixtures and a fake LLM provider so CI does not need live secrets or paid API calls. Store safe test failure artifacts and reports. Run expensive performance/training benchmarks on a separate manually approved or documented schedule with controlled hardware. Only publish container/release artifacts from passing commits. Record source commit and environment fingerprint. Deployment pipeline should verify approved package/hash/schema and run smoke tests; remote deployment requires explicit user authorization.

## 18.5 Release gates

Targets are requirements to test, not claims of current performance. A release is blocked if required tests fail, the live interface displays fabricated data, an unapproved action succeeds, or a model result lacks provenance. Require:

- Every released model links to dataset version, split, feature pipeline, selected config, metrics, environment and artifact integrity evidence.
- No prohibited external raw-data transfers observed in the defined test suite; publish scope and limitations.
- All tested invalid state transitions, unauthorized deployment attempts and protected-test accesses during tuning are rejected.
- Reproducibility fixtures meet declared split/config and numerical tolerance criteria.
- Worker cancellation/restart behavior is demonstrated and no failed work is falsely reported as successful.
- Every leaderboard comparison uses compatible task, data/split, metric definition and scope.
- The final test protocol and its limitations are visible, and baseline results are honestly reported.

# 19. FLAGSHIP DEMONSTRATION AND PORTFOLIO PACKAGE

## 19.1 The telecommunications intelligence mission

Create a controlled, synthetic subscriber dataset with user/entity ID, snapshots, tenure, service plan, billing history, support activity, discounts, region, target status, and intentional risks such as duplicated observations, missing values, future timestamps, termination-date proxy, rare positive events and distribution shift. Publish the generator and data dictionary. Explicitly label the dataset synthetic. Do not use employer-confidential code, operational data, or customer records. The demonstration is an engineering proof, not a claim of deployed commercial retention improvement.

1. Launch ATLAS to the cinematic Command Center with a fresh project and described objective.
2. Upload the synthetic dataset and convert the churn request into a real approved mission, including time horizon and feature availability.
3. Enter Data Observatory and open the Leakage Radar. Investigate the suspicious termination date and duplicate evidence; approve correct treatment.
4. Inspect the split manifest and explain why the evaluation protocol matches the intended prediction problem.
5. Watch the Core graph light up from actual task events as prior baseline, logistic model and tree candidates run.
6. Explore the Model Arena with measured PR-oriented metrics, calibration, error slices, resource measurements and uncertainty.
7. Open Agent Council to show a real Challenger finding or limitation. Approve a justified bounded revision only if appropriate.
8. Lock the selected candidate and decision policy before final evaluation. Register and review real limitations regardless of performance.
9. Approve an isolated local deployment, send valid/invalid sample requests, inspect version and schema, and compare a batch.
10. Replay a deliberately shifted synthetic batch. Observe an evidence-backed monitor alert and retrain proposal without replacing the model.
11. Show the Evidence Vault's lineage, reproduction command, model card, measured benchmark report, and a worker failure recovery trace.

## 19.2 Technical walkthrough

Make a short cinematic demo focused on a complete user journey, and a longer technical recording explaining the control/execution separation, why the validation design is defensible, how LLM proposals are constrained, what the worker stores, how event traces drive the interface, how the final test is protected, why measured model tradeoffs matter, and what failure tests prove. Include a screen of the actual source code and tests—do not only show UI. Document a design decision you changed after evidence showed the initial approach was insufficient.

## 19.3 Public GitHub project package

The README begins with a concise concept, a genuine screen recording, working setup with synthetic fixtures, architecture diagram, benchmark table with actual measured results, test instructions, and limitations. Add architecture decision records, task and metric contracts, data/model cards, API docs, threat model, reproducibility instructions, CI badges if real, release history, issue board, and failure-mode demonstrations. Label unimplemented features as planned. Use original design and appropriately licensed dependencies/assets, record credits and do not present other software's results as your own.

## 19.4 Résumé positioning — after implementation

Potential résumé statements, with numbers replaced only by measured and verified facts:

- Architected a local-first agentic ML engineering platform coordinating structured objective planning, leakage audits, bounded trial execution, evidence-based model selection, and approval-gated deployment.
- Implemented **[actual model-family count]** validated model adapters and reproducible feature/split pipelines; evaluated **[actual experiment count]** benchmark trials against documented baselines and protected evaluation protocols.
- Developed an event-driven React/TypeScript computational command center with interactive experiment topology, real-time trials, model comparisons, reliability analysis, and immutable evidence lineage.
- Validated **[actual benchmark result]** and **[actual number]** automated tests under documented compute environments, including failure injection, privacy controls, model compatibility and restart recovery.

No fictional performance improvements, active users, production usage, awards, tests or datasets. The portfolio is compelling when every claim can be demonstrated from the source repository and artifact record.

# 20. EXPANSION ROADMAP AND FINAL ACCEPTANCE CHECKLIST

## 20.1 Research-grade features after MVP

| Module | Engineering focus | Requirement for credible proof |
|---|---|---|
| Forecasting Studio | Time-series backtest, horizon, exogenous feature availability, intervals | Time-ordered benchmark with naive/seasonal baselines |
| Survival Lab | Right censoring, time-to-event probabilities, potentially time-varying covariates | Appropriate survival metrics and controlled known behavior |
| Uncertainty Lab | Calibration, suitable bootstrap/conformal or predictive intervals | Empirical coverage, documented assumptions and limitations |
| Multi-objective model tournament | Performance, latency, resource and complexity tradeoffs | Valid cohort comparisons and environment-labeled Pareto frontier |
| Experiment Genome | Immutable lineage, branching, replay and dependency tracking | Reproduce historical runs with declared tolerance |
| Synthetic Scenario Lab | Planted signals, traps, shift, group and time structures | Known data-generating conditions and documented detection tests |
| Feature registry | Offline/online feature contracts, versioned transforms | Training-serving parity and compatibility tests |
| Data contracts | Semantic schema rules and version compatibility | Reject breaking/incompatible inputs and show consequences |
| Active Learning Sandbox | Selection of informative unlabeled examples, approved labels | Label-efficiency comparison to random baseline; leakage-safe split |
| Adapter/plugin SDK | Declared task capabilities, test harness and limited execution | New adapter integrates without changing coordinator core |
| Distributed execution | Worker capability registration, leases, resource scheduling, network policy | Recovery, concurrency and correct resource accounting |
| Model compression | Suitable quantization/pruning experiments | Measured size/latency/performance tradeoff |
| Multi-user workspaces | Project separation, scoped roles, sharing, audit | Isolation/access tests and explicit governance |
| NEXUS integration | High-level task orchestration through approved API | Scoped context, typed actions and privacy tests |

Other future ideas include visual drag-and-drop independent experiment nodes, automatic comparison of alternative hypotheses, experiment recommendations informed by historical project evidence, and a richer interactive research notebook. These should extend the verified execution and evidence layer rather than introduce a second, uncontrolled computational path. Each additional task or feature must have independent acceptance conditions.

## 20.2 Final acceptance checklist for the coding agent

**Core correctness:** The application runs locally; accepts a supported data file; registers a fingerprinted immutable version; creates a valid mission; profiles actual data; proposes evidence-linked leakage findings; produces a task-appropriate split; trains a baseline and candidate models with fold-safe preprocessing; records measured compatible metrics and artifacts; locks final evaluation; produces truthful outcome and limitations.

**Autonomy:** Structured role proposals and allowlisted tools work; malformed or disallowed requests are rejected; ambiguity opens an explicit blocker; user approvals are scoped and versioned; trial/replan/token/time/worker budgets are enforced; deterministic template path works without paid LLM calls; failure and cancellation never produce false success.

**Interface:** Command Center, Data Observatory, Mission Board, Pipeline, Agent Council, Experiment Lab, Model Arena, Explainability, Registry, Deployment, Monitoring, Evidence and Reports are connected to backend data. Each essential control has proper loading, empty, error, disabled and completed states. Live graph and animation map to actual events with reconnect behavior, not fake timers. Accessibility/reduced motion and small-screen panel fallback are provided. Sample content is explicitly marked.

**Model operations:** Approved package and fitted feature pipeline load in isolated prediction service; input schema is validated; registry stages are guarded; corrupted/incompatible/unapproved packages are rejected; baseline comparison and rollback are documented; monitoring accurately represents available labels and distribution changes; retraining is a proposal with separate approval, evaluation and promotion.

**Security and scientific rigor:** Local-only raw data is the default; tools, provider context, files and projects are scoped; logs/responses avoid leaking secrets; protected holdout access is controlled; data/test/train artifacts retain complete lineage; uncertainty and non-causal limits are displayed; a poor or inconclusive experiment is handled as a legitimate outcome. Threat model, dependency boundaries and deployment caveats are documented.

**Evidence:** Automated tests pass; synthetic trap benchmark runs; a real end-to-end demo is recorded; a benchmark report names data, protocol, seeds, hardware and results; reproducible export and model card are available; documentation describes the actual built architecture and separates planned functionality from delivered functionality.

## 20.3 Closing directive

Build the first reliable computational workflow and then surround it with progressively more intelligent planning, increasingly sophisticated experimental science, and the visually spectacular ATLAS command center. Keep every advanced feature anchored to concrete code, measurable evidence, valid statistical methodology, bounded authority, and reproducible artifacts. The challenge is not to make the application appear intelligent. The challenge is to construct a machine learning engineering system that an independent engineer can inspect, challenge, reproduce, trust within its documented boundaries, and safely use.

**ATLAS is complete when a user can arrive with an unfamiliar dataset and an ambiguous objective, watch the system turn that request into a scientifically defensible experiment, understand why a model was selected or rejected, reproduce its result, and run an approved version without surrendering control of the process.**

