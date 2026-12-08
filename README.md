# ATLAS: durable, approval-gated AI workflow orchestration

ATLAS turns a business workflow into a contract-checked, crash-safe, human-approved run. The example workflow is a fiber provider's weekly address-growth campaign: pull new addresses by ZIP, check serviceability with an external API, deduplicate and apply rules, score purchase propensity, verify, stage, ask a human, and only then export to the CRM.

It's built around the failures that break real agent systems: flaky APIs, crashed workers, hallucinated tool output, text that tries to give the agent instructions, and side effects that get repeated on retry.

![Operations dashboard](docs/dashboard.png)

## Results

From `python -m eval.run_eval`: 133 deterministic scenarios, each with injected faults, each judged on every acceptance check (not just "did it finish"). Full report: [docs/EVALUATION.md](docs/EVALUATION.md).

| Metric | Result |
|---|---|
| Scenarios passing every acceptance check | **133 / 133** |
| Crash scenarios recovered correctly | **31 / 31** (31 crashes injected, 10 of them real process kills with exit code 137) |
| Duplicate CRM deliveries | **0** |
| Unserviceable or stale records delivered | **0** |
| Run time p50 / p95 (engine time, approval wait excluded) | 0.02 s / 0.90 s (p95 includes Python start-up for the process-kill scenarios) |
| Mean cost per completed run | $0.096 (simulated serviceability API pricing) |

Ablations, same scenarios with one safeguard switched off:

| Safeguard removed | With it | Without it |
|---|---|---|
| Independent verifier (22 data-fault scenarios) | 0 bad records delivered | 44 bad records delivered across 8 runs |
| CRM idempotency key (crash right after the export) | 0 duplicate deliveries | 447 duplicate deliveries |
| Retries with backoff (25 transient-timeout scenarios) | 25 completed | 0 completed |

## Architecture

```mermaid
flowchart LR
  REQ[POST /workflow-runs] --> SPEC[Workflow contract\nPydantic schema]
  SPEC --> PLAN[Planner\ntemplate or Claude]
  PLAN --> VAL{validate_plan\nallowlist, order,\napproval gates}
  VAL -- rejected --> AUD[(Audit log)]
  VAL --> ENG[Durable engine\ncheckpoints, leases,\nretries, dead letters]
  ENG --> T1[sql_read] --> T2[serviceability API] --> T3[rules engine] --> T4[propensity model\nLightGBM + isotonic] --> T5[verifier\nsource-of-truth checks] --> T6[stage export\nidempotent upsert] --> T7[request approval\ndiff + payload hash]
  T7 --> HUM{{Human approver\nHMAC-signed decision}}
  HUM -- denied --> COMP[Compensate:\ndiscard staged rows]
  HUM -- approved --> T8[commit export\nIdempotency-Key] --> CRM[(CRM)]
  ENG <--> DB[(SQLite / Postgres\nruns, task_runs, tool_events,\nartifacts, approvals, ledger)]
  DB --> DASH[Dashboard + /metrics]
```

| Guarantee | How |
|---|---|
| No task re-runs after it succeeded | `task_runs` keyed by task name + input hash; resume loads the stored artifact instead of re-executing |
| No duplicate side effects after a crash | Staging is an upsert on `(run_id, address_id)`; the CRM call carries an idempotency key derived from the run key and payload hash |
| Nothing leaves without a human | `commit_export` refuses to run without a recorded decision, a valid HMAC signature, and a payload hash that still matches what was approved |
| Bad tool output can't reach the CRM | The verifier re-checks serviceability against the source-of-truth table, freshness, uniqueness, score range and row bounds, and fails closed |
| Text can't steer the system | Database records never reach the planner; every plan, from any planner, is validated against the tool allowlist and gate ordering |
| Failures are bounded and visible | Capped exponential backoff with jitter, dead-letter table, per-run cost/token/time ceilings, compensation on every terminal failure |

Where the LLM is used, and where it isn't: the planner (optional Claude, `ATLAS_PLANNER=claude`) turns a goal into a task list from a fixed catalog. SQL, rules, scoring and checks are deterministic Python, because they don't need judgment and must be reproducible. See [ADR 0002](docs/adr/0002-llm-planner-scope.md).

## Quick start

```bash
pip install -e ".[dev]"
python -m atlas.cli init        # create DB, seed synthetic data, train the propensity model
python -m atlas.cli demo        # flagship demo: API fails, worker is killed, resume, deny one, approve one, audit
python -m pytest                # 23 tests
python -m eval.run_eval         # 133 scenarios + 3 ablations, about 20 seconds
python -m atlas.cli serve       # API + dashboard on http://127.0.0.1:8000/dashboard
```

Docker: `cp .env.example .env && docker compose up --build`.

### The demo, in its own output

```
== run 1: serviceability API times out twice; worker process is killed right after staging
worker exit code 137 (137 = killed)
== a fresh worker resumes from the checkpoint
tasks: retrieve ok · check_serviceability timeout, timeout, ok · ... · stage worker_lost, ok · request_approval paused
staged rows 159, distinct 159 (no duplicates after the crash)
== review: run 1 proposes 159 addresses, run 2 proposes 67
run 2: denied
run 1: completed
CRM deliveries for run 1: 159 | for run 2: 0
```

## API

| Endpoint | Role | Safeguard |
|---|---|---|
| `POST /workflow-runs` | operator | Schema validation, plan validation, idempotent submission |
| `GET /workflow-runs/{id}` | any | Status, task attempts, approval state |
| `POST /approvals/{id}/decision` | approver | Role check, HMAC-signed decision, final once made |
| `GET /artifacts/{id}/candidates` | any | Street addresses redacted unless approver |
| `POST /workflow-runs/{id}/cancel` | operator, approver | Interrupt and compensate |
| `GET /audit/{id}` | any | Full event history plus signature verification |
| `GET /metrics`, `GET /dashboard` | any | Completion rate, p50/p95, cost, failure causes, duplicate count |

## Layout

```
atlas/spec.py       workflow contract, tool catalog, plan validation
atlas/planner.py    template planner, Claude planner, compromised-planner test double
atlas/engine.py     durable executor: checkpoints, leases, retries, approvals, compensation
atlas/tools.py      adapters: SQL, serviceability API, rules, model, verifier, staging, CRM
atlas/faults.py     every injectable failure
atlas/model.py      LightGBM propensity model, temporal split, isotonic calibration
atlas/api.py        FastAPI with role-based access
eval/run_eval.py    133-scenario harness and ablations
docs/               architecture decisions, evaluation report
```

## Questions this project answers

- **Why an LLM planner for only part of the work?** Planning a goal into steps benefits from language understanding. Joining tables, applying eligibility rules and scoring don't, and they must give the same answer every time.
- **What prevents duplicate side effects after an interrupted workflow?** Checkpointed task results, an upsert for staging, and an idempotency key on the external call. The ablation shows what happens without the key: 447 duplicate deliveries in 4 runs.
- **How do you know the verifier matters?** Turn it off: 44 unserviceable or stale addresses reach the CRM across 8 runs.

## Limitations

Synthetic data and simulated external systems (with the same failure contracts as real ones). The evaluation uses the deterministic planner; the Claude planner is implemented and unit-tested with a stubbed client. Run times are single-machine SQLite numbers. The propensity model (ROC AUC 0.72 on a temporal holdout, well calibrated) only slightly beats a strong heuristic at the top decile; the project's subject is orchestration.
