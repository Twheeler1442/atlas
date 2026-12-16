# ATLAS: autonomous machine learning engineering system

<p>
<a href="https://codespaces.new/Twheeler1442/atlas?quickstart=1"><img alt="Open ATLAS in GitHub Codespaces" src="https://img.shields.io/badge/%E2%96%B6%20Open%20in%20Codespaces-1A355E?style=for-the-badge&logo=github&logoColor=white"></a>
<a href="#use-it-on-your-own-data"><img alt="Use ATLAS on your own data" src="https://img.shields.io/badge/Use%20your%20own%20data-BF8400?style=for-the-badge&logo=databricks&logoColor=white"></a>
<a href="#quick-start"><img alt="Run ATLAS on your computer" src="https://img.shields.io/badge/Run%20on%20your%20computer-576674?style=for-the-badge&logo=python&logoColor=white"></a>
<a href="#measured-results"><img alt="ATLAS measured results" src="https://img.shields.io/badge/See%20the%20results-576674?style=for-the-badge&logo=readthedocs&logoColor=white"></a>
</p>

| Where | How |
|---|---|
| **In your browser** | **Open in Codespaces** builds a ready environment (2 to 3 minutes the first time) and opens the command center in a preview tab, with [`data/README.md`](data/README.md) open beside it. Drag your CSV onto the `data` folder and run `atlas start data/your_file.csv`. A demo run is preloaded so the command center isn't empty. For a full browser tab, open the **Ports** tab and click the globe next to *ATLAS command center*. If the page isn't up, run `bash .devcontainer/start.sh`. Codespaces uses the visitor's own free GitHub hours. |
| **On your computer** | Python 3.11+: `pip install -e ".[dev]"`, put your file in `data/`, run `atlas start data/your_file.csv`. See [Quick start](#quick-start). |
| **Just the results** | [Measured results](#measured-results): every number comes from the demo run and reproduces exactly. |

ATLAS turns a dataset and an objective into a defensible machine learning experiment: it investigates the data,
blocks work when it finds leakage, versions every decision, trains against a real baseline with fold-safe
preprocessing, compares candidates with honest uncertainty, keeps the holdout sealed until a selection is locked,
and reproduces any trial from its manifest. The engineer stays in control of every consequential step.

This branch implements **Phases 0 to 2** of the [master specification](docs/ATLAS_Master_Engineering_Specification.md):
foundations, data investigation, and the first ML vertical slice. Later phases (agent council, model registry,
deployment, monitoring, 3D command center) are planned and labeled as such below. The earlier ATLAS v0.1
(an approval-gated workflow orchestrator) is preserved in git history at `6b207a3`.

![Command center](docs/command-center.png)

## Use it on your own data

ATLAS today builds **yes/no prediction models** (will this customer cancel, will this invoice default) and needs
three columns: the **outcome**, an **ID** for what each row is about, and the **date** the prediction is made.
You pick the models (logistic regression, random forest, gradient boosting); ATLAS reads your data and says which
it expects to fit and why, trains your picks against a prior baseline, and tells you whether the best one is really
ahead of the others or statistically tied. It recommends a model only if it beats the baseline by a margin you set,
measured on rows it hasn't seen.

```bash
# 1. put your file in data/ (it's git-ignored), then let ATLAS look at it. Nothing is registered yet.
atlas start data/customers.csv
#    -> lists your columns and suggests --target, --id and --date

# 2. register it, write the mission contract, run the leak and quality checks
atlas start data/customers.csv --target cancelled --id customer_id --date as_of
#    -> prints every finding and your next commands with the real IDs filled in

# 3. decide the blocking findings, then train, lock and report
atlas resolve <finding id> --status accepted --rationale "only known after cancellation"
atlas apply <mission id>
atlas run <new mission id> --approve --work
atlas lock <run id> --work
atlas report <run id> --out reports/customers.md
```

Targets can be 1/0, Yes/No or True/False (`--positive-label` for anything else). `--split` picks `temporal`
(default: train on the past, score the future), `group` (each ID stays on one side) or `stratified_random`.
`--exclude` drops columns up front. Full guide, flags and limits: [`data/README.md`](data/README.md).

### In the command center

`atlas serve` (already running in Codespaces) adds four tabs next to the run dashboard:

| Tab | What you can do |
|---|---|
| **Data** | Page, sort and search the rows. Click a column for its stats and a chart of the outcome rate across its values, against the overall average, so you can see where the outcome concentrates. |
| **Findings** | Every finding in plain English: what it means, why it matters, what ATLAS suggests, what the fix does. Accept, justify or dismiss each one with your reason, then apply your decisions as a new mission version. |
| **Models** | ATLAS's read of your data (size, positives, curved effects, wide categories) and a fit rating for each model type. Tick the ones you want, train, then compare: best per type, gain over the baseline, and whether the gap to the best is real or a tie. Lock your pick to score it once on the sealed holdout. |
| **Variables and weights** | Turn variables on or off, switch ATLAS-built "days since" date variables on or off, and see what each trained model relies on: shuffle importance for every model, and signed weights for logistic regression. |

![Data tab](docs/workbench-data.png)
![Models tab](docs/workbench-models.png)

The same things from the terminal: `atlas explain`, `atlas models --use`, `atlas variables --drop/--keep/--date-features`,
`atlas compare <run>`, `atlas weights <run>`.

## Measured results

From `atlas demo` (seed 7, 35,968 synthetic rows, 3.77% positive rate) on a 2-vCPU cloud sandbox, Python 3.13,
scikit-learn 1.10.0. Same code and seed give the same numbers. Intervals are 95% entity-bootstrap intervals
(200 resamples of whole subscribers).

| What was measured | Result |
|---|---|
| Planted traps found by the Leakage Radar | 5 of 5 (post-outcome field, target proxy, row identifier, 356 duplicate rows, 25 future timestamps); 0 legitimate features flagged |
| Run attempted with open critical/high findings | blocked before any task was scheduled |
| Validation average precision, best logistic (C=0.01) | 0.1698 (0.1365 to 0.2311) |
| Validation average precision, prior baseline | 0.0383 |
| Paired improvement over baseline, validation | +0.1315 (0.0983 to 0.1919) |
| **Locked holdout** average precision, selected model | **0.1318** (0.1018 to 0.1758), baseline 0.0336 |
| **Locked holdout** paired improvement / ROC AUC / Brier | +0.0981 (0.0680 to 0.1393) / 0.7619 / 0.0309 (baseline 0.0325) |
| Holdout reads refused | 2 of 2 (a trial task before the lock, a second look after the final test) |
| Reproduction of the selected trial | exact: same dataset, split and feature-plan hashes, identical validation predictions, metric differences 0.0 |
| Leakage ablation, validation AP | leak kept in: 0.9096; leak excluded: 0.1694 ([`scripts/leakage_ablation.py`](scripts/leakage_ablation.py)) |
| Tests | 100 passing in about 45 s, including a real worker process killed mid-trial (exit 137) and recovered with no duplicate result |
| Full demo wall time | about 28 s |

The holdout score is lower than validation. That is expected and reported as-is: four candidates were compared on
validation (selection bias), and the synthetic data shifts prices from October onward, inside the holdout window.
The leakage ablation shows why the gate exists: keeping `save_desk_contact_30d` makes a churn model look
near-perfect on validation while learning nothing usable at prediction time.

## What the demo does

```
python -m atlas.cli demo
```

1. Generates the synthetic subscriber dataset with planted traps ([data dictionary](docs/DATA_DICTIONARY.md)).
2. Ingests it: SHA-256 fingerprint, immutable raw artifact, parser config recorded.
3. Creates mission contract v1 from a deterministic template (no LLM).
4. Investigates: full-scope profile, quality checks, Leakage Radar.
5. Tries to start a run: **blocked** by the critical and high findings.
6. Records attributed decisions (accept, justify) and derives mission v2: three columns excluded and a new,
   deduplicated dataset version. The original version is never edited.
7. Re-investigates v2. Prior justifications carry forward with an audit record.
8. Starts the run: gate passes, plan validated against budget and allowlist, approved, tasks queued.
9. A separate worker process runs the split, a prior baseline and four logistic trials, then the evaluation.
10. Shows that a direct holdout read is refused and recorded.
11. Locks the selection and evaluates once on the holdout; a second look is refused.
12. Reproduces the selected trial from its manifest and compares hashes, predictions and metrics.

It ends with a Markdown run report in `reports/`. The demo works from any directory: the worker process is
handed the caller's absolute storage paths, so it always opens the same ledger as the command that started it. Then `python -m atlas.cli serve` opens the command center at
http://127.0.0.1:8000 with the same run.

## Architecture

```mermaid
flowchart LR
  UI[Command center<br/>static page + SSE] --> API[FastAPI<br/>schemas, errors, SSE replay]
  CLI[atlas CLI] --> SVC
  API --> SVC[Atlas service<br/>commands, gates, versioning]
  SVC --> POL{Gates and plan validator<br/>findings, budget, allowlist,<br/>autonomy mode}
  POL -- blocked --> EV[(Event outbox)]
  POL --> Q[Task queue<br/>leases, heartbeats, CAS]
  Q --> W[Worker process<br/>split, trial, evaluate, final_test]
  W --> ART[(Content-addressed<br/>artifacts)]
  W --> DB[(SQLite ledger<br/>runs, tasks, trials, metrics,<br/>findings, decisions)]
  W --> EV
  DB --> UI
  EV --> UI
  HO[[Protected holdout]] -. only final_test under a lock .-> W
```

| Guarantee | How |
|---|---|
| No training on leaked columns | Leakage findings above medium block the run until dispositioned; an accepted exclusion must be applied as a new mission version |
| Holdout stays unbiased | Separate artifact; `open_holdout` needs a final-test task, a selection lock and an unused lock; every refusal is audited ([ADR 0002](docs/adr/0002-protected-holdout-protocol.md)) |
| Preprocessing never sees validation rows | Fitted inside each fold as part of the model pipeline; the fitted transformer ships in the model package |
| A recommendation means something | Paired entity bootstrap against the baseline on identical rows; lower bound must clear the contract ([ADR 0004](docs/adr/0004-evidence-gated-recommendation.md)) |
| A crash cannot fake or duplicate a result | Artifacts, trial, metrics, events and task state commit in one transaction behind a lease compare-and-set ([ADR 0003](docs/adr/0003-sqlite-ledger-content-addressed-artifacts.md)) |
| Nothing is edited in place | Datasets, missions, plans and splits are versioned; derived data has lineage edges to its source |
| Every number has a source | Metrics carry a written definition, scope, sample and positive counts; undefined values are null, not 0 |
| Only allowlisted code runs | Four adapters (baseline, logistic, random forest, gradient boosting) with strict parameter schemas; joblib loading limited to model packages produced by ATLAS tasks |
| Raw data stays local | Settings refuse external raw-data transfer and non-localhost binding, so rows are only ever visible on your own machine (the Data tab pages through them; `ATLAS_SHOW_ROWS=false` turns that off); stored row-level artifacts are never served |

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
python -m atlas.cli demo        # full Phase 0-2 slice, about 30 s on a 2-vCPU machine
python -m pytest                # 100 tests
python -m atlas.cli serve       # command center on http://127.0.0.1:8000
```

Your own data: see [Use it on your own data](#use-it-on-your-own-data). The demo, step by step:

```bash
atlas generate --out datasets/demo/telecom_churn.csv
atlas ingest datasets/demo/telecom_churn.csv               # prints the dataset version id
atlas mission --dataset <dsv_id>                           # prints the mission version id
atlas investigate <msv_id>
atlas resolve <finding_id> --status accepted --rationale "post-outcome field"
atlas apply <msv_id>                                       # new mission version from accepted findings
atlas investigate <msv_v2_id>
atlas run <msv_v2_id> --approve --work                     # gated start, out-of-process worker
atlas lock <run_id> --work                                 # freeze the selection, one holdout evaluation
atlas reproduce <trial_id>
atlas report <run_id> --out reports/run.md
```

Settings come from environment variables (see [`.env.example`](.env.example) and
[`config/policy.example.toml`](config/policy.example.toml)); invalid or unsafe values stop startup.

## API

| Endpoint | Behavior |
|---|---|
| `POST /api/v1/projects`, `GET /api/v1/projects/{id}` | Create a project; read missions, datasets and runs |
| `POST /api/v1/datasets` | Multipart upload; size, name and format checks; nothing registered on failure |
| `POST /api/v1/missions`, `GET /api/v1/missions/{id}` | Versioned mission contracts (strict schema) |
| `POST /api/v1/missions/{id}/investigate` | Profile, quality checks, Leakage Radar |
| `GET /api/v1/missions/{id}/findings`, `POST /api/v1/findings/{id}/disposition` | Findings and attributed, final dispositions |
| `POST /api/v1/missions/{id}/versions` | Next mission version from accepted findings |
| `POST /api/v1/runs` (`Idempotency-Key`), `GET /api/v1/runs/{id}` | Gated start; snapshot with tasks, trials, evaluation |
| `POST /api/v1/runs/{id}/approve`, `/cancel`, `/selection` | Plan approval, idempotent cancel, selection lock |
| `GET /api/v1/trials/{id}`, `POST /api/v1/trials/{id}/reproduce` | Trial metrics and manifest; queue a reproduction |
| `GET /api/v1/projects/{id}/events` | Server-Sent Events; resume with `Last-Event-ID` or `?after=` |
| `GET /api/v1/artifacts/{id}`, `/content` | Manifest with lineage; content only for aggregate JSON artifacts |

Interactive docs at `/api/docs` while the server runs.

## Layout

```
atlas/contracts/          typed schemas: mission, findings, metrics, events (extra keys forbidden)
atlas/metadata/           SQLite store and numbered migrations
atlas/coordinator/        run/task state machines, plan builder and validator, leased task queue, event outbox
atlas/data_engine/        synthetic generator, ingestion, profiler, quality checks, Leakage Radar, splits
atlas/feature_engine/     declarative feature plans compiled into fold-safe pipelines
atlas/experiment_engine/  allowlisted adapters, task handlers, worker loop
atlas/evaluation/         metric definitions, entity bootstrap, comparison, protected holdout
atlas/evidence/           content-addressed artifacts, reproducibility, run report
atlas/service.py          the command layer the CLI and API share
apps/api/                 FastAPI app      apps/worker/  worker process      apps/web/  command center
config/                   mission template, policy defaults      docs/  spec, ADRs, data dictionary, benchmarks
tests/                    unit, invariants, integration, security
```

## Roadmap

| Phase | Scope | Status |
|---|---|---|
| 0 Foundations | Settings, contracts, metadata, artifacts, state machines, events, CI | **done** |
| 1 Data investigation | Ingestion, profiler, quality checks, synthetic generator, Leakage Radar | **done** (command center shows findings; a full Data Observatory UI is planned) |
| 2 First ML vertical slice | Splits, baseline, logistic, metrics, packages, manifests, reproduction | **done**, plus the Phase 5 locked holdout protocol |
| 3 Mission control | Guided contract wizard, React shell, pause/resume | partly: leases, cancel, crash recovery and SSE replay are in; wizard and React shell planned |
| 4 Agent council | Typed LLM proposals through the plan validator, fake provider | planned |
| 5 Experiment lab | Tree models, bounded search, Model Arena | partly: random forest and gradient boosting, user-picked models with data-based advice, per-type paired comparison, weights; wider search planned |
| 6 to 8 | Registry, local deployment, monitoring, flagship UI | planned |

## Limitations

- Synthetic data only. Nothing here measures real retention or the effect of any intervention; a churn score ranks
  risk and makes no causal claim.
- Binary classification only, two model families. No operating threshold is chosen yet (that needs the
  Explainability phase), so results are ranking metrics.
- Raw datetime columns are dropped from features rather than converted into prediction-time-safe derived features.
- Single local user, no authentication; the server refuses to bind beyond localhost for that reason.
- Joblib model packages are trusted only because ATLAS produced them; hash checks detect tampering but are not a
  sandbox.
- Timings are from one 2-vCPU machine with SQLite and say nothing about scale.
