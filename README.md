# ATLAS: check data for leakage, compare prediction models, export the evidence

ATLAS takes a CSV or Parquet file and a yes/no question about it (will this customer cancel in the next 30 days?),
finds the columns that would give the answer away, compares models against a simple baseline on later records it
has kept sealed, and ends with a decision you can defend: which model, how much better than the baseline, how sure,
and what to do next. Everything runs on a machine you control.

<p>
<a href="https://codespaces.new/Twheeler1442/atlas?quickstart=1"><img alt="Open in Codespaces" src="https://img.shields.io/badge/%E2%96%B6%20Open%20in%20Codespaces-1A355E?style=for-the-badge&logo=github&logoColor=white"></a>
<a href="docs/RUN_PRIVATELY.md"><img alt="Run on your computer" src="https://img.shields.io/badge/Run%20on%20your%20computer-BF8400?style=for-the-badge&logo=python&logoColor=white"></a>
<a href="#measured-results"><img alt="See the results" src="https://img.shields.io/badge/See%20the%20results-576674?style=for-the-badge&logo=readthedocs&logoColor=white"></a>
</p>

| Where | What happens |
|---|---|
| **On your computer** | Python 3.11+, then `pip install -e "."` and `python -m atlas.cli serve`, and open <http://127.0.0.1:8000>. Step-by-step for Windows, macOS and Linux, with what you should see after each step: [docs/RUN_PRIVATELY.md](docs/RUN_PRIVATELY.md). |
| **In a GitHub Codespace** | **Open in Codespaces** runs ATLAS remotely in your own GitHub account (2 to 3 minutes the first time, on your free Codespaces hours) and forwards port 8000 to a preview tab. Uploaded files are stored in that Codespace, not on your computer. For a full browser tab, open the **Ports** tab and click the globe next to *ATLAS command center*. If the page isn't up, run `bash .devcontainer/start.sh` in its terminal. This is a developer workspace, not a hosted web app. |
| **From your phone or another laptop** | Keep ATLAS on one host and reach it over a private Tailscale network: [Private remote access](docs/RUN_PRIVATELY.md#private-remote-access). Never expose port 8000 to the internet; this release has no sign-in. |

![ATLAS overview: the next decision, the goal, this version's changes and the run](docs/command-center.png)

## A first run, in the browser

No terminal and no copied IDs. The header shows where ATLAS is running (**This computer** or **Codespace**), and the
stepper (File, Goal, Checks, Models, Final test) always shows the next decision.

| Step | What runs automatically | What needs you |
|---|---|---|
| **File** | **New analysis → Choose a file**, or **Try an example**. Name, size, format and header checks; a ten-row preview with each column's type, missing values and distinct counts; exact duplicate rows and repeat uploads flagged. Nothing is trained. | Discard the file if it is the wrong one. |
| **Goal** | Suggests the outcome, the ID column and the prediction date, and says which clues suggested each (two values and an outcome-like name; repeated IDs; distinct dates). | Confirm which value means yes, how far ahead the outcome is measured, how to test (later dates, by ID, or random), and which model types to try. |
| **Checks** | Profile, quality checks and the Leakage Radar; the split preview with every date window, fold and gap; files that cannot be split (one date, say) fail here with a repair message. | Decide what blocks training with action buttons (**Exclude column**, **Remove duplicates**, **Group by ID**, **Keep with reason**). Pending fixes are listed separately; **Apply and recheck** saves a new version and repeats every check. |
| **Models** | Advice from the training rows only (size, positives, curved effects, wide categories); training of the models you picked against a baseline; a comparison that says whether the best model is clearly ahead or tied; a capacity table (if you can act on the top 100, how many hits). | Pick models. Approve the one-time final test, or override ATLAS's pick with a written reason. If nothing beats the baseline, the default is **Save findings**, not a lock. |
| **Final test** | Refits the locked model and scores it once on rows it has never seen; records if those rows were already used by another run. | Download the report (Markdown) or the aggregate export (JSON, no raw rows). |

The **Data** tab pages, sorts and searches rows and charts each column's outcome rate against the training average;
clicking a bar filters the rows behind it. **Variables and weights** shows how each variable is prepared, switches
variables and ATLAS-built "days since" date variables on or off, and shows what each model relies on. **Pipeline**
has the task graph (keyboard accessible), a task list, the inspector and the live event stream.

## Measured results

From `atlas demo` (seed 7, 35,968 synthetic rows, 3.77% positive rate) on a 2-vCPU cloud sandbox, Python 3.13,
scikit-learn 1.10.0. Same code and seed give the same numbers. Intervals are 95% entity-bootstrap intervals (200
resamples of whole subscribers).

**The answer first.** On the 5,918 final-test rows the model never saw, the selected logistic regression scored
**0.1318** average precision (0.1018 to 0.1758) against the baseline's **0.0336**: a paired gain of **+0.0981**
(0.0680 to 0.1393), ROC AUC 0.7619, Brier 0.0309 (baseline 0.0325). That is the estimate to quote. It describes
synthetic data; what it would mean on yours depends on your data, timing and intended use.

| How it got there | Result |
|---|---|
| Planted traps found by the Leakage Radar | 5 of 5 (post-outcome field, target proxy, row identifier, 356 duplicate rows, 25 future timestamps); 0 legitimate features flagged |
| First run attempt | blocked before any task was scheduled, because a termination date would reveal the answer |
| Versioned fix | 35,968 → 35,612 rows; `termination_date`, `save_desk_contact_30d`, `record_id` excluded; original file untouched |
| Model selection history (validation) | logistic regression 0.1698 (0.1365 to 0.2311) vs baseline 0.0383; paired gain +0.1315 (0.0983 to 0.1919) |
| Final-test reads refused | 2 of 2 (a trial task before the lock, a second look after the final test) |
| Reproduction of the selected trial | exact: same dataset, split and feature-plan hashes, identical validation predictions |
| Leakage ablation, validation AP | leak kept in: 0.9096; leak excluded: 0.1694 ([`scripts/leakage_ablation.py`](scripts/leakage_ablation.py)) |
| Tests | 111 Python tests plus 7 browser tests (real server, real worker, Chromium at 390 and 1,440 px) |

The final score is lower than validation. That is expected: several candidates were compared on validation
(selection bias), and the synthetic data shifts prices inside the final-test window. The ablation shows why the gate
exists: keeping `save_desk_contact_30d` makes a model look near-perfect while learning nothing usable at prediction
time.

## What protects the conclusion

| Guarantee | How |
|---|---|
| No training on leaked columns | Critical and high findings block training until decided; an accepted fix must be applied as a new version, and the server's one readiness check refuses to train while any fix is pending |
| Final-test rows cannot steer anything before the lock | Model advice and the Data tab's outcome rates read training rows only; validation and final-test outcomes show as *sealed* in row views until used; a test flips every final-test label and requires identical advice and charts |
| The final test is used once, on purpose | Separate artifact; reads need a final-test task, a selection lock and an unused lock; overriding ATLAS's pick needs a written reason, recorded with the metric and recommendation; reuse of the same final rows by another run is recorded and shown ([ADR 0002](docs/adr/0002-protected-holdout-protocol.md)) |
| A recommendation means something | Paired entity bootstrap against the baseline on identical rows; the lower bound must clear the contract, otherwise the answer is "no recommendation" ([ADR 0004](docs/adr/0004-evidence-gated-recommendation.md)) |
| Preprocessing never sees validation rows | Fitted inside each fold as part of the model pipeline; the fitted transformer ships in the model package |
| One job at a time, no duplicates | A second run of the same version is refused while one is active; a page refresh restores the selection from the URL and starts nothing |
| A crash cannot fake or duplicate a result | Artifacts, trial, metrics, events and task state commit in one transaction behind a lease compare-and-set ([ADR 0003](docs/adr/0003-sqlite-ledger-content-addressed-artifacts.md)) |
| Nothing is edited in place | Datasets, missions, plans and splits are versioned; derived data has lineage to its source; reports name the original file |
| What the screen shows is what you selected | One selection (project, version, run) drives every view; responses that arrive after the selection changed are dropped; reproductions stay attached to the run they check |
| Only allowlisted code runs | Four adapters (baseline, logistic regression, random forest, gradient boosting) with strict parameter schemas; joblib loading limited to model packages ATLAS produced |
| Raw data stays local | Non-localhost binding and external raw-data transfer are refused; rows are visible only on the machine running ATLAS (`ATLAS_SHOW_ROWS=false` turns the row view off); exports carry aggregates only |

## What ATLAS can and can't do (0.3.0)

- **Yes/no outcomes only.** No regression, multi-class or forecasting.
- **Needs an ID column and a prediction-date column.** Files with no usable dates should use a group or random
  split; a file that cannot be split stops at Checks with a repair message.
- **Models:** a prior baseline, logistic regression, random forest and gradient boosting, each with a small fixed
  search. Weights with direction for logistic regression; shuffle importance for every model.
- **Files:** CSV (UTF-8, one header row) and Parquet up to 200 MB, 5 million rows, 2,000 columns by default. Excel is
  not supported yet.
- **One user, one machine.** No sign-in, accounts or shared hosting. Codespaces and Tailscale are ways to reach your
  own instance, not a hosted service; see the [scaling roadmap](docs/RUN_PRIVATELY.md#scaling-roadmap).
- **Measured on synthetic data.** The benchmark numbers above describe the generator's data. ATLAS supports your own
  files, but how well a model does on them is a property of your data.
- **Ranking, not decisions.** No operating threshold is chosen; the capacity table shows precision and recall at
  fixed list sizes on validation. No causal claims.
- **Trust in model packages** comes from ATLAS having produced them; hash checks detect tampering but are not a
  sandbox. Timings come from one 2-vCPU machine and say nothing about scale.

## From a terminal

The browser path and the CLI share the same code (`atlas/start.py`, `atlas/analysis.py`, `atlas/service.py`).

```bash
pip install -e ".[dev]"
atlas start data/customers.csv                     # preview and suggested columns; nothing is registered
atlas start data/customers.csv --target cancelled --id customer_id --date as_of
atlas explain latest                               # every finding in plain English
atlas resolve <finding id> --status accepted --rationale "only known after cancellation"
atlas apply latest                                 # new version with your fixes, checked again
atlas models latest --use logistic gradient_boosting
atlas run latest --approve --work
atlas compare latest                               # best per model type, and whether it is really ahead
atlas lock latest --work                           # one-time final test of ATLAS's pick
atlas report latest --out reports/customers.md
```

`latest` means the newest mission version or run; every command also takes a full ID. Flags and limits:
[`data/README.md`](data/README.md). Settings come from environment variables (see [`.env.example`](.env.example)
and [`config/policy.example.toml`](config/policy.example.toml)); invalid or unsafe values stop startup.

### What the demo does

`python -m atlas.cli demo` generates synthetic subscriber data with planted traps
([data dictionary](docs/DATA_DICTIONARY.md)), ingests and fingerprints it, writes mission v1, investigates, tries to
train and is **blocked**, records attributed decisions, derives v2 (three columns excluded, a deduplicated dataset
version), trains a baseline and four logistic trials in a separate worker process, shows a refused final-test
read, locks the selection and scores the final test once (a second look is refused), reproduces the selected trial
from its manifest, and writes a report to `reports/`. It takes about 30 seconds on 2 vCPUs.

## Architecture

```mermaid
flowchart LR
  UI[Command center<br/>one state store, URL state, SSE] --> API[FastAPI<br/>schemas, errors, SSE replay]
  CLI[atlas CLI] --> SVC
  API --> SVC[Atlas service<br/>commands, readiness, versioning]
  SVC --> POL{Gates and plan validator<br/>findings, pending fixes,<br/>budget, allowlist}
  POL -- blocked --> EV[(Event outbox)]
  POL --> Q[Task queue<br/>leases, heartbeats, CAS]
  Q --> W[Worker process<br/>split, trial, evaluate, final_test]
  W --> ART[(Content-addressed<br/>artifacts)]
  W --> DB[(SQLite ledger<br/>runs, tasks, trials, metrics,<br/>findings, decisions)]
  W --> EV
  DB --> UI
  EV --> UI
  HO[[Sealed final-test rows]] -. only final_test under a lock .-> W
```

## API

| Endpoint | Behavior |
|---|---|
| `POST /api/v1/analyses/upload`, `/analyses/sample`, `GET /api/v1/datasets/{id}/preview` | New project from a file or the practice file; preview, column types and explained suggestions |
| `POST /api/v1/analyses` | Mission v1 from the confirmed goal, investigated at once; returns readiness |
| `GET /api/v1/missions/{id}/readiness` | The one server answer to "can I train, and what is next": blocking findings, pending fixes, active run |
| `GET /api/v1/missions/{id}/split`, `/changes`, `/advice`, `/variables` | Split preview with gaps; before/after for this version; model advice (training rows only); variables |
| `GET /api/v1/datasets/{id}/columns`, `/rows` | Column charts (training-row outcome rates); paged rows with filters, split roles and sealed outcomes |
| `GET /api/v1/missions/{id}/findings`, `POST /api/v1/findings/{id}/disposition` | Findings with plain-English explanations; attributed decisions |
| `POST /api/v1/missions/{id}/versions`, `/revise` | Apply accepted fixes (and recheck); change models or variables |
| `POST /api/v1/missions/{id}/train` | Readiness-gated start that launches a worker; refuses a second active run |
| `GET /api/v1/runs/{id}`, `POST /runs/{id}/selection`, `/cancel` | Snapshot (evaluation, model choice, final test, final-row reuse); lock (override needs a reason); cancel |
| `GET /api/v1/runs/{id}/report`, `/export`, `/weights`; `GET /api/v1/trials/{id}/capacity` | Report and aggregate export as downloads; what models rely on; precision and recall at list sizes |
| `POST /api/v1/trials/{id}/reproduce`, `POST /api/v1/projects/{id}/archive` | Reproduce a trial (linked to its run); discard a project |
| `GET /api/v1/projects/{id}/events`, `GET /api/v1/health` | Server-Sent Events with replay; health, version and where ATLAS is running |

Interactive docs at `/api/docs` while the server runs.

## Layout

```
atlas/contracts/          typed schemas: mission, findings, metrics, events (extra keys forbidden)
atlas/metadata/           SQLite store and numbered migrations
atlas/coordinator/        run/task state machines, plan builder and validator, leased task queue, event outbox
atlas/data_engine/        ingestion, profiler, checks, Leakage Radar, splits, data views (explore.py)
atlas/feature_engine/     declarative feature plans compiled into fold-safe pipelines, date features
atlas/experiment_engine/  allowlisted adapters, task handlers, worker loop
atlas/evaluation/         metrics, entity bootstrap, comparison, protected final test, weights
atlas/evidence/           content-addressed artifacts, reproducibility, run report
atlas/service.py          the command layer the CLI and API share (gates, readiness, versioning)
atlas/analysis.py         the browser's guided path (upload, preview, confirm, capacity, export)
atlas/start.py            column suggestions and contract building, shared by CLI and browser
atlas/model_advice.py     model descriptions, advice and the per-type verdict; atlas/explain.py: finding text
apps/api/  FastAPI app    apps/worker/  worker process    apps/web/  command center (one script, one store)
tests/                    unit, invariants, integration, security, browser (Playwright)
```

## Development

```bash
pip install -e ".[dev]"
python -m pytest                                   # browser tests skip unless Playwright is installed
pip install playwright && python -m playwright install chromium
python -m pytest tests/browser                     # release path, out-of-order switching, 390/1440 px, keyboard
```

CI runs lint, format, the Python suite and the demo in one job and the browser suite in another.

## Roadmap

| Phase | Scope | Status |
|---|---|---|
| 0 Foundations | Settings, contracts, metadata, artifacts, state machines, events, CI | **done** |
| 1 Data investigation | Ingestion, profiler, checks, Leakage Radar, data views | **done**, with a browser Data tab and explained findings |
| 2 First ML vertical slice | Splits, baseline, logistic, metrics, packages, manifests, reproduction | **done**, plus the locked final-test protocol |
| 3 Mission control | Guided goal, stepper, readiness, pause and resume | **mostly**: New analysis flow, stepper, readiness, cancel, crash recovery and SSE replay; pause and resume planned |
| 4 Agent council | Typed LLM proposals through the plan validator | planned |
| 5 Experiment lab | Tree models, bounded search, Model Arena | **partly**: random forest, gradient boosting, advice, per-type verdict, weights, capacity table; wider search planned |
| 6 to 8 | Registry, local deployment, monitoring, hosted mode with accounts | planned ([scaling roadmap](docs/RUN_PRIVATELY.md#scaling-roadmap)) |

The earlier ATLAS v0.1 (an approval-gated workflow orchestrator) is preserved in git history at `6b207a3`; the
[master specification](docs/ATLAS_Master_Engineering_Specification.md) describes the full design.
