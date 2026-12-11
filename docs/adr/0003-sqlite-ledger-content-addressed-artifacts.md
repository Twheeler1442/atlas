# ADR 0003: SQLite run ledger plus content-addressed artifacts, committed in one transaction

**Status:** accepted

**Context.** A result is only trustworthy if the metadata that describes it and the bytes it refers to can never
disagree, including after a crash halfway through a trial.

**Decision.** Metadata (runs, tasks, trials, metrics, findings, decisions, events) lives in SQLite (WAL, foreign
keys, numbered migrations). Bytes live at `artifacts/sha256/<aa>/<hash>`, a path derived only from the hash; every
read re-hashes. A worker computes outside any transaction, then commits artifact rows, trial row, metrics, events
and the task's `succeeded` state in one `BEGIN IMMEDIATE` transaction guarded by a compare-and-set on its lease.
Events are written in the same transaction (an outbox), so the stream and the tables cannot diverge.

**Consequences.** A killed worker leaves no partial result; its lease expires and the task re-runs (the integration
test kills a real process with exit code 137 and checks exactly one trial per task). A lost lease cannot commit.
Single-writer SQLite is enough for one workstation; PostgreSQL is the documented path when concurrent writers appear.
Model packages use joblib, so loading is restricted to `model_package` artifacts whose producer is an ATLAS trial
or final-test task; uploads can never be deserialized as code.
