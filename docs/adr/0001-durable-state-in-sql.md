# ADR 0001: Durable state in plain SQL tables, not in memory or a framework checkpoint

**Status:** accepted

**Context.** A workflow can be interrupted at any step: worker crash, deploy, timeout. Resuming must not repeat work that already had effects, and an auditor must be able to reconstruct exactly what happened.

**Decision.** Store runs, task attempts, tool events, artifacts, approvals and the export ledger as rows in relational tables (SQLite in WAL mode locally; the SQL is portable to PostgreSQL). A task is considered done only when its artifact and its `succeeded` status are written in one transaction. Resume skips any task with a succeeded row and reloads its artifact.

**Consequences.** Recovery logic is inspectable with SQL. The cost is writing the state machine ourselves instead of using a framework's opaque checkpoint; the gain is that the audit trail and the recovery mechanism are the same data.
