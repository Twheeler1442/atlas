-- ATLAS metadata schema, version 1.
-- Binary payloads never live here: they are content-addressed files referenced by artifacts.content_hash.
-- Timestamps are UTC ISO-8601 strings.

CREATE TABLE projects (
  id TEXT PRIMARY KEY,
  owner TEXT NOT NULL,
  name TEXT NOT NULL UNIQUE,
  created_at TEXT NOT NULL,
  archived_at TEXT
);

CREATE TABLE artifacts (
  id TEXT PRIMARY KEY,
  project_id TEXT NOT NULL REFERENCES projects(id),
  run_id TEXT,
  producer_task TEXT,
  type TEXT NOT NULL,
  schema_version INTEGER NOT NULL,
  content_hash TEXT NOT NULL,
  size_bytes INTEGER NOT NULL,
  sensitivity TEXT NOT NULL CHECK (sensitivity IN ('local_only', 'internal', 'aggregate')),
  media_type TEXT NOT NULL,
  meta_json TEXT NOT NULL DEFAULT '{}',
  created_at TEXT NOT NULL
);
CREATE INDEX ix_artifacts_project ON artifacts(project_id, type);

CREATE TABLE artifact_edges (
  input_id TEXT NOT NULL REFERENCES artifacts(id),
  output_id TEXT NOT NULL REFERENCES artifacts(id),
  relationship TEXT NOT NULL,
  PRIMARY KEY (input_id, output_id, relationship)
);

CREATE TABLE datasets (
  id TEXT PRIMARY KEY,
  project_id TEXT NOT NULL REFERENCES projects(id),
  logical_name TEXT NOT NULL,
  source_type TEXT NOT NULL,
  created_at TEXT NOT NULL,
  UNIQUE (project_id, logical_name)
);

CREATE TABLE dataset_versions (
  id TEXT PRIMARY KEY,
  dataset_id TEXT NOT NULL REFERENCES datasets(id),
  project_id TEXT NOT NULL REFERENCES projects(id),
  content_hash TEXT NOT NULL,
  source_artifact_id TEXT NOT NULL REFERENCES artifacts(id),
  filename TEXT NOT NULL,
  format TEXT NOT NULL,
  n_rows INTEGER NOT NULL,
  n_columns INTEGER NOT NULL,
  schema_json TEXT NOT NULL,
  parser_json TEXT NOT NULL,
  created_at TEXT NOT NULL,
  UNIQUE (project_id, content_hash)
);

CREATE TABLE profiles (
  id TEXT PRIMARY KEY,
  dataset_version_id TEXT NOT NULL REFERENCES dataset_versions(id),
  mission_version_id TEXT,
  artifact_id TEXT NOT NULL REFERENCES artifacts(id),
  created_at TEXT NOT NULL
);

CREATE TABLE missions (
  id TEXT PRIMARY KEY,
  project_id TEXT NOT NULL REFERENCES projects(id),
  name TEXT NOT NULL,
  current_version INTEGER NOT NULL,
  status TEXT NOT NULL,
  UNIQUE (project_id, name)
);

CREATE TABLE mission_versions (
  id TEXT PRIMARY KEY,
  mission_id TEXT NOT NULL REFERENCES missions(id),
  version INTEGER NOT NULL,
  dataset_version_id TEXT NOT NULL REFERENCES dataset_versions(id),
  contract_json TEXT NOT NULL,
  contract_hash TEXT NOT NULL,
  change_reason TEXT NOT NULL,
  created_by TEXT NOT NULL,
  created_at TEXT NOT NULL,
  UNIQUE (mission_id, version)
);

CREATE TABLE findings (
  id TEXT PRIMARY KEY,
  project_id TEXT NOT NULL REFERENCES projects(id),
  dataset_version_id TEXT NOT NULL REFERENCES dataset_versions(id),
  mission_version_id TEXT REFERENCES mission_versions(id),
  agent_role TEXT NOT NULL,
  check_name TEXT NOT NULL,
  severity TEXT NOT NULL,
  status TEXT NOT NULL,
  summary TEXT NOT NULL,
  finding_json TEXT NOT NULL,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);
CREATE INDEX ix_findings_dataset ON findings(dataset_version_id, status);

CREATE TABLE decisions (
  id TEXT PRIMARY KEY,
  project_id TEXT NOT NULL REFERENCES projects(id),
  run_id TEXT,
  actor TEXT NOT NULL,
  action TEXT NOT NULL,
  scope_json TEXT NOT NULL,
  evidence_ids_json TEXT NOT NULL,
  policy_outcome TEXT NOT NULL CHECK (policy_outcome IN ('allowed', 'denied')),
  rationale TEXT NOT NULL,
  created_at TEXT NOT NULL
);

CREATE TABLE runs (
  id TEXT PRIMARY KEY,
  project_id TEXT NOT NULL REFERENCES projects(id),
  mission_version_id TEXT NOT NULL REFERENCES mission_versions(id),
  plan_id TEXT,
  state TEXT NOT NULL,
  budget_json TEXT NOT NULL,
  idempotency_key TEXT UNIQUE,
  outcome TEXT,
  created_at TEXT NOT NULL,
  started_at TEXT,
  finished_at TEXT
);

CREATE TABLE plans (
  id TEXT PRIMARY KEY,
  run_id TEXT NOT NULL REFERENCES runs(id),
  version INTEGER NOT NULL,
  config_json TEXT NOT NULL,
  config_hash TEXT NOT NULL,
  status TEXT NOT NULL,
  proposed_by TEXT NOT NULL,
  created_at TEXT NOT NULL,
  UNIQUE (run_id, version)
);

CREATE TABLE tasks (
  id TEXT PRIMARY KEY,
  run_id TEXT NOT NULL REFERENCES runs(id),
  plan_id TEXT NOT NULL REFERENCES plans(id),
  kind TEXT NOT NULL,
  name TEXT NOT NULL,
  spec_json TEXT NOT NULL,
  deps_json TEXT NOT NULL,
  state TEXT NOT NULL,
  attempt INTEGER NOT NULL DEFAULT 0,
  max_attempts INTEGER NOT NULL,
  lease_owner TEXT,
  lease_until REAL,
  heartbeat_at REAL,
  error TEXT,
  result_json TEXT,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL,
  UNIQUE (run_id, name)
);
CREATE INDEX ix_tasks_run_state ON tasks(run_id, state);

CREATE TABLE splits (
  id TEXT PRIMARY KEY,
  project_id TEXT NOT NULL REFERENCES projects(id),
  dataset_version_id TEXT NOT NULL REFERENCES dataset_versions(id),
  mission_version_id TEXT NOT NULL REFERENCES mission_versions(id),
  strategy TEXT NOT NULL,
  seed INTEGER NOT NULL,
  scope_hash TEXT NOT NULL,
  manifest_artifact_id TEXT NOT NULL REFERENCES artifacts(id),
  indices_artifact_id TEXT NOT NULL REFERENCES artifacts(id),
  holdout_artifact_id TEXT NOT NULL REFERENCES artifacts(id),
  created_at TEXT NOT NULL,
  UNIQUE (mission_version_id, scope_hash)
);

CREATE TABLE trials (
  id TEXT PRIMARY KEY,
  run_id TEXT NOT NULL REFERENCES runs(id),
  task_id TEXT REFERENCES tasks(id),
  trial_key TEXT NOT NULL UNIQUE,
  split_id TEXT NOT NULL REFERENCES splits(id),
  feature_plan_hash TEXT NOT NULL,
  adapter TEXT NOT NULL,
  params_json TEXT NOT NULL,
  seed INTEGER NOT NULL,
  status TEXT NOT NULL,
  duration_s REAL,
  manifest_artifact_id TEXT REFERENCES artifacts(id),
  model_artifact_id TEXT REFERENCES artifacts(id),
  predictions_artifact_id TEXT REFERENCES artifacts(id),
  reproduces_trial_id TEXT REFERENCES trials(id),
  created_at TEXT NOT NULL
);

CREATE TABLE metrics (
  id TEXT PRIMARY KEY,
  trial_id TEXT NOT NULL REFERENCES trials(id),
  name TEXT NOT NULL,
  definition TEXT NOT NULL,
  value REAL,
  scope TEXT NOT NULL,
  fold INTEGER,
  sample_count INTEGER NOT NULL,
  positive_count INTEGER NOT NULL,
  ci_low REAL,
  ci_high REAL,
  ci_method TEXT,
  note TEXT
);
CREATE INDEX ix_metrics_trial ON metrics(trial_id, scope, name);

CREATE TABLE selection_locks (
  id TEXT PRIMARY KEY,
  run_id TEXT NOT NULL UNIQUE REFERENCES runs(id),
  trial_id TEXT NOT NULL REFERENCES trials(id),
  protocol_json TEXT NOT NULL,
  protocol_hash TEXT NOT NULL,
  actor TEXT NOT NULL,
  created_at TEXT NOT NULL,
  final_evaluated_at TEXT,
  final_trial_id TEXT REFERENCES trials(id)
);

CREATE TABLE events (
  id TEXT PRIMARY KEY,
  project_id TEXT NOT NULL REFERENCES projects(id),
  run_id TEXT,
  sequence INTEGER NOT NULL,
  kind TEXT NOT NULL,
  source TEXT NOT NULL,
  ts TEXT NOT NULL,
  correlation_id TEXT,
  payload_json TEXT NOT NULL,
  UNIQUE (project_id, sequence)
);
CREATE INDEX ix_events_run ON events(run_id, sequence);
