// ATLAS command center. Every value shown comes from the API; nothing is simulated or timed.
const $ = (id) => document.getElementById(id);
const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const num = (v, d = 4) => (v === null || v === undefined ? "not measured" : Number(v).toFixed(d));
const api = async (path) => {
  const r = await fetch(path);
  if (!r.ok) throw new Error(`${path}: ${r.status}`);
  return r.json();
};

const state = { project: null, runs: [], runId: null, snap: null, findings: [], selected: null, source: null, cursor: 0, refresh: null };

async function loadProjects() {
  const projects = await api("/api/v1/projects");
  const sel = $("project");
  sel.innerHTML = projects.map((p) => `<option value="${esc(p.id)}">${esc(p.name)}</option>`).join("") || "<option>no projects</option>";
  if (!projects.length) return;
  sel.value = projects[projects.length - 1].id;
  await selectProject(sel.value);
}

async function selectProject(pid) {
  state.project = await api(`/api/v1/projects/${pid}`);
  state.runs = state.project.runs;
  const sel = $("run");
  sel.innerHTML = state.runs.map((r) => `<option value="${esc(r.id)}">${esc(r.id.slice(4, 12))} ${esc(r.state)}${r.outcome ? " (" + esc(r.outcome) + ")" : ""}</option>`).join("") || "<option>no runs</option>";
  const preferred = state.runs.find((r) => ["completed", "evaluating", "final_test", "running"].includes(r.state) && r.outcome !== "reproduced") || state.runs[0];
  if (preferred) { sel.value = preferred.id; await selectRun(preferred.id); }
  connect(pid);
}

async function selectRun(runId) {
  state.runId = runId;
  state.selected = null;
  await refresh();
  $("events").innerHTML = "";
  state.cursor = 0;
  if (state.project) connect(state.project.id);
}

async function refresh() {
  if (!state.runId) return;
  const snap = await api(`/api/v1/runs/${state.runId}`);
  state.snap = snap;
  const mv = await api(`/api/v1/missions/${snap.run.mission_version_id}`);
  const ds = await api(`/api/v1/datasets/${mv.dataset_version_id}`);
  state.findings = await api(`/api/v1/missions/${mv.id}/findings`);
  state.mission = mv;
  state.dataset = ds;
  renderStrip(snap, mv, ds);
  renderKpis(snap, ds);
  renderFindings();
  renderGraph(snap.tasks);
  renderBoard(snap);
  renderHoldout(snap);
}

function renderStrip(snap, mv, ds) {
  $("mission").textContent = `mission: ${mv.mission_name} v${mv.version}`;
  $("mode").textContent = mv.contract.autonomy_mode;
  $("fingerprint").textContent = `dataset ${ds.content_hash.slice(0, 12)}`;
  const b = $("state");
  b.className = `badge ${snap.run.state}`;
  b.textContent = snap.run.state.replace("_", " ");
}

function kpi(k, v, n, cls = "") {
  return `<div class="kpi ${cls}"><div class="k">${esc(k)}</div><div class="v">${esc(v)}</div><div class="n">${esc(n)}</div></div>`;
}

function renderKpis(snap, ds) {
  const ev = snap.evaluation;
  const primary = state.mission.contract.metric.name;
  const blocking = state.findings.filter((f) => f.status === "open" && ["high", "critical"].includes(f.severity)).length;
  const trials = snap.tasks.filter((t) => t.kind === "trial");
  const done = trials.filter((t) => t.state === "succeeded").length;
  let best = null, base = null;
  if (ev) {
    const rec = ev.leaderboard.find((r) => r.trial_id === ev.recommended_trial_id);
    best = rec ? rec.validation[primary] : null;
    const b = ev.leaderboard.find((r) => r.trial_id === ev.baseline_trial_id);
    base = b ? b.validation[primary] : null;
  }
  const fe = snap.final_evaluation;
  $("kpis").innerHTML = [
    kpi("Rows in dataset version", ds.n_rows.toLocaleString(), `${ds.n_columns} columns`),
    kpi("Blocking findings open", blocking, `${state.findings.length} findings total`, blocking ? "warn" : "ok"),
    best ? kpi(`Recommended ${primary}`, num(best.value), `CI ${num(best.ci_low)} to ${num(best.ci_high)}`) : kpi(`Recommended ${primary}`, ev ? "none" : "not measured", ev ? "no candidate cleared the gate" : "awaiting evaluation", "na"),
    base ? kpi(`Baseline ${primary}`, num(base.value), "prior probability") : kpi(`Baseline ${primary}`, "not measured", "", "na"),
    kpi("Trials succeeded", `${done} / ${trials.length}`, `${trials.filter((t) => t.state === "failed").length} failed`),
    fe ? kpi(`Holdout ${primary}`, num(fe.selected[primary].value), `CI ${num(fe.selected[primary].ci_low)} to ${num(fe.selected[primary].ci_high)}`, "ok")
       : kpi("Holdout", snap.selection_lock ? "locked" : "sealed", snap.selection_lock ? "evaluation queued" : "no selection lock", "na"),
  ].join("");
}

function renderFindings() {
  const list = $("findings");
  $("findings-scope").textContent = state.mission ? `mission v${state.mission.version}, dataset ${state.mission.dataset_version_id}` : "";
  if (!state.findings.length) { list.innerHTML = '<li class="empty">No findings.</li>'; return; }
  list.innerHTML = state.findings.map((f, i) => `
    <li class="finding ${esc(f.severity)}" data-i="${i}" tabindex="0">
      <div class="top"><span class="sev">${esc(f.severity)}</span><span>${esc(f.check)}</span><span class="status ${esc(f.status)}">${esc(f.status)}</span></div>
      <div class="sum">${esc(f.summary)}</div>
    </li>`).join("");
  list.querySelectorAll(".finding").forEach((el) => {
    const open = () => inspectFinding(state.findings[+el.dataset.i], el);
    el.addEventListener("click", open);
    el.addEventListener("keydown", (e) => e.key === "Enter" && open());
  });
}

function renderGraph(tasks) {
  const svg = $("graph");
  const byName = Object.fromEntries(tasks.map((t) => [t.name, t]));
  const layer = {};
  const depth = (t) => layer[t.name] ?? (layer[t.name] = t.deps.length ? 1 + Math.max(...t.deps.map((d) => depth(byName[d.task]))) : 0);
  tasks.forEach(depth);
  const cols = {};
  tasks.forEach((t) => (cols[layer[t.name]] = cols[layer[t.name]] || []).push(t));
  const W = 168, H = 34, gapX = 64, gapY = 10;
  const maxRows = Math.max(1, ...Object.values(cols).map((c) => c.length));
  const height = Math.max(120, maxRows * (H + gapY) + 20);
  const pos = {};
  Object.entries(cols).forEach(([l, col]) => {
    const top = (height - col.length * (H + gapY)) / 2;
    col.forEach((t, i) => (pos[t.name] = { x: 10 + l * (W + gapX), y: top + i * (H + gapY) }));
  });
  const width = 20 + Object.keys(cols).length * (W + gapX);
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  svg.style.height = `${height}px`;
  let edges = "", nodes = "";
  tasks.forEach((t) => t.deps.forEach((d) => {
    const a = pos[d.task], b = pos[t.name];
    if (!a || !b) return;
    const x1 = a.x + W, y1 = a.y + H / 2, x2 = b.x, y2 = b.y + H / 2, mx = (x1 + x2) / 2;
    edges += `<path class="edge" d="M${x1},${y1} C${mx},${y1} ${mx},${y2} ${x2},${y2}"/>`;
  }));
  tasks.forEach((t) => {
    const p = pos[t.name];
    const sel = state.selected === `task:${t.id}` ? " sel" : "";
    nodes += `<g class="node ${esc(t.state)}${sel}" data-id="${esc(t.id)}" tabindex="0" role="button" aria-label="${esc(t.name)} ${esc(t.state)}">
      <rect x="${p.x}" y="${p.y}" width="${W}" height="${H}"/>
      <text x="${p.x + 8}" y="${p.y + 14}">${esc(t.name.replace("trial_", ""))}</text>
      <text class="st" x="${p.x + 8}" y="${p.y + 27}">${esc(t.state)} . attempt ${t.attempt}/${t.max_attempts}</text></g>`;
  });
  svg.innerHTML = edges + nodes;
  svg.querySelectorAll(".node").forEach((g) => g.addEventListener("click", () => inspectTask(tasks.find((t) => t.id === g.dataset.id))));
}

function ciBar(v, lo, hi, max) {
  if (v === null || v === undefined || !max) return "";
  const s = (x) => 4 + (102 * x) / max;
  return `<svg viewBox="0 0 110 12" aria-hidden="true">${lo !== null && lo !== undefined ? `<line class="rng" x1="${s(lo)}" x2="${s(hi)}" y1="6" y2="6"/>` : ""}<circle class="pt" cx="${s(v)}" cy="6" r="3"/></svg>`;
}

function renderBoard(snap) {
  const ev = snap.evaluation;
  const body = $("board").querySelector("tbody");
  if (!ev) { body.innerHTML = '<tr><td colspan="9" class="empty">No evaluation recorded.</td></tr>'; $("reasons").textContent = ""; return; }
  const primary = ev.primary_metric.name;
  $("primary-h").textContent = `${primary} (95% CI)`;
  $("arena-sub").textContent = `${ev.uncertainty.method}, ${ev.uncertainty.resamples} resamples`;
  const max = Math.max(...ev.leaderboard.map((r) => r.validation[primary].ci_high ?? r.validation[primary].value ?? 0)) * 1.05;
  const locked = snap.selection_lock?.trial_id;
  body.innerHTML = ev.leaderboard.map((r) => {
    const v = r.validation[primary];
    const d = r.vs_baseline;
    const gain = d === null ? "baseline" : d.error ? esc(d.error) : `${d.delta >= 0 ? "+" : ""}${num(d.delta)} [${num(d.ci_low, 3)}, ${num(d.ci_high, 3)}]`;
    const params = Object.entries(r.params).filter(([k, x]) => k !== "max_iter" && x !== null).map(([k, x]) => `${k}=${x}`).join(" ") || "-";
    const tags = [r.trial_id === ev.recommended_trial_id ? '<span class="tag rec">recommended</span>' : "", r.trial_id === ev.baseline_trial_id ? '<span class="tag base">baseline</span>' : "", r.trial_id === locked ? '<span class="tag locked">locked</span>' : ""].join(" ");
    const sel = state.selected === `trial:${r.trial_id}` ? "sel" : "";
    return `<tr class="${sel}" data-id="${esc(r.trial_id)}" tabindex="0">
      <td>${esc(r.trial_id.slice(6, 14))}</td><td>${esc(r.adapter)}</td><td>${esc(params)}</td>
      <td><div class="ci">${num(v.value)} ${ciBar(v.value, v.ci_low, v.ci_high, max)}</div></td>
      <td>${num(r.validation.roc_auc.value, 3)}</td><td>${num(r.validation.brier.value)}</td><td>${gain}</td>
      <td>${num(r.cv_primary.mean)} (${num(r.cv_primary.std, 3)})</td><td>${tags || "eligible"}</td></tr>`;
  }).join("");
  body.querySelectorAll("tr").forEach((tr) => tr.addEventListener("click", () => inspectTrial(tr.dataset.id)));
  $("reasons").textContent = [...ev.reasons, ev.caveats[0]].map((x) => x.replace(/\.$/, "")).join(". ") + ".";
}

function renderHoldout(snap) {
  const fe = snap.final_evaluation, lock = snap.selection_lock, el = $("holdout-body");
  if (!lock) { el.innerHTML = '<div class="sealed">Sealed. No selection is locked, so no task may read the holdout.</div>'; return; }
  if (!fe) { el.innerHTML = `<div class="sealed">Locked ${esc(lock.trial_id)} under protocol ${esc(lock.protocol_hash.slice(0, 16))}; evaluation queued.</div>`; return; }
  const p = fe.primary_metric, d = fe.selected_vs_baseline;
  const cell = (k) => kpi(k, num(fe.selected[k].value), `baseline ${num(fe.baseline[k].value)}`);
  el.innerHTML = `<p class="sub">Selected ${esc(lock.trial_id)} refit on train and validation (${fe.fit_rows} rows), scored once on ${fe.holdout_rows} holdout rows with ${fe.holdout_positives} positives. Paired gain in ${esc(p)}: ${num(d.delta)} (95% CI ${num(d.ci_low)} to ${num(d.ci_high)}).</p>
    <div class="vals">${["average_precision", "roc_auc", "log_loss", "brier"].map(cell).join("")}</div>
    <p class="sub">${esc(fe.statement)}.</p>`;
}

function dl(rows) {
  return `<dl>${rows.map(([k, v]) => `<dt>${esc(k)}</dt><dd>${esc(v)}</dd>`).join("")}</dl>`;
}

function inspectFinding(f, el) {
  document.querySelectorAll(".finding.sel").forEach((x) => x.classList.remove("sel"));
  el?.classList.add("sel");
  $("inspector").innerHTML = `<h3>${esc(f.check)}</h3>${dl([["finding", f.finding_id], ["role", f.agent_role], ["severity", f.severity], ["status", f.status], ["columns", f.affected_columns.join(", ") || "-"], ["scope", f.scope], ["proposed", `${f.proposed_action.kind}${f.proposed_action.column ? " " + f.proposed_action.column : ""}`]])}
    <h4>Summary</h4><p>${esc(f.summary)}</p>
    <h4>Evidence</h4><pre>${esc(JSON.stringify(f.evidence, null, 2))}</pre>
    ${f.assumptions.length ? `<h4>Assumptions</h4><pre>${esc(f.assumptions.join("\n"))}</pre>` : ""}`;
}

function inspectTask(t) {
  state.selected = `task:${t.id}`;
  renderGraph(state.snap.tasks);
  $("inspector").innerHTML = `<h3>${esc(t.name)}</h3>${dl([["task", t.id], ["kind", t.kind], ["state", t.state], ["attempt", `${t.attempt} of ${t.max_attempts}`], ["updated", t.updated_at], ["depends on", t.deps.map((d) => `${d.task} (${d.require})`).join(", ") || "-"]])}
    ${t.error ? `<h4>Error</h4><pre>${esc(t.error)}</pre>` : ""}
    ${t.result ? `<h4>Result</h4><pre>${esc(JSON.stringify(t.result, null, 2))}</pre>` : ""}`;
  if (t.result?.trial_id) inspectTrial(t.result.trial_id, false);
}

async function inspectTrial(id, mark = true) {
  if (mark) { state.selected = `trial:${id}`; renderBoard(state.snap); }
  const t = await api(`/api/v1/trials/${id}`);
  const m = t.manifest;
  const fp = m?.feature_plan;
  $("inspector").innerHTML = `<h3>${esc(t.adapter)} ${esc(id)}</h3>${dl([["status", t.status], ["seed", t.seed], ["params", JSON.stringify(t.params)], ["duration", `${t.duration_s} s`], ["split", t.split_id], ["feature plan", t.feature_plan_hash.slice(0, 16)]])}
    ${m ? `<h4>Reproducibility</h4>${dl([["dataset sha256", m.dataset.content_hash.slice(0, 24)], ["split scope", m.split.scope_hash.slice(0, 24)], ["predictions hash", m.predictions_hash.slice(0, 24)], ["code", m.environment.code_commit || "unknown"], ["python", m.environment.python], ["scikit-learn", m.environment.packages["scikit-learn"]], ["platform", m.environment.platform]])}` : ""}
    ${fp ? `<h4>Features</h4>${dl([["numeric", fp.numeric.join(", ")], ["categorical", fp.categorical.join(", ")]])}<h4>Dropped</h4><pre>${esc(Object.entries(fp.dropped).map(([k, v]) => `${k}: ${v}`).join("\n"))}</pre>` : ""}
    <h4>Metrics</h4><pre>${esc(t.metrics.filter((x) => x.scope !== "cv_fold").map((x) => `${x.scope} ${x.name} ${x.value === null ? "undefined" : x.value.toFixed(4)}${x.ci_low !== null ? ` [${x.ci_low.toFixed(4)}, ${x.ci_high.toFixed(4)}]` : ""}`).join("\n"))}</pre>
    ${m ? `<h4>Artifacts</h4>${dl(Object.entries(m.artifacts).map(([k, v]) => [k, v]))}` : ""}`;
}

function eventLine(ev) {
  const p = ev.payload;
  const summary = p.error || p.reasons?.join("; ") || p.reason || (p.to_state ? `${p.from_state} -> ${p.to_state}` : "") || p.check || p.trial_id || p.task_id || p.dataset_version_id || "";
  const cls = /failed|blocked|denied|rejected/.test(ev.type) ? "fail" : /succeeded|completed|approved|locked/.test(ev.type) ? "ok" : /recovered|canceled/.test(ev.type) ? "warn" : "";
  return `<li class="${cls}"><span>#${ev.sequence}</span><span>${esc(ev.timestamp.slice(11, 19))}</span><span class="t">${esc(ev.type)}</span><span>${esc(summary)}</span></li>`;
}

function connect(pid) {
  if (state.source) state.source.close();
  const status = $("stream");
  const src = new EventSource(`/api/v1/projects/${pid}/events?after=${state.cursor}`);
  state.source = src;
  src.onopen = () => { status.className = "stream live"; status.querySelector(".label").textContent = "live"; };
  src.onerror = () => { status.className = "stream stale"; status.querySelector(".label").textContent = "stale, reconnecting from cursor"; };
  src.onmessage = () => {};
  const handler = (msg) => {
    const ev = JSON.parse(msg.data);
    state.cursor = Math.max(state.cursor, ev.sequence);
    if ($("run-only").checked && ev.run_id && ev.run_id !== state.runId) return;
    const list = $("events");
    list.insertAdjacentHTML("afterbegin", eventLine(ev));
    while (list.children.length > 400) list.lastChild.remove();
    if (ev.run_id === state.runId) { clearTimeout(state.refresh); state.refresh = setTimeout(refresh, 300); }
  };
  ["dataset.ingested", "dataset.profiled", "finding.created", "finding.dispositioned", "mission.versioned", "plan.proposed", "plan.approved", "plan.rejected",
   "run.state_changed", "run.blocked", "run.completed", "task.queued", "task.leased", "task.started", "task.succeeded", "task.failed", "task.canceled",
   "task.recovered", "trial.completed", "evaluation.completed", "selection.locked", "finaltest.completed", "access.denied", "reproduction.completed"]
    .forEach((k) => src.addEventListener(k, handler));
}

$("project").addEventListener("change", (e) => selectProject(e.target.value));
$("run").addEventListener("change", (e) => selectRun(e.target.value));
$("run-only").addEventListener("change", () => { $("events").innerHTML = ""; state.cursor = 0; connect(state.project.id); });
loadProjects().catch((err) => { $("inspector").innerHTML = `<p class="sub">Could not load: ${esc(err.message)}</p>`; });
