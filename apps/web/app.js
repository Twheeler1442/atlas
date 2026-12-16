// ATLAS command center. One state store; every view renders from it. Every value shown comes from the API.
//
// Selection rule: S.gen increases on every selection change. A response that arrives after the selection
// moved on is dropped (see `current`), so a slow request can never paint the previous project's numbers.

const $ = (id) => document.getElementById(id);
const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const fix = (v, d = 4) => (v === null || v === undefined ? "n/a" : Number(v).toFixed(d));
const sgn = (v, d = 4) => (v === null || v === undefined ? "n/a" : `${v >= 0 ? "+" : ""}${Number(v).toFixed(d)}`);
const pct = (v, d = 1) => (v === null || v === undefined ? "n/a" : `${(100 * v).toFixed(d)}%`);
const int = (v) => (v === null || v === undefined ? "n/a" : Number(v).toLocaleString());
const TITLES = { prior_baseline: "Baseline", logistic: "Logistic regression", random_forest: "Random forest", gradient_boosting: "Gradient boosting" };
const ACTOR = "user:command-center";

const S = {
  gen: 0, ctrl: null,
  health: null, projects: [],
  projectId: null, project: null,
  mvId: null, mv: null, dataset: null,
  runId: null, snap: null,
  readiness: null, findings: null,
  view: "start", upload: null,
  data: { offset: 0, sort: null, desc: false, q: "", role: "", filter: null, column: null },
  selected: null, source: null, cursor: 0, poll: null,
};

// ------------------------------------------------------------------ fetching

class Stale extends Error {}

// A run is still working until its comparison exists (state "evaluating" covers the comparison itself)
// and, after a lock, until its final test is recorded.
function working(snap) {
  if (!snap) return false;
  const st = snap.run.state;
  return ["draft", "investigating", "review", "running"].includes(st) || (st === "evaluating" && !snap.evaluation) || (st === "final_test" && !snap.final_evaluation);
}

async function api(path, body, { signal, form } = {}) {
  const opts = { signal };
  if (form) Object.assign(opts, { method: "POST", body: form });
  else if (body !== undefined) Object.assign(opts, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const r = await fetch(path, opts);
  const data = await r.json().catch(() => ({}));
  if (!r.ok) {
    const d = data.detail;
    const msg = Array.isArray(d) ? d.map((x) => (typeof x === "string" ? x : x.msg || JSON.stringify(x))).join("; ") : d || data.error || `${r.status}`;
    const err = new Error(msg);
    err.status = r.status;
    throw err;
  }
  return data;
}

// A fetch tied to the current selection. Throws Stale if the selection changed while it was in flight.
async function current(path, gen = S.gen) {
  const data = await api(path, undefined, { signal: S.ctrl?.signal });
  if (gen !== S.gen) throw new Stale();
  return data;
}

function toast(msg, bad = false) {
  const t = $("toast");
  t.textContent = msg;
  t.className = `toast${bad ? " bad" : ""}`;
  t.hidden = false;
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => (t.hidden = true), 7000);
}

function fail(err) {
  if (err instanceof Stale || err?.name === "AbortError") return;
  console.error(err);
  toast(err.message || String(err), true);
}

// ------------------------------------------------------------------ selection and URL

function writeUrl() {
  const q = new URLSearchParams();
  if (S.projectId) q.set("project", S.projectId);
  if (S.mvId) q.set("mv", S.mvId);
  if (S.runId) q.set("run", S.runId);
  if (S.view) q.set("view", S.view);
  history.replaceState(null, "", `${location.pathname}?${q}`);
}

function analysisRuns() {
  return (S.project?.runs || []).filter((r) => r.kind !== "reproduction" && r.mission_version_id === S.mvId);
}

// Move the selection. Everything below the changed level is cleared immediately, then reloaded.
async function select({ project, mv, run, view } = {}, { keepView = false } = {}) {
  S.gen += 1;
  const gen = S.gen;
  S.ctrl?.abort();
  S.ctrl = new AbortController();
  clearTimeout(S.poll);
  if (view) S.view = view;
  const projectChanged = project !== undefined && project !== S.projectId;
  if (projectChanged) {
    Object.assign(S, { projectId: project, project: null, mvId: null, mv: null, dataset: null, runId: null, snap: null, readiness: null, findings: null, cols: null, selected: null, cursor: 0 });
    S.data = { offset: 0, sort: null, desc: false, q: "", role: "", filter: null, column: null };
  }
  if (mv !== undefined && mv !== S.mvId) {
    Object.assign(S, { mvId: mv, mv: null, dataset: null, runId: null, snap: null, readiness: null, findings: null, cols: null, selected: null });
    S.data = { offset: 0, sort: null, desc: false, q: "", role: "", filter: null, column: S.data.column };
  }
  if (run !== undefined && run !== S.runId) Object.assign(S, { runId: run, snap: null, selected: null });
  renderChrome();
  renderView(); // shows loading or empty states for whatever was cleared
  try {
    if (S.projectId && !S.project) {
      S.project = await current(`/api/v1/projects/${S.projectId}`, gen);
      if (projectChanged) connect(S.projectId);
    }
    if (S.mvId && S.project && !S.project.missions?.some((m) => m.id === S.mvId)) S.mvId = null; // stale URL id
    if (S.project && !S.mvId) {
      const ms = S.project.missions || [];
      S.mvId = ms.length ? ms[ms.length - 1].id : null;
    }
    if (S.mvId && !S.mv) {
      const [mvd, ready, fs] = await Promise.all([
        current(`/api/v1/missions/${S.mvId}`, gen),
        current(`/api/v1/missions/${S.mvId}/readiness`, gen),
        current(`/api/v1/missions/${S.mvId}/findings`, gen),
      ]);
      Object.assign(S, { mv: mvd, readiness: ready, findings: fs });
      S.dataset = await current(`/api/v1/datasets/${mvd.dataset_version_id}`, gen);
    }
    if (S.mvId) {
      const runs = analysisRuns();
      if (S.runId && !runs.some((r) => r.id === S.runId)) S.runId = null; // a run from another version or a reproduction
      if (!S.runId && runs.length) S.runId = runs[0].id;
    } else S.runId = null;
    if (S.runId && !S.snap) S.snap = await current(`/api/v1/runs/${S.runId}`, gen);
    if (!S.projectId && !keepView) S.view = "start";
    else if (S.projectId && !S.mvId && S.view !== "start") S.view = "goal";
    renderChrome();
    await renderView();
    schedulePoll();
  } catch (err) {
    fail(err);
  }
  writeUrl();
}

async function reloadProject({ mv, run, view } = {}) {
  // re-read the project (new versions or runs), keep or move the selection
  S.project = null;
  S.mv = null;
  S.snap = null;
  const target = { project: S.projectId, mv: mv ?? S.mvId, run: run ?? null, view };
  S.mvId = null;
  S.runId = null;
  await select(target);
}

function schedulePoll() {
  if (working(S.snap)) {
    S.poll = setTimeout(async () => {
      const gen = S.gen;
      try {
        S.snap = await current(`/api/v1/runs/${S.runId}`, gen);
        S.project = await current(`/api/v1/projects/${S.projectId}`, gen);
        S.readiness = await current(`/api/v1/missions/${S.mvId}/readiness`, gen);
        renderChrome();
        if (!document.activeElement?.closest("form")) await renderView();
        schedulePoll();
      } catch (err) { fail(err); }
    }, 2500);
  }
}

// ------------------------------------------------------------------ chrome: header and stepper

function stageStates() {
  const r = S.readiness, snap = S.snap, ev = snap?.evaluation, fe = snap?.final_evaluation;
  const st = snap?.run?.state;
  const ds0 = S.dataset || S.project?.datasets?.[0];
  const file = ds0 ? { s: "done", d: `${int(ds0.n_rows)} rows` } : S.projectId ? { s: "todo", d: "loading" } : { s: "todo", d: "choose a file" };
  const goal = S.mv ? { s: "done", d: `v${S.mv.version} · ${S.mv.contract.target}` } : S.projectId ? { s: "now", d: "confirm" } : { s: "todo", d: "" };
  let checks = { s: "todo", d: "" };
  if (r) {
    if (r.blocking.length) checks = { s: "now", d: `${r.blocking.length} decision${r.blocking.length > 1 ? "s" : ""}` };
    else if (r.pending_changes.length) checks = { s: "now", d: `${r.pending_changes.length} change${r.pending_changes.length > 1 ? "s" : ""} pending` };
    else checks = { s: "done", d: "clear" };
  }
  let models = { s: "todo", d: "waiting" };
  if (r && checks.s === "done") models = { s: "now", d: "ready to train" };
  if (working(snap) && !snap.selection_lock) models = { s: "now", d: snap.run.state === "evaluating" ? "comparing" : "training" };
  if (ev) models = { s: ev.recommended_trial_id ? "done" : "warn", d: ev.recommended_trial_id ? "compared" : "no recommendation" };
  if (st === "failed" || st === "canceled") models = { s: "warn", d: st };
  let final = { s: "todo", d: "sealed" };
  if (ev && !snap.selection_lock) final = { s: ev.recommended_trial_id ? "now" : "todo", d: ev.recommended_trial_id ? "approve" : "sealed" };
  if (snap?.selection_lock && !fe) final = { s: "now", d: "scoring" };
  if (fe) final = { s: "done", d: "scored once" };
  return { file, goal, checks, models, final };
}

function renderChrome() {
  const ps = $("project");
  ps.innerHTML = `<option value="">${S.projects.length ? "choose" : "none yet"}</option>` + S.projects.map((p) => `<option value="${esc(p.id)}">${esc(p.name)}</option>`).join("");
  ps.value = S.projectId || "";
  const ms = S.project?.missions || [];
  const vs = $("version");
  vs.innerHTML = ms.length ? ms.slice().reverse().map((m) => `<option value="${esc(m.id)}">v${m.version}: ${esc((m.change_reason || "").slice(0, 48))}</option>`).join("") : "<option>none</option>";
  vs.value = S.mvId || "";
  vs.disabled = !ms.length;
  const runs = analysisRuns();
  const rs = $("run");
  rs.innerHTML = runs.length ? runs.map((r) => `<option value="${esc(r.id)}">${esc(r.id.slice(4, 12))} · ${esc(r.state)}${r.outcome ? ` (${esc(r.outcome.replace(/_/g, " "))})` : ""}</option>`).join("") : "<option>no runs</option>";
  rs.value = S.runId || "";
  rs.disabled = !runs.length;
  if (S.health) {
    const loc = $("location");
    loc.textContent = S.health.location === "codespace" ? "Codespace" : "This computer";
    loc.title = `${S.health.location_label}. Data is stored under ${S.health.storage}.`;
  }
  const stages = stageStates();
  const views = { file: "data", goal: S.mv ? "overview" : "goal", checks: "checks", models: "models", final: "models" };
  $("stepper").innerHTML = [["file", "File"], ["goal", "Goal"], ["checks", "Checks"], ["models", "Models"], ["final", "Final test"]]
    .map(([k, label]) => `<button class="step ${stages[k].s}" data-view="${views[k]}" ${S.projectId ? "" : "disabled"}><b>${label}</b><span>${esc(stages[k].d)}</span></button>`)
    .join('<span class="arrow" aria-hidden="true">→</span>');
  $("stepper").querySelectorAll("button").forEach((b) => b.addEventListener("click", () => go(b.dataset.view)));
  document.querySelectorAll("#views button").forEach((b) => {
    b.setAttribute("aria-selected", String(b.dataset.view === S.view));
    b.disabled = b.dataset.view !== "start" && !S.mvId;
  });
}

function go(view) {
  S.view = view;
  renderChrome();
  renderView().catch(fail);
  writeUrl();
}

async function renderView() {
  const el = $("view");
  const v = S.view;
  if (v === "start" || !S.projectId) return renderStart(el);
  if (!S.project || (S.mvId && !S.mv)) { el.innerHTML = `<div class="panel"><p class="sub">Loading…</p></div>`; return; }
  if (v === "goal" || !S.mvId) return renderGoal(el);
  if (v === "overview") return renderOverview(el);
  if (v === "data") return renderData(el);
  if (v === "checks") return renderChecks(el);
  if (v === "models") return renderModels(el);
  if (v === "variables") return renderVariables(el);
  if (v === "pipeline") return renderPipeline(el);
  return renderOverview(el);
}

// ------------------------------------------------------------------ Start: new analysis

function renderStart(el) {
  const resume = S.projects.slice().reverse();
  el.innerHTML = `
    <section class="hero">
      <div class="drop" id="drop">
        <h1>What would you like to predict?</h1>
        <p>Drop a CSV or Parquet file here. You can inspect the data before anything is trained.</p>
        <div class="actions center">
          <label class="btn primary" tabindex="0">Choose a file<input type="file" id="file" accept=".csv,.parquet" hidden></label>
          <button class="btn" id="sample">Try an example</button>
        </div>
        <p class="sub" id="upload-status">${S.health ? `Files stay on ${esc(S.health.location === "codespace" ? "your Codespace (GitHub's cloud, your account)" : "this computer")}.` : ""}</p>
      </div>
      <div class="hero-foot">
        <div><h2>Resume a saved analysis</h2>${resume.length ? `<ul class="plain resume">${resume.map((p) => `<li><button class="link" data-p="${esc(p.id)}">${esc(p.name)}</button></li>`).join("")}</ul>` : '<p class="sub">None yet.</p>'}</div>
        <div><h2>File requirements</h2><ul class="plain sub">
          <li>CSV (UTF-8, one header row) or Parquet, up to 200 MB</li>
          <li>A yes/no outcome column, an ID for what each row is about, and the date each prediction is made</li>
          <li>Several distinct dates if you want ATLAS to test on later records</li>
        </ul></div>
      </div>
    </section>`;
  const upload = async (file) => {
    if (!file) return;
    $("upload-status").textContent = `Checking ${file.name}…`;
    try {
      const form = new FormData();
      form.append("file", file);
      const p = await api("/api/v1/analyses/upload", undefined, { form });
      await afterIntake(p);
    } catch (err) {
      $("upload-status").innerHTML = `<span class="err">${esc(file.name)}: ${esc(err.message)}</span> Fix the file and choose it again.`;
    }
  };
  $("file").addEventListener("change", (e) => upload(e.target.files[0]));
  el.querySelector("label.btn").addEventListener("keydown", (e) => (e.key === "Enter" || e.key === " ") && $("file").click());
  const drop = $("drop");
  drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("over"); });
  drop.addEventListener("dragleave", () => drop.classList.remove("over"));
  drop.addEventListener("drop", (e) => { e.preventDefault(); drop.classList.remove("over"); upload(e.dataTransfer.files[0]); });
  $("sample").addEventListener("click", async () => {
    $("upload-status").textContent = "Building the practice file…";
    try { await afterIntake(await api("/api/v1/analyses/sample", {})); } catch (err) { fail(err); }
  });
  el.querySelectorAll("button[data-p]").forEach((b) => b.addEventListener("click", () => select({ project: b.dataset.p, view: "overview" })));
}

async function afterIntake(p) {
  S.upload = p;
  S.projects = await api("/api/v1/projects");
  await select({ project: p.project_id, view: "goal" });
}

// ------------------------------------------------------------------ Goal: confirm what to predict

async function renderGoal(el) {
  const gen = S.gen;
  const ds = (S.project.datasets || [])[0];
  if (!ds) { el.innerHTML = `<div class="panel"><p class="sub">This project has no file.</p></div>`; return; }
  const p = S.upload?.dataset_version_id === ds.id ? S.upload : await current(`/api/v1/datasets/${ds.id}/preview`, gen);
  S.upload = p;
  const s = p.suggestions;
  const opt = (list, all) => {
    const names = [...new Set([...list.map((x) => x.column), ...all])];
    return names.map((n) => `<option value="${esc(n)}">${esc(n)}</option>`).join("");
  };
  const cols = p.columns.map((c) => c.name);
  const why = (list, col) => list.find((x) => x.column === col)?.why || "your choice";
  el.innerHTML = `
    <section class="panel">
      <div class="panel-head"><h2>File checked. Ready to review.</h2><span class="sub mono">${esc(p.filename)} · ${int(p.rows)} rows · ${p.n_columns} columns</span></div>
      ${p.exact_duplicate_rows ? `<p class="flag">${int(p.exact_duplicate_rows)} rows are exact copies of another row. The checks will offer to remove them.</p>` : ""}
      ${p.same_file_in.length ? `<p class="flag">The same file is already loaded in: ${esc(p.same_file_in.join(", "))}.</p>` : ""}
      <div class="table-wrap"><table class="grid-t"><thead><tr>${p.preview.columns.map((c) => `<th>${esc(c)}</th>`).join("")}</tr>
        <tr class="types">${p.columns.map((c) => `<td>${esc(c.type)}${c.missing ? ` · ${int(c.missing)} missing` : ""} · ${int(c.distinct)} distinct</td>`).join("")}</tr></thead>
        <tbody>${p.preview.rows.map((r) => `<tr>${r.map((v) => `<td>${v === null ? '<span class="na">blank</span>' : esc(v)}</td>`).join("")}</tr>`).join("")}</tbody></table></div>
      <p class="sub">First 10 rows. Nothing is trained until you confirm below.</p>
    </section>
    <form class="panel goal" id="goal">
      <h2>Suggested setup · confirm before training</h2>
      <div class="goal-grid">
        <label>What should ATLAS predict?<select name="target">${opt(s.target, cols)}</select><span class="sub" id="why-t"></span></label>
        <label>Which value means yes?<input name="positive_label" value="${esc(s.positive_label ?? "")}" placeholder="${esc(s.target_values.join(" or "))}"><span class="sub">Two outcomes can both look binary; the positive one is a business choice.</span></label>
        <label>What does a row describe?<select name="id">${opt(s.id, cols)}</select><span class="sub" id="why-i"></span></label>
        <label>When is the prediction made?<select name="date">${opt(s.date, cols)}</select><span class="sub" id="why-d"></span></label>
        <label>How far ahead is the outcome measured?<input name="horizon_days" type="number" min="1" max="3650" value="30"><span class="sub">days after the prediction date</span></label>
        <label>How should it be tested?<select name="split">
          <option value="temporal">Use later dates for evaluation</option>
          <option value="group">Keep each ID on one side</option>
          <option value="stratified_random">Random rows (only if order doesn't matter)</option></select></label>
      </div>
      <fieldset class="models-pick"><legend>Model types to try (you can change this later)</legend>
        ${["logistic", "random_forest", "gradient_boosting"].map((m) => `<label><input type="checkbox" name="models" value="${m}" checked> ${TITLES[m]}</label>`).join("")}
        <label><input type="checkbox" name="date_features" checked> Build "days since" variables from other date columns</label>
      </fieldset>
      <div class="actions"><button class="btn primary">Confirm and check →</button>
        <button type="button" class="btn" id="discard">Discard this file</button>
        <span class="sub" id="goal-status"></span></div>
    </form>`;
  const f = $("goal");
  const t0 = s.target[0]?.column, i0 = s.id[0]?.column, d0 = s.date[0]?.column;
  if (t0) f.target.value = t0;
  if (i0) f.id.value = i0;
  if (d0) f.date.value = d0;
  const explain = () => {
    $("why-t").textContent = why(s.target, f.target.value);
    $("why-i").textContent = why(s.id, f.id.value);
    $("why-d").textContent = why(s.date, f.date.value);
  };
  explain();
  f.addEventListener("change", explain);
  f.addEventListener("submit", async (e) => {
    e.preventDefault();
    $("goal-status").textContent = "Registering the goal and running the checks…";
    const body = {
      dataset_version_id: ds.id, target: f.target.value, id: f.id.value, date: f.date.value,
      positive_label: f.positive_label.value || null, horizon_days: +f.horizon_days.value, split: f.split.value,
      models: [...f.querySelectorAll('input[name="models"]:checked')].map((x) => x.value),
      date_features: f.date_features.checked, actor: ACTOR,
    };
    try {
      const out = await api("/api/v1/analyses", body);
      await reloadProject({ mv: out.mission_version.id, view: "overview" });
    } catch (err) {
      $("goal-status").innerHTML = `<span class="err">${esc(err.message)}</span>`;
    }
  });
  $("discard").addEventListener("click", async () => {
    try {
      await api(`/api/v1/projects/${S.projectId}/archive`, {});
      S.projects = await api("/api/v1/projects");
      toast("Discarded. The file is no longer listed.");
      await select({ project: null, view: "start" });
    } catch (err) { fail(err); }
  });
}

// ------------------------------------------------------------------ Overview: the next decision

function nextDecision() {
  const r = S.readiness, snap = S.snap, ev = snap?.evaluation, fe = snap?.final_evaluation, st = snap?.run?.state;
  if (fe) return { tone: "done", title: headline(), body: finalSentence(), actions: [["Download report", "report"], ["See results", "go:models"]] };
  if (snap?.selection_lock) return { tone: "now", title: "Scoring the final test", body: "Your locked model is being scored once on the rows ATLAS kept sealed.", actions: [] };
  if (working(snap)) {
    const tasks = snap.tasks;
    return { tone: "now", title: "Training", body: `${tasks.filter((t) => t.state === "succeeded").length} of ${tasks.length} steps done. This page updates by itself; closing it does not stop the run.`, actions: [["Cancel run", "cancel"], ["See the pipeline", "go:pipeline"]] };
  }
  if (ev && !ev.recommended_trial_id) return { tone: "warn", title: "No model beat the baseline", body: ev.model_choice?.summary || ev.reasons.join(" "), actions: [["Save findings (report)", "report"], ["See the comparison", "go:models"]] };
  if (ev) return { tone: "now", title: headline(), body: "Review the validation comparison, then approve the one-time final test.", actions: [["Review and approve", "go:models"]] };
  if (st === "failed" || st === "canceled") return { tone: "warn", title: `The last run ${st}`, body: (snap.tasks.find((t) => t.error)?.error || "See the pipeline for details.") + " Fix the cause, then train again.", actions: [["Train again", "train"], ["See the pipeline", "go:pipeline"]] };
  if (!r) return { tone: "todo", title: "Loading", body: "", actions: [] };
  if (r.next_step === "decide_findings") {
    const f = r.blocking[0];
    return { tone: "now", title: f.what, body: `${r.blocking.length} issue${r.blocking.length > 1 ? "s" : ""} must be decided before training.`, actions: [["Review the checks", "go:checks"]] };
  }
  if (r.next_step === "apply_changes") return { tone: "now", title: `${r.pending_changes.length} change${r.pending_changes.length > 1 ? "s" : ""} pending`, body: r.pending_changes.map((p) => p.change).join("; ") + ". Applying saves a new version and repeats the checks; the original file stays untouched.", actions: [["Apply and recheck", "apply"]] };
  if (r.next_step === "train") return { tone: "now", title: "Ready to train", body: `Trains ${S.mv.contract.model_families.filter((m) => m !== "prior_baseline").map((m) => TITLES[m]).join(", ")} against the baseline. The final-test rows stay sealed.`, actions: [["Train", "train"], ["Change models", "go:models"]] };
  return { tone: "warn", title: "Not ready", body: r.reasons.join("; "), actions: [["Review the checks", "go:checks"]] };
}

function headline() {
  const ev = S.snap?.evaluation, fe = S.snap?.final_evaluation;
  if (!ev) return "";
  const rec = ev.leaderboard.find((x) => x.trial_id === (S.snap.selection_lock?.trial_id || ev.recommended_trial_id));
  if (!rec) return "No model beat the baseline";
  const name = TITLES[rec.adapter];
  if (fe) {
    const d = fe.selected_vs_baseline;
    return d.ci_low > 0 ? `${name} beat the baseline on later records.` : `${name} did not clearly beat the baseline on the final test.`;
  }
  return `${name} beat the baseline on validation.`;
}

function finalSentence() {
  const fe = S.snap.final_evaluation, p = fe.primary_metric, d = fe.selected_vs_baseline;
  return `On ${int(fe.holdout_rows)} rows it never saw, ${p.replace(/_/g, " ")} was ${fix(fe.selected[p].value)} against the baseline's ${fix(fe.baseline[p].value)}: a gain of ${sgn(d.delta)} (95% interval ${sgn(d.ci_low)} to ${sgn(d.ci_high)}).`;
}

async function act(action) {
  try {
    if (action.startsWith("go:")) return go(action.slice(3));
    if (action === "report") return void (location.href = `/api/v1/runs/${S.runId}/report`);
    if (action === "apply") {
      const mv = await api(`/api/v1/missions/${S.mvId}/versions`, { actor: ACTOR });
      toast(`Saved v${mv.version} and checked it again: ${mv.change_reason}`);
      return reloadProject({ mv: mv.id, view: "overview" });
    }
    if (action === "train") {
      const out = await api(`/api/v1/missions/${S.mvId}/train`, { actor: ACTOR });
      toast(out.worker_started ? "Training started." : "Queued. Start a worker with: atlas worker");
      return reloadProject({ run: out.run.id, view: "overview" });
    }
    if (action === "cancel") {
      await api(`/api/v1/runs/${S.runId}/cancel`, { actor: ACTOR });
      toast("Run canceled.");
      return reloadProject({ run: S.runId });
    }
  } catch (err) { fail(err); }
}

function decisionCard(d) {
  return `<section class="decision ${d.tone}"><p class="kicker">Next decision</p><h1>${esc(d.title)}</h1><p>${esc(d.body)}</p>
    <div class="actions">${d.actions.map(([label, a], i) => `<button class="btn ${i === 0 ? "primary" : ""}" data-act="${esc(a)}">${esc(label)}</button>`).join("")}</div></section>`;
}

function bindActs(el) {
  el.querySelectorAll("[data-act]").forEach((b) => b.addEventListener("click", () => act(b.dataset.act)));
}

async function renderOverview(el) {
  const gen = S.gen;
  const ch = await current(`/api/v1/missions/${S.mvId}/changes`, gen);
  const c = S.mv.contract;
  const reps = (S.project.runs || []).filter((r) => r.reproduces_run_id === S.runId);
  el.innerHTML = `
    ${decisionCard(nextDecision())}
    <div class="cards">
      <section class="panel"><h2>Goal</h2>
        <p><b>${esc(c.target)} = ${esc(c.positive_label)}</b> for each <b>${esc(c.entity_key)}</b>, predicted at <b>${esc(c.prediction_timestamp)}</b>, looking ${c.horizon_days} days ahead.</p>
        <p class="sub">Tested with a ${esc(c.validation.strategy.replace("_", " "))} split · ranked by ${esc(c.metric.name.replace(/_/g, " "))} · models: ${esc(c.model_families.filter((m) => m !== "prior_baseline").map((m) => TITLES[m]).join(", "))}</p></section>
      <section class="panel"><h2>This version: v${ch.version}</h2>
        ${ch.first_version ? `<p>First version of ${esc(ch.dataset_file)}: ${int(ch.rows.after)} rows.</p>` : `
        <p>${esc(ch.reason || "")}</p>
        <table class="kv"><tr><td>Rows</td><td>${int(ch.rows.before)} → <b>${int(ch.rows.after)}</b></td></tr>
        ${ch.excluded_added?.length ? `<tr><td>Excluded</td><td>${ch.excluded_added.map(esc).join(", ")}</td></tr>` : ""}
        ${ch.excluded_removed?.length ? `<tr><td>Restored</td><td>${ch.excluded_removed.map(esc).join(", ")}</td></tr>` : ""}
        ${ch.split ? `<tr><td>Split</td><td>${esc(ch.split.before)} → ${esc(ch.split.after)}</td></tr>` : ""}
        ${ch.model_families ? `<tr><td>Models</td><td>${esc(ch.model_families.after.filter((m) => m !== "prior_baseline").join(", "))}</td></tr>` : ""}</table>
        <p class="sub">The original file is never edited; each change is a new version.</p>`}</section>
      <section class="panel"><h2>Run</h2>${S.snap ? `
        <p class="mono">${esc(S.runId)} · ${esc(S.snap.run.state)}</p>
        ${reps.length ? reps.map((r) => `<p class="sub">Reproduction ${esc(r.id.slice(4, 12))}: ${esc(r.outcome === "reproduced" ? "matched exactly" : r.outcome || r.state)}</p>`).join("") : ""}
        ${(S.snap.holdout_prior_uses || []).length ? `<p class="flag">These final-test rows were already used by ${esc(S.snap.holdout_prior_uses.join(", "))}. A new final score is not independent.</p>` : ""}
        <p><a href="/api/v1/runs/${esc(S.runId)}/report">Download report (Markdown)</a> · <a href="/api/v1/runs/${esc(S.runId)}/export">Export summary (JSON, no raw rows)</a></p>` : '<p class="sub">Nothing trained for this version yet.</p>'}</section>
    </div>`;
  bindActs(el);
}

// ------------------------------------------------------------------ Data: columns, linked rows

async function renderData(el) {
  const gen = S.gen;
  const cols = await current(`/api/v1/datasets/${S.mv.dataset_version_id}/columns?mission_version_id=${S.mvId}`, gen);
  S.cols = cols;
  const D = S.data;
  if (!D.column || !cols.columns.some((c) => c.name === D.column)) D.column = cols.columns.find((c) => c.role === "feature")?.name || cols.columns[0].name;
  el.innerHTML = `
    <div class="wb-data">
      <section class="panel colist">
        <h2>Columns <span class="sub">${cols.columns.length}, ${int(cols.rows)} rows</span></h2>
        <p class="sub">Outcome <b>${esc(cols.target)} = ${esc(cols.positive_label)}</b> in ${pct(cols.base_rate)} of ${int(cols.training_rows)} training rows. Rates use training rows only; validation and final-test outcomes are held back.</p>
        <ul class="cols">${cols.columns.map((c) => `<li><button data-col="${esc(c.name)}" class="${c.name === D.column ? "on" : ""}">
          <span class="cname">${esc(c.name)}</span><span class="tag role-${esc(c.role)}">${esc(c.role === "feature" ? c.type : c.role)}</span>
          <span class="sub">${c.missing ? `${pct(c.missing_pct)} missing · ` : ""}${int(c.distinct)} distinct</span></button></li>`).join("")}</ul>
      </section>
      <section class="panel coldetail" id="col"></section>
      <section class="panel rowview">
        <div class="panel-head"><h2>Rows</h2>
          <form id="search" class="search"><input id="q" placeholder="search" value="${esc(D.q)}" aria-label="Search rows">
            <select id="role" aria-label="Split role"><option value="">all rows</option><option value="train">training</option><option value="validation">validation</option><option value="final test">final test</option></select>
            <button class="btn">Search</button></form></div>
        <div id="filter-note"></div><div id="rows"></div>
      </section>
    </div>`;
  $("role").value = D.role;
  el.querySelectorAll("button[data-col]").forEach((b) => b.addEventListener("click", () => {
    D.column = b.dataset.col;
    el.querySelectorAll("button[data-col]").forEach((x) => x.classList.toggle("on", x === b));
    renderColumn();
  }));
  $("search").addEventListener("submit", (e) => { e.preventDefault(); D.q = $("q").value; D.role = $("role").value; D.offset = 0; renderRows(); });
  renderColumn();
  await renderRows();
}

function renderColumn() {
  const D = S.data, cols = S.cols;
  const c = cols.columns.find((x) => x.name === D.column);
  const base = cols.base_rate;
  const maxRate = Math.max(base || 0, ...c.bars.map((b) => b.rate || 0)) || 1;
  const stats = c.stats ? Object.entries(c.stats).map(([k, v]) => `<span><i>${esc(k)}</i> ${esc(typeof v === "number" ? Number(v.toPrecision(5)) : v)}</span>`).join("") : "";
  const fs = (S.findings || []).filter((f) => (f.affected_columns || []).includes(c.name));
  $("col").innerHTML = `
    <div class="panel-head"><h2>${esc(c.name)} <span class="tag role-${esc(c.role)}">${esc(c.role)}</span> <span class="tag">${esc(c.type)}</span></h2>
      <span class="sub">${int(c.missing)} missing · ${int(c.distinct)} distinct${c.scope === "training rows only" ? " · training rows only" : ""}</span></div>
    <div class="stats">${stats}</div>
    ${fs.map((f) => `<p class="flag sev-${esc(f.severity)}"><b>${esc(f.severity)}</b> ${esc(f.explanation.what)} <button class="link" data-go="checks">See the check</button></p>`).join("")}
    <p class="sub">${esc(cols.target)} = ${esc(cols.positive_label)} by ${esc(c.bins)}. The line marks the training average (${pct(base)}). Click a bar to see its rows.</p>
    <div class="table-wrap"><table class="bars rate-chart"><tbody>
    ${c.bars.map((b, i) => {
      const lift = b.rate !== null && base ? b.rate / base : null;
      const cls = lift === null ? "" : lift >= 1.5 ? "hi" : lift <= 0.67 ? "lo" : "";
      const on = D.filter && D.filter.column === c.name && D.filter.i === i ? " on" : "";
      return `<tr class="clickable${on}" data-i="${i}" tabindex="0"><td class="lbl">${esc(b.label)}</td>
        <td><div class="bar rate ${cls}"><i style="width:${b.rate === null ? 0 : (100 * b.rate) / maxRate}%"></i><b style="left:${(100 * (base || 0)) / maxRate}%"></b></div></td>
        <td class="n"><b>${b.rate === null ? "" : pct(b.rate)}</b> ${b.labelled ? `${int(b.positives)} / ${int(b.labelled)}` : ""}</td>
        <td class="n">${int(b.count)} rows</td></tr>`;
    }).join("")}</tbody></table></div>
    <p class="sub">Right column: outcomes / training rows in that group, then all rows. Small groups give unstable rates.</p>`;
  $("col").querySelectorAll("[data-go]").forEach((b) => b.addEventListener("click", () => go(b.dataset.go)));
  $("col").querySelectorAll("tr[data-i]").forEach((tr) => {
    const pick = () => {
      const b = c.bars[+tr.dataset.i];
      D.filter = { column: c.name, i: +tr.dataset.i, label: b.label, bar: b };
      D.offset = 0;
      renderColumn();
      renderRows();
    };
    tr.addEventListener("click", pick);
    tr.addEventListener("keydown", (e) => e.key === "Enter" && pick());
  });
}

async function renderRows() {
  const gen = S.gen, D = S.data;
  const qs = new URLSearchParams({ offset: D.offset, limit: 50, desc: D.desc, mission_version_id: S.mvId });
  if (D.sort) qs.set("sort", D.sort);
  if (D.q) qs.set("q", D.q);
  if (D.role) qs.set("role", D.role);
  const f = D.filter;
  if (f) {
    qs.set("filter_column", f.column);
    if (f.bar.min !== undefined && f.bar.min !== null && !f.label.startsWith("(")) {
      qs.set("filter_min", f.bar.min);
      qs.set("filter_max", f.bar.max);
      qs.set("filter_max_inclusive", f.bar.max_inclusive ?? true);
    } else qs.set("filter_value", f.label === "(missing)" ? "(missing)" : f.label);
  }
  $("filter-note").innerHTML = f
    ? `<p class="chip-row">Showing <b>${esc(f.column)}: ${esc(f.label)}</b>${f.bar.labelled ? ` · ${int(f.bar.positives)} of ${int(f.bar.labelled)} training rows had the outcome` : ""} <button class="link" id="clear-filter">clear</button></p>`
    : "";
  $("clear-filter")?.addEventListener("click", () => { D.filter = null; D.offset = 0; renderColumn(); renderRows(); });
  let page;
  try {
    page = await current(`/api/v1/datasets/${S.mv.dataset_version_id}/rows?${qs}`, gen);
  } catch (err) {
    if (err instanceof Stale) return;
    $("rows").innerHTML = `<p class="sub">${esc(err.message)}</p>`;
    return;
  }
  const roles = Object.fromEntries(S.cols.columns.map((c) => [c.name, c.role]));
  $("rows").innerHTML = `
    <div class="table-wrap rows"><table class="grid-t"><thead><tr><th>#</th><th>split</th>${page.columns.map((c) => `<th><button class="sort role-${esc(roles[c])}" data-sort="${esc(c)}">${esc(c)}${D.sort === c ? (D.desc ? " ▼" : " ▲") : ""}</button></th>`).join("")}</tr></thead>
    <tbody>${page.rows.map((row, i) => `<tr><td class="sub">${page.row_numbers[i]}</td><td class="sub">${esc(page.roles?.[i] || "")}</td>${row.map((v) => `<td>${v === null ? '<span class="na">blank</span>' : v === "(sealed)" ? '<span class="sealed-v" title="Hidden until this outcome has been used for its purpose">sealed</span>' : esc(v)}</td>`).join("")}</tr>`).join("")}</tbody></table></div>
    <div class="pager"><button class="btn" id="prev" ${D.offset === 0 ? "disabled" : ""}>Previous</button>
      <span class="sub">${page.total ? `${int(D.offset + 1)} to ${int(Math.min(D.offset + 50, page.total))} of ${int(page.total)}` : "no matching rows"}</span>
      <button class="btn" id="next" ${D.offset + 50 >= page.total ? "disabled" : ""}>Next</button>
      <span class="sub">Rows are only visible on the machine running ATLAS. Validation and final-test outcomes show as sealed until used.</span></div>`;
  $("rows").querySelectorAll("button[data-sort]").forEach((b) => b.addEventListener("click", () => { D.desc = D.sort === b.dataset.sort ? !D.desc : false; D.sort = b.dataset.sort; D.offset = 0; renderRows(); }));
  $("prev").addEventListener("click", () => { D.offset = Math.max(0, D.offset - 50); renderRows(); });
  $("next").addEventListener("click", () => { D.offset += 50; renderRows(); });
}

// ------------------------------------------------------------------ Checks: findings, pending changes, split

const VERBS = {
  exclude_feature: (f) => `Exclude ${f.proposed_action.column}`,
  deduplicate_rows: () => "Remove duplicates",
  change_split_strategy: () => "Group by ID",
};

async function renderChecks(el) {
  const gen = S.gen;
  const [r, fs, split] = await Promise.all([
    current(`/api/v1/missions/${S.mvId}/readiness`, gen),
    current(`/api/v1/missions/${S.mvId}/findings`, gen),
    current(`/api/v1/missions/${S.mvId}/split`, gen),
  ]);
  Object.assign(S, { readiness: r, findings: fs });
  renderChrome();
  const open = fs.filter((f) => f.status === "open" && f.severity !== "info");
  const notes = fs.filter((f) => f.severity === "info");
  const decided = fs.filter((f) => f.status !== "open" && f.severity !== "info");
  el.innerHTML = `
    ${r.pending_changes.length ? `<section class="decision now"><p class="kicker">${r.pending_changes.length} change${r.pending_changes.length > 1 ? "s" : ""} pending</p>
      <ul class="plain">${r.pending_changes.map((p) => `<li>${esc(p.change)}</li>`).join("")}</ul>
      <p class="sub">Applying saves a new version and repeats every check. The original file stays untouched.</p>
      <div class="actions"><button class="btn primary" data-act="apply">Apply and recheck</button></div></section>` : ""}
    <section class="panel"><div class="panel-head"><h2>Checks</h2><span class="sub">${r.blocking.length ? `<b class="warn">${r.blocking.length} block training</b>` : "nothing blocks training"}${r.pending_changes.length ? ` · ${r.pending_changes.length} pending` : ""}</span></div>
      ${r.ready_to_train ? '<p>All clear. <button class="btn primary" data-act="train">Train</button></p>' : ""}</section>
    ${open.map(findingCard).join("")}
    ${splitHtml(split)}
    ${decided.length ? `<details class="panel"><summary>Decided (${decided.length})</summary>${decided.map(findingCard).join("")}</details>` : ""}
    ${notes.length ? `<details class="panel"><summary>Notes, nothing to decide (${notes.length})</summary>${notes.map(findingCard).join("")}</details>` : ""}`;
  bindActs(el);
  el.querySelectorAll("form.decide").forEach((form) => {
    let status = form.dataset.fix ? "accepted" : "justified";
    form.querySelectorAll("button[name=s]").forEach((b) => b.addEventListener("click", () => (status = b.value)));
    form.addEventListener("submit", async (e) => {
      e.preventDefault();
      const why = form.why.value.trim() || (status === "accepted" ? "applying ATLAS's suggested fix" : "");
      if (why.length < 3) { toast("Write a short reason to keep or dismiss this.", true); form.why.focus(); return; }
      try {
        await api(`/api/v1/findings/${form.dataset.id}/disposition`, { status, rationale: why, actor: ACTOR });
        await renderChecks(el);
      } catch (err) { fail(err); }
    });
  });
  el.querySelectorAll("[data-col]").forEach((b) => b.addEventListener("click", () => { S.data.column = b.dataset.col; S.data.filter = null; go("data"); }));
}

function findingCard(f) {
  const e = f.explanation;
  const verb = VERBS[f.proposed_action.kind]?.(f);
  const open = f.status === "open" && f.severity !== "info";
  return `<article class="panel finding sev-${esc(f.severity)}">
    <div class="panel-head"><h3><span class="sev">${esc(f.severity)}</span> ${esc(e.what)}</h3><span class="tag status-${esc(f.status)}">${esc(f.status === "accepted" ? "fix accepted" : f.status)}</span></div>
    <dl><dt>Why it matters</dt><dd>${esc(e.why)}</dd><dt>Suggested change</dt><dd>${esc(e.recommend)}</dd></dl>
    <details><summary>Evidence</summary><p class="mono evidence">${esc(f.check)} · ${esc(e.evidence)}</p><pre>${esc(JSON.stringify(f.evidence, null, 1))}</pre></details>
    ${open ? `<form class="decide" data-id="${esc(f.finding_id)}" ${verb ? 'data-fix="1"' : ""}>
      ${verb ? `<button name="s" value="accepted" class="btn primary">${esc(verb)}</button>` : ""}
      <input name="why" placeholder="${verb ? "reason (optional for the fix)" : "your reason"}" aria-label="Reason">
      <button name="s" value="justified" class="btn">Keep with reason</button>
      <button name="s" value="dismissed" class="btn">Dismiss</button></form>` : f.status !== "open" && f.disposition ? `<p class="sub">${esc(f.disposition.actor)}: ${esc(f.disposition.rationale)}</p>` : ""}
    ${(f.affected_columns || []).length ? `<button class="link" data-col="${esc(f.affected_columns[0])}">Look at ${esc(f.affected_columns[0])} in the data</button>` : ""}
  </article>`;
}

function splitHtml(p) {
  if (!p.ok) return `<section class="panel finding sev-critical"><h2>Split</h2><p class="err">${esc(p.error)}</p>${p.repair ? `<p>Repair: ${esc(p.repair)}. Change it under <button class="link" data-act="go:goal">Goal</button> by starting from the file again.</p>` : ""}</section>`;
  const roles = [["train", "Training"], ["validation", "Validation"], ["holdout", "Final test (sealed)"]];
  const total = roles.reduce((n, [k]) => n + p.roles[k].rows, 0) || 1;
  return `<section class="panel"><div class="panel-head"><h2>How the data will be split</h2><span class="sub">${esc(p.strategy.replace("_", " "))} · labels look ${p.horizon_days} days ahead</span></div>
    <div class="splitbar">${roles.map(([k, label]) => `<div class="seg ${k}" style="flex:${p.roles[k].rows / total}"><b>${label}</b><span>${int(p.roles[k].rows)} rows · ${int(p.roles[k].positives)} positives</span><span class="mono">${esc(p.roles[k].first_date || "")} → ${esc(p.roles[k].last_date || "")}</span></div>`).join("")}</div>
    <div class="table-wrap"><table class="kv"><thead><tr><th>Fold</th><th>Fits on</th><th>Scores</th><th>Gap</th></tr></thead><tbody>
    ${p.folds.map((f) => `<tr><td>${f.fold + 1}</td><td>${int(f.fit_rows)} rows, ${esc(f.fit_dates.join(" → "))}</td><td>${int(f.score_rows)} rows, ${esc(f.score_dates.join(" → "))}</td><td class="${f.labels_overlap ? "warn" : ""}">${f.gap_days ?? "n/a"} days${f.labels_overlap ? " (shorter than the horizon)" : ""}</td></tr>`).join("")}</tbody></table></div>
    ${p.checks.filter((c) => !c.passed).map((c) => `<p class="flag">${esc(c.check.replace(/_/g, " "))}: ${esc(c.detail)}</p>`).join("")}
    <p class="sub">${esc(p.note)}</p></section>`;
}

// ------------------------------------------------------------------ Models: pick, train, compare, decide

function dotChart(rows, max) {
  const W = 520, L = 150, R = 70, h = 26 * rows.length + 28;
  const x = (v) => L + ((W - L - R) * v) / max;
  const ticks = [0, 0.25, 0.5, 0.75, 1].map((t) => t * max);
  return `<svg class="dots" viewBox="0 0 ${W} ${h}" role="img" aria-label="Scores with 95% intervals">
    ${ticks.map((t) => `<line class="grid" x1="${x(t)}" x2="${x(t)}" y1="4" y2="${h - 20}"/><text class="tick" x="${x(t)}" y="${h - 6}">${t.toFixed(2)}</text>`).join("")}
    ${rows.map((r, i) => {
      const y = 16 + 26 * i;
      return `<text class="lab ${r.cls}" x="${L - 8}" y="${y + 4}">${esc(r.label)}</text>
        ${r.lo !== null && r.lo !== undefined ? `<line class="ci ${r.cls}" x1="${x(r.lo)}" x2="${x(r.hi)}" y1="${y}" y2="${y}"/>` : ""}
        <circle class="pt ${r.cls}" cx="${x(r.v)}" cy="${y}" r="5"/><text class="val ${r.cls}" x="${W - 4}" y="${y + 4}">${fix(r.v)}</text>`;
    }).join("")}</svg>`;
}

async function renderModels(el) {
  const gen = S.gen;
  const adv = await current(`/api/v1/missions/${S.mvId}/advice`, gen);
  const snap = S.snap, ev = snap?.evaluation, fe = snap?.final_evaluation;
  const busy = working(snap);
  let cap = null;
  const capTrial = snap?.selection_lock?.trial_id || ev?.recommended_trial_id;
  if (capTrial) cap = await current(`/api/v1/trials/${capTrial}/capacity`, gen).catch(() => null);
  const r = S.readiness;
  if (ev && !S.cols) S.cols = await current(`/api/v1/datasets/${S.mv.dataset_version_id}/columns?mission_version_id=${S.mvId}`, gen);
  el.innerHTML = `
    ${ev ? resultsHtml(ev, fe, snap, cap) : busy ? decisionCard(nextDecision()) : ""}
    <section class="panel">
      <div class="panel-head"><h2>${ev ? "Pick models for the next run" : "Pick your models"}</h2><span class="sub">${esc(adv.note)}</span></div>
      <ul class="facts">${adv.facts.map((f) => `<li>${esc(f)}</li>`).join("")}</ul>
      <form id="models" class="models">${adv.models.map((m) => `<label class="model fit-${esc(m.fit.replace(/ /g, "-"))}">
        <input type="checkbox" name="m" value="${esc(m.model)}" ${adv.current.includes(m.model) ? "checked" : ""}>
        <div><div class="mhead"><b>${esc(m.title)}</b> <span class="tag fit">${esc(m.fit)}</span>${adv.recommended.includes(m.model) ? ' <span class="tag rec">ATLAS would try</span>' : ""}</div>
        <p class="sub">${esc(m.how)}</p><p><i>For your data:</i> ${esc(m.reasons.join("; "))}.</p>
        <p class="sub"><i>Good at</i> ${esc(m.good_at)} · <i>weak at</i> ${esc(m.weak_at)} · ${esc(m.speed)}</p></div></label>`).join("")}
        <div class="actions"><button type="button" class="btn" id="save-models">Save choice as a new version</button>
          <button type="button" class="btn primary" data-act="train" ${r?.ready_to_train ? "" : "disabled"}>Train ${adv.current.length} model type${adv.current.length === 1 ? "" : "s"}</button>
          <span class="sub">${r?.ready_to_train ? "The baseline always trains too." : esc(r?.active_run ? "A run is in progress." : "Resolve the checks first.")}</span></div></form>
    </section>`;
  bindActs(el);
  $("save-models").addEventListener("click", async () => {
    const chosen = [...el.querySelectorAll('#models input[name="m"]:checked')].map((i) => i.value);
    try {
      const mv = await api(`/api/v1/missions/${S.mvId}/revise`, { models: chosen, actor: ACTOR });
      toast(`Saved v${mv.version}.`);
      await reloadProject({ mv: mv.id, view: "models" });
    } catch (err) { fail(err); }
  });
  bindLock(el, ev);
  el.querySelector("#reproduce")?.addEventListener("click", async () => {
    try {
      await api(`/api/v1/trials/${snap.selection_lock.trial_id}/reproduce`, { actor: ACTOR });
      toast("Reproduction started. Its result appears on the overview.");
      await reloadProject({ run: S.runId, view: "models" });
    } catch (err) { fail(err); }
  });
}

function resultsHtml(ev, fe, snap, cap) {
  const p = ev.primary_metric.name;
  const base = ev.leaderboard.find((x) => x.trial_id === ev.baseline_trial_id);
  const chosenId = snap.selection_lock?.trial_id || ev.recommended_trial_id || ev.leaderboard.find((x) => x.trial_id !== ev.baseline_trial_id)?.trial_id;
  const chosen = ev.leaderboard.find((x) => x.trial_id === chosenId);
  if (!chosen || !base) return `<section class="panel"><p class="sub">${esc(ev.reasons.join(" "))}</p></section>`;
  const rows = [
    { label: "Validation baseline", v: base.validation[p].value, lo: base.validation[p].ci_low, hi: base.validation[p].ci_high, cls: "base" },
    { label: "Validation model", v: chosen.validation[p].value, lo: chosen.validation[p].ci_low, hi: chosen.validation[p].ci_high, cls: "model" },
  ];
  if (fe) rows.push(
    { label: "Final baseline", v: fe.baseline[p].value, lo: fe.baseline[p].ci_low, hi: fe.baseline[p].ci_high, cls: "base" },
    { label: "Final model", v: fe.selected[p].value, lo: fe.selected[p].ci_low, hi: fe.selected[p].ci_high, cls: "model final" },
  );
  const max = Math.min(1, Math.max(0.2, ...rows.map((r) => r.hi ?? r.v)) * 1.1);
  const mc = ev.model_choice;
  const locked = snap.selection_lock?.trial_id;
  const rate = S.cols?.base_rate;
  const title = fe ? headline() : ev.recommended_trial_id ? `${TITLES[chosen.adapter]} beat the baseline on validation.` : "No model beat the baseline.";
  return `<section class="decision ${ev.recommended_trial_id ? (fe ? "done" : "now") : "warn"}">
      <p class="kicker">${fe ? "Final result" : "Validation result"}</p><h1>${esc(title)}</h1>
      <p class="sub">${esc(p.replace(/_/g, " "))}: higher means the model ranks the rows that had the outcome nearer the top. Dots are scores; lines are 95% intervals.</p>
      ${dotChart(rows, max)}
      <p>${fe ? esc(finalSentence()) : ev.recommended_trial_id ? `Paired gain over the baseline on validation: <b>${sgn(chosen.vs_baseline.delta)}</b> (95% interval ${sgn(chosen.vs_baseline.ci_low)} to ${sgn(chosen.vs_baseline.ci_high)}).` : esc(mc?.summary || "")}</p>
      <p class="sub">Baseline: gives every row the same score, the training rate of the outcome${rate ? ` (${pct(rate)})` : ""}. A model has to beat it to be worth its complexity.</p>
      ${(snap.holdout_prior_uses || []).length ? `<p class="flag">These final-test rows were already used by ${esc(snap.holdout_prior_uses.join(", "))}; a new final score is not independent.</p>` : ""}
      <div class="actions">${fe ? `<a class="btn primary" href="/api/v1/runs/${esc(S.runId)}/report">Download report</a><a class="btn" href="/api/v1/runs/${esc(S.runId)}/export">Export summary (JSON)</a><button class="btn" id="reproduce">Reproduce the locked model</button>` : ev.recommended_trial_id && !locked ? `<button class="btn primary" id="approve">Approve the final test for ${esc(TITLES[chosen.adapter])}</button><a class="btn" href="/api/v1/runs/${esc(S.runId)}/report">Download report</a>` : !locked ? `<a class="btn primary" href="/api/v1/runs/${esc(S.runId)}/report">Save findings (report)</a>` : ""}</div>
      <div id="lock-confirm"></div>
    </section>
    ${mc ? `<section class="panel"><div class="panel-head"><h2>Every model type, validation window</h2><span class="sub">${esc(mc.summary)}</span></div>
      <div class="table-wrap"><table class="board"><thead><tr><th>Model type</th><th>${esc(p.replace(/_/g, " "))}</th><th>vs baseline</th><th>vs the best</th><th>Verdict</th><th></th></tr></thead><tbody>
      <tr class="base-row"><td>Baseline</td><td>${fix(base.validation[p].value)}</td><td>reference</td><td></td><td>scores everyone alike</td><td></td></tr>
      ${mc.types.map((t) => {
        const vb = t.vs_baseline || {}, d = t.best_minus_this || {};
        return `<tr><td>${esc(t.title)}</td><td>${fix(t.value)}</td>
          <td>${vb.ci_low !== undefined && vb.ci_low !== null ? `${sgn(vb.delta)} <span class="sub">(${sgn(vb.ci_low)} to ${sgn(vb.ci_high)})</span>` : "n/a"}</td>
          <td>${d.ci_low !== undefined && d.ci_low !== null ? `${sgn(-d.delta)} <span class="sub">(${sgn(-d.ci_high)} to ${sgn(-d.ci_low)})</span>` : ""}</td>
          <td>${esc(t.verdict)}${t.trial_id === ev.recommended_trial_id ? ' <span class="tag rec">ATLAS pick</span>' : ""}${t.trial_id === locked ? ' <span class="tag rec">locked</span>' : ""}</td>
          <td>${!locked && t.trial_id !== ev.recommended_trial_id ? `<button class="link" data-override="${esc(t.trial_id)}">Choose instead…</button>` : ""}</td></tr>`;
      }).join("")}</tbody></table></div>
      <p class="sub">Intervals are 95% paired bootstrap intervals over ${esc(ev.uncertainty.unit)} on the same validation rows. "Tied" means the gap could be luck; pick on other grounds, such as explainability or speed.</p></section>` : ""}
    ${cap ? `<section class="panel"><div class="panel-head"><h2>What could you do with it?</h2><span class="sub">${esc(cap.scope)} · ${int(cap.positives)} of ${int(cap.rows_scored)} had the outcome</span></div>
      <div class="table-wrap"><table class="board"><thead><tr><th>If you can act on</th><th>Model finds</th><th>Precision</th><th>Recall</th><th>Random picks find</th></tr></thead><tbody>
      ${cap.table.map((c) => `<tr><td>top ${int(c.k)} (${pct(c.share_of_rows, 0)})</td><td>${int(c.hits)}</td><td>${pct(c.precision)}</td><td>${pct(c.recall)}</td><td>${c.random_hits.toFixed(1)}</td></tr>`).join("")}</tbody></table></div>
      <p class="sub">${esc(cap.note)}</p></section>` : ""}`;
}

function bindLock(el, ev) {
  const box = el.querySelector("#lock-confirm");
  if (!box) return;
  const confirm = (trialId, override) => {
    const t = ev.leaderboard.find((x) => x.trial_id === trialId);
    box.innerHTML = `<form class="confirm" id="lock-form">
      <h3>${override ? "Override ATLAS's recommendation?" : "Approve the one-time final test?"}</h3>
      <p>This locks <b>${esc(TITLES[t.adapter])}</b> (${esc(trialId)}), refits it on training and validation rows, and scores it once on the sealed final-test rows. You can't pick again for this run afterwards.</p>
      ${override ? `<label>Why choose this one? (recorded with your decision, at least 10 characters)<textarea name="why" required minlength="10" rows="2"></textarea></label>` : ""}
      <label class="check"><input type="checkbox" name="ok" required> I understand the final test can be used once.</label>
      <div class="actions"><button class="btn primary">Lock and score</button><button type="button" class="btn" id="lock-cancel">Not now</button></div></form>`;
    $("lock-cancel").addEventListener("click", () => (box.innerHTML = ""));
    $("lock-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const f = e.target;
      try {
        await api(`/api/v1/runs/${S.runId}/selection`, override ? { trial_id: trialId, rationale: f.why.value.trim(), actor: ACTOR } : { actor: ACTOR });
        toast("Locked. Scoring the final test…");
        await reloadProject({ run: S.runId, view: "models" });
      } catch (err) { fail(err); }
    });
    box.querySelector("textarea, input")?.focus();
  };
  el.querySelector("#approve")?.addEventListener("click", () => confirm(ev.recommended_trial_id, false));
  el.querySelectorAll("[data-override]").forEach((b) => b.addEventListener("click", () => confirm(b.dataset.override, true)));
}

// ------------------------------------------------------------------ Variables and weights

async function renderVariables(el) {
  const gen = S.gen;
  const v = await current(`/api/v1/missions/${S.mvId}/variables`, gen);
  const ev = S.snap?.evaluation;
  const w = ev ? await current(`/api/v1/runs/${S.runId}/weights`, gen).catch(() => null) : null;
  const used = [...v.numeric.map((c) => [c, "numeric", "median of the training fold fills gaps, plus a 0/1 missing flag; standardized"]), ...v.categorical.map((c) => [c, "category", "one column per value; a blank becomes its own value; values unseen in training count as none"])];
  const imp = {};
  (w?.models || []).forEach((m) => (m.weights?.permutation?.variables || []).forEach((p) => ((imp[p.variable] ||= {})[m.model] = p.drop_mean)));
  const impCell = (name) => Object.entries(imp[name] || {}).map(([m, d]) => `<span class="sub">${esc(TITLES[m].split(" ")[0])} ${sgn(d, 3)}</span>`).join(" ");
  el.innerHTML = `
    <div class="wb-vars">
      <section class="panel">
        <div class="panel-head"><h2>Variables the models use</h2><span class="sub">${used.length + v.derived.length} in use</span></div>
        <form id="vars"><div class="table-wrap"><table class="board vars"><thead><tr><th>Use</th><th>Variable</th><th>How it is prepared (fitted on training rows only)</th><th>Importance</th></tr></thead><tbody>
          ${used.map(([c, k, how]) => `<tr><td><input type="checkbox" name="use" value="${esc(c)}" checked aria-label="use ${esc(c)}"></td><td><b>${esc(c)}</b><br><span class="sub">${k}</span></td><td class="sub">${how}</td><td>${impCell(c)}</td></tr>`).join("")}
          ${v.derived.map((d) => `<tr><td><input type="checkbox" disabled checked title="switch date variables off below"></td><td><b>${esc(d.name)}</b><br><span class="tag rec">built by ATLAS</span></td><td class="sub">${esc(d.rule)}. A payment 12 days before the prediction date becomes 12; a date after it becomes missing.</td><td>${impCell(d.name)}</td></tr>`).join("")}
          ${v.excluded.map((c) => `<tr class="off"><td><input type="checkbox" name="use" value="${esc(c)}" aria-label="use ${esc(c)}"></td><td>${esc(c)}</td><td class="sub">${esc(v.dropped[c] || "excluded")}</td><td></td></tr>`).join("")}
        </tbody></table></div>
        <label class="check"><input type="checkbox" id="dates" ${v.engineer_date_features ? "checked" : ""}> Build "days since" variables from other date columns</label>
        <div class="actions"><button class="btn primary">Save variables as a new version</button></div></form>
        <h2 class="gap">Never used</h2>
        <ul class="plain">${Object.entries(v.dropped).filter(([c]) => !v.excluded.includes(c)).map(([c, why]) => `<li><b>${esc(c)}</b> <span class="sub">${esc(why)}</span></li>`).join("")}</ul>
      </section>
      <section class="panel"><div class="panel-head"><h2>What the models rely on</h2>${S.runId ? `<span class="sub mono">${esc(S.runId)}</span>` : ""}</div>
        ${!w ? '<p class="sub">Train models to see what they rely on.</p>' : w.models.map(weightsHtml).join("")}</section>
    </div>`;
  $("vars").addEventListener("submit", async (e) => {
    e.preventDefault();
    const boxes = [...el.querySelectorAll('#vars input[name="use"]')];
    const drop = boxes.filter((b) => !b.checked && !v.excluded.includes(b.value)).map((b) => b.value);
    const keep = boxes.filter((b) => b.checked && v.excluded.includes(b.value)).map((b) => b.value);
    const dates = $("dates").checked;
    try {
      const mv = await api(`/api/v1/missions/${S.mvId}/revise`, { drop, keep, date_features: dates === v.engineer_date_features ? null : dates, actor: ACTOR });
      toast(`Saved v${mv.version} and checked it again.`);
      await reloadProject({ mv: mv.id, view: "variables" });
    } catch (err) { fail(err); }
  });
}

function weightsHtml(m) {
  const w = m.weights || {};
  const perm = (w.permutation?.variables || []).slice(0, 12);
  const top = Math.max(1e-9, ...perm.map((p) => Math.abs(p.drop_mean)));
  const coef = (w.coefficients?.features || []).slice(0, 12);
  const ctop = Math.max(1e-9, ...coef.map((c) => Math.abs(c.weight)));
  return `<div class="weights"><h3>${esc(TITLES[m.model] || m.model)}</h3>
    <p class="sub">Importance: how much ${esc((w.metric || "the score").replace(/_/g, " "))} drops when one variable is shuffled (± its spread over ${3} shuffles). Ties within the spread are not meaningful.</p>
    <div class="table-wrap"><table class="bars"><tbody>${perm.map((p) => `<tr><td class="lbl">${esc(p.variable)}</td><td><div class="bar imp"><i style="width:${Math.max(0, (100 * p.drop_mean) / top)}%"></i></div></td><td class="n">${sgn(p.drop_mean)} ± ${fix(p.drop_std, 4)}</td></tr>`).join("")}</tbody></table></div>
    ${coef.length ? `<p class="sub">Weights and direction (logistic regression only): <span class="up">gold raises</span> the prediction, <span class="down">blue lowers</span> it. Per standard deviation; a category value is compared with that variable's average value.</p>
      <div class="table-wrap"><table class="bars coef"><tbody>${coef.map((c) => `<tr><td class="lbl">${esc(c.feature.split("__").pop())}</td><td><div class="bar two ${c.weight >= 0 ? "up" : "down"}"><i style="width:${(50 * Math.abs(c.weight)) / ctop}%"></i></div></td><td class="n">${sgn(c.weight, 3)} · odds ×${c.odds_ratio.toFixed(2)}</td></tr>`).join("")}</tbody></table></div>`
      : '<p class="sub">Tree models have no single direction per variable; importance shows how much they rely on it.</p>'}</div>`;
}

// ------------------------------------------------------------------ Pipeline: tasks, trials, inspector, events

function renderPipeline(el) {
  const snap = S.snap;
  if (!snap) { el.innerHTML = '<div class="panel"><p class="sub">Nothing trained for this version yet, so there is no pipeline to show.</p></div>'; return; }
  el.innerHTML = `
    <div class="pipe">
      <section class="panel"><div class="panel-head"><h2>Tasks</h2><span class="sub">Real tasks and their stored states. Select one for details.</span></div>
        <div class="graph-wrap"><svg id="graph" role="img" aria-label="Task graph"></svg></div>
        <ol class="tasklist" id="tasklist">${snap.tasks.map((t) => `<li><button data-task="${esc(t.id)}" class="st-${esc(t.state)}">${esc(t.name)} <span>${esc(t.state)} · attempt ${t.attempt}/${t.max_attempts}</span></button></li>`).join("")}</ol>
        <div class="actions">${working(snap) ? '<button class="btn" data-act="cancel">Cancel run</button>' : ""}</div>
      </section>
      <section class="panel"><h2>Inspector</h2><div id="inspector" class="inspector"><p class="sub">Select a task.</p></div></section>
      <section class="panel events"><div class="panel-head"><h2>Event stream</h2><span class="stream" id="stream"><span class="dot"></span><span class="label">connecting</span></span></div><ol id="events" class="events"></ol></section>
    </div>`;
  bindActs(el);
  renderGraph(snap.tasks);
  el.querySelectorAll("[data-task]").forEach((b) => b.addEventListener("click", () => inspectTask(snap.tasks.find((t) => t.id === b.dataset.task))));
  S.cursor = 0;
  connect(S.projectId);
}

function renderGraph(tasks) {
  const svg = $("graph");
  if (!svg) return;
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
  svg.style.width = `${width}px`;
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
    const sel = S.selected === `task:${t.id}` ? " sel" : "";
    nodes += `<g class="node ${esc(t.state)}${sel}" data-id="${esc(t.id)}" tabindex="0" role="button" aria-label="${esc(t.name)} ${esc(t.state)}">
      <rect x="${p.x}" y="${p.y}" width="${W}" height="${H}"/>
      <text x="${p.x + 8}" y="${p.y + 14}">${esc(t.name.replace("trial_", ""))}</text>
      <text class="st" x="${p.x + 8}" y="${p.y + 27}">${esc(t.state)} · attempt ${t.attempt}/${t.max_attempts}</text></g>`;
  });
  svg.innerHTML = edges + nodes;
  svg.querySelectorAll(".node").forEach((g) => {
    const open = () => inspectTask(tasks.find((t) => t.id === g.dataset.id));
    g.addEventListener("click", open);
    g.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); open(); } });
  });
}

const dl = (rows) => `<dl>${rows.map(([k, v]) => `<dt>${esc(k)}</dt><dd>${esc(v)}</dd>`).join("")}</dl>`;

async function inspectTask(t) {
  S.selected = `task:${t.id}`;
  renderGraph(S.snap.tasks);
  $("inspector").innerHTML = `<h3>${esc(t.name)}</h3>${dl([["state", t.state], ["kind", t.kind], ["attempt", `${t.attempt} of ${t.max_attempts}`], ["updated", t.updated_at], ["depends on", t.deps.map((d) => d.task).join(", ") || "nothing"]])}
    ${t.error ? `<h4>Error</h4><pre>${esc(t.error)}</pre>` : ""}${t.result ? `<details><summary>Result</summary><pre>${esc(JSON.stringify(t.result, null, 2))}</pre></details>` : ""}`;
  if (t.result?.trial_id) {
    const gen = S.gen;
    try {
      const tr = await current(`/api/v1/trials/${t.result.trial_id}`, gen);
      const m = tr.manifest;
      $("inspector").insertAdjacentHTML("beforeend", `<h4>${esc(TITLES[tr.adapter] || tr.adapter)}</h4>${dl([["params", JSON.stringify(tr.params)], ["seed", tr.seed], ["duration", `${tr.duration_s} s`]])}
        <details><summary>Reproducibility</summary>${m ? dl([["dataset sha256", m.dataset.content_hash.slice(0, 24)], ["split scope", m.split.scope_hash.slice(0, 24)], ["predictions", m.predictions_hash.slice(0, 24)], ["python", m.environment.python], ["scikit-learn", m.environment.packages["scikit-learn"]]]) : ""}</details>
        <details><summary>Metrics</summary><pre>${esc(tr.metrics.filter((x) => x.scope !== "cv_fold").map((x) => `${x.scope} ${x.name} ${x.value === null ? "undefined" : x.value.toFixed(4)}`).join("\n"))}</pre></details>`);
    } catch (err) { fail(err); }
  }
}

function eventLine(ev) {
  const p = ev.payload;
  const summary = p.error || p.reasons?.join("; ") || p.reason || (p.to_state ? `${p.from_state} → ${p.to_state}` : "") || p.check || p.trial_id || p.task_id || "";
  const cls = /failed|blocked|denied|rejected/.test(ev.type) ? "fail" : /succeeded|completed|approved|locked/.test(ev.type) ? "ok" : "";
  return `<li class="${cls}"><span>#${ev.sequence}</span><span>${esc(ev.timestamp.slice(11, 19))}</span><span class="t">${esc(ev.type)}</span><span>${esc(summary)}</span></li>`;
}

function connect(pid) {
  if (S.source) S.source.close();
  if (!pid) return;
  const src = new EventSource(`/api/v1/projects/${pid}/events?after=${S.cursor}`);
  S.source = src;
  const status = () => $("stream");
  src.onopen = () => { const s = status(); if (s) { s.className = "stream live"; s.querySelector(".label").textContent = "live"; } };
  src.onerror = () => { const s = status(); if (s) { s.className = "stream stale"; s.querySelector(".label").textContent = "reconnecting"; } };
  const handler = (msg) => {
    const ev = JSON.parse(msg.data);
    if (pid !== S.projectId) return; // a late event from the previous project
    S.cursor = Math.max(S.cursor, ev.sequence);
    const list = $("events");
    if (list && (!ev.run_id || ev.run_id === S.runId)) {
      list.insertAdjacentHTML("afterbegin", eventLine(ev));
      while (list.children.length > 300) list.lastChild.remove();
    }
  };
  ["dataset.ingested", "finding.created", "finding.dispositioned", "mission.versioned", "plan.approved", "run.state_changed", "run.blocked", "run.completed",
   "task.queued", "task.started", "task.succeeded", "task.failed", "task.canceled", "task.recovered", "trial.completed", "evaluation.completed",
   "selection.locked", "finaltest.completed", "access.denied", "reproduction.completed"].forEach((k) => src.addEventListener(k, handler));
}

// ------------------------------------------------------------------ boot

$("project").addEventListener("change", (e) => (e.target.value ? select({ project: e.target.value, view: "overview" }) : select({ project: null, view: "start" })));
$("version").addEventListener("change", (e) => select({ mv: e.target.value }));
$("run").addEventListener("change", (e) => select({ run: e.target.value }));
$("new").addEventListener("click", () => { S.upload = null; select({ project: null, view: "start" }); });
document.querySelectorAll("#views button").forEach((b) => b.addEventListener("click", () => go(b.dataset.view)));

(async () => {
  try {
    [S.health, S.projects] = await Promise.all([api("/api/v1/health"), api("/api/v1/projects")]);
  } catch (err) { fail(err); }
  const q = new URLSearchParams(location.search);
  const project = q.get("project");
  const valid = project && S.projects.some((p) => p.id === project);
  if (valid) await select({ project, mv: q.get("mv") || undefined, run: q.get("run") || undefined, view: q.get("view") || "overview" });
  else await select({ view: "start" }, { keepView: true });
})();

window.__atlas = S; // read-only hook for the browser tests
