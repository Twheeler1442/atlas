// ATLAS workbench: Data, Findings, Models and Variables tabs. Every value comes from the API.
const $ = (id) => document.getElementById(id);
const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const pct = (v, d = 1) => (v === null || v === undefined ? "n/a" : `${(100 * v).toFixed(d)}%`);
const fix = (v, d = 4) => (v === null || v === undefined ? "n/a" : Number(v).toFixed(d));
const sgn = (v, d = 4) => (v === null || v === undefined ? "n/a" : `${v >= 0 ? "+" : ""}${Number(v).toFixed(d)}`);

async function api(path, body) {
  const r = await fetch(path, body === undefined ? {} : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const data = await r.json().catch(() => ({}));
  if (!r.ok) {
    const d = data.detail;
    throw new Error(Array.isArray(d) ? d.map((x) => (typeof x === "string" ? x : x.msg || JSON.stringify(x))).join("; ") : d || `${r.status}`);
  }
  return data;
}

const wb = { tab: "run", projectId: null, project: null, mvId: null, mv: null, rows: { offset: 0, sort: null, desc: false, q: "" }, column: null, poll: null };

// ------------------------------------------------------------------ tabs and mission selection

function showTab(tab) {
  wb.tab = tab;
  document.querySelectorAll(".tabs button").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.tab === tab)));
  const run = tab === "run";
  document.querySelector("main.grid").hidden = !run;
  document.querySelector("footer.console").hidden = !run;
  $("workbench").hidden = run;
  document.body.classList.toggle("wb-on", !run);
  if (!run) render().catch(showError);
}

function showError(err) {
  $("wb-body").innerHTML = `<div class="panel"><p class="err">${esc(err.message || err)}</p></div>`;
}

function toast(msg, bad = false) {
  const t = $("wb-toast");
  t.textContent = msg;
  t.className = `toast ${bad ? "bad" : ""}`;
  t.hidden = false;
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => (t.hidden = true), 6000);
}

async function loadProject(pid) {
  if (!pid || pid === "no projects") return;
  wb.projectId = pid;
  wb.project = await api(`/api/v1/projects/${pid}`);
  const missions = wb.project.missions || [];
  const sel = $("wb-mission");
  sel.innerHTML = missions
    .slice()
    .reverse()
    .map((m) => `<option value="${esc(m.id)}">${esc(m.name)} v${m.version}: ${esc((m.change_reason || "").slice(0, 60))}</option>`)
    .join("") || "<option>no missions yet</option>";
  if (missions.length) await selectMission(missions[missions.length - 1].id);
}

async function selectMission(mvId) {
  wb.mvId = mvId;
  $("wb-mission").value = mvId;
  wb.mv = await api(`/api/v1/missions/${mvId}`);
  wb.rows.offset = 0;
  if (wb.tab !== "run") await render();
}

async function refreshProject(selectMv) {
  wb.project = await api(`/api/v1/projects/${wb.projectId}`);
  const keep = selectMv || wb.mvId;
  await loadProject(wb.projectId);
  if (keep) await selectMission(keep);
  wb.ignoreChange = true;
  $("project").dispatchEvent(new Event("change")); // let the run dashboard pick up new runs
  wb.ignoreChange = false;
}

function runsForMission() {
  return (wb.project?.runs || []).filter((r) => r.mission_version_id === wb.mvId);
}

async function render() {
  if (!wb.mv) {
    $("wb-body").innerHTML = `<div class="panel"><p class="sub">No mission yet. Put a CSV in <code>data/</code> and run <code>atlas start data/your_file.csv</code>, then reload.</p></div>`;
    return;
  }
  if (wb.tab === "data") return renderData();
  if (wb.tab === "findings") return renderFindings();
  if (wb.tab === "models") return renderModels();
  if (wb.tab === "variables") return renderVariables();
}

// ------------------------------------------------------------------ Data

async function renderData() {
  const ds = wb.mv.dataset_version_id;
  const cols = await api(`/api/v1/datasets/${ds}/columns?mission_version_id=${wb.mvId}`);
  wb.cols = cols;
  if (!wb.column || !cols.columns.find((c) => c.name === wb.column)) wb.column = cols.columns.find((c) => c.role === "feature")?.name || cols.columns[0].name;
  $("wb-body").innerHTML = `
    <div class="wb-data">
      <section class="panel colist">
        <h2>Columns <span class="sub">${cols.columns.length}, ${cols.rows.toLocaleString()} rows</span></h2>
        <p class="sub">Outcome <b>${esc(cols.target)} = ${esc(cols.positive_label)}</b> in ${pct(cols.base_rate)} of rows overall.</p>
        <ul class="cols">${cols.columns
          .map(
            (c) => `<li tabindex="0" data-col="${esc(c.name)}" class="${c.name === wb.column ? "on" : ""}">
              <span class="cname">${esc(c.name)}</span>
              <span class="tag role-${esc(c.role)}">${esc(c.role === "feature" ? c.type : c.role)}</span>
              <span class="sub">${c.missing ? pct(c.missing_pct) + " missing · " : ""}${c.distinct.toLocaleString()} distinct</span>
            </li>`
          )
          .join("")}</ul>
      </section>
      <section class="panel coldetail" id="wb-col"></section>
      <section class="panel rowview">
        <div class="panel-head"><h2>Rows</h2>
          <form id="wb-search" class="search"><input id="wb-q" placeholder="search all columns" value="${esc(wb.rows.q)}"><button>Search</button></form>
        </div>
        <div id="wb-rows"></div>
      </section>
    </div>`;
  document.querySelectorAll(".cols li").forEach((li) => {
    const pick = () => { wb.column = li.dataset.col; document.querySelectorAll(".cols li").forEach((x) => x.classList.toggle("on", x === li)); renderColumn(); };
    li.addEventListener("click", pick);
    li.addEventListener("keydown", (e) => e.key === "Enter" && pick());
  });
  $("wb-search").addEventListener("submit", (e) => { e.preventDefault(); wb.rows.q = $("wb-q").value; wb.rows.offset = 0; renderRows(); });
  renderColumn();
  await renderRows();
}

function renderColumn() {
  const c = wb.cols.columns.find((x) => x.name === wb.column);
  const base = wb.cols.base_rate;
  const maxCount = Math.max(1, ...c.bars.map((b) => b.count));
  const maxRate = Math.max(base || 0, ...c.bars.map((b) => b.rate || 0)) || 1;
  const stats = c.stats ? Object.entries(c.stats).map(([k, v]) => `<span><i>${esc(k)}</i> ${esc(typeof v === "number" ? Number(v.toPrecision(5)) : v)}</span>`).join("") : "";
  const finding = (window.__wbFindings || []).filter((f) => (f.affected_columns || []).includes(c.name));
  $("wb-col").innerHTML = `
    <div class="panel-head"><h2>${esc(c.name)} <span class="tag role-${esc(c.role)}">${esc(c.role)}</span> <span class="tag">${esc(c.type)}</span></h2>
    <span class="sub">${c.missing.toLocaleString()} missing (${pct(c.missing_pct)}), ${c.distinct.toLocaleString()} distinct</span></div>
    <div class="stats">${stats}</div>
    ${finding.map((f) => `<p class="flag sev-${esc(f.severity)}">${esc(f.severity)}: ${esc(f.explanation.what)} <a href="#" data-goto="findings">see finding</a></p>`).join("")}
    <table class="bars"><thead><tr><th>${esc(c.bins)}</th><th>rows</th><th>outcome rate <span class="sub">(line = ${pct(base)} average)</span></th></tr></thead><tbody>
    ${c.bars
      .map((b) => {
        const lift = b.rate !== null && base ? b.rate / base : null;
        const cls = lift === null ? "" : lift >= 1.5 ? "hi" : lift <= 0.67 ? "lo" : "";
        return `<tr><td class="lbl">${esc(b.label)}</td>
          <td><div class="bar"><i style="width:${(100 * b.count) / maxCount}%"></i></div><span class="n">${b.count.toLocaleString()}</span></td>
          <td><div class="bar rate ${cls}"><i style="width:${b.rate === null ? 0 : (100 * b.rate) / maxRate}%"></i><b style="left:${(100 * (base || 0)) / maxRate}%"></b></div>
            <span class="n">${b.rate === null ? "" : pct(b.rate)}${lift !== null ? ` (${lift.toFixed(1)}x)` : ""}</span></td></tr>`;
      })
      .join("")}</tbody></table>
    <p class="sub">Bars to the right of the line mean the outcome is more common in those rows. ${c.role === "target" ? "This is the outcome itself." : ""}</p>`;
  $("wb-col").querySelectorAll("[data-goto]").forEach((a) => a.addEventListener("click", (e) => { e.preventDefault(); showTab(a.dataset.goto); }));
}

async function renderRows() {
  const ds = wb.mv.dataset_version_id;
  const r = wb.rows;
  const qs = new URLSearchParams({ offset: r.offset, limit: 50, desc: r.desc });
  if (r.sort) qs.set("sort", r.sort);
  if (r.q) qs.set("q", r.q);
  let page;
  try {
    page = await api(`/api/v1/datasets/${ds}/rows?${qs}`);
  } catch (err) {
    $("wb-rows").innerHTML = `<p class="sub">${esc(err.message)}</p>`;
    return;
  }
  const roles = Object.fromEntries(wb.cols.columns.map((c) => [c.name, c.role]));
  $("wb-rows").innerHTML = `
    <div class="table-wrap rows"><table class="grid-t"><thead><tr><th>#</th>${page.columns
      .map((c) => `<th data-sort="${esc(c)}" class="role-${esc(roles[c])}">${esc(c)}${r.sort === c ? (r.desc ? " ▼" : " ▲") : ""}</th>`)
      .join("")}</tr></thead><tbody>${page.rows
      .map((row, i) => `<tr><td class="sub">${page.row_numbers[i]}</td>${row.map((v) => `<td>${v === null ? '<span class="na">blank</span>' : esc(v)}</td>`).join("")}</tr>`)
      .join("")}</tbody></table></div>
    <div class="pager"><button id="wb-prev" ${r.offset === 0 ? "disabled" : ""}>Previous</button>
      <span class="sub">${page.total ? `${(r.offset + 1).toLocaleString()} to ${Math.min(r.offset + 50, page.total).toLocaleString()} of ${page.total.toLocaleString()}` : "no matching rows"}</span>
      <button id="wb-next" ${r.offset + 50 >= page.total ? "disabled" : ""}>Next</button>
      <span class="sub">Click a column name to sort. Rows are only visible on this machine.</span></div>`;
  $("wb-rows").querySelectorAll("th[data-sort]").forEach((th) =>
    th.addEventListener("click", () => { r.desc = r.sort === th.dataset.sort ? !r.desc : false; r.sort = th.dataset.sort; r.offset = 0; renderRows(); })
  );
  $("wb-prev").addEventListener("click", () => { r.offset = Math.max(0, r.offset - 50); renderRows(); });
  $("wb-next").addEventListener("click", () => { r.offset += 50; renderRows(); });
}

// ------------------------------------------------------------------ Findings

async function renderFindings() {
  const fs = await api(`/api/v1/missions/${wb.mvId}/findings`);
  window.__wbFindings = fs;
  const blocking = fs.filter((f) => f.status === "open" && f.explanation.blocks_training).length;
  const accepted = fs.filter((f) => f.status === "accepted").length;
  $("wb-body").innerHTML = `
    <section class="panel">
      <div class="panel-head"><h2>Findings, explained</h2>
        <span class="sub">${fs.length} findings · ${blocking ? `<b class="warn">${blocking} block training</b>` : "nothing blocks training"}</span></div>
      <p class="sub">Decide each one: <b>Accept</b> applies ATLAS's fix, <b>Justify</b> keeps things as they are with your reason on record, <b>Dismiss</b> says the finding is wrong. Then press <b>Apply decisions</b> to make a new mission version.</p>
      <div class="actions"><button id="wb-apply" class="primary" ${accepted ? "" : "disabled"}>Apply decisions → new version</button></div>
    </section>
    ${fs
      .map((f) => {
        const e = f.explanation;
        const open = f.status === "open";
        return `<article class="panel finding sev-${esc(f.severity)}">
          <div class="panel-head"><h3><span class="sev">${esc(f.severity)}</span> ${esc(e.what)}</h3><span class="tag status-${esc(f.status)}">${esc(f.status)}</span></div>
          <p class="evidence mono">${esc(f.check)} · ${esc((f.affected_columns || []).join(", ") || "whole dataset")} · ${esc(e.evidence)}</p>
          <dl><dt>Why it matters</dt><dd>${esc(e.why)}</dd>
              <dt>ATLAS suggests</dt><dd>${esc(e.recommend)}</dd>
              <dt>The fix</dt><dd>${esc(e.fix)}</dd>
              <dt>Severity</dt><dd>${esc(e.severity_meaning)}</dd></dl>
          ${open && f.severity !== "info"
            ? `<form class="decide" data-id="${esc(f.finding_id)}">
                <input name="why" placeholder="your reason (required)" required minlength="3">
                <button name="s" value="accepted" class="primary">Accept</button>
                <button name="s" value="justified">Justify</button>
                <button name="s" value="dismissed">Dismiss</button></form>`
            : ""}
          ${(f.affected_columns || []).length ? `<a href="#" class="sub" data-col="${esc(f.affected_columns[0])}">look at ${esc(f.affected_columns[0])} in the data</a>` : ""}
        </article>`;
      })
      .join("")}`;
  document.querySelectorAll("form.decide").forEach((form) => {
    let status = "accepted";
    form.querySelectorAll("button").forEach((b) => b.addEventListener("click", () => (status = b.value)));
    form.addEventListener("submit", async (e) => {
      e.preventDefault();
      try {
        await api(`/api/v1/findings/${form.dataset.id}/disposition`, { status, rationale: form.why.value, actor: "user:command-center" });
        toast(`Recorded: ${status}.`);
        renderFindings();
      } catch (err) { toast(err.message, true); }
    });
  });
  document.querySelectorAll("a[data-col]").forEach((a) => a.addEventListener("click", (e) => { e.preventDefault(); wb.column = a.dataset.col; showTab("data"); }));
  $("wb-apply").addEventListener("click", async () => {
    try {
      const mv = await api(`/api/v1/missions/${wb.mvId}/versions`, { actor: "user:command-center" });
      await api(`/api/v1/missions/${mv.id}/investigate`, {});
      toast(`New version v${mv.version}: ${mv.change_reason || "decisions applied"}`);
      await refreshProject(mv.id);
    } catch (err) { toast(err.message, true); }
  });
}

// ------------------------------------------------------------------ Models

function holdoutHtml(snap) {
  const lock = snap?.selection_lock, fe = snap?.final_evaluation;
  if (!lock) return "";
  if (!fe) return `<div class="holdout"><h2>Holdout</h2><p class="sub">Locked ${esc(lock.trial_id)}. Scoring on the sealed holdout…</p></div>`;
  const p = fe.primary_metric, d = fe.selected_vs_baseline;
  return `<div class="holdout"><h2>Holdout result: the honest final score</h2>
    <p>Your locked model scored <b>${fix(fe.selected[p].value)}</b> ${esc(p)} on ${fe.holdout_rows.toLocaleString()} rows it never saw (baseline ${fix(fe.baseline[p].value)}).
    Gain ${sgn(d.delta)} <span class="sub">(95% interval ${sgn(d.ci_low)} to ${sgn(d.ci_high)})</span>.</p>
    <p class="sub">${esc(fe.statement)}.</p></div>`;
}

function modelChoiceHtml(mc, ev, locked) {
  if (!mc) return "";
  return `<div class="verdict"><p><b>${esc(mc.summary)}</b></p>
    <table class="board"><thead><tr><th>Model type</th><th>Best ${esc(mc.primary_metric)}</th><th>vs baseline</th><th>vs the best</th><th>Verdict</th><th></th></tr></thead><tbody>
    ${mc.types
      .map((t) => {
        const vb = t.vs_baseline || {};
        const d = t.best_minus_this || {};
        return `<tr><td>${esc(t.title)}</td><td>${fix(t.value)}</td>
          <td>${vb.ci_low !== undefined && vb.ci_low !== null ? `${sgn(vb.delta)} <span class="sub">(${sgn(vb.ci_low)} to ${sgn(vb.ci_high)})</span>` : "n/a"}</td>
          <td>${d.ci_low !== undefined && d.ci_low !== null ? `${sgn(-d.delta)} <span class="sub">(${sgn(-d.ci_high)} to ${sgn(-d.ci_low)})</span>` : ""}</td>
          <td>${esc(t.verdict)}${t.trial_id === ev.recommended_trial_id ? ' <span class="tag rec">ATLAS pick</span>' : ""}</td>
          <td>${locked ? (locked === t.trial_id ? '<span class="tag rec">locked</span>' : "") : `<button class="lock" data-trial="${esc(t.trial_id)}">Lock this one</button>`}</td></tr>`;
      })
      .join("")}</tbody></table>
    <p class="sub">Intervals are 95% paired bootstrap intervals on the validation rows. "Tied" means the gap could be luck. Locking seals your choice and scores it once on the holdout ATLAS has kept hidden; you can't pick again afterwards for this run.</p></div>`;
}

async function renderModels() {
  const adv = await api(`/api/v1/missions/${wb.mvId}/advice`);
  const runs = runsForMission();
  const run = runs[0];
  let snap = null;
  if (run) snap = await api(`/api/v1/runs/${run.id}`).catch(() => null);
  const ev = snap?.evaluation;
  const busy = snap && ["running", "evaluating", "final_test", "queued", "planning"].includes(snap.run.state) && !(ev && snap.run.state !== "final_test");
  $("wb-body").innerHTML = `
    <section class="panel">
      <div class="panel-head"><h2>Pick your models</h2><span class="sub">${esc(adv.note)}</span></div>
      <ul class="facts">${adv.facts.map((f) => `<li>${esc(f)}</li>`).join("")}</ul>
      <form id="wb-models" class="models">${adv.models
        .map(
          (m) => `<label class="model fit-${esc(m.fit.replace(/ /g, "-"))}">
            <input type="checkbox" name="m" value="${esc(m.model)}" ${adv.current.includes(m.model) ? "checked" : ""}>
            <div><div class="mhead"><b>${esc(m.title)}</b> <span class="tag">${esc(m.fit)}</span>${adv.recommended.includes(m.model) ? ' <span class="tag rec">ATLAS would try</span>' : ""}</div>
            <p class="sub">${esc(m.how)}</p>
            <p><i>For your data:</i> ${esc(m.reasons.join("; "))}.</p>
            <p class="sub"><i>Good at</i> ${esc(m.good_at)} · <i>weak at</i> ${esc(m.weak_at)} · ${esc(m.speed)}</p></div></label>`
        )
        .join("")}
        <div class="actions"><button type="button" id="wb-save-models">Save choice (new version)</button>
        <button type="button" id="wb-train" class="primary">Train ${adv.current.length} model type${adv.current.length === 1 ? "" : "s"}</button>
        <span class="sub">Train uses the saved choice: ${esc(adv.current.join(", "))}. The baseline always trains too.</span></div>
      </form>
    </section>
    <section class="panel" id="wb-results">
      <h2>Results ${run ? `<span class="sub mono">${esc(run.id)} · ${esc(snap?.run.state || run.state)}</span>` : ""}</h2>
      ${!run ? '<p class="sub">Nothing trained for this mission version yet.</p>' : ""}
      ${busy ? `<p class="sub">Training… ${snap.tasks.filter((t) => t.state === "succeeded").length} of ${snap.tasks.length} steps done. This updates by itself.</p>` : ""}
      ${snap && snap.run.state === "blocked" ? `<p class="err">Blocked: ${esc((snap.blocked_reasons || []).join("; "))}</p>` : ""}
      ${ev ? modelChoiceHtml(ev.model_choice, ev, snap.selection_lock?.trial_id) : ""}
      ${holdoutHtml(snap)}
    </section>`;
  const chosen = () => [...document.querySelectorAll('#wb-models input[name="m"]:checked')].map((i) => i.value);
  $("wb-save-models").addEventListener("click", async () => {
    try {
      const mv = await api(`/api/v1/missions/${wb.mvId}/revise`, { models: chosen(), actor: "user:command-center" });
      toast(`Saved as v${mv.version}.`);
      await refreshProject(mv.id);
    } catch (err) { toast(err.message, true); }
  });
  $("wb-train").addEventListener("click", async () => {
    const same = JSON.stringify(chosen().sort()) === JSON.stringify(adv.current.slice().sort());
    if (!same) { toast("Save your model choice first, then train.", true); return; }
    try {
      const out = await api(`/api/v1/missions/${wb.mvId}/train`, { actor: "user:command-center" });
      toast(out.worker_started ? "Training started." : "Run queued. Start a worker with: atlas worker");
      await refreshProject(wb.mvId);
    } catch (err) { toast(`Can't train yet: ${err.message}`, true); }
  });
  document.querySelectorAll("button.lock").forEach((b) =>
    b.addEventListener("click", async () => {
      try {
        await api(`/api/v1/runs/${run.id}/selection`, { trial_id: b.dataset.trial, actor: "user:command-center", rationale: "chosen in the command center" });
        toast("Locked. Scoring the holdout…");
        await refreshProject(wb.mvId);
      } catch (err) { toast(err.message, true); }
    })
  );
  clearTimeout(wb.poll);
  if (busy || snap?.run.state === "final_test") wb.poll = setTimeout(() => wb.tab === "models" && renderModels().catch(showError), 3000);
}

// ------------------------------------------------------------------ Variables

async function renderVariables() {
  const v = await api(`/api/v1/missions/${wb.mvId}/variables`);
  const run = runsForMission().find((r) => ["completed", "evaluating", "final_test"].includes(r.state));
  let w = null;
  if (run) w = await api(`/api/v1/runs/${run.id}/weights`).catch(() => null);
  const used = [...v.numeric.map((c) => [c, "numeric"]), ...v.categorical.map((c) => [c, "category"])];
  $("wb-body").innerHTML = `
    <div class="wb-vars">
      <section class="panel">
        <div class="panel-head"><h2>Variables the models use</h2><span class="sub">${used.length + v.derived.length} in use</span></div>
        <form id="wb-vars">
          <table class="board"><thead><tr><th>Use</th><th>Variable</th><th>Kind</th></tr></thead><tbody>
          ${used.map(([c, k]) => `<tr><td><input type="checkbox" name="use" value="${esc(c)}" checked></td><td>${esc(c)}</td><td class="sub">${k}</td></tr>`).join("")}
          ${v.derived.map((d) => `<tr><td><input type="checkbox" disabled checked title="turn date features off below"></td><td>${esc(d.name)} <span class="tag rec">built by ATLAS</span></td><td class="sub">${esc(d.rule)}</td></tr>`).join("")}
          ${v.excluded.map((c) => `<tr class="off"><td><input type="checkbox" name="use" value="${esc(c)}"></td><td>${esc(c)}</td><td class="sub">${esc(v.dropped[c] || "excluded")}</td></tr>`).join("")}
          </tbody></table>
          <label class="ctl"><input type="checkbox" id="wb-dates" ${v.engineer_date_features ? "checked" : ""}> Build "days since" variables from date columns (dates after the prediction date count as missing)</label>
          <p class="sub">${esc(v.missing_flags)}.</p>
          <div class="actions"><button class="primary">Save variables (new version)</button></div>
        </form>
        <h2>Never used</h2>
        <ul class="plain">${Object.entries(v.dropped).filter(([c]) => !v.excluded.includes(c)).map(([c, why]) => `<li><b>${esc(c)}</b> <span class="sub">${esc(why)}</span></li>`).join("")}</ul>
      </section>
      <section class="panel">
        <div class="panel-head"><h2>What the models rely on</h2>${run ? `<span class="sub mono">${esc(run.id)}</span>` : ""}</div>
        ${!w ? '<p class="sub">Train models to see their weights.</p>' : w.models.map(weightsHtml).join("")}
      </section>
    </div>`;
  $("wb-vars").addEventListener("submit", async (e) => {
    e.preventDefault();
    const boxes = [...document.querySelectorAll('#wb-vars input[name="use"]')];
    const drop = boxes.filter((b) => !b.checked && !v.excluded.includes(b.value)).map((b) => b.value);
    const keep = boxes.filter((b) => b.checked && v.excluded.includes(b.value)).map((b) => b.value);
    const dates = $("wb-dates").checked;
    try {
      const mv = await api(`/api/v1/missions/${wb.mvId}/revise`, { drop, keep, date_features: dates === v.engineer_date_features ? null : dates, actor: "user:command-center" });
      toast(`Saved as v${mv.version}.`);
      await refreshProject(mv.id);
    } catch (err) { toast(err.message, true); }
  });
}

const TITLES = { logistic: "Logistic regression", random_forest: "Random forest", gradient_boosting: "Gradient boosting" };

function weightsHtml(m) {
  const w = m.weights || {};
  const perm = (w.permutation?.variables || []).slice(0, 15);
  const top = Math.max(1e-9, ...perm.map((p) => Math.abs(p.drop_mean)));
  const coef = (w.coefficients?.features || []).slice(0, 15);
  const ctop = Math.max(1e-9, ...coef.map((c) => Math.abs(c.weight)));
  return `<div class="weights"><h3>${esc(TITLES[m.model] || m.model)} <span class="sub mono">${esc(m.trial_id)}</span></h3>
    <p class="sub">Importance: how much ${esc(w.metric || "the score")} drops when one variable is shuffled. Bigger means the model leans on it more.</p>
    <table class="bars"><tbody>${perm
      .map((p) => `<tr><td class="lbl">${esc(p.variable)}</td><td><div class="bar imp"><i style="width:${Math.max(0, (100 * p.drop_mean) / top)}%"></i></div><span class="n">${sgn(p.drop_mean)}</span></td></tr>`)
      .join("")}</tbody></table>
    ${coef.length
      ? `<p class="sub">Weights: <span class="up">gold raises</span> the prediction, <span class="down">blue lowers</span> it. Numbers are per standard deviation; a category level is compared with that variable's average level.</p>
      <table class="bars coef"><tbody>${coef
        .map((c) => `<tr><td class="lbl">${esc(c.feature.split("__").pop())}</td><td><div class="bar two ${c.weight >= 0 ? "up" : "down"}"><i style="width:${(50 * Math.abs(c.weight)) / ctop}%"></i></div><span class="n">${sgn(c.weight, 3)} · odds ×${c.odds_ratio.toFixed(2)}</span></td></tr>`)
        .join("")}</tbody></table>`
      : ""}</div>`;
}

// ------------------------------------------------------------------ boot

document.querySelectorAll(".tabs button").forEach((b) => b.addEventListener("click", () => showTab(b.dataset.tab)));
$("wb-mission").addEventListener("change", (e) => selectMission(e.target.value).catch(showError));
$("project").addEventListener("change", (e) => !wb.ignoreChange && loadProject(e.target.value).catch(showError));
(async () => {
  const projects = await api("/api/v1/projects");
  if (projects.length) await loadProject(projects[projects.length - 1].id);
  const tab = new URLSearchParams(location.search).get("tab");
  if (tab) showTab(tab);
})().catch(showError);
