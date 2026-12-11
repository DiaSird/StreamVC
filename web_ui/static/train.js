// Train view: edit config YAML, start / interrupt / resume train.py, follow logs and metrics.
// Depends on helpers from app.js ($, $$, api, toast, t, escapeHtml, hooks).
"use strict";

const train = {
  configName: null, // name of the config loaded into the editor
  savedText: "", // editor content at last load/save (for the "edited" mark)
  nextLine: 0, // index of the next log line to request
  runId: null,
  status: null,
  selectedRun: null, // past run picked in the sidebar ({run_id, ckpt, ...}) for resuming
  runs: [],
  timer: null,
};

// ------------------------------------------------------------- configs
const isDirty = () => $("#config-editor").value !== train.savedText;

function renderConfigTitle() {
  const name = train.selectedRun ? t("train.runConfig", { v: train.selectedRun.run_id })
    : train.configName ? `${train.configName}.yaml` : t("train.unsaved");
  $("#config-title").textContent = isDirty() ? `${name} — ${t("train.edited")}` : name;
}

async function refreshConfigs() {
  const names = await api("/api/configs");
  const list = $("#config-list");
  list.innerHTML = names.length ? "" : `<li class="empty">${t("train.noConfigs")}</li>`;
  for (const name of names) {
    const li = document.createElement("li");
    li.classList.toggle("active", name === train.configName);
    li.innerHTML = `<span>${escapeHtml(name)}</span><small>configs/${escapeHtml(name)}.yaml</small>`;
    li.onclick = () => openConfig(name);
    list.append(li);
  }
}

async function openConfig(name) {
  if (isDirty() && !confirm(t("train.discard"))) return;
  try {
    const data = await api(`/api/config?name=${encodeURIComponent(name)}`);
    train.configName = name;
    train.selectedRun = null;
    train.savedText = data.text;
    setEditorText(data.text);
    $("#validate-output").hidden = true;
    localStorage.setItem("streamvc-config", name);
    renderConfigTitle();
    renderRuns();
    renderTrainState();
    await refreshConfigs();
  } catch (err) {
    toast(err.message, "error");
  }
}

async function saveConfig(name, overwrite) {
  try {
    const res = await api("/api/config/save", { name, text: $("#config-editor").value, overwrite });
    train.configName = res.name;
    train.savedText = $("#config-editor").value;
    renderConfigTitle();
    await refreshConfigs();
    toast(t("train.saved", { v: `${res.name}.yaml` }));
    return true;
  } catch (err) {
    toast(err.message, "error");
    return false;
  }
}

/** Ask for a name in a sheet, then save (asks again before overwriting). */
function saveAs() {
  const sheet = $("#name-sheet"), input = $("#name-input");
  input.value = train.configName ? `${train.configName}_copy` : "my_config";
  sheet.hidden = false;
  input.focus();
  input.select();
  const close = () => (sheet.hidden = true);
  $("#name-cancel").onclick = close;
  $("#name-ok").onclick = async () => {
    const name = input.value.trim();
    if (!name) return;
    if (await saveConfig(name, false)) { close(); return; }
    // Already exists -> confirm overwrite.
    if (confirm(t("train.overwrite", { v: name })) && await saveConfig(name, true)) close();
  };
  input.onkeydown = (e) => { if (e.key === "Enter") $("#name-ok").click(); if (e.key === "Escape") close(); };
}

async function validateConfig() {
  const out = $("#validate-output");
  const btn = $("#config-validate");
  btn.disabled = true;
  out.hidden = false;
  out.className = "console short";
  out.textContent = t("train.validating");
  try {
    const res = await api("/api/config/validate", { text: $("#config-editor").value });
    out.classList.add(res.ok ? "ok" : "error");
    out.textContent = res.ok ? `✓ ${t("train.valid")}` : res.message;
  } catch (err) {
    out.textContent = err.message;
  } finally {
    btn.disabled = false;
  }
}

// ------------------------------------------------------- editor
let yamlEditor = null; // YamlEditor (highlighting, completion, formatting)

/** Replace the editor text without an undo step (loading a file). */
function setEditorText(text) {
  yamlEditor.setText(text);
  syncDirFields();
  scheduleEstimate(0);
}

/** Editor changes that came from the user (typing, completion, folder fields). */
function onEditorChange() {
  renderConfigTitle();
  syncDirFields();
  scheduleEstimate();
}

function setupEditor() {
  yamlEditor = YamlEditor.attach($("#config-editor"), {
    loadSchema: () => api("/api/config/schema"),
    loadClass: (path) => api(`/api/config/class?path=${encodeURIComponent(path)}`),
    format: async (text) => (await api("/api/config/format", { text })).text,
    onChange: onEditorChange,
    onFormatted: () => toast(t("train.formatted")),
    onError: (message) => toast(message, "error"),
    t,
  });
  $("#config-format").onclick = () => yamlEditor.format();
  setupDirFields();
  // Ctrl/Cmd+S anywhere in the train view: overwrite the open config, or "save as" if none.
  // Ctrl/Cmd+Shift+S always opens "save as".
  document.addEventListener("keydown", (e) => {
    if (!(e.metaKey || e.ctrlKey) || e.key.toLowerCase() !== "s") return;
    if ($('main[data-view="train"]').hidden) return;
    e.preventDefault();
    if (!$("#name-sheet").hidden) return; // the sheet handles Enter itself
    if (e.shiftKey || !train.configName) saveAs();
    else saveConfig(train.configName, true);
  });
}

// ------------------------------------------------- data folders
// data.train_dir / data.val_dir may list several folders (one is written as a
// plain value, more as a flow list [a, b]). Each folder is searched recursively.
const DIR_LISTS = { train_dir: "#train-dirs", val_dir: "#val-dirs" };

const readDirs = (key) => YamlEditor.getList($("#config-editor").value, ["data", key]);

/** Write the folder list into the YAML (one undo step in the editor). */
function writeDirs(key, dirs) {
  const text = $("#config-editor").value;
  const next = YamlEditor.setList(text, ["data", key], dirs);
  if (next !== text) yamlEditor.replaceAll(next);
  renderDirList(key);
}

async function pickFolder(key, initial) {
  const res = await api("/api/pick_folder", {
    initial,
    title: t(key === "train_dir" ? "train.pickTrain" : "train.pickVal"),
  });
  return res.path || "";
}

/** One row per folder plus an empty row for typing, then the add button. */
function renderDirList(key) {
  const box = $(DIR_LISTS[key]);
  if (box.contains(document.activeElement)) return; // do not disturb typing
  const dirs = readDirs(key);
  const rows = dirs.map((dir, i) => `
    <div class="dir-row" data-i="${i}">
      <input class="field" spellcheck="false" value="${escapeHtml(dir)}">
      <button class="btn" data-act="browse">${escapeHtml(t("train.browse"))}</button>
      <button class="btn icon" data-act="remove" title="${escapeHtml(t("train.removeDir"))}">✕</button>
    </div>`);
  if (!dirs.length) {
    rows.push(`
    <div class="dir-row" data-i="new">
      <input class="field" spellcheck="false" placeholder="${escapeHtml(t(key === "train_dir" ? "train.trainDirHint" : "train.valDirNone"))}">
      <button class="btn" data-act="browse">${escapeHtml(t("train.browse"))}</button>
      <span></span>
    </div>`);
  }
  rows.push(`<div class="dir-actions">
      <button class="btn" data-act="add">${escapeHtml(t("train.addDir"))}</button>
      ${key === "val_dir" ? `<button class="btn" data-act="clear">${escapeHtml(t("train.noVal"))}</button>` : ""}
    </div>`);
  box.innerHTML = rows.join("");
}

function syncDirFields() {
  for (const key of Object.keys(DIR_LISTS)) renderDirList(key);
}

function setupDirFields() {
  for (const [key, sel] of Object.entries(DIR_LISTS)) {
    const box = $(sel);
    const rowIndex = (el) => el.closest(".dir-row")?.dataset.i;
    box.addEventListener("change", (e) => {
      if (!e.target.matches("input")) return;
      const dirs = readDirs(key);
      const i = rowIndex(e.target);
      if (i === "new") dirs.push(e.target.value);
      else dirs[Number(i)] = e.target.value;
      e.target.blur();
      writeDirs(key, dirs);
    });
    box.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && e.target.matches("input")) e.target.blur();
    });
    box.addEventListener("focusout", () => setTimeout(() => renderDirList(key), 0));
    box.addEventListener("click", async (e) => {
      const btn = e.target.closest("button[data-act]");
      if (!btn) return;
      const dirs = readDirs(key);
      const i = rowIndex(btn);
      const act = btn.dataset.act;
      if (act === "remove") return writeDirs(key, dirs.filter((_, j) => j !== Number(i)));
      if (act === "clear") return writeDirs(key, []);
      btn.disabled = true;
      try {
        const current = i !== undefined && i !== "new" ? dirs[Number(i)] : dirs.at(-1) || "";
        const path = await pickFolder(key, current);
        if (!path) return;
        if (act === "browse" && i !== "new") dirs[Number(i)] = path;
        else if (!dirs.includes(path)) dirs.push(path);
        writeDirs(key, dirs);
      } catch (err) {
        toast(err.message, "error");
      } finally {
        btn.disabled = false;
      }
    });
  }
}

// ------------------------------------------------ GPU memory estimate
let estimateTimer = null;
let estimateSeq = 0;

function scheduleEstimate(delay = 600) {
  clearTimeout(estimateTimer);
  estimateTimer = setTimeout(updateEstimate, delay);
}

async function updateEstimate() {
  const seq = ++estimateSeq;
  try {
    const res = await api("/api/config/estimate", { text: $("#config-editor").value });
    if (seq === estimateSeq) renderEstimate(res);
  } catch (err) {
    if (seq === estimateSeq) renderEstimate(null, err.message);
  }
}

/** GPU name, "5.1 GB / 6.0 GB (85%)" and a bar: green < 70%, yellow 70-100%, red > 100%. */
function renderEstimate(res, error) {
  const bar = $("#gpu-bar");
  const fmt = (gb) => gb.toFixed(1);
  if (res === undefined) res = train.estimate; // re-render (language change)
  if (!res) {
    $("#gpu-detail").textContent = error || "";
    return; // keep the last estimate while the YAML cannot be parsed
  }
  train.estimate = res;
  if (!res.uses_gpu) {
    $("#gpu-name").textContent = t(state.status?.cuda ? "gpu.cpu" : "gpu.none");
    $("#gpu-usage").textContent = "";
    bar.style.width = "0";
    bar.className = "";
    $("#gpu-detail").textContent = "";
    return;
  }
  const gpu = res.gpus[0];
  const pct = (res.estimate_gb / gpu.total_gb) * 100;
  $("#gpu-name").textContent = res.gpus.map((g) => `GPU ${g.index}: ${g.name}`).join(", ");
  $("#gpu-usage").textContent = t("gpu.usage", { u: fmt(res.estimate_gb), t: fmt(gpu.total_gb), p: Math.round(pct) });
  bar.style.width = `${Math.min(100, pct)}%`;
  bar.className = pct > 100 ? "over" : pct >= 70 ? "warn" : "";
  const b = res.breakdown;
  const detail = t("gpu.detail", {
    a: fmt(b.static_gb), b: fmt(b.codec_gb), c: fmt(b.model_step_gb), p: `${(res.params / 1e6).toFixed(1)}M`,
  });
  $("#gpu-detail").textContent = pct > 100 ? `${t("gpu.over")} · ${detail}` : detail;
}

// ------------------------------------------------------------ training
/** cacheOnly: only index the audio and fit the k-means pseudo-labels (`python train.py cache`), no training. */
async function startTraining(resume = false, cacheOnly = false) {
  const text = $("#config-editor").value;
  if (!text.trim()) { toast(t("train.empty"), "error"); return; }
  const run = train.selectedRun;
  const question = cacheOnly ? t("train.confirmCache")
    : resume ? t("train.confirmResume", { v: run.run_id, c: run.ckpt }) : t("train.confirmStart");
  if (!confirm(question)) return;
  try {
    const status = await api("/api/train/start", {
      text, name: train.configName || "unsaved", resume_run_id: resume ? run.run_id : null,
      cache_only: cacheOnly,
    });
    train.nextLine = 0;
    train.runId = status.run_id;
    $("#train-log").textContent = "";
    // The server unloads the inference model to free GPU memory.
    if (state.status) { state.status.loaded = false; state.status.model = null; renderModel(); }
    toast(t(cacheOnly ? "train.cacheStarted" : resume ? "train.resumed" : "train.started"));
    await refreshRuns();
    await pollTraining();
  } catch (err) {
    toast(err.message, "error");
  }
}

/** Like Ctrl+C: the trainer saves interrupted.ckpt and exits; resume later. */
async function interruptTraining() {
  try {
    await api("/api/train/interrupt", {});
    toast(t("train.interrupting"));
    await pollTraining();
  } catch (err) {
    toast(err.message, "error");
  }
}

/** Kill the process tree immediately. Progress since the last checkpoint is lost. */
async function killTraining() {
  if (!confirm(t("train.confirmKill"))) return;
  try {
    await api("/api/train/kill", {});
  } catch (err) {
    toast(err.message, "error");
  }
}

// ---------------------------------------------------------------- runs
async function refreshRuns() {
  train.runs = await api("/api/train/runs");
  if (train.selectedRun) train.selectedRun = train.runs.find((r) => r.run_id === train.selectedRun.run_id) || null;
  renderRuns();
  renderTrainState();
}

function renderRuns() {
  const list = $("#run-list");
  list.innerHTML = train.runs.length ? "" : `<li class="empty">${t("train.noRuns")}</li>`;
  for (const run of train.runs) {
    const li = document.createElement("li");
    li.classList.toggle("active", run.run_id === train.selectedRun?.run_id);
    const step = run.max_step != null ? t("train.stepN", { v: run.max_step }) : "";
    const ckpt = run.ckpt ? run.ckpt.split(/[\\/]/).pop() : t("train.noCkpt");
    li.innerHTML = `<span>${escapeHtml(run.run_id)}</span><small>${escapeHtml(ckpt)}${step ? " · " + step : ""}</small>`;
    li.onclick = () => openRun(run);
    list.append(li);
  }
}

/** Load a past run's config into the editor so it can be resumed (or edited, e.g. max_steps). */
async function openRun(run) {
  if (isDirty() && !confirm(t("train.discard"))) return;
  try {
    const data = await api(`/api/train/run_config?run_id=${encodeURIComponent(run.run_id)}`);
    train.selectedRun = run;
    train.configName = null;
    train.savedText = data.text;
    setEditorText(data.text);
    $("#validate-output").hidden = true;
    renderConfigTitle();
    renderRuns();
    renderTrainState();
    refreshConfigs();
  } catch (err) {
    toast(err.message, "error");
  }
}

async function pollTraining() {
  try {
    const s = await api(`/api/train/status?since=${train.nextLine}`);
    if (s.run_id && s.run_id !== train.runId) { // a different run (e.g. page reload)
      train.runId = s.run_id;
      $("#train-log").textContent = "";
      if (train.nextLine > 0) { train.nextLine = 0; return pollTraining(); }
    }
    train.status = s;
    appendLog(s.lines || []);
    train.nextLine = s.next ?? train.nextLine;
    renderTrainState();
    drawMetrics(s.metrics || {});
    const wasRunning = train.wasRunning;
    train.wasRunning = ["running", "interrupting"].includes(s.state);
    if (wasRunning && !train.wasRunning) {
      toast(t(`train.state.${s.state}`), ["finished", "interrupted"].includes(s.state) ? "ok" : "error");
      refreshRuns();
      // New checkpoints may exist now; refresh the model list in the Generate view.
      state.checkpoints = await api("/api/checkpoints");
      renderCheckpoints();
    }
  } catch (err) {
    console.warn("poll", err);
  }
}

function appendLog(lines) {
  if (!lines.length) return;
  const log = $("#train-log");
  const atBottom = log.scrollTop + log.clientHeight >= log.scrollHeight - 8;
  log.textContent += lines.join("\n") + "\n";
  // Keep the console light: at most ~2000 lines in the DOM.
  const all = log.textContent.split("\n");
  if (all.length > 2000) log.textContent = all.slice(-2000).join("\n");
  if (atBottom) log.scrollTop = log.scrollHeight;
}

function renderTrainState() {
  const s = train.status || { state: "idle" };
  const badge = $("#train-state");
  badge.textContent = t(`train.state.${s.state}`);
  badge.className = `badge ${["running", "interrupting"].includes(s.state) ? "ok" : s.state === "failed" ? "bad" : ""}`;
  $("#train-elapsed").textContent = s.elapsed_s ? fmtTime(s.elapsed_s) : "";
  $("#train-dir").textContent = s.root_dir ? t("train.outputDir", { v: s.root_dir }) : "";
  const alive = ["running", "interrupting"].includes(s.state);
  $("#train-start").disabled = alive;
  $("#train-cache").disabled = alive;
  $("#train-interrupt").disabled = s.state !== "running";
  $("#train-kill").disabled = !alive;
  $("#train-resume").disabled = alive || !train.selectedRun?.ckpt;
  $("#train-resume").title = train.selectedRun?.ckpt ? t("train.resumeFrom", { v: train.selectedRun.ckpt }) : t("train.resumeHint");
}

// --------------------------------------------------------------- chart
const SERIES = [
  ["train/loss", "#0a84ff"], ["val/loss", "#ff9f0a"], ["train/acc", "#5e5ce6"], ["val/acc", "#34c759"],
];

/** Line chart of loss/accuracy vs. step, drawn on a canvas. */
function drawMetrics(metrics) {
  const canvas = $("#metrics-chart"), dpr = devicePixelRatio || 1;
  canvas.width = canvas.clientWidth * dpr;
  canvas.height = canvas.clientHeight * dpr;
  const g = canvas.getContext("2d");
  g.clearRect(0, 0, canvas.width, canvas.height);
  const styles = getComputedStyle(document.documentElement);
  const muted = styles.getPropertyValue("--muted"), line = styles.getPropertyValue("--line");
  const present = SERIES.filter(([k]) => metrics[k]?.length);

  $("#metrics-legend").innerHTML = present.map(([k, c]) => {
    const last = metrics[k][metrics[k].length - 1][1];
    return `<span><i style="background:${c}"></i>${k} <b>${last.toFixed(3)}</b></span>`;
  }).join("") || `<span>${t("train.noMetrics")}</span>`;
  if (!present.length) return;

  const pad = { l: 44 * dpr, r: 10 * dpr, t: 10 * dpr, b: 22 * dpr };
  const W = canvas.width - pad.l - pad.r, H = canvas.height - pad.t - pad.b;
  // Losses share the left axis; accuracy (0..1) is scaled onto the same box.
  const losses = present.filter(([k]) => k.includes("loss")).flatMap(([k]) => metrics[k].map((p) => p[1]));
  const steps = present.flatMap(([k]) => metrics[k].map((p) => p[0]));
  const xMax = Math.max(...steps, 1);
  const yMin = losses.length ? Math.min(...losses) : 0, yMax = losses.length ? Math.max(...losses) : 1;
  const span = yMax - yMin || 1;
  const x = (s) => pad.l + (s / xMax) * W;
  const yLoss = (v) => pad.t + (1 - (v - yMin) / span) * H;
  const yAcc = (v) => pad.t + (1 - v) * H;

  g.font = `${10 * dpr}px -apple-system, system-ui, sans-serif`;
  g.fillStyle = muted;
  g.strokeStyle = line;
  g.lineWidth = dpr;
  for (let i = 0; i <= 4; i++) { // horizontal grid + loss labels
    const yy = pad.t + (i / 4) * H;
    g.beginPath(); g.moveTo(pad.l, yy); g.lineTo(pad.l + W, yy); g.stroke();
    g.fillText((yMax - (i / 4) * span).toFixed(2), 4 * dpr, yy + 3 * dpr);
  }
  g.fillText("0", pad.l, canvas.height - 6 * dpr);
  const maxLabel = `${Math.round(xMax)} step`;
  g.fillText(maxLabel, pad.l + W - g.measureText(maxLabel).width, canvas.height - 6 * dpr);

  for (const [k, color] of present) {
    const y = k.includes("acc") ? yAcc : yLoss;
    g.strokeStyle = color;
    g.lineWidth = 1.6 * dpr;
    g.beginPath();
    metrics[k].forEach(([s, v], i) => (i ? g.lineTo(x(s), y(v)) : g.moveTo(x(s), y(v))));
    g.stroke();
  }
}

// ---------------------------------------------------------------- boot
async function bootTrain() {
  setupEditor();
  $("#config-validate").onclick = validateConfig;
  $("#config-save").onclick = () => (train.configName ? saveConfig(train.configName, true) : saveAs());
  $("#config-save-as").onclick = saveAs;
  $("#train-start").onclick = () => startTraining(false);
  $("#train-resume").onclick = () => startTraining(true);
  $("#train-cache").onclick = () => startTraining(false, true);
  $("#train-interrupt").onclick = interruptTraining;
  $("#train-kill").onclick = killTraining;
  $("#refresh-runs").onclick = refreshRuns;
  $("#refresh-configs").onclick = refreshConfigs;
  new ResizeObserver(() => drawMetrics(train.status?.metrics || {})).observe($("#metrics-chart"));
  window.addEventListener("beforeunload", (e) => { if (isDirty()) e.preventDefault(); });

  languageHooks.push(() => { renderEstimate(); renderConfigTitle(); renderTrainState(); refreshConfigs(); renderRuns(); drawMetrics(train.status?.metrics || {}); });
  viewHooks.push((view) => { if (view === "train") drawMetrics(train.status?.metrics || {}); });

  try {
    await refreshConfigs();
    const names = await api("/api/configs");
    const initial = localStorage.getItem("streamvc-config");
    const pick = names.includes(initial) ? initial : names.includes("streamvc_small") ? "streamvc_small" : names[0];
    if (pick) await openConfig(pick);
  } catch (err) {
    console.warn(err);
  }
  await refreshRuns().catch(console.warn);
  await pollTraining();
  // Poll every 2 s (cheap: only new log lines are sent).
  train.timer = setInterval(pollTraining, 2000);
}

bootTrain();
