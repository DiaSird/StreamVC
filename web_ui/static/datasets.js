// Datasets tab: pick archives (sizes shown up front), a folder (native dialog)
// and a mirror, then download with progress. The server keeps partial files,
// so stopping and starting again resumes without corruption (MD5 verified).
// Uses helpers from app.js ($, $$, api, toast, t, escapeHtml, viewHooks, languageHooks).
"use strict";

const ds = {
  catalog: [], // from /api/datasets
  free: null, // free bytes on the destination drive
  status: { state: "idle" }, // from /api/datasets/status
  pollTimer: null,
  catalogSeq: 0,
};

const GB = 1e9;
const fmtGB = (bytes) => (bytes / GB).toFixed(bytes >= 10 * GB ? 1 : 2);
const fmtDuration = (s) => {
  if (s == null || !isFinite(s)) return "—";
  s = Math.round(s);
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60);
  return h ? `${h}h ${m}m` : m ? `${m}m ${s % 60}s` : `${s}s`;
};
const dsRunning = () => ds.status.state === "running";
const currentDataset = () => ds.catalog.find((d) => d.key === $("#ds-select").value) || ds.catalog[0];

/** Selected archive names, remembered per dataset. */
function selectedFiles() {
  return $$("#ds-files input[type=checkbox]:checked").map((c) => c.value);
}

function savePrefs() {
  const d = currentDataset();
  if (!d) return;
  const prefs = JSON.parse(localStorage.getItem("streamvc-datasets") || "{}");
  prefs.dataset = d.key;
  prefs.dest = $("#ds-dest").value.trim();
  prefs.mirror = { ...(prefs.mirror || {}), [d.key]: $("#ds-mirror").value };
  prefs.files = { ...(prefs.files || {}), [d.key]: selectedFiles() };
  prefs.extract = $("#ds-extract").checked;
  prefs.keep = $("#ds-keep").checked;
  localStorage.setItem("streamvc-datasets", JSON.stringify(prefs));
}
const loadPrefs = () => JSON.parse(localStorage.getItem("streamvc-datasets") || "{}");

/** Fetch the catalog together with what already exists in the folder. */
async function refreshCatalog() {
  const seq = ++ds.catalogSeq;
  const dest = $("#ds-dest").value.trim();
  const d = currentDataset();
  const mirror = $("#ds-mirror").value || (d && loadPrefs().mirror?.[d.key]) || "";
  try {
    const res = await api(`/api/datasets?dest=${encodeURIComponent(dest)}&mirror=${encodeURIComponent(mirror)}`);
    if (seq !== ds.catalogSeq) return; // a newer request is on its way
    ds.catalog = res.datasets;
    ds.free = res.free;
    renderCatalog();
  } catch (err) {
    toast(err.message, "error");
  }
}

function renderCatalog() {
  const prefs = loadPrefs();
  const select = $("#ds-select");
  const previous = select.value || prefs.dataset;
  select.innerHTML = ds.catalog.map((d) => `<option value="${d.key}">${escapeHtml(d.title)}</option>`).join("");
  if (previous && ds.catalog.some((d) => d.key === previous)) select.value = previous;
  const d = currentDataset();
  if (!d) return;

  $("#ds-license").textContent = `${d.license}`;
  $("#ds-desc").innerHTML = `${escapeHtml(d.description)} <a href="${d.homepage}" target="_blank" rel="noopener">${escapeHtml(d.homepage)}</a>`
    + d.notes.map((n) => `<br>${escapeHtml(n)}`).join("");
  const mirror = $("#ds-mirror");
  mirror.innerHTML = d.mirrors.map((m) => `<option>${escapeHtml(m)}</option>`).join("");
  mirror.value = d.mirror; // the mirror the sizes and states were computed for

  // Keep the checkboxes the user set; fall back to saved prefs, then defaults.
  const checked = new Set($("#ds-files").dataset.key === d.key ? selectedFiles()
    : prefs.files?.[d.key] ?? d.files.filter((f) => f.default).map((f) => f.name));
  $("#ds-files").dataset.key = d.key;
  $("#ds-files").innerHTML = d.files.map((f) => `
    <tr data-file="${escapeHtml(f.name)}">
      <td><input type="checkbox" value="${escapeHtml(f.name)}" ${checked.has(f.name) && f.available ? "checked" : ""} ${f.available ? "" : "disabled"}></td>
      <td>${escapeHtml(f.name)}<small>${escapeHtml(f.description)}</small></td>
      <td class="num">${fmtGB(f.size)} GB</td>
      <td class="ds-status"></td>
    </tr>`).join("");
  $$("#ds-files input").forEach((c) => (c.onchange = () => { savePrefs(); renderSummary(); }));
  renderRows();
  renderSummary();
}

/** Per-file status column: live job progress if running, else what is on disk. */
function renderRows() {
  const d = currentDataset();
  if (!d) return;
  const jobFiles = ds.status.dataset === d.key && ds.status.files ? ds.status.files : [];
  for (const row of $$("#ds-files tr")) {
    const name = row.dataset.file;
    const f = d.files.find((x) => x.name === name);
    const job = jobFiles.find((x) => x.name === name);
    const cell = $(".ds-status", row);
    let text, ratio = null, cls = "active";
    if (job && (dsRunning() || job.state !== "queued")) {
      const phase = job.state === "running" ? job.phase || "downloading" : job.skipped ? "skipped" : job.state;
      text = t(`ds.ph.${phase}`);
      if (job.state === "running") {
        ratio = job.done / Math.max(job.total, 1);
        text += ` ${fmtGB(job.done)} / ${fmtGB(job.total)} GB`;
      } else if (job.state === "done") {
        ratio = 1; cls = "done";
      }
      if (job.error) text += `: ${job.error}`;
    } else if (!f.available) {
      text = t("ds.st.unavailable");
    } else {
      text = t(`ds.st.${f.state}`, { v: fmtGB(f.bytes || 0) });
      if (f.state === "partial") ratio = f.bytes / f.size;
      if (f.state === "extracted" || f.state === "downloaded") { ratio = 1; cls = "done"; }
    }
    cell.innerHTML = `${escapeHtml(text)}${ratio == null ? "" : `<div class="meter"><i class="${cls}" style="width:${(ratio * 100).toFixed(1)}%"></i></div>`}`;
  }
}

/** Selected size, remaining download and the space needed vs free. */
function renderSummary() {
  const d = currentDataset();
  if (!d) return;
  const files = d.files.filter((f) => selectedFiles().includes(f.name));
  const total = files.reduce((s, f) => s + f.size, 0);
  const left = files.reduce((s, f) => s + (f.state === "extracted" ? 0 : f.size - (f.bytes || 0)), 0);
  const unpack = $("#ds-extract").checked;
  // Archives still to fetch + their unpacked copy (about the same size) for unfinished files.
  const pending = files.filter((f) => f.state !== "extracted").reduce((s, f) => s + f.size, 0);
  const need = left + (unpack ? pending : 0);
  let text = t("ds.summary", {
    n: files.length, total: fmtGB(total), left: fmtGB(left), need: fmtGB(need),
    unpack: unpack ? t("ds.summaryUnpack") : "",
  });
  const short = ds.free != null && need > ds.free;
  if (short) text += " " + t("ds.notEnough", { free: fmtGB(ds.free), need: fmtGB(need) });
  $("#ds-summary").textContent = text;
  $("#ds-summary").classList.toggle("error-text", short);
  $("#ds-free").textContent = ds.free == null ? "" : t("ds.free", { v: fmtGB(ds.free) });
  const anyPartial = files.some((f) => f.state === "partial" || f.state === "downloaded");
  $("#ds-start").textContent = t(anyPartial ? "ds.resume" : "ds.start");
  $("#ds-start").disabled = dsRunning() || !files.length;
  $("#ds-cancel").disabled = !dsRunning();
  $("#ds-all").checked = files.length === d.files.filter((f) => f.available).length;
}

/** Overall progress card. */
function renderProgress() {
  const s = ds.status;
  $("#ds-progress").hidden = s.state === "idle";
  if (s.state === "idle") return;
  const badge = $("#ds-state");
  badge.textContent = t(`ds.state.${s.state}`);
  badge.classList.toggle("ok", s.state === "done");
  const ratio = s.overall.done / Math.max(s.overall.total, 1);
  $("#ds-overall-label").textContent = `${s.title} → ${s.dest}`;
  $("#ds-overall-value").textContent = `${t("ds.overall")} ${fmtGB(s.overall.done)} / ${fmtGB(s.overall.total)} GB (${(ratio * 100).toFixed(1)}%)`;
  $("#ds-overall-bar").style.width = `${(ratio * 100).toFixed(1)}%`;
  $("#ds-overall-bar").className = s.state === "done" ? "done" : "active";
  $("#ds-speed").textContent = s.state === "running" && s.speed_bps
    ? t("ds.speed", { speed: (s.speed_bps / 1e6).toFixed(1), eta: fmtDuration(s.eta_s) }) : "";
  $("#ds-error").hidden = !s.error;
  $("#ds-error").textContent = s.error || "";
}

async function pollStatus() {
  clearTimeout(ds.pollTimer);
  const wasRunning = dsRunning();
  try {
    ds.status = await api("/api/datasets/status");
  } catch (err) {
    ds.status = { state: "idle" };
  }
  renderProgress();
  renderRows();
  renderSummary();
  if (dsRunning()) {
    ds.pollTimer = setTimeout(pollStatus, 1000);
  } else if (wasRunning) {
    if (ds.status.state === "done") toast(t("ds.doneToast"));
    refreshCatalog(); // show the new on-disk state
  }
}

async function startDownload() {
  const d = currentDataset();
  savePrefs();
  try {
    ds.status = await api("/api/datasets/start", {
      dataset: d.key, files: selectedFiles(), dest: $("#ds-dest").value.trim(),
      mirror: $("#ds-mirror").value, extract: $("#ds-extract").checked, keep_archives: $("#ds-keep").checked,
    });
    pollStatus();
  } catch (err) {
    toast(err.message, "error");
  }
}

async function cancelDownload() {
  try {
    ds.status = await api("/api/datasets/cancel", {});
    pollStatus();
  } catch (err) {
    toast(err.message, "error");
  }
}

function setupDatasets() {
  const prefs = loadPrefs();
  $("#ds-dest").value = prefs.dest || "";
  $("#ds-extract").checked = prefs.extract ?? true;
  $("#ds-keep").checked = prefs.keep ?? true;
  let destTimer;
  $("#ds-dest").addEventListener("input", () => {
    clearTimeout(destTimer);
    destTimer = setTimeout(() => { savePrefs(); refreshCatalog(); }, 500);
  });
  $("#ds-browse").onclick = async () => {
    const btn = $("#ds-browse");
    btn.disabled = true;
    try {
      const res = await api("/api/pick_folder", { initial: $("#ds-dest").value.trim(), title: t("ds.pickTitle") });
      if (res.path) {
        $("#ds-dest").value = res.path;
        savePrefs();
        refreshCatalog();
      }
    } catch (err) {
      toast(err.message, "error");
    } finally {
      btn.disabled = false;
    }
  };
  $("#ds-select").onchange = () => { renderCatalog(); savePrefs(); };
  $("#ds-mirror").onchange = () => { savePrefs(); refreshCatalog(); }; // sizes differ per mirror
  $("#ds-extract").onchange = () => { savePrefs(); renderSummary(); };
  $("#ds-keep").onchange = savePrefs;
  $("#ds-all").onchange = () => {
    $$("#ds-files input:not(:disabled)").forEach((c) => (c.checked = $("#ds-all").checked));
    savePrefs();
    renderSummary();
  };
  $("#ds-start").onclick = startDownload;
  $("#ds-cancel").onclick = cancelDownload;

  viewHooks.push((view) => { if (view === "datasets") { refreshCatalog(); pollStatus(); } });
  languageHooks.push(() => { if (ds.catalog.length) { renderRows(); renderSummary(); renderProgress(); } });
  pollStatus(); // a job may still be running from before a page reload
}

setupDatasets();
