// StreamVC web UI (plain browser JavaScript, no libraries).
// Strings come from i18n.js / translations/*.json via t().
"use strict";

const SAMPLE_RATE = 16000; // StreamVC rate; audio is converted in the browser
const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];

const state = {
  status: null, // last /api/status response
  slots: { source: null, reference: null }, // {blob, name, duration, url, fromGoogle}
  mode: "streaming", // "streaming" (20 ms chunks, running f0 stats) | "offline"
  google: null, // {source, target, refs: {track: url}} of the loaded demo pair
  googleToken: null,
  busy: false,
  result: null, // meta of the result on screen
  checkpoints: [],
  history: [],
};

// ------------------------------------------------------------------ helpers
/** Fetch JSON. Server errors carry {code, detail}; they are translated here. */
async function api(path, body) {
  const init = body === undefined ? {} : {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  };
  const res = await fetch(path, init);
  const data = await res.json().catch(() => ({ error: `HTTP ${res.status}` }));
  if (!res.ok) {
    const translated = data.code ? t(`err.${data.code}`, { v: data.detail ?? "" }) : null;
    throw new Error(translated && translated !== `err.${data.code}` ? translated : data.error || `HTTP ${res.status}`);
  }
  return data;
}

let toastTimer;
function toast(message, kind = "ok") {
  const el = $("#toast");
  el.textContent = message;
  el.className = `toast ${kind}`;
  el.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => (el.hidden = true), kind === "error" ? 7000 : 3000);
}

const fmtTime = (s) => `${Math.floor(s / 60)}:${(s % 60).toFixed(1).padStart(4, "0")}`;
const fmtDate = (sec) => new Date(sec * 1000).toLocaleString(LANG);
const escapeHtml = (s) => String(s).replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);

// ------------------------------------------------------- audio conversion
/** Decode any browser-supported audio and render it as 24 kHz mono. */
async function decodeToMono(arrayBuffer) {
  const ctx = new AudioContext();
  try {
    const decoded = await ctx.decodeAudioData(arrayBuffer);
    const length = Math.max(1, Math.ceil(decoded.duration * SAMPLE_RATE));
    // An offline context with 1 channel resamples and down-mixes for us.
    const offline = new OfflineAudioContext(1, length, SAMPLE_RATE);
    const source = offline.createBufferSource();
    source.buffer = decoded;
    source.connect(offline.destination);
    source.start();
    const rendered = await offline.startRendering();
    return rendered.getChannelData(0);
  } finally {
    ctx.close();
  }
}

/** Float32 samples -> 16-bit PCM WAV Blob. */
function encodeWav(samples, sampleRate) {
  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buffer);
  const writeStr = (offset, s) => [...s].forEach((c, i) => view.setUint8(offset + i, c.charCodeAt(0)));
  writeStr(0, "RIFF"); view.setUint32(4, 36 + samples.length * 2, true); writeStr(8, "WAVE");
  writeStr(12, "fmt "); view.setUint32(16, 16, true); view.setUint16(20, 1, true); view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true); view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true); view.setUint16(34, 16, true);
  writeStr(36, "data"); view.setUint32(40, samples.length * 2, true);
  for (let i = 0; i < samples.length; i++) {
    const v = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(44 + i * 2, v < 0 ? v * 0x8000 : v * 0x7fff, true);
  }
  return new Blob([buffer], { type: "audio/wav" });
}

const blobToBase64 = (blob) => new Promise((resolve, reject) => {
  const reader = new FileReader();
  reader.onload = () => resolve(reader.result); // data:audio/wav;base64,...
  reader.onerror = reject;
  reader.readAsDataURL(blob);
});

// ------------------------------------------------------------ wave player
/** Waveform + play button. Only one player plays at a time. */
class WavePlayer {
  static current = null;

  constructor(container, { label, src, download }) {
    this.el = document.createElement("div");
    this.el.className = "player";
    this.el.innerHTML = `
      <div class="meta"><b>${escapeHtml(label)}</b>${download
        ? `<a href="${src}" download="${download}" data-i18n="common.download">${t("common.download")}</a>` : ""}</div>
      <button class="play">▶</button>
      <canvas></canvas>
      <span class="time">0:00.0 / 0:00.0</span>`;
    container.append(this.el);
    this.canvas = $("canvas", this.el);
    this.button = $(".play", this.el);
    this.timeLabel = $(".time", this.el);
    this.audio = new Audio(src);
    this.peaks = null;

    this.button.onclick = () => this.toggle();
    this.canvas.onclick = (e) => {
      if (!this.audio.duration) return;
      this.audio.currentTime = (e.offsetX / this.canvas.clientWidth) * this.audio.duration;
      this.draw();
      this.updateTime();
    };
    this.audio.onended = () => { this.button.textContent = "▶"; this.draw(); };
    this.audio.onloadedmetadata = () => this.updateTime();
    new ResizeObserver(() => this.draw()).observe(this.canvas);
    this.loadPeaks(src);
  }

  async loadPeaks(src) {
    try {
      const samples = await decodeToMono(await (await fetch(src)).arrayBuffer());
      const bins = 400, step = Math.max(1, Math.floor(samples.length / bins));
      this.peaks = Array.from({ length: bins }, (_, i) => {
        let max = 0;
        for (let j = i * step; j < Math.min(samples.length, (i + 1) * step); j++) max = Math.max(max, Math.abs(samples[j]));
        return max;
      });
      const norm = Math.max(...this.peaks, 1e-4);
      this.peaks = this.peaks.map((p) => p / norm);
      this.draw();
    } catch (err) {
      console.warn("waveform", err);
    }
  }

  toggle() {
    if (this.audio.paused) {
      if (WavePlayer.current && WavePlayer.current !== this) WavePlayer.current.pause();
      WavePlayer.current = this;
      this.audio.play();
      this.button.textContent = "❚❚";
      this.tick();
    } else {
      this.pause();
    }
  }

  pause() { this.audio.pause(); this.button.textContent = "▶"; }

  tick() {
    this.draw();
    this.updateTime();
    if (!this.audio.paused) requestAnimationFrame(() => this.tick());
  }

  updateTime() {
    this.timeLabel.textContent = `${fmtTime(this.audio.currentTime)} / ${fmtTime(this.audio.duration || 0)}`;
  }

  draw() {
    const c = this.canvas, dpr = devicePixelRatio || 1;
    c.width = c.clientWidth * dpr; c.height = c.clientHeight * dpr;
    const g = c.getContext("2d");
    g.clearRect(0, 0, c.width, c.height);
    if (!this.peaks) return;
    const styles = getComputedStyle(document.documentElement);
    const progress = this.audio.duration ? this.audio.currentTime / this.audio.duration : 0;
    const barW = c.width / this.peaks.length;
    this.peaks.forEach((p, i) => {
      const h = Math.max(1.5 * dpr, p * c.height * 0.9);
      g.fillStyle = i / this.peaks.length <= progress ? styles.getPropertyValue("--accent") : styles.getPropertyValue("--wave");
      g.fillRect(i * barW, (c.height - h) / 2, Math.max(1, barW - dpr * 0.6), h);
    });
  }
}

// ---------------------------------------------------------- input slots
function renderSlot(slot) {
  const s = state.slots[slot];
  if (!s) return;
  const drop = $(`[data-drop="${slot}"]`);
  drop.classList.add("filled");
  drop.innerHTML = "";
  const label = `${s.name}(${t("common.seconds", { v: s.duration.toFixed(1) })})`;
  new WavePlayer(drop, { label, src: s.url });
}

async function setSlot(slot, blobOrFile, name) {
  try {
    const samples = await decodeToMono(await blobOrFile.arrayBuffer());
    const blob = encodeWav(samples, SAMPLE_RATE);
    state.slots[slot] = { blob, name, duration: samples.length / SAMPLE_RATE, url: URL.createObjectURL(blob) };
    renderSlot(slot);
    updateGenerateButton();
  } catch (err) {
    toast(t("toast.badAudio", { v: err.message }), "error");
  }
}

/** Empty a slot and restore its drop hint. */
function clearSlot(slot) {
  state.slots[slot] = null;
  const key = slot === "source" ? "input.drop" : "prompt.drop";
  const drop = $(`[data-drop="${slot}"]`);
  drop.classList.remove("filled");
  drop.innerHTML = `<p data-i18n="${key}">${t(key)}</p>`;
  updateGenerateButton();
}

function setupDropZones() {
  $$("[data-drop]").forEach((zone) => {
    const slot = zone.dataset.drop;
    zone.ondragover = (e) => { e.preventDefault(); zone.classList.add("over"); };
    zone.ondragleave = () => zone.classList.remove("over");
    zone.ondrop = (e) => {
      e.preventDefault(); zone.classList.remove("over");
      const file = e.dataTransfer.files[0];
      if (file) setSlot(slot, file, file.name);
    };
  });
  $$("[data-file]").forEach((input) => {
    input.onchange = () => {
      const file = input.files[0];
      if (file) setSlot(input.dataset.file, file, file.name);
      input.value = "";
    };
  });
}

// ------------------------------------------------------------- recording
const recorder = { media: null, chunks: [], slot: null, stream: null, start: 0, raf: 0, cancelled: false };

async function startRecording(slot) {
  try {
    recorder.stream = await navigator.mediaDevices.getUserMedia({ audio: true });
  } catch (err) {
    toast(t("toast.noMic", { v: err.message }), "error");
    return;
  }
  recorder.slot = slot; recorder.chunks = []; recorder.cancelled = false;
  recorder.media = new MediaRecorder(recorder.stream);
  recorder.media.ondataavailable = (e) => recorder.chunks.push(e.data);
  recorder.media.onstop = () => {
    recorder.stream.getTracks().forEach((tr) => tr.stop());
    cancelAnimationFrame(recorder.raf);
    $("#record-sheet").hidden = true;
    if (!recorder.cancelled) {
      const blob = new Blob(recorder.chunks, { type: recorder.media.mimeType });
      setSlot(recorder.slot, blob, t("rec.name", { v: new Date().toLocaleTimeString(LANG) }));
    }
  };
  recorder.media.start();
  recorder.start = performance.now();
  $("#record-sheet").hidden = false;
  drawLevel();
}

function drawLevel() {
  const ctx = new AudioContext();
  const analyser = ctx.createAnalyser();
  ctx.createMediaStreamSource(recorder.stream).connect(analyser);
  const data = new Uint8Array(analyser.fftSize);
  const canvas = $("#level-meter"), g = canvas.getContext("2d");
  const loop = () => {
    if (recorder.media.state !== "recording") { ctx.close(); return; }
    analyser.getByteTimeDomainData(data);
    let peak = 0;
    for (const v of data) peak = Math.max(peak, Math.abs(v - 128) / 128);
    g.clearRect(0, 0, canvas.width, canvas.height);
    g.fillStyle = peak > 0.9 ? "#ff3b30" : "#34c759";
    g.fillRect(0, 0, canvas.width * peak, canvas.height);
    $("#record-timer").textContent = t("common.seconds", { v: ((performance.now() - recorder.start) / 1000).toFixed(1) });
    recorder.raf = requestAnimationFrame(loop);
  };
  loop();
}

function setupRecording() {
  $$("[data-record]").forEach((btn) => (btn.onclick = () => startRecording(btn.dataset.record)));
  $("#record-stop").onclick = () => recorder.media.stop();
  $("#record-cancel").onclick = () => { recorder.cancelled = true; recorder.media.stop(); };
}

// ------------------------------------------------------------ parameters
function refreshParamLabels() {
  const frames = Number($("#chunk-frames").value);
  $("#chunk-frames").nextElementSibling.textContent = t("params.chunkValue", { v: frames * 20 });
  $("#mode-hint").textContent = t(`params.${state.mode}Hint`);
  $("#stream-options").hidden = state.mode !== "streaming";
}

function setupParams() {
  const saved = JSON.parse(localStorage.getItem("streamvc-params") || "{}");
  state.mode = saved.mode === "offline" ? "offline" : "streaming";
  $("#chunk-frames").value = saved.chunk ?? 1;
  const save = () => {
    $$("#mode-switch button").forEach((b) => b.classList.toggle("active", b.dataset.mode === state.mode));
    refreshParamLabels();
    localStorage.setItem("streamvc-params", JSON.stringify({ mode: state.mode, chunk: $("#chunk-frames").value }));
  };
  $("#chunk-frames").addEventListener("input", save);
  $$("#mode-switch button").forEach((btn) => (btn.onclick = () => { state.mode = btn.dataset.mode; save(); }));
  save();
}

// ------------------------------------------------------- paper demo pairs
// Demo page of the paper (https://google-research.github.io/seanet/stream_vc/):
// LibriTTS test-clean sources converted to four VCTK speakers. "Use the demo
// samples" loads a source and the target speech into the slots (the server
// downloads and caches them under /google/...), and Google's StreamVC output
// for the same pair is shown next to ours.
const GOOGLE_SOURCES = [
  "1089_134686_000001_000001", "1188_133604_000004_000005", "1221_135766_000026_000005",
  "1284_1180_000005_000001", "1580_141083_000006_000002", "1995_1826_000005_000002",
  "2300_131720_000002_000003", "237_126133_000004_000000", "260_123286_000005_000001",
  "3729_6852_000004_000003",
];
const GOOGLE_TARGETS = ["p231", "p334", "p360", "p362"];
const GOOGLE_TARGET_FILE = (spk) => `samples/target/${spk}_001_002_003.wav`;

function googlePair(source, target) {
  return {
    inputs: { source: `samples/source/${source}.wav`, reference: GOOGLE_TARGET_FILE(target) },
    refs: { google_streamvc: `samples/converted/${source}_to_${target}_001_002_003_algo_vc_2023_08_11.wav` },
  };
}

const useGoogle = () => $("#google-use").checked;

function renderGoogleSelects() {
  const src = $("#google-source"), tgt = $("#google-target");
  const keepS = src.value, keepT = tgt.value;
  src.innerHTML = GOOGLE_SOURCES.map((id) => `<option value="${id}">${t("google.source", { v: id })}</option>`).join("");
  tgt.innerHTML = GOOGLE_TARGETS.map((id) => `<option value="${id}">${t("google.target", { v: id })}</option>`).join("");
  if (keepS) src.value = keepS;
  if (keepT) tgt.value = keepT;
  $("#google-select-row").hidden = !useGoogle();
  $("#google-players").hidden = !useGoogle();
}

async function fetchGoogleBlob(file) {
  const res = await fetch(`/google/${file}`);
  if (!res.ok) {
    const data = await res.json().catch(() => ({}));
    throw new Error(data.code ? t(`err.${data.code}`, { v: data.detail ?? "" }) : `HTTP ${res.status}`);
  }
  return res.blob();
}

/** Load the selected demo pair into the slots and show Google's output. */
async function loadGoogleExample() {
  renderGoogleSelects();
  if (!useGoogle()) { state.google = null; return; }
  const source = $("#google-source").value, target = $("#google-target").value;
  const pair = googlePair(source, target);
  const token = (state.googleToken = Symbol("google")); // ignore stale loads
  state.google = { source, target, refs: {} };
  const players = $("#google-players");
  players.innerHTML = `<p class="hint"><span class="spinner"></span>${t("google.loading")}</p>`;
  try {
    for (const [slot, file] of Object.entries(pair.inputs)) {
      const blob = await fetchGoogleBlob(file);
      if (token !== state.googleToken) return;
      await setSlot(slot, blob, file.split("/").pop());
      if (state.slots[slot]) state.slots[slot].fromGoogle = true;
    }
    state.google.refs = Object.fromEntries(Object.entries(pair.refs).map(([k, f]) => [k, `/google/${f}`]));
    players.innerHTML = "";
    renderGooglePlayers(players, state.google.refs);
  } catch (err) {
    if (token === state.googleToken) {
      players.innerHTML = "";
      toast(err.message, "error");
    }
  }
}

function renderGooglePlayers(container, refs) {
  for (const [key, src] of Object.entries(refs)) new WavePlayer(container, { label: t(`result.${key}`), src });
}

function setupGoogle() {
  $("#google-use").checked = localStorage.getItem("streamvc-google") === "1";
  $("#google-use").onchange = () => {
    localStorage.setItem("streamvc-google", useGoogle() ? "1" : "0");
    loadGoogleExample();
  };
  $("#google-source").onchange = loadGoogleExample;
  $("#google-target").onchange = loadGoogleExample;
  loadGoogleExample();
}

// ---------------------------------------------------------------- model
function renderCheckpoints() {
  const select = $("#ckpt-select");
  const previous = select.value;
  select.innerHTML = state.checkpoints.length
    ? state.checkpoints.map((c) => `<option value="${escapeHtml(c.path)}">${escapeHtml(c.path.split(/[\\/]/).slice(-3).join("/"))}(${c.size_mb} MB)</option>`).join("")
    : `<option value="">${t("side.noCkpt")}</option>`;
  if (previous) select.value = previous;
}

function renderModel() {
  const status = state.status;
  if (!status) return;
  const badge = $("#device-badge");
  badge.textContent = status.cuda ? (status.gpu || "GPU") : t("toolbar.cpuOnly");
  const m = status.model;
  badge.classList.toggle("ok", !!m);
  $("#subtitle").textContent = m ? `${m.params_m}M · ${m.latency_ms} ms · ${m.device}` : t("app.noModel");
  $("#model-info").innerHTML = m ? [
    ["info.params", `${m.params_m} M`], ["info.streamParams", `${m.stream_params_m} M`],
    ["info.latency", t("common.ms", { v: m.latency_ms })], ["info.rate", `${m.sample_rate / 1000} kHz`],
    ["info.teacher", m.teacher || "-"], ["info.device", m.device],
  ].map(([k, v]) => `<dt>${t(k)}</dt><dd>${escapeHtml(v)}</dd>`).join("") : "";
  updateGenerateButton();
}

async function loadModel() {
  const ckpt = $("#ckpt-path").value.trim() || $("#ckpt-select").value;
  if (!ckpt) { toast(t("toast.pickCkpt"), "error"); return; }
  const btn = $("#load-btn");
  btn.disabled = true; btn.textContent = t("side.loading");
  try {
    await api("/api/load", { ckpt, device: $("#device-select").value || null });
    state.status = await api("/api/status");
    renderModel();
    toast(t("toast.loaded"));
  } catch (err) {
    toast(err.message, "error");
  } finally {
    btn.disabled = false; btn.textContent = t("side.load");
  }
}

// -------------------------------------------------------------- convert
function updateGenerateButton() {
  let reason = "";
  if (!state.status?.loaded) reason = t("gen.needModel");
  else if (!state.slots.source) reason = t("gen.needInput");
  else if (!state.slots.reference) reason = t("gen.needPrompt");
  $("#generate-hint").textContent = state.busy ? t("gen.busy")
    : reason || t("gen.ready", { v: state.slots.source.duration.toFixed(1) });
  const btn = $("#generate-btn");
  btn.disabled = state.busy || !!reason;
  btn.innerHTML = state.busy ? `<span class="spinner"></span>${t("gen.running")}` : t("gen.button");
  renderLive();
}

async function generate() {
  state.busy = true;
  updateGenerateButton();
  try {
    const google = useGoogle() && state.google?.refs && state.slots.source?.fromGoogle ? state.google : null;
    const body = {
      name: google ? `Google ${google.source} → ${google.target}` : state.slots.source.name,
      source: await blobToBase64(state.slots.source.blob),
      reference: await blobToBase64(state.slots.reference.blob),
      mode: state.mode,
      chunk_frames: Number($("#chunk-frames").value),
      google: google ? google.refs : null,
    };
    const meta = await api("/api/convert", body);
    showResult(meta);
    await refreshHistory(meta.id);
    toast(t("toast.generated", { v: meta.stats.elapsed_s }));
  } catch (err) {
    toast(err.message, "error");
  } finally {
    state.busy = false;
    updateGenerateButton();
  }
}

const RESULT_TRACKS = ["converted", "source", "reference"];

function showResult(meta) {
  state.result = meta;
  if (WavePlayer.current) WavePlayer.current.pause();
  $("#result-card").hidden = false;
  $("#result-title").textContent = `${meta.name} · ${fmtDate(meta.created)}`;
  const players = $("#players");
  players.innerHTML = "";
  for (const key of RESULT_TRACKS.filter((k) => meta.files[k])) {
    new WavePlayer(players, { label: t(`result.${key}`), src: meta.files[key], download: `${meta.id}_${key}.wav` });
  }
  const refs = meta.google || {};
  $("#google-result").hidden = !Object.keys(refs).length;
  $("#google-result-players").innerHTML = "";
  renderGooglePlayers($("#google-result-players"), refs);
  renderStats();
  $("#result-card").scrollIntoView({ behavior: "smooth", block: "nearest" });
}

function renderStats() {
  const meta = state.result;
  if (!meta) return;
  const s = meta.stats;
  const ms = (v) => t("common.ms", { v });
  const rows = [
    ["stats.mode", t(`params.${s.mode}`)], ["stats.duration", t("common.seconds", { v: s.duration_s })],
    ["stats.elapsed", t("common.seconds", { v: s.elapsed_s })], ["stats.rtf", s.rtf],
  ];
  if (s.mode === "streaming") {
    rows.push(
      ["stats.chunk", ms(s.chunk_ms)], ["stats.compute", `${ms(s.chunk_compute_mean_ms)} / ${ms(s.chunk_compute_p95_ms)}`],
      ["stats.latency", ms(s.latency_ms)], ["stats.realtime", t(s.realtime ? "stats.yes" : "stats.no")],
    );
  }
  rows.push(["stats.archLatency", ms(s.architectural_latency_ms)], ["info.device", s.device]);
  $("#stats").innerHTML = rows.map(([k, v]) => `<div><dt>${t(k)}</dt><dd>${escapeHtml(v)}</dd></div>`).join("");
}

function renderHistory(activeId) {
  const list = $("#history");
  list.innerHTML = state.history.length ? "" : `<li class="empty">${t("side.noHistory")}</li>`;
  for (const item of state.history) {
    const li = document.createElement("li");
    li.classList.toggle("active", item.id === activeId);
    li.innerHTML = `<span>${escapeHtml(item.name)}</span><small>${fmtDate(item.created)} · ${t("common.seconds", { v: item.stats.duration_s })} · ${t(`params.${item.mode}`)}</small>`;
    li.onclick = () => {
      $$("#history li").forEach((x) => x.classList.remove("active"));
      li.classList.add("active");
      showResult(item);
    };
    list.append(li);
  }
}

async function refreshHistory(activeId = state.result?.id) {
  state.history = await api("/api/history");
  renderHistory(activeId);
}

// ------------------------------------------------------------------ live
// Microphone -> speaker conversion runs on the server (sounddevice); the page
// only picks the devices, starts / stops it and polls its status.
const live = { status: { running: false }, devices: null, timer: null, starting: false };

async function loadLiveDevices() {
  try {
    live.devices = await api("/api/live/devices");
  } catch (err) {
    live.devices = null;
    toast(err.message, "error");
  }
  renderLiveDevices();
}

function renderLiveDevices() {
  const saved = JSON.parse(localStorage.getItem("streamvc-live") || "{}");
  $("#live-passthrough").checked = !!saved.passthrough;
  const fill = (select, items, key) => {
    const current = select.value || saved[key] || "";
    const options = [`<option value="">${escapeHtml(t("live.default"))}</option>`].concat(
      (items || []).map((d) => `<option value="${d.index}">${escapeHtml(`${d.name} (${d.api})`)}</option>`));
    select.innerHTML = options.join("");
    select.value = (items || []).some((d) => String(d.index) === String(current)) ? String(current) : "";
  };
  fill($("#live-input"), live.devices?.inputs, "input");
  fill($("#live-output"), live.devices?.outputs, "output");
}

function saveLiveSettings() {
  localStorage.setItem("streamvc-live", JSON.stringify({
    input: $("#live-input").value, output: $("#live-output").value, passthrough: $("#live-passthrough").checked,
  }));
}

async function toggleLive() {
  if (live.starting) return;
  live.starting = true;
  renderLive();
  try {
    if (live.status.running) {
      live.status = await api("/api/live/stop", {});
    } else {
      saveLiveSettings();
      live.status = await api("/api/live/start", {
        reference: await blobToBase64(state.slots.reference.blob),
        chunk_frames: Number($("#chunk-frames").value),
        input: $("#live-input").value,
        output: $("#live-output").value,
        passthrough: $("#live-passthrough").checked,
      });
    }
  } catch (err) {
    toast(err.message, "error");
  } finally {
    live.starting = false;
  }
  pollLive();
}

/** Poll the status while a session runs; stop polling once it ends. */
async function pollLive() {
  clearTimeout(live.timer);
  try {
    const previous = live.status;
    live.status = await api("/api/live/status");
    if (previous.running && !live.status.running && live.status.error) {
      toast(t("err.live_failed", { v: live.status.error }), "error");
    }
  } catch {
    live.status = { running: false };
  }
  renderLive();
  if (live.status.running) live.timer = setTimeout(pollLive, 500);
}

function renderLive() {
  const s = live.status;
  const badge = $("#live-state");
  badge.textContent = t(s.running ? "live.running" : "live.idle");
  badge.className = `badge${s.running ? " ok" : ""}`;
  let reason = "";
  if (!state.status?.loaded) reason = t("gen.needModel");
  else if (!state.slots.reference) reason = t("gen.needPrompt");
  const btn = $("#live-btn");
  btn.disabled = live.starting || state.busy || (!s.running && !!reason);
  btn.innerHTML = live.starting ? `<span class="spinner"></span>${t(s.running ? "live.stop" : "live.start")}`
    : t(s.running ? "live.stop" : "live.start");
  btn.classList.toggle("danger", !!s.running);
  $("#live-hint").textContent = s.running ? "" : reason;
  const level = (key, value) => {
    const db = value > 0 ? 20 * Math.log10(value) : -Infinity;
    $(`#live-${key}-bar`).style.width = `${Math.max(0, Math.min(100, (db + 60) / 60 * 100))}%`;
    $(`#live-${key}-value`).textContent = s.running && Number.isFinite(db) ? `${db.toFixed(0)} dBFS` : "";
  };
  level("in", s.running ? s.in_level : 0);
  level("out", s.running ? s.out_level : 0);
  const ms = (v) => t("common.ms", { v });
  const rows = s.running ? [
    ["stats.chunk", ms(s.chunk_ms)],
    ["stats.compute", `${ms(s.compute_mean_ms)} / ${ms(s.compute_p95_ms)}`],
    ["stats.rtf", s.rtf],
    ["stats.latency", ms(s.latency_ms)],
    ["live.deviceLatency", ms(s.device_latency_ms)],
    ["live.rate", `${s.rate} Hz`],
    ["live.dropouts", `${s.underruns} / ${s.xruns}`],
    ["stats.elapsed", t("common.seconds", { v: s.elapsed_s })],
  ] : [];
  $("#live-stats").innerHTML = rows.map(([k, v]) => `<div><dt>${t(k)}</dt><dd>${escapeHtml(v)}</dd></div>`).join("");
}

function setupLive() {
  $("#live-btn").onclick = toggleLive;
  $("#live-refresh").onclick = loadLiveDevices;
  ["#live-input", "#live-output", "#live-passthrough"].forEach((id) => $(id).addEventListener("change", saveLiveSettings));
  languageHooks.push(() => { renderLiveDevices(); renderLive(); });
  loadLiveDevices();
  pollLive(); // a session may still be running from before a reload
}

// ------------------------------------------------------------- language
function setupLanguageSwitch() {
  const box = $("#lang-switch");
  box.innerHTML = Object.entries(LANGUAGES).map(([code, label]) => `<button data-lang="${code}">${label}</button>`).join("");
  $$("button", box).forEach((btn) => (btn.onclick = () => changeLanguage(btn.dataset.lang)));
}

/** Switch language and re-render every dynamic part of the page. */
async function changeLanguage(lang) {
  try {
    await setLang(lang);
  } catch (err) {
    toast(err.message, "error");
    return;
  }
  $$("#lang-switch button").forEach((b) => b.classList.toggle("active", b.dataset.lang === LANG));
  refreshParamLabels();
  renderCheckpoints();
  renderModel();
  renderHistory(state.result?.id);
  ["source", "reference"].forEach(renderSlot);
  if (state.result) showResult(state.result);
  renderGoogleSelects(); // translated option labels
  if (state.google?.refs && useGoogle()) {
    $("#google-players").innerHTML = "";
    renderGooglePlayers($("#google-players"), state.google.refs);
  }
  updateGenerateButton();
  languageHooks.forEach((hook) => hook());
}

// Other scripts (train.js) register re-render callbacks here.
const languageHooks = [];

// ----------------------------------------------------------------- views
const viewHooks = []; // called with the view name when it becomes visible

function showView(view) {
  $$("#view-switch button").forEach((b) => b.classList.toggle("active", b.dataset.view === view));
  $$("main[data-view]").forEach((m) => (m.hidden = m.dataset.view !== view));
  $$("[data-side]").forEach((s) => (s.hidden = s.dataset.side !== view));
  localStorage.setItem("streamvc-view", view);
  viewHooks.forEach((hook) => hook(view));
}

// ------------------------------------------------------------------ boot
async function boot() {
  setupLanguageSwitch();
  await changeLanguage(LANG);
  setupDropZones();
  setupRecording();
  setupParams();
  setupGoogle();
  setupLive();
  $("#load-btn").onclick = loadModel;
  $("#generate-btn").onclick = generate;
  $("#refresh-history").onclick = () => refreshHistory();
  $("#toggle-sidebar").onclick = () => $("#sidebar").classList.toggle("hidden");
  $("#zoom").onclick = () => $("#window").classList.toggle("zoomed");
  $$("#view-switch button").forEach((b) => (b.onclick = () => showView(b.dataset.view)));
  document.addEventListener("keydown", (e) => {
    if ((e.metaKey || e.ctrlKey) && e.key === "Enter" && !$("#generate-btn").disabled) generate();
    if (e.code === "Space" && WavePlayer.current && e.target === document.body) { e.preventDefault(); WavePlayer.current.toggle(); }
  });
  try {
    state.checkpoints = await api("/api/checkpoints");
    renderCheckpoints();
    state.status = await api("/api/status");
    renderModel();
    await refreshHistory();
  } catch (err) {
    toast(t("toast.noServer", { v: err.message }), "error");
  }
}

boot().then(() => showView(localStorage.getItem("streamvc-view") || "generate"));
