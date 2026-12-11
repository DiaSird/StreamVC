//! StreamVC desktop app (egui): live microphone conversion and file
//! conversion with a macOS-style window. The same binary is the command-line
//! tool: `stream-vc convert|live|devices ...` (see `cli.rs`).
//!
//! Models come from `python convert.py --ckpt X.ckpt --export_safetensors model.safetensors`.

mod cli;
mod theme;
mod widgets;

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::mpsc::{Receiver, channel};
use std::time::Duration;

use anyhow::Result;
use egui::{
    Align, Color32, CornerRadius, Frame, Layout, Margin, RichText, Sense, Stroke, Ui,
    ViewportCommand, vec2,
};
use stream_vc_core::audio::{load_wav, read_wav, write_wav};
use stream_vc_core::engine::{Mode, Stats, convert};
use stream_vc_core::live::{DeviceList, LiveConfig, LiveSession, LiveStatus, list_devices};
use stream_vc_core::model::Model;
use stream_vc_core::resample::resample;
use widgets::{
    Light, card, meter, primary_button, section, segmented, stat_row, switch, traffic_light,
};

#[derive(Clone, Copy, PartialEq, Eq)]
enum View {
    Live,
    Convert,
}

struct Reference {
    path: PathBuf,
    seconds: f32,
    speaker: Vec<f32>,
}

type ConvertJob = Receiver<Result<(PathBuf, Stats)>>;

struct App {
    view: View,
    model: Option<Arc<Model>>,
    model_path: Option<PathBuf>,
    /// Target voices loaded in advance; `selected` is the one in use.
    voices: Vec<Reference>,
    selected: usize,
    // live
    devices: DeviceList,
    input: Option<String>,
    output: Option<String>,
    chunk_frames: usize,
    passthrough: bool,
    session: Option<LiveSession>,
    status: LiveStatus,
    levels: (f32, f32),
    // convert
    source: Option<PathBuf>,
    mode: Mode,
    convert_chunk: usize,
    keep_rate: bool,
    job: Option<ConvertJob>,
    result: Option<(PathBuf, Stats)>,
    // status line
    message: Option<(String, bool)>,
}

impl App {
    fn new(ctx: &egui::Context) -> Self {
        theme::install(ctx);
        let mut app = Self {
            view: View::Live,
            model: None,
            model_path: None,
            voices: Vec::new(),
            selected: 0,
            devices: DeviceList::default(),
            input: None,
            output: None,
            chunk_frames: 2,
            passthrough: false,
            session: None,
            status: LiveStatus::default(),
            levels: (0.0, 0.0),
            source: None,
            mode: Mode::Streaming,
            convert_chunk: 1,
            keep_rate: false,
            job: None,
            result: None,
            message: None,
        };
        app.refresh_devices();
        // Command line: stream-vc model.safetensors [voice1.wav voice2.wav ...]
        let mut args = std::env::args().skip(1).map(PathBuf::from);
        if let Some(model) = args.next() {
            app.load_model(model);
        }
        for voice in args {
            app.load_reference(voice);
        }
        if !app.voices.is_empty() {
            app.select_voice(0);
        }
        app
    }

    /// The selected target voice.
    fn reference(&self) -> Option<&Reference> {
        self.voices.get(self.selected)
    }

    /// Use voice `index`; a running live session switches without restarting.
    fn select_voice(&mut self, index: usize) {
        let Some(voice) = self.voices.get(index) else {
            return;
        };
        self.selected = index;
        let name = file_name(&voice.path);
        if let Some(session) = &self.session {
            session.set_speaker(voice.speaker.clone());
        }
        self.info(format!("Target voice: {name}"));
    }

    fn info(&mut self, text: impl Into<String>) {
        self.message = Some((text.into(), false));
    }

    fn error(&mut self, err: &anyhow::Error) {
        self.message = Some((format!("{err:#}"), true));
    }

    fn refresh_devices(&mut self) {
        match list_devices() {
            Ok(list) => self.devices = list,
            Err(e) => self.error(&e),
        }
    }

    fn load_model(&mut self, path: PathBuf) {
        self.stop_live();
        match Model::load(&path) {
            Ok(model) => {
                let model = Arc::new(model);
                let cfg = &model.config;
                self.info(format!(
                    "Loaded StreamVC-{} ({:.0} ms latency)",
                    cfg.architecture,
                    model.latency_ms()
                ));
                self.model = Some(Arc::clone(&model));
                self.model_path = Some(path);
                // The speaker embeddings depend on the model.
                let (paths, selected): (Vec<PathBuf>, usize) = (
                    self.voices.drain(..).map(|v| v.path).collect(),
                    self.selected,
                );
                for path in paths {
                    self.load_reference(path);
                }
                self.selected = selected.min(self.voices.len().saturating_sub(1));
            }
            Err(e) => self.error(&e),
        }
    }

    #[allow(clippy::cast_precision_loss)]
    fn load_reference(&mut self, path: PathBuf) {
        let Some(model) = self.model.clone() else {
            self.message = Some(("Open a model first".into(), true));
            return;
        };
        let result = load_wav(&path, model.sample_rate()).and_then(|wav| {
            let speaker = model.speaker_embedding(&wav)?;
            Ok((wav.len() as f32 / model.sample_rate() as f32, speaker))
        });
        match result {
            Ok((seconds, speaker)) if seconds >= 0.1 => {
                let voice = Reference {
                    path,
                    seconds,
                    speaker,
                };
                let index = match self.voices.iter().position(|v| v.path == voice.path) {
                    Some(i) => {
                        self.voices[i] = voice; // reloaded (e.g. the file changed)
                        i
                    }
                    None => {
                        self.voices.push(voice);
                        self.voices.len() - 1
                    }
                };
                self.select_voice(index);
            }
            Ok(_) => self.message = Some(("The target voice is too short".into(), true)),
            Err(e) => self.error(&e),
        }
    }

    fn start_live(&mut self) {
        let (Some(model), Some(reference)) = (self.model.clone(), self.reference()) else {
            return;
        };
        let config = LiveConfig {
            input: self.input.clone(),
            output: self.output.clone(),
            chunk_frames: self.chunk_frames,
            passthrough: self.passthrough,
        };
        match LiveSession::start(model, reference.speaker.clone(), &config) {
            Ok(session) => {
                self.status = session.status();
                self.info(format!(
                    "Live: {} → {} at {} Hz",
                    self.status.input, self.status.output, self.status.rate
                ));
                self.session = Some(session);
            }
            Err(e) => self.error(&e),
        }
    }

    fn stop_live(&mut self) {
        if let Some(session) = self.session.take() {
            session.stop();
        }
        self.status.running = false;
        self.levels = (0.0, 0.0);
    }

    fn start_convert(&mut self) {
        let (Some(model), Some(reference), Some(source)) =
            (self.model.clone(), self.reference(), self.source.clone())
        else {
            return;
        };
        let reference_path = reference.path.clone();
        let (mode, chunk, keep_rate) = (self.mode, self.convert_chunk, self.keep_rate);
        let output = output_path(&source);
        let (tx, rx) = channel();
        std::thread::spawn(move || {
            let run = || -> Result<(PathBuf, Stats)> {
                let sr = model.sample_rate();
                let (src, src_rate) = read_wav(&source)?;
                let src = resample(&src, src_rate, sr);
                let reference = load_wav(&reference_path, sr)?;
                let (out, stats) = convert(&model, &src, &reference, mode, chunk)?;
                if keep_rate {
                    write_wav(&output, &resample(&out, sr, src_rate), src_rate)?;
                } else {
                    write_wav(&output, &out, sr)?;
                }
                Ok((output, stats))
            };
            let _ = tx.send(run());
        });
        self.job = Some(rx);
        self.result = None;
        self.info("Converting…");
    }

    fn poll(&mut self, ctx: &egui::Context) {
        if let Some(session) = &self.session {
            self.status = session.status();
            // Peak hold with a smooth fall-off.
            self.levels.0 = self.status.in_level.max(self.levels.0 * 0.85);
            self.levels.1 = self.status.out_level.max(self.levels.1 * 0.85);
            if !self.status.running {
                let err = self
                    .status
                    .error
                    .clone()
                    .unwrap_or_else(|| "stopped".into());
                self.stop_live();
                self.message = Some((format!("Live conversion stopped: {err}"), true));
            }
            ctx.request_repaint_after(Duration::from_millis(60));
        }
        if let Some(job) = &self.job {
            match job.try_recv() {
                Ok(Ok((path, stats))) => {
                    self.job = None;
                    self.info(format!("Saved {}", path.display()));
                    self.result = Some((path, stats));
                }
                Ok(Err(e)) => {
                    self.job = None;
                    self.error(&e);
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => {
                    ctx.request_repaint_after(Duration::from_millis(100));
                }
                Err(std::sync::mpsc::TryRecvError::Disconnected) => self.job = None,
            }
        }
    }

    // ------------------------------------------------------------ title bar
    fn title_bar(ui: &mut Ui) {
        let height = 38.0;
        let (rect, response) =
            ui.allocate_exact_size(vec2(ui.available_width(), height), Sense::click_and_drag());
        if response.drag_started() {
            ui.ctx().send_viewport_cmd(ViewportCommand::StartDrag);
        }
        let maximized = ui.ctx().input(|i| i.viewport().maximized.unwrap_or(false));
        if response.double_clicked() {
            ui.ctx()
                .send_viewport_cmd(ViewportCommand::Maximized(!maximized));
        }
        ui.painter().text(
            rect.center(),
            egui::Align2::CENTER_CENTER,
            "StreamVC",
            egui::FontId::proportional(13.5),
            theme::SECONDARY,
        );
        let lights = egui::Rect::from_min_size(rect.min + vec2(14.0, 13.0), vec2(56.0, 12.0));
        let hovered = ui.rect_contains_pointer(lights.expand(4.0));
        let mut child = ui.new_child(
            egui::UiBuilder::new()
                .max_rect(lights)
                .layout(Layout::left_to_right(Align::Center)),
        );
        child.spacing_mut().item_spacing.x = 8.0;
        if traffic_light(&mut child, &Light::Close, hovered).clicked() {
            child.ctx().send_viewport_cmd(ViewportCommand::Close);
        }
        if traffic_light(&mut child, &Light::Minimize, hovered).clicked() {
            child
                .ctx()
                .send_viewport_cmd(ViewportCommand::Minimized(true));
        }
        if traffic_light(&mut child, &Light::Zoom, hovered).clicked() {
            child
                .ctx()
                .send_viewport_cmd(ViewportCommand::Maximized(!maximized));
        }
    }

    // -------------------------------------------------------------- sidebar
    fn sidebar(&mut self, ui: &mut Ui) {
        ui.add_space(4.0);
        section(ui, "Library");
        for (view, icon, label) in [
            (View::Live, "🎙", "Live"),
            (View::Convert, "🗂", "Convert file"),
        ] {
            let selected = self.view == view;
            let text = RichText::new(format!("{icon}  {label}")).color(if selected {
                Color32::WHITE
            } else {
                theme::TEXT
            });
            let button = egui::Button::new(text)
                .fill(if selected {
                    theme::ACCENT
                } else {
                    Color32::TRANSPARENT
                })
                .stroke(Stroke::NONE)
                .corner_radius(CornerRadius::same(6))
                .min_size(vec2(ui.available_width(), 28.0));
            if ui.add(button).clicked() {
                self.view = view;
            }
        }
        ui.add_space(14.0);
        section(ui, "Model");
        let model_text = self
            .model_path
            .as_deref()
            .map_or_else(|| "No model".to_owned(), file_name);
        ui.label(RichText::new(model_text).strong());
        if let Some(model) = &self.model {
            let c = &model.config;
            ui.label(
                RichText::new(format!(
                    "StreamVC-{} · {:.0} ms · {} Hz",
                    c.architecture,
                    model.latency_ms(),
                    c.sample_rate
                ))
                .small()
                .color(theme::SECONDARY),
            );
        }
        if ui.button("Open model…").clicked() {
            if let Some(path) = rfd::FileDialog::new()
                .add_filter("StreamVC model", &["safetensors"])
                .pick_file()
            {
                self.load_model(path);
            }
        }
        ui.add_space(14.0);
        section(ui, "Target voices");
        let mut pick = None;
        let mut remove = None;
        egui::ScrollArea::vertical()
            .id_salt("voices")
            .max_height(220.0)
            .show(ui, |ui| {
                for (i, voice) in self.voices.iter().enumerate() {
                    let selected = i == self.selected;
                    ui.horizontal(|ui| {
                        let text = RichText::new(format!(
                            "{}  {:.1} s",
                            shorten(&file_name(&voice.path), 18),
                            voice.seconds
                        ))
                        .color(if selected {
                            Color32::WHITE
                        } else {
                            theme::TEXT
                        });
                        let button = egui::Button::new(text)
                            .fill(if selected {
                                theme::ACCENT
                            } else {
                                Color32::TRANSPARENT
                            })
                            .stroke(Stroke::NONE)
                            .corner_radius(CornerRadius::same(6))
                            .min_size(vec2(ui.available_width() - 34.0, 26.0));
                        if ui
                            .add(button)
                            .on_hover_text(voice.path.display().to_string())
                            .clicked()
                        {
                            pick = Some(i);
                        }
                        if ui
                            .small_button("×")
                            .on_hover_text("Remove from the list")
                            .clicked()
                        {
                            remove = Some(i);
                        }
                    });
                }
                if self.voices.is_empty() {
                    ui.label(RichText::new("No voice loaded").color(theme::SECONDARY));
                }
            });
        if let Some(i) = pick {
            self.select_voice(i);
        }
        if let Some(i) = remove {
            self.voices.remove(i);
            if self.voices.is_empty() {
                self.stop_live();
            } else {
                let next = if self.selected > i {
                    self.selected - 1
                } else {
                    self.selected
                };
                self.select_voice(next.min(self.voices.len() - 1));
            }
        }
        if ui
            .add_enabled(self.model.is_some(), egui::Button::new("Add voices…"))
            .on_hover_text("WAV files of the voices to convert to; several at once")
            .clicked()
        {
            if let Some(paths) = rfd::FileDialog::new()
                .add_filter("WAV audio", &["wav"])
                .pick_files()
            {
                for path in paths {
                    self.load_reference(path);
                }
            }
        }
        ui.with_layout(Layout::bottom_up(Align::Min), |ui| {
            ui.add_space(6.0);
            ui.label(
                RichText::new("3–10 s of clean speech works best")
                    .small()
                    .color(theme::SECONDARY),
            );
        });
    }

    // ----------------------------------------------------------------- live
    fn live_view(&mut self, ui: &mut Ui) {
        ui.heading("Live conversion");
        ui.label(
            RichText::new(
                "Microphone → target voice → speakers. Use headphones to avoid feedback.",
            )
            .color(theme::SECONDARY),
        );
        ui.add_space(6.0);
        let running = self.session.is_some();
        card(ui, |ui| {
            section(ui, "Devices");
            {
                egui::Grid::new("devices")
                    .num_columns(2)
                    .spacing(vec2(12.0, 8.0))
                    .show(ui, |ui| {
                        ui.label("Input");
                        ui.add_enabled_ui(!running, |ui| {
                            device_combo(ui, "input", &mut self.input, &self.devices.inputs);
                        });
                        ui.end_row();
                        ui.label("Output");
                        ui.add_enabled_ui(!running, |ui| {
                            device_combo(ui, "output", &mut self.output, &self.devices.outputs);
                        });
                        ui.end_row();
                        ui.label("Block");
                        ui.add_enabled(
                            !running,
                            egui::Slider::new(&mut self.chunk_frames, 1..=10)
                                .custom_formatter(|v, _| format!("{:.0} ms", v * 20.0)),
                        );
                        ui.end_row();
                        ui.label("Pass-through");
                        ui.horizontal(|ui| {
                            if switch(ui, &mut self.passthrough).changed() {
                                if let Some(session) = &self.session {
                                    session.set_passthrough(self.passthrough);
                                }
                            }
                            ui.label(
                                RichText::new("play the microphone unconverted")
                                    .small()
                                    .color(theme::SECONDARY),
                            );
                        });
                        ui.end_row();
                    });
            }
            if ui
                .add_enabled(!running, egui::Button::new("Refresh devices"))
                .clicked()
            {
                self.refresh_devices();
            }
        });
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            let ready = self.model.is_some() && self.reference().is_some();
            if running {
                if primary_button(ui, "Stop", theme::RED, true).clicked() {
                    self.stop_live();
                    self.info("Live conversion stopped");
                }
            } else if primary_button(ui, "Start", theme::ACCENT, ready).clicked() {
                self.start_live();
            }
            let hint = if running {
                RichText::new("● Live").color(theme::GREEN).strong()
            } else if self.model.is_none() {
                RichText::new("Open a model in the sidebar").color(theme::SECONDARY)
            } else if self.reference().is_none() {
                RichText::new("Choose a target voice in the sidebar").color(theme::SECONDARY)
            } else {
                RichText::new("Ready").color(theme::SECONDARY)
            };
            ui.label(hint);
        });
        ui.add_space(4.0);
        card(ui, |ui| {
            section(ui, "Levels");
            meter(ui, "Input", self.levels.0);
            meter(ui, "Output", self.levels.1);
        });
        if running {
            let s = &self.status;
            card(ui, |ui| {
                section(ui, "Performance");
                egui::Grid::new("live-stats")
                    .num_columns(2)
                    .spacing(vec2(24.0, 4.0))
                    .show(ui, |ui| {
                        stat_row(ui, "Block", format!("{:.0} ms @ {} Hz", s.chunk_ms, s.rate));
                        stat_row(
                            ui,
                            "Compute (mean / p95)",
                            format!("{:.1} / {:.1} ms", s.compute_mean_ms, s.compute_p95_ms),
                        );
                        stat_row(ui, "Real-time factor", format!("{:.2}", s.rtf));
                        stat_row(ui, "End-to-end latency", format!("{:.0} ms", s.latency_ms));
                        stat_row(
                            ui,
                            "Underruns / dropped",
                            format!("{} / {}", s.underruns, s.dropped),
                        );
                        stat_row(ui, "Running for", format!("{:.0} s", s.elapsed_s));
                    });
            });
        }
    }

    // -------------------------------------------------------------- convert
    fn convert_view(&mut self, ui: &mut Ui) {
        ui.heading("Convert a file");
        ui.label(
            RichText::new("Same modes as convert.py: streaming (chunked, timed) or offline.")
                .color(theme::SECONDARY),
        );
        ui.add_space(6.0);
        let busy = self.job.is_some();
        card(ui, |ui| {
            section(ui, "Source");
            ui.horizontal(|ui| {
                let text = self
                    .source
                    .as_deref()
                    .map_or_else(|| "No file".to_owned(), file_name);
                ui.label(RichText::new(text).strong());
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if ui
                        .add_enabled(!busy, egui::Button::new("Choose…"))
                        .clicked()
                    {
                        if let Some(path) = rfd::FileDialog::new()
                            .add_filter("WAV audio", &["wav"])
                            .pick_file()
                        {
                            self.source = Some(path);
                        }
                    }
                });
            });
            if let Some(src) = &self.source {
                ui.label(
                    RichText::new(format!("→ {}", output_path(src).display()))
                        .small()
                        .color(theme::SECONDARY),
                );
            }
        });
        card(ui, |ui| {
            section(ui, "Options");
            ui.add_enabled_ui(!busy, |ui| {
                segmented(
                    ui,
                    &mut self.mode,
                    &[(Mode::Streaming, "Streaming"), (Mode::Offline, "Offline")],
                );
                if self.mode == Mode::Streaming {
                    ui.add(
                        egui::Slider::new(&mut self.convert_chunk, 1..=25)
                            .text("chunk")
                            .custom_formatter(|v, _| format!("{:.0} ms", v * 20.0)),
                    );
                }
                ui.horizontal(|ui| {
                    switch(ui, &mut self.keep_rate);
                    ui.label("Keep the source sample rate (otherwise 16 kHz)");
                });
            });
        });
        ui.horizontal(|ui| {
            let ready = self.model.is_some()
                && self.reference().is_some()
                && self.source.is_some()
                && !busy;
            if primary_button(
                ui,
                if busy { "Converting…" } else { "Convert" },
                theme::ACCENT,
                ready,
            )
            .clicked()
            {
                self.start_convert();
            }
            if busy {
                ui.spinner();
            }
        });
        if let Some((path, s)) = &self.result {
            card(ui, |ui| {
                section(ui, "Result");
                egui::Grid::new("convert-stats")
                    .num_columns(2)
                    .spacing(vec2(24.0, 4.0))
                    .show(ui, |ui| {
                        stat_row(ui, "File", file_name(path));
                        stat_row(ui, "Mode", s.mode.clone());
                        stat_row(ui, "Duration", format!("{:.2} s", s.duration_s));
                        stat_row(ui, "Real-time factor", format!("{:.3}", s.rtf));
                        if s.mode == "streaming" {
                            stat_row(
                                ui,
                                "Chunk",
                                format!("{:.0} ms ({} chunks)", s.chunk_ms, s.chunks),
                            );
                            stat_row(
                                ui,
                                "Compute (mean / p95)",
                                format!(
                                    "{:.1} / {:.1} ms",
                                    s.chunk_compute_mean_ms, s.chunk_compute_p95_ms
                                ),
                            );
                            stat_row(ui, "End-to-end latency", format!("{:.0} ms", s.latency_ms));
                            stat_row(ui, "Real time", if s.realtime { "yes" } else { "no" });
                        }
                        stat_row(
                            ui,
                            "Architectural latency",
                            format!("{:.0} ms", s.architectural_latency_ms),
                        );
                    });
                if ui.button("Show in folder").clicked() {
                    if let Some(dir) = path.parent() {
                        let _ = open_folder(dir);
                    }
                }
            });
        }
    }
}

fn file_name(path: &Path) -> String {
    path.file_name().map_or_else(
        || path.display().to_string(),
        |n| n.to_string_lossy().into_owned(),
    )
}

/// "very_long_file_name.wav" -> "very_lon…name.wav" (at most `max` characters).
fn shorten(name: &str, max: usize) -> String {
    let chars: Vec<char> = name.chars().collect();
    if chars.len() <= max {
        return name.to_owned();
    }
    let tail = max / 2;
    let head = max - tail - 1;
    let mut out: String = chars[..head].iter().collect();
    out.push('…');
    out.extend(&chars[chars.len() - tail..]);
    out
}

fn output_path(source: &Path) -> PathBuf {
    let stem = source
        .file_stem()
        .map_or_else(|| "output".into(), |s| s.to_string_lossy().into_owned());
    source.with_file_name(format!("{stem}_converted.wav"))
}

fn open_folder(dir: &Path) -> std::io::Result<std::process::Child> {
    let program = if cfg!(target_os = "windows") {
        "explorer"
    } else if cfg!(target_os = "macos") {
        "open"
    } else {
        "xdg-open"
    };
    std::process::Command::new(program).arg(dir).spawn()
}

fn device_combo(
    ui: &mut Ui,
    id: &str,
    selected: &mut Option<String>,
    devices: &[stream_vc_core::live::DeviceInfo],
) {
    let default_name = devices
        .iter()
        .find(|d| d.is_default)
        .map_or("", |d| d.name.as_str());
    let current = selected
        .clone()
        .unwrap_or_else(|| format!("System default ({default_name})"));
    egui::ComboBox::from_id_salt(id)
        .width(340.0)
        .selected_text(current)
        .show_ui(ui, |ui| {
            ui.selectable_value(selected, None, "System default");
            for d in devices {
                ui.selectable_value(
                    selected,
                    Some(d.name.clone()),
                    format!("{}  ({} Hz)", d.name, d.rate),
                );
            }
        });
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.poll(&ctx);
        // Files dropped on the window: .safetensors = model, .wav = voice / source.
        let dropped: Vec<PathBuf> = ctx.input(|i| {
            i.raw
                .dropped_files
                .iter()
                .map(|f| f.path().to_path_buf())
                .filter(|p| !p.as_os_str().is_empty())
                .collect()
        });
        for path in dropped {
            match path.extension().and_then(|e| e.to_str()) {
                Some("safetensors") => self.load_model(path),
                Some("wav") if self.view == View::Convert && self.reference().is_some() => {
                    self.source = Some(path);
                }
                Some("wav") => self.load_reference(path),
                _ => self.message = Some(("Drop a .safetensors model or a .wav file".into(), true)),
            }
        }

        let window = Frame::new()
            .fill(theme::WINDOW)
            .corner_radius(CornerRadius::same(12))
            .stroke(Stroke::new(1.0, Color32::from_gray(200)));
        window.show(ui, |ui| {
            ui.set_min_size(ui.available_size());
            egui::Panel::left("sidebar")
                .exact_size(230.0)
                .resizable(false)
                .show_separator_line(true)
                .frame(
                    Frame::new()
                        .fill(theme::SIDEBAR)
                        .corner_radius(CornerRadius {
                            nw: 12,
                            sw: 12,
                            ne: 0,
                            se: 0,
                        })
                        .inner_margin(Margin {
                            left: 12,
                            right: 12,
                            top: 0,
                            bottom: 10,
                        }),
                )
                .show(ui, |ui| {
                    Self::title_bar(ui);
                    self.sidebar(ui);
                });
            egui::Panel::bottom("status")
                .exact_size(28.0)
                .show_separator_line(true)
                .frame(Frame::new().fill(theme::WINDOW).inner_margin(Margin {
                    left: 16,
                    right: 16,
                    top: 6,
                    bottom: 4,
                }))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        if let Some((text, is_error)) = &self.message {
                            let color = if *is_error {
                                theme::RED
                            } else {
                                theme::SECONDARY
                            };
                            ui.label(RichText::new(text).small().color(color));
                        }
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            resize_grip(ui);
                        });
                    });
                });
            egui::CentralPanel::no_frame().show(ui, |ui| {
                Frame::new()
                    .inner_margin(Margin {
                        left: 24,
                        right: 24,
                        top: 20,
                        bottom: 12,
                    })
                    .show(ui, |ui| {
                        egui::ScrollArea::vertical()
                            .auto_shrink(false)
                            .show(ui, |ui| match self.view {
                                View::Live => self.live_view(ui),
                                View::Convert => self.convert_view(ui),
                            });
                    });
            });
        });
    }

    fn clear_color(&self, _visuals: &egui::Visuals) -> [f32; 4] {
        [0.0, 0.0, 0.0, 0.0] // transparent corners around the rounded window
    }

    fn on_exit(&mut self) {
        self.stop_live();
    }
}

/// Bottom-right corner handle to resize the borderless window.
fn resize_grip(ui: &mut Ui) {
    let (rect, response) = ui.allocate_exact_size(vec2(14.0, 14.0), Sense::drag());
    let painter = ui.painter();
    for i in 0..3 {
        #[allow(clippy::cast_precision_loss)]
        let o = 4.0 * i as f32;
        painter.line_segment(
            [
                rect.right_bottom() - vec2(10.0 - o, 0.0),
                rect.right_bottom() - vec2(0.0, 10.0 - o),
            ],
            Stroke::new(1.0, theme::SECONDARY),
        );
    }
    if response.hovered() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeNwSe);
    }
    if response.drag_started() {
        ui.ctx().send_viewport_cmd(ViewportCommand::BeginResize(
            egui::viewport::ResizeDirection::SouthEast,
        ));
    }
}

fn main() -> anyhow::Result<()> {
    let first = std::env::args().nth(1);
    if first.is_some_and(|a| cli::COMMANDS.contains(&a.as_str())) {
        return cli::run();
    }
    hide_own_console();
    run_gui().map_err(|e| anyhow::anyhow!("{e}"))
}

/// The binary is a console program so the CLI prints to the terminal. When the
/// GUI was started by double-click, Windows created a console just for us:
/// release it so no empty console window stays open (from a terminal it is kept).
#[cfg(windows)]
fn hide_own_console() {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetConsoleProcessList(list: *mut u32, count: u32) -> u32;
        fn FreeConsole() -> i32;
    }
    let mut ids = [0_u32; 2];
    // SAFETY: plain Win32 calls; `ids` outlives the call and its length is passed.
    unsafe {
        if GetConsoleProcessList(ids.as_mut_ptr(), 2) == 1 {
            FreeConsole();
        }
    }
}

#[cfg(not(windows))]
fn hide_own_console() {}

fn run_gui() -> eframe::Result {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("StreamVC")
            .with_inner_size([980.0, 680.0])
            .with_min_inner_size([780.0, 560.0])
            .with_decorations(false)
            .with_transparent(true),
        ..Default::default()
    };
    eframe::run_native(
        "StreamVC",
        options,
        Box::new(|cc| Ok(Box::new(App::new(&cc.egui_ctx)))),
    )
}
