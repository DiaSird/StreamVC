//! Command-line mode of the `stream-vc` binary: file conversion and live
//! microphone conversion. Without a subcommand the binary opens the GUI.
//!
//!     stream-vc convert --model model.safetensors --source in.wav --reference voice.wav \
//!         --output out.wav [--mode streaming|offline] [--chunk-frames 1]
//!     stream-vc live --model model.safetensors --reference voice.wav [--chunk-frames 2]
//!         [--input NAME] [--output NAME] [--passthrough]
//!     stream-vc devices
//!
//! The model file comes from `python convert.py --ckpt X.ckpt --export_safetensors model.safetensors`.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use anyhow::Result;
use clap::{Parser, Subcommand, ValueEnum};
use stream_vc_core::audio::{load_wav, read_wav, write_wav};
use stream_vc_core::engine::{Mode, convert};
use stream_vc_core::live::{LiveConfig, LiveSession, list_devices};
use stream_vc_core::model::Model;
use stream_vc_core::resample::resample;

#[derive(Parser, Debug)]
#[command(
    name = "stream-vc",
    version,
    about = "StreamVC real-time voice conversion (no subcommand: open the GUI)"
)]
pub struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum ModeArg {
    Streaming,
    Offline,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// Convert a WAV file (like convert.py).
    Convert {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        source: PathBuf,
        /// Target speaker audio (about 3-10 s).
        #[arg(long)]
        reference: PathBuf,
        #[arg(long, default_value = "outputs/converted.wav")]
        output: PathBuf,
        #[arg(long, value_enum, default_value = "streaming")]
        mode: ModeArg,
        /// Streaming chunk size in 20 ms frames.
        #[arg(long, default_value_t = 1)]
        chunk_frames: usize,
        /// Write the output at the source's sample rate instead of 16 kHz.
        #[arg(long)]
        keep_rate: bool,
    },
    /// Live microphone -> speaker conversion (like realtime.py). Use headphones.
    Live {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        reference: PathBuf,
        #[arg(long, default_value_t = 2)]
        chunk_frames: usize,
        /// Input device name (see `stream-vc devices`).
        #[arg(long)]
        input: Option<String>,
        #[arg(long)]
        output: Option<String>,
        /// Play the microphone unconverted (device check).
        #[arg(long)]
        passthrough: bool,
    },
    /// List audio devices.
    Devices,
}

/// First arguments that select command-line mode instead of the GUI.
pub const COMMANDS: &[&str] = &[
    "convert",
    "live",
    "devices",
    "help",
    "-h",
    "--help",
    "-V",
    "--version",
];

pub fn run() -> Result<()> {
    match Cli::parse().command {
        Command::Convert {
            model,
            source,
            reference,
            output,
            mode,
            chunk_frames,
            keep_rate,
        } => {
            let model = Model::load(&model)?;
            let sr = model.sample_rate();
            let (src, src_rate) = read_wav(&source)?;
            let src = resample(&src, src_rate, sr);
            let reference = load_wav(&reference, sr)?;
            let mode = match mode {
                ModeArg::Streaming => Mode::Streaming,
                ModeArg::Offline => Mode::Offline,
            };
            let (out, stats) = convert(&model, &src, &reference, mode, chunk_frames)?;
            if keep_rate {
                write_wav(&output, &resample(&out, sr, src_rate), src_rate)?;
            } else {
                write_wav(&output, &out, sr)?;
            }
            println!("{}", serde_json::to_string_pretty(&stats)?);
            println!("Saved {}", output.display());
        }
        Command::Live {
            model,
            reference,
            chunk_frames,
            input,
            output,
            passthrough,
        } => {
            let model = Arc::new(Model::load(&model)?);
            let reference = load_wav(&reference, model.sample_rate())?;
            let speaker = model.speaker_embedding(&reference)?;
            let config = LiveConfig {
                input,
                output,
                chunk_frames,
                passthrough,
            };
            let session = LiveSession::start(Arc::clone(&model), speaker, &config)?;
            let s = session.status();
            println!(
                "{} -> {} at {} Hz, {:.0} ms blocks. Ctrl+C to stop.",
                s.input, s.output, s.rate, s.chunk_ms
            );
            while session.is_running() {
                std::thread::sleep(Duration::from_secs(1));
                let s = session.status();
                print!(
                    "\rcompute {:5.1} ms (p95 {:5.1})  rtf {:.2}  latency {:5.0} ms  underruns {}  in {:.2} out {:.2}   ",
                    s.compute_mean_ms,
                    s.compute_p95_ms,
                    s.rtf,
                    s.latency_ms,
                    s.underruns,
                    s.in_level,
                    s.out_level
                );
                std::io::Write::flush(&mut std::io::stdout())?;
            }
            if let Some(err) = session.status().error {
                anyhow::bail!("live conversion stopped: {err}");
            }
        }
        Command::Devices => {
            let list = list_devices()?;
            println!("Inputs:");
            for d in &list.inputs {
                println!(
                    "  {}{} ({} Hz)",
                    if d.is_default { "* " } else { "  " },
                    d.name,
                    d.rate
                );
            }
            println!("Outputs:");
            for d in &list.outputs {
                println!(
                    "  {}{} ({} Hz)",
                    if d.is_default { "* " } else { "  " },
                    d.name,
                    d.rate
                );
            }
        }
    }
    Ok(())
}
