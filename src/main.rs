mod ax;
mod capture;
mod macos;
mod memory;
mod protocol;
mod stt;
mod telemetry;
mod tools;
mod turn;
mod ws;

use anyhow::{Context, Result, bail};
use clap::{Args, Parser, Subcommand, ValueEnum};
use serde::Deserialize;
use serde_json::Value;
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};
use tokio::sync::mpsc;

use crate::ax::{
    AxSession, focus_app_or_window, format_windows, inspect_focused_ui, list_windows,
};
use crate::capture::{CapturedFrame, ImageFormat, ScreenCapturer, patches_for_size};
use crate::macos::{
    ExecOptions, PreemptionGuard, execute_action, has_accessibility_permission,
    has_screen_recording_permission, is_potentially_destructive, main_display_bounds,
};
use crate::memory::{append_note, load_memory};
use crate::protocol::{
    ComputerAction, FunctionCall, SafetyCheck, computer_call_output_item,
    function_call_output_image_item, function_call_output_text_item, user_text_message,
};
use crate::telemetry::{SessionTelemetry, StepMetrics};
use crate::ws::{DEFAULT_WS_URL, ResponsesWsClient, SessionConfig};

const COMPACT_TOKEN_THRESHOLD: u64 = 200_000;

#[derive(Parser)]
#[command(
    name = "moondive",
    version,
    about = "Low-latency macOS computer-use harness over OpenAI Responses API WebSockets"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Check macOS permissions, display geometry, API key, and capture speed.
    Doctor,
    /// Inspect the macOS Accessibility (AX) tree of the currently focused window.
    Inspect {
        /// Max elements to dump.
        #[arg(long, default_value_t = 60)]
        max_nodes: usize,
    },
    /// Benchmark local screen capture + 32x32 patch-budget resize + encode latency.
    Bench {
        /// Iterations per configuration.
        #[arg(long, default_value_t = 5)]
        iters: usize,
    },
    /// Execute a single task over a persistent Responses WebSocket connection.
    Run {
        /// Task prompt to execute on the desktop.
        prompt: String,
        #[command(flatten)]
        opts: RunArgs,
    },
    /// Interactive multi-task CLI session keeping one hot WebSocket & prompt cache alive.
    Chat {
        #[command(flatten)]
        opts: RunArgs,
    },
    /// Persistent NDJSON IPC daemon mode driven by the native Moondive.app macOS HUD.
    Agent {
        #[command(flatten)]
        opts: RunArgs,
    },
    /// Local NVIDIA Parakeet TDT 0.6B v3 speech-to-text setup and benchmarking.
    Stt {
        #[command(subcommand)]
        action: SttCommand,
    },
}

#[derive(Subcommand)]
enum SttCommand {
    /// Download and install NVIDIA Parakeet TDT 0.6B v3 (int8 ONNX) into ~/.moondive/models.
    Setup,
    /// Transcribe a 16kHz mono WAV file (or synthesize a test phrase with macOS `say` if omitted).
    Test {
        /// Optional path to a 16kHz mono WAV file.
        wav: Option<PathBuf>,
        /// Sweep ORT thread counts & options to measure optimal latency on this machine.
        #[arg(long)]
        sweep: bool,
    },
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum ServiceTierArg {
    Standard,
    Fast,
    Ultrafast,
    Flex,
}

impl ServiceTierArg {
    fn as_api_str(self) -> Option<&'static str> {
        match self {
            Self::Standard => None,
            Self::Fast => Some("fast"),
            Self::Ultrafast => Some("ultrafast"),
            Self::Flex => Some("flex"),
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Standard => "standard",
            Self::Fast => "fast",
            Self::Ultrafast => "ultrafast",
            Self::Flex => "flex",
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum EffortArg {
    None,
    Low,
    Medium,
    High,
    Xhigh,
    Max,
}

impl EffortArg {
    fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::Xhigh => "xhigh",
            Self::Max => "max",
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum FormatArg {
    Jpeg,
    Png,
}

#[derive(Args, Debug, Clone)]
struct RunArgs {
    /// OpenAI model ID (e.g. gpt-6.1-terra, gpt-6.2-sol, gpt-6.1-sol).
    #[arg(long, default_value = "gpt-6.1-terra")]
    model: String,

    /// Service tier: fast (default for Terra), ultrafast (Sol/Astra), standard, or flex.
    #[arg(long, value_enum, default_value_t = ServiceTierArg::Fast)]
    tier: ServiceTierArg,

    /// Reasoning effort (gpt-6.1-terra supports 'none'; Sol/Astra require at least 'low').
    #[arg(long, value_enum, default_value_t = EffortArg::None)]
    effort: EffortArg,

    /// Max 32x32 visual patch budget per frame (768 = Skydive cruising, 2048 = 1080p 1:1).
    #[arg(long, default_value_t = 768)]
    patches: u32,

    /// Display index to capture (default: display under current mouse cursor).
    #[arg(long)]
    display: Option<usize>,

    /// Image encoding format.
    #[arg(long, value_enum, default_value_t = FormatArg::Jpeg)]
    format: FormatArg,

    /// JPEG quality (1-100).
    #[arg(long, default_value_t = 82)]
    jpeg_quality: u8,

    /// Image detail parameter sent to the Responses API ("original", "high", "low", "auto").
    #[arg(long, default_value = "original")]
    detail: String,

    /// Log mapped actions without injecting real mouse/keyboard input.
    #[arg(long)]
    dry_run: bool,

    /// Ask for confirmation before destructive shortcuts (Cmd+Q/W/Delete/Return).
    #[arg(long, default_value_t = true)]
    confirm_destructive: bool,

    /// Disable pre-warming state with `generate: false` on connect.
    #[arg(long)]
    no_warmup: bool,

    /// Disable physical mouse movement preemption (double-Esc still active).
    #[arg(long)]
    no_mouse_preempt: bool,

    /// Enable opt-in Smart Turn v3.2 semantic hold detection (off by default for lowest latency).
    #[arg(long)]
    smart_turn: bool,

    /// Maximum model turns per task.
    #[arg(long, default_value_t = 30)]
    max_steps: usize,

    /// Duration in ms for model `wait` actions.
    #[arg(long, default_value_t = 200)]
    wait_ms: u64,

    /// Delay in ms after each executed action inside a batch.
    #[arg(long, default_value_t = 20)]
    step_delay_ms: u64,

    /// Max adaptive settling wait in ms after an action batch before capturing the next frame.
    #[arg(long, default_value_t = 140)]
    settle_ms: u64,

    /// Optional directory to save telemetry.jsonl and captured frames.
    #[arg(long)]
    save_trace: Option<PathBuf>,

    /// OpenAI API key (reads OPENAI_API_KEY env var).
    #[arg(long, env = "OPENAI_API_KEY", hide_env_values = true)]
    api_key: Option<String>,

    /// Responses API WebSocket URL.
    #[arg(long, env = "OPENAI_WS_URL", default_value = DEFAULT_WS_URL)]
    ws_url: String,
}

impl RunArgs {
    fn image_format(&self) -> ImageFormat {
        match self.format {
            FormatArg::Jpeg => ImageFormat::Jpeg {
                quality: self.jpeg_quality.clamp(10, 100),
            },
            FormatArg::Png => ImageFormat::Png,
        }
    }
}

fn load_dotenv() {
    let candidates = [
        PathBuf::from(".env"),
        std::env::var_os("HOME")
            .map(|h| PathBuf::from(h).join(".moondive").join(".env"))
            .unwrap_or_default(),
    ];
    for path in candidates {
        let Ok(contents) = std::fs::read_to_string(&path) else {
            continue;
        };
        for line in contents.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let trimmed = trimmed.strip_prefix("export ").unwrap_or(trimmed);
            if let Some((k, v)) = trimmed.split_once('=') {
                let key = k.trim();
                let val = v.trim().trim_matches('"').trim_matches('\'');
                if !key.is_empty() && std::env::var_os(key).is_none() {
                    unsafe {
                        std::env::set_var(key, val);
                    }
                }
            }
        }
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    load_dotenv();
    #[allow(deprecated)]
    let _ = rustls::crypto::ring::default_provider().install_default();
    let cli = Cli::parse();
    match cli.command {
        Commands::Doctor => cmd_doctor(),
        Commands::Inspect { max_nodes } => cmd_inspect(max_nodes),
        Commands::Bench { iters } => cmd_bench(iters),
        Commands::Run { prompt, opts } => cmd_run(prompt, opts).await,
        Commands::Chat { opts } => cmd_chat(opts).await,
        Commands::Agent { opts } => cmd_agent(opts).await,
        Commands::Stt { action } => cmd_stt(action),
    }
}

fn cmd_stt(action: SttCommand) -> Result<()> {
    match action {
        SttCommand::Setup => {
            let target = stt::default_model_dir()?;
            let installed = stt::download_parakeet_model(&target)?;
            println!("Parakeet TDT 0.6B v3 (int8) ready at {}", installed.display());
            let (silero, smart_turn) = turn::download_turn_models()?;
            println!("Silero VAD v4 ready at {}", silero.display());
            println!("Smart Turn v3.2 (int8) ready at {}", smart_turn.display());
            Ok(())
        }
        SttCommand::Test { wav, sweep } => {
            let (mut engine, load_ms) = stt::ParakeetEngine::load_default()?;
            println!(
                "Loaded Parakeet TDT v3 from {} in {:.0}ms",
                engine.model_dir().display(),
                load_ms
            );

            let (wav_path, cleanup) = if let Some(path) = wav {
                (path, false)
            } else {
                let tmp_wav = std::env::temp_dir().join("moondive_stt_test.wav");
                let phrase = "Open Brave, switch to the second tab, and click the search bar.";
                println!("Synthesizing test clip: {phrase:?}");
                synth_16k_wav(phrase, &tmp_wav)?;
                (tmp_wav, true)
            };

            let samples = transcribe_rs::audio::read_wav_samples(&wav_path)
                .map_err(|e| anyhow::anyhow!("read wav: {e}"))?;
            let secs = samples.len() as f64 / 16_000.0;

            let (text, t1) = engine.transcribe_samples_detailed(&samples)?;
            let rtf = if secs > 0.0 { (t1.total_ms / 1000.0) / secs } else { 0.0 };
            println!("  audio      : {:.2}s", secs);
            println!(
                "  inference  : {:.1}ms ({:.1}x realtime, RTF {:.4}) [pre={:.1} enc={:.1} dec={:.1} ({} steps/{} frames)]",
                t1.total_ms,
                if rtf > 0.0 { 1.0 / rtf } else { 0.0 },
                rtf,
                t1.preprocess_ms,
                t1.encode_ms,
                t1.decode_ms,
                t1.decode_steps,
                t1.enc_frames,
            );
            println!("  transcript : {text:?}");

            let (text2, t2) = engine.transcribe_samples_detailed(&samples)?;
            let rtf2 = if secs > 0.0 { (t2.total_ms / 1000.0) / secs } else { 0.0 };
            println!(
                "  warm run   : {:.1}ms ({:.1}x realtime) [pre={:.1} enc={:.1} dec={:.1} ({} steps/{} frames)] -> {text2:?}",
                t2.total_ms,
                if rtf2 > 0.0 { 1.0 / rtf2 } else { 0.0 },
                t2.preprocess_ms,
                t2.encode_ms,
                t2.decode_ms,
                t2.decode_steps,
                t2.enc_frames,
            );

            if sweep {
                println!("\nSweeping Parakeet ORT session configs (median of 3 warm runs):");
                let model_dir = stt::default_model_dir()?;
                let configs = [
                    ("CPU enc=3 dec=1 tdt=T", 3, 1, false, true, 1280),
                    ("CPU enc=4 dec=1 tdt=T", 4, 1, false, true, 1280),
                    ("CPU enc=4 dec=2 tdt=T", 4, 2, false, true, 1280),
                    ("CPU enc=4 dec=2 tdt=F", 4, 2, false, false, 1280),
                    ("CPU enc=5 dec=2 tdt=T", 5, 2, false, true, 1280),
                ];
                for (label, enc_t, dec_t, par, tdt, lead) in configs {
                    let cfg = stt::ParakeetSessionConfig {
                        encoder_threads: enc_t,
                        decoder_threads: dec_t,
                        preprocessor_threads: 1,
                        parallel_execution: par,
                        use_tdt_durations: tdt,
                        leading_silence_samples: lead,
                    };
                    let (mut eng, lms) = stt::ParakeetEngine::load_with_config(&model_dir, cfg)?;
                    let _ = eng.transcribe_samples_detailed(&samples)?;
                    let mut runs = Vec::new();
                    let mut last_txt = String::new();
                    for _ in 0..3 {
                        let (tx, tm) = eng.transcribe_samples_detailed(&samples)?;
                        last_txt = tx;
                        runs.push(tm);
                    }
                    runs.sort_by(|a, b| a.total_ms.total_cmp(&b.total_ms));
                    let m = runs[1];
                    println!(
                        "  {label} | load={lms:>4.0}ms | total={:>5.1}ms (pre={:>4.1} enc={:>5.1} dec={:>4.1} steps={:>2}/{:>2}) | ok={}",
                        m.total_ms,
                        m.preprocess_ms,
                        m.encode_ms,
                        m.decode_ms,
                        m.decode_steps,
                        m.enc_frames,
                        last_txt == text,
                    );
                }

                if turn::are_turn_models_installed() {
                    println!("\nSweeping SmartTurn v3.2 threads & parallel vs sequential with Parakeet:");
                    let st_path = turn::smart_turn_model_path()?;
                    for threads in [1_usize, 2, 4] {
                        let (mut st, _) = turn::SmartTurnV3::load_with_threads(&st_path, threads)?;
                        let _ = st.predict_probability(&samples)?;
                        let mut times = Vec::new();
                        for _ in 0..3 {
                            let (_, ms) = st.predict_probability(&samples)?;
                            times.push(ms);
                        }
                        times.sort_by(|a, b| a.total_cmp(b));
                        println!("  SmartTurn threads={threads} -> median {:.1}ms", times[1]);
                    }
                    let (mut st, _) = turn::SmartTurnV3::load_with_threads(&st_path, 2)?;
                    let _ = st.predict_probability(&samples)?;
                    let t_seq = Instant::now();
                    let (p_seq, st_seq_ms) = st.predict_probability(&samples)?;
                    let (_, pk_seq) = engine.transcribe_samples_detailed(&samples)?;
                    let seq_total = t_seq.elapsed().as_secs_f64() * 1000.0;

                    let t_par = Instant::now();
                    let (st_res, pk_res) = std::thread::scope(|s| {
                        let h = s.spawn(|| st.predict_probability(&samples));
                        let pk = engine.transcribe_samples_detailed(&samples);
                        (h.join().unwrap(), pk)
                    });
                    let par_total = t_par.elapsed().as_secs_f64() * 1000.0;
                    let (p_par, st_par_ms) = st_res?;
                    let (_, pk_par) = pk_res?;
                    println!(
                        "  Sequential : total={seq_total:.1}ms (st={st_seq_ms:.1}ms p={p_seq:.3} + pk={:.1}ms)",
                        pk_seq.total_ms
                    );
                    println!(
                        "  Parallel   : total={par_total:.1}ms (st={st_par_ms:.1}ms p={p_par:.3} || pk={:.1}ms)",
                        pk_par.total_ms
                    );
                }
            }

            if turn::are_turn_models_installed() {
                let (mut st, st_load_ms) =
                    turn::SmartTurnV3::load(&turn::smart_turn_model_path()?)?;
                println!("\nLoaded Smart Turn v3.2 (int8) in {:.0}ms", st_load_ms);
                let (p_done, ms_done) = st.predict_probability(&samples)?;
                println!(
                    "  complete clip   : prob={p_done:.3} ({ms_done:.1}ms) -> {}",
                    if p_done >= turn::SMART_TURN_COMPLETE_THRESHOLD {
                        "COMPLETE"
                    } else {
                        "HOLD"
                    }
                );

                let tmp_inc = std::env::temp_dir().join("moondive_stt_incomplete.wav");
                let partial = "Uh, can you open up the, um";
                if synth_16k_wav(partial, &tmp_inc).is_ok() {
                    if let Ok(inc_samples) = transcribe_rs::audio::read_wav_samples(&tmp_inc) {
                        let (p_inc, ms_inc) = st.predict_probability(&inc_samples)?;
                        println!(
                            "  incomplete clip : prob={p_inc:.3} ({ms_inc:.1}ms) -> {} ({partial:?})",
                            if p_inc >= turn::SMART_TURN_COMPLETE_THRESHOLD {
                                "COMPLETE"
                            } else {
                                "HOLD/WAIT"
                            }
                        );
                    }
                    let _ = std::fs::remove_file(&tmp_inc);
                }

                // Real-time streaming simulation measuring exact end-of-speech -> transcript ready latency
                let tmp_cmd = std::env::temp_dir().join("moondive_stt_stream.wav");
                let cmd_phrase = "Open Brave and click the search bar.";
                if synth_16k_wav(cmd_phrase, &tmp_cmd).is_ok()
                    && let Ok(cmd_samples) = transcribe_rs::audio::read_wav_samples(&tmp_cmd)
                {
                    // Trim trailing zero/near-zero samples added by macOS `say` so t=0 is exact end of speech
                    let speech_end = cmd_samples
                        .iter()
                        .rposition(|&s| s.abs() > 0.01)
                        .map(|i| i + 1)
                        .unwrap_or(cmd_samples.len());
                    let mut stream_audio = Vec::with_capacity(speech_end + 16_000);
                    stream_audio.extend_from_slice(&cmd_samples[..speech_end]);
                    stream_audio.resize(speech_end + 16_000, 0.0_f32);

                    let (mut pipe, _) = turn::TurnPipeline::load_default(true)?;
                    let (spec_tx, spec_rx) = std::sync::mpsc::channel::<(u64, Vec<f32>)>();
                    let (res_tx, res_rx) = std::sync::mpsc::channel::<(u64, String, f64)>();
                    let stt_handle = std::thread::spawn(move || {
                        while let Ok((g, buf)) = spec_rx.recv() {
                            if let Ok((txt, ms)) = engine.transcribe_samples(&buf) {
                                let _ = res_tx.send((g, txt, ms));
                            }
                        }
                    });

                    let mut end_of_speech_at: Option<Instant> = None;
                    let mut e2e_ms: Option<f64> = None;
                    let mut final_txt = String::new();
                    let mut spec_hit = false;

                    for (idx, chunk) in stream_audio.chunks(turn::FRAME_SAMPLES).enumerate() {
                        let sample_pos = (idx + 1) * turn::FRAME_SAMPLES;
                        if end_of_speech_at.is_none() && sample_pos >= speech_end {
                            end_of_speech_at = Some(Instant::now());
                        }
                        let events = pipe.push_samples(chunk)?;
                        for ev in events {
                            match ev {
                                turn::TurnEvent::SpeculateTranscribe {
                                    generation,
                                    samples: s,
                                } => {
                                    let _ = spec_tx.send((generation, s));
                                }
                                turn::TurnEvent::UtteranceComplete {
                                    speculation_gen, ..
                                } => {
                                    if let Some(expected) = speculation_gen {
                                        while let Ok((g, txt, _)) = res_rx.recv() {
                                            if g == expected {
                                                final_txt = txt;
                                                spec_hit = true;
                                                break;
                                            }
                                        }
                                    }
                                    if let Some(t0) = end_of_speech_at {
                                        e2e_ms = Some(t0.elapsed().as_secs_f64() * 1000.0);
                                    }
                                }
                                _ => {}
                            }
                        }
                        if e2e_ms.is_some() {
                            break;
                        }
                        if end_of_speech_at.is_some() {
                            std::thread::sleep(Duration::from_millis(30));
                        }
                    }
                    drop(spec_tx);
                    let _ = stt_handle.join();
                    let _ = std::fs::remove_file(&tmp_cmd);
                    if let Some(ms) = e2e_ms {
                        println!(
                            "\nStreaming end-of-speech -> transcript ready: {:.1}ms (spec_hit={spec_hit}) -> {:?}",
                            ms, final_txt
                        );
                    }
                }
            }

            if cleanup {
                let _ = std::fs::remove_file(&wav_path);
            }
            Ok(())
        }
    }
}

fn synth_16k_wav(phrase: &str, wav_out: &Path) -> Result<()> {
    let tmp_aiff = wav_out.with_extension("aiff");
    let s1 = std::process::Command::new("say")
        .args(["-o"])
        .arg(&tmp_aiff)
        .arg(phrase)
        .status()
        .context("failed to run macOS `say`")?;
    if !s1.success() {
        bail!("macOS `say` failed");
    }
    let s2 = std::process::Command::new("afconvert")
        .args(["-f", "WAVE", "-d", "LEI16@16000", "-c", "1"])
        .arg(&tmp_aiff)
        .arg(wav_out)
        .status()
        .context("failed to run macOS `afconvert`")?;
    let _ = std::fs::remove_file(&tmp_aiff);
    if !s2.success() {
        bail!("macOS `afconvert` failed");
    }
    Ok(())
}

fn cmd_doctor() -> Result<()> {
    let sr = has_screen_recording_permission();
    let ax = has_accessibility_permission();
    let bounds = main_display_bounds();
    let key_set = std::env::var("OPENAI_API_KEY")
        .map(|v| !v.trim().is_empty())
        .unwrap_or(false);

    println!("moondive doctor");
    println!(
        "  screen recording : {}",
        if sr {
            "OK"
        } else {
            "MISSING (grant in System Settings > Privacy & Security > Screen Recording)"
        }
    );
    println!(
        "  accessibility    : {}",
        if ax {
            "OK"
        } else {
            "MISSING (grant in System Settings > Privacy & Security > Accessibility)"
        }
    );
    println!(
        "  main display     : {:.0}x{:.0} logical pts (origin {:.0},{:.0})",
        bounds.width, bounds.height, bounds.origin_x, bounds.origin_y
    );
    println!(
        "  OPENAI_API_KEY   : {}",
        if key_set { "set" } else { "UNSET" }
    );
    let parakeet_status = stt::default_model_dir()
        .ok()
        .and_then(|d| stt::resolve_installed_model_dir(&d))
        .map(|p| format!("READY ({})", p.display()))
        .unwrap_or_else(|| "not installed (run `moondive stt setup`)".into());
    println!("  Parakeet TDT v3  : {parakeet_status}");
    println!(
        "  Silero+SmartTurn : {}",
        if turn::are_turn_models_installed() {
            "READY (silero_vad_v4 + smart-turn-v3.2-int8)"
        } else {
            "not installed (run `moondive stt setup`)"
        }
    );

    if sr {
        match ScreenCapturer::primary() {
            Ok(mut c) => {
                println!("  capture backend  : {}", c.backend_name());
                match c.capture(768, ImageFormat::Jpeg { quality: 82 }) {
                    Ok(frame) => {
                        println!(
                            "  test capture     : {}x{} -> {}x{} ({} patches, {:.1} KB, seq={}) in {:.1}ms (cap={:.2} scl={:.2} enc={:.2})",
                            frame.src_w,
                            frame.src_h,
                            frame.img_w,
                            frame.img_h,
                            frame.patches,
                            frame.raw_bytes.len() as f64 / 1024.0,
                            frame.frame_seq,
                            frame.capture_ms + frame.scale_ms + frame.encode_ms,
                            frame.capture_ms,
                            frame.scale_ms,
                            frame.encode_ms,
                        );
                        if ax {
                            let ui = inspect_focused_ui(frame.mapper, 15);
                            println!(
                                "  focused AX tree  : app={:?} window={:?} ({} elements sampled)",
                                ui.app_name,
                                ui.window_title,
                                ui.nodes.len()
                            );
                        }
                    }
                    Err(err) => println!("  test capture     : FAILED ({err:#})"),
                }
            }
            Err(err) => println!("  test capture     : FAILED ({err:#})"),
        }
    }
    Ok(())
}

fn cmd_inspect(max_nodes: usize) -> Result<()> {
    let mut c = ScreenCapturer::primary()?;
    let frame = c.capture(768, ImageFormat::Jpeg { quality: 82 })?;
    let snapshot = inspect_focused_ui(frame.mapper, max_nodes);
    println!("{}", snapshot.format_compact());
    Ok(())
}

fn cmd_bench(iters: usize) -> Result<()> {
    let mut capturer = ScreenCapturer::primary()?;
    let configs = [
        ("512p  JPEG q80", 512, ImageFormat::Jpeg { quality: 80 }),
        ("768p  JPEG q82", 768, ImageFormat::Jpeg { quality: 82 }),
        ("1024p JPEG q82", 1024, ImageFormat::Jpeg { quality: 82 }),
        ("2048p JPEG q82", 2048, ImageFormat::Jpeg { quality: 82 }),
        ("768p  PNG fast", 768, ImageFormat::Png),
        ("2048p PNG fast", 2048, ImageFormat::Png),
    ];

    println!(
        "Benchmarking {} iterations per config via {}:",
        iters,
        capturer.backend_name()
    );
    for (label, budget, fmt) in configs {
        let mut cap_sum = 0.0;
        let mut scl_sum = 0.0;
        let mut enc_sum = 0.0;
        let mut kb_sum = 0.0;
        let mut last_dims = (0, 0, 0);
        for _ in 0..iters.max(1) {
            let f = capturer.capture(budget, fmt)?;
            cap_sum += f.capture_ms;
            scl_sum += f.scale_ms;
            enc_sum += f.encode_ms;
            kb_sum += f.raw_bytes.len() as f64 / 1024.0;
            last_dims = (f.img_w, f.img_h, f.patches);
        }
        let n = iters.max(1) as f64;
        let total = (cap_sum + scl_sum + enc_sum) / n;
        println!(
            "  {label:<15} | {:>4}x{:<4} ({:>4}p) | {:>6.1} KB | total={:>5.1}ms (cap={:>4.1} scl={:>4.1} enc={:>4.1})",
            last_dims.0,
            last_dims.1,
            last_dims.2,
            kb_sum / n,
            total,
            cap_sum / n,
            scl_sum / n,
            enc_sum / n,
        );
    }
    Ok(())
}

fn build_instructions(img_w: u32, img_h: u32) -> String {
    let mut base = format!(
        "You are Moondive, a fast macOS desktop agent. Pick the highest-reliability, lowest-latency tool for each step:\n\
         1. `browser`: PREFERRED for websites & web apps in Brave/Chrome/Safari (list `tabs`, `navigate` directly to URLs, `snapshot` for DOM refs & full page text, `fill` for React/search inputs with readback, `click` by ref/text, `eval_js`). Never retry broken pixel-clicking on a web input when `browser` can fill or click it directly.\n\
         2. `run_shell`: PREFERRED for querying public APIs (`curl`), searching/reading local files & PDFs (`rg`, `pdftotext`, `python3`), launching apps/URLs (`open`), or clipboard (`pbpaste`/`pbcopy`).\n\
         3. `ax_ui`: PREFERRED for native macOS apps & window switching (`list_windows`, `focus_window`, `snapshot` with refs, `press`, `set_value`).\n\
         4. `computer` + `inspect_crop`: Visual fallback for canvas/custom UIs, dragging, scrolling, or inspecting pixels. Screenshots are {img_w}x{img_h} px; use macOS CMD shortcuts and batch sequential actions when using `computer`.\n\
         5. `save_note`: Persist durable user preferences to ~/.moondive/memory.md.\n\
         Never repeat the exact same failing action more than twice—switch tools or inspect state instead. Stop calling tools and give a concise answer once done."
    );
    let mem = load_memory();
    if !mem.is_empty() {
        base.push_str("\n\nUser preferences & persistent notes (~/.moondive/memory.md):\n");
        base.push_str(&mem);
    }
    base
}

async fn open_session(
    opts: &RunArgs,
    capturer: &mut ScreenCapturer,
    quiet: bool,
) -> Result<(ResponsesWsClient, Option<String>, CapturedFrame)> {
    let api_key = opts
        .api_key
        .clone()
        .filter(|k| !k.trim().is_empty())
        .context("OPENAI_API_KEY is required (set env var, .env, or ~/.moondive/.env)")?;

    if !quiet && !opts.dry_run && !has_accessibility_permission() {
        eprintln!(
            "warning: macOS Accessibility permission not granted — clicks/keys may be ignored (or run with --dry-run)"
        );
    }

    let initial_frame = capturer.capture(opts.patches, opts.image_format())?;
    let config = SessionConfig::with_default_tools(
        opts.ws_url.clone(),
        api_key,
        opts.model.clone(),
        opts.tier.as_api_str().map(str::to_string),
        Some(opts.effort.as_str().to_string()),
        build_instructions(initial_frame.img_w, initial_frame.img_h),
    );

    let t_conn = Instant::now();
    let mut client = ResponsesWsClient::connect(config).await?;
    if !quiet {
        eprintln!(
            "[ws connected] {:.0}ms | model={} tier={} effort={} {}x{} ({}p) via {}",
            t_conn.elapsed().as_secs_f64() * 1000.0,
            opts.model,
            opts.tier.label(),
            opts.effort.as_str(),
            initial_frame.img_w,
            initial_frame.img_h,
            patches_for_size(initial_frame.img_w, initial_frame.img_h),
            capturer.backend_name(),
        );
    }

    let warmup_id = if opts.no_warmup {
        None
    } else {
        match client.warmup(None).await {
            Ok((id, ms)) => {
                if !quiet {
                    eprintln!("[ws warmup generate=false] {:.0}ms (id={id})", ms);
                }
                Some(id)
            }
            Err(err) => {
                if !quiet {
                    eprintln!("[ws warmup skipped] {err:#}");
                }
                None
            }
        }
    };

    Ok((client, warmup_id, initial_frame))
}

async fn cmd_run(prompt: String, opts: RunArgs) -> Result<()> {
    let mut capturer = ScreenCapturer::for_display(opts.display)?;
    let (mut client, mut prev_id, initial_frame) = open_session(&opts, &mut capturer, false).await?;
    let mut telemetry = SessionTelemetry::new(opts.save_trace.clone())?;

    let (steer_tx, mut steer_rx) = mpsc::unbounded_channel::<String>();
    std::thread::spawn(move || {
        let stdin = io::stdin();
        for line in stdin.lock().lines().map_while(Result::ok) {
            if steer_tx.send(line).is_err() {
                break;
            }
        }
    });

    eprintln!(
        "[controls] type a line + Enter to mid-turn steer | press Esc twice (or move mouse) to abort"
    );

    let guard = PreemptionGuard::start(!opts.dry_run && !opts.no_mouse_preempt);
    let mut sink = CliSink {
        steer_rx: Some(&mut steer_rx),
    };
    let _ = execute_task(
        &prompt,
        &opts,
        &mut capturer,
        &mut client,
        &mut prev_id,
        Some(initial_frame),
        &mut telemetry,
        &guard,
        &mut sink,
    )
    .await?;

    telemetry.print_summary(&opts.model, opts.tier.label(), opts.effort.as_str());
    client.close().await;
    Ok(())
}

async fn cmd_chat(opts: RunArgs) -> Result<()> {
    let mut capturer = ScreenCapturer::for_display(opts.display)?;
    let (mut client, mut prev_id, initial_frame) = open_session(&opts, &mut capturer, false).await?;
    let mut initial_opt = Some(initial_frame);
    let mut telemetry = SessionTelemetry::new(opts.save_trace.clone())?;
    let guard = PreemptionGuard::start(!opts.dry_run && !opts.no_mouse_preempt);

    eprintln!("moondive chat ready. Enter a prompt (or 'quit' / Ctrl-D to exit).");
    let stdin = io::stdin();
    let mut line = String::new();
    loop {
        print!("\nmoondive> ");
        io::stdout().flush()?;
        line.clear();
        if stdin.read_line(&mut line)? == 0 {
            break;
        }
        let prompt = line.trim();
        if prompt.is_empty() {
            continue;
        }
        if matches!(prompt, "quit" | "exit" | "/quit" | "/exit") {
            break;
        }
        if client.needs_reconnect() {
            eprintln!("[ws reconnecting before 60-minute limit]");
            client.reconnect().await?;
            prev_id = None;
        }
        guard.reset();
        let mut sink = CliSink { steer_rx: None };
        if let Err(err) = execute_task(
            prompt,
            &opts,
            &mut capturer,
            &mut client,
            &mut prev_id,
            initial_opt.take(),
            &mut telemetry,
            &guard,
            &mut sink,
        )
        .await
        {
            eprintln!("[task error] {err:#}");
        }
    }

    telemetry.print_summary(&opts.model, opts.tier.label(), opts.effort.as_str());
    client.close().await;
    Ok(())
}

#[derive(Debug, Deserialize)]
#[serde(tag = "cmd", rename_all = "snake_case")]
enum AgentCommand {
    Prompt { text: String },
    Steer { text: String },
    AudioChunk { pcm_b64: String },
    AudioFlush,
    TranscribeAudio {
        pcm_b64: String,
        #[serde(default = "default_true")]
        auto_submit: bool,
    },
    Abort,
    Confirm { allow: bool },
    Reset,
    Quit,
}

enum VadJob {
    ChunkPcm16(String),
    ChunkF32(String),
    Flush,
}

enum ParakeetJob {
    Speculate {
        generation: u64,
        samples: Vec<f32>,
    },
    Commit {
        speculation_gen: Option<u64>,
        samples: Vec<f32>,
        auto_submit: bool,
        turn_prob: Option<f32>,
        turn_ms: Option<f64>,
    },
    TranscribeFull {
        pcm_b64: String,
        auto_submit: bool,
    },
}

fn default_true() -> bool {
    true
}

fn is_ignorable_filler(text: &str, is_busy: bool) -> bool {
    let cleaned: String = text
        .chars()
        .map(|c| {
            if c.is_alphanumeric() || c.is_whitespace() {
                c.to_ascii_lowercase()
            } else {
                ' '
            }
        })
        .collect();
    let words: Vec<&str> = cleaned.split_whitespace().collect();
    if words.is_empty() {
        return true;
    }
    const ALWAYS_FILLERS: &[&str] = &[
        "uh", "um", "umm", "uhh", "hm", "hmm", "hmmm", "mm", "mmm", "mhm", "ah", "ahh", "er",
        "erm", "oh", "huh",
    ];
    if words.iter().all(|w| ALWAYS_FILLERS.contains(w)) {
        return true;
    }
    if is_busy && words.len() == 1 {
        const BUSY_BACKCHANNELS: &[&str] = &["yeah", "yep", "yup", "ok", "okay", "right", "cool", "nice", "well", "so"];
        if BUSY_BACKCHANNELS.contains(&words[0]) {
            return true;
        }
    }
    false
}

fn handle_turn_events(
    events_res: Result<Vec<turn::TurnEvent>>,
    pk_tx: &std::sync::mpsc::Sender<ParakeetJob>,
) {
    match events_res {
        Ok(events) => {
            for ev in events {
                match ev {
                    turn::TurnEvent::SpeechStarted => {
                        emit_ipc(serde_json::json!({
                            "ev": "vad",
                            "state": "speaking",
                        }));
                    }
                    turn::TurnEvent::SpeculateTranscribe {
                        generation,
                        samples,
                    } => {
                        let _ = pk_tx.send(ParakeetJob::Speculate {
                            generation,
                            samples,
                        });
                    }
                    turn::TurnEvent::WaitingForContinuation { turn_prob, turn_ms } => {
                        emit_ipc(serde_json::json!({
                            "ev": "vad",
                            "state": "waiting",
                            "turn_prob": (turn_prob * 1000.0).round() / 1000.0,
                            "turn_ms": turn_ms.round(),
                        }));
                    }
                    turn::TurnEvent::UtteranceDiscarded {
                        turn_prob,
                        audio_s,
                        reason,
                    } => {
                        emit_ipc(serde_json::json!({
                            "ev": "vad",
                            "state": "discarded",
                            "turn_prob": (turn_prob * 1000.0).round() / 1000.0,
                            "audio_s": (audio_s * 100.0).round() / 100.0,
                            "reason": reason,
                        }));
                    }
                    turn::TurnEvent::UtteranceComplete {
                        speculation_gen,
                        samples,
                        turn_prob,
                        turn_ms,
                        reason,
                    } => {
                        emit_ipc(serde_json::json!({
                            "ev": "vad",
                            "state": "transcribing",
                            "turn_prob": (turn_prob * 1000.0).round() / 1000.0,
                            "turn_ms": turn_ms.round(),
                            "reason": reason,
                        }));
                        let _ = pk_tx.send(ParakeetJob::Commit {
                            speculation_gen,
                            samples,
                            auto_submit: true,
                            turn_prob: Some(turn_prob),
                            turn_ms: Some(turn_ms),
                        });
                    }
                }
            }
        }
        Err(err) => {
            eprintln!("[turn] pipeline error: {err:#}");
        }
    }
}

fn emit_ipc(val: Value) {
    let mut out = io::stdout().lock();
    let _ = writeln!(out, "{val}");
    let _ = out.flush();
}

async fn cmd_agent(opts: RunArgs) -> Result<()> {
    let mut capturer = ScreenCapturer::for_display(opts.display)?;
    let (mut client, mut prev_id, initial_frame) = open_session(&opts, &mut capturer, true).await?;
    let mut initial_opt = Some(initial_frame.clone());
    let mut telemetry = SessionTelemetry::new(opts.save_trace.clone())?;
    let guard = PreemptionGuard::start(!opts.dry_run && !opts.no_mouse_preempt);

    let (prompt_tx, mut prompt_rx) = mpsc::unbounded_channel::<AgentCommand>();
    let (steer_tx, mut steer_rx) = mpsc::unbounded_channel::<String>();
    let (confirm_tx, mut confirm_rx) = mpsc::unbounded_channel::<bool>();
    let (vad_tx, vad_rx) = std::sync::mpsc::channel::<VadJob>();
    let (pk_tx, pk_rx) = std::sync::mpsc::channel::<ParakeetJob>();

    let busy = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let busy_bg = busy.clone();
    let guard_bg = guard.clone();

    let parakeet_installed = stt::default_model_dir()
        .ok()
        .and_then(|d| stt::resolve_installed_model_dir(&d))
        .is_some();
    let silero_installed = turn::is_silero_installed();
    let use_smart_turn = opts.smart_turn && turn::are_turn_models_installed();

    // Dedicated Parakeet STT worker thread (runs speculatively in parallel with VAD + Smart Turn)
    let busy_stt = busy.clone();
    let prompt_tx_stt = prompt_tx.clone();
    let steer_tx_stt = steer_tx.clone();
    std::thread::spawn(move || {
        let mut engine: Option<stt::ParakeetEngine> = if parakeet_installed {
            match stt::ParakeetEngine::load_default() {
                Ok((mut eng, ms)) => {
                    eng.warmup();
                    eprintln!("[stt] Parakeet TDT v3 loaded & warmed in {ms:.0}ms");
                    Some(eng)
                }
                Err(err) => {
                    emit_ipc(serde_json::json!({
                        "ev": "error",
                        "message": format!("Parakeet load failed: {err:#}")
                    }));
                    None
                }
            }
        } else {
            None
        };

        if engine.is_some() {
            emit_ipc(serde_json::json!({
                "ev": "stt_ready",
                "engine": "parakeet-tdt-v3-int8",
                "silero_vad": silero_installed,
                "smart_turn": use_smart_turn,
            }));
        }

        let emit_and_route = |text: String,
                              ms: f64,
                              secs: f64,
                              auto_submit: bool,
                              turn_prob: Option<f32>,
                              turn_ms: Option<f64>,
                              spec_hit: bool| {
            eprintln!(
                "[stt] parakeet {:.2}s in {:.0}ms (spec_hit={spec_hit}, turn_p={:?}) -> {:?}",
                secs, ms, turn_prob, text
            );
            emit_ipc(serde_json::json!({
                "ev": "transcript",
                "engine": "parakeet-tdt-v3",
                "text": text,
                "ms": ms.round(),
                "audio_s": (secs * 100.0).round() / 100.0,
                "turn_prob": turn_prob.map(|p| (p * 1000.0).round() / 1000.0),
                "turn_ms": turn_ms.map(|m| m.round()),
                "spec_hit": spec_hit,
            }));
            if auto_submit && !text.is_empty() {
                let is_busy = busy_stt.load(std::sync::atomic::Ordering::Acquire);
                if is_ignorable_filler(&text, is_busy) {
                    eprintln!("[stt] ignored filler transcript (busy={is_busy}): {text:?}");
                } else if is_busy {
                    eprintln!("[stt] agent busy -> routing transcript to steer_tx");
                    let _ = steer_tx_stt.send(text);
                } else {
                    eprintln!("[stt] agent idle -> routing transcript to prompt_tx");
                    let _ = prompt_tx_stt.send(AgentCommand::Prompt { text });
                }
            }
        };

        // Cached speculative result: (generation, text, infer_ms, audio_secs)
        let mut cached_spec: Option<(u64, String, f64, f64)> = None;

        while let Ok(job) = pk_rx.recv() {
            match job {
                ParakeetJob::Speculate {
                    generation,
                    samples,
                } => {
                    let Some(eng) = engine.as_mut() else {
                        continue;
                    };
                    let secs = samples.len() as f64 / 16_000.0;
                    if let Ok((text, ms)) = eng.transcribe_samples(&samples) {
                        cached_spec = Some((generation, text, ms, secs));
                    }
                }
                ParakeetJob::Commit {
                    speculation_gen,
                    samples,
                    auto_submit,
                    turn_prob,
                    turn_ms,
                } => {
                    if let Some(expected_gen) = speculation_gen
                        && let Some((cached_gen, text, ms, secs)) = cached_spec.take()
                        && cached_gen == expected_gen
                    {
                        emit_and_route(text, ms, secs, auto_submit, turn_prob, turn_ms, true);
                        continue;
                    }
                    cached_spec = None;
                    let Some(eng) = engine.as_mut() else {
                        continue;
                    };
                    let secs = samples.len() as f64 / 16_000.0;
                    match eng.transcribe_samples(&samples) {
                        Ok((text, ms)) => {
                            emit_and_route(text, ms, secs, auto_submit, turn_prob, turn_ms, false);
                        }
                        Err(err) => {
                            emit_ipc(serde_json::json!({
                                "ev": "error",
                                "message": format!("Parakeet transcription failed: {err:#}")
                            }));
                        }
                    }
                }
                ParakeetJob::TranscribeFull {
                    pcm_b64,
                    auto_submit,
                } => {
                    let Some(eng) = engine.as_mut() else {
                        emit_ipc(serde_json::json!({
                            "ev": "error",
                            "message": "Parakeet TDT v3 not installed (run `moondive stt setup`)"
                        }));
                        continue;
                    };
                    match stt::decode_pcm_f32_b64(&pcm_b64) {
                        Ok(samples) => {
                            let secs = samples.len() as f64 / 16_000.0;
                            match eng.transcribe_samples(&samples) {
                                Ok((text, ms)) => {
                                    emit_and_route(text, ms, secs, auto_submit, None, None, false);
                                }
                                Err(err) => {
                                    emit_ipc(serde_json::json!({
                                        "ev": "error",
                                        "message": format!("Parakeet transcription failed: {err:#}")
                                    }));
                                }
                            }
                        }
                        Err(err) => {
                            emit_ipc(serde_json::json!({
                                "ev": "error",
                                "message": format!("Invalid PCM payload: {err:#}")
                            }));
                        }
                    }
                }
            }
        }
    });

    // Dedicated Silero VAD + Smart Turn thread (never blocks on Parakeet STT)
    let pk_tx_vad = pk_tx.clone();
    std::thread::spawn(move || {
        let mut turn_pipe: Option<turn::TurnPipeline> = if silero_installed {
            match turn::TurnPipeline::load_default(use_smart_turn) {
                Ok((pipe, ms)) => {
                    eprintln!(
                        "[turn] Silero VAD v4 (smart_turn={}) loaded in {ms:.0}ms",
                        pipe.smart_turn_enabled()
                    );
                    Some(pipe)
                }
                Err(err) => {
                    eprintln!("[turn] failed to load turn models: {err:#}");
                    None
                }
            }
        } else {
            None
        };

        let mut decode_buf: Vec<f32> = Vec::with_capacity(2048);

        while let Ok(job) = vad_rx.recv() {
            let Some(pipe) = turn_pipe.as_mut() else {
                continue;
            };
            match job {
                VadJob::ChunkPcm16(b64) => {
                    if stt::decode_pcm_i16_b64_into(&b64, &mut decode_buf).is_err() {
                        continue;
                    }
                    handle_turn_events(pipe.push_samples(&decode_buf), &pk_tx_vad);
                }
                VadJob::ChunkF32(pcm_b64) => {
                    let Ok(samples) = stt::decode_pcm_f32_b64(&pcm_b64) else {
                        continue;
                    };
                    handle_turn_events(pipe.push_samples(&samples), &pk_tx_vad);
                }
                VadJob::Flush => {
                    if let Some(ev) = pipe.flush() {
                        handle_turn_events(Ok(vec![ev]), &pk_tx_vad);
                    }
                }
            }
        }
    });

    std::thread::spawn(move || {
        let stdin = io::stdin();
        for line in stdin.lock().lines().map_while(Result::ok) {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            // Zero-JSON fast path for high-frequency streaming PCM16 audio frames
            if let Some(b64) = trimmed.strip_prefix("@A:") {
                let _ = vad_tx.send(VadJob::ChunkPcm16(b64.to_string()));
                continue;
            }
            let Ok(cmd) = serde_json::from_str::<AgentCommand>(trimmed) else {
                emit_ipc(serde_json::json!({
                    "ev": "error",
                    "message": format!("invalid IPC command: {trimmed}")
                }));
                continue;
            };
            match cmd {
                AgentCommand::Abort => {
                    guard_bg.trigger_abort("stopped from HUD");
                }
                AgentCommand::Confirm { allow } => {
                    let _ = confirm_tx.send(allow);
                }
                AgentCommand::AudioChunk { pcm_b64 } => {
                    let _ = vad_tx.send(VadJob::ChunkF32(pcm_b64));
                }
                AgentCommand::AudioFlush => {
                    let _ = vad_tx.send(VadJob::Flush);
                }
                AgentCommand::TranscribeAudio {
                    pcm_b64,
                    auto_submit,
                } => {
                    let _ = pk_tx.send(ParakeetJob::TranscribeFull {
                        pcm_b64,
                        auto_submit,
                    });
                }
                AgentCommand::Steer { text } => {
                    if busy_bg.load(std::sync::atomic::Ordering::Acquire) {
                        let _ = steer_tx.send(text);
                    } else {
                        let _ = prompt_tx.send(AgentCommand::Prompt { text });
                    }
                }
                AgentCommand::Prompt { text } => {
                    if busy_bg.load(std::sync::atomic::Ordering::Acquire) {
                        let _ = steer_tx.send(text);
                    } else {
                        let _ = prompt_tx.send(AgentCommand::Prompt { text });
                    }
                }
                other => {
                    let _ = prompt_tx.send(other);
                }
            }
        }
        let _ = prompt_tx.send(AgentCommand::Quit);
    });

    emit_ipc(serde_json::json!({
        "ev": "ready",
        "model": opts.model,
        "tier": opts.tier.label(),
        "effort": opts.effort.as_str(),
        "display_w": initial_frame.mapper.display.width,
        "display_h": initial_frame.mapper.display.height,
        "img_w": initial_frame.img_w,
        "img_h": initial_frame.img_h,
        "backend": capturer.backend_name(),
        "stt_parakeet": parakeet_installed,
        "stt_silero_vad": silero_installed,
        "stt_smart_turn": use_smart_turn,
        "perm_screen": macos::has_screen_recording_permission(),
        "perm_ax": macos::has_accessibility_permission(),
    }));

    while let Some(cmd) = prompt_rx.recv().await {
        match cmd {
            AgentCommand::Quit => break,
            AgentCommand::Reset => {
                prev_id = None;
                emit_ipc(serde_json::json!({ "ev": "state", "state": "idle", "note": "context reset" }));
            }
            AgentCommand::Prompt { text } => {
                if client.needs_reconnect() {
                    if let Err(err) = client.reconnect().await {
                        emit_ipc(serde_json::json!({ "ev": "error", "message": format!("{err:#}") }));
                        continue;
                    }
                    prev_id = None;
                }
                while steer_rx.try_recv().is_ok() {}
                while confirm_rx.try_recv().is_ok() {}
                guard.reset();
                busy.store(true, std::sync::atomic::Ordering::Release);
                emit_ipc(serde_json::json!({ "ev": "state", "state": "thinking" }));

                let mut sink = IpcSink {
                    steer_rx: &mut steer_rx,
                    confirm_rx: &mut confirm_rx,
                };
                let mut attempt = 0;
                loop {
                    attempt += 1;
                    eprintln!("[agent] task start attempt={attempt} prev_id={prev_id:?} prompt={text:?}");
                    match execute_task(
                        &text,
                        &opts,
                        &mut capturer,
                        &mut client,
                        &mut prev_id,
                        initial_opt.take(),
                        &mut telemetry,
                        &guard,
                        &mut sink,
                    )
                    .await
                    {
                        Ok(final_text) => {
                            if guard.is_aborted() {
                                let reason = guard
                                    .abort_reason()
                                    .unwrap_or_else(|| "interrupted".into());
                                eprintln!("[agent] task aborted: {reason}");
                                emit_ipc(serde_json::json!({
                                    "ev": "aborted",
                                    "reason": reason
                                }));
                            } else {
                                eprintln!("[agent] task done ({} chars)", final_text.len());
                                emit_ipc(serde_json::json!({ "ev": "done", "text": final_text }));
                            }
                            break;
                        }
                        Err(err) => {
                            let err_str = format!("{err:#}");
                            eprintln!("[agent] task error attempt={attempt}: {err_str}");
                            let is_ws_desync = err_str.contains("previous_response_not_found")
                                || err_str.contains("WebSocket")
                                || err_str.contains("response failed");
                            if is_ws_desync {
                                eprintln!("[agent] recovering WebSocket session (clearing prev_id & reconnecting)");
                                prev_id = None;
                                if let Err(re_err) = client.reconnect().await {
                                    eprintln!("[agent] reconnect failed: {re_err:#}");
                                    emit_ipc(serde_json::json!({ "ev": "error", "message": err_str }));
                                    break;
                                }
                                if let Ok((warm_id, warm_ms)) = client.warmup(None).await {
                                    prev_id = Some(warm_id);
                                    eprintln!("[agent] re-warmed session prev_id={prev_id:?} in {warm_ms:.0}ms");
                                }
                                if attempt == 1 && !guard.is_aborted() {
                                    eprintln!("[agent] auto-retrying prompt after WS recovery");
                                    emit_ipc(serde_json::json!({
                                        "ev": "state",
                                        "state": "thinking",
                                        "note": "Reconnected session — retrying…"
                                    }));
                                    continue;
                                }
                            }
                            emit_ipc(serde_json::json!({ "ev": "error", "message": err_str }));
                            break;
                        }
                    }
                }
                busy.store(false, std::sync::atomic::Ordering::Release);
                emit_ipc(serde_json::json!({ "ev": "state", "state": "idle" }));
            }
            _ => {}
        }
    }

    client.close().await;
    Ok(())
}

trait UiSink {
    fn steer_rx(&mut self) -> Option<&mut mpsc::UnboundedReceiver<String>>;
    fn on_state(&mut self, _state: &str) {}
    fn handles_deltas(&self) -> bool {
        false
    }
    fn on_action(&mut self, action: &ComputerAction, desc: &str, mapper: crate::capture::CoordMapper);
    fn on_tool_log(&mut self, msg: &str);
    fn on_metrics(&mut self, metric: &StepMetrics);
    async fn confirm(&mut self, reason: &str) -> Result<bool>;
}

struct CliSink<'a> {
    steer_rx: Option<&'a mut mpsc::UnboundedReceiver<String>>,
}

impl UiSink for CliSink<'_> {
    fn steer_rx(&mut self) -> Option<&mut mpsc::UnboundedReceiver<String>> {
        self.steer_rx.as_deref_mut()
    }

    fn on_action(
        &mut self,
        _action: &ComputerAction,
        desc: &str,
        _mapper: crate::capture::CoordMapper,
    ) {
        eprintln!("  -> {desc}");
    }

    fn on_tool_log(&mut self, msg: &str) {
        eprintln!("  -> {msg}");
    }

    fn on_metrics(&mut self, metric: &StepMetrics) {
        eprintln!("{}", metric.format_line());
    }

    async fn confirm(&mut self, reason: &str) -> Result<bool> {
        eprint!("\n[confirm] {reason} [y/N] ");
        io::stderr().flush()?;
        let ans = if let Some(rx) = self.steer_rx.as_deref_mut() {
            rx.recv().await.unwrap_or_default()
        } else {
            let mut buf = String::new();
            io::stdin().read_line(&mut buf)?;
            buf
        };
        Ok(matches!(ans.trim().to_lowercase().as_str(), "y" | "yes"))
    }
}

struct IpcSink<'a> {
    steer_rx: &'a mut mpsc::UnboundedReceiver<String>,
    confirm_rx: &'a mut mpsc::UnboundedReceiver<bool>,
}

impl UiSink for IpcSink<'_> {
    fn steer_rx(&mut self) -> Option<&mut mpsc::UnboundedReceiver<String>> {
        Some(self.steer_rx)
    }

    fn on_state(&mut self, state: &str) {
        emit_ipc(serde_json::json!({ "ev": "state", "state": state }));
    }

    fn handles_deltas(&self) -> bool {
        true
    }

    fn on_action(
        &mut self,
        action: &ComputerAction,
        desc: &str,
        mapper: crate::capture::CoordMapper,
    ) {
        let (kind, coords) = match action {
            ComputerAction::Click { x, y, .. } => ("click", Some(mapper.to_screen(*x, *y))),
            ComputerAction::DoubleClick { x, y, .. } => {
                ("double_click", Some(mapper.to_screen(*x, *y)))
            }
            ComputerAction::Move { x, y, .. } => ("move", Some(mapper.to_screen(*x, *y))),
            ComputerAction::Scroll { x, y, .. } => ("scroll", Some(mapper.to_screen(*x, *y))),
            ComputerAction::Drag { path, .. } => (
                "drag",
                path.last().map(|p| mapper.to_screen(p.x, p.y)),
            ),
            ComputerAction::Keypress { .. } => ("keypress", None),
            ComputerAction::Type { .. } => ("type", None),
            ComputerAction::Wait {} => ("wait", None),
            ComputerAction::Screenshot {} => ("screenshot", None),
        };
        emit_ipc(serde_json::json!({
            "ev": "action",
            "kind": kind,
            "x": coords.map(|(x, _)| x),
            "y": coords.map(|(_, y)| y),
            "label": desc,
        }));
    }

    fn on_tool_log(&mut self, msg: &str) {
        emit_ipc(serde_json::json!({
            "ev": "action",
            "kind": "tool",
            "label": msg,
        }));
    }

    fn on_metrics(&mut self, metric: &StepMetrics) {
        emit_ipc(serde_json::json!({
            "ev": "metrics",
            "step": metric.step,
            "total_ms": metric.total_ms.round(),
            "model_ms": metric.model_ms.round(),
            "ttft_ms": metric.ttft_ms.round(),
            "patches": metric.patches,
            "cache_pct": metric.cache_hit_pct().round(),
            "input_tokens": metric.input_tokens,
            "rsn_tokens": metric.reasoning_tokens,
        }));
    }

    async fn confirm(&mut self, reason: &str) -> Result<bool> {
        emit_ipc(serde_json::json!({
            "ev": "confirm_request",
            "reason": reason,
        }));
        Ok(self.confirm_rx.recv().await.unwrap_or(false))
    }
}

#[allow(clippy::too_many_arguments)]
async fn execute_task<S: UiSink>(
    prompt: &str,
    opts: &RunArgs,
    capturer: &mut ScreenCapturer,
    client: &mut ResponsesWsClient,
    prev_id: &mut Option<String>,
    pre_captured: Option<CapturedFrame>,
    telemetry: &mut SessionTelemetry,
    guard: &PreemptionGuard,
    sink: &mut S,
) -> Result<String> {
    let exec_opts = ExecOptions {
        dry_run: opts.dry_run,
        wait_ms: opts.wait_ms,
        step_delay_ms: opts.step_delay_ms,
    };

    let mut frame = match pre_captured {
        Some(f) => f,
        None => capturer.capture(opts.patches, opts.image_format())?,
    };
    let mut ax_session = AxSession::new();
    client.set_instructions(build_instructions(frame.img_w, frame.img_h));
    let mut next_input = user_text_message(prompt);
    let mut sent_image_this_turn = false;

    for step_idx in 1..=opts.max_steps {
        if guard.is_aborted() {
            return Ok(String::new());
        }

        sink.on_state("thinking");
        let turn = if sink.handles_deltas() {
            let mut delta_cb = |d: &str| {
                emit_ipc(serde_json::json!({ "ev": "delta", "text": d }));
            };
            client
                .run_turn(prev_id.clone(), next_input, sink.steer_rx(), Some(&mut delta_cb))
                .await?
        } else {
            client
                .run_turn(prev_id.clone(), next_input, sink.steer_rx(), None)
                .await?
        };
        *prev_id = Some(turn.response.id.clone());

        let (cap_ms, scl_ms, enc_ms, bytes_len, patches_sent) = if sent_image_this_turn {
            (
                frame.capture_ms,
                frame.scale_ms,
                frame.encode_ms,
                frame.raw_bytes.len(),
                frame.patches,
            )
        } else {
            (0.0, 0.0, 0.0, 0, 0)
        };

        let computer_calls = turn.response.computer_calls();
        let function_calls = turn.response.function_calls();

        if computer_calls.is_empty() && function_calls.is_empty() {
            let metric = StepMetrics::from_usage(
                step_idx,
                turn.response.id.clone(),
                turn.response.service_tier.clone(),
                cap_ms,
                scl_ms,
                enc_ms,
                bytes_len,
                patches_sent,
                turn.ttft_ms,
                turn.model_ms,
                0.0,
                0,
                turn.response.usage.as_ref(),
            );
            sink.on_metrics(&metric);
            let peak_in = metric.input_tokens;
            telemetry.record(
                metric,
                sent_image_this_turn.then_some((frame.raw_bytes.as_slice(), frame.mime)),
            )?;
            let text = turn.response.output_text();
            if !turn.streamed_text && !sink.handles_deltas() && !text.trim().is_empty() {
                println!("{text}");
            }
            if peak_in >= COMPACT_TOKEN_THRESHOLD {
                maybe_compact_context(client, prev_id, sink).await;
            }
            return Ok(text);
        }

        sink.on_state("acting");
        let t_exec = Instant::now();
        let mut outputs: Vec<Value> = Vec::new();
        let mut total_actions = 0_usize;
        let mut captured_new_image = false;

        for fc in &function_calls {
            let (item, log_line) =
                handle_function_call(fc, capturer, &frame, &mut ax_session, opts, sink).await?;
            sink.on_tool_log(&log_line);
            outputs.push(item);
            total_actions += 1;
        }

        for call in &computer_calls {
            let actions = call.resolved_actions();
            total_actions += actions.len();

            let acked = handle_safety_checks(&call.pending_safety_checks, sink).await?;
            if opts.confirm_destructive && !opts.dry_run {
                confirm_destructive_batch(&actions, sink).await?;
            }

            let prev_hash = frame.frame_hash;
            let mut ran_non_screenshot = false;
            let mut prev_was_wait = false;
            for action in &actions {
                if matches!(action, ComputerAction::Wait {}) {
                    if prev_was_wait {
                        continue;
                    }
                    prev_was_wait = true;
                } else {
                    prev_was_wait = false;
                }
                if !matches!(action, ComputerAction::Screenshot {}) {
                    ran_non_screenshot = true;
                }
                let desc = execute_action(action, &frame.mapper, &exec_opts, guard)?;
                sink.on_action(action, &desc, frame.mapper);
            }
            guard.clear_expected_cursor();
            let finished_at = Instant::now();

            if ran_non_screenshot && !opts.dry_run {
                frame = capturer.capture_settled(
                    opts.patches,
                    opts.image_format(),
                    finished_at,
                    prev_hash,
                    Duration::from_millis(opts.settle_ms),
                )?;
            } else if ran_non_screenshot || sent_image_this_turn {
                frame = capturer.capture(opts.patches, opts.image_format())?;
            }
            captured_new_image = true;
            outputs.push(computer_call_output_item(
                &call.call_id,
                &frame.data_url,
                &opts.detail,
                acked,
            ));
        }

        let exec_ms = t_exec.elapsed().as_secs_f64() * 1000.0;
        let metric = StepMetrics::from_usage(
            step_idx,
            turn.response.id.clone(),
            turn.response.service_tier.clone(),
            cap_ms,
            scl_ms,
            enc_ms,
            bytes_len,
            patches_sent,
            turn.ttft_ms,
            turn.model_ms,
            exec_ms,
            total_actions,
            turn.response.usage.as_ref(),
        );
        sink.on_metrics(&metric);
        let peak_in = metric.input_tokens;
        telemetry.record(
            metric,
            sent_image_this_turn.then_some((frame.raw_bytes.as_slice(), frame.mime)),
        )?;

        sent_image_this_turn = captured_new_image;
        next_input = Value::Array(outputs);

        if peak_in >= COMPACT_TOKEN_THRESHOLD {
            maybe_compact_context(client, prev_id, sink).await;
        }
    }

    bail!("reached max steps ({}) without completion", opts.max_steps)
}

async fn handle_function_call<S: UiSink>(
    fc: &FunctionCall,
    capturer: &mut ScreenCapturer,
    frame: &CapturedFrame,
    ax_session: &mut AxSession,
    opts: &RunArgs,
    sink: &mut S,
) -> Result<(Value, String)> {
    let args: Value =
        serde_json::from_str(&fc.arguments).unwrap_or(Value::Object(Default::default()));
    match fc.name.as_str() {
        "browser" => {
            let action = args
                .get("action")
                .and_then(Value::as_str)
                .unwrap_or("snapshot");
            if opts.dry_run && matches!(action, "navigate" | "select_tab" | "click" | "fill" | "eval_js") {
                let msg = format!("[dry-run] skipped browser({action})");
                return Ok((
                    function_call_output_text_item(&fc.call_id, &msg),
                    msg,
                ));
            }
            let out = match tools::execute_browser_tool(&args) {
                Ok(s) => s,
                Err(err) => format!("browser error: {err:#}"),
            };
            Ok((
                function_call_output_text_item(&fc.call_id, &out),
                format!("browser({action})"),
            ))
        }
        "run_shell" => {
            let command = args
                .get("command")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim();
            let timeout_secs = args
                .get("timeout_secs")
                .and_then(Value::as_u64)
                .unwrap_or(15);
            if command.is_empty() {
                return Ok((
                    function_call_output_text_item(&fc.call_id, "error: empty shell command"),
                    "run_shell(empty)".into(),
                ));
            }
            if opts.dry_run {
                let msg = format!("[dry-run] skipped run_shell({command:?})");
                return Ok((function_call_output_text_item(&fc.call_id, &msg), msg));
            }
            if opts.confirm_destructive
                && let Some(reason) = tools::classify_destructive_shell(command)
            {
                let prompt = format!("{reason}: {command}");
                if !sink.confirm(&prompt).await? {
                    let msg = format!("denied by user ({reason})");
                    return Ok((
                        function_call_output_text_item(&fc.call_id, &msg),
                        format!("run_shell(denied: {command:?})"),
                    ));
                }
            }
            let out = match tools::run_shell_command(command, timeout_secs) {
                Ok(s) => s,
                Err(err) => format!("run_shell error: {err:#}"),
            };
            let short: String = command.chars().take(60).collect();
            Ok((
                function_call_output_text_item(&fc.call_id, &out),
                format!("run_shell({short:?})"),
            ))
        }
        "ax_ui" | "inspect_ui" => {
            let action = args
                .get("action")
                .and_then(Value::as_str)
                .unwrap_or("snapshot");
            match action {
                "list_windows" => {
                    let wins = list_windows();
                    let text = format_windows(&wins);
                    Ok((
                        function_call_output_text_item(&fc.call_id, &text),
                        format!("ax_ui(list_windows -> {})", wins.len()),
                    ))
                }
                "focus_window" => {
                    let target = args
                        .get("target")
                        .and_then(Value::as_str)
                        .unwrap_or("");
                    let out = if opts.dry_run {
                        format!("[dry-run] focus_window({target:?})")
                    } else {
                        match focus_app_or_window(target) {
                            Ok(s) => s,
                            Err(err) => format!("focus_window error: {err:#}"),
                        }
                    };
                    Ok((
                        function_call_output_text_item(&fc.call_id, &out),
                        format!("ax_ui(focus_window {target:?})"),
                    ))
                }
                "press" => {
                    let ref_id = args.get("ref").and_then(Value::as_str).unwrap_or("");
                    let out = if opts.dry_run {
                        format!("[dry-run] ax_ui press({ref_id:?})")
                    } else {
                        match ax_session.press(ref_id) {
                            Ok(s) => s,
                            Err(err) => format!("ax_ui press error: {err:#}"),
                        }
                    };
                    Ok((
                        function_call_output_text_item(&fc.call_id, &out),
                        format!("ax_ui(press {ref_id})"),
                    ))
                }
                "set_value" => {
                    let ref_id = args.get("ref").and_then(Value::as_str).unwrap_or("");
                    let val = args.get("value").and_then(Value::as_str).unwrap_or("");
                    let out = if opts.dry_run {
                        format!("[dry-run] ax_ui set_value({ref_id:?}, {val:?})")
                    } else {
                        match ax_session.set_value(ref_id, val) {
                            Ok(s) => s,
                            Err(err) => format!("ax_ui set_value error: {err:#}"),
                        }
                    };
                    Ok((
                        function_call_output_text_item(&fc.call_id, &out),
                        format!("ax_ui(set_value {ref_id})"),
                    ))
                }
                _ => {
                    let max_nodes = args
                        .get("max_nodes")
                        .and_then(Value::as_u64)
                        .unwrap_or(100) as usize;
                    let snapshot = ax_session.snapshot(frame.mapper, max_nodes);
                    let count = snapshot.nodes.len();
                    let app = snapshot.app_name.clone();
                    let text = snapshot.format_compact();
                    Ok((
                        function_call_output_text_item(&fc.call_id, &text),
                        format!("ax_ui(snapshot {app:?} -> {count} elements)"),
                    ))
                }
            }
        }
        "inspect_crop" => {
            let x = args.get("x").and_then(Value::as_f64).unwrap_or(0.0);
            let y = args.get("y").and_then(Value::as_f64).unwrap_or(0.0);
            let w = args.get("width").and_then(Value::as_f64).unwrap_or(320.0);
            let h = args.get("height").and_then(Value::as_f64).unwrap_or(240.0);
            let crop = capturer.capture_crop(frame.mapper, x, y, w, h)?;
            let caption = format!(
                "1:1 zoomed crop of image rect ({},{},{}x{}) -> {}x{} px",
                crop.src_rect_img.0,
                crop.src_rect_img.1,
                crop.src_rect_img.2,
                crop.src_rect_img.3,
                crop.width,
                crop.height
            );
            Ok((
                function_call_output_image_item(&fc.call_id, &caption, &crop.data_url),
                format!(
                    "inspect_crop({},{},{}x{} -> {}x{})",
                    crop.src_rect_img.0,
                    crop.src_rect_img.1,
                    crop.src_rect_img.2,
                    crop.src_rect_img.3,
                    crop.width,
                    crop.height
                ),
            ))
        }
        "save_note" => {
            let note = args.get("note").and_then(Value::as_str).unwrap_or("").trim();
            if note.is_empty() {
                return Ok((
                    function_call_output_text_item(&fc.call_id, "ignored empty note"),
                    "save_note(empty)".into(),
                ));
            }
            let path = append_note(note)?;
            Ok((
                function_call_output_text_item(
                    &fc.call_id,
                    &format!("Saved note to {}", path.display()),
                ),
                format!("save_note({note:?})"),
            ))
        }
        other => Ok((
            function_call_output_text_item(&fc.call_id, &format!("unknown tool: {other}")),
            format!("unknown_tool({other})"),
        )),
    }
}

async fn maybe_compact_context<S: UiSink>(
    client: &mut ResponsesWsClient,
    prev_id: &mut Option<String>,
    sink: &mut S,
) {
    sink.on_tool_log("compacting context before 272K pricing cliff");
    if let Ok(turn) = client
        .run_turn(
            prev_id.clone(),
            user_text_message(
                "Summarize our task progress, open apps, and key state in 5 concise bullet points so we can continue in a fresh context window.",
            ),
            None,
            None,
        )
        .await
    {
        let summary = turn.response.output_text();
        *prev_id = None;
        if let Ok((warm_id, _)) = client
            .warmup(Some(user_text_message(&format!(
                "Compacted prior session state:\n{summary}"
            ))))
            .await
        {
            *prev_id = Some(warm_id);
        }
    } else {
        *prev_id = None;
    }
}

async fn handle_safety_checks<S: UiSink>(
    checks: &[SafetyCheck],
    sink: &mut S,
) -> Result<Vec<SafetyCheck>> {
    if checks.is_empty() {
        return Ok(Vec::new());
    }
    let summary = checks
        .iter()
        .map(|c| {
            format!(
                "{}: {}",
                c.code.as_deref().unwrap_or("safety_check"),
                c.message.as_deref().unwrap_or("confirm before continuing")
            )
        })
        .collect::<Vec<_>>()
        .join("; ");
    if sink.confirm(&format!("API safety check — {summary}")).await? {
        Ok(checks.to_vec())
    } else {
        bail!("user declined API safety check")
    }
}

async fn confirm_destructive_batch<S: UiSink>(
    actions: &[ComputerAction],
    sink: &mut S,
) -> Result<()> {
    for action in actions {
        if let Some(reason) = is_potentially_destructive(action)
            && !sink.confirm(&format!("Destructive action — {reason}")).await?
        {
            bail!("user declined destructive action: {reason}")
        }
    }
    Ok(())
}
