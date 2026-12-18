use anyhow::{Context, Result, bail};
use ndarray::ArrayView2;
use ort::inputs;
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::TensorRef;
use std::collections::VecDeque;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;
use transcribe_rs::vad::SileroVad;

pub const SILERO_VAD_URL: &str = "https://blob.handy.computer/silero_vad_v4.onnx";
pub const SMART_TURN_V3_URL: &str =
    "https://huggingface.co/soniqo/Smart-Turn-v3.2-ONNX/resolve/main/smart-turn-v3.2-int8.onnx";

pub const FRAME_SAMPLES: usize = 480; // 30ms @ 16kHz
pub const SMART_TURN_WINDOW_SAMPLES: usize = 128_000; // 8.0s @ 16kHz

const PRE_ROLL_SAMPLES: usize = FRAME_SAMPLES * 6; // 180ms pre-speech buffer (+ 80ms STT pad = 260ms)
const MAX_UTTERANCE_SAMPLES: usize = 16_000 * 25; // 25s max utterance
const SPEECH_START_PROB: f32 = 0.48;
const SPEECH_KEEP_PROB: f32 = 0.28;
const SPEECH_START_CONFIRM_FRAMES: usize = 2; // 60ms consecutive speech to avoid transient clicks
const MIN_SPEECH_FRAMES: usize = 7; // 210ms of actual speech required
const SPECULATE_SILENCE_FRAMES: usize = 4; // 120ms silence -> kick off speculative Parakeet STT
const PAUSE_CHECK_FRAMES: usize = 7; // 210ms silence -> endpoint / Smart Turn check (90ms STT head start)
const HOLD_MAX_SILENCE_FRAMES: usize = 28; // 840ms max wait for mid-sentence continuation
const KEEP_TRAILING_SILENCE_FRAMES: usize = 2; // Keep 60ms tail for STT, trim excess silence
pub const SMART_TURN_COMPLETE_THRESHOLD: f32 = 0.45;
const SMART_TURN_DISCARD_THRESHOLD: f32 = 0.30;

pub fn models_root_dir() -> Result<PathBuf> {
    let home = std::env::var_os("HOME").context("HOME environment variable not set")?;
    Ok(PathBuf::from(home).join(".moondive").join("models"))
}

pub fn silero_model_path() -> Result<PathBuf> {
    Ok(models_root_dir()?.join("silero_vad_v4.onnx"))
}

pub fn smart_turn_model_path() -> Result<PathBuf> {
    Ok(models_root_dir()?.join("smart-turn-v3.2-int8.onnx"))
}

pub fn is_silero_installed() -> bool {
    silero_model_path().is_ok_and(|p| p.is_file())
}

pub fn are_turn_models_installed() -> bool {
    is_silero_installed() && smart_turn_model_path().is_ok_and(|p| p.is_file())
}

fn download_file(url: &str, dest: &Path, label: &str) -> Result<()> {
    if dest.is_file() {
        return Ok(());
    }
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent)
            .with_context(|| format!("failed to create {}", parent.display()))?;
    }
    let tmp = dest.with_extension("onnx.part");
    eprintln!("Downloading {label} from\n  {url}");
    let status = Command::new("curl")
        .args(["-fSL", "--progress-bar", "-o"])
        .arg(&tmp)
        .arg(url)
        .status()
        .context("failed to execute curl")?;
    if !status.success() {
        let _ = fs::remove_file(&tmp);
        bail!("curl download of {label} failed with status {status}");
    }
    fs::rename(&tmp, dest)
        .with_context(|| format!("failed to move {} to {}", tmp.display(), dest.display()))?;
    Ok(())
}

pub fn download_turn_models() -> Result<(PathBuf, PathBuf)> {
    let silero = silero_model_path()?;
    let smart_turn = smart_turn_model_path()?;
    download_file(SILERO_VAD_URL, &silero, "Silero VAD v4 (1.8 MB ONNX)")?;
    download_file(
        SMART_TURN_V3_URL,
        &smart_turn,
        "Pipecat Smart Turn v3.2 int8 (11.1 MB ONNX)",
    )?;
    Ok((silero, smart_turn))
}

pub struct SmartTurnV3 {
    session: Session,
    window: Vec<f32>,
}

impl SmartTurnV3 {
    pub fn load(path: &Path) -> Result<(Self, f64)> {
        Self::load_with_threads(path, 2)
    }

    pub fn load_with_threads(path: &Path, intra_threads: usize) -> Result<(Self, f64)> {
        if !path.is_file() {
            bail!(
                "Smart Turn v3.2 model not found at {} (run `moondive stt setup`)",
                path.display()
            );
        }
        let t0 = Instant::now();
        let session = Session::builder()
            .map_err(|e| anyhow::anyhow!("ort session builder: {e}"))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| anyhow::anyhow!("ort opt level: {e}"))?
            .with_intra_threads(intra_threads.max(1))
            .map_err(|e| anyhow::anyhow!("ort intra threads: {e}"))?
            .with_inter_threads(1)
            .map_err(|e| anyhow::anyhow!("ort inter threads: {e}"))?
            .with_parallel_execution(false)
            .map_err(|e| anyhow::anyhow!("ort parallel execution: {e}"))?
            .commit_from_file(path)
            .map_err(|e| anyhow::anyhow!("failed to load Smart Turn ONNX {}: {e}", path.display()))?;
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok((
            Self {
                session,
                window: vec![0.0_f32; SMART_TURN_WINDOW_SAMPLES],
            },
            ms,
        ))
    }

    pub fn predict_probability(&mut self, samples_16k: &[f32]) -> Result<(f32, f64)> {
        prepare_smart_turn_window(samples_16k, &mut self.window);
        let t0 = Instant::now();
        let view = ArrayView2::from_shape((1, SMART_TURN_WINDOW_SAMPLES), &self.window)
            .context("failed to build Smart Turn input view")?;
        let tensor = TensorRef::from_array_view(view.into_dyn())
            .map_err(|e| anyhow::anyhow!("Smart Turn tensor ref: {e}"))?;
        let outputs = self
            .session
            .run(inputs!["audio" => tensor])
            .map_err(|e| anyhow::anyhow!("Smart Turn inference failed: {e}"))?;
        let prob = outputs
            .get("probability")
            .context("Smart Turn missing 'probability' output")?
            .try_extract_array::<f32>()
            .map_err(|e| anyhow::anyhow!("Smart Turn extract probability: {e}"))?
            .iter()
            .next()
            .copied()
            .context("Smart Turn returned empty probability tensor")?;
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok((prob, ms))
    }
}

/// Fills a fixed 8s (128,000-sample) window with leading zeros and the most recent audio last.
pub fn prepare_smart_turn_window(samples_16k: &[f32], out: &mut [f32]) {
    let n = out.len();
    if samples_16k.len() >= n {
        let start = samples_16k.len() - n;
        out.copy_from_slice(&samples_16k[start..]);
    } else {
        let pad = n - samples_16k.len();
        out[..pad].fill(0.0);
        out[pad..].copy_from_slice(samples_16k);
    }
}

#[derive(Debug)]
pub enum TurnEvent {
    SpeechStarted,
    /// Fired early in a pause (120ms silence) so Parakeet can transcribe speculatively
    /// while VAD + Smart Turn finish confirming the endpoint in parallel.
    SpeculateTranscribe {
        generation: u64,
        samples: Vec<f32>,
    },
    WaitingForContinuation {
        turn_prob: f32,
        turn_ms: f64,
    },
    UtteranceComplete {
        /// Matches `SpeculateTranscribe.generation` if a speculative transcription was
        /// already kicked off for this exact pause; `None` if no speculation ran (e.g. manual flush).
        speculation_gen: Option<u64>,
        samples: Vec<f32>,
        turn_prob: f32,
        turn_ms: f64,
        reason: &'static str,
    },
    UtteranceDiscarded {
        turn_prob: f32,
        audio_s: f64,
        reason: &'static str,
    },
}

pub struct TurnPipeline {
    vad: SileroVad,
    smart_turn: Option<SmartTurnV3>,
    pending_pcm: Vec<f32>,
    pre_roll: VecDeque<f32>,
    utterance: Vec<f32>,
    in_speech: bool,
    confirm_speech_frames: usize,
    speech_frames: usize,
    silence_frames: usize,
    speculated_this_pause: bool,
    checked_this_pause: bool,
    speculation_gen: u64,
    last_turn_prob: f32,
    last_turn_ms: f64,
}

impl TurnPipeline {
    pub fn load_default(use_smart_turn: bool) -> Result<(Self, f64)> {
        let silero_path = silero_model_path()?;
        let t0 = Instant::now();
        let vad = SileroVad::new(&silero_path, SPEECH_START_PROB)
            .map_err(|e| anyhow::anyhow!("failed to load Silero VAD {}: {e}", silero_path.display()))?;
        let smart_turn = if use_smart_turn {
            let smart_turn_path = smart_turn_model_path()?;
            if smart_turn_path.is_file() {
                let (st, _) = SmartTurnV3::load_with_threads(&smart_turn_path, 2)?;
                Some(st)
            } else {
                None
            }
        } else {
            None
        };
        let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok((
            Self {
                vad,
                smart_turn,
                pending_pcm: Vec::with_capacity(FRAME_SAMPLES * 4),
                pre_roll: VecDeque::with_capacity(PRE_ROLL_SAMPLES + FRAME_SAMPLES),
                utterance: Vec::with_capacity(16_000 * 10),
                in_speech: false,
                confirm_speech_frames: 0,
                speech_frames: 0,
                silence_frames: 0,
                speculated_this_pause: false,
                checked_this_pause: false,
                speculation_gen: 0,
                last_turn_prob: 0.0,
                last_turn_ms: 0.0,
            },
            load_ms,
        ))
    }

    pub fn smart_turn_enabled(&self) -> bool {
        self.smart_turn.is_some()
    }

    pub fn reset(&mut self) {
        self.pending_pcm.clear();
        self.pre_roll.clear();
        self.utterance.clear();
        self.in_speech = false;
        self.confirm_speech_frames = 0;
        self.speech_frames = 0;
        self.silence_frames = 0;
        self.speculated_this_pause = false;
        self.checked_this_pause = false;
        self.speculation_gen = self.speculation_gen.wrapping_add(1);
        self.last_turn_prob = 0.0;
        self.last_turn_ms = 0.0;
    }

    pub fn push_samples(&mut self, samples: &[f32]) -> Result<Vec<TurnEvent>> {
        self.pending_pcm.extend_from_slice(samples);
        let mut events = Vec::new();
        let mut pos = 0_usize;
        let total = self.pending_pcm.len();

        while pos + FRAME_SAMPLES <= total {
            let mut frame = [0.0_f32; FRAME_SAMPLES];
            frame.copy_from_slice(&self.pending_pcm[pos..pos + FRAME_SAMPLES]);
            pos += FRAME_SAMPLES;
            if let Some(ev) = self.process_frame(&frame)? {
                events.push(ev);
            }
        }
        if pos > 0 {
            self.pending_pcm.drain(..pos);
        }
        Ok(events)
    }

    pub fn flush(&mut self) -> Option<TurnEvent> {
        if !self.in_speech {
            self.reset();
            return None;
        }
        let speech_frames = self.speech_frames;
        let last_prob = self.last_turn_prob;
        let last_ms = self.last_turn_ms;
        let spec_gen = self.speculated_this_pause.then_some(self.speculation_gen);
        let samples = self.finish_trimmed_utterance();

        if speech_frames >= MIN_SPEECH_FRAMES {
            Some(TurnEvent::UtteranceComplete {
                speculation_gen: spec_gen,
                samples,
                turn_prob: last_prob,
                turn_ms: last_ms,
                reason: "manual_flush",
            })
        } else {
            None
        }
    }

    fn process_frame(&mut self, frame: &[f32]) -> Result<Option<TurnEvent>> {
        let speech_prob = self
            .vad
            .speech_probability(frame)
            .map_err(|e| anyhow::anyhow!("Silero VAD error: {e}"))?;
        self.step_with_prob(frame, speech_prob)
    }

    fn step_with_prob(&mut self, frame: &[f32], speech_prob: f32) -> Result<Option<TurnEvent>> {
        if !self.in_speech {
            self.pre_roll.extend(frame.iter().copied());
            let excess = self.pre_roll.len().saturating_sub(PRE_ROLL_SAMPLES);
            if excess > 0 {
                self.pre_roll.drain(..excess);
            }

            if speech_prob >= SPEECH_START_PROB {
                self.confirm_speech_frames += 1;
                if self.confirm_speech_frames >= SPEECH_START_CONFIRM_FRAMES {
                    self.in_speech = true;
                    self.speech_frames = self.confirm_speech_frames;
                    self.silence_frames = 0;
                    self.speculated_this_pause = false;
                    self.checked_this_pause = false;
                    self.last_turn_prob = 0.0;
                    self.last_turn_ms = 0.0;
                    self.utterance.clear();
                    self.utterance.extend(self.pre_roll.iter().copied());
                    self.pre_roll.clear();
                    eprintln!("[turn] speech started (silero_prob={speech_prob:.2})");
                    return Ok(Some(TurnEvent::SpeechStarted));
                }
            } else {
                self.confirm_speech_frames = 0;
            }
            return Ok(None);
        }

        // Inside an active utterance
        if self.utterance.len() < MAX_UTTERANCE_SAMPLES {
            self.utterance.extend_from_slice(frame);
        }

        if speech_prob >= SPEECH_KEEP_PROB {
            if self.checked_this_pause {
                eprintln!("[turn] speaker resumed after mid-sentence pause (silero_prob={speech_prob:.2})");
            }
            if self.speculated_this_pause || self.checked_this_pause {
                // Invalidate any in-flight speculative transcription from the brief pause.
                self.speculation_gen = self.speculation_gen.wrapping_add(1);
            }
            self.speech_frames += 1;
            self.silence_frames = 0;
            self.speculated_this_pause = false;
            self.checked_this_pause = false;
        } else {
            self.silence_frames += 1;
        }

        if self.utterance.len() >= MAX_UTTERANCE_SAMPLES {
            let samples = self.finish_trimmed_utterance();
            eprintln!("[turn] max utterance cap reached ({:.2}s)", samples.len() as f64 / 16_000.0);
            return Ok(Some(TurnEvent::UtteranceComplete {
                speculation_gen: None,
                samples,
                turn_prob: 1.0,
                turn_ms: 0.0,
                reason: "max_duration",
            }));
        }

        // Stage 1 (120ms silence): kick off speculative Parakeet transcription in parallel
        // so transcript is ready by the time VAD + Smart Turn confirm endpoint at 180ms.
        if self.silence_frames >= SPECULATE_SILENCE_FRAMES
            && !self.speculated_this_pause
            && self.speech_frames >= MIN_SPEECH_FRAMES
        {
            self.speculation_gen = self.speculation_gen.wrapping_add(1);
            self.speculated_this_pause = true;
            let snapshot = self.trimmed_utterance_snapshot();
            return Ok(Some(TurnEvent::SpeculateTranscribe {
                generation: self.speculation_gen,
                samples: snapshot,
            }));
        }

        // Stage 2 (180ms silence): confirm endpoint via Smart Turn (parallel with speculative STT)
        // or immediately complete in fast VAD-only mode.
        if self.silence_frames >= PAUSE_CHECK_FRAMES && !self.checked_this_pause {
            if self.speech_frames < MIN_SPEECH_FRAMES {
                let audio_s = self.utterance.len() as f64 / 16_000.0;
                let _ = self.finish_trimmed_utterance();
                eprintln!("[turn] discarded tiny noise burst ({audio_s:.2}s)");
                return Ok(Some(TurnEvent::UtteranceDiscarded {
                    turn_prob: 0.0,
                    audio_s,
                    reason: "too_short",
                }));
            }

            let spec_gen = self.speculated_this_pause.then_some(self.speculation_gen);
            if let Some(st) = &mut self.smart_turn {
                let (prob, ms) = st.predict_probability(&self.utterance)?;
                self.checked_this_pause = true;
                self.last_turn_prob = prob;
                self.last_turn_ms = ms;
                eprintln!(
                    "[turn] smart-turn v3.2 check: prob={prob:.3} ({ms:.1}ms, audio={:.2}s)",
                    self.utterance.len() as f64 / 16_000.0
                );

                if prob >= SMART_TURN_COMPLETE_THRESHOLD {
                    let samples = self.finish_trimmed_utterance();
                    return Ok(Some(TurnEvent::UtteranceComplete {
                        speculation_gen: spec_gen,
                        samples,
                        turn_prob: prob,
                        turn_ms: ms,
                        reason: "smart_turn_complete",
                    }));
                } else {
                    return Ok(Some(TurnEvent::WaitingForContinuation {
                        turn_prob: prob,
                        turn_ms: ms,
                    }));
                }
            } else {
                self.checked_this_pause = true;
                let samples = self.finish_trimmed_utterance();
                eprintln!(
                    "[turn] fast VAD endpoint ({:.2}s)",
                    samples.len() as f64 / 16_000.0
                );
                return Ok(Some(TurnEvent::UtteranceComplete {
                    speculation_gen: spec_gen,
                    samples,
                    turn_prob: 1.0,
                    turn_ms: 0.0,
                    reason: "vad_endpoint",
                }));
            }
        }

        // Stage 3 (840ms silence): speaker stayed silent after Smart Turn held the turn open.
        if self.silence_frames >= HOLD_MAX_SILENCE_FRAMES {
            let prob = self.last_turn_prob;
            let ms = self.last_turn_ms;
            let spec_gen = self.speculated_this_pause.then_some(self.speculation_gen);
            let samples = self.finish_trimmed_utterance();
            let audio_s = samples.len() as f64 / 16_000.0;
            if prob < SMART_TURN_DISCARD_THRESHOLD {
                eprintln!(
                    "[turn] discarded abandoned partial utterance (prob={prob:.3} < {SMART_TURN_DISCARD_THRESHOLD}, audio={audio_s:.2}s)"
                );
                return Ok(Some(TurnEvent::UtteranceDiscarded {
                    turn_prob: prob,
                    audio_s,
                    reason: "abandoned_incomplete",
                }));
            }
            eprintln!("[turn] hold timeout -> completing utterance (prob={prob:.3}, audio={audio_s:.2}s)");
            return Ok(Some(TurnEvent::UtteranceComplete {
                speculation_gen: spec_gen,
                samples,
                turn_prob: prob,
                turn_ms: ms,
                reason: "hold_timeout",
            }));
        }

        Ok(None)
    }

    /// Returns utterance audio with excess trailing silence trimmed (keeping 60ms tail)
    /// so Parakeet doesn't waste encoder compute on dead air.
    fn trimmed_len(&self) -> usize {
        let trim_frames = self.silence_frames.saturating_sub(KEEP_TRAILING_SILENCE_FRAMES);
        let trim_samples = trim_frames * FRAME_SAMPLES;
        self.utterance
            .len()
            .saturating_sub(trim_samples)
            .max(self.utterance.len().min(FRAME_SAMPLES * MIN_SPEECH_FRAMES))
    }

    fn trimmed_utterance_snapshot(&self) -> Vec<f32> {
        let keep = self.trimmed_len();
        self.utterance[..keep].to_vec()
    }

    fn finish_trimmed_utterance(&mut self) -> Vec<f32> {
        let keep = self.trimmed_len();
        let mut samples = std::mem::take(&mut self.utterance);
        samples.truncate(keep);
        self.in_speech = false;
        self.confirm_speech_frames = 0;
        self.speech_frames = 0;
        self.silence_frames = 0;
        self.speculated_this_pause = false;
        self.checked_this_pause = false;
        self.last_turn_prob = 0.0;
        self.last_turn_ms = 0.0;
        self.pre_roll.clear();
        samples
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smart_turn_window_pads_front_with_zeros_and_keeps_tail() {
        let mut out = vec![1.0_f32; 8];
        prepare_smart_turn_window(&[2.0, 3.0, 4.0], &mut out);
        assert_eq!(out, vec![0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 3.0, 4.0]);

        let long: Vec<f32> = (0..12).map(|i| i as f32).collect();
        prepare_smart_turn_window(&long, &mut out);
        assert_eq!(out, vec![4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0]);
    }
}
