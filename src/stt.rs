use anyhow::{Context, Result, bail};
use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64};
use ndarray::{Array1, Array2, Array3, ArrayView1, ArrayView2, ArrayView3};
use ort::inputs;
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::TensorRef;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

pub const PARAKEET_V3_INT8_URL: &str = "https://blob.handy.computer/parakeet-v3-int8.tar.gz";

const REQUIRED_FILES: &[&str] = &[
    "encoder-model.int8.onnx",
    "decoder_joint-model.int8.onnx",
    "nemo128.onnx",
    "vocab.txt",
];

const MAX_TOKENS_PER_STEP: usize = 10;
const TDT_DURATIONS: [usize; 5] = [0, 1, 2, 3, 4];
/// Small leading silence pad (80ms = 1280 samples) preserves initial plosives without
/// wasting 250ms of encoder compute on top of our pre-roll buffer.
const LEADING_SILENCE_SAMPLES: usize = 1_280;

#[derive(Debug, Clone, Copy)]
pub struct ParakeetSessionConfig {
    pub encoder_threads: usize,
    pub decoder_threads: usize,
    pub preprocessor_threads: usize,
    pub parallel_execution: bool,
    pub use_tdt_durations: bool,
    pub leading_silence_samples: usize,
}

impl Default for ParakeetSessionConfig {
    fn default() -> Self {
        // Apple Silicon M-series has 4+ performance cores; saturating all logical cores
        // (including E-cores) creates ORT barrier stalls. Cap encoder to P-cores (4) and
        // keep the tiny sequential RNN-T/TDT decoder (2 threads) & mel preprocessor (1).
        let cpus = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        Self {
            encoder_threads: cpus.clamp(1, 4),
            decoder_threads: cpus.clamp(1, 2),
            preprocessor_threads: 1,
            parallel_execution: false,
            use_tdt_durations: true,
            leading_silence_samples: LEADING_SILENCE_SAMPLES,
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct SttStageTimings {
    pub preprocess_ms: f64,
    pub encode_ms: f64,
    pub decode_ms: f64,
    pub decode_steps: usize,
    pub enc_frames: usize,
    pub total_ms: f64,
}

pub fn default_model_dir() -> Result<PathBuf> {
    let home = std::env::var_os("HOME").context("HOME environment variable not set")?;
    Ok(PathBuf::from(home)
        .join(".moondive")
        .join("models")
        .join("parakeet-v3-int8"))
}

pub fn resolve_installed_model_dir(base: &Path) -> Option<PathBuf> {
    if has_required_files(base) {
        return Some(base.to_path_buf());
    }
    if let Ok(entries) = fs::read_dir(base) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() && has_required_files(&p) {
                return Some(p);
            }
        }
    }
    None
}

fn has_required_files(dir: &Path) -> bool {
    REQUIRED_FILES.iter().all(|f| dir.join(f).is_file())
}

pub fn download_parakeet_model(target_dir: &Path) -> Result<PathBuf> {
    if let Some(existing) = resolve_installed_model_dir(target_dir) {
        return Ok(existing);
    }
    fs::create_dir_all(target_dir)
        .with_context(|| format!("failed to create {}", target_dir.display()))?;

    let archive = target_dir.join("parakeet-v3-int8.tar.gz");
    eprintln!(
        "Downloading NVIDIA Parakeet TDT 0.6B v3 (int8 ONNX, ~480 MB) from\n  {PARAKEET_V3_INT8_URL}"
    );
    let status = Command::new("curl")
        .args(["-fSL", "--progress-bar", "-o"])
        .arg(&archive)
        .arg(PARAKEET_V3_INT8_URL)
        .status()
        .context("failed to execute curl")?;
    if !status.success() {
        let _ = fs::remove_file(&archive);
        bail!("curl download failed with status {status}");
    }

    eprintln!("Extracting archive into {}...", target_dir.display());
    let tar_status = Command::new("tar")
        .args(["-xzf"])
        .arg(&archive)
        .arg("-C")
        .arg(target_dir)
        .status()
        .context("failed to execute tar")?;
    let _ = fs::remove_file(&archive);
    if !tar_status.success() {
        bail!("tar extraction failed with status {tar_status}");
    }

    resolve_installed_model_dir(target_dir)
        .with_context(|| format!("extracted archive missing required Parakeet ONNX files in {}", target_dir.display()))
}

fn build_ort_session(path: &Path, intra_threads: usize, parallel: bool) -> Result<Session> {
    Session::builder()
        .map_err(|e| anyhow::anyhow!("ort session builder: {e}"))?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|e| anyhow::anyhow!("ort opt level: {e}"))?
        .with_intra_threads(intra_threads.max(1))
        .map_err(|e| anyhow::anyhow!("ort intra threads: {e}"))?
        .with_inter_threads(1)
        .map_err(|e| anyhow::anyhow!("ort inter threads: {e}"))?
        .with_parallel_execution(parallel)
        .map_err(|e| anyhow::anyhow!("ort parallel execution: {e}"))?
        .commit_from_file(path)
        .map_err(|e| anyhow::anyhow!("failed to load ONNX {}: {e}", path.display()))
}

fn load_vocab(path: &Path) -> Result<(Vec<String>, i32)> {
    let content =
        fs::read_to_string(path).with_context(|| format!("failed to read {}", path.display()))?;
    let mut max_id = 0_usize;
    let mut entries: Vec<(String, usize)> = Vec::with_capacity(8200);
    let mut blank_idx: Option<i32> = None;

    for line in content.lines() {
        let trimmed = line.trim_end();
        if let Some((tok, id_str)) = trimmed.rsplit_once(' ')
            && let Ok(id) = id_str.parse::<usize>()
        {
            if tok == "<blk>" {
                blank_idx = Some(id as i32);
            }
            entries.push((tok.replace('\u{2581}', " "), id));
            max_id = max_id.max(id);
        }
    }

    let blank = blank_idx.context("Missing <blk> token in Parakeet vocab.txt")?;
    let mut vocab = vec![String::new(); max_id + 1];
    for (tok, id) in entries {
        vocab[id] = tok;
    }
    Ok((vocab, blank))
}

fn decoder_state_shape(session: &Session, input_name: &str) -> Result<(usize, usize)> {
    let shape = session
        .inputs()
        .iter()
        .find(|i| i.name() == input_name)
        .with_context(|| format!("Missing decoder input: {input_name}"))?
        .dtype()
        .tensor_shape()
        .with_context(|| format!("Missing tensor shape for {input_name}"))?;
    if shape.len() < 3 {
        bail!("Unexpected state tensor rank for {input_name}: {}", shape.len());
    }
    Ok((shape[0] as usize, shape[2] as usize))
}

pub struct ParakeetEngine {
    encoder: Session,
    decoder_joint: Session,
    preprocessor: Session,
    vocab: Vec<String>,
    blank_idx: i32,
    state1_shape: (usize, usize),
    state2_shape: (usize, usize),
    config: ParakeetSessionConfig,
    model_dir: PathBuf,
    // Reusable scratch buffers to eliminate per-utterance & per-step heap churn
    padded_buf: Vec<f32>,
    enc_transposed: Vec<f32>,
    state1: Array3<f32>,
    state2: Array3<f32>,
    target_len_buf: Array1<i32>,
}

impl ParakeetEngine {
    pub fn load_with_config(dir: &Path, config: ParakeetSessionConfig) -> Result<(Self, f64)> {
        let resolved = resolve_installed_model_dir(dir)
            .with_context(|| format!("Parakeet model not found in {} (run `moondive stt setup`)", dir.display()))?;
        let t0 = Instant::now();

        let encoder = build_ort_session(
            &resolved.join("encoder-model.int8.onnx"),
            config.encoder_threads,
            config.parallel_execution,
        )?;
        let decoder_joint = build_ort_session(
            &resolved.join("decoder_joint-model.int8.onnx"),
            config.decoder_threads,
            false,
        )?;
        let preprocessor = build_ort_session(
            &resolved.join("nemo128.onnx"),
            config.preprocessor_threads,
            false,
        )?;
        let (vocab, blank_idx) = load_vocab(&resolved.join("vocab.txt"))?;
        let state1_shape = decoder_state_shape(&decoder_joint, "input_states_1")?;
        let state2_shape = decoder_state_shape(&decoder_joint, "input_states_2")?;
        let load_ms = t0.elapsed().as_secs_f64() * 1000.0;

        Ok((
            Self {
                encoder,
                decoder_joint,
                preprocessor,
                vocab,
                blank_idx,
                state1_shape,
                state2_shape,
                config,
                model_dir: resolved,
                padded_buf: Vec::with_capacity(16_000 * 10),
                enc_transposed: Vec::with_capacity(1024 * 128),
                state1: Array3::zeros((state1_shape.0, 1, state1_shape.1)),
                state2: Array3::zeros((state2_shape.0, 1, state2_shape.1)),
                target_len_buf: Array1::from_vec(vec![1_i32]),
            },
            load_ms,
        ))
    }

    pub fn load(dir: &Path) -> Result<(Self, f64)> {
        Self::load_with_config(dir, ParakeetSessionConfig::default())
    }

    pub fn load_default() -> Result<(Self, f64)> {
        let dir = default_model_dir()?;
        Self::load(&dir)
    }

    pub fn model_dir(&self) -> &Path {
        &self.model_dir
    }

    /// Runs a tiny 150ms silent inference right after model load to warm ORT threadpool
    /// and MLAS ARM64 kernel caches so the very first spoken utterance is fast.
    pub fn warmup(&mut self) {
        let dummy = vec![0.0_f32; 2_400];
        let _ = self.transcribe_samples_detailed(&dummy);
    }

    pub fn transcribe_samples(&mut self, samples_16k: &[f32]) -> Result<(String, f64)> {
        let (text, timings) = self.transcribe_samples_detailed(samples_16k)?;
        Ok((text, timings.total_ms))
    }

    pub fn transcribe_samples_detailed(
        &mut self,
        samples_16k: &[f32],
    ) -> Result<(String, SttStageTimings)> {
        if samples_16k.len() < 1600 {
            return Ok((String::new(), SttStageTimings::default()));
        }
        let t_total = Instant::now();

        let lead = self.config.leading_silence_samples;
        self.padded_buf.clear();
        self.padded_buf.reserve(lead + samples_16k.len());
        self.padded_buf.resize(lead, 0.0_f32);
        self.padded_buf.extend_from_slice(samples_16k);

        let n_samples = self.padded_buf.len();
        let waveforms_view = ArrayView2::from_shape((1, n_samples), &self.padded_buf)
            .context("waveforms view")?;
        let wf_len_arr = [n_samples as i64];
        let wf_len_view = ArrayView1::from(&wf_len_arr);

        // 1. Mel spectrogram preprocessor
        let t_pre = Instant::now();
        let (features_owned, feat_lens_owned) = {
            let t_wf = TensorRef::from_array_view(waveforms_view.into_dyn())
                .map_err(|e| anyhow::anyhow!("preprocessor waveforms tensor: {e}"))?;
            let t_len = TensorRef::from_array_view(wf_len_view.into_dyn())
                .map_err(|e| anyhow::anyhow!("preprocessor lens tensor: {e}"))?;
            let pre_out = self
                .preprocessor
                .run(inputs![
                    "waveforms" => t_wf,
                    "waveforms_lens" => t_len,
                ])
                .map_err(|e| anyhow::anyhow!("Parakeet preprocessor failed: {e}"))?;
            let f = pre_out
                .get("features")
                .context("missing preprocessor output: features")?
                .try_extract_array::<f32>()
                .map_err(|e| anyhow::anyhow!("extract features: {e}"))?
                .to_owned();
            let fl = pre_out
                .get("features_lens")
                .context("missing preprocessor output: features_lens")?
                .try_extract_array::<i64>()
                .map_err(|e| anyhow::anyhow!("extract features_lens: {e}"))?
                .to_owned();
            (f, fl)
        };
        let preprocess_ms = t_pre.elapsed().as_secs_f64() * 1000.0;

        // 2. FastConformer encoder
        let t_enc = Instant::now();
        let (enc_dim, enc_len) = {
            let t_sig = TensorRef::from_array_view(features_owned.view())
                .map_err(|e| anyhow::anyhow!("encoder signal tensor: {e}"))?;
            let t_len = TensorRef::from_array_view(feat_lens_owned.view())
                .map_err(|e| anyhow::anyhow!("encoder length tensor: {e}"))?;
            let enc_out = self
                .encoder
                .run(inputs![
                    "audio_signal" => t_sig,
                    "length" => t_len,
                ])
                .map_err(|e| anyhow::anyhow!("Parakeet encoder failed: {e}"))?;
            let out_arr = enc_out
                .get("outputs")
                .context("missing encoder output: outputs")?
                .try_extract_array::<f32>()
                .map_err(|e| anyhow::anyhow!("extract encoder outputs: {e}"))?;
            let len_arr = enc_out
                .get("encoded_lengths")
                .context("missing encoder output: encoded_lengths")?
                .try_extract_array::<i64>()
                .map_err(|e| anyhow::anyhow!("extract encoded_lengths: {e}"))?;

            let shape = out_arr.shape();
            if shape.len() != 3 {
                bail!("unexpected encoder output shape: {shape:?}");
            }
            let d = shape[1];
            let t_max = shape[2];
            let valid_t = (*len_arr.iter().next().unwrap_or(&0) as usize).min(t_max);

            // Transpose [1, D, T] -> contiguous [valid_t, D] into reusable scratch buffer
            self.enc_transposed.resize(valid_t * d, 0.0);
            if let Some(src) = out_arr.as_slice() {
                for ch in 0..d {
                    let row_off = ch * t_max;
                    for t in 0..valid_t {
                        self.enc_transposed[t * d + ch] = src[row_off + t];
                    }
                }
            } else {
                for t in 0..valid_t {
                    for ch in 0..d {
                        self.enc_transposed[t * d + ch] = out_arr[[0, ch, t]];
                    }
                }
            }
            (d, valid_t)
        };
        let encode_ms = t_enc.elapsed().as_secs_f64() * 1000.0;

        // 3. TDT greedy decoder (with duration jumping!)
        let t_dec = Instant::now();
        if self.state1.dim() != (self.state1_shape.0, 1, self.state1_shape.1) {
            self.state1 = Array3::zeros((self.state1_shape.0, 1, self.state1_shape.1));
        } else {
            self.state1.fill(0.0);
        }
        if self.state2.dim() != (self.state2_shape.0, 1, self.state2_shape.1) {
            self.state2 = Array3::zeros((self.state2_shape.0, 1, self.state2_shape.1));
        } else {
            self.state2.fill(0.0);
        }

        let vocab_size = self.vocab.len();
        let mut token_ids: Vec<i32> = Vec::with_capacity(enc_len);
        let mut last_token: i32 = self.blank_idx;
        let mut target_buf = Array2::from_elem((1, 1), self.blank_idx);
        let mut t = 0_usize;
        let mut emitted_on_frame = 0_usize;
        let mut decode_steps = 0_usize;

        while t < enc_len {
            decode_steps += 1;
            let frame_slice = &self.enc_transposed[t * enc_dim..(t + 1) * enc_dim];
            let enc_step_view = ArrayView3::from_shape((1, enc_dim, 1), frame_slice)
                .context("encoder step view")?;
            target_buf[[0, 0]] = last_token;

            let (best_tok, best_dur) = {
                let t_enc_step = TensorRef::from_array_view(enc_step_view.into_dyn())
                    .map_err(|e| anyhow::anyhow!("dec enc_step tensor: {e}"))?;
                let t_tgt = TensorRef::from_array_view(target_buf.view().into_dyn())
                    .map_err(|e| anyhow::anyhow!("dec target tensor: {e}"))?;
                let t_tlen = TensorRef::from_array_view(self.target_len_buf.view().into_dyn())
                    .map_err(|e| anyhow::anyhow!("dec target_len tensor: {e}"))?;
                let t_s1 = TensorRef::from_array_view(self.state1.view().into_dyn())
                    .map_err(|e| anyhow::anyhow!("dec state1 tensor: {e}"))?;
                let t_s2 = TensorRef::from_array_view(self.state2.view().into_dyn())
                    .map_err(|e| anyhow::anyhow!("dec state2 tensor: {e}"))?;

                let dec_out = self
                    .decoder_joint
                    .run(inputs![
                        "encoder_outputs" => t_enc_step,
                        "targets" => t_tgt,
                        "target_length" => t_tlen,
                        "input_states_1" => t_s1,
                        "input_states_2" => t_s2,
                    ])
                    .map_err(|e| anyhow::anyhow!("Parakeet decoder step failed: {e}"))?;

                let logits = dec_out
                    .get("outputs")
                    .context("missing decoder output: outputs")?
                    .try_extract_array::<f32>()
                    .map_err(|e| anyhow::anyhow!("extract logits: {e}"))?;
                let logits_slice = logits
                    .as_slice()
                    .context("decoder logits tensor not contiguous")?;

                let v_slice = &logits_slice[..vocab_size.min(logits_slice.len())];
                let tok = argmax_f32(v_slice) as i32;

                let dur = if self.config.use_tdt_durations && logits_slice.len() > vocab_size {
                    let dur_slice = &logits_slice[vocab_size..];
                    let dur_idx = argmax_f32(dur_slice);
                    TDT_DURATIONS.get(dur_idx).copied().unwrap_or(1)
                } else {
                    1
                };

                if tok != self.blank_idx {
                    let ns1 = dec_out
                        .get("output_states_1")
                        .context("missing output_states_1")?
                        .try_extract_array::<f32>()
                        .map_err(|e| anyhow::anyhow!("extract output_states_1: {e}"))?;
                    let ns2 = dec_out
                        .get("output_states_2")
                        .context("missing output_states_2")?
                        .try_extract_array::<f32>()
                        .map_err(|e| anyhow::anyhow!("extract output_states_2: {e}"))?;
                    if let (Some(src1), Some(dst1)) = (ns1.as_slice(), self.state1.as_slice_mut()) {
                        dst1.copy_from_slice(src1);
                    }
                    if let (Some(src2), Some(dst2)) = (ns2.as_slice(), self.state2.as_slice_mut()) {
                        dst2.copy_from_slice(src2);
                    }
                }

                (tok, dur)
            };

            if best_tok != self.blank_idx {
                token_ids.push(best_tok);
                last_token = best_tok;
                emitted_on_frame += 1;
                if self.config.use_tdt_durations {
                    if best_dur > 0 {
                        t += best_dur;
                        emitted_on_frame = 0;
                    } else if emitted_on_frame >= MAX_TOKENS_PER_STEP {
                        t += 1;
                        emitted_on_frame = 0;
                    }
                } else if emitted_on_frame >= MAX_TOKENS_PER_STEP {
                    t += 1;
                    emitted_on_frame = 0;
                }
            } else {
                let step = if self.config.use_tdt_durations {
                    best_dur.max(1)
                } else {
                    1
                };
                t += step;
                emitted_on_frame = 0;
            }
        }
        let decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;

        let mut text = String::with_capacity(token_ids.len() * 6);
        for &id in &token_ids {
            if let Some(piece) = self.vocab.get(id as usize) {
                text.push_str(piece);
            }
        }
        let text = text.trim().to_string();
        let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;

        Ok((
            text,
            SttStageTimings {
                preprocess_ms,
                encode_ms,
                decode_ms,
                decode_steps,
                enc_frames: enc_len,
                total_ms,
            },
        ))
    }

    #[allow(dead_code)]
    pub fn transcribe_wav(&mut self, wav_path: &Path) -> Result<(String, f64, f64)> {
        let samples = transcribe_rs::audio::read_wav_samples(wav_path)
            .map_err(|e| anyhow::anyhow!("failed to read 16kHz mono WAV {}: {e}", wav_path.display()))?;
        let audio_secs = samples.len() as f64 / 16_000.0;
        let (text, ms) = self.transcribe_samples(&samples)?;
        Ok((text, ms, audio_secs))
    }
}

#[inline]
fn argmax_f32(slice: &[f32]) -> usize {
    let mut best_idx = 0_usize;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in slice.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_idx = i;
        }
    }
    best_idx
}

pub fn decode_pcm_f32_b64(b64: &str) -> Result<Vec<f32>> {
    let bytes = BASE64
        .decode(b64.trim())
        .context("invalid base64 PCM payload")?;
    if !bytes.len().is_multiple_of(4) {
        bail!("PCM f32 byte length ({}) must be a multiple of 4", bytes.len());
    }
    let samples = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| f32::from_le_bytes(*chunk))
        .collect();
    Ok(samples)
}

pub fn decode_pcm_i16_b64_into(b64: &str, out: &mut Vec<f32>) -> Result<()> {
    let bytes = BASE64
        .decode(b64.trim())
        .context("invalid base64 PCM16 payload")?;
    if !bytes.len().is_multiple_of(2) {
        bail!("PCM i16 byte length ({}) must be a multiple of 2", bytes.len());
    }
    out.clear();
    out.reserve(bytes.len() / 2);
    const INV_I16: f32 = 1.0 / 32768.0;
    for chunk in bytes.as_chunks::<2>().0 {
        out.push(f32::from(i16::from_le_bytes(*chunk)) * INV_I16);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_f32_le_base64_pcm() {
        let orig = [0.0_f32, 0.25, -0.5, 1.0];
        let mut raw = Vec::new();
        for s in orig {
            raw.extend_from_slice(&s.to_le_bytes());
        }
        let encoded = BASE64.encode(&raw);
        let decoded = decode_pcm_f32_b64(&encoded).unwrap();
        assert_eq!(decoded, orig);
    }

    #[test]
    fn decodes_i16_le_base64_pcm() {
        let orig = [0_i16, 16384, -16384, -32768];
        let mut raw = Vec::new();
        for s in orig {
            raw.extend_from_slice(&s.to_le_bytes());
        }
        let encoded = BASE64.encode(&raw);
        let mut out = Vec::new();
        decode_pcm_i16_b64_into(&encoded, &mut out).unwrap();
        assert!((out[0] - 0.0).abs() < 1e-6);
        assert!((out[1] - 0.5).abs() < 1e-6);
        assert!((out[2] + 0.5).abs() < 1e-6);
        assert!((out[3] + 1.0).abs() < 1e-6);
    }
}
