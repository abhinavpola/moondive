use anyhow::Result;
use serde::Serialize;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::PathBuf;

use crate::protocol::ResponseUsage;

#[derive(Debug, Clone, Serialize)]
pub struct StepMetrics {
    pub step: usize,
    pub response_id: String,
    pub service_tier: Option<String>,
    pub capture_ms: f64,
    pub scale_ms: f64,
    pub encode_ms: f64,
    pub payload_kb: f64,
    pub patches: u32,
    pub ttft_ms: f64,
    pub model_ms: f64,
    pub exec_ms: f64,
    pub total_ms: f64,
    pub actions: usize,
    pub input_tokens: u64,
    pub cached_tokens: u64,
    pub output_tokens: u64,
    pub reasoning_tokens: u64,
}

impl StepMetrics {
    #[allow(clippy::too_many_arguments)]
    pub fn from_usage(
        step: usize,
        response_id: String,
        service_tier: Option<String>,
        capture_ms: f64,
        scale_ms: f64,
        encode_ms: f64,
        payload_bytes: usize,
        patches: u32,
        ttft_ms: f64,
        model_ms: f64,
        exec_ms: f64,
        actions: usize,
        usage: Option<&ResponseUsage>,
    ) -> Self {
        let u = usage.cloned().unwrap_or_default();
        Self {
            step,
            response_id,
            service_tier,
            capture_ms,
            scale_ms,
            encode_ms,
            payload_kb: payload_bytes as f64 / 1024.0,
            patches,
            ttft_ms,
            model_ms,
            exec_ms,
            total_ms: capture_ms + scale_ms + encode_ms + model_ms + exec_ms,
            actions,
            input_tokens: u.input_tokens,
            cached_tokens: u.input_tokens_details.cached_tokens,
            output_tokens: u.output_tokens,
            reasoning_tokens: u.output_tokens_details.reasoning_tokens,
        }
    }

    pub fn cache_hit_pct(&self) -> f64 {
        if self.input_tokens == 0 {
            0.0
        } else {
            (self.cached_tokens as f64 / self.input_tokens as f64) * 100.0
        }
    }

    pub fn format_line(&self) -> String {
        let tier = self.service_tier.as_deref().unwrap_or("-");
        format!(
            "[step {:02}] total={:.0}ms (cap={:.1} scl={:.1} enc={:.1} ttft={:.0} model={:.0} exec={:.0}) | img={:.0}KB ({}p) | acts={} | tok=in:{}(cache:{:.0}%) out:{}(rsn:{}) | tier={}",
            self.step,
            self.total_ms,
            self.capture_ms,
            self.scale_ms,
            self.encode_ms,
            self.ttft_ms,
            self.model_ms,
            self.exec_ms,
            self.payload_kb,
            self.patches,
            self.actions,
            self.input_tokens,
            self.cache_hit_pct(),
            self.output_tokens,
            self.reasoning_tokens,
            tier,
        )
    }
}

pub struct SessionTelemetry {
    pub steps: Vec<StepMetrics>,
    trace_dir: Option<PathBuf>,
}

impl SessionTelemetry {
    pub fn new(trace_dir: Option<PathBuf>) -> Result<Self> {
        if let Some(dir) = &trace_dir {
            fs::create_dir_all(dir)?;
        }
        Ok(Self {
            steps: Vec::new(),
            trace_dir,
        })
    }

    pub fn record(&mut self, metric: StepMetrics, frame_bytes: Option<(&[u8], &str)>) -> Result<()> {
        if let Some(dir) = &self.trace_dir {
            let log_path = dir.join("telemetry.jsonl");
            let mut f = OpenOptions::new()
                .create(true)
                .append(true)
                .open(log_path)?;
            writeln!(f, "{}", serde_json::to_string(&metric)?)?;

            if let Some((bytes, mime)) = frame_bytes {
                let ext = if mime.contains("jpeg") { "jpg" } else { "png" };
                let img_path = dir.join(format!("step_{:03}.{ext}", metric.step));
                fs::write(img_path, bytes)?;
            }
        }
        self.steps.push(metric);
        Ok(())
    }

    pub fn print_summary(&self, model: &str, requested_tier: &str, effort: &str) {
        if self.steps.is_empty() {
            return;
        }
        let n = self.steps.len() as f64;
        let mean_total: f64 = self.steps.iter().map(|s| s.total_ms).sum::<f64>() / n;
        let mean_model: f64 = self.steps.iter().map(|s| s.model_ms).sum::<f64>() / n;
        let mean_ttft: f64 = self.steps.iter().map(|s| s.ttft_ms).sum::<f64>() / n;
        let p50_model = percentile(self.steps.iter().map(|s| s.model_ms).collect(), 50.0);
        let p50_total = percentile(self.steps.iter().map(|s| s.total_ms).collect(), 50.0);
        let total_actions: usize = self.steps.iter().map(|s| s.actions).sum();
        let sum_in: u64 = self.steps.iter().map(|s| s.input_tokens).sum();
        let sum_cached: u64 = self.steps.iter().map(|s| s.cached_tokens).sum();
        let sum_out: u64 = self.steps.iter().map(|s| s.output_tokens).sum();
        let sum_rsn: u64 = self.steps.iter().map(|s| s.reasoning_tokens).sum();
        let cache_pct = if sum_in == 0 {
            0.0
        } else {
            (sum_cached as f64 / sum_in as f64) * 100.0
        };
        let last_in = self.steps.last().map(|s| s.input_tokens).unwrap_or(0);

        eprintln!("\n--- moondive session summary ---");
        eprintln!("config : model={model} tier={requested_tier} effort={effort}");
        eprintln!("steps  : {} turns, {} total actions", self.steps.len(), total_actions);
        eprintln!(
            "latency: step mean={:.0}ms p50={:.0}ms | model mean={:.0}ms p50={:.0}ms | ttft mean={:.0}ms",
            mean_total, p50_total, mean_model, p50_model, mean_ttft
        );
        eprintln!(
            "tokens : in={} (cached {} / {:.1}%), out={} (reasoning {}), peak_ctx={}",
            sum_in, sum_cached, cache_pct, sum_out, sum_rsn, last_in
        );
        if last_in > 220_000 {
            eprintln!("warning: approaching 272K long-context 2x pricing cliff — consider compaction or fresh session");
        }
    }
}

fn percentile(mut vals: Vec<f64>, p: f64) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_by(|a, b| a.total_cmp(b));
    let idx = ((p / 100.0) * (vals.len() - 1) as f64).round() as usize;
    vals[idx.min(vals.len() - 1)]
}
