use anyhow::{Context, Result, bail};
use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64};
use fast_image_resize::{
    FilterType, PixelType, ResizeAlg, ResizeOptions, Resizer,
    images::{Image, ImageRef},
};
use image::codecs::jpeg::JpegEncoder;
use image::codecs::png::{CompressionType, FilterType as PngFilter, PngEncoder};
use image::{ExtendedColorType, ImageEncoder};
use std::sync::{
    Arc, Condvar, Mutex,
    atomic::{AtomicBool, Ordering},
};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};
use xcap::{FrameBufferPool, Monitor, OutputSize, VideoRecorder, VideoRecorderOptions};

use crate::macos::{DisplayBounds, cursor_location, main_display_bounds};

pub const PATCH_SIZE: u32 = 32;
pub const MAX_PATCHES_PER_AXIS: u32 = 255;
pub const HARD_MAX_PATCHES: u32 = 4096;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageFormat {
    Jpeg { quality: u8 },
    Png,
}

#[derive(Debug, Clone, Copy)]
pub struct CoordMapper {
    pub img_w: u32,
    pub img_h: u32,
    pub display: DisplayBounds,
}

impl CoordMapper {
    pub fn to_screen(self, x_img: f64, y_img: f64) -> (f64, f64) {
        let clamped_x = x_img.clamp(0.0, self.img_w as f64);
        let clamped_y = y_img.clamp(0.0, self.img_h as f64);
        let sx = self.display.width / self.img_w.max(1) as f64;
        let sy = self.display.height / self.img_h.max(1) as f64;
        (
            self.display.origin_x + clamped_x * sx,
            self.display.origin_y + clamped_y * sy,
        )
    }

    pub fn to_image(self, x_pt: f64, y_pt: f64) -> (f64, f64) {
        let ix = ((x_pt - self.display.origin_x) / self.display.width.max(1.0)) * self.img_w as f64;
        let iy =
            ((y_pt - self.display.origin_y) / self.display.height.max(1.0)) * self.img_h as f64;
        (
            ix.clamp(0.0, self.img_w as f64),
            iy.clamp(0.0, self.img_h as f64),
        )
    }
}

#[derive(Debug, Clone)]
pub struct CapturedFrame {
    pub data_url: String,
    pub raw_bytes: Vec<u8>,
    pub mime: &'static str,
    pub src_w: u32,
    pub src_h: u32,
    pub img_w: u32,
    pub img_h: u32,
    pub patches: u32,
    pub mapper: CoordMapper,
    pub capture_ms: f64,
    pub scale_ms: f64,
    pub encode_ms: f64,
    pub frame_seq: u64,
    pub frame_hash: u64,
}

#[derive(Debug, Clone)]
pub struct CropResult {
    pub data_url: String,
    pub width: u32,
    pub height: u32,
    pub src_rect_img: (u32, u32, u32, u32),
}

pub fn patches_for_size(w: u32, h: u32) -> u32 {
    w.div_ceil(PATCH_SIZE) * h.div_ceil(PATCH_SIZE)
}

pub fn compute_scaled_size(src_w: u32, src_h: u32, max_patches: u32) -> (u32, u32) {
    let budget = max_patches.clamp(4, HARD_MAX_PATCHES);
    let even = |v: u32| -> u32 { (v & !1).max(64) };
    let fits = |w: u32, h: u32| -> bool {
        let pw = w.div_ceil(PATCH_SIZE);
        let ph = h.div_ceil(PATCH_SIZE);
        pw <= MAX_PATCHES_PER_AXIS && ph <= MAX_PATCHES_PER_AXIS && pw * ph <= budget
    };

    let init_w = even(src_w);
    let init_h = even(src_h);
    if fits(init_w, init_h) {
        return (init_w, init_h);
    }

    let mut lo = 0.0_f64;
    let mut hi = 1.0_f64;
    let mut best = (64_u32, 64_u32);
    for _ in 0..32 {
        let mid = (lo + hi) * 0.5;
        let w = even((src_w as f64 * mid).round() as u32);
        let h = even((src_h as f64 * mid).round() as u32);
        if fits(w, h) {
            best = (w, h);
            lo = mid;
        } else {
            hi = mid;
        }
    }
    best
}

pub fn fast_frame_hash(rgba: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let step = (rgba.len() / 2048).max(16) & !3;
    let mut i = 0;
    while i + 4 <= rgba.len() {
        let px = u32::from_le_bytes([rgba[i], rgba[i + 1], rgba[i + 2], 0]);
        h ^= u64::from(px);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
        i += step;
    }
    h
}

struct RawFrame {
    width: u32,
    height: u32,
    rgba: Vec<u8>,
    received_at: Instant,
    seq: u64,
    hash: u64,
}

#[derive(Default)]
struct StreamSlot {
    latest: Option<Arc<RawFrame>>,
    disconnected: bool,
}

struct PersistentStream {
    recorder: VideoRecorder,
    slot: Arc<(Mutex<StreamSlot>, Condvar)>,
    stop: Arc<AtomicBool>,
    worker: Option<JoinHandle<()>>,
}

impl PersistentStream {
    fn start(monitor: &Monitor) -> Result<Self> {
        let pool = FrameBufferPool::new(4);
        let options = VideoRecorderOptions::default()
            .fps(60)
            .output_size(OutputSize::Logical)
            .captures_cursor(true)
            .excludes_own_windows(true)
            .channel_capacity(1)
            .buffer_pool(pool.clone());

        let (recorder, rx) = monitor
            .video_recorder_with_options(options)
            .context("failed to create ScreenCaptureKit SCStream")?;
        recorder
            .start()
            .context("failed to start ScreenCaptureKit SCStream")?;

        let slot = Arc::new((Mutex::new(StreamSlot::default()), Condvar::new()));
        let stop = Arc::new(AtomicBool::new(false));

        let slot_bg = Arc::clone(&slot);
        let stop_bg = Arc::clone(&stop);
        let worker = thread::spawn(move || {
            let mut seq = 0_u64;
            while !stop_bg.load(Ordering::Acquire) {
                match rx.recv_timeout(Duration::from_millis(100)) {
                    Ok(frame) => {
                        if frame.raw.is_empty() {
                            continue;
                        }
                        seq += 1;
                        let hash = fast_frame_hash(&frame.raw);
                        let wrapped = Arc::new(RawFrame {
                            width: frame.width,
                            height: frame.height,
                            rgba: frame.raw,
                            received_at: Instant::now(),
                            seq,
                            hash,
                        });
                        let (lock, cvar) = &*slot_bg;
                        let replaced = {
                            let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                            let prev = guard.latest.replace(wrapped);
                            cvar.notify_all();
                            prev
                        };
                        if let Some(old) = replaced
                            && let Ok(inner) = Arc::try_unwrap(old)
                        {
                            pool.recycle(inner.rgba);
                        }
                    }
                    Err(std::sync::mpsc::RecvTimeoutError::Timeout) => continue,
                    Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                        let (lock, cvar) = &*slot_bg;
                        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                        guard.disconnected = true;
                        cvar.notify_all();
                        break;
                    }
                }
            }
        });

        let stream = Self {
            recorder,
            slot,
            stop,
            worker: Some(worker),
        };
        stream.wait_initial(Duration::from_secs(2))?;
        Ok(stream)
    }

    fn wait_initial(&self, timeout: Duration) -> Result<()> {
        let (lock, cvar) = &*self.slot;
        let deadline = Instant::now() + timeout;
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        while guard.latest.is_none() && !guard.disconnected {
            let rem = deadline.saturating_duration_since(Instant::now());
            if rem.is_zero() {
                bail!("timed out waiting for initial SCStream frame");
            }
            guard = cvar
                .wait_timeout(guard, rem)
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
        if guard.latest.is_none() {
            bail!("SCStream disconnected before first frame");
        }
        Ok(())
    }

    fn latest_frame(&self) -> Result<Arc<RawFrame>> {
        let (lock, _) = &*self.slot;
        let guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .latest
            .as_ref()
            .map(Arc::clone)
            .context("SCStream has no frame buffered")
    }

    fn wait_settled(
        &self,
        since: Instant,
        prev_hash: u64,
        first_change_budget: Duration,
        quiet_window: Duration,
        max_wait: Duration,
    ) -> Result<Arc<RawFrame>> {
        let (lock, cvar) = &*self.slot;
        let overall_deadline = Instant::now() + max_wait;
        let change_deadline = Instant::now() + first_change_budget;
        let mut saw_change = false;
        let mut last_change_at = Instant::now();
        let mut last_hash = prev_hash;

        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            let now = Instant::now();
            if let Some(f) = &guard.latest
                && f.received_at >= since
                && f.hash != last_hash
            {
                saw_change = true;
                last_hash = f.hash;
                last_change_at = now;
            }
            if now >= overall_deadline || guard.disconnected {
                break;
            }
            if !saw_change && now >= change_deadline {
                break;
            }
            if saw_change && now.duration_since(last_change_at) >= quiet_window {
                break;
            }
            let target = if saw_change {
                (last_change_at + quiet_window).min(overall_deadline)
            } else {
                change_deadline.min(overall_deadline)
            };
            let wait = target.saturating_duration_since(now).max(Duration::from_millis(1));
            guard = cvar
                .wait_timeout(guard, wait)
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
        guard
            .latest
            .as_ref()
            .map(Arc::clone)
            .context("SCStream has no frame buffered")
    }
}

impl Drop for PersistentStream {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        let _ = self.recorder.stop();
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

pub struct ScreenCapturer {
    monitor: Monitor,
    display: DisplayBounds,
    resizer: Resizer,
    stream: Option<PersistentStream>,
}

impl ScreenCapturer {
    pub fn primary() -> Result<Self> {
        Self::for_display(None)
    }

    pub fn for_display(display_index: Option<usize>) -> Result<Self> {
        let monitors = Monitor::all().context("failed to enumerate monitors")?;
        if monitors.is_empty() {
            bail!("no displays found");
        }
        let monitor = if let Some(idx) = display_index {
            monitors
                .into_iter()
                .nth(idx)
                .with_context(|| format!("display index {idx} out of range"))?
        } else {
            let (cx, cy) = cursor_location();
            monitors
                .iter()
                .position(|m| {
                    let (Ok(x), Ok(y), Ok(w), Ok(h)) = (m.x(), m.y(), m.width(), m.height()) else {
                        return false;
                    };
                    let fx = f64::from(x);
                    let fy = f64::from(y);
                    cx >= fx && cy >= fy && cx < fx + f64::from(w) && cy < fy + f64::from(h)
                })
                .and_then(|i| monitors.get(i).cloned())
                .or_else(|| {
                    monitors
                        .iter()
                        .find(|m| m.is_primary().unwrap_or(false))
                        .cloned()
                })
                .unwrap_or_else(|| monitors[0].clone())
        };

        let display = match (
            monitor.x(),
            monitor.y(),
            monitor.width(),
            monitor.height(),
        ) {
            (Ok(x), Ok(y), Ok(w), Ok(h)) if w > 0 && h > 0 => DisplayBounds {
                origin_x: f64::from(x),
                origin_y: f64::from(y),
                width: f64::from(w),
                height: f64::from(h),
            },
            _ => main_display_bounds(),
        };

        let stream = PersistentStream::start(&monitor).ok();
        Ok(Self {
            monitor,
            display,
            resizer: Resizer::new(),
            stream,
        })
    }

    pub fn backend_name(&self) -> &'static str {
        if self.stream.is_some() {
            "SCStream ring buffer (Logical)"
        } else {
            "one-shot capture fallback"
        }
    }

    pub fn capture(&mut self, max_patches: u32, format: ImageFormat) -> Result<CapturedFrame> {
        let t0 = Instant::now();
        let raw = self.grab_raw(None)?;
        let capture_ms = t0.elapsed().as_secs_f64() * 1000.0;
        self.process_raw(raw, capture_ms, max_patches, format)
    }

    pub fn capture_settled(
        &mut self,
        max_patches: u32,
        format: ImageFormat,
        since: Instant,
        prev_hash: u64,
        max_wait: Duration,
    ) -> Result<CapturedFrame> {
        let t0 = Instant::now();
        let raw = self.grab_raw(Some((since, prev_hash, max_wait)))?;
        let capture_ms = t0.elapsed().as_secs_f64() * 1000.0;
        self.process_raw(raw, capture_ms, max_patches, format)
    }

    pub fn capture_crop(
        &mut self,
        mapper: CoordMapper,
        x_img: f64,
        y_img: f64,
        w_img: f64,
        h_img: f64,
    ) -> Result<CropResult> {
        let raw = self.grab_raw(None)?;
        let (src_w, src_h, rgba): (u32, u32, &[u8]) = match &raw {
            Grabbed::Stream(f) => (f.width, f.height, &f.rgba),
            Grabbed::OneShot { w, h, rgba, .. } => (*w, *h, rgba),
        };
        let sx = src_w as f64 / mapper.img_w.max(1) as f64;
        let sy = src_h as f64 / mapper.img_h.max(1) as f64;

        let rx = (x_img.max(0.0) * sx).round() as u32;
        let ry = (y_img.max(0.0) * sy).round() as u32;
        let rw = (w_img.max(32.0) * sx).round() as u32;
        let rh = (h_img.max(32.0) * sy).round() as u32;

        let rx = rx.min(src_w.saturating_sub(16));
        let ry = ry.min(src_h.saturating_sub(16));
        let rw = rw.min(src_w - rx).clamp(16, 1024);
        let rh = rh.min(src_h - ry).clamp(16, 1024);

        let mut crop = Vec::with_capacity((rw * rh * 4) as usize);
        let stride = (src_w * 4) as usize;
        let row_bytes = (rw * 4) as usize;
        for row in ry..(ry + rh) {
            let start = (row as usize) * stride + (rx as usize) * 4;
            crop.extend_from_slice(&rgba[start..start + row_bytes]);
        }

        let (raw_bytes, mime) = encode_rgba(&crop, rw, rh, ImageFormat::Jpeg { quality: 88 })?;
        let data_url = format!("data:{mime};base64,{}", BASE64.encode(&raw_bytes));

        Ok(CropResult {
            data_url,
            width: rw,
            height: rh,
            src_rect_img: (
                x_img.max(0.0).round() as u32,
                y_img.max(0.0).round() as u32,
                w_img.max(32.0).round() as u32,
                h_img.max(32.0).round() as u32,
            ),
        })
    }

    fn grab_raw(&mut self, settle: Option<(Instant, u64, Duration)>) -> Result<Grabbed> {
        if let Some(stream) = &self.stream {
            let f = if let Some((since, prev_hash, max_wait)) = settle {
                let first_change = max_wait.min(Duration::from_millis(120));
                let quiet = Duration::from_millis(36);
                stream.wait_settled(since, prev_hash, first_change, quiet, max_wait)?
            } else {
                stream.latest_frame()?
            };
            Ok(Grabbed::Stream(f))
        } else {
            if let Some((_, _, max_wait)) = settle {
                thread::sleep(max_wait.min(Duration::from_millis(80)));
            }
            let img = self
                .monitor
                .capture_image()
                .context("failed to capture display (check macOS Screen Recording permission)")?;
            let w = img.width();
            let h = img.height();
            let rgba = img.into_raw();
            let hash = fast_frame_hash(&rgba);
            Ok(Grabbed::OneShot { w, h, rgba, hash })
        }
    }

    fn process_raw(
        &mut self,
        raw: Grabbed,
        capture_ms: f64,
        max_patches: u32,
        format: ImageFormat,
    ) -> Result<CapturedFrame> {
        let (src_w, src_h, frame_seq, frame_hash, rgba_slice): (u32, u32, u64, u64, &[u8]) =
            match &raw {
                Grabbed::Stream(f) => (f.width, f.height, f.seq, f.hash, &f.rgba),
                Grabbed::OneShot { w, h, rgba, hash } => (*w, *h, 0, *hash, rgba),
            };

        let (dst_w, dst_h) = compute_scaled_size(src_w, src_h, max_patches);

        let t1 = Instant::now();
        let resized_buf;
        let final_rgba: &[u8] = if dst_w == src_w && dst_h == src_h {
            rgba_slice
        } else {
            let src_img = ImageRef::new(src_w, src_h, rgba_slice, PixelType::U8x4)
                .context("failed to wrap source RGBA buffer")?;
            let mut dst_img = Image::new(dst_w, dst_h, PixelType::U8x4);
            let opts = ResizeOptions::new()
                .resize_alg(ResizeAlg::Convolution(FilterType::Bilinear));
            self.resizer
                .resize(&src_img, &mut dst_img, &opts)
                .context("SIMD resize failed")?;
            resized_buf = dst_img.into_vec();
            &resized_buf
        };
        let scale_ms = t1.elapsed().as_secs_f64() * 1000.0;

        let t2 = Instant::now();
        let (raw_bytes, mime) = encode_rgba(final_rgba, dst_w, dst_h, format)?;
        let b64 = BASE64.encode(&raw_bytes);
        let data_url = format!("data:{mime};base64,{b64}");
        let encode_ms = t2.elapsed().as_secs_f64() * 1000.0;

        let patches = patches_for_size(dst_w, dst_h);
        let mapper = CoordMapper {
            img_w: dst_w,
            img_h: dst_h,
            display: self.display,
        };

        Ok(CapturedFrame {
            data_url,
            raw_bytes,
            mime,
            src_w,
            src_h,
            img_w: dst_w,
            img_h: dst_h,
            patches,
            mapper,
            capture_ms,
            scale_ms,
            encode_ms,
            frame_seq,
            frame_hash,
        })
    }
}

enum Grabbed {
    Stream(Arc<RawFrame>),
    OneShot {
        w: u32,
        h: u32,
        rgba: Vec<u8>,
        hash: u64,
    },
}

pub fn encode_rgba(
    rgba: &[u8],
    width: u32,
    height: u32,
    format: ImageFormat,
) -> Result<(Vec<u8>, &'static str)> {
    let mut out = Vec::with_capacity((width * height / 4) as usize);
    match format {
        ImageFormat::Jpeg { quality } => {
            let mut rgb = Vec::with_capacity((width * height * 3) as usize);
            for px in rgba.as_chunks::<4>().0 {
                rgb.push(px[0]);
                rgb.push(px[1]);
                rgb.push(px[2]);
            }
            let encoder = JpegEncoder::new_with_quality(&mut out, quality);
            encoder
                .write_image(&rgb, width, height, ExtendedColorType::Rgb8)
                .context("JPEG encoding failed")?;
            Ok((out, "image/jpeg"))
        }
        ImageFormat::Png => {
            let encoder =
                PngEncoder::new_with_quality(&mut out, CompressionType::Fast, PngFilter::NoFilter);
            encoder
                .write_image(rgba, width, height, ExtendedColorType::Rgba8)
                .context("PNG encoding failed")?;
            Ok((out, "image/png"))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fits_1080p_1to1_at_2048_patches() {
        let (w, h) = compute_scaled_size(1920, 1080, 2048);
        assert_eq!((w, h), (1920, 1080));
        assert_eq!(patches_for_size(w, h), 2040);
    }

    #[test]
    fn scales_retina_to_768_cruising_budget() {
        let (w, h) = compute_scaled_size(3024, 1964, 768);
        assert!(w % 2 == 0 && h % 2 == 0);
        assert!(patches_for_size(w, h) <= 768);
        assert!(patches_for_size(w, h) >= 700);
    }

    #[test]
    fn scales_4k_to_2048_budget() {
        let (w, h) = compute_scaled_size(3840, 2160, 2048);
        assert_eq!((w, h), (1920, 1080));
        assert!(patches_for_size(w, h) <= 2048);
    }

    #[test]
    fn maps_image_coords_roundtrip() {
        let mapper = CoordMapper {
            img_w: 1024,
            img_h: 664,
            display: DisplayBounds {
                origin_x: 100.0,
                origin_y: 50.0,
                width: 1512.0,
                height: 982.0,
            },
        };
        let (x, y) = mapper.to_screen(512.0, 332.0);
        assert!((x - 856.0).abs() < 0.01);
        assert!((y - 541.0).abs() < 0.01);
        let (rx, ry) = mapper.to_image(x, y);
        assert!((rx - 512.0).abs() < 0.01);
        assert!((ry - 332.0).abs() < 0.01);
    }

    #[test]
    fn fast_hash_detects_pixel_change() {
        let a = vec![10_u8; 4096];
        let mut b = a.clone();
        b[64] = 200;
        assert_ne!(fast_frame_hash(&a), fast_frame_hash(&b));
    }
}
