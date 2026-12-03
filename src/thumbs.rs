//! Background hardware-accelerated keyframe thumbnail worker for seekbar hover previews.
//!
//! Spawns lazily on first seekbar hover with an isolated demuxer + `i915-rs` hardware
//! decoder (`zero_copy = false`), coalesces rapid hover events to always decode only the
//! latest hovered bucket, and downscales directly from NV12/P010/I420 (with HDR
//! tone-mapping and MP4 rotation support) into a tiny `<= 208x118` RGBA preview.

use crate::demux::{ColorInfo, ColorMatrix, ColorTransfer, TrackKind, open_demuxer};
use crate::video::{DecodePreference, PixelFormat, VideoFrame, create_video_decoder};
use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

const MAX_THUMB_W: u32 = 208;
const MAX_THUMB_H: u32 = 118;
const MAX_CACHE_ENTRIES: usize = 48;

#[derive(Debug, Clone)]
pub struct ThumbImage {
    pub bucket: i64,
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

struct Shared {
    pending_bucket: Option<i64>,
    latest_ready: Option<Arc<ThumbImage>>,
    shutdown: bool,
}

pub struct Thumbnailer {
    path: PathBuf,
    duration_secs: f64,
    bucket_step_secs: f64,
    pref: DecodePreference,
    render_node: Option<String>,
    wake: Arc<dyn Fn() + Send + Sync>,
    shared: Arc<(Mutex<Shared>, Condvar)>,
    worker: Option<JoinHandle<()>>,
    cache: HashMap<i64, Arc<ThumbImage>>,
    cache_order: VecDeque<i64>,
    last_requested: Option<i64>,
    failed: bool,
}

impl Thumbnailer {
    pub fn new(
        path: PathBuf,
        duration_secs: f64,
        pref: DecodePreference,
        render_node: Option<String>,
        wake: impl Fn() + Send + Sync + 'static,
    ) -> Self {
        let bucket_step_secs = (duration_secs / 120.0).clamp(0.5, 4.0);
        Self {
            path,
            duration_secs,
            bucket_step_secs,
            pref,
            render_node,
            wake: Arc::new(wake),
            shared: Arc::new((
                Mutex::new(Shared {
                    pending_bucket: None,
                    latest_ready: None,
                    shutdown: false,
                }),
                Condvar::new(),
            )),
            worker: None,
            cache: HashMap::new(),
            cache_order: VecDeque::new(),
            last_requested: None,
            failed: false,
        }
    }

    /// Pulls any newly completed thumbnail from the worker into the local cache.
    pub fn poll_ready(&mut self) -> bool {
        let ready = self
            .shared
            .0
            .lock()
            .ok()
            .and_then(|mut g| g.latest_ready.take());
        if let Some(img) = ready {
            let b = img.bucket;
            if !self.cache.contains_key(&b) {
                self.cache_order.push_back(b);
                while self.cache_order.len() > MAX_CACHE_ENTRIES {
                    if let Some(old) = self.cache_order.pop_front() {
                        self.cache.remove(&old);
                    }
                }
            }
            self.cache.insert(b, img);
            true
        } else {
            false
        }
    }

    /// Requests a preview thumbnail near `secs` and returns the exact cached thumbnail
    /// (or nearest cached neighbor within 2 buckets while decoding).
    pub fn get_or_request(&mut self, secs: f64) -> Option<Arc<ThumbImage>> {
        self.poll_ready();
        if self.failed || self.duration_secs <= 0.5 {
            return None;
        }
        let clamped = secs.clamp(0.0, self.duration_secs);
        let bucket = (clamped / self.bucket_step_secs).round() as i64;

        if let Some(hit) = self.cache.get(&bucket) {
            return Some(Arc::clone(hit));
        }

        if self.worker.is_none() {
            self.spawn_worker();
        }
        if self.last_requested != Some(bucket) {
            self.last_requested = Some(bucket);
            if let Ok(mut g) = self.shared.0.lock() {
                g.pending_bucket = Some(bucket);
                self.shared.1.notify_one();
            }
        }

        // Return nearest cached neighbor within ±2 buckets to keep scrubbing visually smooth
        for delta in [1i64, -1, 2, -2] {
            if let Some(near) = self.cache.get(&(bucket + delta)) {
                return Some(Arc::clone(near));
            }
        }
        None
    }

    fn spawn_worker(&mut self) {
        let path = self.path.clone();
        let step = self.bucket_step_secs;
        let pref = self.pref;
        let render_node = self.render_node.clone();
        let shared = Arc::clone(&self.shared);
        let wake = Arc::clone(&self.wake);

        let handle = thread::Builder::new()
            .name("rustymedia-thumbs".into())
            .spawn(move || {
                run_thumb_worker(path, step, pref, render_node, shared, wake);
            });
        match handle {
            Ok(h) => self.worker = Some(h),
            Err(e) => {
                log::warn!("Could not spawn thumbnail worker: {e}");
                self.failed = true;
            }
        }
    }
}

impl Drop for Thumbnailer {
    fn drop(&mut self) {
        if let Ok(mut g) = self.shared.0.lock() {
            g.shutdown = true;
            self.shared.1.notify_all();
        }
        if let Some(h) = self.worker.take() {
            let _ = h.join();
        }
    }
}

fn run_thumb_worker(
    path: PathBuf,
    bucket_step_secs: f64,
    pref: DecodePreference,
    render_node: Option<String>,
    shared: Arc<(Mutex<Shared>, Condvar)>,
    wake: Arc<dyn Fn() + Send + Sync>,
) {
    let Ok(mut demux) = open_demuxer(&path) else {
        return;
    };
    let Some(vtrack) = demux.info().video_tracks.first().cloned() else {
        return;
    };
    let Ok(mut decoder) = create_video_decoder(&vtrack, pref, render_node.as_deref(), false) else {
        return;
    };
    let video_track_id = vtrack.id;
    let color = vtrack.color;
    let rotation_deg = vtrack.rotation_deg;

    loop {
        let bucket = {
            let Ok(mut g) = shared.0.lock() else { return };
            while g.pending_bucket.is_none() && !g.shutdown {
                match shared.1.wait(g) {
                    Ok(guard) => g = guard,
                    Err(_) => return,
                }
            }
            if g.shutdown {
                return;
            }
            match g.pending_bucket.take() {
                Some(b) => b,
                None => continue,
            }
        };

        let target_ns = (bucket as f64 * bucket_step_secs * 1e9).max(0.0) as i64;
        if let Some(frame) = decode_single_preview_frame(
            demux.as_mut(),
            decoder.as_mut(),
            video_track_id,
            target_ns,
        ) {
            let thumb = downscale_frame_to_thumb(&frame, color, rotation_deg, bucket);
            if let Ok(mut g) = shared.0.lock() {
                g.latest_ready = Some(Arc::new(thumb));
            }
            wake();
        }
    }
}

/// Seeks to `target_ns` and decodes a single keyframe preview as quickly as possible.
fn decode_single_preview_frame(
    demux: &mut dyn crate::demux::Demuxer,
    decoder: &mut dyn crate::video::VideoDecoder,
    video_track_id: u32,
    target_ns: i64,
) -> Option<VideoFrame> {
    if demux.seek(target_ns).is_err() {
        return None;
    }
    let _ = decoder.reset();

    let mut seen_video = 0usize;
    let mut fed_keyframe = false;

    for _ in 0..512 {
        let pkt = match demux.next_packet() {
            Ok(Some(p)) => p,
            _ => break,
        };
        if pkt.kind != TrackKind::Video || pkt.track_id != video_track_id {
            continue;
        }
        seen_video += 1;
        // Skip non-keyframes right after seek unless the container didn't flag keyframes
        if !fed_keyframe && !pkt.is_keyframe && seen_video < 8 {
            continue;
        }
        if pkt.is_keyframe {
            fed_keyframe = true;
        }
        if let Ok(frames) = decoder.decode(&pkt) {
            if let Some(f) = frames.into_iter().next() {
                return Some(f);
            }
        }
        // If we fed a keyframe and DPB buffered it for reordering, flush immediately for 1-frame latency!
        if fed_keyframe && seen_video >= 1 {
            if let Ok(flushed) = decoder.flush() {
                if let Some(f) = flushed.into_iter().next() {
                    return Some(f);
                }
            }
        }
        if seen_video >= 32 {
            break;
        }
    }
    if let Ok(flushed) = decoder.flush() {
        return flushed.into_iter().next();
    }
    None
}

/// Direct YUV -> RGBA downscaler (preserving aspect ratio, color space, HDR tone-map, and rotation).
pub(crate) fn downscale_frame_to_thumb(
    frame: &VideoFrame,
    color: ColorInfo,
    rotation_deg: u16,
    bucket: i64,
) -> ThumbImage {
    let src_w = frame.width.max(1);
    let src_h = frame.height.max(1);
    let swapped = rotation_deg == 90 || rotation_deg == 270;
    let (disp_w, disp_h) = if swapped {
        (src_h, src_w)
    } else {
        (src_w, src_h)
    };

    let scale = (MAX_THUMB_W as f32 / disp_w as f32)
        .min(MAX_THUMB_H as f32 / disp_h as f32)
        .min(1.0);
    let out_w = ((disp_w as f32 * scale).round() as u32).max(16);
    let out_h = ((disp_h as f32 * scale).round() as u32).max(16);

    let matrix = match color.matrix {
        ColorMatrix::Bt2020 => 2,
        ColorMatrix::Bt709 => 1,
        ColorMatrix::Bt601 => 0,
        ColorMatrix::Auto => {
            if color.is_hdr() {
                2
            } else if src_h >= 720 {
                1
            } else {
                0
            }
        }
    };
    let is_pq = color.transfer == ColorTransfer::Pq;
    let is_hlg = color.transfer == ColorTransfer::Hlg;
    let full = color.full_range;

    let mut rgba = vec![255u8; (out_w * out_h * 4) as usize];

    for oy in 0..out_h {
        let v_norm = (oy as f32 + 0.5) / out_h as f32;
        for ox in 0..out_w {
            let u_norm = (ox as f32 + 0.5) / out_w as f32;
            let (su, sv) = match (rotation_deg / 90) % 4 {
                1 => (v_norm, 1.0 - u_norm),
                2 => (1.0 - u_norm, 1.0 - v_norm),
                3 => (1.0 - v_norm, u_norm),
                _ => (u_norm, v_norm),
            };
            let sx = ((su * src_w as f32) as usize).min(src_w as usize - 1);
            let sy = ((sv * src_h as f32) as usize).min(src_h as usize - 1);

            let (y_raw, u_raw, v_raw) = sample_yuv_norm(frame, sx, sy);
            let (y, u, v) = if full {
                (y_raw, u_raw - 128.0 / 255.0, v_raw - 128.0 / 255.0)
            } else {
                (
                    (y_raw - 16.0 / 255.0) * (255.0 / 219.0),
                    (u_raw - 128.0 / 255.0) * (255.0 / 224.0),
                    (v_raw - 128.0 / 255.0) * (255.0 / 224.0),
                )
            };

            let (mut r, mut g, mut b) = match matrix {
                2 => (
                    y + 1.4746 * v,
                    y - 0.164553 * u - 0.571353 * v,
                    y + 1.8814 * u,
                ),
                1 => (
                    y + 1.5748 * v,
                    y - 0.187324 * u - 0.468124 * v,
                    y + 1.8556 * u,
                ),
                _ => (
                    y + 1.402 * v,
                    y - 0.344136 * u - 0.714136 * v,
                    y + 1.772 * u,
                ),
            };

            if is_pq || is_hlg {
                let to_lin = |c: f32| -> f32 {
                    let c = c.clamp(0.0, 1.0);
                    if is_pq {
                        let p = c.powf(1.0 / 78.84375);
                        let num = (p - 0.8359375).max(0.0);
                        let den = (18.8515625 - 18.6875 * p).max(1e-6);
                        (num / den).powf(1.0 / 0.15930176) * (10000.0 / 203.0)
                    } else {
                        c * c * 4.0
                    }
                };
                let (lr, lg, lb) = (to_lin(r), to_lin(g), to_lin(b));
                let lum = (0.2126 * lr + 0.7152 * lg + 0.0722 * lb).max(1e-6);
                let lum_out = lum / (1.0 + lum);
                let s = lum_out / lum;
                r = (lr * s).clamp(0.0, 1.0).powf(1.0 / 2.2);
                g = (lg * s).clamp(0.0, 1.0).powf(1.0 / 2.2);
                b = (lb * s).clamp(0.0, 1.0).powf(1.0 / 2.2);
            }

            let dst = ((oy * out_w + ox) * 4) as usize;
            rgba[dst] = (r.clamp(0.0, 1.0) * 255.0) as u8;
            rgba[dst + 1] = (g.clamp(0.0, 1.0) * 255.0) as u8;
            rgba[dst + 2] = (b.clamp(0.0, 1.0) * 255.0) as u8;
        }
    }

    ThumbImage {
        bucket,
        width: out_w,
        height: out_h,
        rgba,
    }
}

#[inline]
fn sample_yuv_norm(frame: &VideoFrame, x: usize, y: usize) -> (f32, f32, f32) {
    match frame.format {
        PixelFormat::Nv12 => {
            let yi = y * frame.y_stride + x;
            let uvi = frame.u_offset + (y / 2) * frame.uv_stride + (x & !1);
            let yv = frame.data.get(yi).copied().unwrap_or(16) as f32 / 255.0;
            let uv = frame.data.get(uvi).copied().unwrap_or(128) as f32 / 255.0;
            let vv = frame.data.get(uvi + 1).copied().unwrap_or(128) as f32 / 255.0;
            (yv, uv, vv)
        }
        PixelFormat::P010 => {
            let yi = y * frame.y_stride + x * 2;
            let uvi = frame.u_offset + (y / 2) * frame.uv_stride + (x & !1) * 2;
            let y16 = if yi + 1 < frame.data.len() {
                u16::from_le_bytes([frame.data[yi], frame.data[yi + 1]])
            } else {
                16 << 8
            };
            let u16v = if uvi + 1 < frame.data.len() {
                u16::from_le_bytes([frame.data[uvi], frame.data[uvi + 1]])
            } else {
                128 << 8
            };
            let v16v = if uvi + 3 < frame.data.len() {
                u16::from_le_bytes([frame.data[uvi + 2], frame.data[uvi + 3]])
            } else {
                128 << 8
            };
            (
                y16 as f32 / 65535.0,
                u16v as f32 / 65535.0,
                v16v as f32 / 65535.0,
            )
        }
        PixelFormat::I420 => {
            let yi = y * frame.y_stride + x;
            let ui = frame.u_offset + (y / 2) * frame.uv_stride + x / 2;
            let vi = frame.v_offset + (y / 2) * frame.uv_stride + x / 2;
            let yv = frame.data.get(yi).copied().unwrap_or(16) as f32 / 255.0;
            let uv = frame.data.get(ui).copied().unwrap_or(128) as f32 / 255.0;
            let vv = frame.data.get(vi).copied().unwrap_or(128) as f32 / 255.0;
            (yv, uv, vv)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_downscale_nv12_and_rotation() {
        // 320x180 pure-white limited-range NV12 frame (Y=235, U=128, V=128)
        let w = 320u32;
        let h = 180u32;
        let mut data = vec![235u8; (w * h) as usize];
        data.resize((w * h + w * h / 2) as usize, 128u8);
        let frame = VideoFrame::from_nv12_or_p010(w, h, 8, data, 0, "test", false);

        let thumb = downscale_frame_to_thumb(&frame, ColorInfo::default(), 0, 5);
        assert!(thumb.width <= MAX_THUMB_W && thumb.height <= MAX_THUMB_H);
        assert!(thumb.width > thumb.height);
        assert!(thumb.rgba[0] >= 250 && thumb.rgba[1] >= 250 && thumb.rgba[2] >= 250);

        let rot90 = downscale_frame_to_thumb(&frame, ColorInfo::default(), 90, 5);
        assert!(rot90.height > rot90.width);
    }

    #[test]
    fn test_thumbnailer_real_file_if_present() {
        let sample = std::path::PathBuf::from(
            "/home/jurre/The.Simpsons.Yellow.Mirror.2026.1080p.DSNP.WEB-DL.DDP.5.1.H.264-STRiKES.mkv",
        );
        if !sample.is_file() {
            return;
        }
        let woke = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let w2 = Arc::clone(&woke);
        let mut th = Thumbnailer::new(
            sample,
            1578.0,
            DecodePreference::Auto,
            None,
            move || w2.store(true, std::sync::atomic::Ordering::Relaxed),
        );
        let t0 = std::time::Instant::now();
        let _ = th.get_or_request(300.0);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
        let mut img = None;
        while std::time::Instant::now() < deadline {
            if let Some(hit) = th.get_or_request(300.0) {
                img = Some(hit);
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        let cold_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let first = img.expect("first thumbnail should decode within 3s");
        assert!(first.width > 100 && first.height > 50);

        // Second request at a different timestamp (warm worker + warm i915-rs decoder)
        let t1 = std::time::Instant::now();
        let _ = th.get_or_request(900.0);
        let deadline2 = std::time::Instant::now() + std::time::Duration::from_secs(3);
        let mut img2 = None;
        while std::time::Instant::now() < deadline2 {
            if let Some(hit) = th.get_or_request(900.0) {
                if hit.bucket != first.bucket {
                    img2 = Some(hit);
                    break;
                }
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        let warm_ms = t1.elapsed().as_secs_f64() * 1000.0;
        let second = img2.expect("second thumbnail should decode within 3s");
        assert!(second.width == first.width && second.height == first.height);
        eprintln!(
            "HW thumbnail timing on 1080p Simpsons MKV: cold={cold_ms:.1}ms, warm={warm_ms:.1}ms ({}x{})",
            second.width, second.height
        );
    }
}
