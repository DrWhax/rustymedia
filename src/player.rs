//! Multi-threaded video/audio/subtitle playback engine with A/V synchronization and seeking.

use crate::audio::{AudioOutput, create_audio_decoder};
use crate::demux::{ChapterInfo, ColorInfo, MediaInfo, TrackKind, open_demuxer};
use crate::subtitles::{SubtitleCue, SubtitleTrack, discover_sidecar_subtitles};
use crate::video::{DecodePreference, PixelFormat, VideoFrame, create_video_decoder};
use anyhow::{Context, Result};
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

const MAX_VIDEO_QUEUE: usize = 12;
const PREROLL_FRAMES: usize = 4;
const MIN_AUDIO_QUEUE_MS: u64 = 150;
const MAX_AUDIO_QUEUE_MS: u64 = 500;

enum WorkerCmd {
    Seek(i64),
    SetAudioTrack(Option<usize>),
    SetSpeed(f32),
    StepOneFrame,
    Shutdown,
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct PlaybackStats {
    pub backend: String,
    pub is_hardware: bool,
    pub width: u32,
    pub height: u32,
    pub bit_depth: u8,
    pub pixel_format: PixelFormat,
    pub fps: f32,
    pub dropped_frames: u64,
    pub av_drift_ms: f64,
    pub audio_codec: Option<String>,
}

struct SharedState {
    video_queue: VecDeque<Arc<VideoFrame>>,
    recycle_pool: Vec<VideoFrame>,
    subtitles: Vec<SubtitleTrack>,
    eof: bool,
    last_error: Option<String>,
    backend_name: String,
    is_hardware: bool,
    audio_codec_name: Option<String>,
    seek_generation: u64,
}

pub struct Player {
    pub path: PathBuf,
    pub info: MediaInfo,
    pub active_audio_track: Option<usize>,
    pub active_subtitle_track: Option<usize>,
    pub subtitles_enabled: bool,
    pub subtitle_offset_ms: i64,
    pub subtitle_font_scale: f32,
    pub subtitle_bg_opacity: f32,
    /// User A/V sync offset in milliseconds (positive delays video relative to audio).
    pub av_sync_offset_ms: i64,
    /// Optional A-B loop bounds in seconds `(A, B)`.
    pub ab_loop: (Option<f64>, Option<f64>),

    paused: bool,
    preroll_buffering: bool,
    muted: bool,
    night_mode: bool,
    volume: f32,
    speed: f32,

    audio_out: Arc<AudioOutput>,
    shared: Arc<Mutex<SharedState>>,
    cmd_tx: Sender<WorkerCmd>,
    shutdown_flag: Arc<AtomicBool>,
    worker: Option<JoinHandle<()>>,

    // Playback clock & presentation state
    current_frame: Option<Arc<VideoFrame>>,
    frame_generation: u64,
    clock_base_ns: i64,
    clock_anchor: Instant,
    presented_times: VecDeque<Instant>,
    dropped_frames: u64,
    av_drift_ms: f64,
    eof_event: bool,
}

impl Player {
    pub fn open(
        path: &Path,
        extra_subtitle: Option<&Path>,
        pref: DecodePreference,
        render_node: Option<String>,
        zero_copy: bool,
    ) -> Result<Self> {
        let mut demux = open_demuxer(path)
            .with_context(|| format!("failed opening media {}", path.display()))?;
        let info = demux.info().clone();

        // Build subtitle track list: embedded tracks first, then auto-discovered sidecars, then explicit --sub
        let mut subtitles = Vec::new();
        let mut default_sub_idx: Option<usize> = None;

        for (i, st) in info.subtitle_tracks.iter().enumerate() {
            let mut track = SubtitleTrack::new_embedded(
                st.display_label(i),
                st.id,
                st.codec,
                &st.extradata,
            );
            if let Ok(Some(pkts)) = demux.preload_subtitles(st.id) {
                for p in &pkts {
                    track.push_packet(p);
                }
            }
            if st.default && default_sub_idx.is_none() {
                default_sub_idx = Some(subtitles.len());
            }
            subtitles.push(track);
        }

        for sidecar in discover_sidecar_subtitles(path) {
            match SubtitleTrack::from_file(&sidecar) {
                Ok(track) => {
                    if default_sub_idx.is_none() {
                        default_sub_idx = Some(subtitles.len());
                    }
                    subtitles.push(track);
                }
                Err(e) => log::warn!("Failed loading sidecar subtitle {}: {e}", sidecar.display()),
            }
        }

        if let Some(sub_path) = extra_subtitle {
            let track = SubtitleTrack::from_file(sub_path)?;
            default_sub_idx = Some(subtitles.len());
            subtitles.push(track);
        }

        if default_sub_idx.is_none() && !subtitles.is_empty() {
            default_sub_idx = Some(0);
        }

        let active_audio_track = if info.audio_tracks.is_empty() {
            None
        } else {
            Some(0)
        };

        let audio_out = Arc::new(AudioOutput::open());
        let has_video = !info.video_tracks.is_empty();
        // Hold audio paused during brief startup pre-roll so audio doesn't race ahead of H.264 DPB
        if has_video {
            audio_out.set_paused(true);
        }
        let shared = Arc::new(Mutex::new(SharedState {
            video_queue: VecDeque::with_capacity(MAX_VIDEO_QUEUE + 4),
            recycle_pool: Vec::with_capacity(8),
            subtitles,
            eof: false,
            last_error: None,
            backend_name: "Initializing...".to_string(),
            is_hardware: false,
            audio_codec_name: None,
            seek_generation: 0,
        }));

        let (cmd_tx, cmd_rx) = mpsc::channel();
        let shutdown_flag = Arc::new(AtomicBool::new(false));

        let w_shared = Arc::clone(&shared);
        let w_audio = Arc::clone(&audio_out);
        let w_shutdown = Arc::clone(&shutdown_flag);
        let w_info = info.clone();

        let worker = thread::Builder::new()
            .name("rustymedia-decode".into())
            .spawn(move || {
                decode_worker(
                    demux,
                    w_info,
                    active_audio_track,
                    pref,
                    render_node,
                    zero_copy,
                    w_audio,
                    w_shared,
                    cmd_rx,
                    w_shutdown,
                );
            })
            .context("failed spawning decode worker thread")?;

        Ok(Self {
            path: path.to_path_buf(),
            info,
            active_audio_track,
            active_subtitle_track: default_sub_idx,
            subtitles_enabled: true,
            subtitle_offset_ms: 0,
            subtitle_font_scale: 1.0,
            subtitle_bg_opacity: 0.65,
            av_sync_offset_ms: 0,
            ab_loop: (None, None),
            paused: false,
            preroll_buffering: has_video,
            muted: false,
            night_mode: false,
            volume: 1.0,
            speed: 1.0,
            audio_out,
            shared,
            cmd_tx,
            shutdown_flag,
            worker: Some(worker),
            current_frame: None,
            frame_generation: 0,
            clock_base_ns: 0,
            clock_anchor: Instant::now(),
            presented_times: VecDeque::with_capacity(120),
            dropped_frames: 0,
            av_drift_ms: 0.0,
            eof_event: false,
        })
    }

    pub fn load_external_subtitle(&mut self, path: &Path) -> Result<()> {
        let track = SubtitleTrack::from_file(path)?;
        if let Ok(mut st) = self.shared.lock() {
            let idx = st.subtitles.len();
            st.subtitles.push(track);
            self.active_subtitle_track = Some(idx);
            self.subtitles_enabled = true;
        }
        Ok(())
    }

    pub fn subtitle_track_labels(&self) -> Vec<String> {
        self.shared
            .lock()
            .map(|st| st.subtitles.iter().map(|t| t.label.clone()).collect())
            .unwrap_or_default()
    }

    pub fn active_subtitle_cues(&self) -> Vec<SubtitleCue> {
        if !self.subtitles_enabled {
            return Vec::new();
        }
        let Some(idx) = self.active_subtitle_track else {
            return Vec::new();
        };
        let t = self.position_ns();
        let Ok(st) = self.shared.lock() else {
            return Vec::new();
        };
        let Some(track) = st.subtitles.get(idx) else {
            return Vec::new();
        };
        track
            .active_cues(t, self.subtitle_offset_ms)
            .into_iter()
            .cloned()
            .collect()
    }

    pub fn duration_secs(&self) -> f64 {
        self.info
            .duration
            .map(|d| d.as_secs_f64())
            .unwrap_or(0.0)
    }

    pub fn video_color(&self) -> ColorInfo {
        self.info
            .video_tracks
            .first()
            .map(|v| v.color)
            .unwrap_or_default()
    }

    pub fn video_rotation_deg(&self) -> u16 {
        self.info
            .video_tracks
            .first()
            .map(|v| v.rotation_deg)
            .unwrap_or(0)
    }

    pub fn night_mode(&self) -> bool {
        self.night_mode
    }

    pub fn set_night_mode(&mut self, on: bool) {
        self.night_mode = on;
        self.audio_out.set_night_mode(on);
    }

    pub fn chapters(&self) -> &[ChapterInfo] {
        &self.info.chapters
    }

    pub fn chapter_at_secs(&self, secs: f64) -> Option<(usize, &ChapterInfo)> {
        if self.info.chapters.is_empty() {
            return None;
        }
        let target_ns = (secs * 1e9) as i64;
        let idx = self
            .info
            .chapters
            .partition_point(|c| c.start_ns <= target_ns)
            .saturating_sub(1);
        self.info.chapters.get(idx).map(|c| (idx, c))
    }

    pub fn next_chapter(&mut self) -> Option<String> {
        if self.info.chapters.is_empty() {
            return None;
        }
        let now_ns = self.position_ns() + 250_000_000;
        let next = self
            .info
            .chapters
            .iter()
            .find(|c| c.start_ns > now_ns)?;
        let start_s = next.start_ns as f64 / 1e9;
        let title = next.title.clone();
        self.seek_secs(start_s);
        Some(title)
    }

    pub fn prev_chapter(&mut self) -> Option<String> {
        if self.info.chapters.is_empty() {
            return None;
        }
        // Jump to previous chapter if within 2.5s of current chapter start, else restart current chapter
        let now_ns = self.position_ns();
        let cur_idx = self
            .info
            .chapters
            .partition_point(|c| c.start_ns <= now_ns)
            .saturating_sub(1);
        let cur = &self.info.chapters[cur_idx];
        let target_idx = if now_ns - cur.start_ns < 2_500_000_000 && cur_idx > 0 {
            cur_idx - 1
        } else {
            cur_idx
        };
        let target = &self.info.chapters[target_idx];
        let start_s = target.start_ns as f64 / 1e9;
        let title = target.title.clone();
        self.seek_secs(start_s);
        Some(title)
    }

    pub fn position_ns(&self) -> i64 {
        if self.paused || self.preroll_buffering {
            return self.clock_base_ns;
        }
        if self.active_audio_track.is_some() {
            if let Some(aclk) = self.audio_out.clock_pts_ns() {
                return aclk.max(0);
            }
        }
        let elapsed_ns = (self.clock_anchor.elapsed().as_secs_f64() * 1e9 * self.speed as f64) as i64;
        (self.clock_base_ns + elapsed_ns).max(0)
    }

    pub fn position_secs(&self) -> f64 {
        self.position_ns() as f64 / 1e9
    }

    pub fn is_paused(&self) -> bool {
        self.paused
    }

    pub fn toggle_pause(&mut self) {
        self.set_paused(!self.paused);
    }

    pub fn set_paused(&mut self, pause: bool) {
        if self.paused == pause {
            return;
        }
        if pause {
            self.clock_base_ns = self.position_ns();
            self.paused = true;
            self.audio_out.set_paused(true);
        } else {
            // If at EOF, restart from beginning on play
            if self.is_eof() {
                self.seek_secs(0.0);
            }
            self.eof_event = false;
            self.clock_anchor = Instant::now();
            self.paused = false;
            if !self.preroll_buffering {
                self.audio_out.set_paused(false);
            }
        }
    }

    pub fn is_muted(&self) -> bool {
        self.muted
    }

    pub fn toggle_mute(&mut self) {
        self.muted = !self.muted;
        self.audio_out.set_muted(self.muted);
    }

    pub fn volume(&self) -> f32 {
        self.volume
    }

    pub fn set_volume(&mut self, vol: f32) {
        self.volume = vol.clamp(0.0, 2.0);
        self.audio_out.set_volume(self.volume);
        if self.volume > 0.0 && self.muted {
            self.muted = false;
            self.audio_out.set_muted(false);
        }
    }

    pub fn speed(&self) -> f32 {
        self.speed
    }

    pub fn set_speed(&mut self, speed: f32) {
        let clamped = speed.clamp(0.25, 2.0);
        self.clock_base_ns = self.position_ns();
        self.clock_anchor = Instant::now();
        self.speed = clamped;
        self.audio_out.set_speed(clamped);
        let _ = self.cmd_tx.send(WorkerCmd::SetSpeed(clamped));
    }

    pub fn seek_secs(&mut self, secs: f64) {
        let max_s = self.duration_secs();
        let clamped = if max_s > 0.0 {
            secs.clamp(0.0, max_s)
        } else {
            secs.max(0.0)
        };
        let target_ns = (clamped * 1e9) as i64;
        self.eof_event = false;
        self.clock_base_ns = target_ns;
        self.clock_anchor = Instant::now();
        self.audio_out.clear();
        if !self.info.video_tracks.is_empty() {
            self.preroll_buffering = true;
            self.audio_out.set_paused(true);
        }
        if let Ok(mut st) = self.shared.lock() {
            while let Some(f) = st.video_queue.pop_front() {
                if let Ok(owned) = Arc::try_unwrap(f) {
                    if !owned.data.is_empty() && st.recycle_pool.len() < 8 {
                        st.recycle_pool.push(owned);
                    }
                }
            }
            st.eof = false;
            st.seek_generation += 1;
        }
        let _ = self.cmd_tx.send(WorkerCmd::Seek(target_ns));
    }

    pub fn seek_relative_secs(&mut self, delta: f64) {
        let cur = self.position_secs();
        self.seek_secs(cur + delta);
    }

    pub fn step_frame(&mut self) {
        if !self.paused {
            self.set_paused(true);
        }
        let _ = self.cmd_tx.send(WorkerCmd::StepOneFrame);
        if let Ok(mut st) = self.shared.lock() {
            if let Some(frame) = st.video_queue.pop_front() {
                self.clock_base_ns = frame.pts_ns;
                self.current_frame = Some(frame);
                self.frame_generation += 1;
            }
        }
    }

    pub fn select_audio_track(&mut self, idx: Option<usize>) {
        self.active_audio_track = idx;
        self.audio_out.clear();
        let _ = self.cmd_tx.send(WorkerCmd::SetAudioTrack(idx));
    }

    pub fn is_eof(&self) -> bool {
        self.shared
            .lock()
            .map(|st| st.eof && st.video_queue.is_empty())
            .unwrap_or(false)
    }

    /// Consumes a one-shot natural end-of-stream completion event for playlist auto-advance.
    pub fn take_eof_event(&mut self) -> bool {
        std::mem::take(&mut self.eof_event)
    }

    /// Computes how long the GUI should sleep before the next video frame is due.
    /// Returns `Duration::ZERO` when a frame is ready now, or a bounded wait so 24/30fps
    /// videos do not burn CPU/GPU repainting `egui` on every display vsync.
    pub fn next_repaint_delay(&self) -> Duration {
        if self.paused {
            if self.preroll_buffering {
                return Duration::from_millis(12);
            }
            return Duration::from_millis(120);
        }
        if self.preroll_buffering {
            return Duration::from_millis(4);
        }
        if self.info.video_tracks.is_empty() {
            return Duration::from_millis(100);
        }
        let clock_ns = self.position_ns();
        let next_pts = self
            .shared
            .lock()
            .ok()
            .and_then(|st| st.video_queue.front().map(|f| f.pts_ns));
        match next_pts {
            Some(pts) => {
                // Wake 2ms ahead of presentation target so frame lands cleanly on vsync
                let delta_ns = pts - clock_ns - 2_000_000;
                if delta_ns <= 0 {
                    Duration::ZERO
                } else {
                    let scaled = (delta_ns as f64 / self.speed.max(0.25) as f64) as u64;
                    Duration::from_nanos(scaled.clamp(1_000_000, 40_000_000))
                }
            }
            None => Duration::from_millis(8),
        }
    }

    pub fn last_error(&self) -> Option<String> {
        self.shared.lock().ok().and_then(|st| st.last_error.clone())
    }

    pub fn current_frame(&self) -> Option<(&Arc<VideoFrame>, u64)> {
        self.current_frame
            .as_ref()
            .map(|f| (f, self.frame_generation))
    }

    pub fn stats(&self) -> PlaybackStats {
        let now = Instant::now();
        let fps = if self.presented_times.len() >= 2 {
            let span = now
                .duration_since(*self.presented_times.front().unwrap())
                .as_secs_f32();
            if span > 0.05 {
                (self.presented_times.len() - 1) as f32 / span
            } else {
                0.0
            }
        } else {
            0.0
        };

        let (backend, is_hardware, audio_codec) = self
            .shared
            .lock()
            .map(|st| {
                (
                    st.backend_name.clone(),
                    st.is_hardware,
                    st.audio_codec_name.clone(),
                )
            })
            .unwrap_or_else(|_| ("Unknown".into(), false, None));

        let (width, height, bit_depth, pixel_format) = self
            .current_frame
            .as_ref()
            .map(|f| (f.width, f.height, f.bit_depth, f.format))
            .unwrap_or_else(|| {
                let vt = self.info.video_tracks.first();
                (
                    vt.map(|v| v.width).unwrap_or(0),
                    vt.map(|v| v.height).unwrap_or(0),
                    8,
                    PixelFormat::Nv12,
                )
            });

        PlaybackStats {
            backend,
            is_hardware,
            width,
            height,
            bit_depth,
            pixel_format,
            fps,
            dropped_frames: self.dropped_frames,
            av_drift_ms: self.av_drift_ms,
            audio_codec,
        }
    }

    /// Advance the video presentation queue against the master playback clock.
    /// Returns `true` if a new frame was presented.
    pub fn update(&mut self) -> bool {
        let now = Instant::now();
        while let Some(&t) = self.presented_times.front() {
            if now.duration_since(t) > Duration::from_secs(2) {
                self.presented_times.pop_front();
            } else {
                break;
            }
        }

        let mut presented = false;
        let Ok(mut st) = self.shared.lock() else {
            return false;
        };

        // Handle startup / seek pre-roll so audio & clock start smoothly once frames are ready
        if self.preroll_buffering {
            let ready = st.video_queue.len() >= PREROLL_FRAMES
                || (self.paused && !st.video_queue.is_empty())
                || st.eof;
            if !ready {
                return false;
            }
            if let Some(frame) = st.video_queue.pop_front() {
                self.clock_base_ns = frame.pts_ns.max(0);
                self.clock_anchor = now;
                self.preroll_buffering = false;
                if let Some(old) = self.current_frame.replace(frame) {
                    if let Ok(owned) = Arc::try_unwrap(old) {
                        if !owned.data.is_empty() && st.recycle_pool.len() < 8 {
                            st.recycle_pool.push(owned);
                        }
                    }
                }
                self.frame_generation += 1;
                self.presented_times.push_back(now);
                if !self.paused {
                    self.audio_out.set_paused(false);
                }
                return true;
            }
            self.preroll_buffering = false;
            if !self.paused {
                self.audio_out.set_paused(false);
            }
            return false;
        }

        // Always show the very first frame immediately (including after a seek while paused)
        if !self.info.video_tracks.is_empty() && self.current_frame.is_none() {
            if let Some(frame) = st.video_queue.pop_front() {
                if self.clock_base_ns == 0 && frame.pts_ns > 0 {
                    self.clock_base_ns = frame.pts_ns;
                    self.clock_anchor = now;
                }
                self.current_frame = Some(frame);
                self.frame_generation += 1;
                self.presented_times.push_back(now);
                return true;
            }
            return false;
        }

        if self.paused {
            // If a seek happened while paused, grab the seek preview frame
            if let Some(front) = st.video_queue.front() {
                if (front.pts_ns - self.clock_base_ns).abs() < 2_000_000_000
                    && self
                        .current_frame
                        .as_ref()
                        .is_none_or(|c| (c.pts_ns - self.clock_base_ns).abs() > 100_000_000)
                {
                    if let Some(frame) = st.video_queue.pop_front() {
                        if let Some(old) = self.current_frame.replace(frame) {
                            if let Ok(owned) = Arc::try_unwrap(old) {
                                if !owned.data.is_empty() && st.recycle_pool.len() < 8 {
                                    st.recycle_pool.push(owned);
                                }
                            }
                        }
                        self.frame_generation += 1;
                        return true;
                    }
                }
            }
            return false;
        }

        drop(st);
        let clock_ns = self.position_ns() - self.av_sync_offset_ms * 1_000_000;
        if let (Some(a), Some(b)) = self.ab_loop {
            if b > a + 0.1 && (self.position_ns() as f64 / 1e9) >= b {
                self.seek_secs(a);
                return false;
            }
        }
        let Ok(mut st) = self.shared.lock() else {
            return false;
        };

        let mut candidate: Option<Arc<VideoFrame>> = None;
        while let Some(front) = st.video_queue.front() {
            if front.pts_ns <= clock_ns + 4_000_000 {
                if let Some(dropped) = candidate.take() {
                    self.dropped_frames += 1;
                    if let Ok(owned) = Arc::try_unwrap(dropped) {
                        if !owned.data.is_empty() && st.recycle_pool.len() < 8 {
                            st.recycle_pool.push(owned);
                        }
                    }
                }
                candidate = st.video_queue.pop_front();
            } else {
                break;
            }
        }

        if let Some(frame) = candidate {
            self.av_drift_ms = (frame.pts_ns - clock_ns) as f64 / 1e6;
            if let Some(old) = self.current_frame.replace(frame) {
                if let Ok(owned) = Arc::try_unwrap(old) {
                    if !owned.data.is_empty() && st.recycle_pool.len() < 8 {
                        st.recycle_pool.push(owned);
                    }
                }
            }
            self.frame_generation += 1;
            self.presented_times.push_back(now);
            presented = true;
        }

        // Handle smooth end-of-stream pause
        if st.eof && st.video_queue.is_empty() && self.audio_out.queued_duration_ms() == 0 {
            self.clock_base_ns = self
                .info
                .duration
                .map(|d| d.as_nanos() as i64)
                .unwrap_or(clock_ns);
            self.paused = true;
            self.eof_event = true;
            self.audio_out.set_paused(true);
        }

        presented
    }
}

impl Drop for Player {
    fn drop(&mut self) {
        self.shutdown_flag.store(true, Ordering::Relaxed);
        let _ = self.cmd_tx.send(WorkerCmd::Shutdown);
        self.audio_out.clear();
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn decode_worker(
    mut demux: Box<dyn crate::demux::Demuxer>,
    info: MediaInfo,
    initial_audio_idx: Option<usize>,
    pref: DecodePreference,
    render_node: Option<String>,
    zero_copy: bool,
    audio_out: Arc<AudioOutput>,
    shared: Arc<Mutex<SharedState>>,
    cmd_rx: Receiver<WorkerCmd>,
    shutdown: Arc<AtomicBool>,
) {
    let primary_video = info.video_tracks.first().cloned();
    let video_track_id = primary_video.as_ref().map(|v| v.id);

    let mut video_dec = match primary_video.as_ref() {
        Some(vt) => match create_video_decoder(vt, pref, render_node.as_deref(), zero_copy) {
            Ok(dec) => {
                if let Ok(mut st) = shared.lock() {
                    st.backend_name = dec.backend_name().to_string();
                    st.is_hardware = dec.is_hardware();
                }
                Some(dec)
            }
            Err(e) => {
                log::error!("Video decoder init failed: {e}");
                if let Ok(mut st) = shared.lock() {
                    st.backend_name = "Unavailable".into();
                    st.last_error = Some(format!("Video decoder error: {e}"));
                }
                None
            }
        },
        None => {
            if let Ok(mut st) = shared.lock() {
                st.backend_name = "Audio Only".into();
            }
            None
        }
    };

    let mut active_audio_id: Option<u32> = initial_audio_idx
        .and_then(|i| info.audio_tracks.get(i))
        .map(|a| a.id);
    let mut audio_dec = initial_audio_idx
        .and_then(|i| info.audio_tracks.get(i))
        .and_then(|at| match create_audio_decoder(at) {
            Ok(d) => {
                if let Ok(mut st) = shared.lock() {
                    st.audio_codec_name = Some(d.codec_name());
                }
                Some(d)
            }
            Err(e) => {
                log::warn!("Audio decoder init failed for {}: {e}", at.codec);
                None
            }
        });

    let mut speed: f32 = 1.0;
    let mut seek_skip_until_ns: Option<i64> = None;
    let mut reached_eof = false;

    loop {
        if shutdown.load(Ordering::Relaxed) {
            break;
        }

        // Process pending control commands (coalescing multiple rapid seeks!)
        let mut pending_seek: Option<i64> = None;
        while let Ok(cmd) = cmd_rx.try_recv() {
            match cmd {
                WorkerCmd::Shutdown => return,
                WorkerCmd::Seek(ts) => pending_seek = Some(ts),
                WorkerCmd::SetSpeed(s) => speed = s,
                WorkerCmd::StepOneFrame => {}
                WorkerCmd::SetAudioTrack(idx_opt) => {
                    active_audio_id = idx_opt
                        .and_then(|i| info.audio_tracks.get(i))
                        .map(|a| a.id);
                    audio_dec = idx_opt
                        .and_then(|i| info.audio_tracks.get(i))
                        .and_then(|at| create_audio_decoder(at).ok());
                    if let Ok(mut st) = shared.lock() {
                        st.audio_codec_name = audio_dec.as_ref().map(|d| d.codec_name());
                    }
                    audio_out.clear();
                }
            }
        }

        if let Some(target_ns) = pending_seek {
            if let Err(e) = demux.seek(target_ns) {
                log::warn!("Seek failed: {e}");
            }
            if let Some(ref mut vdec) = video_dec {
                if let Err(e) = vdec.reset() {
                    log::warn!("Video decoder reset after seek failed: {e}");
                }
            }
            if let Some(ref mut adec) = audio_dec {
                adec.reset();
            }
            audio_out.clear();
            if let Ok(mut st) = shared.lock() {
                st.video_queue.clear();
                st.eof = false;
            }
            seek_skip_until_ns = Some(target_ns);
            reached_eof = false;
        }

        if reached_eof {
            thread::sleep(Duration::from_millis(15));
            continue;
        }

        // Return recycled frame buffers to the hardware decoder to avoid per-frame allocations
        if let Some(ref mut vdec) = video_dec {
            let recycled: Vec<VideoFrame> = shared
                .lock()
                .map(|mut st| std::mem::take(&mut st.recycle_pool))
                .unwrap_or_default();
            for frame in recycled {
                vdec.recycle_frame(frame);
            }
        }

        // Back-pressure so memory stays bounded while keeping audio fed
        let vq_len = shared
            .lock()
            .map(|st| st.video_queue.len())
            .unwrap_or(MAX_VIDEO_QUEUE);
        let aq_ms = if active_audio_id.is_some() && audio_out.is_active() {
            audio_out.queued_duration_ms()
        } else {
            MAX_AUDIO_QUEUE_MS
        };
        let video_full = video_dec.is_some() && vq_len >= MAX_VIDEO_QUEUE;
        let audio_enough =
            active_audio_id.is_none() || !audio_out.is_active() || aq_ms >= MIN_AUDIO_QUEUE_MS;
        let audio_full =
            active_audio_id.is_none() || !audio_out.is_active() || aq_ms >= MAX_AUDIO_QUEUE_MS;
        let should_pause = if video_dec.is_some() {
            (video_full && audio_enough) || vq_len >= MAX_VIDEO_QUEUE * 2
        } else {
            audio_full
        };
        if should_pause && seek_skip_until_ns.is_none() {
            thread::sleep(Duration::from_millis(4));
            continue;
        }

        match demux.next_packet() {
            Ok(Some(pkt)) => match pkt.kind {
                TrackKind::Video if Some(pkt.track_id) == video_track_id => {
                    if let Some(ref mut vdec) = video_dec {
                        match vdec.decode(&pkt) {
                            Ok(frames) => {
                                let mut push_frames = Vec::new();
                                for f in frames {
                                    if let Some(target) = seek_skip_until_ns {
                                        if f.pts_ns + 40_000_000 < target {
                                            continue;
                                        }
                                        seek_skip_until_ns = None;
                                    }
                                    push_frames.push(Arc::new(f));
                                }
                                if !push_frames.is_empty() {
                                    if let Ok(mut st) = shared.lock() {
                                        st.video_queue.extend(push_frames);
                                    }
                                }
                            }
                            Err(e) => {
                                log::warn!("Video decode error: {e}");
                            }
                        }
                    }
                }
                TrackKind::Audio if Some(pkt.track_id) == active_audio_id => {
                    if let Some(target) = seek_skip_until_ns {
                        if pkt.pts_ns + 50_000_000 < target {
                            continue;
                        }
                    }
                    if let Some(ref mut adec) = audio_dec {
                        if let Ok(Some(chunk)) = adec.decode(&pkt) {
                            if audio_out.is_active() {
                                audio_out.push_chunk(&chunk, speed);
                            }
                        }
                    }
                }
                TrackKind::Subtitle => {
                    if let Ok(mut st) = shared.lock() {
                        for track in &mut st.subtitles {
                            if track.source_track_id == Some(pkt.track_id) {
                                track.push_packet(&pkt);
                            }
                        }
                    }
                }
                _ => {}
            },
            Ok(None) => {
                // Flush remaining buffered video frames
                if let Some(ref mut vdec) = video_dec {
                    if let Ok(frames) = vdec.flush() {
                        if let Ok(mut st) = shared.lock() {
                            for f in frames {
                                st.video_queue.push_back(Arc::new(f));
                            }
                        }
                    }
                }
                seek_skip_until_ns = None;
                reached_eof = true;
                if let Ok(mut st) = shared.lock() {
                    st.eof = true;
                }
            }
            Err(e) => {
                log::error!("Demux error: {e}");
                reached_eof = true;
                if let Ok(mut st) = shared.lock() {
                    st.eof = true;
                    st.last_error = Some(format!("Read error: {e}"));
                }
            }
        }
    }
}
