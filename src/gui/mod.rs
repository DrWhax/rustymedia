//! Minimal monochrome `egui` / `eframe` video player GUI inspired by Fastiplayer.
//! Uses custom-drawn vector icons, hairline timeline/volume scrubbers, a left-docked
//! queue/playlist panel, GPU YUV shader rendering, and clean subtitle presentation.

pub mod video_gl;

use crate::config::AppState;
use crate::platform::{PlatformBridge, PlatformCmd, PlaybackSnapshot};
use crate::player::Player;
use crate::playlist::{Playlist, RepeatMode, is_subtitle_file};
use crate::subtitles::{SubAlignment, SubtitleCue};
use crate::thumbs::Thumbnailer;
use crate::video::DecodePreference;
use eframe::egui::{
    self, Align2, Color32, CornerRadius, FontId, Key, Pos2, Rect, Sense, Shape, Stroke, Vec2,
};
use eframe::egui_glow;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use video_gl::{VideoEq, VideoGlRenderer};

const BG_BAR: Color32 = Color32::from_rgba_premultiplied(6, 6, 6, 236);
const BG_PANEL: Color32 = Color32::from_rgb(16, 16, 16);
const BG_ROW_ACTIVE: Color32 = Color32::from_rgb(32, 32, 32);
const BG_ROW_HOVER: Color32 = Color32::from_rgb(24, 24, 24);
const BG_POPUP: Color32 = Color32::from_rgba_premultiplied(14, 14, 14, 245);
const BORDER_SUBTLE: Color32 = Color32::from_rgb(34, 34, 34);
const FG_PRIMARY: Color32 = Color32::from_rgb(236, 236, 236);
const FG_MUTED: Color32 = Color32::from_rgb(142, 142, 142);
const TRACK_BG: Color32 = Color32::from_rgb(56, 56, 56);
const QUEUE_PANEL_W: f32 = 285.0;

pub struct AppLaunchConfig {
    pub initial_files: Vec<PathBuf>,
    pub initial_subtitle: Option<PathBuf>,
    pub decode_pref: DecodePreference,
    pub render_node: Option<String>,
}

pub fn run_gui(cfg: AppLaunchConfig) -> anyhow::Result<()> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("RustyMedia")
            .with_inner_size([1280.0, 720.0])
            .with_min_inner_size([640.0, 360.0])
            .with_drag_and_drop(true),
        renderer: eframe::Renderer::Glow,
        ..Default::default()
    };

    eframe::run_native(
        "RustyMedia",
        options,
        Box::new(move |cc| Ok(Box::new(RustyMediaApp::new(cc, cfg)))),
    )
    .map_err(|e| anyhow::anyhow!("eframe error: {e}"))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ActivePopover {
    None,
    Settings,
    Subtitles,
    Info,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AspectMode {
    Fit,
    Fill,
    Ratio16x9,
    Ratio4x3,
    Ratio235,
}

impl AspectMode {
    fn next(self) -> Self {
        match self {
            Self::Fit => Self::Fill,
            Self::Fill => Self::Ratio16x9,
            Self::Ratio16x9 => Self::Ratio4x3,
            Self::Ratio4x3 => Self::Ratio235,
            Self::Ratio235 => Self::Fit,
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Fit => "Fit",
            Self::Fill => "Fill",
            Self::Ratio16x9 => "16:9",
            Self::Ratio4x3 => "4:3",
            Self::Ratio235 => "2.35:1",
        }
    }
}

struct RustyMediaApp {
    player: Option<Player>,
    playlist: Playlist,
    show_queue: bool,

    state: AppState,
    platform: PlatformBridge,
    egui_ctx: egui::Context,
    thumbnailer: Option<Thumbnailer>,
    thumb_tex: Option<(i64, egui::TextureHandle)>,
    pgs_tex: Option<(u64, egui::TextureHandle)>,
    cover_tex: Option<egui::TextureHandle>,
    cover_art_url: Option<String>,
    cover_art_dirty: bool,
    aspect_mode: AspectMode,
    manual_rotation_deg: u16,
    hq_scaling: bool,
    deinterlace: bool,
    video_eq: VideoEq,
    pending_screenshot: Option<PathBuf>,
    screenshot_result: Arc<Mutex<Option<Result<String, String>>>>,

    gl_renderer: Arc<Mutex<Option<VideoGlRenderer>>>,
    decode_pref: DecodePreference,
    render_node: Option<String>,

    status_toast: Option<(String, Instant)>,
    error_banner: Option<String>,
    popover: ActivePopover,
    fullscreen: bool,

    last_mouse_pos: Option<Pos2>,
    last_interaction: Instant,
    scrubbing: bool,
    scrub_secs: f64,
    last_live_seek: Instant,
}

impl RustyMediaApp {
    fn new(cc: &eframe::CreationContext<'_>, cfg: AppLaunchConfig) -> Self {
        let mut visuals = egui::Visuals::dark();
        visuals.window_fill = BG_POPUP;
        visuals.panel_fill = Color32::BLACK;
        visuals.window_stroke = Stroke::new(1.0, BORDER_SUBTLE);
        visuals.selection.bg_fill = Color32::from_rgb(55, 55, 55);
        visuals.selection.stroke = Stroke::new(1.0, Color32::WHITE);
        visuals.widgets.inactive.bg_fill = Color32::from_rgb(24, 24, 24);
        visuals.widgets.hovered.bg_fill = Color32::from_rgb(42, 42, 42);
        visuals.widgets.active.bg_fill = Color32::from_rgb(60, 60, 60);
        cc.egui_ctx.set_visuals(visuals);

        let gl_renderer = if let Some(gl) = &cc.gl {
            match VideoGlRenderer::new(gl) {
                Ok(r) => Arc::new(Mutex::new(Some(r))),
                Err(e) => {
                    log::error!("Failed initializing GL YUV renderer: {e}");
                    Arc::new(Mutex::new(None))
                }
            }
        } else {
            Arc::new(Mutex::new(None))
        };

        let saved_state = AppState::load();
        let mut playlist = Playlist::new();
        playlist.repeat = saved_state.repeat;
        playlist.shuffle = saved_state.shuffle;

        let hq_scaling = saved_state.hq_scaling;
        let wake_ctx = cc.egui_ctx.clone();
        let mut app = Self {
            player: None,
            playlist,
            show_queue: false,
            state: saved_state,
            platform: PlatformBridge::start(move || wake_ctx.request_repaint()),
            egui_ctx: cc.egui_ctx.clone(),
            thumbnailer: None,
            thumb_tex: None,
            pgs_tex: None,
            cover_tex: None,
            cover_art_url: None,
            cover_art_dirty: false,
            aspect_mode: AspectMode::Fit,
            manual_rotation_deg: 0,
            hq_scaling,
            deinterlace: false,
            video_eq: VideoEq::default(),
            pending_screenshot: None,
            screenshot_result: Arc::new(Mutex::new(None)),
            gl_renderer,
            decode_pref: cfg.decode_pref,
            render_node: cfg.render_node,
            status_toast: None,
            error_banner: None,
            popover: ActivePopover::None,
            fullscreen: false,
            last_mouse_pos: None,
            last_interaction: Instant::now(),
            scrubbing: false,
            scrub_secs: 0.0,
            last_live_seek: Instant::now(),
        };

        if !cfg.initial_files.is_empty() {
            let added = app.playlist.add_paths(&cfg.initial_files);
            if added > 0 {
                if added > 1 {
                    app.show_queue = true;
                }
                app.play_queue_index(0, cfg.initial_subtitle.as_deref(), true);
            }
        }
        app
    }

    fn toast(&mut self, msg: impl Into<String>) {
        self.status_toast = Some((msg.into(), Instant::now()));
    }

    fn save_active_position(&mut self) {
        if let Some(ref p) = self.player {
            let pos = p.position_secs();
            let dur = p.duration_secs();
            // Reset resume position if practically at the end
            let saved = if dur > 5.0 && pos + 3.0 >= dur {
                0.0
            } else {
                pos
            };
            self.playlist.save_current_position(saved);
            self.state.volume = p.volume();
            self.state.muted = p.is_muted();
            self.state.subtitle_enabled = p.subtitles_enabled;
            self.state.subtitle_font_scale = p.subtitle_font_scale;
            self.state.subtitle_bg_opacity = p.subtitle_bg_opacity;
            self.state.hq_scaling = self.hq_scaling;
            self.state.night_mode = p.night_mode();
            self.state.repeat = self.playlist.repeat;
            self.state.shuffle = self.playlist.shuffle;
            self.state.set_resume(&p.path, pos, dur);
            self.state.save();
        } else {
            self.state.hq_scaling = self.hq_scaling;
            self.state.repeat = self.playlist.repeat;
            self.state.shuffle = self.playlist.shuffle;
            self.state.save();
        }
    }

    fn play_queue_index(&mut self, idx: usize, sub: Option<&Path>, resume: bool) {
        self.save_active_position();
        let Some(item) = self.playlist.items.get(idx).cloned() else {
            return;
        };
        let prev_vol = self
            .player
            .as_ref()
            .map(|p| p.volume())
            .unwrap_or(self.state.volume);
        let prev_muted = self
            .player
            .as_ref()
            .map(|p| p.is_muted())
            .unwrap_or(self.state.muted);
        let prev_speed = self.player.as_ref().map(|p| p.speed()).unwrap_or(1.0);
        let sub_enabled = self
            .player
            .as_ref()
            .map(|p| p.subtitles_enabled)
            .unwrap_or(self.state.subtitle_enabled);
        let sub_scale = self
            .player
            .as_ref()
            .map(|p| p.subtitle_font_scale)
            .unwrap_or(self.state.subtitle_font_scale);
        let sub_bg = self
            .player
            .as_ref()
            .map(|p| p.subtitle_bg_opacity)
            .unwrap_or(self.state.subtitle_bg_opacity);

        let night_mode = self
            .player
            .as_ref()
            .map(|p| p.night_mode())
            .unwrap_or(self.state.night_mode);

        let zero_copy = self
            .gl_renderer
            .lock()
            .ok()
            .and_then(|g| g.as_ref().map(|r| r.supports_dmabuf()))
            .unwrap_or(false);

        match Player::open(
            &item.path,
            sub,
            self.decode_pref,
            self.render_node.clone(),
            zero_copy,
        ) {
            Ok(mut p) => {
                p.set_volume(prev_vol);
                if prev_muted {
                    p.toggle_mute();
                }
                if (prev_speed - 1.0).abs() > 0.01 {
                    p.set_speed(prev_speed);
                }
                p.subtitles_enabled = sub_enabled;
                p.subtitle_font_scale = sub_scale;
                p.subtitle_bg_opacity = sub_bg;
                p.set_night_mode(night_mode);
                self.manual_rotation_deg = 0;

                let resume_pos = if resume {
                    if item.last_position_secs > 1.0 {
                        Some(item.last_position_secs)
                    } else {
                        self.state.get_resume(&item.path)
                    }
                } else {
                    None
                };
                if let Some(pos_s) = resume_pos {
                    let dur_s = p.duration_secs();
                    if pos_s > 5.0 && (dur_s <= 0.0 || pos_s + 10.0 < dur_s) {
                        p.seek_secs(pos_s);
                        self.toast(format!("Resumed at {}", format_time(pos_s)));
                    }
                }

                let title = p.info.title.clone();
                let dur = p.info.duration.map(|d| d.as_secs_f64());
                self.deinterlace = p.info.video_tracks.first().is_some_and(|v| v.interlaced);
                self.cover_art_url =
                    crate::platform::write_cover_art_temp(p.info.cover_art.as_deref());
                self.cover_tex = None;
                self.cover_art_dirty = p.info.cover_art.is_some();
                self.thumb_tex = None;
                self.thumbnailer = if !p.info.video_tracks.is_empty() && p.duration_secs() > 1.0 {
                    let wake = self.egui_ctx.clone();
                    Some(Thumbnailer::new(
                        item.path.clone(),
                        p.duration_secs(),
                        self.decode_pref,
                        self.render_node.clone(),
                        move || wake.request_repaint(),
                    ))
                } else {
                    None
                };
                self.playlist.set_current(idx);
                self.playlist
                    .update_current_metadata(title.as_deref(), dur);

                self.player = Some(p);
                self.pgs_tex = None;
                self.error_banner = None;
                self.scrubbing = false;
                self.popover = ActivePopover::None;
                self.last_interaction = Instant::now();
            }
            Err(e) => {
                log::error!("Failed to open {}: {e}", item.path.display());
                self.error_banner = Some(format!("Could not open {}: {e}", item.title));
                self.playlist.set_current(idx);
            }
        }
    }

    fn play_next(&mut self, manual: bool) {
        if let Some(next) = self.playlist.next_index(manual) {
            let same = self.playlist.current == Some(next);
            if same {
                if let Some(ref mut p) = self.player {
                    p.seek_secs(0.0);
                    p.set_paused(false);
                }
            } else {
                self.play_queue_index(next, None, false);
            }
        }
    }

    fn play_prev(&mut self) {
        // Restart current item if more than 3s in, else go to previous queue entry
        if let Some(ref mut p) = self.player {
            if p.position_secs() > 3.0 && self.playlist.len() > 1 {
                p.seek_secs(0.0);
                return;
            }
        }
        if let Some(prev) = self.playlist.prev_index() {
            self.play_queue_index(prev, None, false);
        }
    }

    fn open_files_dialog(&mut self, append: bool) {
        let picked = rfd::FileDialog::new()
            .set_title(if append { "Add to Queue" } else { "Open File" })
            .add_filter(
                "Media & Playlists",
                &[
                    "mp4", "m4v", "mov", "mkv", "webm", "wmv", "asf", "ts", "m2ts", "mts", "mpg",
                    "mpeg", "vob", "avi", "flv", "ivf", "wav", "flac", "mp3", "ogg", "oga", "opus",
                    "m4a", "aac", "ac3", "eac3", "dts", "wma", "m3u", "m3u8",
                ],
            )
            .add_filter("All Files", &["*"])
            .pick_files();
        let Some(paths) = picked else { return };
        if paths.is_empty() {
            return;
        }
        if append {
            let was_empty = self.playlist.is_empty();
            let added = self.playlist.add_paths(&paths);
            if added > 0 {
                self.toast(format!("Added {added} to queue"));
                if was_empty {
                    self.play_queue_index(0, None, false);
                }
            }
        } else {
            self.playlist.clear();
            let added = self.playlist.add_paths(&paths);
            if added > 0 {
                if added > 1 {
                    self.show_queue = true;
                }
                self.play_queue_index(0, None, false);
            }
        }
    }

    fn add_folder_dialog(&mut self) {
        if let Some(dir) = rfd::FileDialog::new().set_title("Add Folder to Queue").pick_folder() {
            let was_empty = self.playlist.is_empty();
            let added = self.playlist.add_directory(&dir);
            if added > 0 {
                self.toast(format!("Added {added} videos"));
                if was_empty {
                    self.play_queue_index(0, None, false);
                }
            } else {
                self.toast("No supported videos in folder");
            }
        }
    }

    fn import_playlist_dialog(&mut self) {
        let picked = rfd::FileDialog::new()
            .set_title("Import Playlist")
            .add_filter("Playlists", &["m3u", "m3u8"])
            .add_filter("All Files", &["*"])
            .pick_file();
        if let Some(path) = picked {
            let was_empty = self.playlist.is_empty();
            match self.playlist.load_m3u(&path) {
                Ok(n) => {
                    self.toast(format!("Imported {n} items"));
                    if was_empty && n > 0 {
                        self.play_queue_index(0, None, false);
                    }
                }
                Err(e) => self.error_banner = Some(format!("Import error: {e}")),
            }
        }
    }

    fn export_playlist_dialog(&mut self) {
        if self.playlist.is_empty() {
            self.toast("Queue is empty");
            return;
        }
        let picked = rfd::FileDialog::new()
            .set_title("Save Playlist")
            .set_file_name("playlist.m3u8")
            .add_filter("M3U8 Playlist", &["m3u8", "m3u"])
            .save_file();
        if let Some(path) = picked {
            match self.playlist.save_m3u8(&path) {
                Ok(()) => self.toast("Playlist saved"),
                Err(e) => self.error_banner = Some(format!("Export error: {e}")),
            }
        }
    }

    fn open_subtitle_dialog(&mut self) {
        let picked = rfd::FileDialog::new()
            .set_title("Load Subtitles")
            .add_filter("Subtitles", &["srt", "vtt", "ass", "ssa", "sup", "idx"])
            .add_filter("All Files", &["*"])
            .pick_file();
        if let Some(path) = picked {
            if let Some(ref mut p) = self.player {
                match p.load_external_subtitle(&path) {
                    Ok(()) => {
                        let name = path
                            .file_name()
                            .and_then(|s| s.to_str())
                            .unwrap_or("Subtitles");
                        self.toast(format!("Subtitles: {name}"));
                    }
                    Err(e) => self.error_banner = Some(format!("Subtitle error: {e}")),
                }
            }
        }
    }

    fn handle_dropped_files(&mut self, ctx: &egui::Context, queue_rect: Option<Rect>) {
        let (dropped, hover_pos): (Vec<PathBuf>, Option<Pos2>) = ctx.input(|i| {
            let files = i
                .raw
                .dropped_files
                .iter()
                .map(|f| f.path().to_path_buf())
                .collect();
            (files, i.pointer.hover_pos())
        });
        if dropped.is_empty() {
            return;
        }

        let mut media_paths = Vec::new();
        for path in dropped {
            if is_subtitle_file(&path) {
                if let Some(ref mut p) = self.player {
                    match p.load_external_subtitle(&path) {
                        Ok(()) => self.toast(format!(
                            "Subtitles: {}",
                            path.file_name().and_then(|s| s.to_str()).unwrap_or("")
                        )),
                        Err(e) => self.error_banner = Some(format!("Subtitle error: {e}")),
                    }
                }
            } else {
                media_paths.push(path);
            }
        }

        if media_paths.is_empty() {
            return;
        }

        let dropped_on_queue = queue_rect
            .zip(hover_pos)
            .is_some_and(|(r, p)| r.contains(p));

        if dropped_on_queue {
            let was_empty = self.playlist.is_empty();
            let added = self.playlist.add_paths(&media_paths);
            if added > 0 {
                self.toast(format!("Added {added} to queue"));
                if was_empty {
                    self.play_queue_index(0, None, false);
                }
            }
        } else {
            self.playlist.clear();
            let added = self.playlist.add_paths(&media_paths);
            if added > 0 {
                if added > 1 {
                    self.show_queue = true;
                }
                self.play_queue_index(0, None, false);
            }
        }
    }

    fn handle_shortcuts(&mut self, ctx: &egui::Context, queue_rect: Option<Rect>) {
        let (shift, ctrl, scroll_y, hover_pos, pressed_keys): (
            bool,
            bool,
            f32,
            Option<Pos2>,
            Vec<Key>,
        ) = ctx.input(|i| {
            let mut keys = Vec::new();
            for ev in &i.events {
                if let egui::Event::Key {
                    key,
                    pressed: true,
                    ..
                } = ev
                {
                    keys.push(*key);
                }
            }
            (
                i.modifiers.shift,
                i.modifiers.ctrl,
                i.smooth_scroll_delta.y,
                i.pointer.hover_pos(),
                keys,
            )
        });

        // Mouse wheel adjusts volume when scrolling over the video area (not over queue or popover)
        let over_queue = queue_rect
            .zip(hover_pos)
            .is_some_and(|(r, p)| r.contains(p));
        if scroll_y.abs() > 1.0 && !over_queue && self.popover == ActivePopover::None {
            if let Some(ref mut p) = self.player {
                let step = if scroll_y > 0.0 { 0.05 } else { -0.05 };
                let v = (p.volume() + step).clamp(0.0, 2.0);
                p.set_volume(v);
                self.last_interaction = Instant::now();
                self.toast(format!("Volume {}%", (v * 100.0).round() as i32));
            }
        }

        for key in pressed_keys {
            self.last_interaction = Instant::now();
            match key {
                Key::Space => {
                    if let Some(ref mut p) = self.player {
                        p.toggle_pause();
                    }
                }
                Key::ArrowLeft => {
                    if ctrl {
                        if let Some(title) = self.player.as_mut().and_then(|p| p.prev_chapter()) {
                            self.toast(format!("Chapter: {title}"));
                        }
                    } else {
                        let delta = if shift { -30.0 } else { -5.0 };
                        if let Some(ref mut p) = self.player {
                            p.seek_relative_secs(delta);
                            self.toast(format!("{delta:+.0}s"));
                        }
                    }
                }
                Key::ArrowRight => {
                    if ctrl {
                        if let Some(title) = self.player.as_mut().and_then(|p| p.next_chapter()) {
                            self.toast(format!("Chapter: {title}"));
                        }
                    } else {
                        let delta = if shift { 30.0 } else { 5.0 };
                        if let Some(ref mut p) = self.player {
                            p.seek_relative_secs(delta);
                            self.toast(format!("{delta:+.0}s"));
                        }
                    }
                }
                Key::ArrowUp => {
                    if let Some(ref mut p) = self.player {
                        let v = (p.volume() + 0.05).min(2.0);
                        p.set_volume(v);
                        self.toast(format!("Volume {}%", (v * 100.0).round() as i32));
                    }
                }
                Key::ArrowDown => {
                    if let Some(ref mut p) = self.player {
                        let v = (p.volume() - 0.05).max(0.0);
                        p.set_volume(v);
                        self.toast(format!("Volume {}%", (v * 100.0).round() as i32));
                    }
                }
                Key::M => {
                    if let Some(ref mut p) = self.player {
                        p.toggle_mute();
                        let muted = p.is_muted();
                        self.toast(if muted { "Muted" } else { "Unmuted" });
                    }
                }
                Key::F => {
                    self.fullscreen = !self.fullscreen;
                    ctx.send_viewport_cmd(egui::ViewportCommand::Fullscreen(self.fullscreen));
                }
                Key::Escape => {
                    if self.popover != ActivePopover::None {
                        self.popover = ActivePopover::None;
                    } else if self.fullscreen {
                        self.fullscreen = false;
                        ctx.send_viewport_cmd(egui::ViewportCommand::Fullscreen(false));
                    }
                }
                Key::P => {
                    self.show_queue = !self.show_queue;
                }
                Key::N | Key::PageDown => {
                    self.play_next(true);
                }
                Key::PageUp => {
                    self.play_prev();
                }
                Key::C => {
                    if let Some(ref mut p) = self.player {
                        p.subtitles_enabled = !p.subtitles_enabled;
                        let en = p.subtitles_enabled;
                        self.toast(if en { "Subtitles on" } else { "Subtitles off" });
                    }
                }
                Key::S => {
                    if shift {
                        if self.player.is_some() {
                            self.pending_screenshot = Some(next_screenshot_path());
                        }
                    } else if let Some(ref mut p) = self.player {
                        p.subtitles_enabled = !p.subtitles_enabled;
                        let en = p.subtitles_enabled;
                        self.toast(if en { "Subtitles on" } else { "Subtitles off" });
                    }
                }
                Key::R => {
                    self.manual_rotation_deg = (self.manual_rotation_deg + 90) % 360;
                    let total = self
                        .player
                        .as_ref()
                        .map(|p| (p.video_rotation_deg() + self.manual_rotation_deg) % 360)
                        .unwrap_or(self.manual_rotation_deg);
                    self.toast(format!("Rotate {total}°"));
                }
                Key::G => {
                    if let Some(ref mut p) = self.player {
                        let now = p.position_secs();
                        let msg = match p.ab_loop {
                            (None, _) => {
                                p.ab_loop = (Some(now), None);
                                format!("Loop A: {}", format_time(now))
                            }
                            (Some(a), None) if now > a + 0.1 => {
                                p.ab_loop = (Some(a), Some(now));
                                format!("Loop {} – {}", format_time(a), format_time(now))
                            }
                            _ => {
                                p.ab_loop = (None, None);
                                "Loop cleared".into()
                            }
                        };
                        self.toast(msg);
                    }
                }
                Key::Z => {
                    if let Some(ref mut p) = self.player {
                        p.subtitle_offset_ms = (p.subtitle_offset_ms - 100).clamp(-10_000, 10_000);
                        let off = p.subtitle_offset_ms;
                        self.toast(format!("Subtitle delay {off:+} ms"));
                    }
                }
                Key::X => {
                    if let Some(ref mut p) = self.player {
                        p.subtitle_offset_ms = (p.subtitle_offset_ms + 100).clamp(-10_000, 10_000);
                        let off = p.subtitle_offset_ms;
                        self.toast(format!("Subtitle delay {off:+} ms"));
                    }
                }
                Key::V => {
                    if let Some(ref mut p) = self.player {
                        let labels = p.subtitle_track_labels();
                        if !labels.is_empty() {
                            let next = match p.active_subtitle_track {
                                None => Some(0),
                                Some(i) if i + 1 < labels.len() => Some(i + 1),
                                _ => None,
                            };
                            p.active_subtitle_track = next;
                            p.subtitles_enabled = next.is_some();
                            let msg = next
                                .map(|i| format!("Subtitles: {}", labels[i]))
                                .unwrap_or_else(|| "Subtitles off".into());
                            self.toast(msg);
                        }
                    }
                }
                Key::A => {
                    if shift {
                        self.aspect_mode = self.aspect_mode.next();
                        self.toast(format!("Aspect: {}", self.aspect_mode.label()));
                    } else if let Some(ref mut p) = self.player {
                        let count = p.info.audio_tracks.len();
                        if count > 0 {
                            let next = match p.active_audio_track {
                                None => Some(0),
                                Some(i) if i + 1 < count => Some(i + 1),
                                _ => Some(0),
                            };
                            p.select_audio_track(next);
                            if let Some(idx) = next {
                                let label = format_audio_label(idx, &p.info.audio_tracks[idx]);
                                self.toast(format!("Audio: {label}"));
                            }
                        }
                    }
                }
                Key::I => {
                    self.popover = if self.popover == ActivePopover::Info {
                        ActivePopover::None
                    } else {
                        ActivePopover::Info
                    };
                }
                Key::O => {
                    self.open_files_dialog(shift);
                }
                Key::Period => {
                    if let Some(ref mut p) = self.player {
                        p.step_frame();
                    }
                }
                Key::OpenBracket => {
                    if let Some(ref mut p) = self.player {
                        let s = (p.speed() - 0.25).max(0.25);
                        p.set_speed(s);
                        self.toast(format!("{s:.2}×"));
                    }
                }
                Key::CloseBracket => {
                    if let Some(ref mut p) = self.player {
                        let s = (p.speed() + 0.25).min(2.0);
                        p.set_speed(s);
                        self.toast(format!("{s:.2}×"));
                    }
                }
                Key::D => {
                    self.deinterlace = !self.deinterlace;
                    self.toast(if self.deinterlace {
                        "Deinterlace: On"
                    } else {
                        "Deinterlace: Off"
                    });
                }
                Key::L => {
                    self.playlist.repeat = self.playlist.repeat.next();
                    self.toast(self.playlist.repeat.label());
                }
                Key::Q => {
                    ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                }
                _ => {}
            }
        }
    }
}

impl eframe::App for RustyMediaApp {
    fn on_exit(&mut self, gl: Option<&eframe::glow::Context>) {
        self.save_active_position();
        self.thumbnailer = None;
        self.player = None;
        if let Some(gl) = gl {
            if let Ok(mut guard) = self.gl_renderer.lock() {
                if let Some(mut r) = guard.take() {
                    r.destroy(gl);
                }
            }
        }
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();

        // Poll MPRIS2 D-Bus commands (media keys, Noctalia/Waybar widgets, playerctl)
        for cmd in self.platform.poll_commands() {
            log::debug!("GUI handling MPRIS2 {cmd:?}");
            self.last_interaction = Instant::now();
            match cmd {
                PlatformCmd::Play => {
                    if let Some(ref mut p) = self.player {
                        p.set_paused(false);
                    }
                }
                PlatformCmd::Pause => {
                    if let Some(ref mut p) = self.player {
                        p.set_paused(true);
                    }
                }
                PlatformCmd::PlayPause => {
                    if let Some(ref mut p) = self.player {
                        p.toggle_pause();
                    }
                }
                PlatformCmd::Stop => {
                    self.save_active_position();
                    self.player = None;
                }
                PlatformCmd::Next => self.play_next(true),
                PlatformCmd::Previous => self.play_prev(),
                PlatformCmd::SeekOffsetSecs(delta) => {
                    if let Some(ref mut p) = self.player {
                        p.seek_relative_secs(delta);
                    }
                }
                PlatformCmd::SetPositionSecs(pos) => {
                    if let Some(ref mut p) = self.player {
                        p.seek_secs(pos);
                    }
                }
                PlatformCmd::SetVolume(vol) => {
                    if let Some(ref mut p) = self.player {
                        p.set_volume(vol);
                    }
                }
                PlatformCmd::OpenFiles(paths) => {
                    self.playlist.clear();
                    let added = self.playlist.add_paths(&paths);
                    if added > 0 {
                        if added > 1 {
                            self.show_queue = true;
                        }
                        self.play_queue_index(0, None, true);
                    }
                }
                PlatformCmd::EnqueueFiles(paths) => {
                    let was_empty = self.playlist.is_empty();
                    let added = self.playlist.add_paths(&paths);
                    if added > 0 {
                        self.toast(format!("Added {added} to queue"));
                        if was_empty {
                            self.play_queue_index(0, None, true);
                        }
                    }
                }
                PlatformCmd::Quit => {
                    ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                }
            }
        }

        let screenshot_res = self
            .screenshot_result
            .lock()
            .ok()
            .and_then(|mut guard| guard.take());
        if let Some(res) = screenshot_res {
            match res {
                Ok(name) => self.toast(format!("Saved {name}")),
                Err(e) => self.error_banner = Some(e),
            }
        }

        if let Some(pos) = ctx.input(|i| i.pointer.hover_pos()) {
            if self.last_mouse_pos != Some(pos) {
                self.last_mouse_pos = Some(pos);
                self.last_interaction = Instant::now();
            }
        }

        let top_h = 34.0;
        let bot_h = 84.0;

        let mut is_playing = false;
        let mut reached_eof = false;
        if let Some(ref mut p) = self.player {
            p.update();
            if p.take_eof_event() {
                reached_eof = true;
            }
            is_playing = !p.is_paused();
            if let Some(err) = p.last_error() {
                self.error_banner = Some(err);
            }
        }

        if reached_eof && !self.scrubbing {
            if let Some(next_idx) = self.playlist.next_index(false) {
                if self.playlist.current == Some(next_idx) {
                    if let Some(ref mut p) = self.player {
                        p.seek_secs(0.0);
                        p.set_paused(false);
                    }
                } else {
                    self.play_queue_index(next_idx, None, false);
                }
            }
        }

        // Sync live playback snapshot to session D-Bus (MPRIS2 + niri ScreenSaver idle inhibit)
        {
            let snap = if let Some(ref p) = self.player {
                let title = p
                    .info
                    .title
                    .clone()
                    .or_else(|| {
                        p.path
                            .file_stem()
                            .and_then(|s| s.to_str())
                            .map(|s| s.to_string())
                    })
                    .unwrap_or_default();
                PlaybackSnapshot {
                    status: if p.is_paused() { "Paused" } else { "Playing" },
                    title,
                    art_url: self.cover_art_url.clone(),
                    duration_us: (p.duration_secs() * 1e6) as i64,
                    position_us: (p.position_secs() * 1e6) as i64,
                    volume: if p.is_muted() { 0.0 } else { p.volume() as f64 },
                    rate: p.speed() as f64,
                    can_next: self.playlist.len() > 1,
                    can_prev: self.playlist.len() > 1,
                    can_seek: p.duration_secs() > 0.0,
                }
            } else {
                PlaybackSnapshot::default()
            };
            self.platform.update_state(snap);
        }

        let hud_visible = self.player.is_none()
            || !is_playing
            || self.scrubbing
            || self.show_queue
            || self.popover != ActivePopover::None
            || self.last_interaction.elapsed() < Duration::from_millis(2400);

        // Frame-driven repaint pacing: wake right before the next video frame PTS is due
        // rather than burning CPU/GPU repainting egui at 60-144Hz on 24fps content.
        if let Some(ref p) = self.player {
            let mut delay = p.next_repaint_delay();
            if self.scrubbing {
                delay = delay.min(Duration::from_millis(16));
            }
            if is_playing && hud_visible && self.popover == ActivePopover::None && !self.show_queue {
                let elapsed = self.last_interaction.elapsed();
                if elapsed < Duration::from_millis(2400) {
                    let until_hide = Duration::from_millis(2400) - elapsed;
                    delay = delay.min(until_hide.max(Duration::from_millis(16)));
                }
            }
            if let Some((_, when)) = self.status_toast {
                let rem = Duration::from_millis(1300).saturating_sub(when.elapsed());
                delay = delay.min(rem.max(Duration::from_millis(16)));
            }
            if delay.is_zero() {
                ctx.request_repaint();
            } else {
                ctx.request_repaint_after(delay);
            }
        }

        egui::CentralPanel::default()
            .frame(egui::Frame::NONE.fill(Color32::BLACK))
            .show(ui, |ui| {
                let full_rect = ui.max_rect();

                let queue_rect = if self.show_queue {
                    let q_bottom = if self.player.is_some() && hud_visible {
                        (full_rect.max.y - bot_h).max(full_rect.min.y + top_h + 1.0)
                    } else {
                        full_rect.max.y
                    };
                    Some(Rect::from_min_max(
                        Pos2::new(full_rect.min.x, full_rect.min.y + top_h),
                        Pos2::new(
                            (full_rect.min.x + QUEUE_PANEL_W).min(full_rect.max.x * 0.45),
                            q_bottom,
                        ),
                    ))
                } else {
                    None
                };

                self.handle_dropped_files(&ctx, queue_rect);
                self.handle_shortcuts(&ctx, queue_rect);

                let content_min_x = queue_rect.map(|r| r.max.x).unwrap_or(full_rect.min.x);

                if self.player.is_none() {
                    let empty_area = Rect::from_min_max(
                        Pos2::new(content_min_x, full_rect.min.y + top_h),
                        full_rect.max,
                    );
                    self.draw_empty_canvas(ui, empty_area);
                    if let Some(qr) = queue_rect {
                        self.draw_queue_panel(&ctx, qr);
                    }
                    self.draw_top_bar(&ctx, full_rect, top_h);
                    return;
                }

                // Video area sits to the right of the queue panel and between top/bottom bars when HUD is shown
                let canvas_rect = if hud_visible && !self.fullscreen {
                    Rect::from_min_max(
                        Pos2::new(content_min_x, full_rect.min.y + top_h),
                        Pos2::new(
                            full_rect.max.x,
                            (full_rect.max.y - bot_h).max(full_rect.min.y + top_h + 1.0),
                        ),
                    )
                } else {
                    Rect::from_min_max(
                        Pos2::new(content_min_x, full_rect.min.y),
                        full_rect.max,
                    )
                };

                let video_rect = self.draw_video_canvas(ui, canvas_rect);

                if let Some(ref p) = self.player {
                    let cues = p.active_subtitle_cues();
                    if !cues.is_empty() {
                        let sub_bounds = if hud_visible {
                            Rect::from_min_max(
                                Pos2::new(video_rect.min.x, video_rect.min.y),
                                Pos2::new(
                                    video_rect.max.x,
                                    video_rect.max.y.min(full_rect.max.y - bot_h - 6.0),
                                ),
                            )
                        } else {
                            video_rect
                        };
                        let font_scale = p.subtitle_font_scale;
                        let bg_opacity = p.subtitle_bg_opacity;
                        draw_bitmap_subtitles(&ctx, ui.painter(), video_rect, &cues, &mut self.pgs_tex);
                        draw_subtitles(ui.painter(), sub_bounds, &cues, font_scale, bg_opacity);
                    }
                }

                // Click / double-click on video canvas
                let click_rect = Rect::from_min_max(
                    Pos2::new(content_min_x, full_rect.min.y + top_h),
                    Pos2::new(
                        full_rect.max.x,
                        (full_rect.max.y - bot_h).max(full_rect.min.y + top_h + 1.0),
                    ),
                );
                let resp = ui.interact(
                    click_rect,
                    ui.scope_id().with("video_surface"),
                    Sense::click(),
                );
                if resp.double_clicked() {
                    self.fullscreen = !self.fullscreen;
                    ctx.send_viewport_cmd(egui::ViewportCommand::Fullscreen(self.fullscreen));
                } else if resp.clicked() {
                    if self.popover != ActivePopover::None {
                        self.popover = ActivePopover::None;
                    } else if let Some(ref mut p) = self.player {
                        p.toggle_pause();
                    }
                }

                if let Some(qr) = queue_rect {
                    self.draw_queue_panel(&ctx, qr);
                }

                if hud_visible {
                    self.draw_top_bar(&ctx, full_rect, top_h);
                    self.draw_bottom_bar(&ctx, full_rect, bot_h);
                }

                match self.popover {
                    ActivePopover::Settings => self.draw_settings_popover(&ctx, full_rect, top_h),
                    ActivePopover::Subtitles => self.draw_subtitles_popover(&ctx, full_rect, bot_h),
                    ActivePopover::Info => self.draw_info_popover(&ctx, full_rect, top_h),
                    ActivePopover::None => {}
                }

                if let Some((ref msg, when)) = self.status_toast {
                    if when.elapsed() < Duration::from_millis(1300) {
                        let toast_rect = Rect::from_min_max(
                            Pos2::new(content_min_x, full_rect.min.y),
                            full_rect.max,
                        );
                        draw_toast(ui.painter(), toast_rect, msg);
                    } else {
                        self.status_toast = None;
                    }
                }

                if let Some(ref err) = self.error_banner.clone() {
                    egui::Area::new(egui::Id::unique("error_banner"))
                        .fixed_pos(Pos2::new(content_min_x + 14.0, full_rect.min.y + top_h + 10.0))
                        .show(&ctx, |ui| {
                            egui::Frame::NONE
                                .fill(Color32::from_rgba_unmultiplied(40, 14, 14, 235))
                                .stroke(Stroke::new(1.0, Color32::from_rgb(120, 45, 45)))
                                .corner_radius(CornerRadius::same(6))
                                .inner_margin(egui::Margin::symmetric(10, 6))
                                .show(ui, |ui| {
                                    ui.horizontal(|ui| {
                                        ui.label(
                                            egui::RichText::new(err)
                                                .size(12.5)
                                                .color(Color32::from_rgb(245, 200, 200)),
                                        );
                                        if ui.small_button("×").clicked() {
                                            self.error_banner = None;
                                        }
                                    });
                                });
                        });
                }
            });
    }
}

impl RustyMediaApp {
    fn draw_empty_canvas(&mut self, ui: &mut egui::Ui, rect: Rect) {
        let center = rect.center();
        let painter = ui.painter();

        let icon_center = Pos2::new(center.x, center.y - 36.0);
        painter.circle_stroke(
            icon_center,
            28.0,
            Stroke::new(1.4, Color32::from_rgb(70, 70, 70)),
        );
        paint_play_triangle(
            painter,
            icon_center + Vec2::new(2.0, 0.0),
            10.0,
            Color32::from_rgb(140, 140, 140),
        );

        painter.text(
            Pos2::new(center.x, center.y + 12.0),
            Align2::CENTER_CENTER,
            "Drop files or a folder to play",
            FontId::proportional(15.0),
            FG_MUTED,
        );

        let btn_rect = Rect::from_center_size(
            Pos2::new(center.x, center.y + 52.0),
            Vec2::new(116.0, 32.0),
        );
        let resp = ui.interact(btn_rect, ui.scope_id().with("open_empty_btn"), Sense::click());
        let bg = if resp.hovered() {
            Color32::from_rgb(32, 32, 32)
        } else {
            Color32::from_rgb(16, 16, 16)
        };
        let border = if resp.hovered() {
            Color32::from_rgb(130, 130, 130)
        } else {
            Color32::from_rgb(56, 56, 56)
        };
        ui.painter().rect(
            btn_rect,
            CornerRadius::same(6),
            bg,
            Stroke::new(1.0, border),
            egui::StrokeKind::Inside,
        );
        ui.painter().text(
            btn_rect.center(),
            Align2::CENTER_CENTER,
            "Open files",
            FontId::proportional(13.0),
            FG_PRIMARY,
        );
        if resp.clicked() {
            self.open_files_dialog(false);
        }

        if let Some(ref err) = self.error_banner {
            ui.painter().text(
                Pos2::new(center.x, center.y + 94.0),
                Align2::CENTER_TOP,
                err,
                FontId::proportional(12.5),
                Color32::from_rgb(230, 110, 110),
            );
        }
    }

    fn draw_video_canvas(&mut self, ui: &mut egui::Ui, bounds: Rect) -> Rect {
        if self.cover_art_dirty {
            self.cover_art_dirty = false;
            if let Some(bytes) = self
                .player
                .as_ref()
                .and_then(|p| p.info.cover_art.as_deref())
            {
                if let Ok(img) = image::load_from_memory(bytes) {
                    let resized = if img.width() > 512 || img.height() > 512 {
                        img.resize(512, 512, image::imageops::FilterType::Triangle)
                    } else {
                        img
                    };
                    let rgba = resized.to_rgba8();
                    let size = [rgba.width() as usize, rgba.height() as usize];
                    let color_img = egui::ColorImage::from_rgba_unmultiplied(size, rgba.as_raw());
                    self.cover_tex = Some(ui.ctx().load_texture(
                        "cover_art",
                        color_img,
                        egui::TextureOptions::LINEAR,
                    ));
                }
            }
        }
        let Some(ref player) = self.player else {
            return bounds;
        };
        if player.info.video_tracks.is_empty() {
            // Minimal monochrome audio-only canvas (with embedded cover art when present)
            let p = ui.painter();
            let c = bounds.center();
            let title_y = if let Some(ref tex) = self.cover_tex {
                let sz = tex.resolution_vec2();
                let aspect = sz.x / sz.y.max(1.0);
                let max_dim = (bounds.height() * 0.45).clamp(140.0, 260.0);
                let (w, h) = if aspect >= 1.0 {
                    (max_dim, max_dim / aspect)
                } else {
                    (max_dim * aspect, max_dim)
                };
                let art_rect = Rect::from_center_size(
                    Pos2::new(c.x, c.y - 38.0),
                    Vec2::new(w, h),
                );
                p.image(
                    tex.id(),
                    art_rect,
                    Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                    Color32::WHITE,
                );
                p.rect_stroke(
                    art_rect,
                    CornerRadius::ZERO,
                    Stroke::new(1.0, BORDER_SUBTLE),
                    egui::StrokeKind::Outside,
                );
                art_rect.max.y + 18.0
            } else {
                p.circle_stroke(
                    Pos2::new(c.x, c.y - 34.0),
                    24.0,
                    Stroke::new(1.4, Color32::from_rgb(76, 76, 76)),
                );
                let nc = Pos2::new(c.x, c.y - 34.0);
                p.circle_filled(Pos2::new(nc.x - 4.0, nc.y + 6.0), 4.0, FG_PRIMARY);
                p.line_segment(
                    [Pos2::new(nc.x - 0.5, nc.y + 5.0), Pos2::new(nc.x - 0.5, nc.y - 9.0)],
                    Stroke::new(1.6, FG_PRIMARY),
                );
                p.line_segment(
                    [Pos2::new(nc.x - 0.5, nc.y - 9.0), Pos2::new(nc.x + 7.5, nc.y - 6.0)],
                    Stroke::new(2.0, FG_PRIMARY),
                );
                c.y + 8.0
            };

            let title = player
                .info
                .title
                .as_deref()
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .unwrap_or_else(|| {
                    player
                        .path
                        .file_stem()
                        .and_then(|s| s.to_str())
                        .unwrap_or("Audio")
                        .to_string()
                });
            p.text(
                Pos2::new(c.x, title_y),
                Align2::CENTER_TOP,
                truncate_str(&title, 60),
                FontId::proportional(16.0),
                FG_PRIMARY,
            );
            if let Some(at) = player.info.audio_tracks.first() {
                let meta = format!(
                    "{}  ·  {:.1} kHz  ·  {} ch",
                    at.codec,
                    at.sample_rate as f32 / 1000.0,
                    at.channels
                );
                p.text(
                    Pos2::new(c.x, title_y + 26.0),
                    Align2::CENTER_TOP,
                    meta,
                    FontId::monospace(11.5),
                    FG_MUTED,
                );
            }
            return bounds;
        }
        let Some((frame, generation)) = player.current_frame() else {
            return bounds;
        };

        let rotation_deg = (player.video_rotation_deg() + self.manual_rotation_deg) % 360;
        let swapped = rotation_deg == 90 || rotation_deg == 270;
        let (eff_w, eff_h) = if swapped {
            (frame.height, frame.width)
        } else {
            (frame.width, frame.height)
        };
        let natural_aspect = if eff_h > 0 {
            eff_w as f32 / eff_h as f32
        } else {
            16.0 / 9.0
        };
        let avail_aspect = bounds.width() / bounds.height().max(1.0);
        let target_aspect = match self.aspect_mode {
            AspectMode::Fit | AspectMode::Fill => natural_aspect,
            AspectMode::Ratio16x9 => 16.0 / 9.0,
            AspectMode::Ratio4x3 => 4.0 / 3.0,
            AspectMode::Ratio235 => 2.35,
        };
        let video_rect = if self.aspect_mode == AspectMode::Fill {
            if avail_aspect > target_aspect {
                let h = bounds.width() / target_aspect;
                Rect::from_center_size(bounds.center(), Vec2::new(bounds.width(), h))
            } else {
                let w = bounds.height() * target_aspect;
                Rect::from_center_size(bounds.center(), Vec2::new(w, bounds.height()))
            }
        } else if avail_aspect > target_aspect {
            let w = bounds.height() * target_aspect;
            Rect::from_center_size(bounds.center(), Vec2::new(w, bounds.height()))
        } else {
            let h = bounds.width() / target_aspect;
            Rect::from_center_size(bounds.center(), Vec2::new(bounds.width(), h))
        };

        let frame_arc = Arc::clone(frame);
        let color = player.video_color();
        let hq_scale = self.hq_scaling;
        let deinterlace = self.deinterlace;
        let video_eq = self.video_eq;
        let screenshot_path = self.pending_screenshot.take();
        let screenshot_result = Arc::clone(&self.screenshot_result);
        let gl_renderer = Arc::clone(&self.gl_renderer);
        let callback = egui::PaintCallback {
            rect: video_rect,
            callback: Arc::new(egui_glow::CallbackFn::new(move |info, painter| {
                let gl = painter.gl();
                if let Ok(mut guard) = gl_renderer.lock() {
                    if let Some(ref mut renderer) = *guard {
                        renderer.upload_if_needed(gl, &frame_arc, color, generation);
                        renderer.paint(gl, hq_scale, rotation_deg, video_eq, deinterlace);
                        if let Some(ref path) = screenshot_path {
                            let vp = info.viewport_in_pixels();
                            let res = video_gl::capture_viewport_png(
                                gl,
                                vp.left_px,
                                vp.from_bottom_px,
                                vp.width_px,
                                vp.height_px,
                                path,
                            )
                            .map(|()| {
                                path.file_name()
                                    .and_then(|s| s.to_str())
                                    .unwrap_or("screenshot.png")
                                    .to_string()
                            });
                            if let Ok(mut out) = screenshot_result.lock() {
                                *out = Some(res);
                            }
                        }
                    }
                }
            })),
        };
        ui.painter().add(callback);
        video_rect.intersect(bounds)
    }

    fn draw_queue_panel(&mut self, ctx: &egui::Context, rect: Rect) {
        let mut action_play: Option<usize> = None;
        let mut action_remove: Option<usize> = None;
        let mut action_up: Option<usize> = None;
        let mut action_down: Option<usize> = None;
        let mut want_add_files = false;
        let mut want_add_folder = false;
        let mut want_import = false;
        let mut want_export = false;
        let mut want_sort = false;
        let mut want_clear = false;
        let mut want_close = false;

        let total = self.playlist.len();
        let cur_idx = self.playlist.current;

        egui::Area::new(egui::Id::unique("queue_sidebar"))
            .fixed_pos(rect.min)
            .show(ctx, |ui| {
                let pnt = ui.painter();
                pnt.rect_filled(rect, 0.0, BG_PANEL);
                // Right border hairline
                pnt.line_segment(
                    [
                        Pos2::new(rect.max.x, rect.min.y),
                        Pos2::new(rect.max.x, rect.max.y),
                    ],
                    Stroke::new(1.0, BORDER_SUBTLE),
                );

                // Header row (height 34px)
                let hdr_y = rect.min.y + 17.0;
                pnt.text(
                    Pos2::new(rect.min.x + 12.0, hdr_y),
                    Align2::LEFT_CENTER,
                    "Queue",
                    FontId::proportional(13.5),
                    FG_PRIMARY,
                );
                let count_label = match cur_idx {
                    Some(c) if total > 0 => format!("{}/{total}", c + 1),
                    _ => format!("{total}"),
                };
                pnt.text(
                    Pos2::new(rect.max.x - 32.0, hdr_y),
                    Align2::RIGHT_CENTER,
                    count_label,
                    FontId::monospace(11.5),
                    FG_MUTED,
                );
                if icon_button(
                    ui,
                    "q_close",
                    Pos2::new(rect.max.x - 16.0, hdr_y),
                    22.0,
                    false,
                    "Close queue (P)",
                    |p, c, col| paint_close_icon(p, c, col),
                ) {
                    want_close = true;
                }
                ui.painter().line_segment(
                    [
                        Pos2::new(rect.min.x, rect.min.y + 34.0),
                        Pos2::new(rect.max.x, rect.min.y + 34.0),
                    ],
                    Stroke::new(1.0, BORDER_SUBTLE),
                );

                // Toolbar row (height 34px): Add files, Add folder, Sort, Import, Export ... Clear
                let tb_y = rect.min.y + 34.0 + 17.0;
                let mut tx = rect.min.x + 20.0;
                if icon_button(
                    ui,
                    "q_add_files",
                    Pos2::new(tx, tb_y),
                    24.0,
                    false,
                    "Add files (Shift+O)",
                    |p, c, col| paint_add_file_icon(p, c, col),
                ) {
                    want_add_files = true;
                }
                tx += 28.0;
                if icon_button(
                    ui,
                    "q_add_dir",
                    Pos2::new(tx, tb_y),
                    24.0,
                    false,
                    "Add folder",
                    |p, c, col| paint_folder_icon(p, c, col),
                ) {
                    want_add_folder = true;
                }
                tx += 28.0;
                if icon_button(
                    ui,
                    "q_sort",
                    Pos2::new(tx, tb_y),
                    24.0,
                    false,
                    "Sort by name",
                    |p, c, col| paint_sort_icon(p, c, col),
                ) {
                    want_sort = true;
                }
                tx += 28.0;
                if icon_button(
                    ui,
                    "q_import",
                    Pos2::new(tx, tb_y),
                    24.0,
                    false,
                    "Import M3U/M3U8",
                    |p, c, col| paint_tray_arrow_icon(p, c, col, true),
                ) {
                    want_import = true;
                }
                tx += 28.0;
                if icon_button(
                    ui,
                    "q_export",
                    Pos2::new(tx, tb_y),
                    24.0,
                    false,
                    "Export M3U8",
                    |p, c, col| paint_tray_arrow_icon(p, c, col, false),
                ) {
                    want_export = true;
                }

                if icon_button(
                    ui,
                    "q_clear",
                    Pos2::new(rect.max.x - 20.0, tb_y),
                    24.0,
                    false,
                    "Clear queue",
                    |p, c, col| paint_clear_icon(p, c, col),
                ) {
                    want_clear = true;
                }

                ui.painter().line_segment(
                    [
                        Pos2::new(rect.min.x, rect.min.y + 68.0),
                        Pos2::new(rect.max.x, rect.min.y + 68.0),
                    ],
                    Stroke::new(1.0, BORDER_SUBTLE),
                );

                // Scrollable queue item rows
                let list_rect = Rect::from_min_max(
                    Pos2::new(rect.min.x, rect.min.y + 69.0),
                    Pos2::new(rect.max.x - 1.0, rect.max.y),
                );

                ui.scope_builder(egui::UiBuilder::new().max_rect(list_rect), |ui| {
                    if self.playlist.is_empty() {
                        ui.painter().text(
                            Pos2::new(list_rect.center().x, list_rect.min.y + 44.0),
                            Align2::CENTER_CENTER,
                            "Queue is empty\nDrop files here to append",
                            FontId::proportional(12.0),
                            FG_MUTED,
                        );
                        return;
                    }

                    egui::ScrollArea::vertical()
                        .auto_shrink([false, false])
                        .show(ui, |ui| {
                            ui.spacing_mut().item_spacing.y = 0.0;
                            let items_snapshot = self.playlist.items.clone();
                            for (i, item) in items_snapshot.iter().enumerate() {
                                let is_cur = cur_idx == Some(i);
                                let row_h = 34.0;
                                let (row_rect, row_resp) = ui.allocate_exact_size(
                                    Vec2::new(list_rect.width(), row_h),
                                    Sense::click(),
                                );

                                let hover_pos = ui.ctx().input(|inp| inp.pointer.hover_pos());
                                let hovered = row_resp.hovered()
                                    || hover_pos.is_some_and(|p| row_rect.contains(p));

                                let bg = if is_cur {
                                    BG_ROW_ACTIVE
                                } else if hovered {
                                    BG_ROW_HOVER
                                } else {
                                    Color32::TRANSPARENT
                                };
                                if bg != Color32::TRANSPARENT {
                                    ui.painter().rect_filled(row_rect, 0.0, bg);
                                }
                                // Crisp white left accent bar on currently playing item
                                if is_cur {
                                    ui.painter().rect_filled(
                                        Rect::from_min_max(
                                            row_rect.min,
                                            Pos2::new(row_rect.min.x + 2.5, row_rect.max.y),
                                        ),
                                        0.0,
                                        Color32::WHITE,
                                    );
                                }
                                // Bottom hairline
                                ui.painter().line_segment(
                                    [
                                        Pos2::new(row_rect.min.x, row_rect.max.y),
                                        Pos2::new(row_rect.max.x, row_rect.max.y),
                                    ],
                                    Stroke::new(1.0, Color32::from_rgb(26, 26, 26)),
                                );

                                let cy = row_rect.center().y;
                                let text_col = if is_cur { Color32::WHITE } else { FG_MUTED };

                                // Track index
                                ui.painter().text(
                                    Pos2::new(row_rect.min.x + 10.0, cy),
                                    Align2::LEFT_CENTER,
                                    format!("{}.", i + 1),
                                    FontId::monospace(10.5),
                                    if is_cur { FG_PRIMARY } else { Color32::from_rgb(95, 95, 95) },
                                );

                                // Small play icon
                                paint_media_icon(
                                    ui.painter(),
                                    Pos2::new(row_rect.min.x + 36.0, cy),
                                    if is_cur { Color32::WHITE } else { Color32::from_rgb(95, 95, 95) },
                                );

                                // Title
                                let max_chars = if hovered { 18 } else { 24 };
                                ui.painter().text(
                                    Pos2::new(row_rect.min.x + 50.0, cy),
                                    Align2::LEFT_CENTER,
                                    truncate_str(&item.title, max_chars),
                                    FontId::proportional(12.0),
                                    text_col,
                                );

                                // Right side: hover reorder/remove controls OR duration
                                let mut clicked_action = false;
                                if hovered {
                                    if icon_button(
                                        ui,
                                        &format!("q_rm_{i}"),
                                        Pos2::new(row_rect.max.x - 14.0, cy),
                                        20.0,
                                        false,
                                        "Remove",
                                        |p, c, col| paint_close_icon(p, c, col),
                                    ) {
                                        action_remove = Some(i);
                                        clicked_action = true;
                                    }
                                    if i + 1 < total
                                        && icon_button(
                                            ui,
                                            &format!("q_dn_{i}"),
                                            Pos2::new(row_rect.max.x - 34.0, cy),
                                            20.0,
                                            false,
                                            "Move down",
                                            |p, c, col| paint_chevron_icon(p, c, col, false),
                                        )
                                    {
                                        action_down = Some(i);
                                        clicked_action = true;
                                    }
                                    if i > 0
                                        && icon_button(
                                            ui,
                                            &format!("q_up_{i}"),
                                            Pos2::new(row_rect.max.x - 54.0, cy),
                                            20.0,
                                            false,
                                            "Move up",
                                            |p, c, col| paint_chevron_icon(p, c, col, true),
                                        )
                                    {
                                        action_up = Some(i);
                                        clicked_action = true;
                                    }
                                } else if let Some(dur) = item.duration_secs {
                                    ui.painter().text(
                                        Pos2::new(row_rect.max.x - 10.0, cy),
                                        Align2::RIGHT_CENTER,
                                        format_time(dur),
                                        FontId::monospace(10.5),
                                        Color32::from_rgb(108, 108, 108),
                                    );
                                }

                                let over_actions = hovered
                                    && hover_pos.is_some_and(|p| p.x >= row_rect.max.x - 66.0);
                                if row_resp.clicked() && !clicked_action && !over_actions {
                                    action_play = Some(i);
                                }
                            }
                        });
                });
            });

        if want_close {
            self.show_queue = false;
        }
        if want_add_files {
            self.open_files_dialog(true);
        }
        if want_add_folder {
            self.add_folder_dialog();
        }
        if want_sort {
            self.playlist.sort_by_name();
            self.toast("Sorted queue");
        }
        if want_import {
            self.import_playlist_dialog();
        }
        if want_export {
            self.export_playlist_dialog();
        }
        if want_clear {
            self.playlist.clear();
            self.player = None;
            self.toast("Queue cleared");
        }
        if let Some(i) = action_up {
            self.playlist.move_up(i);
        }
        if let Some(i) = action_down {
            self.playlist.move_down(i);
        }
        if let Some(i) = action_remove {
            let removed_cur = self.playlist.remove(i);
            if removed_cur {
                if let Some(next_i) = self.playlist.current {
                    self.play_queue_index(next_i, None, false);
                } else {
                    self.player = None;
                }
            }
        }
        if let Some(i) = action_play {
            self.play_queue_index(i, None, true);
        }
    }

    fn draw_top_bar(&mut self, ctx: &egui::Context, full_rect: Rect, height: f32) {
        let title = self
            .player
            .as_ref()
            .and_then(|p| {
                p.info.title.clone().or_else(|| {
                    p.path
                        .file_name()
                        .and_then(|s| s.to_str())
                        .map(|s| s.to_string())
                })
            })
            .unwrap_or_else(|| "RustyMedia".to_string());

        let mut toggle_queue = false;
        let mut want_open = false;
        let mut toggle_settings = false;
        let mut toggle_info = false;

        egui::Area::new(egui::Id::unique("top_bar"))
            .fixed_pos(full_rect.min)
            .show(ctx, |ui| {
                let bar_rect =
                    Rect::from_min_size(full_rect.min, Vec2::new(full_rect.width(), height));
                let painter = ui.painter();
                painter.rect_filled(bar_rect, 0.0, BG_BAR);
                painter.line_segment(
                    [
                        Pos2::new(bar_rect.min.x, bar_rect.max.y),
                        Pos2::new(bar_rect.max.x, bar_rect.max.y),
                    ],
                    Stroke::new(1.0, BORDER_SUBTLE),
                );

                // Left icons matching Fastiplayer: Queue list | Settings | Open | Info
                let y_mid = bar_rect.center().y;
                let mut x = bar_rect.min.x + 18.0;

                if icon_button(
                    ui,
                    "top_queue",
                    Pos2::new(x, y_mid),
                    26.0,
                    self.show_queue,
                    "Queue (P)",
                    |p, c, col| paint_list_icon(p, c, col),
                ) {
                    toggle_queue = true;
                }
                x += 30.0;

                if icon_button(
                    ui,
                    "top_settings",
                    Pos2::new(x, y_mid),
                    26.0,
                    self.popover == ActivePopover::Settings,
                    "Playback & audio",
                    |p, c, col| paint_gear_icon(p, c, col),
                ) {
                    toggle_settings = true;
                }
                x += 30.0;

                if icon_button(
                    ui,
                    "top_open",
                    Pos2::new(x, y_mid),
                    26.0,
                    false,
                    "Open files (O)",
                    |p, c, col| paint_folder_icon(p, c, col),
                ) {
                    want_open = true;
                }
                x += 30.0;

                if self.player.is_some()
                    && icon_button(
                        ui,
                        "top_info",
                        Pos2::new(x, y_mid),
                        26.0,
                        self.popover == ActivePopover::Info,
                        "Media info (I)",
                        |p, c, col| paint_info_icon(p, c, col),
                    )
                {
                    toggle_info = true;
                }

                // Centered minimal title
                ui.painter().text(
                    bar_rect.center(),
                    Align2::CENTER_CENTER,
                    truncate_str(&title, 64),
                    FontId::proportional(13.0),
                    FG_PRIMARY,
                );
            });

        if toggle_queue {
            self.show_queue = !self.show_queue;
        }
        if want_open {
            self.open_files_dialog(false);
        }
        if toggle_settings {
            self.popover = if self.popover == ActivePopover::Settings {
                ActivePopover::None
            } else {
                ActivePopover::Settings
            };
        }
        if toggle_info {
            self.popover = if self.popover == ActivePopover::Info {
                ActivePopover::None
            } else {
                ActivePopover::Info
            };
        }
    }

    fn draw_bottom_bar(&mut self, ctx: &egui::Context, full_rect: Rect, height: f32) {
        let bar_rect = Rect::from_min_max(
            Pos2::new(full_rect.min.x, (full_rect.max.y - height).max(full_rect.min.y)),
            full_rect.max,
        );

        let mut want_toggle_queue = false;
        let mut want_prev = false;
        let mut want_next = false;
        let mut want_fullscreen = false;
        let mut toggle_subs_popover = false;
        let mut hover_preview: Option<(f32, f64, String)> = None;
        let multi_queue = self.playlist.len() > 1;

        egui::Area::new(egui::Id::unique("bottom_bar"))
            .fixed_pos(bar_rect.min)
            .show(ctx, |ui| {
                let painter = ui.painter();
                painter.rect_filled(bar_rect, 0.0, BG_BAR);
                painter.line_segment(
                    [
                        Pos2::new(bar_rect.min.x, bar_rect.min.y),
                        Pos2::new(bar_rect.max.x, bar_rect.min.y),
                    ],
                    Stroke::new(1.0, BORDER_SUBTLE),
                );

                let Some(ref mut p) = self.player else {
                    return;
                };

                let dur = p.duration_secs().max(0.01);
                let cur_pos = if self.scrubbing {
                    self.scrub_secs
                } else {
                    p.position_secs().clamp(0.0, dur)
                };

                // Row 1: Timestamps above timeline
                let pad_x = 16.0;
                let time_y = bar_rect.min.y + 13.0;
                ui.painter().text(
                    Pos2::new(bar_rect.min.x + pad_x, time_y),
                    Align2::LEFT_CENTER,
                    format_time(cur_pos),
                    FontId::monospace(11.0),
                    FG_MUTED,
                );
                ui.painter().text(
                    Pos2::new(bar_rect.max.x - pad_x, time_y),
                    Align2::RIGHT_CENTER,
                    format_time(dur),
                    FontId::monospace(11.0),
                    FG_MUTED,
                );

                // Row 2: Full-width crisp hairline timeline with live scrubbing
                let track_y = bar_rect.min.y + 28.0;
                let track_rect = Rect::from_min_max(
                    Pos2::new(bar_rect.min.x + pad_x, track_y - 8.0),
                    Pos2::new(bar_rect.max.x - pad_x, track_y + 8.0),
                );
                let scrub_resp = ui.interact(
                    track_rect,
                    ui.scope_id().with("timeline_scrub"),
                    Sense::click_and_drag(),
                );

                let frac = (cur_pos / dur).clamp(0.0, 1.0) as f32;
                let fill_x = egui::lerp(track_rect.min.x..=track_rect.max.x, frac);
                let track_h = if scrub_resp.hovered() || self.scrubbing {
                    3.5
                } else {
                    2.5
                };
                let pnt = ui.painter();
                pnt.rect_filled(
                    Rect::from_min_max(
                        Pos2::new(track_rect.min.x, track_y - track_h * 0.5),
                        Pos2::new(track_rect.max.x, track_y + track_h * 0.5),
                    ),
                    CornerRadius::same(2),
                    TRACK_BG,
                );
                pnt.rect_filled(
                    Rect::from_min_max(
                        Pos2::new(track_rect.min.x, track_y - track_h * 0.5),
                        Pos2::new(fill_x, track_y + track_h * 0.5),
                    ),
                    CornerRadius::same(2),
                    Color32::WHITE,
                );

                // Subtle chapter tick marks along the seek track
                if dur > 0.0 && !p.chapters().is_empty() {
                    for ch in p.chapters() {
                        let cf = (ch.start_ns as f64 / 1e9 / dur).clamp(0.0, 1.0) as f32;
                        if cf > 0.005 && cf < 0.995 {
                            let tx = track_rect.min.x + track_rect.width() * cf;
                            pnt.line_segment(
                                [Pos2::new(tx, track_y - 4.0), Pos2::new(tx, track_y + 4.0)],
                                Stroke::new(1.2, Color32::from_rgb(16, 16, 16)),
                            );
                        }
                    }
                }

                // Subtle A-B loop range highlight on the seek track
                if dur > 0.0 {
                    if let Some(a) = p.ab_loop.0 {
                        let ax = track_rect.min.x
                            + track_rect.width() * ((a / dur).clamp(0.0, 1.0) as f32);
                        pnt.line_segment(
                            [Pos2::new(ax, track_y - 5.5), Pos2::new(ax, track_y + 5.5)],
                            Stroke::new(1.5, Color32::from_rgb(220, 220, 220)),
                        );
                        if let Some(b) = p.ab_loop.1 {
                            let bx = track_rect.min.x
                                + track_rect.width() * ((b / dur).clamp(0.0, 1.0) as f32);
                            pnt.line_segment(
                                [Pos2::new(bx, track_y - 5.5), Pos2::new(bx, track_y + 5.5)],
                                Stroke::new(1.5, Color32::from_rgb(220, 220, 220)),
                            );
                        }
                    }
                }

                let thumb_r = if scrub_resp.hovered() || self.scrubbing {
                    6.0
                } else {
                    4.8
                };
                pnt.circle_filled(Pos2::new(fill_x, track_y), thumb_r, Color32::WHITE);

                // Hover / scrub preview coordinates + chapter hint (rendered above bottom bar)
                let preview_ptr = if self.scrubbing {
                    scrub_resp.interact_pointer_pos().or(scrub_resp.hover_pos())
                } else {
                    scrub_resp.hover_pos()
                };
                if let Some(hover) = preview_ptr {
                    let hfrac = ((hover.x - track_rect.min.x) / track_rect.width().max(1.0))
                        .clamp(0.0, 1.0) as f64;
                    let hsecs = hfrac * dur;
                    let hint = if let Some((_, ch)) = p.chapter_at_secs(hsecs) {
                        format!("{}  ·  {}", format_time(hsecs), truncate_str(&ch.title, 26))
                    } else {
                        format_time(hsecs)
                    };
                    hover_preview = Some((hover.x, hsecs, hint));
                }

                if scrub_resp.drag_started() || scrub_resp.clicked() {
                    if let Some(ptr) = scrub_resp.interact_pointer_pos() {
                        let f = ((ptr.x - track_rect.min.x) / track_rect.width().max(1.0))
                            .clamp(0.0, 1.0) as f64;
                        self.scrubbing = true;
                        self.scrub_secs = f * dur;
                        p.seek_secs(self.scrub_secs);
                        self.last_live_seek = Instant::now();
                    }
                }
                if scrub_resp.dragged() {
                    if let Some(ptr) = scrub_resp.interact_pointer_pos() {
                        let f = ((ptr.x - track_rect.min.x) / track_rect.width().max(1.0))
                            .clamp(0.0, 1.0) as f64;
                        self.scrub_secs = f * dur;
                        if self.last_live_seek.elapsed() > Duration::from_millis(65) {
                            p.seek_secs(self.scrub_secs);
                            self.last_live_seek = Instant::now();
                        }
                    }
                }
                if scrub_resp.drag_stopped() {
                    p.seek_secs(self.scrub_secs);
                    self.scrubbing = false;
                }

                // Row 3: Minimal monochrome vector controls
                let ctrl_y = bar_rect.min.y + 58.0;

                // Left cluster: Queue toggle | Speaker + thin hairline volume bar
                let mut lx = bar_rect.min.x + 24.0;
                if icon_button(
                    ui,
                    "bot_queue",
                    Pos2::new(lx, ctrl_y),
                    26.0,
                    self.show_queue,
                    "Toggle queue (P)",
                    |p, c, col| paint_media_icon(p, c, col),
                ) {
                    want_toggle_queue = true;
                }
                lx += 19.0;
                ui.painter().line_segment(
                    [Pos2::new(lx, ctrl_y - 8.0), Pos2::new(lx, ctrl_y + 8.0)],
                    Stroke::new(1.0, BORDER_SUBTLE),
                );
                lx += 19.0;

                let muted = p.is_muted() || p.volume() <= 0.001;
                if icon_button(
                    ui,
                    "bot_mute",
                    Pos2::new(lx, ctrl_y),
                    26.0,
                    false,
                    "Mute (M)",
                    |p, c, col| paint_speaker_icon(p, c, col, muted),
                ) {
                    p.toggle_mute();
                }
                lx += 20.0;

                let vol_w = 80.0;
                let vol_rect = Rect::from_min_max(
                    Pos2::new(lx, ctrl_y - 10.0),
                    Pos2::new(lx + vol_w, ctrl_y + 10.0),
                );
                let vol_resp = ui.interact(
                    vol_rect,
                    ui.scope_id().with("vol_bar"),
                    Sense::click_and_drag(),
                );
                if vol_resp.clicked() || vol_resp.dragged() {
                    if let Some(ptr) = vol_resp.interact_pointer_pos() {
                        let raw = ((ptr.x - vol_rect.min.x) / vol_rect.width()).clamp(0.0, 1.0) * 2.0;
                        let vf = if (raw - 1.0).abs() < 0.04 { 1.0 } else { raw };
                        p.set_volume(vf);
                    }
                }
                let cur_vol = if p.is_muted() {
                    0.0
                } else {
                    p.volume().clamp(0.0, 2.0)
                };
                let vfrac = cur_vol * 0.5;
                let vx = egui::lerp(vol_rect.min.x..=vol_rect.max.x, vfrac);
                let mid_x = vol_rect.center().x;
                let vp = ui.painter();
                vp.line_segment(
                    [Pos2::new(vol_rect.min.x, ctrl_y), Pos2::new(vol_rect.max.x, ctrl_y)],
                    Stroke::new(2.0, TRACK_BG),
                );
                // Subtle 100% nominal notch at midpoint (right half is 100–200% soft-clipped boost)
                vp.line_segment(
                    [Pos2::new(mid_x, ctrl_y - 3.5), Pos2::new(mid_x, ctrl_y + 3.5)],
                    Stroke::new(1.0, Color32::from_rgb(110, 110, 110)),
                );
                vp.line_segment(
                    [Pos2::new(vol_rect.min.x, ctrl_y), Pos2::new(vx, ctrl_y)],
                    Stroke::new(2.0, Color32::WHITE),
                );
                vp.circle_filled(
                    Pos2::new(vx, ctrl_y),
                    if vol_resp.hovered() || vol_resp.dragged() { 4.8 } else { 3.8 },
                    Color32::WHITE,
                );
                if cur_vol > 1.01 {
                    vp.text(
                        Pos2::new(vol_rect.max.x + 7.0, ctrl_y),
                        Align2::LEFT_CENTER,
                        format!("{}%", (cur_vol * 100.0).round() as i32),
                        FontId::monospace(10.0),
                        FG_MUTED,
                    );
                }

                // Center cluster: Shuffle | Prev | Circle Play/Pause | Next | Repeat
                let cx = bar_rect.center().x;

                if icon_button(
                    ui,
                    "bot_shuffle",
                    Pos2::new(cx - 88.0, ctrl_y),
                    26.0,
                    self.playlist.shuffle,
                    "Shuffle",
                    |p, c, col| paint_shuffle_icon(p, c, col),
                ) {
                    self.playlist.shuffle = !self.playlist.shuffle;
                }

                if icon_button(
                    ui,
                    "bot_back",
                    Pos2::new(cx - 46.0, ctrl_y),
                    28.0,
                    false,
                    if multi_queue {
                        "Previous (PgUp)"
                    } else {
                        "Back 5s (Left)"
                    },
                    |p, c, col| paint_skip_icon(p, c, col, false),
                ) {
                    if multi_queue {
                        want_prev = true;
                    } else {
                        p.seek_relative_secs(-5.0);
                    }
                }

                // Signature circular Play/Pause button
                let play_rect = Rect::from_center_size(Pos2::new(cx, ctrl_y), Vec2::splat(38.0));
                let play_resp = ui
                    .interact(play_rect, ui.scope_id().with("play_btn"), Sense::click())
                    .on_hover_text("Play / Pause (Space)");
                let play_col = if play_resp.hovered() {
                    Color32::WHITE
                } else {
                    FG_PRIMARY
                };
                let pp = ui.painter();
                if play_resp.hovered() {
                    pp.circle_filled(
                        play_rect.center(),
                        18.0,
                        Color32::from_rgba_unmultiplied(255, 255, 255, 18),
                    );
                }
                pp.circle_stroke(play_rect.center(), 18.0, Stroke::new(1.3, play_col));
                if p.is_paused() {
                    paint_play_triangle(
                        pp,
                        play_rect.center() + Vec2::new(1.5, 0.0),
                        6.5,
                        play_col,
                    );
                } else {
                    paint_pause_bars(pp, play_rect.center(), 6.5, play_col);
                }
                if play_resp.clicked() {
                    p.toggle_pause();
                }

                if icon_button(
                    ui,
                    "bot_fwd",
                    Pos2::new(cx + 46.0, ctrl_y),
                    28.0,
                    false,
                    if multi_queue {
                        "Next (N)"
                    } else {
                        "Forward 5s (Right)"
                    },
                    |p, c, col| paint_skip_icon(p, c, col, true),
                ) {
                    if multi_queue {
                        want_next = true;
                    } else {
                        p.seek_relative_secs(5.0);
                    }
                }

                let rep = self.playlist.repeat;
                if icon_button(
                    ui,
                    "bot_loop",
                    Pos2::new(cx + 88.0, ctrl_y),
                    26.0,
                    rep != RepeatMode::Off,
                    rep.label(),
                    |p, c, col| paint_loop_icon(p, c, col, rep == RepeatMode::One),
                ) {
                    self.playlist.repeat = self.playlist.repeat.next();
                }

                // Right cluster: CC | Fullscreen
                let mut rx = bar_rect.max.x - 24.0;
                if icon_button(
                    ui,
                    "bot_fs",
                    Pos2::new(rx, ctrl_y),
                    28.0,
                    false,
                    "Fullscreen (F)",
                    |p, c, col| paint_fullscreen_icon(p, c, col, self.fullscreen),
                ) {
                    want_fullscreen = true;
                }
                rx -= 34.0;

                let subs_active = p.subtitles_enabled && p.active_subtitle_track.is_some();
                if icon_button(
                    ui,
                    "bot_cc",
                    Pos2::new(rx, ctrl_y),
                    28.0,
                    subs_active || self.popover == ActivePopover::Subtitles,
                    "Subtitles (C)",
                    |p, c, col| paint_cc_icon(p, c, col, subs_active),
                ) {
                    toggle_subs_popover = true;
                }
            });

        if let Some((hover_x, hsecs, hint)) = hover_preview {
            let thumb = self
                .thumbnailer
                .as_mut()
                .and_then(|t| t.get_or_request(hsecs));
            if let Some(ref img) = thumb {
                let need_upload = self
                    .thumb_tex
                    .as_ref()
                    .is_none_or(|(b, _)| *b != img.bucket);
                if need_upload {
                    let color_img = egui::ColorImage::from_rgba_unmultiplied(
                        [img.width as usize, img.height as usize],
                        &img.rgba,
                    );
                    let tex = ctx.load_texture(
                        "seekbar_thumb",
                        color_img,
                        egui::TextureOptions::LINEAR,
                    );
                    self.thumb_tex = Some((img.bucket, tex));
                }
            }

            let thumb_sz = self
                .thumb_tex
                .as_ref()
                .filter(|_| thumb.is_some())
                .map(|(_, t)| t.resolution_vec2());
            let card_w = thumb_sz
                .map(|s| s.x.max(120.0) + 8.0)
                .unwrap_or_else(|| (hint.len() as f32 * 7.2 + 16.0).clamp(58.0, 260.0));
            let card_h = thumb_sz.map(|s| s.y + 26.0).unwrap_or(24.0);
            let cx = hover_x.clamp(
                full_rect.min.x + 12.0 + card_w * 0.5,
                full_rect.max.x - 12.0 - card_w * 0.5,
            );
            let card_pos = Pos2::new(cx - card_w * 0.5, (bar_rect.min.y - card_h - 8.0).max(8.0));

            egui::Area::new(egui::Id::unique("thumb_preview"))
                .order(egui::Order::Foreground)
                .interactable(false)
                .fixed_pos(card_pos)
                .show(ctx, |ui| {
                    egui::Frame::NONE
                        .fill(BG_POPUP)
                        .stroke(Stroke::new(1.0, BORDER_SUBTLE))
                        .corner_radius(CornerRadius::same(6))
                        .inner_margin(egui::Margin::same(4))
                        .show(ui, |ui| {
                            ui.vertical_centered(|ui| {
                                if let (Some(_), Some((_, tex))) = (&thumb, &self.thumb_tex) {
                                    let sz = tex.resolution_vec2();
                                    let (rect, _) =
                                        ui.allocate_exact_size(sz, Sense::hover());
                                    ui.painter().image(
                                        tex.id(),
                                        rect,
                                        Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                                        Color32::WHITE,
                                    );
                                    ui.add_space(3.0);
                                }
                                ui.label(
                                    egui::RichText::new(hint)
                                        .font(FontId::monospace(11.0))
                                        .color(Color32::WHITE),
                                );
                            });
                        });
                });
        }

        if want_toggle_queue {
            self.show_queue = !self.show_queue;
        }
        if want_prev {
            self.play_prev();
        }
        if want_next {
            self.play_next(true);
        }
        if want_fullscreen {
            self.fullscreen = !self.fullscreen;
            ctx.send_viewport_cmd(egui::ViewportCommand::Fullscreen(self.fullscreen));
        }
        if toggle_subs_popover {
            self.popover = if self.popover == ActivePopover::Subtitles {
                ActivePopover::None
            } else {
                ActivePopover::Subtitles
            };
        }
    }

    fn draw_settings_popover(&mut self, ctx: &egui::Context, full_rect: Rect, top_h: f32) {
        let Some(ref mut p) = self.player else {
            return;
        };
        let pos = Pos2::new(full_rect.min.x + 12.0, full_rect.min.y + top_h + 6.0);
        egui::Area::new(egui::Id::unique("settings_popover"))
            .fixed_pos(pos)
            .show(ctx, |ui| {
                egui::Frame::NONE
                    .fill(BG_POPUP)
                    .stroke(Stroke::new(1.0, BORDER_SUBTLE))
                    .corner_radius(CornerRadius::same(8))
                    .inner_margin(egui::Margin::same(12))
                    .show(ui, |ui| {
                        ui.set_width(230.0);

                        ui.label(egui::RichText::new("Speed").size(12.0).color(FG_MUTED));
                        ui.add_space(4.0);
                        let cur_speed = p.speed();
                        ui.horizontal_wrapped(|ui| {
                            for &spd in &[0.5f32, 0.75, 1.0, 1.25, 1.5, 2.0] {
                                let sel = (cur_speed - spd).abs() < 0.01;
                                if ui.selectable_label(sel, format!("{spd}×")).clicked() {
                                    p.set_speed(spd);
                                }
                            }
                        });

                        ui.add_space(6.0);
                        ui.separator();
                        ui.add_space(4.0);
                        ui.label(egui::RichText::new("Aspect").size(12.0).color(FG_MUTED));
                        ui.add_space(3.0);
                        ui.horizontal_wrapped(|ui| {
                            for mode in [
                                AspectMode::Fit,
                                AspectMode::Fill,
                                AspectMode::Ratio16x9,
                                AspectMode::Ratio4x3,
                                AspectMode::Ratio235,
                            ] {
                                if ui
                                    .selectable_label(self.aspect_mode == mode, mode.label())
                                    .clicked()
                                {
                                    self.aspect_mode = mode;
                                }
                            }
                        });

                        ui.add_space(4.0);
                        ui.horizontal_wrapped(|ui| {
                            ui.checkbox(&mut self.hq_scaling, "Bicubic");
                            ui.checkbox(&mut self.deinterlace, "Deinterlace");
                            let mut night = p.night_mode();
                            if ui.checkbox(&mut night, "Night mode").changed() {
                                p.set_night_mode(night);
                            }
                        });
                        ui.horizontal(|ui| {
                            let total_rot =
                                (p.video_rotation_deg() + self.manual_rotation_deg) % 360;
                            if ui.button(format!("Rotate ({total_rot}°)")).clicked() {
                                self.manual_rotation_deg = (self.manual_rotation_deg + 90) % 360;
                            }
                            if ui.button("Screenshot").clicked() {
                                self.pending_screenshot = Some(next_screenshot_path());
                                self.popover = ActivePopover::None;
                            }
                        });
                        ui.add_space(4.0);
                        ui.add(
                            egui::Slider::new(&mut p.av_sync_offset_ms, -2000..=2000)
                                .text("A/V (ms)"),
                        );

                        ui.add_space(6.0);
                        ui.separator();
                        ui.add_space(4.0);
                        ui.horizontal(|ui| {
                            ui.label(egui::RichText::new("Picture").size(12.0).color(FG_MUTED));
                            if !self.video_eq.is_neutral() {
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        if ui.small_button("Reset").clicked() {
                                            self.video_eq = VideoEq::default();
                                        }
                                    },
                                );
                            }
                        });
                        ui.add_space(3.0);
                        ui.add(
                            egui::Slider::new(&mut self.video_eq.brightness, -0.5..=0.5)
                                .text("Bright")
                                .fixed_decimals(2),
                        );
                        ui.add(
                            egui::Slider::new(&mut self.video_eq.contrast, 0.5..=1.5)
                                .text("Contrast")
                                .fixed_decimals(2),
                        );
                        ui.add(
                            egui::Slider::new(&mut self.video_eq.saturation, 0.0..=2.0)
                                .text("Satur.")
                                .fixed_decimals(2),
                        );
                        ui.add(
                            egui::Slider::new(&mut self.video_eq.gamma, 0.5..=2.0)
                                .text("Gamma")
                                .fixed_decimals(2),
                        );
                        ui.add(
                            egui::Slider::new(&mut self.video_eq.sharpen, 0.0..=1.5)
                                .text("Sharpen")
                                .fixed_decimals(2),
                        );

                        if !p.info.audio_tracks.is_empty() {
                            ui.add_space(8.0);
                            ui.separator();
                            ui.add_space(4.0);
                            ui.label(egui::RichText::new("Audio track").size(12.0).color(FG_MUTED));
                            ui.add_space(4.0);
                            let tracks = p.info.audio_tracks.clone();
                            if ui
                                .selectable_label(p.active_audio_track.is_none(), "Off")
                                .clicked()
                            {
                                p.select_audio_track(None);
                            }
                            for (i, at) in tracks.iter().enumerate() {
                                let label = format_audio_label(i, at);
                                if ui
                                    .selectable_label(p.active_audio_track == Some(i), label)
                                    .clicked()
                                {
                                    p.select_audio_track(Some(i));
                                }
                            }
                        }
                    });
            });
    }

    fn draw_subtitles_popover(&mut self, ctx: &egui::Context, full_rect: Rect, bot_h: f32) {
        let Some(ref mut p) = self.player else {
            return;
        };
        let mut want_load = false;
        let pos = Pos2::new(
            (full_rect.max.x - 276.0).max(full_rect.min.x + 12.0),
            (full_rect.max.y - bot_h - 330.0).max(full_rect.min.y + 42.0),
        );
        egui::Area::new(egui::Id::unique("subtitles_popover"))
            .fixed_pos(pos)
            .show(ctx, |ui| {
                egui::Frame::NONE
                    .fill(BG_POPUP)
                    .stroke(Stroke::new(1.0, BORDER_SUBTLE))
                    .corner_radius(CornerRadius::same(8))
                    .inner_margin(egui::Margin::same(12))
                    .show(ui, |ui| {
                        ui.set_width(248.0);
                        ui.label(egui::RichText::new("Subtitles").size(12.0).color(FG_MUTED));
                        ui.add_space(4.0);

                        let labels = p.subtitle_track_labels();
                        let off_sel = !p.subtitles_enabled || p.active_subtitle_track.is_none();
                        egui::ScrollArea::vertical()
                            .max_height(160.0)
                            .show(ui, |ui| {
                                if ui.selectable_label(off_sel, "Off").clicked() {
                                    p.subtitles_enabled = false;
                                }
                                for (i, lbl) in labels.iter().enumerate() {
                                    let sel =
                                        p.subtitles_enabled && p.active_subtitle_track == Some(i);
                                    if ui.selectable_label(sel, truncate_str(lbl, 30)).clicked() {
                                        p.active_subtitle_track = Some(i);
                                        p.subtitles_enabled = true;
                                    }
                                }
                            });

                        ui.add_space(6.0);
                        if ui.button("Load subtitle file…").clicked() {
                            want_load = true;
                        }

                        ui.add_space(8.0);
                        ui.separator();
                        ui.add_space(4.0);
                        ui.add(
                            egui::Slider::new(&mut p.subtitle_font_scale, 0.6..=2.0)
                                .text("Size")
                                .fixed_decimals(2),
                        );
                        ui.add(
                            egui::Slider::new(&mut p.subtitle_offset_ms, -5000..=5000)
                                .text("Delay (ms)"),
                        );
                        ui.add(
                            egui::Slider::new(&mut p.subtitle_bg_opacity, 0.0..=0.95)
                                .text("Box")
                                .fixed_decimals(2),
                        );
                    });
            });

        if want_load {
            self.open_subtitle_dialog();
        }
    }

    fn draw_info_popover(&mut self, ctx: &egui::Context, full_rect: Rect, top_h: f32) {
        let Some(ref p) = self.player else { return };
        let st = p.stats();
        let dur = p.duration_secs();
        let chapters: Vec<(i64, String)> = p
            .chapters()
            .iter()
            .map(|c| (c.start_ns, c.title.clone()))
            .collect();
        let cur_ch_idx = p.chapter_at_secs(p.position_secs()).map(|(i, _)| i);
        let pos = Pos2::new(full_rect.min.x + 12.0, full_rect.min.y + top_h + 6.0);
        let mut seek_chapter: Option<f64> = None;

        egui::Area::new(egui::Id::unique("info_popover"))
            .fixed_pos(pos)
            .show(ctx, |ui| {
                egui::Frame::NONE
                    .fill(BG_POPUP)
                    .stroke(Stroke::new(1.0, BORDER_SUBTLE))
                    .corner_radius(CornerRadius::same(8))
                    .inner_margin(egui::Margin::same(12))
                    .show(ui, |ui| {
                        ui.monospace(format!("Resolution : {}×{}", st.width, st.height));
                        ui.monospace(format!("Duration   : {}", format_time(dur)));
                        ui.monospace(format!("FPS        : {:.1}", st.fps));
                        ui.monospace(format!("Dropped    : {}", st.dropped_frames));
                        ui.monospace(format!("A/V sync   : {:+.1} ms", st.av_drift_ms));
                        if !chapters.is_empty() {
                            ui.add_space(6.0);
                            ui.separator();
                            ui.label(egui::RichText::new("Chapters").size(11.5).color(FG_MUTED));
                            egui::ScrollArea::vertical()
                                .max_height(180.0)
                                .show(ui, |ui| {
                                    for (i, (start_ns, title)) in chapters.iter().enumerate() {
                                        let s = *start_ns as f64 / 1e9;
                                        let label = format!(
                                            "{}  {}",
                                            format_time(s),
                                            truncate_str(title, 28)
                                        );
                                        if ui
                                            .selectable_label(cur_ch_idx == Some(i), label)
                                            .clicked()
                                        {
                                            seek_chapter = Some(s);
                                        }
                                    }
                                });
                        }
                    });
            });

        if let Some(secs) = seek_chapter {
            if let Some(ref mut p) = self.player {
                p.seek_secs(secs);
            }
            self.popover = ActivePopover::None;
        }
    }
}

fn next_screenshot_path() -> PathBuf {
    let dir = std::env::var("HOME")
        .map(|h| PathBuf::from(h).join("Pictures"))
        .unwrap_or_else(|_| PathBuf::from("."));
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    dir.join(format!("rustymedia-{secs}.png"))
}

fn format_audio_label(idx: usize, at: &crate::demux::AudioTrackInfo) -> String {
    if let Some(ref name) = at.name {
        if !name.is_empty() {
            return name.clone();
        }
    }
    if let Some(ref lang) = at.language {
        if !lang.is_empty() && lang != "und" {
            return format!("Track {} ({})", idx + 1, lang.to_uppercase());
        }
    }
    format!("Track {}", idx + 1)
}

fn icon_button(
    ui: &mut egui::Ui,
    id: &str,
    center: Pos2,
    size: f32,
    active: bool,
    tooltip: &str,
    paint: impl FnOnce(&egui::Painter, Pos2, Color32),
) -> bool {
    let rect = Rect::from_center_size(center, Vec2::splat(size));
    let resp = ui
        .interact(rect, ui.scope_id().with(id), Sense::click())
        .on_hover_text(tooltip);
    let col = if resp.hovered() || active {
        Color32::WHITE
    } else {
        FG_MUTED
    };
    if resp.hovered() {
        ui.painter().rect_filled(
            rect,
            CornerRadius::same(5),
            Color32::from_rgba_unmultiplied(255, 255, 255, 18),
        );
    }
    paint(ui.painter(), center, col);
    resp.clicked()
}

// ============================================================================
// Crisp Minimal Vector Icons
// ============================================================================

fn paint_list_icon(p: &egui::Painter, c: Pos2, col: Color32) {
    let s = Stroke::new(1.3, col);
    for dy in [-4.0f32, 0.0, 4.0] {
        p.circle_filled(Pos2::new(c.x - 5.5, c.y + dy), 1.0, col);
        p.line_segment(
            [Pos2::new(c.x - 2.5, c.y + dy), Pos2::new(c.x + 6.5, c.y + dy)],
            s,
        );
    }
}

fn paint_close_icon(p: &egui::Painter, c: Pos2, col: Color32) {
    let s = Stroke::new(1.25, col);
    let r = 3.8;
    p.line_segment([Pos2::new(c.x - r, c.y - r), Pos2::new(c.x + r, c.y + r)], s);
    p.line_segment([Pos2::new(c.x + r, c.y - r), Pos2::new(c.x - r, c.y + r)], s);
}

fn paint_chevron_icon(p: &egui::Painter, c: Pos2, col: Color32, up: bool) {
    let s = Stroke::new(1.25, col);
    let dy = if up { -2.2 } else { 2.2 };
    p.line_segment([Pos2::new(c.x - 3.5, c.y - dy), Pos2::new(c.x, c.y + dy)], s);
    p.line_segment([Pos2::new(c.x, c.y + dy), Pos2::new(c.x + 3.5, c.y - dy)], s);
}

fn paint_add_file_icon(p: &egui::Painter, c: Pos2, col: Color32) {
    let s = Stroke::new(1.2, col);
    let r = Rect::from_center_size(c, Vec2::new(11.0, 13.0));
    p.rect_stroke(r, CornerRadius::same(1), s, egui::StrokeKind::Inside);
    p.line_segment([Pos2::new(c.x - 2.6, c.y), Pos2::new(c.x + 2.6, c.y)], s);
    p.line_segment([Pos2::new(c.x, c.y - 2.6), Pos2::new(c.x, c.y + 2.6)], s);
}

fn paint_sort_icon(p: &egui::Painter, c: Pos2, col: Color32) {
    let s = Stroke::new(1.2, col);
    p.line_segment([Pos2::new(c.x - 6.0, c.y - 4.0), Pos2::new(c.x + 1.0, c.y - 4.0)], s);
    p.line_segment([Pos2::new(c.x - 6.0, c.y), Pos2::new(c.x - 1.0, c.y)], s);
    p.line_segment([Pos2::new(c.x - 6.0, c.y + 4.0), Pos2::new(c.x - 3.0, c.y + 4.0)], s);
    p.line_segment([Pos2::new(c.x + 4.0, c.y - 4.5), Pos2::new(c.x + 4.0, c.y + 4.5)], s);
    p.line_segment([Pos2::new(c.x + 1.8, c.y + 2.2), Pos2::new(c.x + 4.0, c.y + 4.5)], s);
    p.line_segment([Pos2::new(c.x + 6.2, c.y + 2.2), Pos2::new(c.x + 4.0, c.y + 4.5)], s);
}

fn paint_tray_arrow_icon(p: &egui::Painter, c: Pos2, col: Color32, down: bool) {
    let s = Stroke::new(1.2, col);
    // Bottom tray
    p.line_segment([Pos2::new(c.x - 5.5, c.y + 2.0), Pos2::new(c.x - 5.5, c.y + 5.5)], s);
    p.line_segment([Pos2::new(c.x - 5.5, c.y + 5.5), Pos2::new(c.x + 5.5, c.y + 5.5)], s);
    p.line_segment([Pos2::new(c.x + 5.5, c.y + 5.5), Pos2::new(c.x + 5.5, c.y + 2.0)], s);
    // Arrow
    p.line_segment([Pos2::new(c.x, c.y - 5.5), Pos2::new(c.x, c.y + 2.5)], s);
    if down {
        p.line_segment([Pos2::new(c.x - 2.8, c.y - 0.3), Pos2::new(c.x, c.y + 2.5)], s);
        p.line_segment([Pos2::new(c.x + 2.8, c.y - 0.3), Pos2::new(c.x, c.y + 2.5)], s);
    } else {
        p.line_segment([Pos2::new(c.x - 2.8, c.y - 2.7), Pos2::new(c.x, c.y - 5.5)], s);
        p.line_segment([Pos2::new(c.x + 2.8, c.y - 2.7), Pos2::new(c.x, c.y - 5.5)], s);
    }
}

fn paint_clear_icon(p: &egui::Painter, c: Pos2, col: Color32) {
    let s = Stroke::new(1.2, col);
    // Minimal trash bin
    p.line_segment([Pos2::new(c.x - 5.5, c.y - 4.0), Pos2::new(c.x + 5.5, c.y - 4.0)], s);
    p.line_segment([Pos2::new(c.x - 2.0, c.y - 6.0), Pos2::new(c.x + 2.0, c.y - 6.0)], s);
    let body = Rect::from_min_max(
        Pos2::new(c.x - 4.2, c.y - 3.5),
        Pos2::new(c.x + 4.2, c.y + 5.5),
    );
    p.rect_stroke(body, CornerRadius::same(1), s, egui::StrokeKind::Inside);
}

fn paint_shuffle_icon(p: &egui::Painter, c: Pos2, col: Color32) {
    let s = Stroke::new(1.2, col);
    p.line_segment([Pos2::new(c.x - 5.5, c.y - 3.5), Pos2::new(c.x + 5.5, c.y + 3.5)], s);
    p.line_segment([Pos2::new(c.x - 5.5, c.y + 3.5), Pos2::new(c.x + 5.5, c.y - 3.5)], s);
    p.line_segment([Pos2::new(c.x + 3.2, c.y - 5.0), Pos2::new(c.x + 5.5, c.y - 3.5)], s);
    p.line_segment([Pos2::new(c.x + 3.2, c.y + 5.0), Pos2::new(c.x + 5.5, c.y + 3.5)], s);
}

fn paint_play_triangle(p: &egui::Painter, c: Pos2, r: f32, col: Color32) {
    let pts = vec![
        Pos2::new(c.x - r * 0.72, c.y - r),
        Pos2::new(c.x + r * 0.95, c.y),
        Pos2::new(c.x - r * 0.72, c.y + r),
    ];
    p.add(Shape::convex_polygon(pts, col, Stroke::NONE));
}

fn paint_pause_bars(p: &egui::Painter, c: Pos2, r: f32, col: Color32) {
    let w = 2.4;
    let gap = 3.2;
    p.rect_filled(
        Rect::from_min_max(
            Pos2::new(c.x - gap - w, c.y - r),
            Pos2::new(c.x - gap, c.y + r),
        ),
        CornerRadius::same(1),
        col,
    );
    p.rect_filled(
        Rect::from_min_max(
            Pos2::new(c.x + gap, c.y - r),
            Pos2::new(c.x + gap + w, c.y + r),
        ),
        CornerRadius::same(1),
        col,
    );
}

fn paint_skip_icon(p: &egui::Painter, c: Pos2, col: Color32, forward: bool) {
    let dir = if forward { 1.0 } else { -1.0 };
    let pts = vec![
        Pos2::new(c.x - dir * 5.0, c.y - 5.0),
        Pos2::new(c.x + dir * 3.0, c.y),
        Pos2::new(c.x - dir * 5.0, c.y + 5.0),
    ];
    p.add(Shape::convex_polygon(pts, col, Stroke::NONE));
    let bar_x = c.x + dir * 4.5;
    p.line_segment(
        [Pos2::new(bar_x, c.y - 5.0), Pos2::new(bar_x, c.y + 5.0)],
        Stroke::new(1.6, col),
    );
}

fn paint_speaker_icon(p: &egui::Painter, c: Pos2, col: Color32, muted: bool) {
    let stroke = Stroke::new(1.3, col);
    let pts = vec![
        Pos2::new(c.x - 6.0, c.y - 2.5),
        Pos2::new(c.x - 3.0, c.y - 2.5),
        Pos2::new(c.x + 1.0, c.y - 6.0),
        Pos2::new(c.x + 1.0, c.y + 6.0),
        Pos2::new(c.x - 3.0, c.y + 2.5),
        Pos2::new(c.x - 6.0, c.y + 2.5),
    ];
    p.add(Shape::closed_line(pts, stroke));
    if muted {
        p.line_segment(
            [Pos2::new(c.x + 3.5, c.y - 3.0), Pos2::new(c.x + 7.5, c.y + 3.0)],
            stroke,
        );
        p.line_segment(
            [Pos2::new(c.x + 7.5, c.y - 3.0), Pos2::new(c.x + 3.5, c.y + 3.0)],
            stroke,
        );
    } else {
        p.line_segment(
            [Pos2::new(c.x + 4.0, c.y - 2.8), Pos2::new(c.x + 4.0, c.y + 2.8)],
            stroke,
        );
        p.line_segment(
            [Pos2::new(c.x + 6.8, c.y - 4.8), Pos2::new(c.x + 6.8, c.y + 4.8)],
            stroke,
        );
    }
}

fn paint_folder_icon(p: &egui::Painter, c: Pos2, col: Color32) {
    let s = Stroke::new(1.25, col);
    let pts = vec![
        Pos2::new(c.x - 7.0, c.y - 5.0),
        Pos2::new(c.x - 2.0, c.y - 5.0),
        Pos2::new(c.x - 0.5, c.y - 3.0),
        Pos2::new(c.x + 7.0, c.y - 3.0),
        Pos2::new(c.x + 7.0, c.y + 5.5),
        Pos2::new(c.x - 7.0, c.y + 5.5),
    ];
    p.add(Shape::closed_line(pts, s));
}

fn paint_media_icon(p: &egui::Painter, c: Pos2, col: Color32) {
    let s = Stroke::new(1.2, col);
    let r = Rect::from_center_size(c, Vec2::new(13.0, 10.0));
    p.rect_stroke(r, CornerRadius::same(2), s, egui::StrokeKind::Inside);
    paint_play_triangle(p, c + Vec2::new(0.5, 0.0), 2.8, col);
}

fn paint_gear_icon(p: &egui::Painter, c: Pos2, col: Color32) {
    let s = Stroke::new(1.25, col);
    p.circle_stroke(c, 2.5, s);
    p.circle_stroke(c, 5.5, s);
    for i in 0..8 {
        let a = (i as f32) * std::f32::consts::FRAC_PI_4;
        let inner = c + Vec2::new(a.cos() * 5.5, a.sin() * 5.5);
        let outer = c + Vec2::new(a.cos() * 7.5, a.sin() * 7.5);
        p.line_segment([inner, outer], s);
    }
}

fn paint_info_icon(p: &egui::Painter, c: Pos2, col: Color32) {
    p.circle_stroke(c, 6.8, Stroke::new(1.25, col));
    p.text(c, Align2::CENTER_CENTER, "i", FontId::proportional(10.5), col);
}

fn paint_loop_icon(p: &egui::Painter, c: Pos2, col: Color32, one: bool) {
    let s = Stroke::new(1.25, col);
    p.line_segment([Pos2::new(c.x - 5.5, c.y - 3.0), Pos2::new(c.x + 5.5, c.y - 3.0)], s);
    p.line_segment([Pos2::new(c.x + 3.0, c.y - 5.5), Pos2::new(c.x + 5.5, c.y - 3.0)], s);
    p.line_segment([Pos2::new(c.x + 3.0, c.y - 0.5), Pos2::new(c.x + 5.5, c.y - 3.0)], s);

    p.line_segment([Pos2::new(c.x + 5.5, c.y + 3.0), Pos2::new(c.x - 5.5, c.y + 3.0)], s);
    p.line_segment([Pos2::new(c.x - 3.0, c.y + 0.5), Pos2::new(c.x - 5.5, c.y + 3.0)], s);
    p.line_segment([Pos2::new(c.x - 3.0, c.y + 5.5), Pos2::new(c.x - 5.5, c.y + 3.0)], s);

    if one {
        p.text(
            Pos2::new(c.x + 6.5, c.y - 6.0),
            Align2::CENTER_CENTER,
            "1",
            FontId::proportional(8.5),
            col,
        );
    }
}

fn paint_cc_icon(p: &egui::Painter, c: Pos2, col: Color32, filled: bool) {
    let r = Rect::from_center_size(c, Vec2::new(19.0, 13.0));
    if filled {
        p.rect_filled(r, CornerRadius::same(3), col);
        p.text(
            c,
            Align2::CENTER_CENTER,
            "CC",
            FontId::proportional(9.0),
            Color32::BLACK,
        );
    } else {
        p.rect_stroke(
            r,
            CornerRadius::same(3),
            Stroke::new(1.2, col),
            egui::StrokeKind::Inside,
        );
        p.text(c, Align2::CENTER_CENTER, "CC", FontId::proportional(9.0), col);
    }
}

fn paint_fullscreen_icon(p: &egui::Painter, c: Pos2, col: Color32, is_full: bool) {
    let s = Stroke::new(1.3, col);
    let o = 6.0;
    let l = 3.5;
    if !is_full {
        p.line_segment([Pos2::new(c.x - o, c.y - o + l), Pos2::new(c.x - o, c.y - o)], s);
        p.line_segment([Pos2::new(c.x - o, c.y - o), Pos2::new(c.x - o + l, c.y - o)], s);

        p.line_segment([Pos2::new(c.x + o - l, c.y - o), Pos2::new(c.x + o, c.y - o)], s);
        p.line_segment([Pos2::new(c.x + o, c.y - o), Pos2::new(c.x + o, c.y - o + l)], s);

        p.line_segment([Pos2::new(c.x - o, c.y + o - l), Pos2::new(c.x - o, c.y + o)], s);
        p.line_segment([Pos2::new(c.x - o, c.y + o), Pos2::new(c.x - o + l, c.y + o)], s);

        p.line_segment([Pos2::new(c.x + o - l, c.y + o), Pos2::new(c.x + o, c.y + o)], s);
        p.line_segment([Pos2::new(c.x + o, c.y + o), Pos2::new(c.x + o, c.y + o - l)], s);
    } else {
        let m = 2.5;
        p.line_segment([Pos2::new(c.x - o, c.y - m), Pos2::new(c.x - m, c.y - m)], s);
        p.line_segment([Pos2::new(c.x - m, c.y - m), Pos2::new(c.x - m, c.y - o)], s);

        p.line_segment([Pos2::new(c.x + o, c.y - m), Pos2::new(c.x + m, c.y - m)], s);
        p.line_segment([Pos2::new(c.x + m, c.y - m), Pos2::new(c.x + m, c.y - o)], s);

        p.line_segment([Pos2::new(c.x - o, c.y + m), Pos2::new(c.x - m, c.y + m)], s);
        p.line_segment([Pos2::new(c.x - m, c.y + m), Pos2::new(c.x - m, c.y + o)], s);

        p.line_segment([Pos2::new(c.x + o, c.y + m), Pos2::new(c.x + m, c.y + m)], s);
        p.line_segment([Pos2::new(c.x + m, c.y + m), Pos2::new(c.x + m, c.y + o)], s);
    }
}

fn draw_toast(painter: &egui::Painter, rect: Rect, msg: &str) {
    let font = FontId::proportional(13.5);
    let galley = painter.layout_no_wrap(msg.to_string(), font, Color32::WHITE);
    let pad = Vec2::new(12.0, 6.0);
    let center = Pos2::new(rect.center().x, rect.min.y + 62.0);
    let bg = Rect::from_center_size(center, galley.size() + pad * 2.0);
    painter.rect_filled(
        bg,
        CornerRadius::same(6),
        Color32::from_rgba_unmultiplied(10, 10, 10, 215),
    );
    painter.rect_stroke(
        bg,
        CornerRadius::same(6),
        Stroke::new(1.0, BORDER_SUBTLE),
        egui::StrokeKind::Inside,
    );
    painter.galley(bg.min + pad, galley, Color32::WHITE);
}

fn draw_bitmap_subtitles(
    ctx: &egui::Context,
    painter: &egui::Painter,
    video_rect: Rect,
    cues: &[SubtitleCue],
    tex_cache: &mut Option<(u64, egui::TextureHandle)>,
) {
    for cue in cues {
        let Some(ref bmp) = cue.bitmap else {
            continue;
        };
        if bmp.width == 0 || bmp.height == 0 || bmp.canvas_w == 0 || bmp.canvas_h == 0 {
            continue;
        }
        let needs_upload = tex_cache
            .as_ref()
            .is_none_or(|(cached_id, _)| *cached_id != bmp.id);
        if needs_upload {
            let img = egui::ColorImage::from_rgba_unmultiplied(
                [bmp.width as usize, bmp.height as usize],
                &bmp.rgba,
            );
            let handle = ctx.load_texture(
                format!("pgs_sub_{}", bmp.id),
                img,
                egui::TextureOptions::LINEAR,
            );
            *tex_cache = Some((bmp.id, handle));
        }
        if let Some((_, ref handle)) = *tex_cache {
            let sx = video_rect.width() / bmp.canvas_w as f32;
            let sy = video_rect.height() / bmp.canvas_h as f32;
            let dst = Rect::from_min_size(
                Pos2::new(
                    video_rect.min.x + bmp.x as f32 * sx,
                    video_rect.min.y + bmp.y as f32 * sy,
                ),
                Vec2::new(bmp.width as f32 * sx, bmp.height as f32 * sy),
            );
            let uv = Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0));
            painter.image(handle.id(), dst, uv, Color32::WHITE);
        }
    }
}

fn draw_subtitles(
    painter: &egui::Painter,
    video_rect: Rect,
    cues: &[SubtitleCue],
    font_scale: f32,
    bg_opacity: f32,
) {
    let base_px = (video_rect.height() * 0.042 * font_scale).clamp(14.0, 52.0);
    let max_text_width = (video_rect.width() * 0.86).max(200.0);

    let mut bottom_cursor_y = video_rect.max.y - (video_rect.height() * 0.055).max(22.0);
    let mut top_cursor_y = video_rect.min.y + (video_rect.height() * 0.055).max(22.0);

    for cue in cues {
        if cue.lines.is_empty() {
            continue;
        }
        let mut job = egui::text::LayoutJob::default();
        job.wrap.max_width = max_text_width;
        job.halign = match cue.alignment {
            SubAlignment::BottomLeft | SubAlignment::MiddleLeft | SubAlignment::TopLeft => {
                egui::Align::LEFT
            }
            SubAlignment::BottomRight | SubAlignment::MiddleRight | SubAlignment::TopRight => {
                egui::Align::RIGHT
            }
            _ => egui::Align::Center,
        };

        let mut shadow_job = egui::text::LayoutJob::default();
        shadow_job.wrap.max_width = max_text_width;
        shadow_job.halign = job.halign;

        for (li, line) in cue.lines.iter().enumerate() {
            if li > 0 {
                let nl_fmt =
                    egui::TextFormat::simple(FontId::proportional(base_px), Color32::WHITE);
                job.append("\n", 0.0, nl_fmt.clone());
                shadow_job.append("\n", 0.0, nl_fmt);
            }
            for span in line {
                let sz = if span.bold { base_px * 1.03 } else { base_px };
                let color = span
                    .color
                    .map(|[r, g, b]| Color32::from_rgb(r, g, b))
                    .unwrap_or(Color32::WHITE);
                let mut fmt = egui::TextFormat::simple(FontId::proportional(sz), color);
                fmt.italics = span.italic;
                if span.underline {
                    fmt.underline = Stroke::new(1.4, color);
                }
                let mut sfmt = fmt.clone();
                sfmt.color = Color32::from_rgba_unmultiplied(0, 0, 0, 180);
                sfmt.underline = Stroke::NONE;

                job.append(&span.text, 0.0, fmt);
                shadow_job.append(&span.text, 0.0, sfmt);
            }
        }

        let galley = painter.layout_job(job);
        let shadow_galley = painter.layout_job(shadow_job);
        let size = galley.size();
        if size.x <= 0.0 || size.y <= 0.0 {
            continue;
        }

        let pad = Vec2::new(14.0, 7.0);
        let anchor_x = match cue.alignment {
            SubAlignment::BottomLeft | SubAlignment::MiddleLeft | SubAlignment::TopLeft => {
                video_rect.min.x + 28.0
            }
            SubAlignment::BottomRight | SubAlignment::MiddleRight | SubAlignment::TopRight => {
                video_rect.max.x - 28.0
            }
            _ => video_rect.center().x,
        };
        let y = match cue.alignment {
            SubAlignment::TopLeft | SubAlignment::TopCenter | SubAlignment::TopRight => {
                let cur = top_cursor_y;
                top_cursor_y += size.y + pad.y * 2.0 + 6.0;
                cur
            }
            SubAlignment::MiddleLeft | SubAlignment::MiddleCenter | SubAlignment::MiddleRight => {
                video_rect.center().y - size.y * 0.5
            }
            _ => {
                let cur = bottom_cursor_y - size.y;
                bottom_cursor_y = cur - pad.y * 2.0 - 6.0;
                cur
            }
        };

        let anchor_pos = Pos2::new(anchor_x, y);
        let text_rect = galley.rect.translate(anchor_pos.to_vec2());
        let bg_rect = text_rect.expand2(pad);
        if bg_opacity > 0.01 {
            let alpha = (bg_opacity.clamp(0.0, 1.0) * 255.0) as u8;
            painter.rect_filled(
                bg_rect,
                CornerRadius::same(6),
                Color32::from_rgba_unmultiplied(0, 0, 0, alpha),
            );
        }

        painter.galley(anchor_pos + Vec2::new(1.0, 1.0), shadow_galley, Color32::BLACK);
        painter.galley(anchor_pos, galley, Color32::WHITE);
    }
}

fn format_time(secs: f64) -> String {
    let total = secs.max(0.0).floor() as u64;
    let h = total / 3600;
    let m = (total % 3600) / 60;
    let s = total % 60;
    if h > 0 {
        format!("{h}:{m:02}:{s:02}")
    } else {
        format!("{m:02}:{s:02}")
    }
}

fn truncate_str(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        s.to_string()
    } else {
        let mut out: String = s.chars().take(max_chars.saturating_sub(1)).collect();
        out.push('…');
        out
    }
}
