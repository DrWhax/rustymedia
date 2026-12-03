//! Playlist / queue management with M3U/M3U8 import & export, folder scanning,
//! natural episode sorting, shuffle, repeat modes, and per-item position memory.

use anyhow::{Context, Result};
use std::cmp::Ordering;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

const VIDEO_EXTS: &[&str] = &[
    "mp4", "m4v", "mov", "mkv", "webm", "wmv", "asf", "ts", "m2ts", "mts", "mpg", "mpeg", "vob",
    "avi", "flv", "ivf", "wav", "flac", "mp3", "ogg", "oga", "opus", "m4a", "aac", "ac3", "eac3",
    "dts", "wma",
];
const PLAYLIST_EXTS: &[&str] = &["m3u", "m3u8"];

pub fn is_video_file(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .is_some_and(|ext| VIDEO_EXTS.contains(&ext.as_str()))
}

pub fn is_playlist_file(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .is_some_and(|ext| PLAYLIST_EXTS.contains(&ext.as_str()))
}

pub fn is_subtitle_file(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .is_some_and(|ext| matches!(ext.as_str(), "srt" | "vtt" | "ass" | "ssa" | "sup" | "idx"))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RepeatMode {
    Off,
    All,
    One,
}

impl RepeatMode {
    pub fn next(self) -> Self {
        match self {
            Self::Off => Self::All,
            Self::All => Self::One,
            Self::One => Self::Off,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Off => "Repeat off",
            Self::All => "Repeat all",
            Self::One => "Repeat one",
        }
    }
}

#[derive(Debug, Clone)]
pub struct PlaylistItem {
    pub path: PathBuf,
    pub title: String,
    pub duration_secs: Option<f64>,
    pub last_position_secs: f64,
}

impl PlaylistItem {
    pub fn from_path(path: PathBuf) -> Self {
        let title = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("Untitled")
            .to_string();
        Self {
            path,
            title,
            duration_secs: None,
            last_position_secs: 0.0,
        }
    }
}

#[derive(Debug, Default)]
pub struct Playlist {
    pub items: Vec<PlaylistItem>,
    pub current: Option<usize>,
    pub shuffle: bool,
    pub repeat: RepeatMode,
    history: Vec<usize>,
    rng_state: u64,
}

impl Default for RepeatMode {
    fn default() -> Self {
        Self::Off
    }
}

impl Playlist {
    pub fn new() -> Self {
        let seed = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0x9E37_79B9_7F4A_7C15);
        Self {
            items: Vec::new(),
            current: None,
            shuffle: false,
            repeat: RepeatMode::Off,
            history: Vec::new(),
            rng_state: seed | 1,
        }
    }

    pub fn len(&self) -> usize {
        self.items.len()
    }

    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    pub fn clear(&mut self) {
        self.items.clear();
        self.current = None;
        self.history.clear();
    }

    /// Expands files, directories, and `.m3u`/`.m3u8` playlists and appends them to the queue.
    /// Returns the number of items added.
    pub fn add_paths(&mut self, paths: &[PathBuf]) -> usize {
        let before = self.items.len();
        for p in paths {
            if p.is_dir() {
                self.add_directory(p);
            } else if is_playlist_file(p) {
                let _ = self.load_m3u(p);
            } else if p.is_file() {
                self.items.push(PlaylistItem::from_path(p.clone()));
            }
        }
        self.items.len() - before
    }

    pub fn add_directory(&mut self, dir: &Path) -> usize {
        let Ok(entries) = fs::read_dir(dir) else {
            return 0;
        };
        let mut files: Vec<PathBuf> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.is_file() && is_video_file(p))
            .collect();
        files.sort_by(|a, b| {
            let an = a.file_name().and_then(|s| s.to_str()).unwrap_or("");
            let bn = b.file_name().and_then(|s| s.to_str()).unwrap_or("");
            natural_cmp(an, bn)
        });
        let added = files.len();
        for f in files {
            self.items.push(PlaylistItem::from_path(f));
        }
        added
    }

    pub fn load_m3u(&mut self, path: &Path) -> Result<usize> {
        let raw = fs::read(path).with_context(|| format!("read playlist {}", path.display()))?;
        let text = String::from_utf8_lossy(&raw).replace("\r\n", "\n");
        let base_dir = path.parent().unwrap_or_else(|| Path::new("."));

        let mut added = 0usize;
        let mut pending_title: Option<String> = None;
        let mut pending_dur: Option<f64> = None;

        for raw_line in text.lines() {
            let line = raw_line.trim().trim_start_matches('\u{feff}');
            if line.is_empty() {
                continue;
            }
            if let Some(extinf) = line.strip_prefix("#EXTINF:") {
                if let Some((dur_s, title_s)) = extinf.split_once(',') {
                    if let Ok(d) = dur_s.trim().parse::<f64>() {
                        if d > 0.0 {
                            pending_dur = Some(d);
                        }
                    }
                    let t = title_s.trim();
                    if !t.is_empty() {
                        pending_title = Some(t.to_string());
                    }
                }
                continue;
            }
            if line.starts_with('#') {
                continue;
            }
            let entry_path = if Path::new(line).is_absolute() {
                PathBuf::from(line)
            } else {
                base_dir.join(line)
            };
            let mut item = PlaylistItem::from_path(entry_path);
            if let Some(t) = pending_title.take() {
                item.title = t;
            }
            if let Some(d) = pending_dur.take() {
                item.duration_secs = Some(d);
            }
            self.items.push(item);
            added += 1;
        }
        Ok(added)
    }

    pub fn save_m3u8(&self, path: &Path) -> Result<()> {
        let mut f =
            fs::File::create(path).with_context(|| format!("create playlist {}", path.display()))?;
        writeln!(f, "#EXTM3U")?;
        for item in &self.items {
            let dur = item.duration_secs.map(|d| d.round() as i64).unwrap_or(-1);
            writeln!(f, "#EXTINF:{dur},{}", item.title)?;
            writeln!(f, "{}", item.path.display())?;
        }
        Ok(())
    }

    pub fn set_current(&mut self, idx: usize) {
        if idx < self.items.len() {
            if let Some(prev) = self.current {
                if prev != idx {
                    self.history.push(prev);
                    if self.history.len() > 256 {
                        self.history.remove(0);
                    }
                }
            }
            self.current = Some(idx);
        }
    }

    pub fn update_current_metadata(&mut self, title: Option<&str>, duration_secs: Option<f64>) {
        if let Some(idx) = self.current {
            if let Some(item) = self.items.get_mut(idx) {
                if let Some(t) = title {
                    if !t.is_empty() {
                        item.title = t.to_string();
                    }
                }
                if let Some(d) = duration_secs {
                    if d > 0.0 {
                        item.duration_secs = Some(d);
                    }
                }
            }
        }
    }

    pub fn save_current_position(&mut self, pos_secs: f64) {
        if let Some(idx) = self.current {
            if let Some(item) = self.items.get_mut(idx) {
                item.last_position_secs = pos_secs.max(0.0);
            }
        }
    }

    /// Picks the next index to play (`manual == false` on EOF auto-advance, `true` on user Next).
    pub fn next_index(&mut self, manual: bool) -> Option<usize> {
        let len = self.items.len();
        if len == 0 {
            return None;
        }
        let cur = self.current.unwrap_or(0);

        if !manual && self.repeat == RepeatMode::One {
            return Some(cur);
        }

        if self.shuffle && len > 1 {
            // Simple xorshift64 avoiding immediate repeat of current item
            let mut next = self.next_rand_usize(len);
            if next == cur {
                next = (next + 1) % len;
            }
            return Some(next);
        }

        if cur + 1 < len {
            Some(cur + 1)
        } else if self.repeat == RepeatMode::All || (manual && len > 1) {
            Some(0)
        } else {
            None
        }
    }

    pub fn prev_index(&mut self) -> Option<usize> {
        let len = self.items.len();
        if len == 0 {
            return None;
        }
        if let Some(prev) = self.history.pop() {
            if prev < len {
                return Some(prev);
            }
        }
        let cur = self.current.unwrap_or(0);
        if cur > 0 {
            Some(cur - 1)
        } else if self.repeat == RepeatMode::All || len > 1 {
            Some(len - 1)
        } else {
            None
        }
    }

    pub fn remove(&mut self, idx: usize) -> bool {
        if idx >= self.items.len() {
            return false;
        }
        self.items.remove(idx);
        self.history.retain(|&h| h != idx);
        for h in &mut self.history {
            if *h > idx {
                *h -= 1;
            }
        }
        let removed_current = self.current == Some(idx);
        match self.current {
            Some(c) if c == idx => {
                if self.items.is_empty() {
                    self.current = None;
                } else {
                    self.current = Some(c.min(self.items.len() - 1));
                }
            }
            Some(c) if c > idx => self.current = Some(c - 1),
            _ => {}
        }
        removed_current
    }

    pub fn move_up(&mut self, idx: usize) {
        if idx == 0 || idx >= self.items.len() {
            return;
        }
        self.items.swap(idx - 1, idx);
        if self.current == Some(idx) {
            self.current = Some(idx - 1);
        } else if self.current == Some(idx - 1) {
            self.current = Some(idx);
        }
    }

    pub fn move_down(&mut self, idx: usize) {
        if idx + 1 >= self.items.len() {
            return;
        }
        self.items.swap(idx, idx + 1);
        if self.current == Some(idx) {
            self.current = Some(idx + 1);
        } else if self.current == Some(idx + 1) {
            self.current = Some(idx);
        }
    }

    pub fn sort_by_name(&mut self) {
        let current_path = self.current.and_then(|i| self.items.get(i)).map(|x| x.path.clone());
        self.items.sort_by(|a, b| natural_cmp(&a.title, &b.title));
        if let Some(cp) = current_path {
            self.current = self.items.iter().position(|x| x.path == cp);
        }
        self.history.clear();
    }

    fn next_rand_usize(&mut self, modulo: usize) -> usize {
        let mut x = self.rng_state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.rng_state = x;
        (x as usize) % modulo.max(1)
    }
}

/// Natural case-insensitive comparison (`Episode 2` < `Episode 10`).
pub fn natural_cmp(a: &str, b: &str) -> Ordering {
    let mut ai = a.chars().peekable();
    let mut bi = b.chars().peekable();
    loop {
        match (ai.peek(), bi.peek()) {
            (None, None) => return Ordering::Equal,
            (None, Some(_)) => return Ordering::Less,
            (Some(_), None) => return Ordering::Greater,
            (Some(&ac), Some(&bc)) if ac.is_ascii_digit() && bc.is_ascii_digit() => {
                let mut an = String::new();
                while let Some(&c) = ai.peek() {
                    if c.is_ascii_digit() {
                        an.push(c);
                        ai.next();
                    } else {
                        break;
                    }
                }
                let mut bn = String::new();
                while let Some(&c) = bi.peek() {
                    if c.is_ascii_digit() {
                        bn.push(c);
                        bi.next();
                    } else {
                        break;
                    }
                }
                let at = an.trim_start_matches('0');
                let bt = bn.trim_start_matches('0');
                let cmp = at.len().cmp(&bt.len()).then_with(|| at.cmp(bt));
                if cmp != Ordering::Equal {
                    return cmp;
                }
            }
            (Some(&ac), Some(&bc)) => {
                ai.next();
                bi.next();
                let cmp = ac.to_ascii_lowercase().cmp(&bc.to_ascii_lowercase());
                if cmp != Ordering::Equal {
                    return cmp;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_natural_sort() {
        let mut names = vec!["ep10.mkv", "ep2.mkv", "ep1.mkv", "ep11.mkv"];
        names.sort_by(|a, b| natural_cmp(a, b));
        assert_eq!(names, vec!["ep1.mkv", "ep2.mkv", "ep10.mkv", "ep11.mkv"]);
    }

    #[test]
    fn test_m3u_roundtrip() {
        let dir = std::env::temp_dir();
        let path = dir.join("rustymedia_test_playlist.m3u8");
        let mut pl = Playlist::new();
        pl.items.push(PlaylistItem {
            path: PathBuf::from("/tmp/video_a.mkv"),
            title: "Episode 1".into(),
            duration_secs: Some(125.0),
            last_position_secs: 0.0,
        });
        pl.items.push(PlaylistItem {
            path: PathBuf::from("/tmp/video_b.mp4"),
            title: "Episode 2".into(),
            duration_secs: Some(240.0),
            last_position_secs: 0.0,
        });
        pl.save_m3u8(&path).unwrap();

        let mut loaded = Playlist::new();
        let count = loaded.load_m3u(&path).unwrap();
        let _ = fs::remove_file(&path);
        assert_eq!(count, 2);
        assert_eq!(loaded.items[0].title, "Episode 1");
        assert_eq!(loaded.items[0].duration_secs, Some(125.0));
        assert_eq!(loaded.items[1].path, PathBuf::from("/tmp/video_b.mp4"));
    }

    #[test]
    fn test_queue_navigation_and_reorder() {
        let mut pl = Playlist::new();
        for name in ["a.mkv", "b.mkv", "c.mkv"] {
            pl.items.push(PlaylistItem::from_path(PathBuf::from(name)));
        }
        pl.set_current(0);
        assert_eq!(pl.next_index(false), Some(1));
        pl.set_current(2);
        assert_eq!(pl.next_index(false), None);
        pl.repeat = RepeatMode::All;
        assert_eq!(pl.next_index(false), Some(0));
        pl.repeat = RepeatMode::One;
        assert_eq!(pl.next_index(false), Some(2));

        pl.move_up(2);
        assert_eq!(pl.current, Some(1));
        assert_eq!(pl.items[1].title, "c.mkv");
    }
}
