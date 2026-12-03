//! Zero-dependency persistent user preferences & per-file resume positions
//! stored at `$XDG_CONFIG_HOME/rustymedia/state.conf` (fallback `~/.config/rustymedia/state.conf`).

use crate::playlist::RepeatMode;
use std::fs;
use std::path::{Path, PathBuf};

const MAX_RESUME_ENTRIES: usize = 200;

#[derive(Debug, Clone)]
pub struct AppState {
    pub volume: f32,
    pub muted: bool,
    pub subtitle_enabled: bool,
    pub subtitle_font_scale: f32,
    pub subtitle_bg_opacity: f32,
    pub hq_scaling: bool,
    pub night_mode: bool,
    pub repeat: RepeatMode,
    pub shuffle: bool,
    /// Most-recently-used list of `(canonical_path, position_secs)`.
    pub resume: Vec<(String, f64)>,
}

impl Default for AppState {
    fn default() -> Self {
        Self {
            volume: 1.0,
            muted: false,
            subtitle_enabled: true,
            subtitle_font_scale: 1.0,
            subtitle_bg_opacity: 0.65,
            hq_scaling: true,
            night_mode: false,
            repeat: RepeatMode::Off,
            shuffle: false,
            resume: Vec::new(),
        }
    }
}

impl AppState {
    pub fn config_path() -> Option<PathBuf> {
        if let Ok(xdg) = std::env::var("XDG_CONFIG_HOME") {
            if !xdg.trim().is_empty() {
                return Some(PathBuf::from(xdg).join("rustymedia").join("state.conf"));
            }
        }
        let home = std::env::var("HOME").ok()?;
        Some(PathBuf::from(home).join(".config").join("rustymedia").join("state.conf"))
    }

    pub fn load() -> Self {
        let Some(path) = Self::config_path() else {
            return Self::default();
        };
        Self::load_from(&path)
    }

    pub fn load_from(path: &Path) -> Self {
        let Ok(text) = fs::read_to_string(path) else {
            return Self::default();
        };
        Self::parse(&text)
    }

    pub fn parse(text: &str) -> Self {
        let mut st = Self::default();
        for raw in text.lines() {
            let line = raw.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let Some((k, v)) = line.split_once('=') else {
                continue;
            };
            match k.trim() {
                "volume" => {
                    if let Ok(val) = v.trim().parse::<f32>() {
                        st.volume = val.clamp(0.0, 2.0);
                    }
                }
                "muted" => st.muted = v.trim() == "true",
                "subtitle_enabled" => st.subtitle_enabled = v.trim() != "false",
                "subtitle_font_scale" => {
                    if let Ok(val) = v.trim().parse::<f32>() {
                        st.subtitle_font_scale = val.clamp(0.5, 2.5);
                    }
                }
                "subtitle_bg_opacity" => {
                    if let Ok(val) = v.trim().parse::<f32>() {
                        st.subtitle_bg_opacity = val.clamp(0.0, 1.0);
                    }
                }
                "hq_scaling" => st.hq_scaling = v.trim() != "false",
                "night_mode" => st.night_mode = v.trim() == "true",
                "repeat" => {
                    st.repeat = match v.trim() {
                        "all" => RepeatMode::All,
                        "one" => RepeatMode::One,
                        _ => RepeatMode::Off,
                    };
                }
                "shuffle" => st.shuffle = v.trim() == "true",
                "resume" => {
                    if let Some((secs_s, p)) = v.split_once('\t') {
                        if let Ok(secs) = secs_s.trim().parse::<f64>() {
                            if secs.is_finite() && secs > 0.0 && !p.is_empty() {
                                st.resume.push((p.to_string(), secs));
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        if st.resume.len() > MAX_RESUME_ENTRIES {
            st.resume.truncate(MAX_RESUME_ENTRIES);
        }
        st
    }

    pub fn serialize(&self) -> String {
        let mut out = String::new();
        out.push_str(&format!("volume={:.3}\n", self.volume.clamp(0.0, 2.0)));
        out.push_str(&format!("muted={}\n", self.muted));
        out.push_str(&format!("subtitle_enabled={}\n", self.subtitle_enabled));
        out.push_str(&format!(
            "subtitle_font_scale={:.3}\n",
            self.subtitle_font_scale.clamp(0.5, 2.5)
        ));
        out.push_str(&format!(
            "subtitle_bg_opacity={:.3}\n",
            self.subtitle_bg_opacity.clamp(0.0, 1.0)
        ));
        out.push_str(&format!("hq_scaling={}\n", self.hq_scaling));
        out.push_str(&format!("night_mode={}\n", self.night_mode));
        let rep = match self.repeat {
            RepeatMode::Off => "off",
            RepeatMode::All => "all",
            RepeatMode::One => "one",
        };
        out.push_str(&format!("repeat={rep}\n"));
        out.push_str(&format!("shuffle={}\n", self.shuffle));
        for (p, secs) in self.resume.iter().take(MAX_RESUME_ENTRIES) {
            if !p.contains('\n') && !p.contains('\r') && *secs > 0.0 {
                out.push_str(&format!("resume={:.2}\t{p}\n", secs));
            }
        }
        out
    }

    pub fn save(&self) {
        let Some(path) = Self::config_path() else {
            return;
        };
        let _ = self.save_to(&path);
    }

    pub fn save_to(&self, path: &Path) -> std::io::Result<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let tmp = path.with_extension("conf.tmp");
        fs::write(&tmp, self.serialize())?;
        fs::rename(&tmp, path)?;
        Ok(())
    }

    fn key_for(path: &Path) -> String {
        fs::canonicalize(path)
            .unwrap_or_else(|_| path.to_path_buf())
            .to_string_lossy()
            .into_owned()
    }

    pub fn get_resume(&self, path: &Path) -> Option<f64> {
        let key = Self::key_for(path);
        self.resume.iter().find(|(p, _)| *p == key).map(|(_, s)| *s)
    }

    /// Updates or clears the saved playback position for `path`.
    /// Positions near the start (<5s) or end (within 10s of duration) clear the entry.
    pub fn set_resume(&mut self, path: &Path, pos_secs: f64, dur_secs: f64) {
        let key = Self::key_for(path);
        self.resume.retain(|(p, _)| *p != key);
        let near_end = dur_secs > 15.0 && pos_secs + 10.0 >= dur_secs;
        if pos_secs >= 5.0 && !near_end {
            self.resume.insert(0, (key, pos_secs));
            if self.resume.len() > MAX_RESUME_ENTRIES {
                self.resume.truncate(MAX_RESUME_ENTRIES);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_state_roundtrip() {
        let mut st = AppState::default();
        st.volume = 0.75;
        st.muted = true;
        st.subtitle_font_scale = 1.25;
        st.repeat = RepeatMode::All;
        st.shuffle = true;
        st.resume.push(("/videos/movie.mkv".into(), 1234.5));
        let text = st.serialize();
        let parsed = AppState::parse(&text);
        assert!((parsed.volume - 0.75).abs() < 0.01);
        assert!(parsed.muted);
        assert!((parsed.subtitle_font_scale - 1.25).abs() < 0.01);
        assert_eq!(parsed.repeat, RepeatMode::All);
        assert!(parsed.shuffle);
        assert_eq!(parsed.resume.len(), 1);
        assert_eq!(parsed.resume[0].0, "/videos/movie.mkv");
        assert!((parsed.resume[0].1 - 1234.5).abs() < 0.1);
    }
}
