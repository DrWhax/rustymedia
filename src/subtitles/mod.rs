//! Pure-Rust subtitle parser and track manager supporting SRT, WebVTT, ASS/SSA,
//! Blu-ray PGS bitmaps (`S_HDMV/PGS` / `.sup`), and embedded container subtitles.

pub mod pgs;
pub mod vobsub;

use crate::demux::{Packet, SubtitleCodec};
use anyhow::{Context, Result};
pub use pgs::BitmapSubtitle;
use pgs::{PgsDecoder, PgsEvent};
use vobsub::VobSubDecoder;
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SubAlignment {
    BottomLeft,
    BottomCenter,
    BottomRight,
    MiddleLeft,
    MiddleCenter,
    MiddleRight,
    TopLeft,
    TopCenter,
    TopRight,
}

impl SubAlignment {
    pub fn from_numpad(n: u8) -> Self {
        match n {
            1 => Self::BottomLeft,
            2 => Self::BottomCenter,
            3 => Self::BottomRight,
            4 => Self::MiddleLeft,
            5 => Self::MiddleCenter,
            6 => Self::MiddleRight,
            7 => Self::TopLeft,
            8 => Self::TopCenter,
            9 => Self::TopRight,
            _ => Self::BottomCenter,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StyledSpan {
    pub text: String,
    pub bold: bool,
    pub italic: bool,
    pub underline: bool,
    /// Optional RGB color override `[r, g, b]`.
    pub color: Option<[u8; 3]>,
}

#[derive(Debug, Clone)]
pub struct SubtitleCue {
    pub start_ns: i64,
    pub end_ns: i64,
    pub alignment: SubAlignment,
    pub lines: Vec<Vec<StyledSpan>>,
    pub bitmap: Option<BitmapSubtitle>,
}

impl SubtitleCue {
    pub fn plain_text(&self) -> String {
        self.lines
            .iter()
            .map(|line| {
                line.iter()
                    .map(|s| s.text.as_str())
                    .collect::<String>()
            })
            .collect::<Vec<_>>()
            .join("\n")
    }
}

#[derive(Debug, Clone, Default)]
struct AssStyle {
    bold: bool,
    italic: bool,
    underline: bool,
    color: Option<[u8; 3]>,
    alignment: Option<SubAlignment>,
}

#[derive(Debug, Clone)]
pub struct SubtitleTrack {
    pub label: String,
    pub source_track_id: Option<u32>,
    pub codec: SubtitleCodec,
    pub cues: Vec<SubtitleCue>,
    ass_styles: HashMap<String, AssStyle>,
    pgs_dec: Option<PgsDecoder>,
    vobsub_dec: Option<VobSubDecoder>,
}

impl SubtitleTrack {
    pub fn new_embedded(
        label: String,
        track_id: u32,
        codec: SubtitleCodec,
        extradata: &[u8],
    ) -> Self {
        let ass_styles = if codec == SubtitleCodec::Ass && !extradata.is_empty() {
            let hdr = String::from_utf8_lossy(extradata);
            parse_ass_styles(&hdr)
        } else {
            HashMap::new()
        };
        let pgs_dec = if codec == SubtitleCodec::Pgs {
            Some(PgsDecoder::new())
        } else {
            None
        };
        let vobsub_dec = if codec == SubtitleCodec::VobSub {
            Some(VobSubDecoder::from_idx_header(extradata))
        } else {
            None
        };
        Self {
            label,
            source_track_id: Some(track_id),
            codec,
            cues: Vec::new(),
            ass_styles,
            pgs_dec,
            vobsub_dec,
        }
    }

    pub fn from_file(path: &Path) -> Result<Self> {
        let raw = fs::read(path).with_context(|| format!("read subtitle {}", path.display()))?;
        let label = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("External Subtitle")
            .to_string();

        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .map(|s| s.to_ascii_lowercase());

        if ext.as_deref() == Some("sup") || raw.starts_with(b"PG") {
            let mut track = Self {
                label,
                source_track_id: None,
                codec: SubtitleCodec::Pgs,
                cues: Vec::new(),
                ass_styles: HashMap::new(),
                pgs_dec: None,
                vobsub_dec: None,
            };
            for ev in PgsDecoder::parse_sup_file(&raw) {
                track.apply_pgs_event(ev);
            }
            return Ok(track);
        }

        if ext.as_deref() == Some("idx") {
            let decoded = vobsub::parse_idx_sub_files(path)?;
            let cues = decoded
                .into_iter()
                .map(|(start_ns, end_ns, bmp)| SubtitleCue {
                    start_ns,
                    end_ns,
                    alignment: SubAlignment::BottomCenter,
                    lines: Vec::new(),
                    bitmap: Some(bmp),
                })
                .collect();
            return Ok(Self {
                label,
                source_track_id: None,
                codec: SubtitleCodec::VobSub,
                cues,
                ass_styles: HashMap::new(),
                pgs_dec: None,
                vobsub_dec: None,
            });
        }

        let text = decode_subtitle_bytes(&raw);

        let (codec, cues, ass_styles) = if ext.as_deref() == Some("ass")
            || ext.as_deref() == Some("ssa")
            || text.contains("[Events]")
        {
            let styles = parse_ass_styles(&text);
            let cues = parse_ass_document(&text, &styles);
            (SubtitleCodec::Ass, cues, styles)
        } else if ext.as_deref() == Some("vtt") || text.trim_start().starts_with("WEBVTT") {
            (SubtitleCodec::WebVtt, parse_vtt(&text), HashMap::new())
        } else {
            (SubtitleCodec::SubRip, parse_srt(&text), HashMap::new())
        };

        Ok(Self {
            label,
            source_track_id: None,
            codec,
            cues,
            ass_styles,
            pgs_dec: None,
            vobsub_dec: None,
        })
    }

    fn apply_pgs_event(&mut self, ev: PgsEvent) {
        match ev {
            PgsEvent::Clear { pts_ns } => {
                if let Some(last) = self.cues.last_mut() {
                    if last.bitmap.is_some() && pts_ns >= last.start_ns {
                        last.end_ns = pts_ns;
                    }
                }
            }
            PgsEvent::Display { pts_ns, bitmap } => {
                if let Some(last) = self.cues.last_mut() {
                    if last.bitmap.is_some() && pts_ns >= last.start_ns && last.end_ns > pts_ns {
                        last.end_ns = pts_ns;
                    }
                }
                // Avoid duplicates on seek re-reads
                if !self
                    .cues
                    .iter()
                    .any(|c| c.bitmap.is_some() && (c.start_ns - pts_ns).abs() < 1_000_000)
                {
                    self.cues.push(SubtitleCue {
                        start_ns: pts_ns,
                        end_ns: pts_ns + 10_000_000_000, // default 10s until Clear event arrives
                        alignment: SubAlignment::BottomCenter,
                        lines: Vec::new(),
                        bitmap: Some(bitmap),
                    });
                    // Keep memory bounded for streaming embedded PGS tracks
                    if self.source_track_id.is_some() && self.cues.len() > 48 {
                        let excess = self.cues.len() - 48;
                        self.cues.drain(0..excess);
                    }
                }
            }
        }
    }

    /// Push a demuxed embedded subtitle packet into this track.
    pub fn push_packet(&mut self, pkt: &Packet) {
        if self.codec == SubtitleCodec::Pgs {
            let events = self
                .pgs_dec
                .get_or_insert_with(PgsDecoder::new)
                .push_packet(&pkt.data, pkt.pts_ns);
            for ev in events {
                self.apply_pgs_event(ev);
            }
            return;
        }
        if self.codec == SubtitleCodec::VobSub {
            let dec = self
                .vobsub_dec
                .get_or_insert_with(|| VobSubDecoder::from_idx_header(&[]));
            if let Some((start_ns, end_ns, bmp)) =
                dec.decode_packet(&pkt.data, pkt.pts_ns, pkt.duration_ns as i64)
            {
                if !self
                    .cues
                    .iter()
                    .any(|c| c.bitmap.is_some() && (c.start_ns - start_ns).abs() < 1_000_000)
                {
                    self.cues.push(SubtitleCue {
                        start_ns,
                        end_ns,
                        alignment: SubAlignment::BottomCenter,
                        lines: Vec::new(),
                        bitmap: Some(bmp),
                    });
                    if self.cues.len() > 48 {
                        let excess = self.cues.len() - 48;
                        self.cues.drain(0..excess);
                    }
                }
            }
            return;
        }

        let start_ns = pkt.pts_ns;
        let dur_ns = if pkt.duration_ns > 0 {
            pkt.duration_ns as i64
        } else {
            3_000_000_000 // default 3s if container omits duration
        };
        let end_ns = start_ns + dur_ns;

        let cue = match self.codec {
            SubtitleCodec::Pgs | SubtitleCodec::VobSub => return,
            SubtitleCodec::SubRip | SubtitleCodec::WebVtt => {
                let text = extract_text_packet(&pkt.data, self.codec);
                if text.trim().is_empty() {
                    return;
                }
                let (alignment, lines) = parse_html_rich_text(&text);
                SubtitleCue {
                    start_ns,
                    end_ns,
                    alignment,
                    lines,
                    bitmap: None,
                }
            }
            SubtitleCodec::MovText => {
                let text = extract_tx3g(&pkt.data);
                if text.trim().is_empty() {
                    return;
                }
                let (alignment, lines) = parse_html_rich_text(&text);
                SubtitleCue {
                    start_ns,
                    end_ns,
                    alignment,
                    lines,
                    bitmap: None,
                }
            }
            SubtitleCodec::Ass => {
                let raw = String::from_utf8_lossy(&pkt.data);
                // MKV ASS packet format: ReadOrder,Layer,Style,Name,MarginL,MarginR,MarginV,Effect,Text
                let mut fields = raw.splitn(9, ',');
                let _read_order = fields.next();
                let _layer = fields.next();
                let style_name = fields.next().unwrap_or("Default").trim();
                let _name = fields.next();
                let _ml = fields.next();
                let _mr = fields.next();
                let _mv = fields.next();
                let _effect = fields.next();
                let dialogue_text = fields.next().unwrap_or(raw.as_ref());
                let style = self.ass_styles.get(style_name).cloned().unwrap_or_default();
                let (alignment, lines) = parse_ass_rich_text(dialogue_text, &style);
                if lines.is_empty() {
                    return;
                }
                SubtitleCue {
                    start_ns,
                    end_ns,
                    alignment,
                    lines,
                    bitmap: None,
                }
            }
        };

        // Avoid duplicate cues on seek re-reads
        if !self.cues.iter().any(|c| {
            (c.start_ns - cue.start_ns).abs() < 1_000_000 && c.plain_text() == cue.plain_text()
        }) {
            self.cues.push(cue);
        }
    }

    /// Return all active cues at `time_ns` (after applying user `offset_ms`).
    pub fn active_cues(&self, time_ns: i64, offset_ms: i64) -> Vec<&SubtitleCue> {
        let t = time_ns - offset_ms * 1_000_000;
        self.cues
            .iter()
            .filter(|c| t >= c.start_ns && t <= c.end_ns)
            .collect()
    }
}

/// Discover sidecar subtitle files matching a video's stem in the same directory.
pub fn discover_sidecar_subtitles(video_path: &Path) -> Vec<PathBuf> {
    let Some(parent) = video_path.parent() else {
        return Vec::new();
    };
    let Some(stem) = video_path.file_stem().and_then(|s| s.to_str()) else {
        return Vec::new();
    };
    let stem_lower = stem.to_ascii_lowercase();
    let mut found = Vec::new();
    if let Ok(entries) = fs::read_dir(parent) {
        for entry in entries.flatten() {
            let p = entry.path();
            if !p.is_file() {
                continue;
            }
            let ext = p
                .extension()
                .and_then(|e| e.to_str())
                .map(|s| s.to_ascii_lowercase());
            if !matches!(ext.as_deref(), Some("srt" | "vtt" | "ass" | "ssa" | "sup" | "idx")) {
                continue;
            }
            if let Some(sub_stem) = p.file_stem().and_then(|s| s.to_str()) {
                let sub_lower = sub_stem.to_ascii_lowercase();
                if sub_lower == stem_lower || sub_lower.starts_with(&format!("{stem_lower}.")) {
                    found.push(p);
                }
            }
        }
    }
    found.sort();
    found
}

fn decode_subtitle_bytes(raw: &[u8]) -> String {
    // Handle UTF-8 BOM, UTF-16 LE BOM, UTF-16 BE BOM, or fallback Latin-1/UTF-8 lossy
    if raw.starts_with(&[0xEF, 0xBB, 0xBF]) {
        return String::from_utf8_lossy(&raw[3..]).replace("\r\n", "\n");
    }
    if raw.starts_with(&[0xFF, 0xFE]) && raw.len() >= 2 {
        let u16s: Vec<u16> = raw[2..]
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        return String::from_utf16_lossy(&u16s).replace("\r\n", "\n");
    }
    if raw.starts_with(&[0xFE, 0xFF]) && raw.len() >= 2 {
        let u16s: Vec<u16> = raw[2..]
            .chunks_exact(2)
            .map(|c| u16::from_be_bytes([c[0], c[1]]))
            .collect();
        return String::from_utf16_lossy(&u16s).replace("\r\n", "\n");
    }
    String::from_utf8_lossy(raw).replace("\r\n", "\n")
}

fn extract_tx3g(data: &[u8]) -> String {
    if data.len() < 2 {
        return String::new();
    }
    let len = u16::from_be_bytes([data[0], data[1]]) as usize;
    let end = (2 + len).min(data.len());
    String::from_utf8_lossy(&data[2..end]).to_string()
}

fn extract_text_packet(data: &[u8], codec: SubtitleCodec) -> String {
    if codec == SubtitleCodec::WebVtt {
        // MP4 wvtt samples contain ISO boxes (`vttc` -> `payl`)
        if let Some(payl) = find_mp4_payl(data) {
            return String::from_utf8_lossy(payl).to_string();
        }
    }
    String::from_utf8_lossy(data).to_string()
}

fn find_mp4_payl(data: &[u8]) -> Option<&[u8]> {
    let mut pos = 0usize;
    while pos + 8 <= data.len() {
        let size = u32::from_be_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]])
            as usize;
        if size < 8 || pos + size > data.len() {
            return None;
        }
        let tag = &data[pos + 4..pos + 8];
        let body = &data[pos + 8..pos + size];
        if tag == b"payl" {
            return Some(body);
        }
        if tag == b"vttc" {
            if let Some(found) = find_mp4_payl(body) {
                return Some(found);
            }
        }
        pos += size;
    }
    None
}

// ============================================================================
// SRT & WebVTT Parsers
// ============================================================================

pub fn parse_srt(input: &str) -> Vec<SubtitleCue> {
    let mut cues = Vec::new();
    let lines: Vec<&str> = input.lines().collect();
    let mut i = 0usize;
    while i < lines.len() {
        let line = lines[i].trim();
        if line.contains("-->") {
            if let Some((start_ns, end_ns)) = parse_timestamp_range(line) {
                i += 1;
                let mut text_lines = Vec::new();
                while i < lines.len() && !lines[i].trim().is_empty() {
                    text_lines.push(lines[i]);
                    i += 1;
                }
                let joined = text_lines.join("\n");
                if !joined.trim().is_empty() {
                    let (alignment, styled) = parse_html_rich_text(&joined);
                    cues.push(SubtitleCue {
                        start_ns,
                        end_ns,
                        alignment,
                        lines: styled,
                        bitmap: None,
                    });
                }
                continue;
            }
        }
        i += 1;
    }
    cues.sort_by_key(|c| c.start_ns);
    cues
}

pub fn parse_vtt(input: &str) -> Vec<SubtitleCue> {
    let mut cues = Vec::new();
    let lines: Vec<&str> = input.lines().collect();
    let mut i = 0usize;
    while i < lines.len() {
        let line = lines[i].trim();
        if line.starts_with("NOTE") || line.starts_with("STYLE") || line.starts_with("REGION") {
            while i < lines.len() && !lines[i].trim().is_empty() {
                i += 1;
            }
            i += 1;
            continue;
        }
        if line.contains("-->") {
            if let Some((start_ns, end_ns)) = parse_timestamp_range(line) {
                let mut alignment = SubAlignment::BottomCenter;
                if line.contains("line:0") || line.contains("line:10%") {
                    alignment = SubAlignment::TopCenter;
                }
                i += 1;
                let mut text_lines = Vec::new();
                while i < lines.len() && !lines[i].trim().is_empty() {
                    text_lines.push(lines[i]);
                    i += 1;
                }
                let joined = text_lines.join("\n");
                if !joined.trim().is_empty() {
                    let (parsed_align, styled) = parse_html_rich_text(&joined);
                    let final_align = if parsed_align != SubAlignment::BottomCenter {
                        parsed_align
                    } else {
                        alignment
                    };
                    cues.push(SubtitleCue {
                        start_ns,
                        end_ns,
                        alignment: final_align,
                        lines: styled,
                        bitmap: None,
                    });
                }
                continue;
            }
        }
        i += 1;
    }
    cues.sort_by_key(|c| c.start_ns);
    cues
}

fn parse_timestamp_range(line: &str) -> Option<(i64, i64)> {
    let (left, right) = line.split_once("-->")?;
    let start_str = left.trim();
    let end_str = right.split_whitespace().next()?;
    let start = parse_hms_timestamp(start_str)?;
    let end = parse_hms_timestamp(end_str)?;
    Some((start, end))
}

/// Parses `HH:MM:SS,mmm`, `HH:MM:SS.mmm`, `MM:SS.mmm`, or ASS `H:MM:SS.cc`.
fn parse_hms_timestamp(s: &str) -> Option<i64> {
    let s = s.trim();
    let (hms, frac_str) = if let Some((a, b)) = s.split_once(',') {
        (a, Some(b))
    } else if let Some((a, b)) = s.split_once('.') {
        (a, Some(b))
    } else {
        (s, None)
    };

    let parts: Vec<&str> = hms.split(':').collect();
    let (h, m, sec): (i64, i64, i64) = match parts.len() {
        3 => (
            parts[0].parse().ok()?,
            parts[1].parse().ok()?,
            parts[2].parse().ok()?,
        ),
        2 => (0, parts[0].parse().ok()?, parts[1].parse().ok()?),
        _ => return None,
    };

    let frac_ns: i64 = match frac_str {
        Some(f) if !f.is_empty() => {
            let digits: String = f.chars().take_while(|c| c.is_ascii_digit()).collect();
            let val: i64 = digits.parse().ok()?;
            match digits.len() {
                1 => val * 100_000_000,
                2 => val * 10_000_000, // centiseconds (ASS)
                3 => val * 1_000_000,  // milliseconds (SRT/VTT)
                _ => val * 1_000_000 / 10i64.pow((digits.len() - 3) as u32),
            }
        }
        _ => 0,
    };

    Some((h * 3600 + m * 60 + sec) * 1_000_000_000 + frac_ns)
}

// ============================================================================
// ASS / SSA Parser
// ============================================================================

fn parse_ass_styles(input: &str) -> HashMap<String, AssStyle> {
    let mut styles = HashMap::new();
    let mut in_styles = false;
    let mut format_cols: Vec<String> = Vec::new();

    for raw_line in input.lines() {
        let line = raw_line.trim();
        if line.starts_with('[') && line.ends_with(']') {
            let sec = line.to_ascii_lowercase();
            in_styles = sec == "[v4+ styles]" || sec == "[v4 styles]";
            continue;
        }
        if !in_styles {
            continue;
        }
        if let Some(rest) = line.strip_prefix("Format:") {
            format_cols = rest
                .split(',')
                .map(|c| c.trim().to_ascii_lowercase())
                .collect();
        } else if let Some(rest) = line.strip_prefix("Style:") {
            let vals: Vec<&str> = rest.split(',').map(|s| s.trim()).collect();
            let mut name = String::new();
            let mut st = AssStyle::default();
            for (idx, col) in format_cols.iter().enumerate() {
                let Some(&v) = vals.get(idx) else { continue };
                match col.as_str() {
                    "name" => name = v.to_string(),
                    "primarycolour" => st.color = parse_ass_color(v),
                    "bold" => st.bold = v == "-1" || v == "1",
                    "italic" => st.italic = v == "-1" || v == "1",
                    "underline" => st.underline = v == "-1" || v == "1",
                    "alignment" => {
                        if let Ok(n) = v.parse::<u8>() {
                            st.alignment = Some(SubAlignment::from_numpad(n));
                        }
                    }
                    _ => {}
                }
            }
            if !name.is_empty() {
                styles.insert(name, st);
            }
        }
    }
    styles
}

fn parse_ass_document(input: &str, styles: &HashMap<String, AssStyle>) -> Vec<SubtitleCue> {
    let mut cues = Vec::new();
    let mut in_events = false;
    let mut format_cols: Vec<String> = Vec::new();

    for raw_line in input.lines() {
        let line = raw_line.trim();
        if line.starts_with('[') && line.ends_with(']') {
            in_events = line.eq_ignore_ascii_case("[events]");
            continue;
        }
        if !in_events {
            continue;
        }
        if let Some(rest) = line.strip_prefix("Format:") {
            format_cols = rest
                .split(',')
                .map(|c| c.trim().to_ascii_lowercase())
                .collect();
        } else if let Some(rest) = line.strip_prefix("Dialogue:") {
            let num_cols = format_cols.len().max(10);
            let vals: Vec<&str> = rest.splitn(num_cols, ',').collect();
            let mut start_ns = None;
            let mut end_ns = None;
            let mut style_name = "Default";
            let mut text = "";

            if format_cols.is_empty() {
                // Default ASS column order
                if vals.len() >= 10 {
                    start_ns = parse_hms_timestamp(vals[1]);
                    end_ns = parse_hms_timestamp(vals[2]);
                    style_name = vals[3].trim();
                    text = vals[9];
                }
            } else {
                for (idx, col) in format_cols.iter().enumerate() {
                    let Some(&v) = vals.get(idx) else { continue };
                    match col.as_str() {
                        "start" => start_ns = parse_hms_timestamp(v),
                        "end" => end_ns = parse_hms_timestamp(v),
                        "style" => style_name = v.trim(),
                        "text" => text = v,
                        _ => {}
                    }
                }
            }

            if let (Some(s), Some(e)) = (start_ns, end_ns) {
                let base_style = styles.get(style_name).cloned().unwrap_or_default();
                let (alignment, styled) = parse_ass_rich_text(text, &base_style);
                if !styled.is_empty() {
                    cues.push(SubtitleCue {
                        start_ns: s,
                        end_ns: e,
                        alignment,
                        lines: styled,
                        bitmap: None,
                    });
                }
            }
        }
    }
    cues.sort_by_key(|c| c.start_ns);
    cues
}

/// Parses ASS color `&HAABBGGRR` or `&HBBGGRR&` into RGB `[r, g, b]`.
fn parse_ass_color(s: &str) -> Option<[u8; 3]> {
    let hex = s
        .trim()
        .trim_start_matches('&')
        .trim_start_matches(['H', 'h'])
        .trim_end_matches('&');
    let val = u32::from_str_radix(hex, 16).ok()?;
    let r = (val & 0xFF) as u8;
    let g = ((val >> 8) & 0xFF) as u8;
    let b = ((val >> 16) & 0xFF) as u8;
    Some([r, g, b])
}

fn parse_html_color(s: &str) -> Option<[u8; 3]> {
    let s = s.trim().trim_matches(['"', '\'']);
    if let Some(hex) = s.strip_prefix('#') {
        if hex.len() == 6 {
            let r = u8::from_str_radix(&hex[0..2], 16).ok()?;
            let g = u8::from_str_radix(&hex[2..4], 16).ok()?;
            let b = u8::from_str_radix(&hex[4..6], 16).ok()?;
            return Some([r, g, b]);
        }
    }
    match s.to_ascii_lowercase().as_str() {
        "white" => Some([255, 255, 255]),
        "yellow" => Some([255, 255, 0]),
        "cyan" | "aqua" => Some([0, 255, 255]),
        "red" => Some([255, 80, 80]),
        "green" | "lime" => Some([80, 255, 80]),
        "blue" => Some([100, 160, 255]),
        "orange" => Some([255, 165, 0]),
        "magenta" => Some([255, 100, 255]),
        _ => None,
    }
}

fn decode_html_entities(s: &str) -> String {
    if !s.contains('&') {
        return s.to_string();
    }
    s.replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&apos;", "'")
        .replace("&nbsp;", " ")
        .replace("&rlm;", "")
        .replace("&lrm;", "")
}

/// Parse SRT/WebVTT text with basic HTML tags (`<b>`, `<i>`, `<u>`, `<font color="...">`) and optional `{\anN}`.
fn parse_html_rich_text(input: &str) -> (SubAlignment, Vec<Vec<StyledSpan>>) {
    let decoded = decode_html_entities(input);
    let input = decoded.as_str();
    let mut alignment = SubAlignment::BottomCenter;
    let mut bold = false;
    let mut italic = false;
    let mut underline = false;
    let mut color: Option<[u8; 3]> = None;

    let mut lines: Vec<Vec<StyledSpan>> = vec![Vec::new()];
    let mut buf = String::new();

    let flush = |buf: &mut String,
                 lines: &mut Vec<Vec<StyledSpan>>,
                 bold: bool,
                 italic: bool,
                 underline: bool,
                 color: Option<[u8; 3]>| {
        if !buf.is_empty() {
            lines.last_mut().unwrap().push(StyledSpan {
                text: std::mem::take(buf),
                bold,
                italic,
                underline,
                color,
            });
        }
    };

    let chars: Vec<char> = input.chars().collect();
    let mut i = 0usize;
    while i < chars.len() {
        if chars[i] == '\n' {
            flush(&mut buf, &mut lines, bold, italic, underline, color);
            lines.push(Vec::new());
            i += 1;
            continue;
        }
        if chars[i] == '{' && i + 1 < chars.len() && chars[i + 1] == '\\' {
            if let Some(rel_end) = chars[i..].iter().position(|&c| c == '}') {
                let tag: String = chars[i + 1..i + rel_end].iter().collect();
                if let Some(idx) = tag.find("\\an") {
                    if let Some(ch) = tag[idx + 3..].chars().next() {
                        if let Some(d) = ch.to_digit(10) {
                            alignment = SubAlignment::from_numpad(d as u8);
                        }
                    }
                }
                i += rel_end + 1;
                continue;
            }
        }
        if chars[i] == '<' {
            if let Some(rel_end) = chars[i..].iter().position(|&c| c == '>') {
                let tag: String = chars[i + 1..i + rel_end].iter().collect();
                let lower = tag.trim().to_ascii_lowercase();
                flush(&mut buf, &mut lines, bold, italic, underline, color);
                match lower.as_str() {
                    "b" => bold = true,
                    "/b" => bold = false,
                    "i" => italic = true,
                    "/i" => italic = false,
                    "u" => underline = true,
                    "/u" => underline = false,
                    "/font" => color = None,
                    "br" | "br/" | "br /" => lines.push(Vec::new()),
                    _ if lower.starts_with("font ") => {
                        if let Some(ci) = lower.find("color=") {
                            let val = tag[ci + 6..].split_whitespace().next().unwrap_or("");
                            color = parse_html_color(val);
                        }
                    }
                    _ => {}
                }
                i += rel_end + 1;
                continue;
            }
        }
        buf.push(chars[i]);
        i += 1;
    }
    flush(&mut buf, &mut lines, bold, italic, underline, color);
    lines.retain(|l| !l.is_empty());
    (alignment, lines)
}

/// Parse ASS dialogue text with override blocks (`{\i1}`, `{\b1}`, `{\u1}`, `{\c&HBBGGRR&}`, `{\anN}`, `{\r}`) and `\N`, `\n`, `\h`.
fn parse_ass_rich_text(input: &str, base: &AssStyle) -> (SubAlignment, Vec<Vec<StyledSpan>>) {
    let mut alignment = base.alignment.unwrap_or(SubAlignment::BottomCenter);
    let mut bold = base.bold;
    let mut italic = base.italic;
    let mut underline = base.underline;
    let mut color = base.color;

    let mut lines: Vec<Vec<StyledSpan>> = vec![Vec::new()];
    let mut buf = String::new();

    let flush = |buf: &mut String,
                 lines: &mut Vec<Vec<StyledSpan>>,
                 bold: bool,
                 italic: bool,
                 underline: bool,
                 color: Option<[u8; 3]>| {
        if !buf.is_empty() {
            lines.last_mut().unwrap().push(StyledSpan {
                text: std::mem::take(buf),
                bold,
                italic,
                underline,
                color,
            });
        }
    };

    let chars: Vec<char> = input.chars().collect();
    let mut i = 0usize;
    while i < chars.len() {
        if chars[i] == '{' {
            if let Some(rel_end) = chars[i..].iter().position(|&c| c == '}') {
                let block: String = chars[i + 1..i + rel_end].iter().collect();
                flush(&mut buf, &mut lines, bold, italic, underline, color);
                for cmd in block.split('\\').skip(1) {
                    let cmd = cmd.trim();
                    if let Some(rest) = cmd.strip_prefix("an") {
                        if let Some(d) = rest.chars().next().and_then(|c| c.to_digit(10)) {
                            alignment = SubAlignment::from_numpad(d as u8);
                        }
                    } else if let Some(rest) = cmd.strip_prefix('b') {
                        if rest.starts_with('1') || rest.starts_with('7') || rest.starts_with('8') {
                            bold = true;
                        } else if rest.starts_with('0') {
                            bold = false;
                        }
                    } else if let Some(rest) = cmd.strip_prefix('i') {
                        if rest.starts_with('1') {
                            italic = true;
                        } else if rest.starts_with('0') {
                            italic = false;
                        }
                    } else if let Some(rest) = cmd.strip_prefix('u') {
                        if rest.starts_with('1') {
                            underline = true;
                        } else if rest.starts_with('0') {
                            underline = false;
                        }
                    } else if let Some(rest) = cmd.strip_prefix("1c").or_else(|| cmd.strip_prefix('c')) {
                        if let Some(rgb) = parse_ass_color(rest) {
                            color = Some(rgb);
                        }
                    } else if cmd == "r" || cmd.starts_with("r") && !cmd.starts_with("rt") {
                        bold = base.bold;
                        italic = base.italic;
                        underline = base.underline;
                        color = base.color;
                    }
                }
                i += rel_end + 1;
                continue;
            }
        }
        if chars[i] == '\\' && i + 1 < chars.len() {
            match chars[i + 1] {
                'N' | 'n' => {
                    flush(&mut buf, &mut lines, bold, italic, underline, color);
                    lines.push(Vec::new());
                    i += 2;
                    continue;
                }
                'h' => {
                    buf.push(' ');
                    i += 2;
                    continue;
                }
                _ => {}
            }
        }
        buf.push(chars[i]);
        i += 1;
    }

    flush(&mut buf, &mut lines, bold, italic, underline, color);
    lines.retain(|l| !l.is_empty());
    (alignment, lines)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_srt() {
        let srt = "1\n00:00:01,500 --> 00:00:04,250\nHello <i>world</i>!\n<b>Second</b> line\n\n2\n00:00:05,000 --> 00:00:08,000\n<font color=\"#ffff00\">Yellow text</font>\n";
        let cues = parse_srt(srt);
        assert_eq!(cues.len(), 2);
        assert_eq!(cues[0].start_ns, 1_500_000_000);
        assert_eq!(cues[0].end_ns, 4_250_000_000);
        assert_eq!(cues[0].plain_text(), "Hello world!\nSecond line");
        assert!(cues[0].lines[0][1].italic);
        assert!(cues[0].lines[1][0].bold);
        assert_eq!(cues[1].lines[0][0].color, Some([255, 255, 0]));
    }

    #[test]
    fn test_parse_vtt() {
        let vtt = "WEBVTT\n\n00:01.000 --> 00:03.500\nLine one\n\n00:04.000 --> 00:06.000 line:0\nTop subtitle\n";
        let cues = parse_vtt(vtt);
        assert_eq!(cues.len(), 2);
        assert_eq!(cues[0].start_ns, 1_000_000_000);
        assert_eq!(cues[1].alignment, SubAlignment::TopCenter);
    }

    #[test]
    fn test_parse_ass() {
        let ass = "[V4+ Styles]\nFormat: Name, Fontname, Fontsize, PrimaryColour, Bold, Italic, Underline, Alignment\nStyle: Default,Arial,20,&H00FFFFFF,0,0,0,2\n\n[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\nDialogue: 0,0:00:02.50,0:00:05.00,Default,,0,0,0,,{\\an8\\i1\\c&H00FFFF&}Top Yellow\\NSecond\n";
        let styles = parse_ass_styles(ass);
        let cues = parse_ass_document(ass, &styles);
        assert_eq!(cues.len(), 1);
        assert_eq!(cues[0].start_ns, 2_500_000_000);
        assert_eq!(cues[0].alignment, SubAlignment::TopCenter);
        assert_eq!(cues[0].plain_text(), "Top Yellow\nSecond");
        assert!(cues[0].lines[0][0].italic);
        assert_eq!(cues[0].lines[0][0].color, Some([255, 255, 0]));
    }
}
