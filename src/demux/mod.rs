pub mod asf;
pub mod audio_file;
pub mod avi;
pub mod flv;
pub mod ivf;
pub mod mkv;
pub mod mp4;
pub mod mpegps;
pub mod ts;

use anyhow::{Context, Result, bail};
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;
use std::time::Duration;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContainerFormat {
    Mp4,
    Mkv,
    WebM,
    Asf,
    MpegTs,
    MpegPs,
    Avi,
    Flv,
    Ivf,
    Audio,
}

impl std::fmt::Display for ContainerFormat {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Mp4 => write!(f, "MP4"),
            Self::Mkv => write!(f, "MKV"),
            Self::WebM => write!(f, "WebM"),
            Self::Asf => write!(f, "WMV/ASF"),
            Self::MpegTs => write!(f, "MPEG-TS"),
            Self::MpegPs => write!(f, "MPEG-PS"),
            Self::Avi => write!(f, "AVI"),
            Self::Flv => write!(f, "FLV"),
            Self::Ivf => write!(f, "IVF"),
            Self::Audio => write!(f, "Audio"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrackKind {
    Video,
    Audio,
    Subtitle,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VideoCodec {
    H264,
    Hevc,
    Vp8,
    Vp9,
    Av1,
    Mpeg2,
    Mjpeg,
    Wmv2,
    Wmv3,
    Vc1,
    Unknown(String),
}

impl std::fmt::Display for VideoCodec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::H264 => write!(f, "H.264 / AVC"),
            Self::Hevc => write!(f, "H.265 / HEVC"),
            Self::Vp8 => write!(f, "VP8"),
            Self::Vp9 => write!(f, "VP9"),
            Self::Av1 => write!(f, "AV1"),
            Self::Mpeg2 => write!(f, "MPEG-2"),
            Self::Mjpeg => write!(f, "MJPEG"),
            Self::Wmv2 => write!(f, "WMV2 (WMV8)"),
            Self::Wmv3 => write!(f, "WMV3 (WMV9)"),
            Self::Vc1 => write!(f, "VC-1"),
            Self::Unknown(s) => write!(f, "Unknown({s})"),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AudioCodec {
    Aac,
    Ac3,
    Eac3,
    Dts,
    Opus,
    Vorbis,
    Mp3,
    Mp2,
    Mp1,
    Flac,
    Alac,
    PcmSignedLe { bits: u16 },
    PcmSignedBe { bits: u16 },
    PcmUnsigned8,
    PcmFloatLe { bits: u16 },
    BlurayLpcm,
    AdpcmMs,
    AdpcmIma,
    WmaV1,
    WmaV2,
    WmaPro,
    Unknown(String),
}

impl std::fmt::Display for AudioCodec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Aac => write!(f, "AAC"),
            Self::Ac3 => write!(f, "AC-3"),
            Self::Eac3 => write!(f, "E-AC-3"),
            Self::Dts => write!(f, "DTS"),
            Self::Opus => write!(f, "Opus"),
            Self::Vorbis => write!(f, "Vorbis"),
            Self::Mp3 => write!(f, "MP3"),
            Self::Mp2 => write!(f, "MP2"),
            Self::Mp1 => write!(f, "MP1"),
            Self::Flac => write!(f, "FLAC"),
            Self::Alac => write!(f, "ALAC"),
            Self::PcmSignedLe { bits } => write!(f, "PCM s{bits}le"),
            Self::PcmSignedBe { bits } => write!(f, "PCM s{bits}be"),
            Self::PcmUnsigned8 => write!(f, "PCM u8"),
            Self::PcmFloatLe { bits } => write!(f, "PCM f{bits}le"),
            Self::BlurayLpcm => write!(f, "Blu-ray LPCM"),
            Self::AdpcmMs => write!(f, "MS ADPCM"),
            Self::AdpcmIma => write!(f, "IMA ADPCM"),
            Self::WmaV1 => write!(f, "WMA v1"),
            Self::WmaV2 => write!(f, "WMA v2"),
            Self::WmaPro => write!(f, "WMA Pro"),
            Self::Unknown(s) => write!(f, "Unknown({s})"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SubtitleCodec {
    SubRip,
    Ass,
    WebVtt,
    MovText,
    Pgs,
    VobSub,
}

impl std::fmt::Display for SubtitleCodec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::SubRip => write!(f, "SRT"),
            Self::Ass => write!(f, "ASS/SSA"),
            Self::WebVtt => write!(f, "WebVTT"),
            Self::MovText => write!(f, "MOV Text"),
            Self::Pgs => write!(f, "PGS"),
            Self::VobSub => write!(f, "VobSub"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ColorMatrix {
    #[default]
    Auto,
    Bt601,
    Bt709,
    Bt2020,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ColorTransfer {
    #[default]
    Sdr,
    /// SMPTE ST 2084 (HDR10 / PQ)
    Pq,
    /// ARIB STD-B67 (HLG)
    Hlg,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ColorPrimaries {
    #[default]
    Auto,
    Bt709,
    Bt2020,
    DisplayP3,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ColorInfo {
    pub matrix: ColorMatrix,
    pub transfer: ColorTransfer,
    pub primaries: ColorPrimaries,
    pub full_range: bool,
    /// Peak content luminance in nits (MaxCLL, 0 = default 1000 nits for HDR).
    pub max_cll: u16,
}

impl ColorInfo {
    pub fn from_cicp(primaries: u16, transfer: u16, matrix: u16, full_range: bool) -> Self {
        let p = match primaries {
            9 => ColorPrimaries::Bt2020,
            11 | 12 => ColorPrimaries::DisplayP3,
            1 => ColorPrimaries::Bt709,
            _ => ColorPrimaries::Auto,
        };
        let t = match transfer {
            16 => ColorTransfer::Pq,
            18 => ColorTransfer::Hlg,
            _ => ColorTransfer::Sdr,
        };
        let m = match matrix {
            9 | 10 => ColorMatrix::Bt2020,
            1 => ColorMatrix::Bt709,
            5 | 6 => ColorMatrix::Bt601,
            _ => ColorMatrix::Auto,
        };
        Self {
            matrix: m,
            transfer: t,
            primaries: p,
            full_range,
            max_cll: 0,
        }
    }

    pub fn is_hdr(&self) -> bool {
        matches!(self.transfer, ColorTransfer::Pq | ColorTransfer::Hlg)
    }

    /// Fill in any unspecified fields from a fallback source (e.g. SPS VUI).
    pub fn merge_fallback(&mut self, fb: ColorInfo) {
        if self.matrix == ColorMatrix::Auto {
            self.matrix = fb.matrix;
        }
        if self.transfer == ColorTransfer::Sdr && fb.transfer != ColorTransfer::Sdr {
            self.transfer = fb.transfer;
        }
        if self.primaries == ColorPrimaries::Auto {
            self.primaries = fb.primaries;
        }
        if !self.full_range && fb.full_range {
            self.full_range = true;
        }
        if self.max_cll == 0 {
            self.max_cll = fb.max_cll;
        }
    }
}

#[derive(Debug, Clone)]
pub struct ChapterInfo {
    pub start_ns: i64,
    #[allow(dead_code)]
    pub end_ns: Option<i64>,
    pub title: String,
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct VideoTrackInfo {
    pub id: u32,
    pub codec: VideoCodec,
    pub width: u32,
    pub height: u32,
    pub fps: Option<f64>,
    pub extradata: Vec<u8>,
    pub color: ColorInfo,
    /// Clockwise display rotation in degrees (0, 90, 180, 270) from container matrix.
    pub rotation_deg: u16,
    /// True if container or bitstream metadata marks the video stream as interlaced.
    pub interlaced: bool,
    pub language: Option<String>,
    pub name: Option<String>,
}

#[derive(Debug, Clone)]
pub struct AudioTrackInfo {
    pub id: u32,
    pub codec: AudioCodec,
    pub sample_rate: u32,
    pub channels: u16,
    pub bits_per_sample: u16,
    pub block_align: u32,
    pub bit_rate: u32,
    pub extradata: Vec<u8>,
    pub language: Option<String>,
    pub name: Option<String>,
}

#[derive(Debug, Clone)]
pub struct SubtitleTrackInfo {
    pub id: u32,
    pub codec: SubtitleCodec,
    pub extradata: Vec<u8>,
    pub language: Option<String>,
    pub name: Option<String>,
    pub default: bool,
}

impl SubtitleTrackInfo {
    pub fn display_label(&self, idx: usize) -> String {
        let mut parts = vec![format!("#{}", idx + 1)];
        if let Some(ref lang) = self.language {
            if !lang.is_empty() && lang != "und" {
                parts.push(lang.to_uppercase());
            }
        }
        if let Some(ref name) = self.name {
            if !name.is_empty() {
                parts.push(name.clone());
            }
        }
        parts.push(self.codec.to_string());
        parts.join(" - ")
    }
}

#[derive(Debug, Clone)]
pub struct MediaInfo {
    pub container: ContainerFormat,
    pub duration: Option<Duration>,
    pub title: Option<String>,
    pub video_tracks: Vec<VideoTrackInfo>,
    pub audio_tracks: Vec<AudioTrackInfo>,
    pub subtitle_tracks: Vec<SubtitleTrackInfo>,
    pub chapters: Vec<ChapterInfo>,
    /// Optional embedded cover art (raw JPEG or PNG bytes).
    pub cover_art: Option<Vec<u8>>,
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct Packet {
    pub track_id: u32,
    pub kind: TrackKind,
    pub pts_ns: i64,
    pub dts_ns: i64,
    pub duration_ns: u64,
    pub is_keyframe: bool,
    pub data: Vec<u8>,
}

pub trait Demuxer: Send {
    fn info(&self) -> &MediaInfo;
    fn next_packet(&mut self) -> Result<Option<Packet>>;
    fn seek(&mut self, timestamp_ns: i64) -> Result<()>;

    /// Extracts all embedded subtitle packets for the given track up front if cheap.
    /// Returns `Ok(None)` if the container does not support instant extraction without scanning.
    fn preload_subtitles(&mut self, _track_id: u32) -> Result<Option<Vec<Packet>>> {
        Ok(None)
    }
}

/// ASF Header Object GUID: 75B22630-668E-11CF-A6D9-00AA0062CE6C
const ASF_MAGIC: [u8; 16] = [
    0x30, 0x26, 0xB2, 0x75, 0x8E, 0x66, 0xCF, 0x11,
    0xA6, 0xD9, 0x00, 0xAA, 0x00, 0x62, 0xCE, 0x6C,
];

/// EBML magic header for Matroska / WebM
const EBML_MAGIC: [u8; 4] = [0x1A, 0x45, 0xDF, 0xA3];

pub fn sniff_container(path: &Path) -> Result<ContainerFormat> {
    let mut f = File::open(path).with_context(|| format!("failed to open {}", path.display()))?;
    let mut header = [0u8; 1024];
    let n = f.read(&mut header)?;
    if n >= 16 && header[..16] == ASF_MAGIC {
        return Ok(ContainerFormat::Asf);
    }
    if n >= 4 && header[..4] == EBML_MAGIC {
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .map(|s| s.to_ascii_lowercase());
        if ext.as_deref() == Some("webm") {
            return Ok(ContainerFormat::WebM);
        }
        return Ok(ContainerFormat::Mkv);
    }
    if n >= 12 && &header[0..4] == b"RIFF" && &header[8..12] == b"AVI " {
        return Ok(ContainerFormat::Avi);
    }
    if n >= 12 && &header[0..4] == b"RIFF" && &header[8..12] == b"WAVE" {
        return Ok(ContainerFormat::Audio);
    }
    if n >= 4 && &header[0..4] == b"DKIF" {
        return Ok(ContainerFormat::Ivf);
    }
    if n >= 3 && &header[0..3] == b"FLV" {
        return Ok(ContainerFormat::Flv);
    }
    if n >= 4 && (&header[0..4] == b"fLaC" || &header[0..4] == b"OggS") {
        return Ok(ContainerFormat::Audio);
    }
    if n >= 8
        && (&header[4..8] == b"ftyp"
            || &header[4..8] == b"moov"
            || &header[4..8] == b"mdat"
            || &header[4..8] == b"free"
            || &header[4..8] == b"wide")
    {
        return Ok(ContainerFormat::Mp4);
    }
    if n >= 4 && header[0] == 0x00 && header[1] == 0x00 && header[2] == 0x01 && header[3] == 0xBA {
        return Ok(ContainerFormat::MpegPs);
    }
    if ts::detect_ts_layout(&header[..n]).is_some() {
        return Ok(ContainerFormat::MpegTs);
    }
    if n >= 3 && &header[0..3] == b"ID3" {
        return Ok(ContainerFormat::Audio);
    }
    if n >= 4
        && (header[0..4] == [0x7F, 0xFE, 0x80, 0x01]
            || header[0..4] == [0xFE, 0x7F, 0x01, 0x80]
            || header[0..4] == [0x1F, 0xFF, 0xE8, 0x00]
            || header[0..4] == [0xFF, 0x1F, 0x00, 0xE8])
    {
        return Ok(ContainerFormat::Audio);
    }
    if n >= 2 && header[0] == 0x0B && header[1] == 0x77 {
        return Ok(ContainerFormat::Audio);
    }

    // Fallback by extension
    match path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .as_deref()
    {
        Some("mp4" | "m4v" | "mov" | "m4a") => Ok(ContainerFormat::Mp4),
        Some("mkv") => Ok(ContainerFormat::Mkv),
        Some("webm") => Ok(ContainerFormat::WebM),
        Some("wmv" | "asf" | "wma") => Ok(ContainerFormat::Asf),
        Some("ts" | "m2ts" | "mts") => Ok(ContainerFormat::MpegTs),
        Some("mpg" | "mpeg" | "vob") => Ok(ContainerFormat::MpegPs),
        Some("avi") => Ok(ContainerFormat::Avi),
        Some("flv") => Ok(ContainerFormat::Flv),
        Some("ivf") => Ok(ContainerFormat::Ivf),
        Some("wav" | "flac" | "mp3" | "ogg" | "oga" | "opus" | "aac" | "ac3" | "eac3" | "dts") => {
            Ok(ContainerFormat::Audio)
        }
        _ => bail!("unrecognized container format for {}", path.display()),
    }
}

pub fn open_demuxer(path: &Path) -> Result<Box<dyn Demuxer>> {
    let kind = sniff_container(path)?;
    match kind {
        ContainerFormat::Mp4 => {
            let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
            let demux = mp4::Mp4Demuxer::open(BufReader::new(file))?;
            Ok(Box::new(demux))
        }
        ContainerFormat::Mkv | ContainerFormat::WebM => {
            let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
            let demux = mkv::MkvDemuxer::open(BufReader::new(file))?;
            Ok(Box::new(demux))
        }
        ContainerFormat::Asf => {
            let demux = asf::AsfDemuxer::open(path)?;
            Ok(Box::new(demux))
        }
        ContainerFormat::MpegTs => {
            let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
            let demux = ts::TsDemuxer::open(BufReader::new(file))?;
            Ok(Box::new(demux))
        }
        ContainerFormat::MpegPs => {
            let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
            let demux = mpegps::MpegPsDemuxer::open(BufReader::new(file))?;
            Ok(Box::new(demux))
        }
        ContainerFormat::Avi => {
            let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
            let demux = avi::AviDemuxer::open(BufReader::new(file))?;
            Ok(Box::new(demux))
        }
        ContainerFormat::Flv => {
            let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
            let demux = flv::FlvDemuxer::open(BufReader::new(file))?;
            Ok(Box::new(demux))
        }
        ContainerFormat::Ivf => {
            let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
            let demux = ivf::IvfDemuxer::open(BufReader::new(file))?;
            Ok(Box::new(demux))
        }
        ContainerFormat::Audio => {
            let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
            let demux = audio_file::AudioFileDemuxer::open(BufReader::new(file))?;
            Ok(Box::new(demux))
        }
    }
}

pub(crate) fn read_exact_at<R: Read + Seek>(r: &mut R, offset: u64, len: usize) -> Result<Vec<u8>> {
    r.seek(SeekFrom::Start(offset))?;
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf)?;
    Ok(buf)
}
