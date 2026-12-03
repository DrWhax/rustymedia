//! Pure-Rust IVF (`.ivf`) demuxer for VP8, VP9, and AV1 elementary video streams.

use super::{
    ColorInfo, ContainerFormat, Demuxer, MediaInfo, Packet, TrackKind, VideoCodec, VideoTrackInfo,
};
use anyhow::{Result, bail};
use std::io::{Read, Seek, SeekFrom};
use std::time::Duration;

struct IvfFrame {
    offset: u64,
    size: u32,
    pts_ns: i64,
    duration_ns: u64,
    is_keyframe: bool,
}

pub struct IvfDemuxer<R: Read + Seek> {
    reader: R,
    info: MediaInfo,
    frames: Vec<IvfFrame>,
    cursor: usize,
}

impl<R: Read + Seek> IvfDemuxer<R> {
    pub fn open(mut reader: R) -> Result<Self> {
        let file_len = reader.seek(SeekFrom::End(0))?;
        reader.seek(SeekFrom::Start(0))?;

        let mut hdr = [0u8; 32];
        reader.read_exact(&mut hdr)?;
        if &hdr[0..4] != b"DKIF" {
            bail!("not an IVF file");
        }
        let header_size = u16::from_le_bytes([hdr[6], hdr[7]]) as u64;
        let fourcc = &hdr[8..12];
        let codec = match fourcc {
            b"VP80" => VideoCodec::Vp8,
            b"VP90" => VideoCodec::Vp9,
            b"AV01" => VideoCodec::Av1,
            other => VideoCodec::Unknown(String::from_utf8_lossy(other).to_string()),
        };
        let width = u16::from_le_bytes([hdr[12], hdr[13]]) as u32;
        let height = u16::from_le_bytes([hdr[14], hdr[15]]) as u32;
        let tb_den = u32::from_le_bytes([hdr[16], hdr[17], hdr[18], hdr[19]]).max(1);
        let tb_num = u32::from_le_bytes([hdr[20], hdr[21], hdr[22], hdr[23]]).max(1);

        let fps = tb_den as f64 / tb_num as f64;
        let default_dur_ns = ((tb_num as u128 * 1_000_000_000u128) / tb_den as u128) as u64;

        let mut frames = Vec::new();
        let mut pos = header_size.max(32);
        while pos + 12 <= file_len {
            reader.seek(SeekFrom::Start(pos))?;
            let mut fh = [0u8; 12];
            if reader.read_exact(&mut fh).is_err() {
                break;
            }
            let size = u32::from_le_bytes([fh[0], fh[1], fh[2], fh[3]]);
            let pts_ticks = u64::from_le_bytes([
                fh[4], fh[5], fh[6], fh[7], fh[8], fh[9], fh[10], fh[11],
            ]);
            let data_off = pos + 12;
            if data_off + size as u64 > file_len {
                break;
            }
            let pts_ns = ((pts_ticks as u128 * tb_num as u128 * 1_000_000_000u128)
                / tb_den as u128) as i64;
            let mut probe = [0u8; 2];
            let is_kf = if size > 0 && reader.read(&mut probe).unwrap_or(0) >= 1 {
                match codec {
                    VideoCodec::Vp8 => (probe[0] & 0x01) == 0,
                    VideoCodec::Vp9 => (probe[0] & 0x04) == 0,
                    _ => frames.is_empty(),
                }
            } else {
                frames.is_empty()
            };
            frames.push(IvfFrame {
                offset: data_off,
                size,
                pts_ns,
                duration_ns: default_dur_ns,
                is_keyframe: is_kf,
            });
            pos = data_off + size as u64;
        }

        if frames.is_empty() {
            bail!("IVF file contains no frames");
        }

        let dur_ns = frames
            .last()
            .map(|f| f.pts_ns.saturating_add(f.duration_ns as i64))
            .unwrap_or(0);

        let info = MediaInfo {
            container: ContainerFormat::Ivf,
            duration: if dur_ns > 0 {
                Some(Duration::from_nanos(dur_ns as u64))
            } else {
                None
            },
            title: None,
            video_tracks: vec![VideoTrackInfo {
                id: 1,
                codec,
                width,
                height,
                fps: if (1.0..=240.0).contains(&fps) {
                    Some(fps)
                } else {
                    None
                },
                extradata: Vec::new(),
                color: ColorInfo::default(),
                rotation_deg: 0,
                interlaced: false,
                language: None,
                name: None,
            }],
            audio_tracks: Vec::new(),
            subtitle_tracks: Vec::new(),
            chapters: Vec::new(),
            cover_art: None,
        };

        Ok(Self {
            reader,
            info,
            frames,
            cursor: 0,
        })
    }
}

impl<R: Read + Seek + Send> Demuxer for IvfDemuxer<R> {
    fn info(&self) -> &MediaInfo {
        &self.info
    }

    fn next_packet(&mut self) -> Result<Option<Packet>> {
        if self.cursor >= self.frames.len() {
            return Ok(None);
        }
        let f = &self.frames[self.cursor];
        self.cursor += 1;
        self.reader.seek(SeekFrom::Start(f.offset))?;
        let mut data = vec![0u8; f.size as usize];
        self.reader.read_exact(&mut data)?;
        Ok(Some(Packet {
            track_id: 1,
            kind: TrackKind::Video,
            pts_ns: f.pts_ns,
            dts_ns: f.pts_ns,
            duration_ns: f.duration_ns,
            is_keyframe: f.is_keyframe,
            data,
        }))
    }

    fn seek(&mut self, timestamp_ns: i64) -> Result<()> {
        let target = timestamp_ns.max(0);
        let mut best_kf = 0usize;
        for (i, f) in self.frames.iter().enumerate() {
            if f.is_keyframe && f.pts_ns <= target {
                best_kf = i;
            }
            if f.pts_ns > target {
                break;
            }
        }
        self.cursor = best_kf;
        Ok(())
    }
}
