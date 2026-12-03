//! Pure-Rust FLV (`.flv`) demuxer.
//!
//! Supports H.264 (AVC), Enhanced FLV HEVC/AV1/VP9, AAC (`AudioSpecificConfig` + raw),
//! MP3, and PCM audio, with full tag indexing and instant keyframe seeking.

use super::{
    AudioCodec, AudioTrackInfo, ColorInfo, ContainerFormat, Demuxer, MediaInfo, Packet, TrackKind,
    VideoCodec, VideoTrackInfo,
};
use anyhow::{Result, bail};
use std::io::{Read, Seek, SeekFrom};
use std::time::Duration;

struct FlvSample {
    track_id: u32,
    kind: TrackKind,
    offset: u64,
    size: u32,
    pts_ns: i64,
    dts_ns: i64,
    is_keyframe: bool,
}

pub struct FlvDemuxer<R: Read + Seek> {
    reader: R,
    info: MediaInfo,
    samples: Vec<FlvSample>,
    cursor: usize,
}

impl<R: Read + Seek> FlvDemuxer<R> {
    pub fn open(mut reader: R) -> Result<Self> {
        let file_len = reader.seek(SeekFrom::End(0))?;
        reader.seek(SeekFrom::Start(0))?;

        let mut hdr = [0u8; 9];
        reader.read_exact(&mut hdr)?;
        if &hdr[0..3] != b"FLV" {
            bail!("not an FLV file");
        }
        let data_offset = u32::from_be_bytes([hdr[5], hdr[6], hdr[7], hdr[8]]) as u64;

        let mut video_codec: Option<VideoCodec> = None;
        let mut video_extradata: Vec<u8> = Vec::new();
        let mut audio_codec: Option<AudioCodec> = None;
        let mut audio_extradata: Vec<u8> = Vec::new();
        let mut audio_sr: u32 = 44_100;
        let mut audio_ch: u16 = 2;
        let mut audio_bits: u16 = 16;

        let mut samples = Vec::new();
        let mut video_pts_list: Vec<i64> = Vec::new();
        let mut pos = data_offset + 4; // skip PreviousTagSize0

        while pos + 11 <= file_len {
            reader.seek(SeekFrom::Start(pos))?;
            let mut th = [0u8; 11];
            if reader.read_exact(&mut th).is_err() {
                break;
            }
            let tag_type = th[0] & 0x1F;
            let data_size = ((th[1] as u32) << 16) | ((th[2] as u32) << 8) | th[3] as u32;
            let ts_ms = (((th[7] as u32) << 24)
                | ((th[4] as u32) << 16)
                | ((th[5] as u32) << 8)
                | th[6] as u32) as i64;
            let payload_pos = pos + 11;
            let next_pos = payload_pos + data_size as u64 + 4;
            if payload_pos + data_size as u64 > file_len {
                break;
            }

            match tag_type {
                9 if data_size >= 2 => {
                    // Video tag
                    let mut vh = [0u8; 8];
                    let read_len = (data_size as usize).min(8);
                    reader.read_exact(&mut vh[..read_len])?;
                    let is_ext = (vh[0] & 0x80) != 0;
                    if is_ext && read_len >= 5 {
                        // Enhanced FLV (ExVideoTagHeader)
                        let frame_type = (vh[0] >> 4) & 0x07;
                        let pkt_type = vh[0] & 0x0F;
                        let fourcc = &vh[1..5];
                        let codec = match fourcc {
                            b"hvc1" => VideoCodec::Hevc,
                            b"av01" => VideoCodec::Av1,
                            b"vp09" => VideoCodec::Vp9,
                            b"avc1" => VideoCodec::H264,
                            other => VideoCodec::Unknown(String::from_utf8_lossy(other).to_string()),
                        };
                        if video_codec.is_none() {
                            video_codec = Some(codec);
                        }
                        if pkt_type == 0 && data_size > 5 {
                            // SequenceStart -> extradata
                            reader.seek(SeekFrom::Start(payload_pos + 5))?;
                            video_extradata = vec![0u8; (data_size - 5) as usize];
                            reader.read_exact(&mut video_extradata)?;
                        } else if (pkt_type == 1 || pkt_type == 3) && data_size > 5 {
                            let (hdr_sz, cts_ms) = if pkt_type == 1 && read_len >= 8 {
                                let raw = ((vh[5] as i32) << 16) | ((vh[6] as i32) << 8) | vh[7] as i32;
                                let signed = if raw & 0x800000 != 0 { raw | !0xFFFFFF } else { raw };
                                (8u32, signed as i64)
                            } else {
                                (5u32, 0i64)
                            };
                            if data_size > hdr_sz {
                                let dts_ns = ts_ms * 1_000_000;
                                let pts_ns = (ts_ms + cts_ms) * 1_000_000;
                                if video_pts_list.len() < 32 {
                                    video_pts_list.push(pts_ns);
                                }
                                samples.push(FlvSample {
                                    track_id: 1,
                                    kind: TrackKind::Video,
                                    offset: payload_pos + hdr_sz as u64,
                                    size: data_size - hdr_sz,
                                    pts_ns,
                                    dts_ns,
                                    is_keyframe: frame_type == 1,
                                });
                            }
                        }
                    } else {
                        let frame_type = (vh[0] >> 4) & 0x0F;
                        let codec_id = vh[0] & 0x0F;
                        if codec_id == 7 && data_size >= 5 {
                            // AVC (H.264)
                            if video_codec.is_none() {
                                video_codec = Some(VideoCodec::H264);
                            }
                            let avc_pkt_type = vh[1];
                            let raw_cts =
                                ((vh[2] as i32) << 16) | ((vh[3] as i32) << 8) | vh[4] as i32;
                            let cts_ms = if raw_cts & 0x800000 != 0 {
                                (raw_cts | !0xFFFFFF) as i64
                            } else {
                                raw_cts as i64
                            };
                            if avc_pkt_type == 0 && data_size > 5 {
                                reader.seek(SeekFrom::Start(payload_pos + 5))?;
                                video_extradata = vec![0u8; (data_size - 5) as usize];
                                reader.read_exact(&mut video_extradata)?;
                            } else if avc_pkt_type == 1 && data_size > 5 {
                                let dts_ns = ts_ms * 1_000_000;
                                let pts_ns = (ts_ms + cts_ms) * 1_000_000;
                                if video_pts_list.len() < 32 {
                                    video_pts_list.push(pts_ns);
                                }
                                samples.push(FlvSample {
                                    track_id: 1,
                                    kind: TrackKind::Video,
                                    offset: payload_pos + 5,
                                    size: data_size - 5,
                                    pts_ns,
                                    dts_ns,
                                    is_keyframe: frame_type == 1,
                                });
                            }
                        } else if codec_id == 12 && data_size >= 5 {
                            // Legacy unofficial FLV HEVC (codec_id = 12)
                            if video_codec.is_none() {
                                video_codec = Some(VideoCodec::Hevc);
                            }
                            let pkt_type = vh[1];
                            let raw_cts =
                                ((vh[2] as i32) << 16) | ((vh[3] as i32) << 8) | vh[4] as i32;
                            let cts_ms = if raw_cts & 0x800000 != 0 {
                                (raw_cts | !0xFFFFFF) as i64
                            } else {
                                raw_cts as i64
                            };
                            if pkt_type == 0 && data_size > 5 {
                                reader.seek(SeekFrom::Start(payload_pos + 5))?;
                                video_extradata = vec![0u8; (data_size - 5) as usize];
                                reader.read_exact(&mut video_extradata)?;
                            } else if pkt_type == 1 && data_size > 5 {
                                let dts_ns = ts_ms * 1_000_000;
                                let pts_ns = (ts_ms + cts_ms) * 1_000_000;
                                if video_pts_list.len() < 32 {
                                    video_pts_list.push(pts_ns);
                                }
                                samples.push(FlvSample {
                                    track_id: 1,
                                    kind: TrackKind::Video,
                                    offset: payload_pos + 5,
                                    size: data_size - 5,
                                    pts_ns,
                                    dts_ns,
                                    is_keyframe: frame_type == 1,
                                });
                            }
                        }
                    }
                }
                8 if data_size >= 2 => {
                    // Audio tag
                    let mut ah = [0u8; 2];
                    reader.read_exact(&mut ah)?;
                    let fmt = (ah[0] >> 4) & 0x0F;
                    let sr_code = (ah[0] >> 2) & 0x03;
                    let size_bit = (ah[0] >> 1) & 0x01;
                    let stereo = (ah[0] & 0x01) != 0;

                    if audio_codec.is_none() {
                        audio_sr = match sr_code {
                            0 => 5_512,
                            1 => 11_025,
                            2 => 22_050,
                            _ => 44_100,
                        };
                        audio_bits = if size_bit != 0 { 16 } else { 8 };
                        audio_ch = if stereo { 2 } else { 1 };
                    }

                    match fmt {
                        10 => {
                            // AAC
                            if audio_codec.is_none() {
                                audio_codec = Some(AudioCodec::Aac);
                            }
                            let aac_pkt_type = ah[1];
                            if aac_pkt_type == 0 && data_size > 2 {
                                reader.seek(SeekFrom::Start(payload_pos + 2))?;
                                audio_extradata = vec![0u8; (data_size - 2) as usize];
                                reader.read_exact(&mut audio_extradata)?;
                                if let Some((sr, ch)) = parse_asc_info(&audio_extradata) {
                                    audio_sr = sr;
                                    audio_ch = ch;
                                }
                            } else if aac_pkt_type == 1 && data_size > 2 {
                                let pts_ns = ts_ms * 1_000_000;
                                samples.push(FlvSample {
                                    track_id: 2,
                                    kind: TrackKind::Audio,
                                    offset: payload_pos + 2,
                                    size: data_size - 2,
                                    pts_ns,
                                    dts_ns: pts_ns,
                                    is_keyframe: true,
                                });
                            }
                        }
                        2 | 14 => {
                            // MP3
                            if audio_codec.is_none() {
                                audio_codec = Some(AudioCodec::Mp3);
                                if fmt == 14 {
                                    audio_sr = 8_000;
                                }
                            }
                            let pts_ns = ts_ms * 1_000_000;
                            samples.push(FlvSample {
                                track_id: 2,
                                kind: TrackKind::Audio,
                                offset: payload_pos + 1,
                                size: data_size - 1,
                                pts_ns,
                                dts_ns: pts_ns,
                                is_keyframe: true,
                            });
                        }
                        3 => {
                            // PCM little-endian
                            if audio_codec.is_none() {
                                audio_codec = Some(if audio_bits == 8 {
                                    AudioCodec::PcmUnsigned8
                                } else {
                                    AudioCodec::PcmSignedLe { bits: audio_bits }
                                });
                            }
                            let pts_ns = ts_ms * 1_000_000;
                            samples.push(FlvSample {
                                track_id: 2,
                                kind: TrackKind::Audio,
                                offset: payload_pos + 1,
                                size: data_size - 1,
                                pts_ns,
                                dts_ns: pts_ns,
                                is_keyframe: true,
                            });
                        }
                        _ => {}
                    }
                }
                _ => {}
            }

            if next_pos <= pos {
                break;
            }
            pos = next_pos;
        }

        if samples.is_empty() {
            bail!("FLV file contains no playable audio/video tags");
        }

        let max_pts_ns = samples.iter().map(|s| s.pts_ns).max().unwrap_or(0);

        let mut video_tracks = Vec::new();
        if let Some(codec) = video_codec {
            let (w, h, color) =
                crate::video::bitstream::parse_sps_info(codec.clone(), &video_extradata)
                    .map(|(w, h, c)| (w, h, c.unwrap_or_default()))
                    .unwrap_or((1280, 720, ColorInfo::default()));
            let fps = estimate_fps_ns(&video_pts_list);
            video_tracks.push(VideoTrackInfo {
                id: 1,
                codec,
                width: w.max(16),
                height: h.max(16),
                fps,
                extradata: video_extradata,
                color,
                rotation_deg: 0,
                interlaced: false,
                language: None,
                name: None,
            });
        }

        let mut audio_tracks = Vec::new();
        if let Some(codec) = audio_codec {
            audio_tracks.push(AudioTrackInfo {
                id: 2,
                codec,
                sample_rate: audio_sr,
                channels: audio_ch,
                bits_per_sample: audio_bits,
                block_align: 0,
                bit_rate: 0,
                extradata: audio_extradata,
                language: None,
                name: None,
            });
        }

        let info = MediaInfo {
            container: ContainerFormat::Flv,
            duration: if max_pts_ns > 0 {
                Some(Duration::from_nanos(max_pts_ns as u64))
            } else {
                None
            },
            title: None,
            video_tracks,
            audio_tracks,
            subtitle_tracks: Vec::new(),
            chapters: Vec::new(),
            cover_art: None,
        };

        Ok(Self {
            reader,
            info,
            samples,
            cursor: 0,
        })
    }
}

impl<R: Read + Seek + Send> Demuxer for FlvDemuxer<R> {
    fn info(&self) -> &MediaInfo {
        &self.info
    }

    fn next_packet(&mut self) -> Result<Option<Packet>> {
        if self.cursor >= self.samples.len() {
            return Ok(None);
        }
        let s = &self.samples[self.cursor];
        self.cursor += 1;
        self.reader.seek(SeekFrom::Start(s.offset))?;
        let mut data = vec![0u8; s.size as usize];
        self.reader.read_exact(&mut data)?;
        Ok(Some(Packet {
            track_id: s.track_id,
            kind: s.kind,
            pts_ns: s.pts_ns,
            dts_ns: s.dts_ns,
            duration_ns: 0,
            is_keyframe: s.is_keyframe,
            data,
        }))
    }

    fn seek(&mut self, timestamp_ns: i64) -> Result<()> {
        let target = timestamp_ns.max(0);
        let mut best_kf: Option<usize> = None;
        for (i, s) in self.samples.iter().enumerate() {
            if s.kind == TrackKind::Video && s.is_keyframe {
                if s.pts_ns <= target {
                    best_kf = Some(i);
                } else {
                    break;
                }
            }
        }
        self.cursor = best_kf.unwrap_or_else(|| {
            self.samples
                .iter()
                .position(|s| s.pts_ns >= target)
                .unwrap_or(0)
        });
        Ok(())
    }
}

fn parse_asc_info(asc: &[u8]) -> Option<(u32, u16)> {
    if asc.len() < 2 {
        return None;
    }
    const SRS: [u32; 13] = [
        96_000, 88_200, 64_000, 48_000, 44_100, 32_000, 24_000, 22_050, 16_000, 12_000, 11_025,
        8_000, 7_350,
    ];
    let sr_idx = (((asc[0] & 0x07) << 1) | (asc[1] >> 7)) as usize;
    let ch = ((asc[1] >> 3) & 0x0F) as u16;
    let sr = SRS.get(sr_idx).copied().unwrap_or(44_100);
    Some((sr, ch.max(1)))
}

fn estimate_fps_ns(pts_list: &[i64]) -> Option<f64> {
    if pts_list.len() < 3 {
        return None;
    }
    let mut s = pts_list.to_vec();
    s.sort_unstable();
    let mut min_d = i64::MAX;
    for w in s.windows(2) {
        let d = w[1] - w[0];
        if d > 4_000_000 && d < 200_000_000 && d < min_d {
            min_d = d;
        }
    }
    if min_d < i64::MAX {
        let fps = 1_000_000_000.0 / min_d as f64;
        if (10.0..=120.0).contains(&fps) {
            return Some(fps);
        }
    }
    None
}
