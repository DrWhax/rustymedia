use super::{
    AudioCodec, AudioTrackInfo, ContainerFormat, Demuxer, MediaInfo, Packet, TrackKind, VideoCodec,
    VideoTrackInfo,
};
use anyhow::{Context, Result};
use std::collections::{HashMap, VecDeque};
use std::fs::File;
use std::io::{BufReader, Seek, SeekFrom};
use std::path::Path;
use std::time::Duration;
use wmv_decoder::asf::{AsfFile, AsfPayload};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct ObjKey {
    stream_number: u8,
    object_id: u32,
}

#[derive(Debug, Clone)]
struct ObjAssembly {
    total: usize,
    pts_ms: u32,
    duration_ms: u16,
    is_key: bool,
    data: Vec<u8>,
    ranges: Vec<(usize, usize)>,
}

impl ObjAssembly {
    fn new(total: usize, pts_ms: u32, duration_ms: u16, is_key: bool) -> Self {
        Self {
            total,
            pts_ms,
            duration_ms,
            is_key,
            data: vec![0u8; total],
            ranges: Vec::new(),
        }
    }

    fn insert(&mut self, offset: usize, slice: &[u8]) {
        if offset >= self.total || slice.is_empty() {
            return;
        }
        let end = (offset + slice.len()).min(self.total);
        self.data[offset..end].copy_from_slice(&slice[..(end - offset)]);
        self.ranges.push((offset, end));
        self.ranges.sort_unstable_by_key(|r| r.0);
        let mut merged: Vec<(usize, usize)> = Vec::with_capacity(self.ranges.len());
        for (s, e) in self.ranges.drain(..) {
            if let Some(last) = merged.last_mut() {
                if s <= last.1 {
                    last.1 = last.1.max(e);
                    continue;
                }
            }
            merged.push((s, e));
        }
        self.ranges = merged;
    }

    fn is_complete(&self) -> bool {
        self.ranges.len() == 1 && self.ranges[0].0 == 0 && self.ranges[0].1 >= self.total
    }
}

#[derive(Default)]
struct PayloadAssembler {
    in_flight: HashMap<ObjKey, ObjAssembly>,
    order: VecDeque<ObjKey>,
}

impl PayloadAssembler {
    fn clear(&mut self) {
        self.in_flight.clear();
        self.order.clear();
    }

    fn push(&mut self, p: AsfPayload) -> Option<(u8, u32, u16, bool, Vec<u8>)> {
        let total = p.obj_size as usize;
        if total == 0 {
            return None;
        }
        if p.obj_offset == 0 && p.data.len() >= total {
            return Some((
                p.stream_number,
                p.pts_ms,
                p.duration_ms,
                p.is_key_frame,
                p.data[..total].to_vec(),
            ));
        }

        let key = ObjKey {
            stream_number: p.stream_number,
            object_id: p.object_id,
        };
        if !self.in_flight.contains_key(&key) {
            if self.order.len() > 256 {
                if let Some(old) = self.order.pop_front() {
                    self.in_flight.remove(&old);
                }
            }
            self.order.push_back(key);
            self.in_flight.insert(
                key,
                ObjAssembly::new(total, p.pts_ms, p.duration_ms, p.is_key_frame),
            );
        }

        let complete = if let Some(asm) = self.in_flight.get_mut(&key) {
            asm.insert(p.obj_offset as usize, &p.data);
            asm.is_key |= p.is_key_frame;
            asm.is_complete()
        } else {
            false
        };

        if complete {
            let asm = self.in_flight.remove(&key)?;
            return Some((
                key.stream_number,
                asm.pts_ms,
                asm.duration_ms,
                asm.is_key,
                asm.data,
            ));
        }
        None
    }
}

pub struct AsfDemuxer {
    reader: BufReader<File>,
    asf: AsfFile,
    info: MediaInfo,
    track_kinds: HashMap<u32, TrackKind>,
    assembler: PayloadAssembler,
    pending: VecDeque<AsfPayload>,
}

impl AsfDemuxer {
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("open ASF {}", path.display()))?;
        let mut reader = BufReader::new(file);
        let asf = AsfFile::open(&mut reader).map_err(|e| anyhow::anyhow!("ASF open error: {e}"))?;
        reader.seek(SeekFrom::Start(asf.data_offset))?;

        let mut track_kinds = HashMap::new();
        let mut video_tracks = Vec::new();
        for vs in &asf.video_streams {
            let codec = match &vs.codec_four_cc {
                b"WMV2" | b"wmv2" => VideoCodec::Wmv2,
                b"WMV3" | b"wmv3" => VideoCodec::Wmv3,
                b"WVC1" | b"wvc1" | b"WMVA" | b"wmva" => VideoCodec::Vc1,
                b"H264" | b"h264" | b"AVC1" | b"avc1" => VideoCodec::H264,
                b"HEVC" | b"hevc" | b"H265" | b"h265" | b"HVC1" => VideoCodec::Hevc,
                b"VP80" | b"VP8 " => VideoCodec::Vp8,
                b"VP90" | b"VP9 " => VideoCodec::Vp9,
                b"AV01" | b"av01" => VideoCodec::Av1,
                other => VideoCodec::Unknown(String::from_utf8_lossy(other).to_string()),
            };
            track_kinds.insert(vs.stream_number as u32, TrackKind::Video);
            video_tracks.push(VideoTrackInfo {
                id: vs.stream_number as u32,
                codec,
                width: vs.width,
                height: vs.height,
                fps: None,
                extradata: vs.extra_data.clone(),
                color: crate::demux::ColorInfo::default(),
                rotation_deg: 0,
                interlaced: false,
                language: None,
                name: None,
            });
        }

        let mut audio_tracks = Vec::new();
        for au in &asf.audio_streams {
            let codec = match au.format_tag {
                0x0160 => AudioCodec::WmaV1,
                0x0161 => AudioCodec::WmaV2,
                0x0162 => AudioCodec::WmaPro,
                0x0055 => AudioCodec::Mp3,
                0x0050 => AudioCodec::Mp2,
                0x00FF | 0x1600 | 0x1602 | 0x706D => AudioCodec::Aac,
                0x0001 => AudioCodec::PcmSignedLe {
                    bits: au.bits_per_sample.max(16),
                },
                0x0003 => AudioCodec::PcmFloatLe {
                    bits: au.bits_per_sample.max(32),
                },
                0xF1AC => AudioCodec::Flac,
                tag => AudioCodec::Unknown(format!("WAV tag 0x{tag:04x}")),
            };
            track_kinds.insert(au.stream_number as u32, TrackKind::Audio);
            audio_tracks.push(AudioTrackInfo {
                id: au.stream_number as u32,
                codec,
                sample_rate: au.sample_rate,
                channels: au.channels,
                bits_per_sample: au.bits_per_sample,
                block_align: au.block_align as u32,
                bit_rate: au.bit_rate,
                extradata: au.extra_data.clone(),
                language: None,
                name: None,
            });
        }

        let duration = asf.play_duration_ms.map(Duration::from_millis);
        let info = MediaInfo {
            container: ContainerFormat::Asf,
            duration,
            title: None,
            video_tracks,
            audio_tracks,
            subtitle_tracks: Vec::new(),
            chapters: Vec::new(),
            cover_art: None,
        };

        Ok(Self {
            reader,
            asf,
            info,
            track_kinds,
            assembler: PayloadAssembler::default(),
            pending: VecDeque::new(),
        })
    }
}

impl Demuxer for AsfDemuxer {
    fn info(&self) -> &MediaInfo {
        &self.info
    }

    fn next_packet(&mut self) -> Result<Option<Packet>> {
        loop {
            let payload = if let Some(p) = self.pending.pop_front() {
                p
            } else {
                match self.asf.read_packet(&mut self.reader) {
                    Ok(list) => {
                        self.pending.extend(list);
                        let Some(p) = self.pending.pop_front() else {
                            continue;
                        };
                        p
                    }
                    Err(wmv_decoder::DecoderError::EndOfStream) => return Ok(None),
                    Err(e) => return Err(anyhow::anyhow!("ASF read error: {e}")),
                }
            };

            let Some((stream_num, pts_ms, dur_ms, is_key, data)) = self.assembler.push(payload)
            else {
                continue;
            };
            let track_id = stream_num as u32;
            let Some(&kind) = self.track_kinds.get(&track_id) else {
                continue;
            };

            let adjusted_ms = pts_ms.saturating_sub(self.asf.preroll_ms) as i64;
            let pts_ns = adjusted_ms * 1_000_000;
            return Ok(Some(Packet {
                track_id,
                kind,
                pts_ns,
                dts_ns: pts_ns,
                duration_ns: dur_ms as u64 * 1_000_000,
                is_keyframe: is_key,
                data,
            }));
        }
    }

    fn seek(&mut self, timestamp_ns: i64) -> Result<()> {
        self.assembler.clear();
        self.pending.clear();

        let target_ms = (timestamp_ns.max(0) / 1_000_000) as u64;
        if target_ms == 0 || self.asf.packet_size == 0 || self.asf.packet_count == 0 {
            self.reader.seek(SeekFrom::Start(self.asf.data_offset))?;
            return Ok(());
        }

        // Estimate packet index proportionally to duration, then walk backwards/forwards to a video keyframe
        let est_pkt = if let Some(dur_ms) = self.asf.play_duration_ms.filter(|&d| d > 0) {
            let frac = (target_ms as f64 / dur_ms as f64).clamp(0.0, 0.99);
            ((frac * self.asf.packet_count as f64) as u64).min(self.asf.packet_count - 1)
        } else {
            0
        };

        // Back up slightly to land before a keyframe
        let start_pkt = est_pkt.saturating_sub(20);
        let byte_off = self.asf.data_offset + start_pkt * self.asf.packet_size as u64;
        self.reader.seek(SeekFrom::Start(byte_off))?;

        // Fast-forward until we hit a keyframe on the primary video track (or target_ms if audio-only)
        let primary_vid = self.info.video_tracks.first().map(|v| v.id as u8);
        if let Some(vid) = primary_vid {
            for _ in 0..512 {
                let pkt_pos = self.reader.stream_position()?;
                match self.asf.read_packet(&mut self.reader) {
                    Ok(list) => {
                        if list.iter().any(|p| p.stream_number == vid && p.is_key_frame) {
                            // Rewind to the start of this packet so the keyframe is emitted cleanly
                            self.reader.seek(SeekFrom::Start(pkt_pos))?;
                            return Ok(());
                        }
                    }
                    Err(_) => break,
                }
            }
            // Fallback to beginning if no keyframe found ahead
            self.reader.seek(SeekFrom::Start(self.asf.data_offset))?;
        }
        Ok(())
    }
}
