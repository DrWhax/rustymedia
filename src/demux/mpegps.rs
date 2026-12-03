//! Pure-Rust MPEG-1/2 Program Stream (`.mpg`, `.mpeg`, `.vob`) demuxer.
//!
//! Supports MPEG-2 video (`0xE0..0xEF`, assembled per picture start code `00 00 01 00`),
//! MPEG audio (`0xC0..0xDF`), DVD Private Stream 1 (`0xBD`) AC-3 (`0x80..0x87`),
//! DVD LPCM (`0xA0..0xA7`), and DVD VobSub SPU (`0x20..0x3F`), with tail duration
//! scanning and proportional byte-offset seeking.

use super::{
    AudioCodec, AudioTrackInfo, ColorInfo, ContainerFormat, Demuxer, MediaInfo, Packet,
    SubtitleCodec, SubtitleTrackInfo, TrackKind, VideoCodec, VideoTrackInfo,
};
use anyhow::{Result, bail};
use std::collections::{HashMap, VecDeque};
use std::io::{Read, Seek, SeekFrom};
use std::time::Duration;

const PTS_WRAP: i64 = 1i64 << 33;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum PsStreamKey {
    Video(u8),      // 0xE0..=0xEF
    MpegAudio(u8),  // 0xC0..=0xDF
    PrivateSub(u8), // 0xBD sub-stream id (0x80.. AC3, 0xA0.. LPCM, 0x20.. VobSub)
}

#[derive(Debug, Clone)]
struct PsTrack {
    track_id: u32,
    kind: TrackKind,
    audio_codec: Option<AudioCodec>,
    sample_rate: u32,
    channels: u16,
    bits_per_sample: u16,
}

/// Reassembles elementary MPEG-2 video stream across PES packets into one `Packet` per picture.
struct Mpeg2VideoAssembler {
    buf: Vec<u8>,
    cur_pts: Option<i64>,
    next_pts: Option<i64>,
    has_picture: bool,
}

impl Mpeg2VideoAssembler {
    fn new() -> Self {
        Self {
            buf: Vec::with_capacity(128 * 1024),
            cur_pts: None,
            next_pts: None,
            has_picture: false,
        }
    }

    fn reset(&mut self) {
        self.buf.clear();
        self.cur_pts = None;
        self.next_pts = None;
        self.has_picture = false;
    }

    fn push(&mut self, payload: &[u8], pts_ns: Option<i64>, track_id: u32, out: &mut VecDeque<Packet>) {
        if let Some(p) = pts_ns {
            if !self.has_picture && self.cur_pts.is_none() {
                self.cur_pts = Some(p);
            } else {
                self.next_pts = Some(p);
            }
        }
        let old_len = self.buf.len();
        self.buf.extend_from_slice(payload);

        // Scan newly added bytes (overlapping 3 bytes back for split start codes)
        let mut scan = old_len.saturating_sub(3);
        while scan + 3 < self.buf.len() {
            if self.buf[scan] == 0 && self.buf[scan + 1] == 0 && self.buf[scan + 2] == 1 {
                let code = self.buf[scan + 3];
                if code == 0x00 {
                    // Picture start code
                    if self.has_picture && scan > 0 {
                        // Look back for preceding GOP (0xB8) or Sequence Header (0xB3) belonging to this new picture
                        let split_at = find_leading_header_before(&self.buf, scan);
                        if split_at > 0 {
                            let frame_data = self.buf[..split_at].to_vec();
                            let pts = self.cur_pts.unwrap_or(0);
                            let is_kf = mpeg2_frame_is_keyframe(&frame_data);
                            out.push_back(Packet {
                                track_id,
                                kind: TrackKind::Video,
                                pts_ns: pts,
                                dts_ns: pts,
                                duration_ns: 0,
                                is_keyframe: is_kf,
                                data: frame_data,
                            });
                            self.buf.drain(..split_at);
                            self.cur_pts = self.next_pts.take().or(pts_ns);
                            scan = scan - split_at + 4;
                            continue;
                        }
                    }
                    self.has_picture = true;
                    scan += 4;
                    continue;
                }
                scan += 3;
            } else {
                scan += 1;
            }
        }
    }

    fn flush(&mut self, track_id: u32, out: &mut VecDeque<Packet>) {
        if self.has_picture && !self.buf.is_empty() {
            let frame_data = std::mem::take(&mut self.buf);
            let pts = self.cur_pts.unwrap_or(0);
            let is_kf = mpeg2_frame_is_keyframe(&frame_data);
            out.push_back(Packet {
                track_id,
                kind: TrackKind::Video,
                pts_ns: pts,
                dts_ns: pts,
                duration_ns: 0,
                is_keyframe: is_kf,
                data: frame_data,
            });
            self.has_picture = false;
            self.cur_pts = None;
            self.next_pts = None;
        }
    }
}

pub struct MpegPsDemuxer<R: Read + Seek> {
    reader: R,
    file_len: u64,
    info: MediaInfo,
    tracks: HashMap<PsStreamKey, PsTrack>,
    video_asm: HashMap<u32, Mpeg2VideoAssembler>,
    ac3_asm: HashMap<u32, (Vec<u8>, i64)>,
    spu_asm: HashMap<u32, (Vec<u8>, usize, i64)>,
    pending: VecDeque<Packet>,
    base_pts_90k: i64,
    duration_ns: Option<i64>,
    read_buf: Vec<u8>,
    read_pos: usize,
    eof: bool,
}

impl<R: Read + Seek> MpegPsDemuxer<R> {
    pub fn open(mut reader: R) -> Result<Self> {
        let file_len = reader.seek(SeekFrom::End(0))?;
        reader.seek(SeekFrom::Start(0))?;

        let probe_len = (file_len as usize).min(4 * 1024 * 1024);
        let mut probe_buf = vec![0u8; probe_len];
        reader.read_exact(&mut probe_buf)?;

        let mut tracks: HashMap<PsStreamKey, PsTrack> = HashMap::new();
        let mut track_order: Vec<PsStreamKey> = Vec::new();
        let mut base_pts_90k: Option<i64> = None;
        let mut vid_dims: HashMap<PsStreamKey, (u32, u32, Option<f64>, bool)> = HashMap::new();

        // Scan initial probe window for PES packets
        let mut off = 0usize;
        while off + 6 <= probe_buf.len() {
            let Some(sc_off) = find_ps_start_code(&probe_buf, off) else {
                break;
            };
            let code = probe_buf[sc_off + 3];
            if code == 0xBA {
                // Pack header
                off = skip_pack_header(&probe_buf, sc_off);
                continue;
            }
            if code == 0xB9 {
                break;
            }
            if code < 0xBB {
                off = sc_off + 4;
                continue;
            }
            if sc_off + 6 > probe_buf.len() {
                break;
            }
            let pes_len = u16::from_be_bytes([probe_buf[sc_off + 4], probe_buf[sc_off + 5]]) as usize;
            let pes_end = if pes_len == 0 {
                probe_buf.len()
            } else {
                (sc_off + 6 + pes_len).min(probe_buf.len())
            };
            let body = &probe_buf[sc_off + 6..pes_end];
            off = pes_end.max(sc_off + 4);

            if matches!(code, 0xBB | 0xBE | 0xBF | 0xF0 | 0xF1) {
                continue;
            }
            let Some((pts_90k, payload)) = parse_ps_pes_body(body) else {
                continue;
            };
            if let Some(p) = pts_90k {
                match base_pts_90k {
                    None => base_pts_90k = Some(p),
                    Some(cur) if pts_diff_90k(p, cur) < 0 => base_pts_90k = Some(p),
                    _ => {}
                }
            }

            if (0xE0..=0xEF).contains(&code) {
                let key = PsStreamKey::Video(code);
                if !tracks.contains_key(&key) {
                    let id = (track_order.len() + 1) as u32;
                    track_order.push(key);
                    tracks.insert(
                        key,
                        PsTrack {
                            track_id: id,
                            kind: TrackKind::Video,
                            audio_codec: None,
                            sample_rate: 0,
                            channels: 0,
                            bits_per_sample: 0,
                        },
                    );
                }
                if !vid_dims.contains_key(&key) {
                    if let Some((w, h, fps)) = probe_mpeg2_seq_header(payload) {
                        let interlaced = probe_mpeg2_interlaced(payload);
                        vid_dims.insert(key, (w, h, fps, interlaced));
                    }
                }
            } else if (0xC0..=0xDF).contains(&code) {
                let key = PsStreamKey::MpegAudio(code);
                if !tracks.contains_key(&key) {
                    let (sr, ch) = probe_mpeg_audio_sr_ch(payload).unwrap_or((48_000, 2));
                    let id = (track_order.len() + 1) as u32;
                    track_order.push(key);
                    tracks.insert(
                        key,
                        PsTrack {
                            track_id: id,
                            kind: TrackKind::Audio,
                            audio_codec: Some(AudioCodec::Mp2),
                            sample_rate: sr,
                            channels: ch,
                            bits_per_sample: 16,
                        },
                    );
                }
            } else if code == 0xBD && !payload.is_empty() {
                let sub_id = payload[0];
                let key = PsStreamKey::PrivateSub(sub_id);
                if (0x80..=0x87).contains(&sub_id) && payload.len() > 4 {
                    if !tracks.contains_key(&key) {
                        let id = (track_order.len() + 1) as u32;
                        track_order.push(key);
                        tracks.insert(
                            key,
                            PsTrack {
                                track_id: id,
                                kind: TrackKind::Audio,
                                audio_codec: Some(AudioCodec::Ac3),
                                sample_rate: 48_000,
                                channels: 2,
                                bits_per_sample: 16,
                            },
                        );
                    }
                } else if (0x88..=0x8F).contains(&sub_id) && payload.len() > 4 {
                    if !tracks.contains_key(&key) {
                        let id = (track_order.len() + 1) as u32;
                        track_order.push(key);
                        tracks.insert(
                            key,
                            PsTrack {
                                track_id: id,
                                kind: TrackKind::Audio,
                                audio_codec: Some(AudioCodec::Dts),
                                sample_rate: 48_000,
                                channels: 6,
                                bits_per_sample: 16,
                            },
                        );
                    }
                } else if (0xA0..=0xA7).contains(&sub_id) && payload.len() > 7 {
                    // DVD LPCM: 1B sub_id + 1B frame_count + 2B first_access_unit + 3B audio_info
                    let flags = payload[5];
                    let bits = match (flags >> 6) & 3 {
                        0 => 16u16,
                        1 => 20,
                        2 => 24,
                        _ => 16,
                    };
                    let sr = if ((flags >> 4) & 3) == 1 { 96_000 } else { 48_000 };
                    let ch = ((flags & 7) + 1) as u16;
                    if !tracks.contains_key(&key) {
                        let id = (track_order.len() + 1) as u32;
                        track_order.push(key);
                        tracks.insert(
                            key,
                            PsTrack {
                                track_id: id,
                                kind: TrackKind::Audio,
                                audio_codec: Some(AudioCodec::PcmSignedBe { bits }),
                                sample_rate: sr,
                                channels: ch,
                                bits_per_sample: bits,
                            },
                        );
                    }
                } else if (0x20..=0x3F).contains(&sub_id) && !tracks.contains_key(&key) {
                    let id = (track_order.len() + 1) as u32;
                    track_order.push(key);
                    tracks.insert(
                        key,
                        PsTrack {
                            track_id: id,
                            kind: TrackKind::Subtitle,
                            audio_codec: None,
                            sample_rate: 0,
                            channels: 0,
                            bits_per_sample: 0,
                        },
                    );
                }
            }
        }

        if tracks.is_empty() {
            bail!("MPEG-PS file contains no recognized audio/video tracks");
        }

        let base_pts = base_pts_90k.unwrap_or(0);
        let end_pts = scan_ps_tail_max_pts(&mut reader, file_len, base_pts).unwrap_or(None);
        let duration_ns = end_pts.and_then(|e| {
            let diff = pts_diff_90k(e, base_pts);
            if diff > 0 { Some(pts90k_to_ns(diff)) } else { None }
        });

        let mut video_tracks = Vec::new();
        let mut audio_tracks = Vec::new();
        let mut subtitle_tracks = Vec::new();
        let mut video_asm = HashMap::new();

        for key in track_order {
            let Some(t) = tracks.get(&key) else { continue };
            match t.kind {
                TrackKind::Video => {
                    let (w, h, fps, interlaced) =
                        vid_dims.get(&key).copied().unwrap_or((720, 480, Some(29.97), false));
                    video_tracks.push(VideoTrackInfo {
                        id: t.track_id,
                        codec: VideoCodec::Mpeg2,
                        width: w,
                        height: h,
                        fps,
                        extradata: Vec::new(),
                        color: ColorInfo::default(),
                        rotation_deg: 0,
                        interlaced,
                        language: None,
                        name: None,
                    });
                    video_asm.insert(t.track_id, Mpeg2VideoAssembler::new());
                }
                TrackKind::Audio => {
                    if let Some(ref codec) = t.audio_codec {
                        audio_tracks.push(AudioTrackInfo {
                            id: t.track_id,
                            codec: codec.clone(),
                            sample_rate: t.sample_rate,
                            channels: t.channels,
                            bits_per_sample: t.bits_per_sample,
                            block_align: 0,
                            bit_rate: 0,
                            extradata: Vec::new(),
                            language: None,
                            name: None,
                        });
                    }
                }
                TrackKind::Subtitle => {
                    subtitle_tracks.push(SubtitleTrackInfo {
                        id: t.track_id,
                        codec: SubtitleCodec::VobSub,
                        extradata: Vec::new(),
                        language: None,
                        name: None,
                        default: subtitle_tracks.is_empty(),
                    });
                }
            }
        }

        reader.seek(SeekFrom::Start(0))?;
        let info = MediaInfo {
            container: ContainerFormat::MpegPs,
            duration: duration_ns.map(|ns| Duration::from_nanos(ns as u64)),
            title: None,
            video_tracks,
            audio_tracks,
            subtitle_tracks,
            chapters: Vec::new(),
            cover_art: None,
        };

        Ok(Self {
            reader,
            file_len,
            info,
            tracks,
            video_asm,
            ac3_asm: HashMap::new(),
            spu_asm: HashMap::new(),
            pending: VecDeque::new(),
            base_pts_90k: base_pts,
            duration_ns,
            read_buf: Vec::with_capacity(256 * 1024),
            read_pos: 0,
            eof: false,
        })
    }

    fn fill_buffer(&mut self) -> Result<bool> {
        if self.read_pos > 0 {
            self.read_buf.drain(..self.read_pos);
            self.read_pos = 0;
        }
        let mut tmp = [0u8; 64 * 1024];
        let n = self.reader.read(&mut tmp)?;
        if n == 0 {
            self.eof = true;
            return Ok(false);
        }
        self.read_buf.extend_from_slice(&tmp[..n]);
        Ok(true)
    }

    fn process_pes(&mut self, code: u8, body: &[u8]) {
        let Some((pts_90k, payload)) = parse_ps_pes_body(body) else {
            return;
        };
        if payload.is_empty() {
            return;
        }
        let pts_ns = pts_90k.map(|p| pts90k_to_ns(pts_diff_90k(p, self.base_pts_90k)).max(0));

        if (0xE0..=0xEF).contains(&code) {
            if let Some(t) = self.tracks.get(&PsStreamKey::Video(code)) {
                let tid = t.track_id;
                if let Some(asm) = self.video_asm.get_mut(&tid) {
                    asm.push(payload, pts_ns, tid, &mut self.pending);
                }
            }
        } else if (0xC0..=0xDF).contains(&code) {
            if let Some(t) = self.tracks.get(&PsStreamKey::MpegAudio(code)) {
                let ts = pts_ns.unwrap_or(0);
                self.pending.push_back(Packet {
                    track_id: t.track_id,
                    kind: TrackKind::Audio,
                    pts_ns: ts,
                    dts_ns: ts,
                    duration_ns: 0,
                    is_keyframe: true,
                    data: payload.to_vec(),
                });
            }
        } else if code == 0xBD {
            let sub_id = payload[0];
            let Some(t) = self.tracks.get(&PsStreamKey::PrivateSub(sub_id)) else {
                return;
            };
            let ts = pts_ns.unwrap_or(0);
            if (0x80..=0x87).contains(&sub_id) && payload.len() > 4 {
                // DVD AC-3: 4-byte subheader (sub_id, frame_count, first_access_unit[2]),
                // frames can span or pack multiple 0x0B77 sync frames per PES packet.
                let tid = t.track_id;
                let entry = self.ac3_asm.entry(tid).or_insert_with(|| (Vec::new(), ts));
                if entry.0.is_empty() && pts_ns.is_some() {
                    entry.1 = ts;
                }
                entry.0.extend_from_slice(&payload[4..]);
                let mut consumed = 0usize;
                let mut cur_pts = entry.1;
                while consumed + 6 <= entry.0.len() {
                    if entry.0[consumed] == 0x0B && entry.0[consumed + 1] == 0x77 {
                        let fscod = (entry.0[consumed + 4] >> 6) & 3;
                        let frmsizecod = (entry.0[consumed + 4] & 0x3F) as usize;
                        if let Some((sr, flen)) = super::audio_file::ac3_frame_size(fscod, frmsizecod)
                        {
                            if consumed + flen > entry.0.len() {
                                break; // wait for next PES packet
                            }
                            let dur_ns = (1536u128 * 1_000_000_000u128 / sr as u128) as u64;
                            self.pending.push_back(Packet {
                                track_id: tid,
                                kind: TrackKind::Audio,
                                pts_ns: cur_pts,
                                dts_ns: cur_pts,
                                duration_ns: dur_ns,
                                is_keyframe: true,
                                data: entry.0[consumed..consumed + flen].to_vec(),
                            });
                            cur_pts += dur_ns as i64;
                            consumed += flen;
                            continue;
                        }
                    }
                    consumed += 1;
                }
                if consumed > 0 {
                    entry.0.drain(..consumed);
                }
                entry.1 = if let Some(p) = pts_ns {
                    if entry.0.is_empty() { p } else { cur_pts }
                } else {
                    cur_pts
                };
            } else if (0x88..=0x8F).contains(&sub_id) && payload.len() > 4 {
                // DVD DTS: 4-byte subheader
                self.pending.push_back(Packet {
                    track_id: t.track_id,
                    kind: TrackKind::Audio,
                    pts_ns: ts,
                    dts_ns: ts,
                    duration_ns: 0,
                    is_keyframe: true,
                    data: payload[4..].to_vec(),
                });
            } else if (0xA0..=0xA7).contains(&sub_id) && payload.len() > 7 {
                // DVD LPCM: 7-byte subheader
                self.pending.push_back(Packet {
                    track_id: t.track_id,
                    kind: TrackKind::Audio,
                    pts_ns: ts,
                    dts_ns: ts,
                    duration_ns: 0,
                    is_keyframe: true,
                    data: payload[7..].to_vec(),
                });
            } else if (0x20..=0x3F).contains(&sub_id) && payload.len() > 1 {
                // DVD SPU reassembly (first 2 bytes of SPU = total packet length)
                let spu_chunk = &payload[1..];
                let entry = self
                    .spu_asm
                    .entry(t.track_id)
                    .or_insert_with(|| (Vec::new(), 0, ts));
                if entry.0.is_empty() && spu_chunk.len() >= 2 {
                    entry.1 = u16::from_be_bytes([spu_chunk[0], spu_chunk[1]]) as usize;
                    entry.2 = ts;
                }
                entry.0.extend_from_slice(spu_chunk);
                if entry.1 > 0 && entry.0.len() >= entry.1 {
                    let mut full = std::mem::take(&mut entry.0);
                    full.truncate(entry.1);
                    let spu_pts = entry.2;
                    entry.1 = 0;
                    self.pending.push_back(Packet {
                        track_id: t.track_id,
                        kind: TrackKind::Subtitle,
                        pts_ns: spu_pts,
                        dts_ns: spu_pts,
                        duration_ns: 0,
                        is_keyframe: true,
                        data: full,
                    });
                }
            }
        }
    }
}

impl<R: Read + Seek + Send> Demuxer for MpegPsDemuxer<R> {
    fn info(&self) -> &MediaInfo {
        &self.info
    }

    fn next_packet(&mut self) -> Result<Option<Packet>> {
        loop {
            if let Some(pkt) = self.pending.pop_front() {
                return Ok(Some(pkt));
            }
            if self.eof {
                let ids: Vec<u32> = self.video_asm.keys().copied().collect();
                for id in ids {
                    if let Some(asm) = self.video_asm.get_mut(&id) {
                        asm.flush(id, &mut self.pending);
                    }
                }
                return Ok(self.pending.pop_front());
            }

            if self.read_buf.len().saturating_sub(self.read_pos) < 65_542 && !self.eof {
                let _ = self.fill_buffer()?;
            }

            let Some(sc) = find_ps_start_code(&self.read_buf, self.read_pos) else {
                self.read_pos = self.read_buf.len().saturating_sub(3);
                if !self.fill_buffer()? {
                    continue;
                }
                continue;
            };
            let code = self.read_buf[sc + 3];
            if code == 0xBA {
                if sc + 14 > self.read_buf.len() && !self.eof {
                    self.read_pos = sc;
                    if !self.fill_buffer()? {
                        continue;
                    }
                    continue;
                }
                self.read_pos = skip_pack_header(&self.read_buf, sc);
                continue;
            }
            if code == 0xB9 {
                self.eof = true;
                continue;
            }
            if code < 0xBB {
                self.read_pos = sc + 4;
                continue;
            }
            if sc + 6 > self.read_buf.len() {
                self.read_pos = sc;
                if !self.fill_buffer()? {
                    continue;
                }
                continue;
            }
            let pes_len = u16::from_be_bytes([self.read_buf[sc + 4], self.read_buf[sc + 5]]) as usize;
            let pes_end = sc + 6 + pes_len;
            if pes_end > self.read_buf.len() {
                if !self.eof {
                    self.read_pos = sc;
                    if !self.fill_buffer()? {
                        continue;
                    }
                    continue;
                }
                let body = self.read_buf[sc + 6..].to_vec();
                self.read_pos = self.read_buf.len();
                if !matches!(code, 0xBB | 0xBE | 0xBF | 0xF0 | 0xF1) {
                    self.process_pes(code, &body);
                }
                continue;
            }
            let body = self.read_buf[sc + 6..pes_end].to_vec();
            self.read_pos = pes_end;
            if !matches!(code, 0xBB | 0xBE | 0xBF | 0xF0 | 0xF1) {
                self.process_pes(code, &body);
            }
        }
    }

    fn seek(&mut self, timestamp_ns: i64) -> Result<()> {
        self.pending.clear();
        for asm in self.video_asm.values_mut() {
            asm.reset();
        }
        self.ac3_asm.clear();
        self.spu_asm.clear();
        self.read_buf.clear();
        self.read_pos = 0;
        self.eof = false;

        let offset = if timestamp_ns <= 0 {
            0u64
        } else if let Some(dur) = self.duration_ns.filter(|&d| d > 0) {
            let frac = (timestamp_ns as f64 / dur as f64).clamp(0.0, 0.99);
            (self.file_len as f64 * frac) as u64
        } else {
            0u64
        };
        self.reader.seek(SeekFrom::Start(offset))?;
        Ok(())
    }
}

fn find_ps_start_code(buf: &[u8], from: usize) -> Option<usize> {
    let mut i = from;
    while i + 3 < buf.len() {
        if buf[i] == 0 && buf[i + 1] == 0 && buf[i + 2] == 1 && buf[i + 3] >= 0xB9 {
            return Some(i);
        }
        i += 1;
    }
    None
}

fn skip_pack_header(buf: &[u8], pos: usize) -> usize {
    if pos + 5 > buf.len() {
        return buf.len();
    }
    if (buf[pos + 4] & 0xC0) == 0x40 {
        // MPEG-2 pack header (14 bytes + stuffing)
        if pos + 14 > buf.len() {
            return buf.len();
        }
        let stuffing = (buf[pos + 13] & 0x07) as usize;
        (pos + 14 + stuffing).min(buf.len())
    } else {
        // MPEG-1 pack header (12 bytes)
        (pos + 12).min(buf.len())
    }
}

fn parse_ps_pes_body(body: &[u8]) -> Option<(Option<i64>, &[u8])> {
    if body.len() < 3 {
        return None;
    }
    if (body[0] & 0xC0) == 0x80 {
        // MPEG-2 PES header
        let flags2 = body[1];
        let hdr_len = body[2] as usize;
        let start = 3 + hdr_len;
        if start > body.len() {
            return None;
        }
        let pts = if (flags2 >> 6) >= 2 && hdr_len >= 5 {
            Some(parse_pes_ts(&body[3..8]))
        } else {
            None
        };
        Some((pts, &body[start..]))
    } else {
        // MPEG-1 PES header
        let mut i = 0usize;
        while i < body.len() && body[i] == 0xFF {
            i += 1;
        }
        if i < body.len() && (body[i] & 0xC0) == 0x40 {
            i += 2; // STD buffer
        }
        if i >= body.len() {
            return None;
        }
        let tag = body[i] & 0xF0;
        let pts = if tag == 0x20 && i + 5 <= body.len() {
            let p = parse_pes_ts(&body[i..i + 5]);
            i += 5;
            Some(p)
        } else if tag == 0x30 && i + 10 <= body.len() {
            let p = parse_pes_ts(&body[i..i + 5]);
            i += 10;
            Some(p)
        } else if body[i] == 0x0F {
            i += 1;
            None
        } else {
            return None;
        };
        if i <= body.len() {
            Some((pts, &body[i..]))
        } else {
            None
        }
    }
}

fn parse_pes_ts(b: &[u8]) -> i64 {
    let p32_30 = ((b[0] >> 1) & 0x07) as i64;
    let p29_22 = b[1] as i64;
    let p21_15 = ((b[2] >> 1) & 0x7F) as i64;
    let p14_7 = b[3] as i64;
    let p6_0 = ((b[4] >> 1) & 0x7F) as i64;
    (p32_30 << 30) | (p29_22 << 22) | (p21_15 << 15) | (p14_7 << 7) | p6_0
}

fn pts_diff_90k(a: i64, b: i64) -> i64 {
    let mut d = a - b;
    if d < -(PTS_WRAP / 2) {
        d += PTS_WRAP;
    } else if d > (PTS_WRAP / 2) {
        d -= PTS_WRAP;
    }
    d
}

fn pts90k_to_ns(ticks: i64) -> i64 {
    ((ticks as i128 * 1_000_000_000i128) / 90_000i128) as i64
}

fn find_leading_header_before(buf: &[u8], pic_pos: usize) -> usize {
    // Walk backwards slightly (up to 512 bytes) to keep sequence (0xB3) / GOP (0xB8) attached to the upcoming picture
    let lo = pic_pos.saturating_sub(512);
    let mut best = pic_pos;
    let mut i = lo;
    while i + 3 < pic_pos {
        if buf[i] == 0 && buf[i + 1] == 0 && buf[i + 2] == 1 {
            let c = buf[i + 3];
            if c == 0xB3 || c == 0xB8 {
                best = best.min(i);
                break;
            }
        }
        i += 1;
    }
    best
}

fn mpeg2_frame_is_keyframe(data: &[u8]) -> bool {
    let mut i = 0usize;
    while i + 5 < data.len() {
        if data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1 && data[i + 3] == 0x00 {
            let pct = (data[i + 5] >> 3) & 0x07;
            return pct == 1;
        }
        i += 1;
    }
    false
}

pub(crate) fn probe_mpeg2_interlaced(data: &[u8]) -> bool {
    let mut i = 0usize;
    while i + 9 < data.len() {
        if data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1 && data[i + 3] == 0xB5 {
            let ext_id = data[i + 4] >> 4;
            if ext_id == 8 && i + 8 < data.len() {
                // Picture Coding Extension: byte +8 bit 7 = progressive_frame
                let progressive_frame = (data[i + 8] & 0x80) != 0;
                return !progressive_frame;
            }
        }
        i += 1;
    }
    false
}

pub(crate) fn probe_mpeg2_seq_header(data: &[u8]) -> Option<(u32, u32, Option<f64>)> {
    const FPS_TABLE: [f64; 9] = [
        0.0,
        24000.0 / 1001.0,
        24.0,
        25.0,
        30000.0 / 1001.0,
        30.0,
        50.0,
        60000.0 / 1001.0,
        60.0,
    ];
    let mut i = 0usize;
    while i + 8 < data.len() {
        if data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1 && data[i + 3] == 0xB3 {
            let w = ((data[i + 4] as u32) << 4) | ((data[i + 5] as u32) >> 4);
            let h = (((data[i + 5] as u32) & 0x0F) << 8) | data[i + 6] as u32;
            let fps_code = (data[i + 7] & 0x0F) as usize;
            let fps = FPS_TABLE.get(fps_code).copied().filter(|&f| f > 0.0);
            if w > 0 && h > 0 {
                return Some((w, h, fps));
            }
        }
        i += 1;
    }
    None
}

fn probe_mpeg_audio_sr_ch(data: &[u8]) -> Option<(u32, u16)> {
    for i in 0..data.len().saturating_sub(4) {
        if data[i] == 0xFF && (data[i + 1] & 0xE0) == 0xE0 {
            let ver = (data[i + 1] >> 3) & 3;
            let sr_idx = (data[i + 2] >> 2) & 3;
            let mode = (data[i + 3] >> 6) & 3;
            if ver == 1 || sr_idx == 3 {
                continue;
            }
            let sr = match (ver, sr_idx) {
                (3, 0) => 44_100,
                (3, 1) => 48_000,
                (3, 2) => 32_000,
                (2, 0) => 22_050,
                (2, 1) => 24_000,
                (2, 2) => 16_000,
                _ => 48_000,
            };
            return Some((sr, if mode == 3 { 1 } else { 2 }));
        }
    }
    None
}

fn scan_ps_tail_max_pts<R: Read + Seek>(
    reader: &mut R,
    file_len: u64,
    base_pts: i64,
) -> Result<Option<i64>> {
    let tail_len = file_len.min(512 * 1024) as usize;
    let start = file_len.saturating_sub(tail_len as u64);
    reader.seek(SeekFrom::Start(start))?;
    let mut buf = vec![0u8; tail_len];
    reader.read_exact(&mut buf)?;

    let mut max_pts: Option<i64> = None;
    let mut off = 0usize;
    while off + 14 <= buf.len() {
        let Some(sc) = find_ps_start_code(&buf, off) else {
            break;
        };
        let code = buf[sc + 3];
        if (0xC0..=0xEF).contains(&code) || code == 0xBD {
            let pes_len = u16::from_be_bytes([buf[sc + 4], buf[sc + 5]]) as usize;
            let end = (sc + 6 + pes_len).min(buf.len());
            if let Some((Some(p), _)) = parse_ps_pes_body(&buf[sc + 6..end]) {
                if pts_diff_90k(p, base_pts) > 0 {
                    match max_pts {
                        None => max_pts = Some(p),
                        Some(cur) if pts_diff_90k(p, cur) > 0 => max_pts = Some(p),
                        _ => {}
                    }
                }
            }
            off = end.max(sc + 4);
        } else {
            off = sc + 4;
        }
    }
    Ok(max_pts)
}
