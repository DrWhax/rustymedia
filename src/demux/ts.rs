//! Pure-Rust MPEG-TS (`.ts`) and Blu-ray BDAV (`.m2ts`) demuxer.
//!
//! Supports 188-byte TS and 192-byte M2TS packet strides, PAT/PMT discovery,
//! H.264 / HEVC / VC-1 video (with SPS width/height/HDR VUI extraction),
//! AAC (ADTS frame splitting + AudioSpecificConfig synthesis), MP1/MP2/MP3,
//! AC-3 / E-AC-3, Opus audio, Blu-ray PGS (`0x90`) subtitles, duration tail-scan,
//! and proportional byte-offset seeking.

use super::{
    AudioCodec, AudioTrackInfo, ColorInfo, ContainerFormat, Demuxer, MediaInfo, Packet,
    SubtitleCodec, SubtitleTrackInfo, TrackKind, VideoCodec, VideoTrackInfo,
};
use anyhow::{Result, bail};
use std::collections::{HashMap, VecDeque};
use std::io::{Read, Seek, SeekFrom};
use std::time::Duration;

const PTS_WRAP: i64 = 1i64 << 33;

#[derive(Debug, Clone)]
enum StreamKind {
    Video(VideoCodec),
    Audio(AudioCodec),
    Subtitle(SubtitleCodec),
}

#[derive(Debug, Clone)]
struct PidTrack {
    pid: u16,
    track_id: u32,
    kind: StreamKind,
    language: Option<String>,
    sample_rate: u32,
    channels: u16,
    extradata: Vec<u8>,
}

struct PesAccumulator {
    buf: Vec<u8>,
    started: bool,
    random_access: bool,
}

impl PesAccumulator {
    fn new() -> Self {
        Self {
            buf: Vec::with_capacity(64 * 1024),
            started: false,
            random_access: false,
        }
    }

    fn reset(&mut self) {
        self.buf.clear();
        self.started = false;
        self.random_access = false;
    }
}

pub struct TsDemuxer<R: Read + Seek> {
    reader: R,
    file_len: u64,
    packet_size: usize,
    sync_offset: usize,
    first_sync_pos: u64,
    info: MediaInfo,
    tracks_by_pid: HashMap<u16, PidTrack>,
    pes_accum: HashMap<u16, PesAccumulator>,
    pending: VecDeque<Packet>,
    base_pts_90k: i64,
    duration_ns: Option<i64>,
    eof: bool,
    pkt_buf: Vec<u8>,
}

impl<R: Read + Seek> TsDemuxer<R> {
    pub fn open(mut reader: R) -> Result<Self> {
        let file_len = reader.seek(SeekFrom::End(0))?;
        reader.seek(SeekFrom::Start(0))?;

        // Probe first 64 KB to detect TS (188) vs M2TS (192) packet stride and sync offset
        let probe_head_len = (file_len as usize).min(64 * 1024);
        let mut head = vec![0u8; probe_head_len];
        reader.read_exact(&mut head)?;

        let (packet_size, sync_offset, first_sync_pos) = detect_ts_layout(&head)
            .ok_or_else(|| anyhow::anyhow!("not a valid MPEG-TS / M2TS stream"))?;

        // Scan initial window (up to 4 MB) to find PAT, PMT, elementary stream metadata, and base PTS
        let scan_len = file_len.saturating_sub(first_sync_pos).min(4 * 1024 * 1024) as usize;
        let scan_packets = scan_len / packet_size;
        let mut scan_buf = vec![0u8; scan_packets * packet_size];
        reader.seek(SeekFrom::Start(first_sync_pos))?;
        reader.read_exact(&mut scan_buf)?;

        let mut pmt_pid: Option<u16> = None;
        let mut pmt_streams: Vec<(u16, StreamKind, Option<String>)> = Vec::new();
        let mut psi_accum: HashMap<u16, Vec<u8>> = HashMap::new();

        for chunk in scan_buf.chunks_exact(packet_size) {
            let ts = &chunk[sync_offset..sync_offset + 188];
            if ts[0] != 0x47 {
                continue;
            }
            let pusi = (ts[1] & 0x40) != 0;
            let pid = (((ts[1] & 0x1F) as u16) << 8) | ts[2] as u16;
            let afc = (ts[3] >> 4) & 0x03;
            let Some(payload) = ts_payload(ts, afc) else {
                continue;
            };

            if pid == 0x0000 && pmt_pid.is_none() {
                if let Some(sec) = collect_psi_section(&mut psi_accum, pid, pusi, payload) {
                    pmt_pid = parse_pat(&sec);
                }
            } else if Some(pid) == pmt_pid && pmt_streams.is_empty() {
                if let Some(sec) = collect_psi_section(&mut psi_accum, pid, pusi, payload) {
                    pmt_streams = parse_pmt(&sec);
                    if !pmt_streams.is_empty() {
                        break;
                    }
                }
            }
        }

        if pmt_streams.is_empty() {
            bail!("MPEG-TS stream has no recognized audio/video tracks in PMT");
        }

        let mut tracks_by_pid: HashMap<u16, PidTrack> = HashMap::new();
        let mut track_order: Vec<u16> = Vec::new();
        for (idx, (pid, kind, lang)) in pmt_streams.into_iter().enumerate() {
            let track_id = (idx + 1) as u32;
            track_order.push(pid);
            tracks_by_pid.insert(
                pid,
                PidTrack {
                    pid,
                    track_id,
                    kind,
                    language: lang,
                    sample_rate: 48_000,
                    channels: 2,
                    extradata: Vec::new(),
                },
            );
        }

        // Probe first PES packets per PID for base PTS, video SPS (w/h/color/fps), and audio params
        let mut probe_acc: HashMap<u16, PesAccumulator> = tracks_by_pid
            .keys()
            .map(|&pid| (pid, PesAccumulator::new()))
            .collect();
        let mut base_pts_90k: Option<i64> = None;
        let mut video_dims: HashMap<u16, (u32, u32, ColorInfo)> = HashMap::new();
        let mut video_pts_samples: HashMap<u16, Vec<i64>> = HashMap::new();
        let mut audio_probed: HashMap<u16, (u32, u16, Vec<u8>)> = HashMap::new();

        for chunk in scan_buf.chunks_exact(packet_size) {
            let ts = &chunk[sync_offset..sync_offset + 188];
            if ts[0] != 0x47 {
                continue;
            }
            let pusi = (ts[1] & 0x40) != 0;
            let pid = (((ts[1] & 0x1F) as u16) << 8) | ts[2] as u16;
            let afc = (ts[3] >> 4) & 0x03;
            let Some(payload) = ts_payload(ts, afc) else {
                continue;
            };
            let Some(acc) = probe_acc.get_mut(&pid) else {
                continue;
            };

            if pusi {
                if acc.started && !acc.buf.is_empty() {
                    if let Some(track) = tracks_by_pid.get(&pid) {
                        inspect_probe_pes(
                            track,
                            &acc.buf,
                            &mut base_pts_90k,
                            &mut video_dims,
                            &mut video_pts_samples,
                            &mut audio_probed,
                        );
                    }
                }
                acc.buf.clear();
                acc.started = true;
            }
            if acc.started {
                acc.buf.extend_from_slice(payload);
            }
        }
        // Flush any remaining accumulated PES from probe window
        for (&pid, acc) in &probe_acc {
            if acc.started && !acc.buf.is_empty() {
                if let Some(track) = tracks_by_pid.get(&pid) {
                    inspect_probe_pes(
                        track,
                        &acc.buf,
                        &mut base_pts_90k,
                        &mut video_dims,
                        &mut video_pts_samples,
                        &mut audio_probed,
                    );
                }
            }
        }

        let base_pts = base_pts_90k.unwrap_or(0);

        // Scan tail (last 1 MB) for max PTS to estimate total duration
        let end_pts_90k = scan_tail_max_pts(
            &mut reader,
            file_len,
            first_sync_pos,
            packet_size,
            sync_offset,
            &tracks_by_pid,
            base_pts,
        )
        .unwrap_or(None);

        let duration_ns = end_pts_90k.and_then(|end| {
            let diff = pts_diff_90k(end, base_pts);
            if diff > 0 {
                Some(pts90k_to_ns(diff))
            } else {
                None
            }
        });

        let mut video_tracks = Vec::new();
        let mut audio_tracks = Vec::new();
        let mut subtitle_tracks = Vec::new();

        for pid in track_order {
            let Some(t) = tracks_by_pid.get_mut(&pid) else {
                continue;
            };
            if let Some((sr, ch, extra)) = audio_probed.remove(&pid) {
                t.sample_rate = sr;
                t.channels = ch;
                t.extradata = extra;
            }
            match &t.kind {
                StreamKind::Video(codec) => {
                    let (w, h, color) = video_dims
                        .get(&pid)
                        .copied()
                        .unwrap_or((1920, 1080, ColorInfo::default()));
                    let fps = video_pts_samples
                        .get(&pid)
                        .and_then(|pts_list| estimate_fps_from_pts(pts_list));
                    video_tracks.push(VideoTrackInfo {
                        id: t.track_id,
                        codec: codec.clone(),
                        width: w,
                        height: h,
                        fps,
                        extradata: Vec::new(),
                        color,
                        rotation_deg: 0,
                        interlaced: false,
                        language: t.language.clone(),
                        name: None,
                    });
                }
                StreamKind::Audio(codec) => {
                    audio_tracks.push(AudioTrackInfo {
                        id: t.track_id,
                        codec: codec.clone(),
                        sample_rate: t.sample_rate,
                        channels: t.channels,
                        bits_per_sample: 16,
                        block_align: 0,
                        bit_rate: 0,
                        extradata: t.extradata.clone(),
                        language: t.language.clone(),
                        name: None,
                    });
                }
                StreamKind::Subtitle(codec) => {
                    subtitle_tracks.push(SubtitleTrackInfo {
                        id: t.track_id,
                        codec: *codec,
                        extradata: Vec::new(),
                        language: t.language.clone(),
                        name: None,
                        default: subtitle_tracks.is_empty(),
                    });
                }
            }
        }

        let pes_accum = tracks_by_pid
            .keys()
            .map(|&pid| (pid, PesAccumulator::new()))
            .collect();

        reader.seek(SeekFrom::Start(first_sync_pos))?;

        let info = MediaInfo {
            container: ContainerFormat::MpegTs,
            duration: duration_ns.map(|ns| Duration::from_nanos(ns.max(0) as u64)),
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
            packet_size,
            sync_offset,
            first_sync_pos,
            info,
            tracks_by_pid,
            pes_accum,
            pending: VecDeque::new(),
            base_pts_90k: base_pts,
            duration_ns,
            eof: false,
            pkt_buf: vec![0u8; packet_size],
        })
    }

    fn emit_pes(&mut self, pid: u16) {
        let Some(track) = self.tracks_by_pid.get(&pid).cloned() else {
            return;
        };
        let Some(acc) = self.pes_accum.get_mut(&pid) else {
            return;
        };
        if !acc.started || acc.buf.is_empty() {
            acc.reset();
            return;
        }
        let raw = std::mem::take(&mut acc.buf);
        let rai = acc.random_access;
        acc.started = false;
        acc.random_access = false;

        let Some((pts_90k, dts_90k, payload)) = parse_pes_header(&raw) else {
            return;
        };
        if payload.is_empty() {
            return;
        }
        let pts_ns = pts_90k
            .map(|p| pts90k_to_ns(pts_diff_90k(p, self.base_pts_90k)))
            .unwrap_or(0)
            .max(0);
        let dts_ns = dts_90k
            .map(|d| pts90k_to_ns(pts_diff_90k(d, self.base_pts_90k)))
            .unwrap_or(pts_ns)
            .max(0);

        match track.kind {
            StreamKind::Video(ref codec) => {
                let is_keyframe = rai || is_annex_b_keyframe(codec, payload);
                self.pending.push_back(Packet {
                    track_id: track.track_id,
                    kind: TrackKind::Video,
                    pts_ns,
                    dts_ns,
                    duration_ns: 0,
                    is_keyframe,
                    data: payload.to_vec(),
                });
            }
            StreamKind::Audio(AudioCodec::Aac) => {
                // Split ADTS frames inside PES and strip 7/9-byte ADTS header for Symphonia
                let sr = track.sample_rate.max(8000) as i64;
                let frame_dur_ns = (1024i64 * 1_000_000_000) / sr;
                let mut off = 0usize;
                let mut frame_idx = 0i64;
                while off + 7 <= payload.len() {
                    if payload[off] == 0xFF && (payload[off + 1] & 0xF0) == 0xF0 {
                        let protection_absent = (payload[off + 1] & 0x01) != 0;
                        let hdr_len = if protection_absent { 7 } else { 9 };
                        let frame_len = (((payload[off + 3] & 0x03) as usize) << 11)
                            | ((payload[off + 4] as usize) << 3)
                            | ((payload[off + 5] >> 5) as usize);
                        if frame_len <= hdr_len || off + frame_len > payload.len() {
                            break;
                        }
                        let raw_aac = payload[off + hdr_len..off + frame_len].to_vec();
                        let ts = pts_ns + frame_idx * frame_dur_ns;
                        self.pending.push_back(Packet {
                            track_id: track.track_id,
                            kind: TrackKind::Audio,
                            pts_ns: ts,
                            dts_ns: ts,
                            duration_ns: frame_dur_ns as u64,
                            is_keyframe: true,
                            data: raw_aac,
                        });
                        off += frame_len;
                        frame_idx += 1;
                    } else {
                        off += 1;
                    }
                }
            }
            StreamKind::Audio(AudioCodec::Mp1 | AudioCodec::Mp2 | AudioCodec::Mp3) => {
                // Split concatenated MPEG audio frames if present inside one PES
                let frames = split_mpeg_audio_frames(payload);
                if frames.is_empty() {
                    self.pending.push_back(Packet {
                        track_id: track.track_id,
                        kind: TrackKind::Audio,
                        pts_ns,
                        dts_ns,
                        duration_ns: 0,
                        is_keyframe: true,
                        data: payload.to_vec(),
                    });
                } else {
                    let sr = track.sample_rate.max(8000) as i64;
                    let step_ns = (1152i64 * 1_000_000_000) / sr;
                    for (i, fdata) in frames.into_iter().enumerate() {
                        let ts = pts_ns + i as i64 * step_ns;
                        self.pending.push_back(Packet {
                            track_id: track.track_id,
                            kind: TrackKind::Audio,
                            pts_ns: ts,
                            dts_ns: ts,
                            duration_ns: step_ns as u64,
                            is_keyframe: true,
                            data: fdata,
                        });
                    }
                }
            }
            StreamKind::Audio(_) => {
                self.pending.push_back(Packet {
                    track_id: track.track_id,
                    kind: TrackKind::Audio,
                    pts_ns,
                    dts_ns,
                    duration_ns: 0,
                    is_keyframe: true,
                    data: payload.to_vec(),
                });
            }
            StreamKind::Subtitle(_) => {
                self.pending.push_back(Packet {
                    track_id: track.track_id,
                    kind: TrackKind::Subtitle,
                    pts_ns,
                    dts_ns,
                    duration_ns: 0,
                    is_keyframe: true,
                    data: payload.to_vec(),
                });
            }
        }
    }

    fn flush_all_pes(&mut self) {
        let pids: Vec<u16> = self.tracks_by_pid.keys().copied().collect();
        for pid in pids {
            self.emit_pes(pid);
        }
    }

    fn resync_reader(&mut self) -> Result<bool> {
        let mut scan = vec![0u8; self.packet_size * 4];
        let pos = self.reader.stream_position()?;
        let n = self.reader.read(&mut scan)?;
        if n < self.packet_size * 2 {
            return Ok(false);
        }
        for i in 0..=n - self.packet_size * 2 {
            if scan[i + self.sync_offset] == 0x47
                && scan[i + self.packet_size + self.sync_offset] == 0x47
            {
                self.reader.seek(SeekFrom::Start(pos + i as u64))?;
                return Ok(true);
            }
        }
        Ok(false)
    }
}

impl<R: Read + Seek + Send> Demuxer for TsDemuxer<R> {
    fn info(&self) -> &MediaInfo {
        &self.info
    }

    fn next_packet(&mut self) -> Result<Option<Packet>> {
        loop {
            if let Some(pkt) = self.pending.pop_front() {
                return Ok(Some(pkt));
            }
            if self.eof {
                return Ok(None);
            }

            let mut read_total = 0usize;
            while read_total < self.packet_size {
                let n = self.reader.read(&mut self.pkt_buf[read_total..])?;
                if n == 0 {
                    self.eof = true;
                    self.flush_all_pes();
                    return Ok(self.pending.pop_front());
                }
                read_total += n;
            }

            let ts_start = self.sync_offset;
            let ts_end = ts_start + 188;
            if self.pkt_buf[ts_start] != 0x47 {
                // Lost sync — attempt to resync
                let cur = self.reader.stream_position()?;
                self.reader
                    .seek(SeekFrom::Start(cur.saturating_sub(self.packet_size as u64 - 1)))?;
                if !self.resync_reader()? {
                    self.eof = true;
                    self.flush_all_pes();
                    return Ok(self.pending.pop_front());
                }
                continue;
            }

            let b1 = self.pkt_buf[ts_start + 1];
            let b2 = self.pkt_buf[ts_start + 2];
            let b3 = self.pkt_buf[ts_start + 3];
            let tei = (b1 & 0x80) != 0;
            if tei {
                continue;
            }
            let pusi = (b1 & 0x40) != 0;
            let pid = (((b1 & 0x1F) as u16) << 8) | b2 as u16;
            if !self.tracks_by_pid.contains_key(&pid) {
                continue;
            }
            let afc = (b3 >> 4) & 0x03;
            let rai = if afc == 2 || afc == 3 {
                self.pkt_buf[ts_start + 4] > 0 && (self.pkt_buf[ts_start + 5] & 0x40) != 0
            } else {
                false
            };
            let payload_start = match afc {
                1 => ts_start + 4,
                3 => {
                    let off = ts_start + 5 + self.pkt_buf[ts_start + 4] as usize;
                    if off < ts_end {
                        off
                    } else {
                        continue;
                    }
                }
                _ => continue,
            };

            if pusi {
                self.emit_pes(pid);
                if let Some(acc) = self.pes_accum.get_mut(&pid) {
                    acc.started = true;
                    acc.random_access = rai;
                    acc.buf.extend_from_slice(&self.pkt_buf[payload_start..ts_end]);
                }
            } else if let Some(acc) = self.pes_accum.get_mut(&pid) {
                if acc.started {
                    if rai {
                        acc.random_access = true;
                    }
                    acc.buf.extend_from_slice(&self.pkt_buf[payload_start..ts_end]);
                }
            }
        }
    }

    fn seek(&mut self, timestamp_ns: i64) -> Result<()> {
        self.pending.clear();
        for acc in self.pes_accum.values_mut() {
            acc.reset();
        }
        self.eof = false;

        let target_offset = if timestamp_ns <= 0 {
            self.first_sync_pos
        } else if let Some(dur_ns) = self.duration_ns.filter(|&d| d > 0) {
            let frac = (timestamp_ns as f64 / dur_ns as f64).clamp(0.0, 0.99);
            let usable = self.file_len.saturating_sub(self.first_sync_pos);
            let approx = (usable as f64 * frac) as u64;
            let aligned = (approx / self.packet_size as u64) * self.packet_size as u64;
            self.first_sync_pos + aligned
        } else {
            self.first_sync_pos
        };

        self.reader.seek(SeekFrom::Start(target_offset))?;
        let _ = self.resync_reader()?;
        Ok(())
    }
}

// ============================================================================
// TS / PSI / PES Parsing Helpers
// ============================================================================

/// Detect `(packet_size, sync_offset, first_sync_pos)` for 188-byte TS or 192-byte M2TS.
pub fn detect_ts_layout(buf: &[u8]) -> Option<(usize, usize, u64)> {
    for &(stride, sync_off) in &[(188usize, 0usize), (192usize, 4usize)] {
        if buf.len() < stride * 3 {
            continue;
        }
        let limit = buf.len().saturating_sub(stride * 3).min(stride * 2);
        for start in 0..=limit {
            if buf[start + sync_off] == 0x47
                && buf[start + stride + sync_off] == 0x47
                && buf[start + stride * 2 + sync_off] == 0x47
            {
                return Some((stride, sync_off, start as u64));
            }
        }
    }
    None
}

fn ts_payload(ts: &[u8], afc: u8) -> Option<&[u8]> {
    match afc {
        1 => Some(&ts[4..]),
        3 => {
            let afl = ts[4] as usize;
            let off = 5 + afl;
            if off < ts.len() {
                Some(&ts[off..])
            } else {
                None
            }
        }
        _ => None,
    }
}

fn collect_psi_section(
    accum: &mut HashMap<u16, Vec<u8>>,
    pid: u16,
    pusi: bool,
    payload: &[u8],
) -> Option<Vec<u8>> {
    if pusi {
        if payload.is_empty() {
            return None;
        }
        let ptr = payload[0] as usize;
        let start = 1 + ptr;
        if start + 3 > payload.len() {
            return None;
        }
        let sec = &payload[start..];
        let sec_len = ((((sec[1] & 0x0F) as usize) << 8) | sec[2] as usize) + 3;
        if sec.len() >= sec_len {
            return Some(sec[..sec_len].to_vec());
        }
        accum.insert(pid, sec.to_vec());
        None
    } else if let Some(buf) = accum.get_mut(&pid) {
        buf.extend_from_slice(payload);
        if buf.len() >= 3 {
            let sec_len = ((((buf[1] & 0x0F) as usize) << 8) | buf[2] as usize) + 3;
            if buf.len() >= sec_len {
                let mut done = accum.remove(&pid)?;
                done.truncate(sec_len);
                return Some(done);
            }
        }
        None
    } else {
        None
    }
}

fn parse_pat(sec: &[u8]) -> Option<u16> {
    if sec.len() < 12 || sec[0] != 0x00 {
        return None;
    }
    let sec_len = ((((sec[1] & 0x0F) as usize) << 8) | sec[2] as usize) + 3;
    let end = sec_len.min(sec.len()).saturating_sub(4); // strip CRC32
    let mut pos = 8usize;
    while pos + 4 <= end {
        let prog_num = u16::from_be_bytes([sec[pos], sec[pos + 1]]);
        let pid = (((sec[pos + 2] & 0x1F) as u16) << 8) | sec[pos + 3] as u16;
        pos += 4;
        if prog_num != 0 && pid != 0 {
            return Some(pid);
        }
    }
    None
}

fn parse_pmt(sec: &[u8]) -> Vec<(u16, StreamKind, Option<String>)> {
    let mut out = Vec::new();
    if sec.len() < 16 || sec[0] != 0x02 {
        return out;
    }
    let sec_len = ((((sec[1] & 0x0F) as usize) << 8) | sec[2] as usize) + 3;
    let end = sec_len.min(sec.len()).saturating_sub(4);
    let prog_info_len = (((sec[10] & 0x0F) as usize) << 8) | sec[11] as usize;
    let mut pos = 12 + prog_info_len;
    while pos + 5 <= end {
        let stream_type = sec[pos];
        let elem_pid = (((sec[pos + 1] & 0x1F) as u16) << 8) | sec[pos + 2] as u16;
        let es_info_len = (((sec[pos + 3] & 0x0F) as usize) << 8) | sec[pos + 4] as usize;
        pos += 5;
        let desc_end = (pos + es_info_len).min(end);
        let descs = &sec[pos..desc_end];
        pos = desc_end;

        let lang = parse_iso639_lang(descs);
        let kind = match stream_type {
            0x01 | 0x02 => Some(StreamKind::Video(VideoCodec::Mpeg2)),
            0x1B => Some(StreamKind::Video(VideoCodec::H264)),
            0x24 => Some(StreamKind::Video(VideoCodec::Hevc)),
            0xEA => Some(StreamKind::Video(VideoCodec::Vc1)),
            0x0F => Some(StreamKind::Audio(AudioCodec::Aac)),
            0x03 => Some(StreamKind::Audio(AudioCodec::Mp2)),
            0x04 => Some(StreamKind::Audio(AudioCodec::Mp3)),
            0x80 => Some(StreamKind::Audio(AudioCodec::BlurayLpcm)),
            0x81 => Some(StreamKind::Audio(AudioCodec::Ac3)),
            0x82 | 0x85 | 0x86 => Some(StreamKind::Audio(AudioCodec::Dts)),
            0x84 | 0x87 => Some(StreamKind::Audio(AudioCodec::Eac3)),
            0x90 => Some(StreamKind::Subtitle(SubtitleCodec::Pgs)),
            0x06 => detect_private_stream_kind(descs),
            _ => None,
        };
        if let Some(k) = kind {
            out.push((elem_pid, k, lang));
        }
    }
    out
}

fn parse_iso639_lang(descs: &[u8]) -> Option<String> {
    let mut i = 0;
    while i + 2 <= descs.len() {
        let tag = descs[i];
        let len = descs[i + 1] as usize;
        i += 2;
        if i + len > descs.len() {
            break;
        }
        if tag == 0x0A && len >= 3 {
            let s = String::from_utf8_lossy(&descs[i..i + 3]).trim().to_string();
            if !s.is_empty() {
                return Some(s);
            }
        }
        i += len;
    }
    None
}

fn detect_private_stream_kind(descs: &[u8]) -> Option<StreamKind> {
    let mut i = 0;
    while i + 2 <= descs.len() {
        let tag = descs[i];
        let len = descs[i + 1] as usize;
        i += 2;
        if i + len > descs.len() {
            break;
        }
        let body = &descs[i..i + len];
        match tag {
            0x6A => return Some(StreamKind::Audio(AudioCodec::Ac3)),
            0x7A => return Some(StreamKind::Audio(AudioCodec::Eac3)),
            0x05 if len >= 4 => match &body[..4] {
                b"AC-3" => return Some(StreamKind::Audio(AudioCodec::Ac3)),
                b"EAC3" => return Some(StreamKind::Audio(AudioCodec::Eac3)),
                b"DTS " | b"DTS1" | b"DTS2" | b"DTS3" => {
                    return Some(StreamKind::Audio(AudioCodec::Dts));
                }
                b"Opus" => return Some(StreamKind::Audio(AudioCodec::Opus)),
                b"HDMV" => {}
                _ => {}
            },
            _ => {}
        }
        i += len;
    }
    None
}

fn parse_pes_header(pes: &[u8]) -> Option<(Option<i64>, Option<i64>, &[u8])> {
    if pes.len() < 9 || pes[0] != 0x00 || pes[1] != 0x00 || pes[2] != 0x01 {
        return None;
    }
    let flags2 = pes[7];
    let hdr_data_len = pes[8] as usize;
    let payload_start = 9 + hdr_data_len;
    if payload_start > pes.len() {
        return None;
    }
    let pts_dts_flags = (flags2 >> 6) & 0x03;
    let pts = if pts_dts_flags >= 2 && hdr_data_len >= 5 {
        Some(parse_pes_timestamp(&pes[9..14]))
    } else {
        None
    };
    let dts = if pts_dts_flags == 3 && hdr_data_len >= 10 {
        Some(parse_pes_timestamp(&pes[14..19]))
    } else {
        pts
    };
    Some((pts, dts, &pes[payload_start..]))
}

fn parse_pes_timestamp(b: &[u8]) -> i64 {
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

fn inspect_probe_pes(
    track: &PidTrack,
    raw: &[u8],
    base_pts: &mut Option<i64>,
    video_dims: &mut HashMap<u16, (u32, u32, ColorInfo)>,
    video_pts_samples: &mut HashMap<u16, Vec<i64>>,
    audio_probed: &mut HashMap<u16, (u32, u16, Vec<u8>)>,
) {
    let Some((pts_90k, _, payload)) = parse_pes_header(raw) else {
        return;
    };
    if let Some(p) = pts_90k {
        match *base_pts {
            None => *base_pts = Some(p),
            Some(cur) if pts_diff_90k(p, cur) < 0 => *base_pts = Some(p),
            _ => {}
        }
    }
    match &track.kind {
        StreamKind::Video(codec) => {
            if let Some(p) = pts_90k {
                let list = video_pts_samples.entry(track.pid).or_default();
                if list.len() < 32 {
                    list.push(p);
                }
            }
            if !video_dims.contains_key(&track.pid) {
                if *codec == VideoCodec::Mpeg2 {
                    if let Some((w, h, _)) = super::mpegps::probe_mpeg2_seq_header(payload) {
                        video_dims.insert(track.pid, (w, h, ColorInfo::default()));
                    }
                } else if let Some((w, h, color)) =
                    crate::video::bitstream::parse_sps_info(codec.clone(), payload)
                {
                    if w > 0 && h > 0 {
                        video_dims.insert(track.pid, (w, h, color.unwrap_or_default()));
                    }
                }
            }
        }
        StreamKind::Audio(codec) => {
            if !audio_probed.contains_key(&track.pid) {
                if let Some(probed) = probe_audio_elementary(codec, payload) {
                    audio_probed.insert(track.pid, probed);
                }
            }
        }
        StreamKind::Subtitle(_) => {}
    }
}

fn probe_audio_elementary(codec: &AudioCodec, data: &[u8]) -> Option<(u32, u16, Vec<u8>)> {
    match codec {
        AudioCodec::Aac => {
            // Find ADTS sync (0xFFFx)
            for i in 0..data.len().saturating_sub(7) {
                if data[i] == 0xFF && (data[i + 1] & 0xF0) == 0xF0 {
                    let obj_type = ((data[i + 2] >> 6) & 0x03) + 1; // AAC-LC = 2
                    let sr_idx = (data[i + 2] >> 2) & 0x0F;
                    let ch = (((data[i + 2] & 0x01) << 2) | (data[i + 3] >> 6)) as u16;
                    let sr = ADTS_SAMPLE_RATES.get(sr_idx as usize).copied().unwrap_or(48_000);
                    let asc = vec![
                        (obj_type << 3) | (sr_idx >> 1),
                        ((sr_idx & 1) << 7) | ((ch.max(1) as u8) << 3),
                    ];
                    return Some((sr, ch.max(1), asc));
                }
            }
            None
        }
        AudioCodec::Ac3 | AudioCodec::Eac3 => {
            for i in 0..data.len().saturating_sub(6) {
                if data[i] == 0x0B && data[i + 1] == 0x77 {
                    let bsid = (data[i + 5] >> 3) & 0x1F;
                    if bsid <= 10 {
                        // Classic AC-3
                        let fscod = (data[i + 4] >> 6) & 0x03;
                        let sr = match fscod {
                            0 => 48_000,
                            1 => 44_100,
                            2 => 32_000,
                            _ => 48_000,
                        };
                        let acmod = (data[i + 6] >> 5) & 0x07;
                        let ch = ac3_acmod_channels(acmod);
                        return Some((sr, ch, Vec::new()));
                    } else {
                        // E-AC-3
                        let fscod = (data[i + 4] >> 6) & 0x03;
                        let sr = match fscod {
                            0 => 48_000,
                            1 => 44_100,
                            2 => 32_000,
                            _ => 48_000,
                        };
                        let acmod = (data[i + 4] >> 1) & 0x07;
                        let lfe = (data[i + 4] & 1) as u16;
                        return Some((sr, ac3_acmod_channels(acmod) + lfe, Vec::new()));
                    }
                }
            }
            None
        }
        AudioCodec::Mp1 | AudioCodec::Mp2 | AudioCodec::Mp3 => {
            for i in 0..data.len().saturating_sub(4) {
                if let Some((sr, ch, _)) = parse_mpeg_audio_header(&data[i..i + 4]) {
                    return Some((sr, ch, Vec::new()));
                }
            }
            None
        }
        _ => None,
    }
}

const ADTS_SAMPLE_RATES: [u32; 13] = [
    96_000, 88_200, 64_000, 48_000, 44_100, 32_000, 24_000, 22_050, 16_000, 12_000, 11_025, 8_000,
    7_350,
];

fn ac3_acmod_channels(acmod: u8) -> u16 {
    match acmod {
        0 => 2,
        1 => 1,
        2 => 2,
        3 => 3,
        4 => 3,
        5 => 4,
        6 => 4,
        7 => 5,
        _ => 2,
    }
}

fn parse_mpeg_audio_header(h: &[u8]) -> Option<(u32, u16, usize)> {
    if h.len() < 4 || h[0] != 0xFF || (h[1] & 0xE0) != 0xE0 {
        return None;
    }
    let ver = (h[1] >> 3) & 0x03;
    let layer = (h[1] >> 1) & 0x03;
    let br_idx = ((h[2] >> 4) & 0x0F) as usize;
    let sr_idx = ((h[2] >> 2) & 0x03) as usize;
    let pad = ((h[2] >> 1) & 0x01) as usize;
    let mode = (h[3] >> 6) & 0x03;
    if ver == 1 || layer == 0 || br_idx == 0 || br_idx == 15 || sr_idx == 3 {
        return None;
    }
    let sr = match (ver, sr_idx) {
        (3, 0) => 44_100,
        (3, 1) => 48_000,
        (3, 2) => 32_000,
        (2, 0) => 22_050,
        (2, 1) => 24_000,
        (2, 2) => 16_000,
        (0, 0) => 11_025,
        (0, 1) => 12_000,
        (0, 2) => 8_000,
        _ => return None,
    };
    let bitrate_kbps: usize = match (ver == 3, layer) {
        (true, 3) => [0, 32, 64, 96, 128, 160, 192, 224, 256, 288, 320, 352, 384, 416, 448][br_idx],
        (true, 2) => [0, 32, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384][br_idx],
        (true, 1) => [0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320][br_idx],
        (false, 3) => [0, 32, 48, 56, 64, 80, 96, 112, 128, 144, 160, 176, 192, 224, 256][br_idx],
        (false, 1 | 2) => [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160][br_idx],
        _ => return None,
    };
    let frame_len = if layer == 3 {
        (12 * bitrate_kbps * 1000 / sr as usize + pad) * 4
    } else if ver == 3 || layer == 2 {
        144 * bitrate_kbps * 1000 / sr as usize + pad
    } else {
        72 * bitrate_kbps * 1000 / sr as usize + pad
    };
    let ch = if mode == 3 { 1 } else { 2 };
    Some((sr, ch, frame_len))
}

fn split_mpeg_audio_frames(data: &[u8]) -> Vec<Vec<u8>> {
    let mut frames = Vec::new();
    let mut off = 0usize;
    while off + 4 <= data.len() {
        if let Some((_, _, flen)) = parse_mpeg_audio_header(&data[off..off + 4]) {
            if flen >= 4 && off + flen <= data.len() {
                frames.push(data[off..off + flen].to_vec());
                off += flen;
                continue;
            }
        }
        off += 1;
    }
    frames
}

fn estimate_fps_from_pts(pts_list: &[i64]) -> Option<f64> {
    if pts_list.len() < 3 {
        return None;
    }
    let mut sorted = pts_list.to_vec();
    sorted.sort_unstable();
    let mut min_delta = i64::MAX;
    for w in sorted.windows(2) {
        let d = pts_diff_90k(w[1], w[0]);
        if d > 500 && d < 20_000 && d < min_delta {
            min_delta = d;
        }
    }
    if min_delta < i64::MAX {
        let fps = 90_000.0 / min_delta as f64;
        if (10.0..=120.0).contains(&fps) {
            return Some(fps);
        }
    }
    None
}

fn is_annex_b_keyframe(codec: &VideoCodec, data: &[u8]) -> bool {
    let mut i = 0usize;
    while i + 4 < data.len() {
        let sc = if data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 0 && data[i + 3] == 1 {
            4
        } else if data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1 {
            3
        } else {
            0
        };
        if sc > 0 && i + sc < data.len() {
            let b = data[i + sc];
            match codec {
                VideoCodec::H264 if (b & 0x1F) == 5 => return true,
                VideoCodec::Hevc if matches!((b >> 1) & 0x3F, 16..=21) => return true,
                VideoCodec::Mpeg2 if b == 0x00 && i + sc + 2 < data.len() => {
                    if ((data[i + sc + 2] >> 3) & 0x07) == 1 {
                        return true;
                    }
                }
                _ => {}
            }
            i += sc + 1;
        } else {
            i += 1;
        }
    }
    false
}

fn scan_tail_max_pts<R: Read + Seek>(
    reader: &mut R,
    file_len: u64,
    first_sync_pos: u64,
    packet_size: usize,
    sync_offset: usize,
    tracks_by_pid: &HashMap<u16, PidTrack>,
    base_pts: i64,
) -> Result<Option<i64>> {
    let tail_len = file_len.saturating_sub(first_sync_pos).min(1024 * 1024);
    let start_raw = file_len.saturating_sub(tail_len);
    let aligned_off = ((start_raw.saturating_sub(first_sync_pos)) / packet_size as u64)
        * packet_size as u64;
    let start_pos = first_sync_pos + aligned_off;
    let bytes = (file_len.saturating_sub(start_pos) as usize / packet_size) * packet_size;
    if bytes == 0 {
        return Ok(None);
    }
    let mut buf = vec![0u8; bytes];
    reader.seek(SeekFrom::Start(start_pos))?;
    reader.read_exact(&mut buf)?;

    let mut max_pts: Option<i64> = None;
    for chunk in buf.chunks_exact(packet_size) {
        let ts = &chunk[sync_offset..sync_offset + 188];
        if ts[0] != 0x47 {
            continue;
        }
        let pusi = (ts[1] & 0x40) != 0;
        if !pusi {
            continue;
        }
        let pid = (((ts[1] & 0x1F) as u16) << 8) | ts[2] as u16;
        if !tracks_by_pid.contains_key(&pid) {
            continue;
        }
        let afc = (ts[3] >> 4) & 0x03;
        let Some(payload) = ts_payload(ts, afc) else {
            continue;
        };
        if let Some((Some(p), _, _)) = parse_pes_header(payload) {
            if pts_diff_90k(p, base_pts) > 0 {
                match max_pts {
                    None => max_pts = Some(p),
                    Some(cur) if pts_diff_90k(p, cur) > 0 => max_pts = Some(p),
                    _ => {}
                }
            }
        }
    }
    Ok(max_pts)
}
