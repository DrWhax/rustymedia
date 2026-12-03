//! Pure-Rust RIFF / AVI (including OpenDML `AVIX`) demuxer.
//!
//! Parses `hdrl` (`avih`, `strl`/`strh`/`strf`), builds a seekable sample index
//! from `idx1` (handling both `movi`-relative and absolute offsets) or direct
//! `movi` chunk scanning, and supports H.264, HEVC, VP8, VP9, AV1, WMV2/3, VC-1
//! video plus MP3, MP2, AC-3, AAC, PCM, FLAC, and WMA audio.

use super::{
    AudioCodec, AudioTrackInfo, ColorInfo, ContainerFormat, Demuxer, MediaInfo, Packet, TrackKind,
    VideoCodec, VideoTrackInfo,
};
use anyhow::{Result, bail};
use std::io::{Read, Seek, SeekFrom};
use std::time::Duration;

#[derive(Debug, Clone)]
struct AviStream {
    index: usize,
    track_id: u32,
    kind: TrackKind,
    scale: u32,
    rate: u32,
    sample_size: u32,
    video_codec: Option<VideoCodec>,
    audio_codec: Option<AudioCodec>,
    width: u32,
    height: u32,
    sample_rate: u32,
    channels: u16,
    bits_per_sample: u16,
    block_align: u32,
    bit_rate: u32,
    extradata: Vec<u8>,
}

#[derive(Debug, Clone)]
struct AviSample {
    stream_idx: usize,
    track_id: u32,
    kind: TrackKind,
    offset: u64,
    size: u32,
    pts_ns: i64,
    duration_ns: u64,
    is_keyframe: bool,
}

pub struct AviDemuxer<R: Read + Seek> {
    reader: R,
    info: MediaInfo,
    samples: Vec<AviSample>,
    cursor: usize,
}

impl<R: Read + Seek> AviDemuxer<R> {
    pub fn open(mut reader: R) -> Result<Self> {
        let file_len = reader.seek(SeekFrom::End(0))?;
        reader.seek(SeekFrom::Start(0))?;

        let mut hdr = [0u8; 12];
        reader.read_exact(&mut hdr)?;
        if &hdr[0..4] != b"RIFF" || &hdr[8..12] != b"AVI " {
            bail!("not a RIFF AVI file");
        }

        let mut streams: Vec<AviStream> = Vec::new();
        let mut avih_us_per_frame: u32 = 0;
        let mut avih_total_frames: u32 = 0;
        let mut movi_ranges: Vec<(u64, u64)> = Vec::new();
        let mut idx1_range: Option<(u64, u64)> = None;
        let mut title: Option<String> = None;

        // Walk top-level RIFF chunks (AVI  + any OpenDML AVIX chunks)
        let mut riff_pos = 0u64;
        while riff_pos + 12 <= file_len {
            reader.seek(SeekFrom::Start(riff_pos))?;
            let mut rh = [0u8; 12];
            if reader.read_exact(&mut rh).is_err() {
                break;
            }
            if &rh[0..4] != b"RIFF" {
                break;
            }
            let riff_size = u32::from_le_bytes([rh[4], rh[5], rh[6], rh[7]]) as u64;
            let riff_end = (riff_pos + 8 + riff_size).min(file_len);
            let form_type = &rh[8..12];

            if form_type == b"AVI " || form_type == b"AVIX" {
                let mut pos = riff_pos + 12;
                while pos + 8 <= riff_end {
                    reader.seek(SeekFrom::Start(pos))?;
                    let mut ch = [0u8; 8];
                    if reader.read_exact(&mut ch).is_err() {
                        break;
                    }
                    let cid = &ch[0..4];
                    let csize = u32::from_le_bytes([ch[4], ch[5], ch[6], ch[7]]) as u64;
                    let data_start = pos + 8;
                    let data_end = (data_start + csize).min(riff_end);

                    match cid {
                        b"LIST" if csize >= 4 => {
                            let mut lt = [0u8; 4];
                            reader.read_exact(&mut lt)?;
                            match &lt {
                                b"hdrl" => {
                                    parse_hdrl(
                                        &mut reader,
                                        data_start + 4,
                                        data_end,
                                        &mut avih_us_per_frame,
                                        &mut avih_total_frames,
                                        &mut streams,
                                    )?;
                                }
                                b"movi" => {
                                    // Store offset of the "movi" FourCC itself (data_start) and end
                                    movi_ranges.push((data_start, data_end));
                                }
                                b"INFO" => {
                                    if title.is_none() {
                                        title = parse_info_title(&mut reader, data_start + 4, data_end);
                                    }
                                }
                                _ => {}
                            }
                        }
                        b"idx1" if idx1_range.is_none() => {
                            idx1_range = Some((data_start, data_end));
                        }
                        _ => {}
                    }

                    let padded = csize + (csize & 1);
                    let next = data_start.saturating_add(padded);
                    if next <= pos {
                        break;
                    }
                    pos = next;
                }
            }

            let padded_riff = riff_size + (riff_size & 1);
            let next_riff = riff_pos + 8 + padded_riff;
            if next_riff <= riff_pos {
                break;
            }
            riff_pos = next_riff;
        }

        if streams.is_empty() {
            bail!("AVI file contains no recognized audio/video streams");
        }

        // Build sample index: prefer scanning movi when multiple AVIX chunks exist, else try idx1 first
        let mut samples = Vec::new();
        if movi_ranges.len() == 1 {
            if let Some((idx_start, idx_end)) = idx1_range {
                samples = parse_idx1(
                    &mut reader,
                    idx_start,
                    idx_end,
                    movi_ranges[0].0,
                    file_len,
                    &streams,
                )?;
            }
        }
        if samples.is_empty() {
            for &(movi_fourcc_pos, movi_end) in &movi_ranges {
                scan_movi_chunks(
                    &mut reader,
                    movi_fourcc_pos + 4,
                    movi_end,
                    &streams,
                    &mut samples,
                )?;
            }
        }

        if samples.is_empty() {
            bail!("AVI file contains no playable media samples");
        }

        // Compute timestamps for every sample
        assign_timestamps(&mut samples, &streams, avih_us_per_frame);

        let max_end_ns = samples
            .iter()
            .map(|s| s.pts_ns.saturating_add(s.duration_ns as i64))
            .max()
            .unwrap_or(0);
        let fallback_dur_ns = if avih_us_per_frame > 0 && avih_total_frames > 0 {
            avih_us_per_frame as i64 * avih_total_frames as i64 * 1000
        } else {
            0
        };
        let dur_ns = max_end_ns.max(fallback_dur_ns);

        let mut video_tracks = Vec::new();
        let mut audio_tracks = Vec::new();

        for st in &streams {
            match st.kind {
                TrackKind::Video => {
                    if let Some(ref codec) = st.video_codec {
                        let fps = if st.scale > 0 && st.rate > 0 {
                            Some(st.rate as f64 / st.scale as f64)
                        } else if avih_us_per_frame > 0 {
                            Some(1_000_000.0 / avih_us_per_frame as f64)
                        } else {
                            None
                        };
                        let mut color = ColorInfo::default();
                        if let Some(vui) = crate::video::bitstream::parse_sps_color_info(
                            codec.clone(),
                            &st.extradata,
                        ) {
                            color.merge_fallback(vui);
                        } else if let Some(first_vid) =
                            samples.iter().find(|s| s.stream_idx == st.index && s.size > 0)
                        {
                            // Probe first video frame for inline Annex-B SPS VUI
                            let probe_sz = (first_vid.size as usize).min(4096);
                            let mut buf = vec![0u8; probe_sz];
                            if reader.seek(SeekFrom::Start(first_vid.offset)).is_ok()
                                && reader.read_exact(&mut buf).is_ok()
                            {
                                if let Some(vui) = crate::video::bitstream::parse_sps_color_info(
                                    codec.clone(),
                                    &buf,
                                ) {
                                    color.merge_fallback(vui);
                                }
                            }
                        }
                        video_tracks.push(VideoTrackInfo {
                            id: st.track_id,
                            codec: codec.clone(),
                            width: st.width,
                            height: st.height,
                            fps,
                            extradata: st.extradata.clone(),
                            color,
                            rotation_deg: 0,
                            interlaced: false,
                            language: None,
                            name: None,
                        });
                    }
                }
                TrackKind::Audio => {
                    if let Some(ref codec) = st.audio_codec {
                        audio_tracks.push(AudioTrackInfo {
                            id: st.track_id,
                            codec: codec.clone(),
                            sample_rate: st.sample_rate.max(8000),
                            channels: st.channels.max(1),
                            bits_per_sample: st.bits_per_sample,
                            block_align: st.block_align,
                            bit_rate: st.bit_rate,
                            extradata: st.extradata.clone(),
                            language: None,
                            name: None,
                        });
                    }
                }
                TrackKind::Subtitle => {}
            }
        }

        let info = MediaInfo {
            container: ContainerFormat::Avi,
            duration: if dur_ns > 0 {
                Some(Duration::from_nanos(dur_ns as u64))
            } else {
                None
            },
            title,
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

impl<R: Read + Seek + Send> Demuxer for AviDemuxer<R> {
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
            dts_ns: s.pts_ns,
            duration_ns: s.duration_ns,
            is_keyframe: s.is_keyframe,
            data,
        }))
    }

    fn seek(&mut self, timestamp_ns: i64) -> Result<()> {
        let target = timestamp_ns.max(0);
        // Find the last video keyframe at or before target
        let mut best_video_kf: Option<usize> = None;
        for (i, s) in self.samples.iter().enumerate() {
            if s.kind == TrackKind::Video && s.is_keyframe {
                if s.pts_ns <= target {
                    best_video_kf = Some(i);
                } else {
                    break;
                }
            }
        }
        if let Some(idx) = best_video_kf {
            self.cursor = idx;
        } else {
            // Fallback to first sample at or after target
            self.cursor = self
                .samples
                .iter()
                .position(|s| s.pts_ns >= target)
                .unwrap_or(0);
        }
        Ok(())
    }
}

// ============================================================================
// AVI Header & Index Parsers
// ============================================================================

fn parse_hdrl<R: Read + Seek>(
    r: &mut R,
    start: u64,
    end: u64,
    us_per_frame: &mut u32,
    total_frames: &mut u32,
    streams: &mut Vec<AviStream>,
) -> Result<()> {
    let mut pos = start;
    while pos + 8 <= end {
        r.seek(SeekFrom::Start(pos))?;
        let mut ch = [0u8; 8];
        if r.read_exact(&mut ch).is_err() {
            break;
        }
        let cid = &ch[0..4];
        let csize = u32::from_le_bytes([ch[4], ch[5], ch[6], ch[7]]) as u64;
        let ds = pos + 8;
        let de = (ds + csize).min(end);

        match cid {
            b"avih" if csize >= 20 => {
                let mut buf = [0u8; 20];
                r.read_exact(&mut buf)?;
                *us_per_frame = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]);
                *total_frames = u32::from_le_bytes([buf[16], buf[17], buf[18], buf[19]]);
            }
            b"LIST" if csize >= 4 => {
                let mut lt = [0u8; 4];
                r.read_exact(&mut lt)?;
                if &lt == b"strl" {
                    let stream_idx = streams.len();
                    if let Some(st) = parse_strl(r, ds + 4, de, stream_idx)? {
                        streams.push(st);
                    }
                }
            }
            _ => {}
        }

        let next = ds.saturating_add(csize + (csize & 1));
        if next <= pos {
            break;
        }
        pos = next;
    }
    Ok(())
}

fn parse_strl<R: Read + Seek>(
    r: &mut R,
    start: u64,
    end: u64,
    stream_idx: usize,
) -> Result<Option<AviStream>> {
    let mut fcc_type = [0u8; 4];
    let mut fcc_handler = [0u8; 4];
    let mut scale = 1u32;
    let mut rate = 25u32;
    let mut sample_size = 0u32;
    let mut strf_data: Vec<u8> = Vec::new();

    let mut pos = start;
    while pos + 8 <= end {
        r.seek(SeekFrom::Start(pos))?;
        let mut ch = [0u8; 8];
        if r.read_exact(&mut ch).is_err() {
            break;
        }
        let cid = &ch[0..4];
        let csize = u32::from_le_bytes([ch[4], ch[5], ch[6], ch[7]]) as u64;
        let ds = pos + 8;
        let de = (ds + csize).min(end);

        match cid {
            b"strh" if csize >= 48 => {
                let len = (de - ds) as usize;
                let mut buf = vec![0u8; len];
                r.read_exact(&mut buf)?;
                fcc_type.copy_from_slice(&buf[0..4]);
                fcc_handler.copy_from_slice(&buf[4..8]);
                scale = u32::from_le_bytes([buf[20], buf[21], buf[22], buf[23]]);
                rate = u32::from_le_bytes([buf[24], buf[25], buf[26], buf[27]]);
                sample_size = u32::from_le_bytes([buf[44], buf[45], buf[46], buf[47]]);
            }
            b"strf" => {
                let len = (de - ds) as usize;
                strf_data.resize(len, 0);
                r.read_exact(&mut strf_data)?;
            }
            _ => {}
        }

        let next = ds.saturating_add(csize + (csize & 1));
        if next <= pos {
            break;
        }
        pos = next;
    }

    let track_id = (stream_idx + 1) as u32;
    match &fcc_type {
        b"vids" if strf_data.len() >= 40 => {
            let width = i32::from_le_bytes([strf_data[4], strf_data[5], strf_data[6], strf_data[7]])
                .unsigned_abs();
            let height =
                i32::from_le_bytes([strf_data[8], strf_data[9], strf_data[10], strf_data[11]])
                    .unsigned_abs();
            let bi_comp = [strf_data[16], strf_data[17], strf_data[18], strf_data[19]];
            let codec = map_video_fourcc(bi_comp).or_else(|| map_video_fourcc(fcc_handler));
            let extradata = if strf_data.len() > 40 {
                strf_data[40..].to_vec()
            } else {
                Vec::new()
            };
            Ok(Some(AviStream {
                index: stream_idx,
                track_id,
                kind: TrackKind::Video,
                scale,
                rate,
                sample_size,
                video_codec: Some(codec.unwrap_or_else(|| {
                    VideoCodec::Unknown(String::from_utf8_lossy(&bi_comp).to_string())
                })),
                audio_codec: None,
                width,
                height,
                sample_rate: 0,
                channels: 0,
                bits_per_sample: 0,
                block_align: 0,
                bit_rate: 0,
                extradata,
            }))
        }
        b"auds" if strf_data.len() >= 16 => {
            let format_tag = u16::from_le_bytes([strf_data[0], strf_data[1]]);
            let channels = u16::from_le_bytes([strf_data[2], strf_data[3]]);
            let sample_rate =
                u32::from_le_bytes([strf_data[4], strf_data[5], strf_data[6], strf_data[7]]);
            let avg_bytes_per_sec =
                u32::from_le_bytes([strf_data[8], strf_data[9], strf_data[10], strf_data[11]]);
            let block_align = u16::from_le_bytes([strf_data[12], strf_data[13]]) as u32;
            let bits_per_sample = u16::from_le_bytes([strf_data[14], strf_data[15]]);
            let extradata = if strf_data.len() >= 18 {
                let cb_size = u16::from_le_bytes([strf_data[16], strf_data[17]]) as usize;
                let end = (18 + cb_size).min(strf_data.len());
                strf_data[18..end].to_vec()
            } else {
                Vec::new()
            };
            let codec = match format_tag {
                0x0001 => {
                    if bits_per_sample == 8 {
                        AudioCodec::PcmUnsigned8
                    } else {
                        AudioCodec::PcmSignedLe {
                            bits: bits_per_sample.max(16),
                        }
                    }
                }
                0x0002 => AudioCodec::AdpcmMs,
                0x0003 => AudioCodec::PcmFloatLe {
                    bits: bits_per_sample.max(32),
                },
                0x0011 => AudioCodec::AdpcmIma,
                0x0050 => AudioCodec::Mp2,
                0x0055 => AudioCodec::Mp3,
                0x00FF => AudioCodec::Aac,
                0x2000 => AudioCodec::Ac3,
                0x2001 => AudioCodec::Dts,
                0x0160 => AudioCodec::WmaV1,
                0x0161 => AudioCodec::WmaV2,
                0x0162 => AudioCodec::WmaPro,
                0xF1AC => AudioCodec::Flac,
                other => AudioCodec::Unknown(format!("0x{other:04X}")),
            };
            Ok(Some(AviStream {
                index: stream_idx,
                track_id,
                kind: TrackKind::Audio,
                scale,
                rate,
                sample_size,
                video_codec: None,
                audio_codec: Some(codec),
                width: 0,
                height: 0,
                sample_rate,
                channels,
                bits_per_sample,
                block_align,
                bit_rate: avg_bytes_per_sec.saturating_mul(8),
                extradata,
            }))
        }
        _ => Ok(None),
    }
}

fn map_video_fourcc(cc: [u8; 4]) -> Option<VideoCodec> {
    let up = [
        cc[0].to_ascii_uppercase(),
        cc[1].to_ascii_uppercase(),
        cc[2].to_ascii_uppercase(),
        cc[3].to_ascii_uppercase(),
    ];
    match &up {
        b"H264" | b"X264" | b"AVC1" | b"DAVC" => Some(VideoCodec::H264),
        b"HEVC" | b"H265" | b"HVC1" | b"HEV1" => Some(VideoCodec::Hevc),
        b"VP80" => Some(VideoCodec::Vp8),
        b"VP90" => Some(VideoCodec::Vp9),
        b"AV01" => Some(VideoCodec::Av1),
        b"MPG2" | b"MPEG" | b"MP2V" => Some(VideoCodec::Mpeg2),
        b"MJPG" | b"JPEG" | b"DMB1" | b"LJPG" => Some(VideoCodec::Mjpeg),
        b"WMV2" => Some(VideoCodec::Wmv2),
        b"WMV3" => Some(VideoCodec::Wmv3),
        b"WVC1" => Some(VideoCodec::Vc1),
        _ => None,
    }
}

fn parse_info_title<R: Read + Seek>(r: &mut R, start: u64, end: u64) -> Option<String> {
    let mut pos = start;
    while pos + 8 <= end {
        r.seek(SeekFrom::Start(pos)).ok()?;
        let mut ch = [0u8; 8];
        r.read_exact(&mut ch).ok()?;
        let csize = u32::from_le_bytes([ch[4], ch[5], ch[6], ch[7]]) as u64;
        let ds = pos + 8;
        let de = (ds + csize).min(end);
        if &ch[0..4] == b"INAM" && de > ds {
            let mut buf = vec![0u8; (de - ds) as usize];
            r.read_exact(&mut buf).ok()?;
            let s = String::from_utf8_lossy(&buf)
                .trim_end_matches('\0')
                .trim()
                .to_string();
            if !s.is_empty() {
                return Some(s);
            }
        }
        let next = ds.saturating_add(csize + (csize & 1));
        if next <= pos {
            break;
        }
        pos = next;
    }
    None
}

fn parse_stream_chunk_id(id: &[u8; 4]) -> Option<usize> {
    let d0 = id[0];
    let d1 = id[1];
    if !d0.is_ascii_digit() || !d1.is_ascii_digit() {
        return None;
    }
    let idx = ((d0 - b'0') as usize) * 10 + (d1 - b'0') as usize;
    let kind = &id[2..4];
    if kind == b"dc" || kind == b"db" || kind == b"wb" {
        Some(idx)
    } else {
        None
    }
}

fn parse_idx1<R: Read + Seek>(
    r: &mut R,
    idx_start: u64,
    idx_end: u64,
    movi_fourcc_pos: u64,
    file_len: u64,
    streams: &[AviStream],
) -> Result<Vec<AviSample>> {
    let len = (idx_end - idx_start) as usize;
    let mut raw = vec![0u8; len];
    r.seek(SeekFrom::Start(idx_start))?;
    r.read_exact(&mut raw)?;

    // Determine whether idx1 offsets are relative to `movi` FourCC (standard) or absolute
    let mut base_offset = movi_fourcc_pos;
    if let Some(first_entry) = raw.chunks_exact(16).find(|e| {
        let id = [e[0], e[1], e[2], e[3]];
        parse_stream_chunk_id(&id).is_some()
    }) {
        let id = [first_entry[0], first_entry[1], first_entry[2], first_entry[3]];
        let rel = u32::from_le_bytes([
            first_entry[8],
            first_entry[9],
            first_entry[10],
            first_entry[11],
        ]) as u64;
        let mut probe = [0u8; 4];
        let rel_ok = r.seek(SeekFrom::Start(movi_fourcc_pos + rel)).is_ok()
            && r.read_exact(&mut probe).is_ok()
            && probe == id;
        if !rel_ok {
            let abs_ok = r.seek(SeekFrom::Start(rel)).is_ok()
                && r.read_exact(&mut probe).is_ok()
                && probe == id;
            if abs_ok {
                base_offset = 0;
            }
        }
    }

    let mut samples = Vec::with_capacity(len / 16);
    for e in raw.chunks_exact(16) {
        let id = [e[0], e[1], e[2], e[3]];
        let Some(stream_idx) = parse_stream_chunk_id(&id) else {
            continue;
        };
        let Some(st) = streams.get(stream_idx) else {
            continue;
        };
        let flags = u32::from_le_bytes([e[4], e[5], e[6], e[7]]);
        let off = u32::from_le_bytes([e[8], e[9], e[10], e[11]]) as u64;
        let size = u32::from_le_bytes([e[12], e[13], e[14], e[15]]);
        let data_offset = base_offset + off + 8;
        if data_offset + size as u64 > file_len || size == 0 {
            continue;
        }
        let is_keyframe = (flags & 0x10) != 0 || st.kind == TrackKind::Audio;
        samples.push(AviSample {
            stream_idx,
            track_id: st.track_id,
            kind: st.kind,
            offset: data_offset,
            size,
            pts_ns: 0,
            duration_ns: 0,
            is_keyframe,
        });
    }
    Ok(samples)
}

fn scan_movi_chunks<R: Read + Seek>(
    r: &mut R,
    start: u64,
    end: u64,
    streams: &[AviStream],
    samples: &mut Vec<AviSample>,
) -> Result<()> {
    let mut pos = start;
    while pos + 8 <= end {
        r.seek(SeekFrom::Start(pos))?;
        let mut ch = [0u8; 8];
        if r.read_exact(&mut ch).is_err() {
            break;
        }
        let id = [ch[0], ch[1], ch[2], ch[3]];
        let csize = u32::from_le_bytes([ch[4], ch[5], ch[6], ch[7]]) as u64;
        let ds = pos + 8;
        let de = (ds + csize).min(end);

        if &id == b"LIST" && csize >= 4 {
            let mut lt = [0u8; 4];
            if r.read_exact(&mut lt).is_ok() && &lt == b"rec " {
                scan_movi_chunks(r, ds + 4, de, streams, samples)?;
            }
        } else if let Some(stream_idx) = parse_stream_chunk_id(&id) {
            if let Some(st) = streams.get(stream_idx) {
                if csize > 0 && ds + csize <= end {
                    let is_keyframe = st.kind == TrackKind::Audio || samples.iter().all(|s| s.stream_idx != stream_idx);
                    samples.push(AviSample {
                        stream_idx,
                        track_id: st.track_id,
                        kind: st.kind,
                        offset: ds,
                        size: csize as u32,
                        pts_ns: 0,
                        duration_ns: 0,
                        is_keyframe,
                    });
                }
            }
        }

        let next = ds.saturating_add(csize + (csize & 1));
        if next <= pos {
            break;
        }
        pos = next;
    }
    Ok(())
}

fn assign_timestamps(samples: &mut [AviSample], streams: &[AviStream], avih_us_per_frame: u32) {
    let mut stream_pos_units = vec![0u64; streams.len()];
    for s in samples.iter_mut() {
        let st = &streams[s.stream_idx];
        let units = stream_pos_units[s.stream_idx];
        match st.kind {
            TrackKind::Video => {
                let (pts, dur) = if st.scale > 0 && st.rate > 0 {
                    let p = ((units as u128 * st.scale as u128 * 1_000_000_000u128)
                        / st.rate as u128) as i64;
                    let d = ((st.scale as u128 * 1_000_000_000u128) / st.rate as u128) as u64;
                    (p, d)
                } else {
                    let us = avih_us_per_frame.max(40_000) as u64;
                    ((units * us * 1000) as i64, us * 1000)
                };
                s.pts_ns = pts;
                s.duration_ns = dur;
                stream_pos_units[s.stream_idx] += 1;
            }
            TrackKind::Audio => {
                if st.sample_size > 0 && st.scale > 0 && st.rate > 0 {
                    // CBR audio: `units` is byte count
                    let p = ((units as u128 * st.scale as u128 * 1_000_000_000u128)
                        / (st.rate as u128 * st.sample_size as u128)) as i64;
                    let d = ((s.size as u128 * st.scale as u128 * 1_000_000_000u128)
                        / (st.rate as u128 * st.sample_size as u128)) as u64;
                    s.pts_ns = p;
                    s.duration_ns = d;
                    stream_pos_units[s.stream_idx] += s.size as u64;
                } else if st.scale > 0 && st.rate > 0 {
                    // VBR audio: `units` is chunk count
                    let p = ((units as u128 * st.scale as u128 * 1_000_000_000u128)
                        / st.rate as u128) as i64;
                    let d = ((st.scale as u128 * 1_000_000_000u128) / st.rate as u128) as u64;
                    s.pts_ns = p;
                    s.duration_ns = d;
                    stream_pos_units[s.stream_idx] += 1;
                } else {
                    let sr = st.sample_rate.max(48_000) as u64;
                    let d = (1024 * 1_000_000_000) / sr;
                    s.pts_ns = (units * d) as i64;
                    s.duration_ns = d;
                    stream_pos_units[s.stream_idx] += 1;
                }
            }
            TrackKind::Subtitle => {}
        }
    }
}
