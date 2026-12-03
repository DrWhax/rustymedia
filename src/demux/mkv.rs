//! Pure-Rust, zero-unsafe EBML / Matroska (MKV) & WebM demuxer with accurate
//! `Cues` cluster-boundary seeking, full block lacing (Xiph, EBML, fixed-size),
//! header-stripping support, and embedded subtitle extraction.

use super::{
    AudioCodec, AudioTrackInfo, ChapterInfo, ColorInfo, ContainerFormat, Demuxer, MediaInfo,
    Packet, SubtitleCodec, SubtitleTrackInfo, TrackKind, VideoCodec, VideoTrackInfo,
};
use anyhow::{Result, bail};
use std::collections::{HashMap, HashSet, VecDeque};
use std::io::{Read, Seek, SeekFrom};
use std::time::Duration;

// Top-level & Segment EBML Element IDs
const ID_EBML: u32 = 0x1A45DFA3;
const ID_DOC_TYPE: u32 = 0x4282;
const ID_SEGMENT: u32 = 0x18538067;

const ID_SEEK_HEAD: u32 = 0x114D9B74;
const ID_SEEK: u32 = 0x4DBB;
const ID_SEEK_ID: u32 = 0x53AB;
const ID_SEEK_POS: u32 = 0x53AC;

const ID_INFO: u32 = 0x1549A966;
const ID_TIMESTAMP_SCALE: u32 = 0x2AD7B1;
const ID_DURATION: u32 = 0x4489;
const ID_TITLE: u32 = 0x7BA9;

const ID_TRACKS: u32 = 0x1654AE6B;
const ID_TRACK_ENTRY: u32 = 0xAE;
const ID_TRACK_NUMBER: u32 = 0xD7;
const ID_TRACK_TYPE: u32 = 0x83;
const ID_FLAG_DEFAULT: u32 = 0x88;
const ID_DEFAULT_DURATION: u32 = 0x23E383;
const ID_TRACK_NAME: u32 = 0x536E;
const ID_LANGUAGE: u32 = 0x22B59C;
const ID_LANGUAGE_BCP47: u32 = 0x22B59D;
const ID_CODEC_ID: u32 = 0x86;
const ID_CODEC_PRIVATE: u32 = 0x63A2;
const ID_VIDEO: u32 = 0xE0;
const ID_FLAG_INTERLACED: u32 = 0x9A;
const ID_PIXEL_WIDTH: u32 = 0xB0;
const ID_PIXEL_HEIGHT: u32 = 0xBA;
const ID_COLOUR: u32 = 0x55B0;
const ID_MATRIX_COEFFS: u32 = 0x55B1;
const ID_COLOUR_RANGE: u32 = 0x55B9;
const ID_TRANSFER_CHARS: u32 = 0x55BA;
const ID_PRIMARIES: u32 = 0x55BB;
const ID_MAX_CLL: u32 = 0x55BC;

const ID_ATTACHMENTS: u32 = 0x1941A469;
const ID_ATTACHED_FILE: u32 = 0x61A7;
const ID_FILE_MIME_TYPE: u32 = 0x4660;
const ID_FILE_DATA: u32 = 0x465C;

const ID_CHAPTERS: u32 = 0x1043A770;
const ID_EDITION_ENTRY: u32 = 0x45B9;
const ID_CHAPTER_ATOM: u32 = 0xB6;
const ID_CHAPTER_TIME_START: u32 = 0x91;
const ID_CHAPTER_TIME_END: u32 = 0x92;
const ID_CHAPTER_DISPLAY: u32 = 0x80;
const ID_CHAP_STRING: u32 = 0x85;
const ID_AUDIO: u32 = 0xE1;
const ID_SAMPLING_FREQ: u32 = 0xB5;
const ID_OUT_SAMPLING_FREQ: u32 = 0x78B5;
const ID_CHANNELS: u32 = 0x9F;
const ID_BIT_DEPTH: u32 = 0x6264;
const ID_CONTENT_ENCODINGS: u32 = 0x6D80;
const ID_CONTENT_ENCODING: u32 = 0x6240;
const ID_CONTENT_COMPRESSION: u32 = 0x5034;
const ID_CONTENT_COMP_ALGO: u32 = 0x4254;
const ID_CONTENT_COMP_SETTINGS: u32 = 0x4255;

const ID_CUES: u32 = 0x1C53BB6B;
const ID_CUE_POINT: u32 = 0xBB;
const ID_CUE_TIME: u32 = 0xB3;
const ID_CUE_TRACK_POSITIONS: u32 = 0xB7;
const ID_CUE_TRACK: u32 = 0xF7;
const ID_CUE_CLUSTER_POSITION: u32 = 0xF1;

const ID_CLUSTER: u32 = 0x1F43B675;
const ID_CLUSTER_TIMESTAMP: u32 = 0xE7;
const ID_SIMPLE_BLOCK: u32 = 0xA3;
const ID_BLOCK_GROUP: u32 = 0xA0;
const ID_BLOCK: u32 = 0xA1;
const ID_BLOCK_DURATION: u32 = 0x9B;
const ID_REFERENCE_BLOCK: u32 = 0xFB;

#[derive(Debug, Clone, Copy)]
struct CueEntry {
    time_ns: i64,
    track: u32,
    cluster_file_offset: u64,
}

#[derive(Debug, Default)]
struct ParsedTrack {
    number: u32,
    track_type: u8,
    flag_default: Option<bool>,
    default_duration: Option<u64>,
    name: Option<String>,
    language: Option<String>,
    language_bcp47: Option<String>,
    codec_id: String,
    codec_private: Vec<u8>,
    pixel_width: u32,
    pixel_height: u32,
    interlaced: bool,
    color: ColorInfo,
    sampling_freq: f64,
    out_sampling_freq: Option<f64>,
    channels: u16,
    bit_depth: u16,
    header_strip: Option<Vec<u8>>,
    zlib_compressed: bool,
}

pub struct MkvDemuxer<R: Read + Seek + Send> {
    reader: R,
    file_len: u64,
    segment_end: u64,
    first_cluster_offset: u64,
    info: MediaInfo,
    timestamp_scale_ns: u64,
    track_kinds: HashMap<u32, TrackKind>,
    track_default_dur_ns: HashMap<u32, u64>,
    header_strip: HashMap<u32, Vec<u8>>,
    zlib_tracks: HashSet<u32>,
    cues: Vec<CueEntry>,

    // Current streaming cluster state
    cluster_end: u64,
    cluster_unknown_size: bool,
    cluster_timestamp: u64,
    in_cluster: bool,
    pending_packets: VecDeque<Packet>,
}

impl<R: Read + Seek + Send> MkvDemuxer<R> {
    pub fn open(mut reader: R) -> Result<Self> {
        let file_len = reader.seek(SeekFrom::End(0))?;
        reader.seek(SeekFrom::Start(0))?;

        // 1. Parse EBML Header
        let mut doc_type = String::from("matroska");
        let (ebml_id, ebml_size, ebml_data) = read_element_header(&mut reader, file_len)?
            .ok_or_else(|| anyhow::anyhow!("unexpected EOF reading EBML header"))?;
        if ebml_id != ID_EBML {
            bail!("not a Matroska/WebM file (EBML ID 0x{ebml_id:x})");
        }
        let ebml_end = ebml_size
            .map(|s| (ebml_data + s).min(file_len))
            .unwrap_or(file_len);
        let mut pos = ebml_data;
        while pos < ebml_end {
            reader.seek(SeekFrom::Start(pos))?;
            let Some((id, size, ds)) = read_element_header(&mut reader, ebml_end)? else {
                break;
            };
            let end = size.map(|s| (ds + s).min(ebml_end)).unwrap_or(ebml_end);
            if id == ID_DOC_TYPE {
                doc_type = read_string(&mut reader, ds, end)?;
            }
            if end <= pos {
                break;
            }
            pos = end;
        }

        let container = if doc_type.eq_ignore_ascii_case("webm") {
            ContainerFormat::WebM
        } else {
            ContainerFormat::Mkv
        };

        // 2. Locate Segment element
        reader.seek(SeekFrom::Start(ebml_end))?;
        let mut seg_data_start = None;
        let mut segment_end = file_len;
        while reader.stream_position()? < file_len {
            let cur = reader.stream_position()?;
            let Some((id, size, ds)) = read_element_header(&mut reader, file_len)? else {
                break;
            };
            if id == ID_SEGMENT {
                seg_data_start = Some(ds);
                segment_end = size.map(|s| (ds + s).min(file_len)).unwrap_or(file_len);
                break;
            }
            let next = size.map(|s| (ds + s).min(file_len)).unwrap_or(file_len);
            if next <= cur {
                break;
            }
            reader.seek(SeekFrom::Start(next))?;
        }
        let Some(segment_data_start) = seg_data_start else {
            bail!("Matroska Segment element not found");
        };

        // 3. Scan top-level Segment children until the first Cluster, collecting SeekHead, Info, Tracks, Cues
        let mut timestamp_scale_ns: u64 = 1_000_000;
        let mut duration_units: Option<f64> = None;
        let mut title: Option<String> = None;
        let mut parsed_tracks: Vec<ParsedTrack> = Vec::new();
        let mut raw_cues: Vec<(u64, u32, u64)> = Vec::new();
        let mut chapters: Vec<ChapterInfo> = Vec::new();
        let mut cover_art: Option<Vec<u8>> = None;
        let mut seek_targets: Vec<(u32, u64)> = Vec::new();
        let mut first_cluster_offset: Option<u64> = None;
        let mut saw_info = false;
        let mut saw_tracks = false;
        let mut saw_cues = false;
        let mut saw_chapters = false;
        let mut saw_attachments = false;

        let mut pos = segment_data_start;
        while pos < segment_end {
            reader.seek(SeekFrom::Start(pos))?;
            let Some((id, size, ds)) = read_element_header(&mut reader, segment_end)? else {
                break;
            };
            if id == ID_CLUSTER {
                first_cluster_offset = Some(pos);
                break;
            }
            let end = size
                .map(|s| (ds + s).min(segment_end))
                .unwrap_or(segment_end);
            match id {
                ID_SEEK_HEAD => {
                    parse_seek_head(&mut reader, ds, end, segment_data_start, &mut seek_targets)?;
                }
                ID_INFO => {
                    parse_info(
                        &mut reader,
                        ds,
                        end,
                        &mut timestamp_scale_ns,
                        &mut duration_units,
                        &mut title,
                    )?;
                    saw_info = true;
                }
                ID_TRACKS => {
                    parse_tracks(&mut reader, ds, end, &mut parsed_tracks)?;
                    saw_tracks = true;
                }
                ID_CUES => {
                    parse_cues(&mut reader, ds, end, segment_data_start, &mut raw_cues)?;
                    saw_cues = true;
                }
                ID_CHAPTERS => {
                    let _ = parse_chapters(&mut reader, ds, end, &mut chapters);
                    saw_chapters = true;
                }
                ID_ATTACHMENTS => {
                    let _ = parse_attachments(&mut reader, ds, end, &mut cover_art);
                    saw_attachments = true;
                }
                _ => {}
            }
            if end <= pos {
                break;
            }
            pos = end;
        }

        // 4. Follow SeekHead entries for Info / Tracks / Cues located after the first Cluster (common in mkvmerge & ffmpeg!)
        let mut visited = std::collections::HashSet::new();
        let mut idx = 0usize;
        while idx < seek_targets.len() {
            let (target_id, file_off) = seek_targets[idx];
            idx += 1;
            if file_off >= segment_end || !visited.insert(file_off) {
                continue;
            }
            let need = match target_id {
                ID_SEEK_HEAD => true,
                ID_INFO => !saw_info,
                ID_TRACKS => !saw_tracks,
                ID_CUES => !saw_cues,
                ID_CHAPTERS => !saw_chapters,
                ID_ATTACHMENTS => !saw_attachments,
                _ => false,
            };
            if !need {
                continue;
            }
            if reader.seek(SeekFrom::Start(file_off)).is_err() {
                continue;
            }
            let Ok(Some((id, size, ds))) = read_element_header(&mut reader, segment_end) else {
                continue;
            };
            let end = size
                .map(|s| (ds + s).min(segment_end))
                .unwrap_or(segment_end);
            match id {
                ID_SEEK_HEAD => {
                    let _ = parse_seek_head(
                        &mut reader,
                        ds,
                        end,
                        segment_data_start,
                        &mut seek_targets,
                    );
                }
                ID_INFO if !saw_info => {
                    if parse_info(
                        &mut reader,
                        ds,
                        end,
                        &mut timestamp_scale_ns,
                        &mut duration_units,
                        &mut title,
                    )
                    .is_ok()
                    {
                        saw_info = true;
                    }
                }
                ID_TRACKS if !saw_tracks => {
                    if parse_tracks(&mut reader, ds, end, &mut parsed_tracks).is_ok() {
                        saw_tracks = true;
                    }
                }
                ID_CUES if !saw_cues => {
                    if parse_cues(&mut reader, ds, end, segment_data_start, &mut raw_cues).is_ok() {
                        saw_cues = true;
                    }
                }
                ID_CHAPTERS if !saw_chapters => {
                    if parse_chapters(&mut reader, ds, end, &mut chapters).is_ok() {
                        saw_chapters = true;
                    }
                }
                ID_ATTACHMENTS if !saw_attachments => {
                    if parse_attachments(&mut reader, ds, end, &mut cover_art).is_ok() {
                        saw_attachments = true;
                    }
                }
                _ => {}
            }
        }

        let Some(first_cluster_offset) = first_cluster_offset else {
            bail!("Matroska file contains no Cluster elements");
        };

        // Build MediaInfo & track lookup maps
        let mut track_kinds = HashMap::new();
        let mut track_default_dur_ns = HashMap::new();
        let mut header_strip = HashMap::new();
        let mut zlib_tracks = HashSet::new();
        let mut video_tracks = Vec::new();
        let mut audio_tracks = Vec::new();
        let mut subtitle_tracks = Vec::new();

        for mut pt in parsed_tracks {
            if let Some(d) = pt.default_duration {
                if d > 0 {
                    track_default_dur_ns.insert(pt.number, d);
                }
            }
            if let Some(strip) = pt.header_strip {
                header_strip.insert(pt.number, strip);
            }
            if pt.zlib_compressed {
                zlib_tracks.insert(pt.number);
            }
            let language = pt.language_bcp47.or(pt.language);
            match pt.track_type {
                1 => {
                    let fps = pt.default_duration.and_then(|d| {
                        if d > 0 {
                            Some(1_000_000_000.0 / d as f64)
                        } else {
                            None
                        }
                    });
                    let (codec, extradata) = map_mkv_video_codec(&pt.codec_id, &pt.codec_private);
                    if let Some(vui) = crate::video::bitstream::parse_sps_color_info(codec.clone(), &extradata) {
                        pt.color.merge_fallback(vui);
                    }
                    track_kinds.insert(pt.number, TrackKind::Video);
                    video_tracks.push(VideoTrackInfo {
                        id: pt.number,
                        codec,
                        width: pt.pixel_width,
                        height: pt.pixel_height,
                        fps,
                        extradata,
                        color: pt.color,
                        rotation_deg: 0,
                        interlaced: pt.interlaced,
                        language,
                        name: pt.name,
                    });
                }
                2 => {
                    let sr = pt.out_sampling_freq.unwrap_or(pt.sampling_freq) as u32;
                    let sr = if sr > 0 { sr } else { 48000 };
                    let ch = if pt.channels > 0 { pt.channels } else { 2 };
                    let bd = if pt.bit_depth > 0 { pt.bit_depth } else { 16 };
                    let (codec, extradata, block_align, bit_rate) =
                        map_mkv_audio_codec(&pt.codec_id, &pt.codec_private, sr, ch, bd);
                    track_kinds.insert(pt.number, TrackKind::Audio);
                    audio_tracks.push(AudioTrackInfo {
                        id: pt.number,
                        codec,
                        sample_rate: sr,
                        channels: ch,
                        bits_per_sample: bd,
                        block_align,
                        bit_rate,
                        extradata,
                        language,
                        name: pt.name,
                    });
                }
                17 => {
                    if let Some(codec) = map_mkv_subtitle_codec(&pt.codec_id) {
                        track_kinds.insert(pt.number, TrackKind::Subtitle);
                        subtitle_tracks.push(SubtitleTrackInfo {
                            id: pt.number,
                            codec,
                            extradata: pt.codec_private,
                            language,
                            name: pt.name,
                            default: pt.flag_default.unwrap_or(true),
                        });
                    }
                }
                _ => {}
            }
        }

        let mut cues: Vec<CueEntry> = raw_cues
            .into_iter()
            .map(|(time_units, track, cluster_file_offset)| CueEntry {
                time_ns: time_units.saturating_mul(timestamp_scale_ns) as i64,
                track,
                cluster_file_offset,
            })
            .collect();
        cues.sort_by_key(|c| c.time_ns);

        let duration = duration_units.map(|d| {
            let ns = (d * timestamp_scale_ns as f64).max(0.0) as u64;
            Duration::from_nanos(ns)
        });

        chapters.sort_by_key(|c| c.start_ns);
        let info = MediaInfo {
            container,
            duration,
            title,
            video_tracks,
            audio_tracks,
            subtitle_tracks,
            chapters,
            cover_art,
        };

        reader.seek(SeekFrom::Start(first_cluster_offset))?;

        Ok(Self {
            reader,
            file_len,
            segment_end,
            first_cluster_offset,
            info,
            timestamp_scale_ns,
            track_kinds,
            track_default_dur_ns,
            header_strip,
            zlib_tracks,
            cues,
            cluster_end: first_cluster_offset,
            cluster_unknown_size: false,
            cluster_timestamp: 0,
            in_cluster: false,
            pending_packets: VecDeque::new(),
        })
    }

    fn enter_next_cluster(&mut self) -> Result<bool> {
        loop {
            let pos = self.reader.stream_position()?;
            if pos >= self.segment_end {
                return Ok(false);
            }
            let Some((id, size, ds)) = read_element_header(&mut self.reader, self.segment_end)?
            else {
                return Ok(false);
            };
            if id == ID_CLUSTER {
                self.cluster_timestamp = 0;
                self.cluster_unknown_size = size.is_none();
                self.cluster_end = size
                    .map(|s| (ds + s).min(self.segment_end))
                    .unwrap_or(self.segment_end);
                self.in_cluster = true;
                return Ok(true);
            }
            let next = size
                .map(|s| (ds + s).min(self.segment_end))
                .unwrap_or(self.segment_end);
            if next <= pos {
                return Ok(false);
            }
            self.reader.seek(SeekFrom::Start(next))?;
        }
    }

    fn read_next_block(&mut self) -> Result<bool> {
        loop {
            if !self.in_cluster {
                if !self.enter_next_cluster()? {
                    return Ok(false);
                }
            }

            let pos = self.reader.stream_position()?;
            if pos >= self.cluster_end {
                self.in_cluster = false;
                continue;
            }

            let Some((id, size, ds)) = read_element_header(&mut self.reader, self.cluster_end)?
            else {
                self.in_cluster = false;
                return Ok(false);
            };

            // Unknown-size Cluster ends when a top-level Segment child (like another Cluster or Cues) appears
            if self.cluster_unknown_size && is_segment_level_id(id) {
                self.reader.seek(SeekFrom::Start(pos))?;
                self.in_cluster = false;
                continue;
            }

            let elem_end = size
                .map(|s| (ds + s).min(self.cluster_end))
                .unwrap_or(self.cluster_end);

            match id {
                ID_CLUSTER_TIMESTAMP => {
                    self.cluster_timestamp = read_uint(&mut self.reader, ds, elem_end)?;
                    self.reader.seek(SeekFrom::Start(elem_end))?;
                }
                ID_SIMPLE_BLOCK => {
                    let raw = read_bytes(&mut self.reader, ds, elem_end)?;
                    self.reader.seek(SeekFrom::Start(elem_end))?;
                    self.decode_block_frames(&raw, true, 0, true);
                    if !self.pending_packets.is_empty() {
                        return Ok(true);
                    }
                }
                ID_BLOCK_GROUP => {
                    let mut block_raw: Option<Vec<u8>> = None;
                    let mut block_dur_units: u64 = 0;
                    let mut has_ref = false;

                    let mut bpos = ds;
                    while bpos < elem_end {
                        self.reader.seek(SeekFrom::Start(bpos))?;
                        let Some((bid, bsize, bds)) =
                            read_element_header(&mut self.reader, elem_end)?
                        else {
                            break;
                        };
                        let bend = bsize.map(|s| (bds + s).min(elem_end)).unwrap_or(elem_end);
                        match bid {
                            ID_BLOCK => {
                                block_raw = Some(read_bytes(&mut self.reader, bds, bend)?);
                            }
                            ID_BLOCK_DURATION => {
                                block_dur_units = read_uint(&mut self.reader, bds, bend)?;
                            }
                            ID_REFERENCE_BLOCK => {
                                has_ref = true;
                            }
                            _ => {}
                        }
                        if bend <= bpos {
                            break;
                        }
                        bpos = bend;
                    }
                    self.reader.seek(SeekFrom::Start(elem_end))?;

                    if let Some(raw) = block_raw {
                        let dur_ns = block_dur_units.saturating_mul(self.timestamp_scale_ns);
                        self.decode_block_frames(&raw, false, dur_ns, !has_ref);
                        if !self.pending_packets.is_empty() {
                            return Ok(true);
                        }
                    }
                }
                _ => {
                    if elem_end <= pos {
                        self.in_cluster = false;
                        continue;
                    }
                    self.reader.seek(SeekFrom::Start(elem_end))?;
                }
            }
        }
    }

    fn decode_block_frames(
        &mut self,
        raw: &[u8],
        is_simple_block: bool,
        duration_ns: u64,
        block_group_is_key: bool,
    ) {
        let Some((track_u64, mut pos)) = read_vint_slice(raw) else {
            return;
        };
        if pos + 3 > raw.len() {
            return;
        }
        let track_id = track_u64 as u32;
        let Some(&kind) = self.track_kinds.get(&track_id) else {
            return;
        };

        let rel_ts = i16::from_be_bytes([raw[pos], raw[pos + 1]]) as i64;
        let flags = raw[pos + 2];
        pos += 3;

        let is_keyframe = if is_simple_block {
            (flags & 0x80) != 0
        } else {
            block_group_is_key
        };
        let lacing = (flags >> 1) & 0x03;

        let ts_units = (self.cluster_timestamp as i64 + rel_ts).max(0);
        let pts_ns = ts_units.saturating_mul(self.timestamp_scale_ns as i64);

        let frames = split_laced_frames(&raw[pos..], lacing);
        let frame_count = frames.len().max(1) as u64;
        let per_frame_dur = if duration_ns > 0 {
            duration_ns / frame_count
        } else {
            self.track_default_dur_ns.get(&track_id).copied().unwrap_or(0)
        };

        for (i, slice) in frames.into_iter().enumerate() {
            let data = if let Some(prefix) = self.header_strip.get(&track_id) {
                let mut v = Vec::with_capacity(prefix.len() + slice.len());
                v.extend_from_slice(prefix);
                v.extend_from_slice(slice);
                v
            } else if self.zlib_tracks.contains(&track_id) {
                miniz_oxide::inflate::decompress_to_vec_zlib(slice)
                    .unwrap_or_else(|_| slice.to_vec())
            } else {
                slice.to_vec()
            };
            self.pending_packets.push_back(Packet {
                track_id,
                kind,
                pts_ns: pts_ns.saturating_add((i as u64 * per_frame_dur) as i64),
                dts_ns: pts_ns.saturating_add((i as u64 * per_frame_dur) as i64),
                duration_ns: per_frame_dur,
                is_keyframe: is_keyframe && i == 0,
                data,
            });
        }
    }

    fn verify_cluster_at(&mut self, file_offset: u64) -> bool {
        if file_offset >= self.segment_end {
            return false;
        }
        if self.reader.seek(SeekFrom::Start(file_offset)).is_err() {
            return false;
        }
        let mut magic = [0u8; 4];
        if self.reader.read_exact(&mut magic).is_err() {
            return false;
        }
        magic == [0x1F, 0x43, 0xB6, 0x75]
    }

    /// Linearly scans Cluster headers (O(1) skip per cluster) to find the last Cluster with `ts <= target_ns`.
    fn scan_cluster_for_timestamp(&mut self, target_ns: i64) -> Result<u64> {
        let mut best_off = self.first_cluster_offset;
        let mut pos = self.first_cluster_offset;
        while pos < self.segment_end {
            self.reader.seek(SeekFrom::Start(pos))?;
            let Some((id, size, ds)) = read_element_header(&mut self.reader, self.segment_end)?
            else {
                break;
            };
            let next = size
                .map(|s| (ds + s).min(self.segment_end))
                .unwrap_or(self.segment_end);

            if id == ID_CLUSTER {
                // Peek first child elements inside cluster to grab Timestamp (0xE7)
                let mut cpos = ds;
                let mut cluster_ts: Option<u64> = None;
                for _ in 0..8 {
                    if cpos >= next {
                        break;
                    }
                    self.reader.seek(SeekFrom::Start(cpos))?;
                    let Some((cid, csize, cds)) = read_element_header(&mut self.reader, next)?
                    else {
                        break;
                    };
                    let cend = csize.map(|s| (cds + s).min(next)).unwrap_or(next);
                    if cid == ID_CLUSTER_TIMESTAMP {
                        cluster_ts = Some(read_uint(&mut self.reader, cds, cend)?);
                        break;
                    }
                    if cid == ID_SIMPLE_BLOCK || cid == ID_BLOCK_GROUP {
                        break;
                    }
                    if cend <= cpos {
                        break;
                    }
                    cpos = cend;
                }
                if let Some(ts) = cluster_ts {
                    let ts_ns = ts.saturating_mul(self.timestamp_scale_ns) as i64;
                    if ts_ns <= target_ns {
                        best_off = pos;
                    } else {
                        break;
                    }
                }
            }
            if size.is_none() || next <= pos {
                break;
            }
            pos = next;
        }
        Ok(best_off)
    }
}

impl<R: Read + Seek + Send> Demuxer for MkvDemuxer<R> {
    fn info(&self) -> &MediaInfo {
        &self.info
    }

    fn next_packet(&mut self) -> Result<Option<Packet>> {
        if let Some(pkt) = self.pending_packets.pop_front() {
            return Ok(Some(pkt));
        }
        if self.read_next_block()? {
            return Ok(self.pending_packets.pop_front());
        }
        Ok(None)
    }

    fn seek(&mut self, timestamp_ns: i64) -> Result<()> {
        let target = timestamp_ns.max(0);
        self.pending_packets.clear();
        self.in_cluster = false;

        if target == 0 {
            self.reader.seek(SeekFrom::Start(self.first_cluster_offset))?;
            return Ok(());
        }

        // Prefer cues for the primary video track, falling back to any cue entry
        let primary_vid = self.info.video_tracks.first().map(|v| v.id);
        let mut chosen_cluster_off: Option<u64> = None;

        if !self.cues.is_empty() {
            if let Some(vid) = primary_vid {
                for cue in &self.cues {
                    if cue.track == vid && cue.time_ns <= target {
                        chosen_cluster_off = Some(cue.cluster_file_offset);
                    }
                }
            }
            if chosen_cluster_off.is_none() {
                for cue in &self.cues {
                    if cue.time_ns <= target {
                        chosen_cluster_off = Some(cue.cluster_file_offset);
                    }
                }
            }
        }

        // Verify the cue points to a real Cluster header (`0x1F43B675`); otherwise fall back to fast Cluster scan
        let cluster_offset = match chosen_cluster_off {
            Some(off) if self.verify_cluster_at(off) => off,
            _ => self.scan_cluster_for_timestamp(target)?,
        };

        self.reader
            .seek(SeekFrom::Start(cluster_offset.min(self.file_len)))?;
        Ok(())
    }
}

// ============================================================================
// EBML Primitive Readers
// ============================================================================

fn is_segment_level_id(id: u32) -> bool {
    matches!(
        id,
        ID_SEEK_HEAD | ID_INFO | ID_TRACKS | ID_CUES | ID_CLUSTER | 0x1043A770 | 0x1254C367 | 0x1941A469
    )
}

/// Reads an EBML Element ID (1..4 bytes, keeping marker bit) + VINT Data Size (1..8 bytes, stripping marker bit).
/// Returns `Ok(Some((id, Option<size>, data_start_offset)))`. `size == None` means EBML unknown/indefinite size.
fn read_element_header<R: Read + Seek>(
    r: &mut R,
    limit: u64,
) -> Result<Option<(u32, Option<u64>, u64)>> {
    let pos = r.stream_position()?;
    if pos >= limit {
        return Ok(None);
    }

    let mut first = [0u8; 1];
    if r.read_exact(&mut first).is_err() {
        return Ok(None);
    }
    let b0 = first[0];
    if b0 == 0 {
        return Ok(None);
    }
    let id_len = b0.leading_zeros() as usize + 1;
    if id_len > 4 || pos + id_len as u64 > limit {
        return Ok(None);
    }
    let mut id = b0 as u32;
    for _ in 1..id_len {
        let mut b = [0u8; 1];
        if r.read_exact(&mut b).is_err() {
            return Ok(None);
        }
        id = (id << 8) | b[0] as u32;
    }

    let size_pos = r.stream_position()?;
    if size_pos >= limit {
        return Ok(None);
    }
    let mut sb0 = [0u8; 1];
    if r.read_exact(&mut sb0).is_err() {
        return Ok(None);
    }
    let s0 = sb0[0];
    if s0 == 0 {
        return Ok(None);
    }
    let size_len = s0.leading_zeros() as usize + 1;
    if size_len > 8 || size_pos + size_len as u64 > limit {
        return Ok(None);
    }
    let mask = if size_len == 8 {
        0u8
    } else {
        (1u8 << (8 - size_len)) - 1
    };
    let mut val = (s0 & mask) as u64;
    for _ in 1..size_len {
        let mut b = [0u8; 1];
        if r.read_exact(&mut b).is_err() {
            return Ok(None);
        }
        val = (val << 8) | b[0] as u64;
    }

    // All data bits == 1 signifies EBML unknown/indefinite size
    let unknown_sentinel = (1u64 << (7 * size_len)) - 1;
    let size = if val == unknown_sentinel {
        None
    } else {
        Some(val)
    };
    let data_start = r.stream_position()?;
    Ok(Some((id, size, data_start)))
}

fn read_vint_slice(buf: &[u8]) -> Option<(u64, usize)> {
    let b0 = *buf.first()?;
    if b0 == 0 {
        return None;
    }
    let len = b0.leading_zeros() as usize + 1;
    if len > 8 || len > buf.len() {
        return None;
    }
    let mask = if len == 8 { 0u8 } else { (1u8 << (8 - len)) - 1 };
    let mut val = (b0 & mask) as u64;
    for &b in &buf[1..len] {
        val = (val << 8) | b as u64;
    }
    Some((val, len))
}

fn read_svint_slice(buf: &[u8]) -> Option<(i64, usize)> {
    let (uval, len) = read_vint_slice(buf)?;
    let bias = (1i64 << (7 * len - 1)) - 1;
    Some((uval as i64 - bias, len))
}

fn split_laced_frames(payload: &[u8], lacing: u8) -> Vec<&[u8]> {
    match lacing {
        0 => vec![payload],
        1 => {
            // Xiph lacing
            if payload.is_empty() {
                return Vec::new();
            }
            let num_frames = payload[0] as usize + 1;
            let mut pos = 1usize;
            let mut sizes = Vec::with_capacity(num_frames);
            for _ in 0..num_frames.saturating_sub(1) {
                let mut sz = 0usize;
                while pos < payload.len() {
                    let b = payload[pos];
                    pos += 1;
                    sz += b as usize;
                    if b != 255 {
                        break;
                    }
                }
                sizes.push(sz);
            }
            let mut out = Vec::with_capacity(num_frames);
            for sz in sizes {
                if pos + sz > payload.len() {
                    break;
                }
                out.push(&payload[pos..pos + sz]);
                pos += sz;
            }
            if pos <= payload.len() {
                out.push(&payload[pos..]);
            }
            out
        }
        2 => {
            // Fixed-size lacing
            if payload.is_empty() {
                return Vec::new();
            }
            let num_frames = payload[0] as usize + 1;
            let data = &payload[1..];
            let frame_sz = data.len() / num_frames.max(1);
            if frame_sz == 0 {
                return Vec::new();
            }
            let mut out = Vec::with_capacity(num_frames);
            for i in 0..num_frames {
                let s = i * frame_sz;
                let e = (s + frame_sz).min(data.len());
                if s < e {
                    out.push(&data[s..e]);
                }
            }
            out
        }
        3 => {
            // EBML lacing
            if payload.is_empty() {
                return Vec::new();
            }
            let num_frames = payload[0] as usize + 1;
            let mut pos = 1usize;
            let mut sizes = Vec::with_capacity(num_frames);
            if num_frames > 1 {
                let Some((first_sz, n)) = read_vint_slice(&payload[pos..]) else {
                    return Vec::new();
                };
                pos += n;
                let mut cur_sz = first_sz as i64;
                sizes.push(cur_sz.max(0) as usize);
                for _ in 1..num_frames - 1 {
                    let Some((delta, n)) = read_svint_slice(&payload[pos..]) else {
                        return Vec::new();
                    };
                    pos += n;
                    cur_sz += delta;
                    sizes.push(cur_sz.max(0) as usize);
                }
            }
            let mut out = Vec::with_capacity(num_frames);
            for sz in sizes {
                if pos + sz > payload.len() {
                    break;
                }
                out.push(&payload[pos..pos + sz]);
                pos += sz;
            }
            if pos <= payload.len() {
                out.push(&payload[pos..]);
            }
            out
        }
        _ => vec![payload],
    }
}

fn read_bytes<R: Read + Seek>(r: &mut R, start: u64, end: u64) -> Result<Vec<u8>> {
    let len = end.saturating_sub(start) as usize;
    r.seek(SeekFrom::Start(start))?;
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf)?;
    Ok(buf)
}

fn read_uint<R: Read + Seek>(r: &mut R, start: u64, end: u64) -> Result<u64> {
    let len = end.saturating_sub(start) as usize;
    if len == 0 || len > 8 {
        return Ok(0);
    }
    let bytes = read_bytes(r, start, end)?;
    let mut val = 0u64;
    for b in bytes {
        val = (val << 8) | b as u64;
    }
    Ok(val)
}

fn read_float<R: Read + Seek>(r: &mut R, start: u64, end: u64) -> Result<f64> {
    let len = end.saturating_sub(start) as usize;
    match len {
        4 => {
            let b = read_bytes(r, start, end)?;
            Ok(f32::from_be_bytes([b[0], b[1], b[2], b[3]]) as f64)
        }
        8 => {
            let b = read_bytes(r, start, end)?;
            Ok(f64::from_be_bytes([
                b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
            ]))
        }
        _ => Ok(0.0),
    }
}

fn read_string<R: Read + Seek>(r: &mut R, start: u64, end: u64) -> Result<String> {
    let bytes = read_bytes(r, start, end)?;
    let trimmed = bytes.split(|&b| b == 0).next().unwrap_or(&bytes);
    Ok(String::from_utf8_lossy(trimmed).to_string())
}

// ============================================================================
// Metadata Section Parsers (SeekHead, Info, Tracks, Cues)
// ============================================================================

fn parse_seek_head<R: Read + Seek>(
    r: &mut R,
    start: u64,
    end: u64,
    segment_data_start: u64,
    out: &mut Vec<(u32, u64)>,
) -> Result<()> {
    let mut pos = start;
    while pos < end {
        r.seek(SeekFrom::Start(pos))?;
        let Some((id, size, ds)) = read_element_header(r, end)? else {
            break;
        };
        let eend = size.map(|s| (ds + s).min(end)).unwrap_or(end);
        if id == ID_SEEK {
            let mut seek_id: Option<u32> = None;
            let mut seek_pos: Option<u64> = None;
            let mut cpos = ds;
            while cpos < eend {
                r.seek(SeekFrom::Start(cpos))?;
                let Some((cid, csize, cds)) = read_element_header(r, eend)? else {
                    break;
                };
                let cend = csize.map(|s| (cds + s).min(eend)).unwrap_or(eend);
                match cid {
                    ID_SEEK_ID => {
                        seek_id = Some(read_uint(r, cds, cend)? as u32);
                    }
                    ID_SEEK_POS => {
                        seek_pos = Some(read_uint(r, cds, cend)?);
                    }
                    _ => {}
                }
                if cend <= cpos {
                    break;
                }
                cpos = cend;
            }
            if let (Some(sid), Some(spos)) = (seek_id, seek_pos) {
                if let Some(abs) = segment_data_start.checked_add(spos) {
                    out.push((sid, abs));
                }
            }
        }
        if eend <= pos {
            break;
        }
        pos = eend;
    }
    Ok(())
}

fn parse_info<R: Read + Seek>(
    r: &mut R,
    start: u64,
    end: u64,
    timestamp_scale_ns: &mut u64,
    duration: &mut Option<f64>,
    title: &mut Option<String>,
) -> Result<()> {
    let mut pos = start;
    while pos < end {
        r.seek(SeekFrom::Start(pos))?;
        let Some((id, size, ds)) = read_element_header(r, end)? else {
            break;
        };
        let eend = size.map(|s| (ds + s).min(end)).unwrap_or(end);
        match id {
            ID_TIMESTAMP_SCALE => {
                let ts = read_uint(r, ds, eend)?;
                if ts > 0 {
                    *timestamp_scale_ns = ts;
                }
            }
            ID_DURATION => {
                let d = read_float(r, ds, eend)?;
                if d > 0.0 {
                    *duration = Some(d);
                }
            }
            ID_TITLE => {
                let t = read_string(r, ds, eend)?;
                if !t.is_empty() {
                    *title = Some(t);
                }
            }
            _ => {}
        }
        if eend <= pos {
            break;
        }
        pos = eend;
    }
    Ok(())
}

fn parse_tracks<R: Read + Seek>(
    r: &mut R,
    start: u64,
    end: u64,
    out: &mut Vec<ParsedTrack>,
) -> Result<()> {
    let mut pos = start;
    while pos < end {
        r.seek(SeekFrom::Start(pos))?;
        let Some((id, size, ds)) = read_element_header(r, end)? else {
            break;
        };
        let eend = size.map(|s| (ds + s).min(end)).unwrap_or(end);
        if id == ID_TRACK_ENTRY {
            let mut pt = ParsedTrack::default();
            parse_track_entry(r, ds, eend, &mut pt)?;
            if pt.number != 0 {
                out.push(pt);
            }
        }
        if eend <= pos {
            break;
        }
        pos = eend;
    }
    Ok(())
}

fn parse_track_entry<R: Read + Seek>(
    r: &mut R,
    start: u64,
    end: u64,
    pt: &mut ParsedTrack,
) -> Result<()> {
    let mut pos = start;
    while pos < end {
        r.seek(SeekFrom::Start(pos))?;
        let Some((id, size, ds)) = read_element_header(r, end)? else {
            break;
        };
        let eend = size.map(|s| (ds + s).min(end)).unwrap_or(end);
        match id {
            ID_TRACK_NUMBER => pt.number = read_uint(r, ds, eend)? as u32,
            ID_TRACK_TYPE => pt.track_type = read_uint(r, ds, eend)? as u8,
            ID_FLAG_DEFAULT => pt.flag_default = Some(read_uint(r, ds, eend)? != 0),
            ID_DEFAULT_DURATION => pt.default_duration = Some(read_uint(r, ds, eend)?),
            ID_TRACK_NAME => {
                let s = read_string(r, ds, eend)?;
                if !s.is_empty() {
                    pt.name = Some(s);
                }
            }
            ID_LANGUAGE => {
                let s = read_string(r, ds, eend)?;
                if !s.is_empty() {
                    pt.language = Some(s);
                }
            }
            ID_LANGUAGE_BCP47 => {
                let s = read_string(r, ds, eend)?;
                if !s.is_empty() {
                    pt.language_bcp47 = Some(s);
                }
            }
            ID_CODEC_ID => pt.codec_id = read_string(r, ds, eend)?,
            ID_CODEC_PRIVATE => pt.codec_private = read_bytes(r, ds, eend)?,
            ID_VIDEO => parse_video_elem(r, ds, eend, pt)?,
            ID_AUDIO => parse_audio_elem(r, ds, eend, pt)?,
            ID_CONTENT_ENCODINGS => parse_content_encodings(r, ds, eend, pt)?,
            _ => {}
        }
        if eend <= pos {
            break;
        }
        pos = eend;
    }
    Ok(())
}

fn parse_video_elem<R: Read + Seek>(
    r: &mut R,
    start: u64,
    end: u64,
    pt: &mut ParsedTrack,
) -> Result<()> {
    let mut pos = start;
    while pos < end {
        r.seek(SeekFrom::Start(pos))?;
        let Some((id, size, ds)) = read_element_header(r, end)? else {
            break;
        };
        let eend = size.map(|s| (ds + s).min(end)).unwrap_or(end);
        match id {
            ID_FLAG_INTERLACED => pt.interlaced = read_uint(r, ds, eend)? == 1,
            ID_PIXEL_WIDTH => pt.pixel_width = read_uint(r, ds, eend)? as u32,
            ID_PIXEL_HEIGHT => pt.pixel_height = read_uint(r, ds, eend)? as u32,
            ID_COLOUR => parse_colour_elem(r, ds, eend, pt)?,
            _ => {}
        }
        if eend <= pos {
            break;
        }
        pos = eend;
    }
    Ok(())
}

fn parse_audio_elem<R: Read + Seek>(
    r: &mut R,
    start: u64,
    end: u64,
    pt: &mut ParsedTrack,
) -> Result<()> {
    let mut pos = start;
    while pos < end {
        r.seek(SeekFrom::Start(pos))?;
        let Some((id, size, ds)) = read_element_header(r, end)? else {
            break;
        };
        let eend = size.map(|s| (ds + s).min(end)).unwrap_or(end);
        match id {
            ID_SAMPLING_FREQ => pt.sampling_freq = read_float(r, ds, eend)?,
            ID_OUT_SAMPLING_FREQ => pt.out_sampling_freq = Some(read_float(r, ds, eend)?),
            ID_CHANNELS => pt.channels = read_uint(r, ds, eend)? as u16,
            ID_BIT_DEPTH => pt.bit_depth = read_uint(r, ds, eend)? as u16,
            _ => {}
        }
        if eend <= pos {
            break;
        }
        pos = eend;
    }
    Ok(())
}

fn parse_content_encodings<R: Read + Seek>(
    r: &mut R,
    start: u64,
    end: u64,
    pt: &mut ParsedTrack,
) -> Result<()> {
    let mut pos = start;
    while pos < end {
        r.seek(SeekFrom::Start(pos))?;
        let Some((id, size, ds)) = read_element_header(r, end)? else {
            break;
        };
        let eend = size.map(|s| (ds + s).min(end)).unwrap_or(end);
        if id == ID_CONTENT_ENCODING {
            let mut cpos = ds;
            while cpos < eend {
                r.seek(SeekFrom::Start(cpos))?;
                let Some((cid, csize, cds)) = read_element_header(r, eend)? else {
                    break;
                };
                let cend = csize.map(|s| (cds + s).min(eend)).unwrap_or(eend);
                if cid == ID_CONTENT_COMPRESSION {
                    let mut algo = 0u64;
                    let mut settings: Option<Vec<u8>> = None;
                    let mut kpos = cds;
                    while kpos < cend {
                        r.seek(SeekFrom::Start(kpos))?;
                        let Some((kid, ksize, kds)) = read_element_header(r, cend)? else {
                            break;
                        };
                        let kend = ksize.map(|s| (kds + s).min(cend)).unwrap_or(cend);
                        match kid {
                            ID_CONTENT_COMP_ALGO => algo = read_uint(r, kds, kend)?,
                            ID_CONTENT_COMP_SETTINGS => settings = Some(read_bytes(r, kds, kend)?),
                            _ => {}
                        }
                        if kend <= kpos {
                            break;
                        }
                        kpos = kend;
                    }
                    if algo == 3 {
                        pt.header_strip = settings;
                    } else if algo == 0 {
                        pt.zlib_compressed = true;
                    }
                }
                if cend <= cpos {
                    break;
                }
                cpos = cend;
            }
        }
        if eend <= pos {
            break;
        }
        pos = eend;
    }
    Ok(())
}

fn parse_cues<R: Read + Seek>(
    r: &mut R,
    start: u64,
    end: u64,
    segment_data_start: u64,
    out: &mut Vec<(u64, u32, u64)>,
) -> Result<()> {
    let mut pos = start;
    while pos < end {
        r.seek(SeekFrom::Start(pos))?;
        let Some((id, size, ds)) = read_element_header(r, end)? else {
            break;
        };
        let eend = size.map(|s| (ds + s).min(end)).unwrap_or(end);
        if id == ID_CUE_POINT {
            let mut cue_time: Option<u64> = None;
            let mut track_positions: Vec<(u32, u64)> = Vec::new();
            let mut cpos = ds;
            while cpos < eend {
                r.seek(SeekFrom::Start(cpos))?;
                let Some((cid, csize, cds)) = read_element_header(r, eend)? else {
                    break;
                };
                let cend = csize.map(|s| (cds + s).min(eend)).unwrap_or(eend);
                match cid {
                    ID_CUE_TIME => cue_time = Some(read_uint(r, cds, cend)?),
                    ID_CUE_TRACK_POSITIONS => {
                        let mut track = 0u32;
                        let mut cluster_pos: Option<u64> = None;
                        let mut tpos = cds;
                        while tpos < cend {
                            r.seek(SeekFrom::Start(tpos))?;
                            let Some((tid, tsize, tds)) = read_element_header(r, cend)? else {
                                break;
                            };
                            let tend = tsize.map(|s| (tds + s).min(cend)).unwrap_or(cend);
                            match tid {
                                ID_CUE_TRACK => track = read_uint(r, tds, tend)? as u32,
                                ID_CUE_CLUSTER_POSITION => {
                                    cluster_pos = Some(read_uint(r, tds, tend)?);
                                }
                                _ => {}
                            }
                            if tend <= tpos {
                                break;
                            }
                            tpos = tend;
                        }
                        if let Some(cp) = cluster_pos {
                            if let Some(abs) = segment_data_start.checked_add(cp) {
                                track_positions.push((track, abs));
                            }
                        }
                    }
                    _ => {}
                }
                if cend <= cpos {
                    break;
                }
                cpos = cend;
            }
            if let Some(t) = cue_time {
                for (tr, abs_off) in track_positions {
                    out.push((t, tr, abs_off));
                }
            }
        }
        if eend <= pos {
            break;
        }
        pos = eend;
    }
    Ok(())
}

// ============================================================================
// Codec Mapping
// ============================================================================

fn map_mkv_video_codec(codec_id: &str, private: &[u8]) -> (VideoCodec, Vec<u8>) {
    match codec_id {
        "V_MPEG4/ISO/AVC" => (VideoCodec::H264, private.to_vec()),
        "V_MPEGH/ISO/HEVC" => (VideoCodec::Hevc, private.to_vec()),
        "V_VP8" => (VideoCodec::Vp8, private.to_vec()),
        "V_VP9" => (VideoCodec::Vp9, private.to_vec()),
        "V_AV1" => (VideoCodec::Av1, private.to_vec()),
        "V_MPEG2" | "V_MPEG1" => (VideoCodec::Mpeg2, private.to_vec()),
        "V_MJPEG" => (VideoCodec::Mjpeg, private.to_vec()),
        "V_MS/VFW/FOURCC" => {
            if private.len() >= 20 {
                let fourcc = &private[16..20];
                let extra = if private.len() > 40 {
                    private[40..].to_vec()
                } else {
                    Vec::new()
                };
                let codec = match fourcc {
                    b"WMV2" | b"wmv2" => VideoCodec::Wmv2,
                    b"WMV3" | b"wmv3" => VideoCodec::Wmv3,
                    b"WVC1" | b"wvc1" => VideoCodec::Vc1,
                    b"H264" | b"h264" | b"AVC1" | b"avc1" => VideoCodec::H264,
                    b"HEVC" | b"hevc" | b"H265" | b"h265" => VideoCodec::Hevc,
                    b"VP80" => VideoCodec::Vp8,
                    b"VP90" => VideoCodec::Vp9,
                    b"MPG2" | b"mpg2" | b"MPEG" | b"mpeg" => VideoCodec::Mpeg2,
                    b"MJPG" | b"mjpg" | b"JPEG" | b"jpeg" => VideoCodec::Mjpeg,
                    other => VideoCodec::Unknown(String::from_utf8_lossy(other).to_string()),
                };
                (codec, extra)
            } else {
                (VideoCodec::Unknown(codec_id.to_string()), private.to_vec())
            }
        }
        other => (VideoCodec::Unknown(other.to_string()), private.to_vec()),
    }
}

fn map_mkv_audio_codec(
    codec_id: &str,
    private: &[u8],
    sample_rate: u32,
    channels: u16,
    bits: u16,
) -> (AudioCodec, Vec<u8>, u32, u32) {
    if codec_id == "A_AAC" || codec_id.starts_with("A_AAC/") {
        let extra = if !private.is_empty() {
            private.to_vec()
        } else {
            synthesize_aac_asc(sample_rate, channels)
        };
        return (AudioCodec::Aac, extra, 0, 0);
    }
    match codec_id {
        "A_AC3" => (AudioCodec::Ac3, private.to_vec(), 0, 0),
        "A_EAC3" => (AudioCodec::Eac3, private.to_vec(), 0, 0),
        "A_DTS" | "A_DTS/EXPRESS" | "A_DTS/LOSSLESS" => (AudioCodec::Dts, private.to_vec(), 0, 0),
        "A_OPUS" => (AudioCodec::Opus, private.to_vec(), 0, 0),
        "A_VORBIS" => (AudioCodec::Vorbis, private.to_vec(), 0, 0),
        "A_MPEG/L3" => (AudioCodec::Mp3, private.to_vec(), 0, 0),
        "A_MPEG/L2" => (AudioCodec::Mp2, private.to_vec(), 0, 0),
        "A_MPEG/L1" => (AudioCodec::Mp1, private.to_vec(), 0, 0),
        "A_FLAC" => {
            let extra = if private.starts_with(b"fLaC") && private.len() >= 42 {
                private[8..42].to_vec()
            } else {
                private.to_vec()
            };
            (AudioCodec::Flac, extra, 0, 0)
        }
        "A_ALAC" => (AudioCodec::Alac, private.to_vec(), 0, 0),
        "A_PCM/INT/LIT" => (
            if bits == 8 {
                AudioCodec::PcmUnsigned8
            } else {
                AudioCodec::PcmSignedLe { bits }
            },
            Vec::new(),
            0,
            0,
        ),
        "A_PCM/INT/BIG" => (AudioCodec::PcmSignedBe { bits }, Vec::new(), 0, 0),
        "A_PCM/FLOAT/IEEE" => (AudioCodec::PcmFloatLe { bits }, Vec::new(), 0, 0),
        "A_MS/ACM" if private.len() >= 18 => {
            let tag = u16::from_le_bytes([private[0], private[1]]);
            let avg_bytes = u32::from_le_bytes([private[8], private[9], private[10], private[11]]);
            let block_align = u16::from_le_bytes([private[12], private[13]]) as u32;
            let cb_size = u16::from_le_bytes([private[16], private[17]]) as usize;
            let extra = private[18..(18 + cb_size).min(private.len())].to_vec();
            let codec = match tag {
                0x0160 => AudioCodec::WmaV1,
                0x0161 => AudioCodec::WmaV2,
                0x0162 => AudioCodec::WmaPro,
                0x2000 => AudioCodec::Ac3,
                0x0055 => AudioCodec::Mp3,
                0x0001 => {
                    if bits == 8 {
                        AudioCodec::PcmUnsigned8
                    } else {
                        AudioCodec::PcmSignedLe { bits }
                    }
                }
                0x0002 => AudioCodec::AdpcmMs,
                0x0011 => AudioCodec::AdpcmIma,
                _ => AudioCodec::Unknown(format!("ACM 0x{tag:04x}")),
            };
            (codec, extra, block_align, avg_bytes * 8)
        }
        other => (AudioCodec::Unknown(other.to_string()), private.to_vec(), 0, 0),
    }
}

fn parse_colour_elem<R: Read + Seek>(
    r: &mut R,
    start: u64,
    end: u64,
    pt: &mut ParsedTrack,
) -> Result<()> {
    let mut matrix = 2u16;
    let mut transfer = 2u16;
    let mut primaries = 2u16;
    let mut full_range = false;
    let mut max_cll = 0u16;

    let mut pos = start;
    while pos < end {
        r.seek(SeekFrom::Start(pos))?;
        let Some((id, size, ds)) = read_element_header(r, end)? else {
            break;
        };
        let eend = size.map(|s| (ds + s).min(end)).unwrap_or(end);
        match id {
            ID_MATRIX_COEFFS => matrix = read_uint(r, ds, eend)? as u16,
            ID_COLOUR_RANGE => full_range = read_uint(r, ds, eend)? == 2,
            ID_TRANSFER_CHARS => transfer = read_uint(r, ds, eend)? as u16,
            ID_PRIMARIES => primaries = read_uint(r, ds, eend)? as u16,
            ID_MAX_CLL => max_cll = read_uint(r, ds, eend)?.min(10000) as u16,
            _ => {}
        }
        if eend <= pos {
            break;
        }
        pos = eend;
    }
    let mut c = ColorInfo::from_cicp(primaries, transfer, matrix, full_range);
    c.max_cll = max_cll;
    pt.color = c;
    Ok(())
}

fn parse_chapters<R: Read + Seek>(
    r: &mut R,
    start: u64,
    end: u64,
    out: &mut Vec<ChapterInfo>,
) -> Result<()> {
    let mut pos = start;
    while pos < end {
        r.seek(SeekFrom::Start(pos))?;
        let Some((id, size, ds)) = read_element_header(r, end)? else {
            break;
        };
        let eend = size.map(|s| (ds + s).min(end)).unwrap_or(end);
        if id == ID_EDITION_ENTRY {
            // Only parse the first edition so duplicate editions don't double chapters
            if out.is_empty() {
                parse_edition_entry(r, ds, eend, out)?;
            }
        }
        if eend <= pos {
            break;
        }
        pos = eend;
    }
    Ok(())
}

fn parse_edition_entry<R: Read + Seek>(
    r: &mut R,
    start: u64,
    end: u64,
    out: &mut Vec<ChapterInfo>,
) -> Result<()> {
    let mut pos = start;
    while pos < end {
        r.seek(SeekFrom::Start(pos))?;
        let Some((id, size, ds)) = read_element_header(r, end)? else {
            break;
        };
        let eend = size.map(|s| (ds + s).min(end)).unwrap_or(end);
        if id == ID_CHAPTER_ATOM {
            parse_chapter_atom(r, ds, eend, out)?;
        }
        if eend <= pos {
            break;
        }
        pos = eend;
    }
    Ok(())
}

fn parse_chapter_atom<R: Read + Seek>(
    r: &mut R,
    start: u64,
    end: u64,
    out: &mut Vec<ChapterInfo>,
) -> Result<()> {
    let mut start_ns: Option<i64> = None;
    let mut end_ns: Option<i64> = None;
    let mut title: Option<String> = None;

    let mut pos = start;
    while pos < end {
        r.seek(SeekFrom::Start(pos))?;
        let Some((id, size, ds)) = read_element_header(r, end)? else {
            break;
        };
        let eend = size.map(|s| (ds + s).min(end)).unwrap_or(end);
        match id {
            ID_CHAPTER_TIME_START => start_ns = Some(read_uint(r, ds, eend)? as i64),
            ID_CHAPTER_TIME_END => end_ns = Some(read_uint(r, ds, eend)? as i64),
            ID_CHAPTER_DISPLAY => {
                let mut dpos = ds;
                while dpos < eend {
                    r.seek(SeekFrom::Start(dpos))?;
                    let Some((did, dsize, dds)) = read_element_header(r, eend)? else {
                        break;
                    };
                    let dend = dsize.map(|s| (dds + s).min(eend)).unwrap_or(eend);
                    if did == ID_CHAP_STRING && title.is_none() {
                        let s = read_string(r, dds, dend)?;
                        if !s.is_empty() {
                            title = Some(s);
                        }
                    }
                    if dend <= dpos {
                        break;
                    }
                    dpos = dend;
                }
            }
            _ => {}
        }
        if eend <= pos {
            break;
        }
        pos = eend;
    }
    if let Some(s) = start_ns {
        let idx = out.len() + 1;
        out.push(ChapterInfo {
            start_ns: s,
            end_ns,
            title: title.unwrap_or_else(|| format!("Chapter {idx}")),
        });
    }
    Ok(())
}

fn parse_attachments<R: Read + Seek>(
    r: &mut R,
    start: u64,
    end: u64,
    cover_art: &mut Option<Vec<u8>>,
) -> Result<()> {
    let mut pos = start;
    while pos < end && cover_art.is_none() {
        r.seek(SeekFrom::Start(pos))?;
        let Some((id, size, ds)) = read_element_header(r, end)? else {
            break;
        };
        let eend = size.map(|s| (ds + s).min(end)).unwrap_or(end);
        if id == ID_ATTACHED_FILE {
            let mut mime = String::new();
            let mut data_span: Option<(u64, u64)> = None;
            let mut apos = ds;
            while apos < eend {
                r.seek(SeekFrom::Start(apos))?;
                let Some((aid, asize, ads)) = read_element_header(r, eend)? else {
                    break;
                };
                let aend = asize.map(|s| (ads + s).min(eend)).unwrap_or(eend);
                match aid {
                    ID_FILE_MIME_TYPE => mime = read_string(r, ads, aend)?,
                    ID_FILE_DATA => data_span = Some((ads, aend)),
                    _ => {}
                }
                if aend <= apos {
                    break;
                }
                apos = aend;
            }
            let lower = mime.to_ascii_lowercase();
            if (lower == "image/jpeg" || lower == "image/jpg" || lower == "image/png")
                && data_span.is_some()
            {
                let (d_start, d_end) = data_span.unwrap();
                let len = (d_end - d_start) as usize;
                if len > 16 && len <= 16 * 1024 * 1024 {
                    if let Ok(bytes) = super::read_exact_at(r, d_start, len) {
                        *cover_art = Some(bytes);
                    }
                }
            }
        }
        if eend <= pos {
            break;
        }
        pos = eend;
    }
    Ok(())
}

fn map_mkv_subtitle_codec(codec_id: &str) -> Option<SubtitleCodec> {
    match codec_id {
        "S_TEXT/UTF8" => Some(SubtitleCodec::SubRip),
        "S_TEXT/ASS" | "S_TEXT/SSA" => Some(SubtitleCodec::Ass),
        "S_TEXT/WEBVTT" => Some(SubtitleCodec::WebVtt),
        "S_HDMV/PGS" => Some(SubtitleCodec::Pgs),
        "S_VOBSUB" | "S_VOBSUB/ZLIB" => Some(SubtitleCodec::VobSub),
        _ => None,
    }
}

fn synthesize_aac_asc(sample_rate: u32, channels: u16) -> Vec<u8> {
    let freq_idx: u8 = match sample_rate {
        96000 => 0,
        88200 => 1,
        64000 => 2,
        48000 => 3,
        44100 => 4,
        32000 => 5,
        24000 => 6,
        22050 => 7,
        16000 => 8,
        12000 => 9,
        11025 => 10,
        8000 => 11,
        7350 => 12,
        _ => 3,
    };
    let obj_type: u8 = 2; // AAC-LC
    let ch = (channels as u8).min(7);
    let b0 = (obj_type << 3) | (freq_idx >> 1);
    let b1 = ((freq_idx & 1) << 7) | (ch << 3);
    vec![b0, b1]
}
