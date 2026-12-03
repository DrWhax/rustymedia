use super::{
    AudioCodec, AudioTrackInfo, ChapterInfo, ColorInfo, ContainerFormat, Demuxer, MediaInfo,
    Packet, SubtitleCodec, SubtitleTrackInfo, TrackKind, VideoCodec, VideoTrackInfo, read_exact_at,
};
use anyhow::{Context, Result, bail};
use std::collections::{HashMap, HashSet};
use std::io::{Read, Seek, SeekFrom};
use std::time::Duration;

#[derive(Debug, Clone)]
struct Mp4Sample {
    track_id: u32,
    kind: TrackKind,
    offset: u64,
    size: u32,
    dts_ns: i64,
    pts_ns: i64,
    duration_ns: u64,
    is_keyframe: bool,
}

#[derive(Debug, Default)]
struct TrackBuild {
    id: u32,
    kind: Option<TrackKind>,
    timescale: u32,
    duration_units: u64,
    tkhd_width: u32,
    tkhd_height: u32,
    language: Option<String>,
    name: Option<String>,
    // Sample description
    video_codec: Option<VideoCodec>,
    audio_codec: Option<AudioCodec>,
    subtitle_codec: Option<SubtitleCodec>,
    width: u32,
    height: u32,
    color: ColorInfo,
    rotation_deg: u16,
    sample_rate: u32,
    channels: u16,
    bits_per_sample: u16,
    extradata: Vec<u8>,
    // Edit list
    elst_media_time: i64,
    elst_delay_movie_units: i64,
    // Sample table boxes
    stts: Vec<(u32, u32)>,
    ctts: Vec<(u32, i64)>,
    stsc: Vec<(u32, u32, u32)>,
    stsz_default: u32,
    stsz_count: u32,
    stsz_entries: Vec<u32>,
    chunk_offsets: Vec<u64>,
    stss: Option<HashSet<u32>>,
}

#[derive(Debug, Clone, Default)]
struct TrexDefaults {
    default_sample_duration: u32,
    default_sample_size: u32,
    default_sample_flags: u32,
}

pub struct Mp4Demuxer<R: Read + Seek + Send> {
    reader: R,
    info: MediaInfo,
    samples: Vec<Mp4Sample>,
    cursor: usize,
}

impl<R: Read + Seek + Send> Mp4Demuxer<R> {
    pub fn open(mut reader: R) -> Result<Self> {
        let file_len = reader.seek(SeekFrom::End(0))?;
        reader.seek(SeekFrom::Start(0))?;

        let mut movie_timescale: u32 = 1000;
        let mut movie_duration_units: u64 = 0;
        let mut title: Option<String> = None;
        let mut cover_art: Option<Vec<u8>> = None;
        let mut chapters: Vec<ChapterInfo> = Vec::new();
        let mut tracks: Vec<TrackBuild> = Vec::new();
        let mut trex_map: HashMap<u32, TrexDefaults> = HashMap::new();
        let mut moof_positions: Vec<(u64, u64)> = Vec::new();

        let mut pos = 0u64;
        while pos + 8 <= file_len {
            let Some((box_type, box_start, data_start, box_end)) =
                read_box_header(&mut reader, pos, file_len)?
            else {
                break;
            };
            match &box_type {
                b"moov" => {
                    parse_moov(
                        &mut reader,
                        data_start,
                        box_end,
                        &mut movie_timescale,
                        &mut movie_duration_units,
                        &mut title,
                        &mut cover_art,
                        &mut chapters,
                        &mut tracks,
                        &mut trex_map,
                    )?;
                }
                b"moof" => {
                    moof_positions.push((box_start, box_end));
                }
                _ => {}
            }
            if box_end <= pos {
                break;
            }
            pos = box_end;
        }

        if tracks.is_empty() {
            bail!("MP4 file contains no recognized tracks (missing moov box)");
        }

        let mut track_meta: HashMap<u32, (TrackKind, u32, i64, i64)> = HashMap::new();
        let mut all_samples: Vec<Mp4Sample> = Vec::new();
        let mut track_dts_end: HashMap<u32, u64> = HashMap::new();

        let mut video_tracks = Vec::new();
        let mut audio_tracks = Vec::new();
        let mut subtitle_tracks = Vec::new();
        let mut max_pts_ns: i64 = 0;

        for t in &tracks {
            let Some(kind) = t.kind else { continue };
            let ts = t.timescale.max(1);
            let delay_ns = if movie_timescale > 0 && t.elst_delay_movie_units > 0 {
                scale_to_ns_i64(t.elst_delay_movie_units, movie_timescale)
            } else {
                0
            };
            let media_offset_ns = if t.elst_media_time > 0 {
                scale_to_ns_i64(t.elst_media_time, ts)
            } else {
                0
            };
            track_meta.insert(t.id, (kind, ts, delay_ns, media_offset_ns));

            let (built, end_dts) = build_track_samples(t, kind, ts, delay_ns, media_offset_ns);
            track_dts_end.insert(t.id, end_dts);

            let sample_count = built.len();
            let fps = if kind == TrackKind::Video && sample_count > 1 && t.duration_units > 0 {
                let dur_secs = t.duration_units as f64 / ts as f64;
                if dur_secs > 0.0 {
                    Some(sample_count as f64 / dur_secs)
                } else {
                    None
                }
            } else {
                None
            };

            for s in &built {
                let end = s.pts_ns.saturating_add(s.duration_ns as i64);
                if end > max_pts_ns {
                    max_pts_ns = end;
                }
            }
            all_samples.extend(built);

            match kind {
                TrackKind::Video => {
                    if let Some(ref codec) = t.video_codec {
                        let mut color = t.color;
                        if let Some(vui) = crate::video::bitstream::parse_sps_color_info(
                            codec.clone(),
                            &t.extradata,
                        ) {
                            color.merge_fallback(vui);
                        }
                        video_tracks.push(VideoTrackInfo {
                            id: t.id,
                            codec: codec.clone(),
                            width: if t.width > 0 { t.width } else { t.tkhd_width },
                            height: if t.height > 0 { t.height } else { t.tkhd_height },
                            fps,
                            extradata: t.extradata.clone(),
                            color,
                            rotation_deg: t.rotation_deg,
                            interlaced: false,
                            language: t.language.clone(),
                            name: t.name.clone(),
                        });
                    }
                }
                TrackKind::Audio => {
                    if let Some(ref codec) = t.audio_codec {
                        audio_tracks.push(AudioTrackInfo {
                            id: t.id,
                            codec: codec.clone(),
                            sample_rate: if t.sample_rate > 0 { t.sample_rate } else { 48000 },
                            channels: if t.channels > 0 { t.channels } else { 2 },
                            bits_per_sample: if t.bits_per_sample > 0 {
                                t.bits_per_sample
                            } else {
                                16
                            },
                            block_align: 0,
                            bit_rate: 0,
                            extradata: t.extradata.clone(),
                            language: t.language.clone(),
                            name: t.name.clone(),
                        });
                    }
                }
                TrackKind::Subtitle => {
                    if let Some(codec) = t.subtitle_codec {
                        subtitle_tracks.push(SubtitleTrackInfo {
                            id: t.id,
                            codec,
                            extradata: t.extradata.clone(),
                            language: t.language.clone(),
                            name: t.name.clone(),
                            default: subtitle_tracks.is_empty(),
                        });
                    }
                }
            }
        }

        // Parse fragmented MP4 moof boxes if present
        for (moof_start, moof_end) in moof_positions {
            let frag_samples = parse_moof(
                &mut reader,
                moof_start,
                moof_end,
                &track_meta,
                &trex_map,
                &mut track_dts_end,
            )?;
            for s in &frag_samples {
                let end = s.pts_ns.saturating_add(s.duration_ns as i64);
                if end > max_pts_ns {
                    max_pts_ns = end;
                }
            }
            all_samples.extend(frag_samples);
        }

        // Sort samples primarily by DTS (tie-break by file offset for sequential I/O)
        all_samples.sort_by_key(|s| (s.dts_ns, s.offset));

        // Fill in FPS for fragmented MP4 if missing
        for vt in &mut video_tracks {
            if vt.fps.is_none() {
                let count = all_samples.iter().filter(|s| s.track_id == vt.id).count();
                if count > 1 && max_pts_ns > 0 {
                    vt.fps = Some(count as f64 / (max_pts_ns as f64 / 1e9));
                }
            }
        }

        let duration = if movie_duration_units > 0 && movie_timescale > 0 {
            let ns = scale_to_ns_u64(movie_duration_units, movie_timescale);
            Some(Duration::from_nanos(ns.max(max_pts_ns.max(0) as u64)))
        } else if max_pts_ns > 0 {
            Some(Duration::from_nanos(max_pts_ns as u64))
        } else {
            None
        };

        chapters.sort_by_key(|c| c.start_ns);
        let info = MediaInfo {
            container: ContainerFormat::Mp4,
            duration,
            title,
            video_tracks,
            audio_tracks,
            subtitle_tracks,
            chapters,
            cover_art,
        };

        Ok(Self {
            reader,
            info,
            samples: all_samples,
            cursor: 0,
        })
    }
}

impl<R: Read + Seek + Send> Demuxer for Mp4Demuxer<R> {
    fn info(&self) -> &MediaInfo {
        &self.info
    }

    fn next_packet(&mut self) -> Result<Option<Packet>> {
        if self.cursor >= self.samples.len() {
            return Ok(None);
        }
        let s = &self.samples[self.cursor];
        self.cursor += 1;
        let data = read_exact_at(&mut self.reader, s.offset, s.size as usize)
            .with_context(|| format!("failed reading MP4 sample at offset {}", s.offset))?;
        Ok(Some(Packet {
            track_id: s.track_id,
            kind: s.kind,
            pts_ns: s.pts_ns,
            dts_ns: s.dts_ns,
            duration_ns: s.duration_ns,
            is_keyframe: s.is_keyframe,
            data,
        }))
    }

    fn seek(&mut self, timestamp_ns: i64) -> Result<()> {
        let target = timestamp_ns.max(0);
        // Find the last video keyframe with pts_ns <= target
        let primary_video_id = self.info.video_tracks.first().map(|v| v.id);
        let seek_idx = if let Some(vid) = primary_video_id {
            let mut best_kf: Option<usize> = None;
            for (i, s) in self.samples.iter().enumerate() {
                if s.track_id == vid && s.is_keyframe {
                    if s.pts_ns <= target {
                        best_kf = Some(i);
                    } else {
                        break;
                    }
                }
            }
            best_kf.unwrap_or(0)
        } else {
            self.samples
                .partition_point(|s| s.pts_ns < target)
                .min(self.samples.len())
        };
        self.cursor = seek_idx;
        Ok(())
    }

    fn preload_subtitles(&mut self, track_id: u32) -> Result<Option<Vec<Packet>>> {
        let mut out = Vec::new();
        for s in &self.samples {
            if s.track_id == track_id && s.kind == TrackKind::Subtitle {
                if s.size == 0 {
                    continue;
                }
                let data = read_exact_at(&mut self.reader, s.offset, s.size as usize)?;
                out.push(Packet {
                    track_id: s.track_id,
                    kind: TrackKind::Subtitle,
                    pts_ns: s.pts_ns,
                    dts_ns: s.dts_ns,
                    duration_ns: s.duration_ns,
                    is_keyframe: true,
                    data,
                });
            }
        }
        Ok(Some(out))
    }
}

fn scale_to_ns_u64(val: u64, timescale: u32) -> u64 {
    if timescale == 0 {
        return 0;
    }
    ((val as u128 * 1_000_000_000u128) / timescale as u128) as u64
}

fn scale_to_ns_i64(val: i64, timescale: u32) -> i64 {
    if timescale == 0 {
        return 0;
    }
    ((val as i128 * 1_000_000_000i128) / timescale as i128) as i64
}

fn read_u16_be<R: Read>(r: &mut R) -> Result<u16> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b)?;
    Ok(u16::from_be_bytes(b))
}

fn read_u32_be<R: Read>(r: &mut R) -> Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_be_bytes(b))
}

fn read_i32_be<R: Read>(r: &mut R) -> Result<i32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(i32::from_be_bytes(b))
}

fn read_u64_be<R: Read>(r: &mut R) -> Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_be_bytes(b))
}

fn read_i64_be<R: Read>(r: &mut R) -> Result<i64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(i64::from_be_bytes(b))
}

fn read_box_header<R: Read + Seek>(
    r: &mut R,
    pos: u64,
    parent_end: u64,
) -> Result<Option<([u8; 4], u64, u64, u64)>> {
    if pos + 8 > parent_end {
        return Ok(None);
    }
    r.seek(SeekFrom::Start(pos))?;
    let size32 = read_u32_be(r)?;
    let mut box_type = [0u8; 4];
    r.read_exact(&mut box_type)?;
    let (data_start, box_end) = match size32 {
        0 => (pos + 8, parent_end),
        1 => {
            if pos + 16 > parent_end {
                return Ok(None);
            }
            let size64 = read_u64_be(r)?;
            if size64 < 16 {
                return Ok(None);
            }
            (pos + 16, (pos + size64).min(parent_end))
        }
        s if s >= 8 => (pos + 8, (pos + s as u64).min(parent_end)),
        _ => return Ok(None),
    };
    Ok(Some((box_type, pos, data_start, box_end)))
}

#[allow(clippy::too_many_arguments)]
fn parse_moov<R: Read + Seek>(
    r: &mut R,
    start: u64,
    end: u64,
    movie_timescale: &mut u32,
    movie_duration: &mut u64,
    title: &mut Option<String>,
    cover_art: &mut Option<Vec<u8>>,
    chapters: &mut Vec<ChapterInfo>,
    tracks: &mut Vec<TrackBuild>,
    trex_map: &mut HashMap<u32, TrexDefaults>,
) -> Result<()> {
    let mut pos = start;
    while pos + 8 <= end {
        let Some((bt, _, ds, be)) = read_box_header(r, pos, end)? else {
            break;
        };
        match &bt {
            b"mvhd" => {
                r.seek(SeekFrom::Start(ds))?;
                let mut vf = [0u8; 4];
                r.read_exact(&mut vf)?;
                let version = vf[0];
                if version == 1 {
                    let _ = read_u64_be(r)?; // creation
                    let _ = read_u64_be(r)?; // modification
                    *movie_timescale = read_u32_be(r)?;
                    *movie_duration = read_u64_be(r)?;
                } else {
                    let _ = read_u32_be(r)?;
                    let _ = read_u32_be(r)?;
                    *movie_timescale = read_u32_be(r)?;
                    *movie_duration = read_u32_be(r)? as u64;
                }
            }
            b"trak" => {
                let mut tb = TrackBuild::default();
                parse_trak(r, ds, be, &mut tb)?;
                if tb.id != 0 {
                    tracks.push(tb);
                }
            }
            b"mvex" => {
                parse_mvex(r, ds, be, trex_map)?;
            }
            b"udta" => {
                let _ = parse_udta_meta(r, ds, be, title, cover_art, chapters);
            }
            _ => {}
        }
        if be <= pos {
            break;
        }
        pos = be;
    }
    Ok(())
}

fn parse_udta_meta<R: Read + Seek>(
    r: &mut R,
    start: u64,
    end: u64,
    title: &mut Option<String>,
    cover_art: &mut Option<Vec<u8>>,
    chapters: &mut Vec<ChapterInfo>,
) -> Result<()> {
    let mut pos = start;
    while pos + 8 <= end {
        let Some((bt, _, ds, be)) = read_box_header(r, pos, end)? else {
            break;
        };
        if &bt == b"meta" && ds + 4 < be {
            // FullBox: 4 bytes version/flags then children
            let _ = parse_udta_meta(r, ds + 4, be, title, cover_art, chapters);
        } else if &bt == b"ilst" {
            let _ = parse_udta_meta(r, ds, be, title, cover_art, chapters);
        } else if &bt == b"chpl" && ds + 5 <= be && chapters.is_empty() {
            // Nero chapter list box
            let raw = read_exact_at(r, ds, (be - ds) as usize)?;
            if raw.len() >= 5 {
                let version = raw[0];
                let (mut off, count) = if version == 1 && raw.len() >= 9 {
                    (9usize, raw[8] as usize)
                } else {
                    (5usize, raw[4] as usize)
                };
                for idx in 0..count {
                    if off + 9 > raw.len() {
                        break;
                    }
                    let start_100ns = u64::from_be_bytes([
                        raw[off],
                        raw[off + 1],
                        raw[off + 2],
                        raw[off + 3],
                        raw[off + 4],
                        raw[off + 5],
                        raw[off + 6],
                        raw[off + 7],
                    ]);
                    let str_len = raw[off + 8] as usize;
                    off += 9;
                    if off + str_len > raw.len() {
                        break;
                    }
                    let name = String::from_utf8_lossy(&raw[off..off + str_len])
                        .trim()
                        .to_string();
                    off += str_len;
                    chapters.push(ChapterInfo {
                        start_ns: start_100ns.saturating_mul(100) as i64,
                        end_ns: None,
                        title: if name.is_empty() {
                            format!("Chapter {}", idx + 1)
                        } else {
                            name
                        },
                    });
                }
            }
        } else if &bt == b"covr" && cover_art.is_none() {
            let mut cpos = ds;
            while cpos + 8 <= be {
                let Some((cbt, _, cds, cbe)) = read_box_header(r, cpos, be)? else {
                    break;
                };
                if &cbt == b"data" && cds + 8 < cbe {
                    let len = (cbe - (cds + 8)) as usize;
                    if len > 16 && len <= 16 * 1024 * 1024 {
                        if let Ok(bytes) = read_exact_at(r, cds + 8, len) {
                            *cover_art = Some(bytes);
                            break;
                        }
                    }
                }
                if cbe <= cpos {
                    break;
                }
                cpos = cbe;
            }
        } else if &bt == b"\xa9nam" {
            let mut cpos = ds;
            while cpos + 8 <= be {
                let Some((cbt, _, cds, cbe)) = read_box_header(r, cpos, be)? else {
                    break;
                };
                if &cbt == b"data" && cds + 8 < cbe {
                    let len = (cbe - (cds + 8)) as usize;
                    if let Ok(bytes) = read_exact_at(r, cds + 8, len) {
                        if let Ok(s) = String::from_utf8(bytes) {
                            let trimmed = s.trim().to_string();
                            if !trimmed.is_empty() {
                                *title = Some(trimmed);
                            }
                        }
                    }
                }
                if cbe <= cpos {
                    break;
                }
                cpos = cbe;
            }
        }
        if be <= pos {
            break;
        }
        pos = be;
    }
    Ok(())
}

fn parse_mvex<R: Read + Seek>(
    r: &mut R,
    start: u64,
    end: u64,
    trex_map: &mut HashMap<u32, TrexDefaults>,
) -> Result<()> {
    let mut pos = start;
    while pos + 8 <= end {
        let Some((bt, _, ds, be)) = read_box_header(r, pos, end)? else {
            break;
        };
        if &bt == b"trex" && ds + 24 <= be {
            r.seek(SeekFrom::Start(ds + 4))?;
            let track_id = read_u32_be(r)?;
            let _default_desc_idx = read_u32_be(r)?;
            let default_sample_duration = read_u32_be(r)?;
            let default_sample_size = read_u32_be(r)?;
            let default_sample_flags = read_u32_be(r)?;
            trex_map.insert(
                track_id,
                TrexDefaults {
                    default_sample_duration,
                    default_sample_size,
                    default_sample_flags,
                },
            );
        }
        if be <= pos {
            break;
        }
        pos = be;
    }
    Ok(())
}

fn parse_trak<R: Read + Seek>(
    r: &mut R,
    start: u64,
    end: u64,
    tb: &mut TrackBuild,
) -> Result<()> {
    let mut pos = start;
    while pos + 8 <= end {
        let Some((bt, _, ds, be)) = read_box_header(r, pos, end)? else {
            break;
        };
        match &bt {
            b"tkhd" => {
                r.seek(SeekFrom::Start(ds))?;
                let mut vf = [0u8; 4];
                r.read_exact(&mut vf)?;
                let version = vf[0];
                if version == 1 {
                    let _ = read_u64_be(r)?;
                    let _ = read_u64_be(r)?;
                    tb.id = read_u32_be(r)?;
                    let _ = read_u32_be(r)?;
                    let _ = read_u64_be(r)?;
                } else {
                    let _ = read_u32_be(r)?;
                    let _ = read_u32_be(r)?;
                    tb.id = read_u32_be(r)?;
                    let _ = read_u32_be(r)?;
                    let _ = read_u32_be(r)?;
                }
                // Skip reserved(8), layer(2), alt_group(2), vol(2), reserved(2) = 16 bytes, then 3x3 matrix (36 bytes)
                let cur = r.stream_position()?;
                if cur + 52 + 8 <= be {
                    r.seek(SeekFrom::Start(cur + 16))?;
                    let a = read_i32_be(r)? as f64 / 65536.0;
                    let b = read_i32_be(r)? as f64 / 65536.0;
                    let _u = read_i32_be(r)?;
                    let c = read_i32_be(r)? as f64 / 65536.0;
                    let d = read_i32_be(r)? as f64 / 65536.0;
                    // Clockwise display rotation from 2x2 upper-left tkhd matrix (row-vector [x,y]*M, +y down):
                    // 90° CW has a=0, b=+1, c=-1, d=0 -> atan2(b, a) = +90°.
                    let deg = b.atan2(a).to_degrees().rem_euclid(360.0);
                    let snapped = ((deg / 90.0).round() as u16 * 90) % 360;
                    if (a.abs() + b.abs() + c.abs() + d.abs()) > 0.1 {
                        tb.rotation_deg = snapped;
                    }
                    r.seek(SeekFrom::Start(cur + 52))?;
                    tb.tkhd_width = read_u32_be(r)? >> 16;
                    tb.tkhd_height = read_u32_be(r)? >> 16;
                }
            }
            b"edts" => {
                parse_edts(r, ds, be, tb)?;
            }
            b"mdia" => {
                parse_mdia(r, ds, be, tb)?;
            }
            _ => {}
        }
        if be <= pos {
            break;
        }
        pos = be;
    }
    Ok(())
}

fn parse_edts<R: Read + Seek>(
    r: &mut R,
    start: u64,
    end: u64,
    tb: &mut TrackBuild,
) -> Result<()> {
    let mut pos = start;
    while pos + 8 <= end {
        let Some((bt, _, ds, be)) = read_box_header(r, pos, end)? else {
            break;
        };
        if &bt == b"elst" && ds + 8 <= be {
            r.seek(SeekFrom::Start(ds))?;
            let mut vf = [0u8; 4];
            r.read_exact(&mut vf)?;
            let version = vf[0];
            let count = read_u32_be(r)?;
            for _ in 0..count {
                let (seg_dur, media_time) = if version == 1 {
                    (read_u64_be(r)? as i64, read_i64_be(r)?)
                } else {
                    (read_u32_be(r)? as i64, read_i32_be(r)? as i64)
                };
                let _rate = read_u32_be(r)?;
                if media_time == -1 {
                    tb.elst_delay_movie_units += seg_dur;
                } else {
                    tb.elst_media_time = media_time;
                    break;
                }
            }
        }
        if be <= pos {
            break;
        }
        pos = be;
    }
    Ok(())
}

fn parse_mdia<R: Read + Seek>(
    r: &mut R,
    start: u64,
    end: u64,
    tb: &mut TrackBuild,
) -> Result<()> {
    let mut pos = start;
    while pos + 8 <= end {
        let Some((bt, _, ds, be)) = read_box_header(r, pos, end)? else {
            break;
        };
        match &bt {
            b"mdhd" => {
                r.seek(SeekFrom::Start(ds))?;
                let mut vf = [0u8; 4];
                r.read_exact(&mut vf)?;
                let version = vf[0];
                if version == 1 {
                    let _ = read_u64_be(r)?;
                    let _ = read_u64_be(r)?;
                    tb.timescale = read_u32_be(r)?;
                    tb.duration_units = read_u64_be(r)?;
                } else {
                    let _ = read_u32_be(r)?;
                    let _ = read_u32_be(r)?;
                    tb.timescale = read_u32_be(r)?;
                    tb.duration_units = read_u32_be(r)? as u64;
                }
                if r.stream_position()? + 2 <= be {
                    let lang = read_u16_be(r)?;
                    let c1 = (((lang >> 10) & 0x1F) as u8).wrapping_add(0x60);
                    let c2 = (((lang >> 5) & 0x1F) as u8).wrapping_add(0x60);
                    let c3 = ((lang & 0x1F) as u8).wrapping_add(0x60);
                    if c1.is_ascii_lowercase() && c2.is_ascii_lowercase() && c3.is_ascii_lowercase()
                    {
                        tb.language = Some(format!("{}{}{}", c1 as char, c2 as char, c3 as char));
                    }
                }
            }
            b"hdlr" => {
                if ds + 24 <= be {
                    r.seek(SeekFrom::Start(ds + 8))?;
                    let mut handler = [0u8; 4];
                    r.read_exact(&mut handler)?;
                    tb.kind = match &handler {
                        b"vide" => Some(TrackKind::Video),
                        b"soun" => Some(TrackKind::Audio),
                        b"sbtl" | b"text" | b"subt" => Some(TrackKind::Subtitle),
                        _ => None,
                    };
                    let name_start = ds + 24;
                    if name_start < be {
                        let bytes = read_exact_at(r, name_start, (be - name_start) as usize)?;
                        let trimmed = bytes
                            .split(|&b| b == 0)
                            .next()
                            .and_then(|s| std::str::from_utf8(s).ok())
                            .map(|s| s.trim().to_string())
                            .filter(|s| !s.is_empty());
                        tb.name = trimmed;
                    }
                }
            }
            b"minf" => {
                parse_minf(r, ds, be, tb)?;
            }
            _ => {}
        }
        if be <= pos {
            break;
        }
        pos = be;
    }
    Ok(())
}

fn parse_minf<R: Read + Seek>(
    r: &mut R,
    start: u64,
    end: u64,
    tb: &mut TrackBuild,
) -> Result<()> {
    let mut pos = start;
    while pos + 8 <= end {
        let Some((bt, _, ds, be)) = read_box_header(r, pos, end)? else {
            break;
        };
        if &bt == b"stbl" {
            parse_stbl(r, ds, be, tb)?;
        }
        if be <= pos {
            break;
        }
        pos = be;
    }
    Ok(())
}

fn parse_stbl<R: Read + Seek>(
    r: &mut R,
    start: u64,
    end: u64,
    tb: &mut TrackBuild,
) -> Result<()> {
    let mut pos = start;
    while pos + 8 <= end {
        let Some((bt, _, ds, be)) = read_box_header(r, pos, end)? else {
            break;
        };
        match &bt {
            b"stsd" => parse_stsd(r, ds, be, tb)?,
            b"stts" => {
                r.seek(SeekFrom::Start(ds + 4))?;
                let count = read_u32_be(r)?;
                tb.stts.reserve(count as usize);
                for _ in 0..count {
                    let sc = read_u32_be(r)?;
                    let sd = read_u32_be(r)?;
                    tb.stts.push((sc, sd));
                }
            }
            b"ctts" => {
                r.seek(SeekFrom::Start(ds))?;
                let mut vf = [0u8; 4];
                r.read_exact(&mut vf)?;
                let version = vf[0];
                let count = read_u32_be(r)?;
                tb.ctts.reserve(count as usize);
                for _ in 0..count {
                    let sc = read_u32_be(r)?;
                    let off = if version == 1 {
                        read_i32_be(r)? as i64
                    } else {
                        read_u32_be(r)? as i64
                    };
                    tb.ctts.push((sc, off));
                }
            }
            b"stsc" => {
                r.seek(SeekFrom::Start(ds + 4))?;
                let count = read_u32_be(r)?;
                tb.stsc.reserve(count as usize);
                for _ in 0..count {
                    let first_chunk = read_u32_be(r)?;
                    let spc = read_u32_be(r)?;
                    let sdi = read_u32_be(r)?;
                    tb.stsc.push((first_chunk, spc, sdi));
                }
            }
            b"stsz" => {
                r.seek(SeekFrom::Start(ds + 4))?;
                tb.stsz_default = read_u32_be(r)?;
                tb.stsz_count = read_u32_be(r)?;
                if tb.stsz_default == 0 {
                    tb.stsz_entries.reserve(tb.stsz_count as usize);
                    for _ in 0..tb.stsz_count {
                        tb.stsz_entries.push(read_u32_be(r)?);
                    }
                }
            }
            b"stco" => {
                r.seek(SeekFrom::Start(ds + 4))?;
                let count = read_u32_be(r)?;
                tb.chunk_offsets.reserve(count as usize);
                for _ in 0..count {
                    tb.chunk_offsets.push(read_u32_be(r)? as u64);
                }
            }
            b"co64" => {
                r.seek(SeekFrom::Start(ds + 4))?;
                let count = read_u32_be(r)?;
                tb.chunk_offsets.reserve(count as usize);
                for _ in 0..count {
                    tb.chunk_offsets.push(read_u64_be(r)?);
                }
            }
            b"stss" => {
                r.seek(SeekFrom::Start(ds + 4))?;
                let count = read_u32_be(r)?;
                let mut set = HashSet::with_capacity(count as usize);
                for _ in 0..count {
                    set.insert(read_u32_be(r)?);
                }
                tb.stss = Some(set);
            }
            _ => {}
        }
        if be <= pos {
            break;
        }
        pos = be;
    }
    Ok(())
}

fn parse_stsd<R: Read + Seek>(
    r: &mut R,
    start: u64,
    end: u64,
    tb: &mut TrackBuild,
) -> Result<()> {
    if start + 8 > end {
        return Ok(());
    }
    r.seek(SeekFrom::Start(start + 4))?;
    let entry_count = read_u32_be(r)?;
    let pos = start + 8;
    for _ in 0..entry_count {
        let Some((bt, _, ds, be)) = read_box_header(r, pos, end)? else {
            break;
        };
        match &bt {
            b"avc1" | b"avc3" => {
                tb.video_codec = Some(VideoCodec::H264);
                parse_visual_sample_entry(r, ds, be, tb, b"avcC")?;
            }
            b"hvc1" | b"hev1" => {
                tb.video_codec = Some(VideoCodec::Hevc);
                parse_visual_sample_entry(r, ds, be, tb, b"hvcC")?;
            }
            b"vp08" => {
                tb.video_codec = Some(VideoCodec::Vp8);
                parse_visual_sample_entry(r, ds, be, tb, b"vpcC")?;
            }
            b"vp09" => {
                tb.video_codec = Some(VideoCodec::Vp9);
                parse_visual_sample_entry(r, ds, be, tb, b"vpcC")?;
            }
            b"av01" => {
                tb.video_codec = Some(VideoCodec::Av1);
                parse_visual_sample_entry(r, ds, be, tb, b"av1C")?;
            }
            b"jpeg" | b"mjpa" | b"mjpb" => {
                tb.video_codec = Some(VideoCodec::Mjpeg);
                parse_visual_sample_entry(r, ds, be, tb, b"____")?;
            }
            b"mp4a" => {
                tb.audio_codec = Some(AudioCodec::Aac);
                parse_audio_sample_entry(r, ds, be, tb)?;
            }
            b"ac-3" => {
                tb.audio_codec = Some(AudioCodec::Ac3);
                parse_audio_sample_entry(r, ds, be, tb)?;
            }
            b"ec-3" => {
                tb.audio_codec = Some(AudioCodec::Eac3);
                parse_audio_sample_entry(r, ds, be, tb)?;
            }
            b"dtsc" | b"dtsh" | b"dtsl" | b"dtse" => {
                tb.audio_codec = Some(AudioCodec::Dts);
                parse_audio_sample_entry(r, ds, be, tb)?;
            }
            b"Opus" => {
                tb.audio_codec = Some(AudioCodec::Opus);
                parse_audio_sample_entry(r, ds, be, tb)?;
            }
            b"fLaC" => {
                tb.audio_codec = Some(AudioCodec::Flac);
                parse_audio_sample_entry(r, ds, be, tb)?;
            }
            b"alac" => {
                tb.audio_codec = Some(AudioCodec::Alac);
                parse_audio_sample_entry(r, ds, be, tb)?;
            }
            b".mp3" | b"mp3 " => {
                tb.audio_codec = Some(AudioCodec::Mp3);
                parse_audio_sample_entry(r, ds, be, tb)?;
            }
            b"sowt" => {
                tb.audio_codec = Some(AudioCodec::PcmSignedLe { bits: 16 });
                parse_audio_sample_entry(r, ds, be, tb)?;
            }
            b"twos" => {
                tb.audio_codec = Some(AudioCodec::PcmSignedBe { bits: 16 });
                parse_audio_sample_entry(r, ds, be, tb)?;
            }
            b"in24" => {
                tb.audio_codec = Some(AudioCodec::PcmSignedBe { bits: 24 });
                parse_audio_sample_entry(r, ds, be, tb)?;
            }
            b"in32" => {
                tb.audio_codec = Some(AudioCodec::PcmSignedBe { bits: 32 });
                parse_audio_sample_entry(r, ds, be, tb)?;
            }
            b"raw " => {
                tb.audio_codec = Some(AudioCodec::PcmUnsigned8);
                parse_audio_sample_entry(r, ds, be, tb)?;
            }
            b"fl32" => {
                tb.audio_codec = Some(AudioCodec::PcmFloatLe { bits: 32 });
                parse_audio_sample_entry(r, ds, be, tb)?;
            }
            b"ms\x00\x02" => {
                tb.audio_codec = Some(AudioCodec::AdpcmMs);
                parse_audio_sample_entry(r, ds, be, tb)?;
            }
            b"ms\x00\x11" | b"ima4" => {
                tb.audio_codec = Some(AudioCodec::AdpcmIma);
                parse_audio_sample_entry(r, ds, be, tb)?;
            }
            b"tx3g" => {
                tb.subtitle_codec = Some(SubtitleCodec::MovText);
            }
            b"wvtt" => {
                tb.subtitle_codec = Some(SubtitleCodec::WebVtt);
            }
            other => {
                let s = String::from_utf8_lossy(other).to_string();
                match tb.kind {
                    Some(TrackKind::Video) if tb.video_codec.is_none() => {
                        tb.video_codec = Some(VideoCodec::Unknown(s));
                    }
                    Some(TrackKind::Audio) if tb.audio_codec.is_none() => {
                        tb.audio_codec = Some(AudioCodec::Unknown(s));
                    }
                    _ => {}
                }
            }
        }
        // Only inspect first sample entry
        break;
    }
    Ok(())
}

fn parse_visual_sample_entry<R: Read + Seek>(
    r: &mut R,
    ds: u64,
    be: u64,
    tb: &mut TrackBuild,
    config_box: &[u8; 4],
) -> Result<()> {
    // VisualSampleEntry fixed header is 78 bytes after box header
    if ds + 78 > be {
        return Ok(());
    }
    r.seek(SeekFrom::Start(ds + 24))?;
    tb.width = read_u16_be(r)? as u32;
    tb.height = read_u16_be(r)? as u32;

    let mut pos = ds + 78;
    while pos + 8 <= be {
        let Some((bt, _, cds, cbe)) = read_box_header(r, pos, be)? else {
            break;
        };
        if &bt == config_box && cbe > cds {
            tb.extradata = read_exact_at(r, cds, (cbe - cds) as usize)?;
        } else if &bt == b"colr" && cbe >= cds + 10 {
            let raw = read_exact_at(r, cds, (cbe - cds) as usize)?;
            if raw.len() >= 10 && (&raw[0..4] == b"nclx" || &raw[0..4] == b"nclc") {
                let primaries = u16::from_be_bytes([raw[4], raw[5]]);
                let transfer = u16::from_be_bytes([raw[6], raw[7]]);
                let matrix = u16::from_be_bytes([raw[8], raw[9]]);
                let full_range = raw.len() >= 11 && (raw[10] & 0x80) != 0;
                let max_cll = tb.color.max_cll;
                tb.color = ColorInfo::from_cicp(primaries, transfer, matrix, full_range);
                tb.color.max_cll = max_cll;
            }
        } else if &bt == b"clli" && cbe >= cds + 4 {
            let raw = read_exact_at(r, cds, 4)?;
            tb.color.max_cll = u16::from_be_bytes([raw[0], raw[1]]);
        }
        if cbe <= pos {
            break;
        }
        pos = cbe;
    }
    Ok(())
}

fn parse_audio_sample_entry<R: Read + Seek>(
    r: &mut R,
    ds: u64,
    be: u64,
    tb: &mut TrackBuild,
) -> Result<()> {
    // AudioSampleEntry fixed header is 28 bytes after box header (v0)
    if ds + 28 > be {
        return Ok(());
    }
    r.seek(SeekFrom::Start(ds + 8))?;
    let version = read_u16_be(r)?;
    let _rev = read_u16_be(r)?;
    let _vendor = read_u32_be(r)?;
    tb.channels = read_u16_be(r)?;
    tb.bits_per_sample = read_u16_be(r)?;
    let _predef = read_u16_be(r)?;
    let _res = read_u16_be(r)?;
    tb.sample_rate = read_u32_be(r)? >> 16;

    let child_start = match version {
        1 => ds + 28 + 16,
        2 => ds + 28 + 36,
        _ => ds + 28,
    };
    let mut pos = child_start;
    while pos + 8 <= be {
        let Some((bt, _, cds, cbe)) = read_box_header(r, pos, be)? else {
            break;
        };
        match &bt {
            b"esds" if cbe > cds + 4 => {
                let raw = read_exact_at(r, cds + 4, (cbe - (cds + 4)) as usize)?;
                if let Some((oti, dsi)) = parse_esds(&raw) {
                    if oti == 0x69 || oti == 0x6B {
                        tb.audio_codec = Some(AudioCodec::Mp3);
                    }
                    if !dsi.is_empty() {
                        tb.extradata = dsi;
                    }
                }
            }
            b"dOps" if cbe > cds => {
                // Convert MP4 dOps box to RFC 7845 OpusHead for symphonia-opus
                let dops = read_exact_at(r, cds, (cbe - cds) as usize)?;
                if let Some(head) = dops_to_opus_head(&dops) {
                    tb.extradata = head;
                    if dops.len() >= 10 {
                        tb.channels = dops[1] as u16;
                        tb.sample_rate = 48000;
                    }
                }
            }
            b"dfLa" if cbe > cds + 4 => {
                let raw = read_exact_at(r, cds + 4, (cbe - (cds + 4)) as usize)?;
                // Extract STREAMINFO block (type 0, 34 bytes) if present
                if raw.len() >= 38 && (raw[0] & 0x7F) == 0 {
                    let len = ((raw[1] as usize) << 16) | ((raw[2] as usize) << 8) | raw[3] as usize;
                    if raw.len() >= 4 + len {
                        tb.extradata = raw[4..4 + len].to_vec();
                    }
                }
            }
            b"alac" if cbe > cds + 4 => {
                tb.extradata = read_exact_at(r, cds + 4, (cbe - (cds + 4)) as usize)?;
            }
            _ => {}
        }
        if cbe <= pos {
            break;
        }
        pos = cbe;
    }
    Ok(())
}

/// Convert MP4 `dOps` payload into a standard RFC 7845 `OpusHead` header.
fn dops_to_opus_head(dops: &[u8]) -> Option<Vec<u8>> {
    if dops.len() < 11 {
        return None;
    }
    let version = dops[0];
    if version != 0 {
        return None;
    }
    let channels = dops[1];
    let pre_skip = u16::from_be_bytes([dops[2], dops[3]]);
    let input_sr = u32::from_be_bytes([dops[4], dops[5], dops[6], dops[7]]);
    let output_gain = i16::from_be_bytes([dops[8], dops[9]]);
    let channel_mapping = dops[10];

    let mut head = Vec::with_capacity(19 + dops.len().saturating_sub(11));
    head.extend_from_slice(b"OpusHead");
    head.push(1); // version 1
    head.push(channels);
    head.extend_from_slice(&pre_skip.to_le_bytes());
    head.extend_from_slice(&input_sr.to_le_bytes());
    head.extend_from_slice(&output_gain.to_le_bytes());
    head.push(channel_mapping);
    if channel_mapping != 0 && dops.len() > 11 {
        head.extend_from_slice(&dops[11..]);
    }
    Some(head)
}

/// Minimal ISO 14496-1 ES_Descriptor parser returning (objectTypeIndication, DecoderSpecificInfo).
fn parse_esds(data: &[u8]) -> Option<(u8, Vec<u8>)> {
    fn read_len(buf: &[u8], pos: &mut usize) -> Option<usize> {
        let mut len = 0usize;
        for _ in 0..4 {
            if *pos >= buf.len() {
                return None;
            }
            let b = buf[*pos];
            *pos += 1;
            len = (len << 7) | (b & 0x7F) as usize;
            if (b & 0x80) == 0 {
                return Some(len);
            }
        }
        Some(len)
    }

    let mut pos = 0usize;
    let mut oti = 0u8;
    let mut dsi = Vec::new();

    while pos < data.len() {
        let tag = data[pos];
        pos += 1;
        let len = read_len(data, &mut pos)?;
        let end = (pos + len).min(data.len());
        match tag {
            0x03 => {
                // ES_DescrTag
                if pos + 3 > end {
                    return None;
                }
                let flags = data[pos + 2];
                pos += 3;
                if (flags & 0x80) != 0 {
                    pos = (pos + 2).min(end);
                }
                if (flags & 0x40) != 0 && pos < end {
                    let ulen = data[pos] as usize;
                    pos = (pos + 1 + ulen).min(end);
                }
                if (flags & 0x20) != 0 {
                    pos = (pos + 2).min(end);
                }
            }
            0x04 => {
                // DecoderConfigDescrTag
                if pos + 13 > end {
                    return None;
                }
                oti = data[pos];
                pos += 13;
            }
            0x05 => {
                // DecSpecificInfoTag
                dsi = data[pos..end].to_vec();
                return Some((oti, dsi));
            }
            _ => {
                pos = end;
            }
        }
    }
    if oti != 0 { Some((oti, dsi)) } else { None }
}

fn build_track_samples(
    t: &TrackBuild,
    kind: TrackKind,
    timescale: u32,
    delay_ns: i64,
    media_offset_ns: i64,
) -> (Vec<Mp4Sample>, u64) {
    let total_samples = t.stsz_count as usize;
    if total_samples == 0 || t.chunk_offsets.is_empty() || t.stsc.is_empty() {
        return (Vec::new(), 0);
    }

    // 1. Expand DTS & duration from stts
    let mut dts_list: Vec<(u64, u32)> = Vec::with_capacity(total_samples);
    let mut cur_dts = 0u64;
    'stts: for &(count, delta) in &t.stts {
        for _ in 0..count {
            if dts_list.len() >= total_samples {
                break 'stts;
            }
            dts_list.push((cur_dts, delta));
            cur_dts += delta as u64;
        }
    }
    while dts_list.len() < total_samples {
        dts_list.push((cur_dts, 0));
    }

    // 2. Expand CTTS offsets
    let mut ctts_list: Vec<i64> = Vec::new();
    if !t.ctts.is_empty() {
        ctts_list.reserve(total_samples);
        'ctts: for &(count, offset) in &t.ctts {
            for _ in 0..count {
                if ctts_list.len() >= total_samples {
                    break 'ctts;
                }
                ctts_list.push(offset);
            }
        }
    }

    // 3. Map samples to chunks & file offsets via stsc + stco/co64 + stsz
    let mut out = Vec::with_capacity(total_samples);
    let mut sample_idx = 0usize;
    let num_chunks = t.chunk_offsets.len();

    for stsc_i in 0..t.stsc.len() {
        let (first_chunk_1, spc, _) = t.stsc[stsc_i];
        let start_chunk = first_chunk_1.saturating_sub(1) as usize;
        let end_chunk = if stsc_i + 1 < t.stsc.len() {
            (t.stsc[stsc_i + 1].0.saturating_sub(1) as usize).min(num_chunks)
        } else {
            num_chunks
        };

        for chunk_idx in start_chunk..end_chunk {
            if sample_idx >= total_samples {
                break;
            }
            let mut offset = t.chunk_offsets[chunk_idx];
            for _ in 0..spc {
                if sample_idx >= total_samples {
                    break;
                }
                let size = if t.stsz_default > 0 {
                    t.stsz_default
                } else {
                    *t.stsz_entries.get(sample_idx).unwrap_or(&0)
                };
                let (dts_u, dur_u) = dts_list[sample_idx];
                let ctts_off = *ctts_list.get(sample_idx).unwrap_or(&0);
                let dts_ns = scale_to_ns_u64(dts_u, timescale) as i64 - media_offset_ns + delay_ns;
                let pts_ns = scale_to_ns_i64(dts_u as i64 + ctts_off, timescale)
                    - media_offset_ns
                    + delay_ns;
                let duration_ns = scale_to_ns_u64(dur_u as u64, timescale);
                let is_keyframe = match &t.stss {
                    Some(set) => set.contains(&((sample_idx + 1) as u32)),
                    None => true,
                };
                out.push(Mp4Sample {
                    track_id: t.id,
                    kind,
                    offset,
                    size,
                    dts_ns,
                    pts_ns,
                    duration_ns,
                    is_keyframe,
                });
                offset += size as u64;
                sample_idx += 1;
            }
        }
    }

    (out, cur_dts)
}

fn parse_moof<R: Read + Seek>(
    r: &mut R,
    moof_start: u64,
    moof_end: u64,
    track_meta: &HashMap<u32, (TrackKind, u32, i64, i64)>,
    trex_map: &HashMap<u32, TrexDefaults>,
    track_dts_end: &mut HashMap<u32, u64>,
) -> Result<Vec<Mp4Sample>> {
    let mut samples = Vec::new();
    let Some((_, _, moof_data_start, _)) = read_box_header(r, moof_start, moof_end)? else {
        return Ok(samples);
    };
    let mut pos = moof_data_start;
    while pos + 8 <= moof_end {
        let Some((bt, _, ds, be)) = read_box_header(r, pos, moof_end)? else {
            break;
        };
        if &bt == b"traf" {
            parse_traf(
                r,
                ds,
                be,
                moof_start,
                track_meta,
                trex_map,
                track_dts_end,
                &mut samples,
            )?;
        }
        if be <= pos {
            break;
        }
        pos = be;
    }
    Ok(samples)
}

#[allow(clippy::too_many_arguments)]
fn parse_traf<R: Read + Seek>(
    r: &mut R,
    start: u64,
    end: u64,
    moof_start: u64,
    track_meta: &HashMap<u32, (TrackKind, u32, i64, i64)>,
    trex_map: &HashMap<u32, TrexDefaults>,
    track_dts_end: &mut HashMap<u32, u64>,
    out: &mut Vec<Mp4Sample>,
) -> Result<()> {
    let mut track_id = 0u32;
    let mut base_data_offset = moof_start;
    let mut default_dur: Option<u32> = None;
    let mut default_size: Option<u32> = None;
    let mut default_flags: Option<u32> = None;
    let mut base_decode_time: Option<u64> = None;
    let mut truns: Vec<(u64, u64)> = Vec::new();

    let mut pos = start;
    while pos + 8 <= end {
        let Some((bt, _, ds, be)) = read_box_header(r, pos, end)? else {
            break;
        };
        match &bt {
            b"tfhd" if ds + 8 <= be => {
                r.seek(SeekFrom::Start(ds))?;
                let mut vf = [0u8; 4];
                r.read_exact(&mut vf)?;
                let flags = u32::from_be_bytes([0, vf[1], vf[2], vf[3]]);
                track_id = read_u32_be(r)?;
                if (flags & 0x000001) != 0 {
                    base_data_offset = read_u64_be(r)?;
                }
                if (flags & 0x000002) != 0 {
                    let _ = read_u32_be(r)?;
                }
                if (flags & 0x000008) != 0 {
                    default_dur = Some(read_u32_be(r)?);
                }
                if (flags & 0x000010) != 0 {
                    default_size = Some(read_u32_be(r)?);
                }
                if (flags & 0x000020) != 0 {
                    default_flags = Some(read_u32_be(r)?);
                }
            }
            b"tfdt" if ds + 8 <= be => {
                r.seek(SeekFrom::Start(ds))?;
                let mut vf = [0u8; 4];
                r.read_exact(&mut vf)?;
                let version = vf[0];
                base_decode_time = Some(if version == 1 {
                    read_u64_be(r)?
                } else {
                    read_u32_be(r)? as u64
                });
            }
            b"trun" => {
                truns.push((ds, be));
            }
            _ => {}
        }
        if be <= pos {
            break;
        }
        pos = be;
    }

    let Some(&(kind, timescale, delay_ns, media_offset_ns)) = track_meta.get(&track_id) else {
        return Ok(());
    };
    let trex = trex_map.get(&track_id).cloned().unwrap_or_default();
    let def_dur = default_dur.unwrap_or(trex.default_sample_duration);
    let def_size = default_size.unwrap_or(trex.default_sample_size);
    let def_flags = default_flags.unwrap_or(trex.default_sample_flags);

    let mut cur_dts = base_decode_time.unwrap_or_else(|| *track_dts_end.get(&track_id).unwrap_or(&0));
    let mut running_offset = base_data_offset;

    for (ds, be) in truns {
        if ds + 8 > be {
            continue;
        }
        r.seek(SeekFrom::Start(ds))?;
        let mut vf = [0u8; 4];
        r.read_exact(&mut vf)?;
        let version = vf[0];
        let flags = u32::from_be_bytes([0, vf[1], vf[2], vf[3]]);
        let sample_count = read_u32_be(r)?;

        if (flags & 0x000001) != 0 {
            let data_offset = read_i32_be(r)? as i64;
            running_offset = (base_data_offset as i64 + data_offset).max(0) as u64;
        }
        let first_sample_flags = if (flags & 0x000004) != 0 {
            Some(read_u32_be(r)?)
        } else {
            None
        };

        for i in 0..sample_count {
            let dur = if (flags & 0x000100) != 0 {
                read_u32_be(r)?
            } else {
                def_dur
            };
            let size = if (flags & 0x000200) != 0 {
                read_u32_be(r)?
            } else {
                def_size
            };
            let sflags = if (flags & 0x000400) != 0 {
                read_u32_be(r)?
            } else if i == 0 {
                first_sample_flags.unwrap_or(def_flags)
            } else {
                def_flags
            };
            let ctts_off = if (flags & 0x000800) != 0 {
                if version == 0 {
                    read_u32_be(r)? as i64
                } else {
                    read_i32_be(r)? as i64
                }
            } else {
                0
            };

            let is_non_sync = (sflags & 0x0001_0000) != 0;
            let dts_ns = scale_to_ns_u64(cur_dts, timescale) as i64 - media_offset_ns + delay_ns;
            let pts_ns = scale_to_ns_i64(cur_dts as i64 + ctts_off, timescale)
                - media_offset_ns
                + delay_ns;
            let duration_ns = scale_to_ns_u64(dur as u64, timescale);

            out.push(Mp4Sample {
                track_id,
                kind,
                offset: running_offset,
                size,
                dts_ns,
                pts_ns,
                duration_ns,
                is_keyframe: !is_non_sync,
            });
            running_offset += size as u64;
            cur_dts += dur as u64;
        }
    }

    track_dts_end.insert(track_id, cur_dts);
    Ok(())
}
