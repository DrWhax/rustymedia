//! Pure-Rust standalone audio container demuxer for WAV, FLAC, MP3, Ogg (Opus / Vorbis),
//! ADTS AAC, and raw AC-3 / E-AC-3 files.

use super::{
    AudioCodec, AudioTrackInfo, ContainerFormat, Demuxer, MediaInfo, Packet, TrackKind,
};
use anyhow::{Result, bail};
use std::io::{Read, Seek, SeekFrom};
use std::time::Duration;

struct AudioPacketEntry {
    offset: u64,
    size: u32,
    pts_ns: i64,
    duration_ns: u64,
    /// If `Some`, packet payload is already reassembled in memory (e.g. Ogg packet spanning pages).
    inline: Option<Vec<u8>>,
}

pub struct AudioFileDemuxer<R: Read + Seek> {
    reader: R,
    info: MediaInfo,
    packets: Vec<AudioPacketEntry>,
    cursor: usize,
}

impl<R: Read + Seek> AudioFileDemuxer<R> {
    pub fn open(mut reader: R) -> Result<Self> {
        let file_len = reader.seek(SeekFrom::End(0))?;
        reader.seek(SeekFrom::Start(0))?;
        let mut head = [0u8; 32];
        let n = reader.read(&mut head)?;
        reader.seek(SeekFrom::Start(0))?;

        if n >= 12 && &head[0..4] == b"RIFF" && &head[8..12] == b"WAVE" {
            Self::open_wav(reader, file_len)
        } else if n >= 4 && &head[0..4] == b"fLaC" {
            Self::open_flac(reader, file_len)
        } else if n >= 4 && &head[0..4] == b"OggS" {
            Self::open_ogg(reader, file_len)
        } else if n >= 4
            && (head[0..4] == [0x7F, 0xFE, 0x80, 0x01]
                || head[0..4] == [0xFE, 0x7F, 0x01, 0x80]
                || head[0..4] == [0x1F, 0xFF, 0xE8, 0x00]
                || head[0..4] == [0xFF, 0x1F, 0x00, 0xE8])
        {
            Self::open_dts(reader, file_len)
        } else if n >= 2 && head[0] == 0x0B && head[1] == 0x77 {
            Self::open_ac3(reader, file_len)
        } else if n >= 3 && &head[0..3] == b"ID3" {
            Self::open_mp3_or_aac(reader, file_len)
        } else if n >= 2 && head[0] == 0xFF && (head[1] & 0xF6) == 0xF0 {
            // ADTS AAC (layer bits == 00)
            Self::open_adts_aac(reader, file_len, 0)
        } else if n >= 2 && head[0] == 0xFF && (head[1] & 0xE0) == 0xE0 {
            Self::open_mp3(reader, file_len, 0)
        } else {
            bail!("unrecognized standalone audio format")
        }
    }

    fn open_wav(mut reader: R, file_len: u64) -> Result<Self> {
        reader.seek(SeekFrom::Start(12))?;
        let mut pos = 12u64;
        let mut fmt_tag = 1u16;
        let mut channels = 2u16;
        let mut sample_rate = 44_100u32;
        let mut byte_rate = 0u32;
        let mut block_align = 4u32;
        let mut bits_per_sample = 16u16;
        let mut extradata = Vec::new();
        let mut data_range: Option<(u64, u64)> = None;

        while pos + 8 <= file_len {
            reader.seek(SeekFrom::Start(pos))?;
            let mut ch = [0u8; 8];
            if reader.read_exact(&mut ch).is_err() {
                break;
            }
            let csize = u32::from_le_bytes([ch[4], ch[5], ch[6], ch[7]]) as u64;
            let ds = pos + 8;
            let de = (ds + csize).min(file_len);
            match &ch[0..4] {
                b"fmt " if csize >= 16 => {
                    let mut buf = vec![0u8; (de - ds) as usize];
                    reader.read_exact(&mut buf)?;
                    fmt_tag = u16::from_le_bytes([buf[0], buf[1]]);
                    channels = u16::from_le_bytes([buf[2], buf[3]]).max(1);
                    sample_rate = u32::from_le_bytes([buf[4], buf[5], buf[6], buf[7]]).max(8000);
                    byte_rate = u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]);
                    block_align = u16::from_le_bytes([buf[12], buf[13]]) as u32;
                    bits_per_sample = u16::from_le_bytes([buf[14], buf[15]]);
                    if fmt_tag == 0xFFFE && buf.len() >= 40 {
                        // WAVE_FORMAT_EXTENSIBLE: subformat GUID first 2 bytes = real format tag
                        fmt_tag = u16::from_le_bytes([buf[24], buf[25]]);
                    } else if buf.len() > 18 {
                        let cb = u16::from_le_bytes([buf[16], buf[17]]) as usize;
                        extradata = buf[18..(18 + cb).min(buf.len())].to_vec();
                    }
                }
                b"data" => {
                    data_range = Some((ds, de));
                }
                _ => {}
            }
            let next = ds + csize + (csize & 1);
            if next <= pos {
                break;
            }
            pos = next;
        }

        let Some((data_start, data_end)) = data_range else {
            bail!("WAV file missing data chunk");
        };
        let codec = match fmt_tag {
            0x0001 => {
                if bits_per_sample == 8 {
                    AudioCodec::PcmUnsigned8
                } else {
                    AudioCodec::PcmSignedLe {
                        bits: bits_per_sample.max(16),
                    }
                }
            }
            0x0003 => AudioCodec::PcmFloatLe {
                bits: bits_per_sample.max(32),
            },
            0x0002 => AudioCodec::AdpcmMs,
            0x0011 => AudioCodec::AdpcmIma,
            other => bail!("unsupported WAV format tag 0x{other:04X}"),
        };

        let is_adpcm = matches!(codec, AudioCodec::AdpcmMs | AudioCodec::AdpcmIma);
        let align = block_align.max(1) as u64;
        let chunk_bytes: u64 = if is_adpcm {
            align
        } else {
            let bytes_per_frame = (channels as u64 * (bits_per_sample.max(8) as u64 / 8)).max(1);
            // ~20 ms chunks
            let target_frames = (sample_rate as u64 / 50).max(256);
            (target_frames * bytes_per_frame).max(align)
        };

        let mut packets = Vec::new();
        let mut cur = data_start;
        let mut pts_ns = 0i64;
        let total_bytes = data_end.saturating_sub(data_start);
        while cur < data_end {
            let sz = (data_end - cur).min(chunk_bytes);
            if sz == 0 {
                break;
            }
            let dur_ns = if is_adpcm {
                if byte_rate > 0 {
                    ((sz as u128 * 1_000_000_000u128) / byte_rate as u128) as u64
                } else {
                    20_000_000
                }
            } else {
                let bytes_per_frame =
                    (channels as u64 * (bits_per_sample.max(8) as u64 / 8)).max(1);
                let frames = sz / bytes_per_frame;
                ((frames as u128 * 1_000_000_000u128) / sample_rate as u128) as u64
            };
            packets.push(AudioPacketEntry {
                offset: cur,
                size: sz as u32,
                pts_ns,
                duration_ns: dur_ns,
                inline: None,
            });
            pts_ns = pts_ns.saturating_add(dur_ns as i64);
            cur += sz;
        }
        let _ = total_bytes;

        let info = MediaInfo {
            container: ContainerFormat::Audio,
            duration: if pts_ns > 0 {
                Some(Duration::from_nanos(pts_ns as u64))
            } else {
                None
            },
            title: None,
            video_tracks: Vec::new(),
            audio_tracks: vec![AudioTrackInfo {
                id: 1,
                codec,
                sample_rate,
                channels,
                bits_per_sample,
                block_align,
                bit_rate: byte_rate.saturating_mul(8),
                extradata,
                language: None,
                name: None,
            }],
            subtitle_tracks: Vec::new(),
            chapters: Vec::new(),
            cover_art: None,
        };

        Ok(Self {
            reader,
            info,
            packets,
            cursor: 0,
        })
    }

    fn open_flac(mut reader: R, file_len: u64) -> Result<Self> {
        reader.seek(SeekFrom::Start(4))?;
        let mut pos = 4u64;
        let mut streaminfo = Vec::new();
        let mut sample_rate = 44_100u32;
        let mut channels = 2u16;
        let mut bits_per_sample = 16u16;
        let mut total_samples = 0u64;
        let mut max_block_size = 4096u64;
        let mut title: Option<String> = None;
        let mut cover_art: Option<Vec<u8>> = None;

        loop {
            if pos + 4 > file_len {
                break;
            }
            let mut bh = [0u8; 4];
            reader.read_exact(&mut bh)?;
            let is_last = (bh[0] & 0x80) != 0;
            let btype = bh[0] & 0x7F;
            let blen = ((bh[1] as usize) << 16) | ((bh[2] as usize) << 8) | bh[3] as usize;
            pos += 4;
            if pos + blen as u64 > file_len {
                break;
            }
            let mut body = vec![0u8; blen];
            reader.read_exact(&mut body)?;
            pos += blen as u64;

            if btype == 0 && body.len() >= 34 {
                max_block_size = u16::from_be_bytes([body[2], body[3]]).max(16) as u64;
                sample_rate = ((body[10] as u32) << 12)
                    | ((body[11] as u32) << 4)
                    | ((body[12] as u32) >> 4);
                channels = (((body[12] >> 1) & 0x07) + 1) as u16;
                bits_per_sample = ((((body[12] & 1) << 4) | (body[13] >> 4)) + 1) as u16;
                total_samples = (((body[13] & 0x0F) as u64) << 32)
                    | ((body[14] as u64) << 24)
                    | ((body[15] as u64) << 16)
                    | ((body[16] as u64) << 8)
                    | body[17] as u64;
                streaminfo = body[..34].to_vec();
            } else if btype == 4 {
                // VORBIS_COMMENT
                let (t, art) = parse_vorbis_comments(&body);
                if t.is_some() {
                    title = t;
                }
                if cover_art.is_none() && art.is_some() {
                    cover_art = art;
                }
            } else if btype == 6 && cover_art.is_none() {
                // FLAC PICTURE block
                cover_art = parse_flac_picture_block(&body);
            }
            if is_last {
                break;
            }
        }

        if streaminfo.is_empty() {
            bail!("FLAC file missing STREAMINFO metadata block");
        }

        // Scan frame boundaries (`0xFFF8` / `0xFFF9` with valid blocksize/sample-rate header bits)
        let audio_start = pos;
        let data_len = file_len.saturating_sub(audio_start) as usize;
        let mut raw = vec![0u8; data_len];
        reader.seek(SeekFrom::Start(audio_start))?;
        reader.read_exact(&mut raw)?;

        let mut offsets: Vec<usize> = Vec::new();
        let mut i = 0usize;
        while i + 6 < raw.len() {
            if raw[i] == 0xFF && (raw[i + 1] == 0xF8 || raw[i + 1] == 0xF9) {
                let bs_code = raw[i + 2] >> 4;
                let sr_code = raw[i + 2] & 0x0F;
                let ch_code = raw[i + 3] >> 4;
                let res = raw[i + 3] & 0x01;
                if bs_code != 0 && sr_code != 15 && ch_code <= 10 && res == 0 {
                    // Verify CRC-8 over FLAC frame header (minimal false-positive filter)
                    if flac_header_crc_ok(&raw[i..]) {
                        offsets.push(i);
                        i += 16;
                        continue;
                    }
                }
            }
            i += 1;
        }
        if offsets.is_empty() {
            offsets.push(0);
        }

        let sr = sample_rate.max(8000);
        let default_dur_ns = ((max_block_size as u128 * 1_000_000_000u128) / sr as u128) as u64;
        let total_dur_ns = if total_samples > 0 {
            ((total_samples as u128 * 1_000_000_000u128) / sr as u128) as u64
        } else {
            default_dur_ns * offsets.len() as u64
        };
        let per_pkt_ns = if !offsets.is_empty() {
            (total_dur_ns / offsets.len() as u64).max(1)
        } else {
            default_dur_ns
        };

        let mut packets = Vec::with_capacity(offsets.len());
        for (idx, &start) in offsets.iter().enumerate() {
            let end = offsets.get(idx + 1).copied().unwrap_or(raw.len());
            if end > start {
                packets.push(AudioPacketEntry {
                    offset: audio_start + start as u64,
                    size: (end - start) as u32,
                    pts_ns: (idx as u64 * per_pkt_ns) as i64,
                    duration_ns: per_pkt_ns,
                    inline: None,
                });
            }
        }

        let info = MediaInfo {
            container: ContainerFormat::Audio,
            duration: if total_dur_ns > 0 {
                Some(Duration::from_nanos(total_dur_ns))
            } else {
                None
            },
            title,
            video_tracks: Vec::new(),
            audio_tracks: vec![AudioTrackInfo {
                id: 1,
                codec: AudioCodec::Flac,
                sample_rate: sr,
                channels,
                bits_per_sample,
                block_align: 0,
                bit_rate: 0,
                extradata: streaminfo,
                language: None,
                name: None,
            }],
            subtitle_tracks: Vec::new(),
            chapters: Vec::new(),
            cover_art,
        };

        Ok(Self {
            reader,
            info,
            packets,
            cursor: 0,
        })
    }

    fn open_mp3_or_aac(mut reader: R, file_len: u64) -> Result<Self> {
        let mut id3 = [0u8; 10];
        reader.read_exact(&mut id3)?;
        let ver_major = id3[3];
        let tag_size = (((id3[6] & 0x7F) as u64) << 21)
            | (((id3[7] & 0x7F) as u64) << 14)
            | (((id3[8] & 0x7F) as u64) << 7)
            | ((id3[9] & 0x7F) as u64);
        let start = (10 + tag_size).min(file_len);
        let (title, cover_art) = if tag_size > 0 && tag_size <= 16 * 1024 * 1024 {
            let mut tag_bytes = vec![0u8; tag_size as usize];
            if reader.read_exact(&mut tag_bytes).is_ok() {
                parse_id3v2(&tag_bytes, ver_major)
            } else {
                (None, None)
            }
        } else {
            (None, None)
        };
        reader.seek(SeekFrom::Start(start))?;
        let mut probe = [0u8; 4];
        let _ = reader.read(&mut probe)?;
        let mut demux = if probe[0] == 0xFF && (probe[1] & 0xF6) == 0xF0 {
            Self::open_adts_aac(reader, file_len, start)?
        } else {
            Self::open_mp3(reader, file_len, start)?
        };
        if demux.info.title.is_none() {
            demux.info.title = title;
        }
        if demux.info.cover_art.is_none() {
            demux.info.cover_art = cover_art;
        }
        Ok(demux)
    }

    fn open_mp3(mut reader: R, file_len: u64, start: u64) -> Result<Self> {
        reader.seek(SeekFrom::Start(start))?;
        let mut raw = vec![0u8; file_len.saturating_sub(start) as usize];
        reader.read_exact(&mut raw)?;

        let mut packets = Vec::new();
        let mut sample_rate = 44_100u32;
        let mut channels = 2u16;
        let mut codec = AudioCodec::Mp3;
        let mut pts_ns = 0i64;
        let mut i = 0usize;
        while i + 4 <= raw.len() {
            if let Some((sr, ch, flen, spf, layer)) = parse_mpeg_hdr(&raw[i..i + 4]) {
                if flen >= 4 && i + flen <= raw.len() {
                    if packets.is_empty() {
                        sample_rate = sr;
                        channels = ch;
                        codec = match layer {
                            3 => AudioCodec::Mp1,
                            2 => AudioCodec::Mp2,
                            _ => AudioCodec::Mp3,
                        };
                    }
                    let dur_ns = ((spf as u128 * 1_000_000_000u128) / sr as u128) as u64;
                    packets.push(AudioPacketEntry {
                        offset: start + i as u64,
                        size: flen as u32,
                        pts_ns,
                        duration_ns: dur_ns,
                        inline: None,
                    });
                    pts_ns += dur_ns as i64;
                    i += flen;
                    continue;
                }
            }
            i += 1;
        }
        if packets.is_empty() {
            bail!("no valid MPEG audio frames found");
        }

        let info = MediaInfo {
            container: ContainerFormat::Audio,
            duration: Some(Duration::from_nanos(pts_ns.max(0) as u64)),
            title: None,
            video_tracks: Vec::new(),
            audio_tracks: vec![AudioTrackInfo {
                id: 1,
                codec,
                sample_rate,
                channels,
                bits_per_sample: 16,
                block_align: 0,
                bit_rate: 0,
                extradata: Vec::new(),
                language: None,
                name: None,
            }],
            subtitle_tracks: Vec::new(),
            chapters: Vec::new(),
            cover_art: None,
        };

        Ok(Self {
            reader,
            info,
            packets,
            cursor: 0,
        })
    }

    fn open_adts_aac(mut reader: R, file_len: u64, start: u64) -> Result<Self> {
        const SRS: [u32; 13] = [
            96_000, 88_200, 64_000, 48_000, 44_100, 32_000, 24_000, 22_050, 16_000, 12_000, 11_025,
            8_000, 7_350,
        ];
        reader.seek(SeekFrom::Start(start))?;
        let mut raw = vec![0u8; file_len.saturating_sub(start) as usize];
        reader.read_exact(&mut raw)?;

        let mut packets = Vec::new();
        let mut sample_rate = 48_000u32;
        let mut channels = 2u16;
        let mut asc = Vec::new();
        let mut pts_ns = 0i64;
        let mut i = 0usize;
        while i + 7 <= raw.len() {
            if raw[i] == 0xFF && (raw[i + 1] & 0xF6) == 0xF0 {
                let no_crc = (raw[i + 1] & 1) != 0;
                let hdr_len = if no_crc { 7 } else { 9 };
                let flen = (((raw[i + 3] & 3) as usize) << 11)
                    | ((raw[i + 4] as usize) << 3)
                    | ((raw[i + 5] >> 5) as usize);
                if flen > hdr_len && i + flen <= raw.len() {
                    if asc.is_empty() {
                        let obj = ((raw[i + 2] >> 6) & 3) + 1;
                        let sr_idx = (raw[i + 2] >> 2) & 0x0F;
                        let ch = (((raw[i + 2] & 1) << 2) | (raw[i + 3] >> 6)) as u16;
                        sample_rate = SRS.get(sr_idx as usize).copied().unwrap_or(48_000);
                        channels = ch.max(1);
                        asc = vec![
                            (obj << 3) | (sr_idx >> 1),
                            ((sr_idx & 1) << 7) | ((channels as u8) << 3),
                        ];
                    }
                    let dur_ns = (1024u128 * 1_000_000_000u128 / sample_rate as u128) as u64;
                    packets.push(AudioPacketEntry {
                        offset: start + (i + hdr_len) as u64,
                        size: (flen - hdr_len) as u32,
                        pts_ns,
                        duration_ns: dur_ns,
                        inline: None,
                    });
                    pts_ns += dur_ns as i64;
                    i += flen;
                    continue;
                }
            }
            i += 1;
        }
        if packets.is_empty() {
            bail!("no valid ADTS AAC frames found");
        }

        let info = MediaInfo {
            container: ContainerFormat::Audio,
            duration: Some(Duration::from_nanos(pts_ns.max(0) as u64)),
            title: None,
            video_tracks: Vec::new(),
            audio_tracks: vec![AudioTrackInfo {
                id: 1,
                codec: AudioCodec::Aac,
                sample_rate,
                channels,
                bits_per_sample: 16,
                block_align: 0,
                bit_rate: 0,
                extradata: asc,
                language: None,
                name: None,
            }],
            subtitle_tracks: Vec::new(),
            chapters: Vec::new(),
            cover_art: None,
        };

        Ok(Self {
            reader,
            info,
            packets,
            cursor: 0,
        })
    }

    fn open_dts(mut reader: R, file_len: u64) -> Result<Self> {
        let mut raw = vec![0u8; file_len as usize];
        reader.read_exact(&mut raw)?;

        let mut packets = Vec::new();
        let mut sample_rate = 48_000u32;
        let mut channels = 6u16;
        let mut pts_ns = 0i64;
        let mut pos = 0usize;

        while pos + 16 <= raw.len() {
            let Some(m) = oxideav_dts::find_next_sync(&raw, pos) else {
                break;
            };
            let slice = &raw[m.offset..];
            let hdr_res = match m.encoding {
                oxideav_dts::SyncWordEncoding::RawBigEndian => {
                    oxideav_dts::parse_frame_header(slice)
                        .map(|h| (h.frame_size_bytes as usize, h))
                }
                oxideav_dts::SyncWordEncoding::RawLittleEndian => {
                    let mut tmp = slice[..slice.len().min(32)].to_vec();
                    for p in tmp.chunks_exact_mut(2) {
                        p.swap(0, 1);
                    }
                    oxideav_dts::parse_frame_header(&tmp)
                        .map(|h| (h.frame_size_bytes as usize, h))
                }
                _ => {
                    if let Some(ord) = oxideav_dts::FourteenBitByteOrder::from_sync(m.encoding) {
                        oxideav_dts::unpack_14bit_to_16bit(&slice[..slice.len().min(64)], ord)
                            .and_then(|u| oxideav_dts::parse_frame_header(&u))
                            .map(|h| (h.frame_size_container_bytes(m.encoding) as usize, h))
                    } else {
                        break;
                    }
                }
            };
            let Ok((flen, hdr)) = hdr_res else {
                pos = m.offset + 4;
                continue;
            };
            if flen < 16 || m.offset + flen > raw.len() {
                break;
            }
            if packets.is_empty() {
                sample_rate = hdr.sample_rate_hz().unwrap_or(48_000);
                let lfe = if hdr.lfe.is_present() { 1 } else { 0 };
                channels = (hdr.channel_count().unwrap_or(2) as u16) + lfe;
            }
            let samples_per_frame = (hdr.blocks_per_frame as u64 + 1) * 32;
            let dur_ns =
                ((samples_per_frame as u128 * 1_000_000_000u128) / sample_rate as u128) as u64;
            packets.push(AudioPacketEntry {
                offset: m.offset as u64,
                size: flen as u32,
                pts_ns,
                duration_ns: dur_ns,
                inline: None,
            });
            pts_ns += dur_ns as i64;
            pos = m.offset + flen;
        }
        if packets.is_empty() {
            bail!("no valid DTS Core frames found");
        }

        let info = MediaInfo {
            container: ContainerFormat::Audio,
            duration: Some(Duration::from_nanos(pts_ns.max(0) as u64)),
            title: None,
            video_tracks: Vec::new(),
            audio_tracks: vec![AudioTrackInfo {
                id: 1,
                codec: AudioCodec::Dts,
                sample_rate,
                channels,
                bits_per_sample: 24,
                block_align: 0,
                bit_rate: 0,
                extradata: Vec::new(),
                language: None,
                name: None,
            }],
            subtitle_tracks: Vec::new(),
            chapters: Vec::new(),
            cover_art: None,
        };

        Ok(Self {
            reader,
            info,
            packets,
            cursor: 0,
        })
    }

    fn open_ac3(mut reader: R, file_len: u64) -> Result<Self> {
        let mut raw = vec![0u8; file_len as usize];
        reader.read_exact(&mut raw)?;

        let mut packets = Vec::new();
        let mut sample_rate = 48_000u32;
        let mut channels = 2u16;
        let mut is_eac3 = false;
        let mut pts_ns = 0i64;
        let mut i = 0usize;
        while i + 7 <= raw.len() {
            if raw[i] == 0x0B && raw[i + 1] == 0x77 {
                let bsid = (raw[i + 5] >> 3) & 0x1F;
                if bsid <= 10 {
                    // Classic AC-3
                    let fscod = (raw[i + 4] >> 6) & 3;
                    let frmsizecod = (raw[i + 4] & 0x3F) as usize;
                    if let Some((sr, flen)) = ac3_frame_size(fscod, frmsizecod) {
                        if i + flen <= raw.len() {
                            if packets.is_empty() {
                                sample_rate = sr;
                                let acmod = (raw[i + 6] >> 5) & 7;
                                channels = match acmod {
                                    1 => 1,
                                    0 | 2 => 2,
                                    3 | 4 => 3,
                                    5 | 6 => 4,
                                    _ => 6,
                                };
                            }
                            let dur_ns = (1536u128 * 1_000_000_000u128 / sr as u128) as u64;
                            packets.push(AudioPacketEntry {
                                offset: i as u64,
                                size: flen as u32,
                                pts_ns,
                                duration_ns: dur_ns,
                                inline: None,
                            });
                            pts_ns += dur_ns as i64;
                            i += flen;
                            continue;
                        }
                    }
                } else {
                    // E-AC-3
                    let frmsiz = ((((raw[i + 2] & 0x07) as usize) << 8) | raw[i + 3] as usize) + 1;
                    let flen = frmsiz * 2;
                    if flen >= 8 && i + flen <= raw.len() {
                        if packets.is_empty() {
                            is_eac3 = true;
                            let fscod = (raw[i + 4] >> 6) & 3;
                            sample_rate = match fscod {
                                0 => 48_000,
                                1 => 44_100,
                                2 => 32_000,
                                _ => 48_000,
                            };
                            channels = 6;
                        }
                        let dur_ns = (1536u128 * 1_000_000_000u128 / sample_rate as u128) as u64;
                        packets.push(AudioPacketEntry {
                            offset: i as u64,
                            size: flen as u32,
                            pts_ns,
                            duration_ns: dur_ns,
                            inline: None,
                        });
                        pts_ns += dur_ns as i64;
                        i += flen;
                        continue;
                    }
                }
            }
            i += 1;
        }
        if packets.is_empty() {
            bail!("no valid AC-3 / E-AC-3 frames found");
        }

        let info = MediaInfo {
            container: ContainerFormat::Audio,
            duration: Some(Duration::from_nanos(pts_ns.max(0) as u64)),
            title: None,
            video_tracks: Vec::new(),
            audio_tracks: vec![AudioTrackInfo {
                id: 1,
                codec: if is_eac3 { AudioCodec::Eac3 } else { AudioCodec::Ac3 },
                sample_rate,
                channels,
                bits_per_sample: 16,
                block_align: 0,
                bit_rate: 0,
                extradata: Vec::new(),
                language: None,
                name: None,
            }],
            subtitle_tracks: Vec::new(),
            chapters: Vec::new(),
            cover_art: None,
        };

        Ok(Self {
            reader,
            info,
            packets,
            cursor: 0,
        })
    }

    fn open_ogg(mut reader: R, file_len: u64) -> Result<Self> {
        let mut raw = vec![0u8; file_len as usize];
        reader.read_exact(&mut raw)?;

        // Parse OggS pages into `(packet_bytes, granule_pos)` for the first logical bitstream
        let mut target_serial: Option<u32> = None;
        let mut ogg_packets: Vec<(Vec<u8>, u64)> = Vec::new();
        let mut cur_pkt: Vec<u8> = Vec::new();
        let mut pos = 0usize;

        while pos + 27 <= raw.len() {
            if &raw[pos..pos + 4] != b"OggS" {
                pos += 1;
                continue;
            }
            let granule = u64::from_le_bytes([
                raw[pos + 6],
                raw[pos + 7],
                raw[pos + 8],
                raw[pos + 9],
                raw[pos + 10],
                raw[pos + 11],
                raw[pos + 12],
                raw[pos + 13],
            ]);
            let serial = u32::from_le_bytes([
                raw[pos + 14],
                raw[pos + 15],
                raw[pos + 16],
                raw[pos + 17],
            ]);
            let num_segs = raw[pos + 26] as usize;
            if pos + 27 + num_segs > raw.len() {
                break;
            }
            let lacing = &raw[pos + 27..pos + 27 + num_segs];
            let body_start = pos + 27 + num_segs;
            let body_len: usize = lacing.iter().map(|&l| l as usize).sum();
            let body_end = body_start + body_len;
            if body_end > raw.len() {
                break;
            }

            if target_serial.is_none() {
                target_serial = Some(serial);
            }
            if target_serial == Some(serial) {
                let mut seg_off = body_start;
                for &seg_len in lacing {
                    let len = seg_len as usize;
                    cur_pkt.extend_from_slice(&raw[seg_off..seg_off + len]);
                    seg_off += len;
                    if seg_len < 255 {
                        ogg_packets.push((std::mem::take(&mut cur_pkt), granule));
                    }
                }
            }
            pos = body_end;
        }

        if ogg_packets.is_empty() {
            bail!("Ogg file contains no packets");
        }

        let first = &ogg_packets[0].0;
        let (codec, sample_rate, channels, extradata, skip_headers, title, cover_art) =
            if first.starts_with(b"OpusHead") && first.len() >= 19 {
                let ch = first[9] as u16;
                let (title, art) = ogg_packets
                    .get(1)
                    .filter(|(p, _)| p.starts_with(b"OpusTags"))
                    .map(|(p, _)| parse_vorbis_comments(&p[8..]))
                    .unwrap_or((None, None));
                (AudioCodec::Opus, 48_000u32, ch.max(1), first.clone(), 2usize, title, art)
            } else if first.starts_with(b"\x01vorbis") && first.len() >= 16 && ogg_packets.len() >= 3
            {
                let ch = first[11] as u16;
                let sr = u32::from_le_bytes([first[12], first[13], first[14], first[15]]);
                let (title, art) = ogg_packets
                    .get(1)
                    .filter(|(p, _)| p.starts_with(b"\x03vorbis"))
                    .map(|(p, _)| parse_vorbis_comments(&p[7..]))
                    .unwrap_or((None, None));
                // Pack 3 Vorbis headers using Matroska Xiph lacing (what Symphonia expects)
                let mut extra = vec![2u8];
                for hdr in [&ogg_packets[0].0, &ogg_packets[1].0] {
                    let mut rem = hdr.len();
                    while rem >= 255 {
                        extra.push(255);
                        rem -= 255;
                    }
                    extra.push(rem as u8);
                }
                extra.extend_from_slice(&ogg_packets[0].0);
                extra.extend_from_slice(&ogg_packets[1].0);
                extra.extend_from_slice(&ogg_packets[2].0);
                (AudioCodec::Vorbis, sr.max(8000), ch.max(1), extra, 3usize, title, art)
            } else {
                bail!("unsupported Ogg audio codec (expected Opus or Vorbis)");
            };

        let max_granule = ogg_packets
            .iter()
            .filter_map(|&(_, g)| if g != u64::MAX { Some(g) } else { None })
            .max()
            .unwrap_or(0);
        let total_dur_ns = ((max_granule as u128 * 1_000_000_000u128) / sample_rate as u128) as u64;

        let audio_pkts = &ogg_packets[skip_headers.min(ogg_packets.len())..];
        let mut packets = Vec::with_capacity(audio_pkts.len());
        let step_ns = if !audio_pkts.is_empty() && total_dur_ns > 0 {
            total_dur_ns / audio_pkts.len() as u64
        } else {
            20_000_000
        };
        for (idx, (data, _)) in audio_pkts.iter().enumerate() {
            packets.push(AudioPacketEntry {
                offset: 0,
                size: data.len() as u32,
                pts_ns: (idx as u64 * step_ns) as i64,
                duration_ns: step_ns,
                inline: Some(data.clone()),
            });
        }

        let info = MediaInfo {
            container: ContainerFormat::Audio,
            duration: if total_dur_ns > 0 {
                Some(Duration::from_nanos(total_dur_ns))
            } else {
                None
            },
            title,
            video_tracks: Vec::new(),
            audio_tracks: vec![AudioTrackInfo {
                id: 1,
                codec,
                sample_rate,
                channels,
                bits_per_sample: 16,
                block_align: 0,
                bit_rate: 0,
                extradata,
                language: None,
                name: None,
            }],
            subtitle_tracks: Vec::new(),
            chapters: Vec::new(),
            cover_art,
        };

        Ok(Self {
            reader,
            info,
            packets,
            cursor: 0,
        })
    }
}

impl<R: Read + Seek + Send> Demuxer for AudioFileDemuxer<R> {
    fn info(&self) -> &MediaInfo {
        &self.info
    }

    fn next_packet(&mut self) -> Result<Option<Packet>> {
        if self.cursor >= self.packets.len() {
            return Ok(None);
        }
        let p = &self.packets[self.cursor];
        self.cursor += 1;
        let data = if let Some(ref buf) = p.inline {
            buf.clone()
        } else {
            self.reader.seek(SeekFrom::Start(p.offset))?;
            let mut buf = vec![0u8; p.size as usize];
            self.reader.read_exact(&mut buf)?;
            buf
        };
        Ok(Some(Packet {
            track_id: 1,
            kind: TrackKind::Audio,
            pts_ns: p.pts_ns,
            dts_ns: p.pts_ns,
            duration_ns: p.duration_ns,
            is_keyframe: true,
            data,
        }))
    }

    fn seek(&mut self, timestamp_ns: i64) -> Result<()> {
        let target = timestamp_ns.max(0);
        self.cursor = self
            .packets
            .partition_point(|p| p.pts_ns < target)
            .saturating_sub(1);
        Ok(())
    }
}

fn parse_vorbis_comments(data: &[u8]) -> (Option<String>, Option<Vec<u8>>) {
    let mut title = None;
    let mut cover = None;
    if data.len() < 8 {
        return (title, cover);
    }
    let vendor_len = u32::from_le_bytes([data[0], data[1], data[2], data[3]]) as usize;
    let mut pos = 4 + vendor_len;
    if pos + 4 > data.len() {
        return (title, cover);
    }
    let count = u32::from_le_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]) as usize;
    pos += 4;
    for _ in 0..count.min(256) {
        if pos + 4 > data.len() {
            break;
        }
        let len = u32::from_le_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]) as usize;
        pos += 4;
        if pos + len > data.len() {
            break;
        }
        let s = String::from_utf8_lossy(&data[pos..pos + len]);
        if let Some((k, v)) = s.split_once('=') {
            if k.eq_ignore_ascii_case("TITLE") && title.is_none() && !v.trim().is_empty() {
                title = Some(v.trim().to_string());
            } else if k.eq_ignore_ascii_case("METADATA_BLOCK_PICTURE") && cover.is_none() {
                if let Some(decoded) = decode_base64(v.trim().as_bytes()) {
                    cover = parse_flac_picture_block(&decoded);
                }
            }
        }
        pos += len;
    }
    (title, cover)
}

fn parse_flac_picture_block(b: &[u8]) -> Option<Vec<u8>> {
    // type(4) + mime_len(4) + mime + desc_len(4) + desc + w(4)+h(4)+depth(4)+colors(4) + data_len(4) + data
    if b.len() < 32 {
        return None;
    }
    let mime_len = u32::from_be_bytes([b[4], b[5], b[6], b[7]]) as usize;
    let mut pos = 8usize.checked_add(mime_len)?;
    if pos + 4 > b.len() {
        return None;
    }
    let desc_len = u32::from_be_bytes([b[pos], b[pos + 1], b[pos + 2], b[pos + 3]]) as usize;
    pos = pos.checked_add(4 + desc_len + 16)?;
    if pos + 4 > b.len() {
        return None;
    }
    let data_len = u32::from_be_bytes([b[pos], b[pos + 1], b[pos + 2], b[pos + 3]]) as usize;
    pos += 4;
    if data_len < 16 || data_len > 16 * 1024 * 1024 || pos + data_len > b.len() {
        return None;
    }
    Some(b[pos..pos + data_len].to_vec())
}

fn parse_id3v2(tag: &[u8], ver_major: u8) -> (Option<String>, Option<Vec<u8>>) {
    let mut title = None;
    let mut cover = None;
    if ver_major < 3 {
        return (title, cover);
    }
    let mut pos = 0usize;
    while pos + 10 <= tag.len() {
        let fid = &tag[pos..pos + 4];
        if fid[0] == 0 {
            break;
        }
        let fsize = if ver_major >= 4 {
            (((tag[pos + 4] & 0x7F) as usize) << 21)
                | (((tag[pos + 5] & 0x7F) as usize) << 14)
                | (((tag[pos + 6] & 0x7F) as usize) << 7)
                | ((tag[pos + 7] & 0x7F) as usize)
        } else {
            u32::from_be_bytes([tag[pos + 4], tag[pos + 5], tag[pos + 6], tag[pos + 7]]) as usize
        };
        pos += 10;
        if fsize == 0 || pos + fsize > tag.len() {
            break;
        }
        let body = &tag[pos..pos + fsize];
        pos += fsize;

        if fid == b"TIT2" && title.is_none() && body.len() >= 2 {
            let enc = body[0];
            let txt = decode_id3_text(enc, &body[1..]);
            let t = txt.trim_matches('\0').trim().to_string();
            if !t.is_empty() {
                title = Some(t);
            }
        } else if fid == b"APIC" && cover.is_none() && body.len() > 16 {
            let enc = body[0];
            // Null-terminated MIME string (always Latin-1)
            if let Some(mime_end) = body[1..].iter().position(|&b| b == 0) {
                let after_type = 1 + mime_end + 1 + 1; // +nul +picture_type(1)
                if after_type < body.len() {
                    let desc = &body[after_type..];
                    let img_off = if enc == 1 || enc == 2 {
                        // UTF-16 double-null terminator
                        let mut k = 0;
                        while k + 1 < desc.len() && !(desc[k] == 0 && desc[k + 1] == 0) {
                            k += 2;
                        }
                        after_type + (k + 2).min(desc.len())
                    } else {
                        desc.iter()
                            .position(|&b| b == 0)
                            .map(|k| after_type + k + 1)
                            .unwrap_or(body.len())
                    };
                    if img_off + 16 < body.len() {
                        cover = Some(body[img_off..].to_vec());
                    }
                }
            }
        }
    }
    (title, cover)
}

fn decode_id3_text(enc: u8, bytes: &[u8]) -> String {
    match enc {
        1 => {
            if bytes.starts_with(&[0xFF, 0xFE]) {
                let u16s: Vec<u16> = bytes[2..]
                    .chunks_exact(2)
                    .map(|c| u16::from_le_bytes([c[0], c[1]]))
                    .collect();
                String::from_utf16_lossy(&u16s)
            } else if bytes.starts_with(&[0xFE, 0xFF]) {
                let u16s: Vec<u16> = bytes[2..]
                    .chunks_exact(2)
                    .map(|c| u16::from_be_bytes([c[0], c[1]]))
                    .collect();
                String::from_utf16_lossy(&u16s)
            } else {
                String::from_utf8_lossy(bytes).to_string()
            }
        }
        2 => {
            let u16s: Vec<u16> = bytes
                .chunks_exact(2)
                .map(|c| u16::from_be_bytes([c[0], c[1]]))
                .collect();
            String::from_utf16_lossy(&u16s)
        }
        _ => String::from_utf8_lossy(bytes).to_string(),
    }
}

fn decode_base64(input: &[u8]) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity((input.len() * 3) / 4);
    let mut buf = 0u32;
    let mut bits = 0u32;
    for &c in input {
        if c == b'=' || c.is_ascii_whitespace() {
            continue;
        }
        let val = match c {
            b'A'..=b'Z' => (c - b'A') as u32,
            b'a'..=b'z' => (c - b'a' + 26) as u32,
            b'0'..=b'9' => (c - b'0' + 52) as u32,
            b'+' => 62,
            b'/' => 63,
            _ => return None,
        };
        buf = (buf << 6) | val;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buf >> bits) & 0xFF) as u8);
        }
    }
    Some(out)
}

fn flac_header_crc_ok(hdr: &[u8]) -> bool {
    if hdr.len() < 7 {
        return false;
    }
    let mut pos = 4usize;
    // Skip UTF-8 coded frame/sample number
    let lead = hdr[pos];
    let extra = if lead < 0x80 {
        0
    } else if (lead & 0xE0) == 0xC0 {
        1
    } else if (lead & 0xF0) == 0xE0 {
        2
    } else if (lead & 0xF8) == 0xF0 {
        3
    } else if (lead & 0xFC) == 0xF8 {
        4
    } else if (lead & 0xFE) == 0xFC {
        5
    } else if lead == 0xFE {
        6
    } else {
        return false;
    };
    pos += 1 + extra;
    let bs_code = hdr[2] >> 4;
    if bs_code == 6 {
        pos += 1;
    } else if bs_code == 7 {
        pos += 2;
    }
    let sr_code = hdr[2] & 0x0F;
    if sr_code == 12 {
        pos += 1;
    } else if sr_code == 13 || sr_code == 14 {
        pos += 2;
    }
    if pos >= hdr.len() {
        return false;
    }
    let mut crc = 0u8;
    for &b in &hdr[..pos] {
        crc ^= b;
        for _ in 0..8 {
            crc = if (crc & 0x80) != 0 {
                (crc << 1) ^ 0x07
            } else {
                crc << 1
            };
        }
    }
    crc == hdr[pos]
}

fn parse_mpeg_hdr(h: &[u8]) -> Option<(u32, u16, usize, u32, u8)> {
    if h.len() < 4 || h[0] != 0xFF || (h[1] & 0xE0) != 0xE0 {
        return None;
    }
    let ver = (h[1] >> 3) & 3;
    let layer = (h[1] >> 1) & 3;
    let br_idx = ((h[2] >> 4) & 0x0F) as usize;
    let sr_idx = ((h[2] >> 2) & 3) as usize;
    let pad = ((h[2] >> 1) & 1) as usize;
    let mode = (h[3] >> 6) & 3;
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
    let kbps: usize = match (ver == 3, layer) {
        (true, 3) => [0, 32, 64, 96, 128, 160, 192, 224, 256, 288, 320, 352, 384, 416, 448][br_idx],
        (true, 2) => [0, 32, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384][br_idx],
        (true, 1) => [0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320][br_idx],
        (false, 3) => [0, 32, 48, 56, 64, 80, 96, 112, 128, 144, 160, 176, 192, 224, 256][br_idx],
        (false, 1 | 2) => [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160][br_idx],
        _ => return None,
    };
    let (flen, spf) = if layer == 3 {
        ((12 * kbps * 1000 / sr as usize + pad) * 4, 384u32)
    } else if ver == 3 || layer == 2 {
        (144 * kbps * 1000 / sr as usize + pad, 1152u32)
    } else {
        (72 * kbps * 1000 / sr as usize + pad, 576u32)
    };
    let ch = if mode == 3 { 1 } else { 2 };
    Some((sr, ch, flen, spf, layer))
}

pub(crate) fn ac3_frame_size(fscod: u8, frmsizecod: usize) -> Option<(u32, usize)> {
    const WORDS_48: [usize; 38] = [
        64, 64, 80, 80, 96, 96, 112, 112, 128, 128, 160, 160, 192, 192, 224, 224, 256, 256, 320,
        320, 384, 384, 448, 448, 512, 512, 640, 640, 768, 768, 896, 896, 1024, 1024, 1152, 1152,
        1280, 1280,
    ];
    const WORDS_44: [usize; 38] = [
        69, 70, 87, 88, 104, 105, 121, 122, 139, 140, 174, 175, 208, 209, 243, 244, 278, 279, 348,
        349, 417, 418, 487, 488, 557, 558, 696, 697, 835, 836, 975, 976, 1114, 1115, 1253, 1254,
        1393, 1394,
    ];
    const WORDS_32: [usize; 38] = [
        96, 96, 120, 120, 144, 144, 168, 168, 192, 192, 240, 240, 288, 288, 336, 336, 384, 384,
        480, 480, 576, 576, 672, 672, 768, 768, 960, 960, 1152, 1152, 1344, 1344, 1536, 1536, 1728,
        1728, 1920, 1920,
    ];
    if frmsizecod >= 38 {
        return None;
    }
    match fscod {
        0 => Some((48_000, WORDS_48[frmsizecod] * 2)),
        1 => Some((44_100, WORDS_44[frmsizecod] * 2)),
        2 => Some((32_000, WORDS_32[frmsizecod] * 2)),
        _ => None,
    }
}
