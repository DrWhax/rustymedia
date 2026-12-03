//! Pure-Rust audio decoding (`symphonia` + `symphonia-opus` + `wmv-decoder::wma`),
//! resampling/channel mixing, and `cpal` audio output with audio-master A/V clock.

use crate::demux::{AudioCodec, AudioTrackInfo, Packet};
use anyhow::{Result, anyhow, bail};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use symphonia::core::audio::{Channels, Position};
use symphonia::core::codecs::audio::well_known::{
    CODEC_ID_AAC, CODEC_ID_ALAC, CODEC_ID_FLAC, CODEC_ID_MP1, CODEC_ID_MP2, CODEC_ID_MP3,
    CODEC_ID_OPUS, CODEC_ID_PCM_F32LE, CODEC_ID_PCM_S16LE, CODEC_ID_PCM_S24LE, CODEC_ID_PCM_S32LE,
    CODEC_ID_VORBIS,
};
use symphonia::core::codecs::audio::{
    AudioCodecParameters, AudioDecoder as SymphoniaAudioDecoder, AudioDecoderOptions,
};
use symphonia::core::codecs::registry::CodecRegistry;
use symphonia::core::common::Tier;
use symphonia::core::packet::PacketRef;
use symphonia::core::units::{Duration as SymDuration, Timestamp};
use symphonia_opus::OpusDecoder;
use wmv_decoder::asf::AudioStreamInfo as WmvAudioInfo;
use wmv_decoder::wma::WmaDecoder;

#[derive(Debug, Clone)]
pub struct AudioChunk {
    pub pts_ns: i64,
    pub sample_rate: u32,
    pub channels: u16,
    /// Interleaved `f32` PCM samples in [-1.0, 1.0].
    pub samples: Vec<f32>,
}

pub trait AudioDecoder: Send {
    fn decode(&mut self, packet: &Packet) -> Result<Option<AudioChunk>>;
    fn reset(&mut self);
    fn codec_name(&self) -> String;
}

fn build_codec_registry() -> CodecRegistry {
    let mut reg = CodecRegistry::new();
    symphonia::default::register_enabled_codecs(&mut reg);
    reg.register_audio_decoder_at_tier::<OpusDecoder>(Tier::Fallback);
    reg
}

pub fn create_audio_decoder(track: &AudioTrackInfo) -> Result<Box<dyn AudioDecoder>> {
    match track.codec {
        AudioCodec::WmaV1 | AudioCodec::WmaV2 | AudioCodec::WmaPro => {
            Ok(Box::new(WmaAudioDecoder::new(track)?))
        }
        AudioCodec::Ac3 | AudioCodec::Eac3 => Ok(Box::new(Ac3AudioDecoder::new(track)?)),
        AudioCodec::Dts => Ok(Box::new(DtsAudioDecoder::new(track))),
        AudioCodec::PcmSignedBe { bits } => Ok(Box::new(PcmBeAudioDecoder {
            bits: bits.max(16),
            sample_rate: track.sample_rate.max(8000),
            channels: track.channels.max(1),
        })),
        AudioCodec::PcmUnsigned8 => Ok(Box::new(PcmU8AudioDecoder {
            sample_rate: track.sample_rate.max(8000),
            channels: track.channels.max(1),
        })),
        AudioCodec::BlurayLpcm => Ok(Box::new(BlurayLpcmDecoder)),
        AudioCodec::AdpcmMs | AudioCodec::AdpcmIma => Ok(Box::new(AdpcmAudioDecoder::new(track))),
        _ => Ok(Box::new(SymphoniaAudio::new(track)?)),
    }
}

struct SymphoniaAudio {
    decoder: Box<dyn SymphoniaAudioDecoder>,
    codec_label: String,
    fallback_rate: u32,
    fallback_channels: u16,
}

impl SymphoniaAudio {
    fn new(track: &AudioTrackInfo) -> Result<Self> {
        let codec_id = match track.codec {
            AudioCodec::Aac => CODEC_ID_AAC,
            AudioCodec::Opus => CODEC_ID_OPUS,
            AudioCodec::Vorbis => CODEC_ID_VORBIS,
            AudioCodec::Mp3 => CODEC_ID_MP3,
            AudioCodec::Mp2 => CODEC_ID_MP2,
            AudioCodec::Mp1 => CODEC_ID_MP1,
            AudioCodec::Flac => CODEC_ID_FLAC,
            AudioCodec::Alac => CODEC_ID_ALAC,
            AudioCodec::PcmSignedLe { bits: 16 } => CODEC_ID_PCM_S16LE,
            AudioCodec::PcmSignedLe { bits: 24 } => CODEC_ID_PCM_S24LE,
            AudioCodec::PcmSignedLe { bits: 32 } => CODEC_ID_PCM_S32LE,
            AudioCodec::PcmSignedLe { .. } => CODEC_ID_PCM_S16LE,
            AudioCodec::PcmFloatLe { .. } => CODEC_ID_PCM_F32LE,
            ref other => bail!("unsupported audio codec: {other}"),
        };

        let mut params = AudioCodecParameters::new();
        params.for_codec(codec_id);
        if track.sample_rate > 0 {
            params.with_sample_rate(track.sample_rate);
        }
        if track.channels > 0 {
            let ch = Position::from_count(track.channels as u32)
                .map(Channels::Positioned)
                .unwrap_or(Channels::Discrete(track.channels));
            params.with_channels(ch);
        }
        if track.bits_per_sample > 0 {
            params.with_bits_per_sample(track.bits_per_sample as u32);
        }

        // Prepare extradata (e.g., synthesize default OpusHead if missing)
        let extra = if !track.extradata.is_empty() {
            Some(track.extradata.clone())
        } else if track.codec == AudioCodec::Opus {
            Some(default_opus_head(track.channels.max(2) as u8))
        } else {
            None
        };
        if let Some(ex) = extra {
            params.with_extra_data(ex.into_boxed_slice());
        }

        let reg = build_codec_registry();
        let decoder = reg
            .make_audio_decoder(&params, &AudioDecoderOptions::default())
            .map_err(|e| anyhow!("failed creating Symphonia decoder for {}: {e}", track.codec))?;

        Ok(Self {
            decoder,
            codec_label: format!("Symphonia ({})", track.codec),
            fallback_rate: track.sample_rate.max(48000),
            fallback_channels: track.channels.max(1),
        })
    }
}

impl AudioDecoder for SymphoniaAudio {
    fn decode(&mut self, packet: &Packet) -> Result<Option<AudioChunk>> {
        if packet.data.is_empty() {
            return Ok(None);
        }
        let ts = Timestamp::from(packet.pts_ns.max(0));
        let dur = SymDuration::from(packet.duration_ns);
        let pkt_ref = PacketRef::new(packet.track_id, ts, dur, &packet.data);

        match self.decoder.decode_ref(&pkt_ref) {
            Ok(buf) => {
                let frames = buf.frames();
                if frames == 0 {
                    return Ok(None);
                }
                let spec = buf.spec();
                let sample_rate = spec.rate().max(1);
                let channels = (spec.channels().count() as u16).max(1);
                let mut samples = Vec::with_capacity(frames * channels as usize);
                buf.copy_to_vec_interleaved::<f32>(&mut samples);
                Ok(Some(AudioChunk {
                    pts_ns: packet.pts_ns,
                    sample_rate: if sample_rate > 0 {
                        sample_rate
                    } else {
                        self.fallback_rate
                    },
                    channels: if channels > 0 {
                        channels
                    } else {
                        self.fallback_channels
                    },
                    samples,
                }))
            }
            Err(e) => {
                log::debug!("audio packet decode skipped ({}): {e}", self.codec_label);
                Ok(None)
            }
        }
    }

    fn reset(&mut self) {
        self.decoder.reset();
    }

    fn codec_name(&self) -> String {
        self.codec_label.clone()
    }
}

fn default_opus_head(channels: u8) -> Vec<u8> {
    let mut head = Vec::with_capacity(19);
    head.extend_from_slice(b"OpusHead");
    head.push(1);
    head.push(channels);
    head.extend_from_slice(&0u16.to_le_bytes()); // pre-skip
    head.extend_from_slice(&48000u32.to_le_bytes());
    head.extend_from_slice(&0i16.to_le_bytes());
    head.push(0); // mapping family 0
    head
}

// ============================================================================
// WMA v1 / v2 / WMA Pro Audio Decoder (`wmv-decoder`)
// ============================================================================

struct WmaAudioDecoder {
    info: WmvAudioInfo,
    inner: Box<WmaDecoder>,
    label: String,
}

impl WmaAudioDecoder {
    fn build_info(track: &AudioTrackInfo) -> WmvAudioInfo {
        let format_tag = match track.codec {
            AudioCodec::WmaV1 => 0x0160,
            AudioCodec::WmaV2 => 0x0161,
            AudioCodec::WmaPro => 0x0162,
            _ => 0x0161,
        };
        WmvAudioInfo {
            stream_number: track.id as u8,
            format_tag,
            channels: track.channels.max(1),
            sample_rate: track.sample_rate.max(8000),
            bit_rate: track.bit_rate,
            block_align: track.block_align as u16,
            bits_per_sample: track.bits_per_sample.max(16),
            extra_data: track.extradata.clone(),
            ds_span: 0,
            ds_packet_size: 0,
            ds_chunk_size: 0,
        }
    }

    fn build_inner(info: &WmvAudioInfo) -> Result<Box<WmaDecoder>> {
        if info.format_tag == 0x0162 {
            bail!("WMA Pro (0x0162) standalone packet decode is not exposed by wmv-decoder");
        }
        Ok(Box::new(
            WmaDecoder::new(info).map_err(|e| anyhow!("WMA init: {e}"))?,
        ))
    }

    fn new(track: &AudioTrackInfo) -> Result<Self> {
        let info = Self::build_info(track);
        let inner = Self::build_inner(&info)?;
        Ok(Self {
            info,
            inner,
            label: format!("Pure-Rust ({})", track.codec),
        })
    }
}

impl AudioDecoder for WmaAudioDecoder {
    fn decode(&mut self, packet: &Packet) -> Result<Option<AudioChunk>> {
        let pts_ms = (packet.pts_ns.max(0) / 1_000_000) as u32;
        match self.inner.decode_packet(&packet.data, pts_ms) {
            Ok(Some(pcm)) if !pcm.samples.is_empty() => Ok(Some(AudioChunk {
                pts_ns: packet.pts_ns,
                sample_rate: pcm.sample_rate,
                channels: pcm.channels,
                samples: pcm.samples,
            })),
            Ok(_) => Ok(None),
            Err(e) => {
                log::debug!("WMA packet decode error: {e}");
                Ok(None)
            }
        }
    }

    fn reset(&mut self) {
        if let Ok(inner) = Self::build_inner(&self.info) {
            self.inner = inner;
        }
    }

    fn codec_name(&self) -> String {
        self.label.clone()
    }
}

// ============================================================================
// AC-3 / E-AC-3 (Dolby Digital / Dolby Digital Plus) Decoder (`oxideav-ac3`)
// ============================================================================

struct Ac3AudioDecoder {
    decoder: Box<dyn oxideav_core::Decoder>,
    sample_rate: u32,
    channels: u16,
    label: String,
    is_eac3: bool,
}

impl Ac3AudioDecoder {
    fn build_decoder(
        is_eac3: bool,
        sample_rate: u32,
        channels: u16,
    ) -> Result<Box<dyn oxideav_core::Decoder>> {
        let codec_id = if is_eac3 {
            oxideav_core::CodecId::new("eac3")
        } else {
            oxideav_core::CodecId::new("ac3")
        };
        let mut params = oxideav_core::CodecParameters::audio(codec_id);
        params.sample_rate = Some(sample_rate.max(32000));
        // Request stereo downmix from oxideav-ac3 if > 2 channels so 5.1/7.1 DDP plays cleanly
        // with proper ITU/Dolby LoRo downmix coefficients (or keep native 1/2ch).
        params.channels = Some(if channels > 2 { 2 } else { channels.max(1) });
        params.sample_format = Some(oxideav_core::SampleFormat::F32);

        let dec = if is_eac3 {
            oxideav_ac3::decoder::make_eac3_decoder(&params)
        } else {
            oxideav_ac3::decoder::make_decoder(&params)
        }
        .map_err(|e| anyhow!("AC-3/E-AC-3 decoder init: {e}"))?;
        Ok(dec)
    }

    fn new(track: &AudioTrackInfo) -> Result<Self> {
        let is_eac3 = track.codec == AudioCodec::Eac3;
        let sr = track.sample_rate.max(48000);
        let ch = track.channels.max(2);
        let decoder = Self::build_decoder(is_eac3, sr, ch)?;
        Ok(Self {
            decoder,
            sample_rate: sr,
            channels: if ch > 2 { 2 } else { ch },
            label: format!("Pure-Rust ({})", track.codec),
            is_eac3,
        })
    }
}

impl AudioDecoder for Ac3AudioDecoder {
    fn decode(&mut self, packet: &Packet) -> Result<Option<AudioChunk>> {
        if packet.data.is_empty() {
            return Ok(None);
        }
        let mut opkt = oxideav_core::Packet::new(
            packet.track_id,
            oxideav_core::TimeBase::new(1, 1_000_000_000),
            packet.data.clone(),
        );
        opkt.pts = Some(packet.pts_ns);

        if let Err(e) = self.decoder.send_packet(&opkt) {
            log::debug!("{} send_packet skipped: {e}", self.label);
            return Ok(None);
        }

        let mut samples = Vec::new();
        loop {
            match self.decoder.receive_frame() {
                Ok(oxideav_core::Frame::Audio(af)) => {
                    if let Some(plane0) = af.data.first() {
                        // We always configure `oxideav-ac3` with `SampleFormat::F32`,
                        // which emits interleaved little-endian `f32` samples.
                        let total_floats = plane0.len() / 4;
                        if af.samples > 0 && total_floats >= af.samples as usize {
                            let ch = (total_floats / af.samples as usize) as u16;
                            if ch > 0 {
                                self.channels = ch;
                            }
                        }
                        samples.reserve(total_floats);
                        for chunk in plane0.chunks_exact(4) {
                            samples.push(f32::from_le_bytes([
                                chunk[0], chunk[1], chunk[2], chunk[3],
                            ]));
                        }
                    }
                }
                Ok(_) => continue,
                Err(oxideav_core::Error::NeedMore | oxideav_core::Error::Eof) => break,
                Err(e) => {
                    log::debug!("{} receive_frame error: {e}", self.label);
                    break;
                }
            }
        }

        if samples.is_empty() {
            Ok(None)
        } else {
            Ok(Some(AudioChunk {
                pts_ns: packet.pts_ns,
                sample_rate: self.sample_rate,
                channels: self.channels.max(1),
                samples,
            }))
        }
    }

    fn reset(&mut self) {
        if let Ok(d) = Self::build_decoder(self.is_eac3, self.sample_rate, self.channels) {
            self.decoder = d;
        }
    }

    fn codec_name(&self) -> String {
        self.label.clone()
    }
}

// ============================================================================
// Pure-Rust DTS Core 5.1 Audio Decoder (`oxideav-dts`, ETSI TS 102 114)
// ============================================================================

struct DtsAudioDecoder {
    stream: Option<oxideav_dts::CoreStreamDecoder>,
    sample_rate: u32,
    channels: u16,
}

impl DtsAudioDecoder {
    fn new(track: &AudioTrackInfo) -> Self {
        Self {
            stream: None,
            sample_rate: track.sample_rate.max(48_000),
            channels: track.channels.max(2),
        }
    }
}

impl AudioDecoder for DtsAudioDecoder {
    fn decode(&mut self, packet: &Packet) -> Result<Option<AudioChunk>> {
        let data = &packet.data;
        if data.len() < 16 {
            return Ok(None);
        }

        let mut samples = Vec::new();
        let mut out_channels = self.channels;
        let mut pos = 0usize;

        while pos + 16 <= data.len() {
            let Some(sync_match) = oxideav_dts::find_next_sync(data, pos) else {
                break;
            };
            let slice = &data[sync_match.offset..];
            let (frame_bytes, advance) = match sync_match.encoding {
                oxideav_dts::SyncWordEncoding::RawBigEndian => {
                    let Ok(hdr) = oxideav_dts::parse_frame_header(slice) else {
                        pos = sync_match.offset + 4;
                        continue;
                    };
                    let fsz = hdr.frame_size_bytes as usize;
                    if fsz < 16 || fsz > slice.len() {
                        break;
                    }
                    (slice[..fsz].to_vec(), fsz)
                }
                oxideav_dts::SyncWordEncoding::RawLittleEndian => {
                    let mut swapped = slice.to_vec();
                    for pair in swapped.chunks_exact_mut(2) {
                        pair.swap(0, 1);
                    }
                    let Ok(hdr) = oxideav_dts::parse_frame_header(&swapped) else {
                        pos = sync_match.offset + 4;
                        continue;
                    };
                    let fsz = hdr.frame_size_bytes as usize;
                    if fsz < 16 || fsz > swapped.len() {
                        break;
                    }
                    swapped.truncate(fsz);
                    (swapped, fsz)
                }
                oxideav_dts::SyncWordEncoding::FourteenBitBigEndian
                | oxideav_dts::SyncWordEncoding::FourteenBitLittleEndian => {
                    let Some(order) = oxideav_dts::FourteenBitByteOrder::from_sync(sync_match.encoding)
                    else {
                        break;
                    };
                    let Ok(unpacked) = oxideav_dts::unpack_14bit_to_16bit(slice, order) else {
                        pos = sync_match.offset + 4;
                        continue;
                    };
                    let Ok(hdr) = oxideav_dts::parse_frame_header(&unpacked) else {
                        pos = sync_match.offset + 4;
                        continue;
                    };
                    let fsz = hdr.frame_size_bytes as usize;
                    if fsz < 16 || fsz > unpacked.len() {
                        break;
                    }
                    let raw_adv =
                        (hdr.frame_size_container_bytes(sync_match.encoding) as usize).min(slice.len());
                    (unpacked[..fsz].to_vec(), raw_adv)
                }
                _ => break,
            };

            let Ok(hdr) = oxideav_dts::parse_frame_header(&frame_bytes) else {
                pos = sync_match.offset + advance.max(4);
                continue;
            };
            if let Some(sr) = hdr.sample_rate_hz() {
                self.sample_rate = sr;
            }
            let prim_ch = hdr.channel_count().unwrap_or(2) as usize;

            let mut dec = match self.stream.take() {
                Some(s) if s.channel_count() == prim_ch => s,
                _ => oxideav_dts::CoreStreamDecoder::new(prim_ch),
            };
            let decoded = dec.decode_frame(&frame_bytes, &hdr);
            let lfe = dec.take_last_lfe_pcm();
            self.stream = Some(dec);

            if let Ok(mut planes) = decoded {
                let has_lfe = !lfe.is_empty();
                if has_lfe {
                    planes.push(lfe);
                }
                let n_samples = planes.first().map_or(0, Vec::len);
                let inv_scale = 1.0f32 / (hdr.output_r_scale().unwrap_or(32768.0) as f32);

                // Remap DTS channel ordering (C, L, R, Ls, Rs, [LFE]) to SMPTE (L, R, C, LFE, Ls, Rs)
                let total_ch = planes.len();
                match (prim_ch, has_lfe) {
                    (5, true) if total_ch == 6 => {
                        // DTS 5.1: [0]=C, [1]=L, [2]=R, [3]=Ls, [4]=Rs, [5]=LFE
                        out_channels = 6;
                        samples.reserve(n_samples * 6);
                        for i in 0..n_samples {
                            samples.push(planes[1][i] as f32 * inv_scale); // FL
                            samples.push(planes[2][i] as f32 * inv_scale); // FR
                            samples.push(planes[0][i] as f32 * inv_scale); // FC
                            samples.push(planes[5][i] as f32 * inv_scale); // LFE
                            samples.push(planes[3][i] as f32 * inv_scale); // BL
                            samples.push(planes[4][i] as f32 * inv_scale); // BR
                        }
                    }
                    (5, false) if total_ch == 5 => {
                        // DTS 5.0: [0]=C, [1]=L, [2]=R, [3]=Ls, [4]=Rs
                        out_channels = 6;
                        samples.reserve(n_samples * 6);
                        for i in 0..n_samples {
                            samples.push(planes[1][i] as f32 * inv_scale);
                            samples.push(planes[2][i] as f32 * inv_scale);
                            samples.push(planes[0][i] as f32 * inv_scale);
                            samples.push(0.0);
                            samples.push(planes[3][i] as f32 * inv_scale);
                            samples.push(planes[4][i] as f32 * inv_scale);
                        }
                    }
                    (3, _) if total_ch >= 3 => {
                        // DTS 3.0 ([0]=C, [1]=L, [2]=R) -> stereo mix
                        out_channels = 2;
                        samples.reserve(n_samples * 2);
                        for i in 0..n_samples {
                            let c = planes[0][i] as f32 * inv_scale * 0.707;
                            let l = planes[1][i] as f32 * inv_scale;
                            let r = planes[2][i] as f32 * inv_scale;
                            samples.push((l + c).clamp(-1.0, 1.0));
                            samples.push((r + c).clamp(-1.0, 1.0));
                        }
                    }
                    _ => {
                        out_channels = total_ch.max(1) as u16;
                        samples.reserve(n_samples * total_ch);
                        for i in 0..n_samples {
                            for p in &planes {
                                samples.push(p.get(i).copied().unwrap_or(0) as f32 * inv_scale);
                            }
                        }
                    }
                }
            }
            pos = sync_match.offset + advance.max(4);
        }

        self.channels = out_channels;
        if samples.is_empty() {
            Ok(None)
        } else {
            Ok(Some(AudioChunk {
                pts_ns: packet.pts_ns,
                sample_rate: self.sample_rate,
                channels: out_channels.max(1),
                samples,
            }))
        }
    }

    fn reset(&mut self) {
        self.stream = None;
    }

    fn codec_name(&self) -> String {
        "Pure-Rust (DTS Core)".to_string()
    }
}

// ============================================================================
// Pure-Rust Big-Endian PCM, Unsigned 8-bit PCM, Blu-ray LPCM & ADPCM Decoders
// ============================================================================

struct PcmBeAudioDecoder {
    bits: u16,
    sample_rate: u32,
    channels: u16,
}

impl AudioDecoder for PcmBeAudioDecoder {
    fn decode(&mut self, packet: &Packet) -> Result<Option<AudioChunk>> {
        let d = &packet.data;
        if d.is_empty() {
            return Ok(None);
        }
        let samples = decode_be_pcm_bytes(d, self.bits);
        if samples.is_empty() {
            return Ok(None);
        }
        Ok(Some(AudioChunk {
            pts_ns: packet.pts_ns,
            sample_rate: self.sample_rate,
            channels: self.channels,
            samples,
        }))
    }
    fn reset(&mut self) {}
    fn codec_name(&self) -> String {
        format!("Pure-Rust (PCM s{}be)", self.bits)
    }
}

struct PcmU8AudioDecoder {
    sample_rate: u32,
    channels: u16,
}

impl AudioDecoder for PcmU8AudioDecoder {
    fn decode(&mut self, packet: &Packet) -> Result<Option<AudioChunk>> {
        if packet.data.is_empty() {
            return Ok(None);
        }
        let samples: Vec<f32> = packet
            .data
            .iter()
            .map(|&b| (b as f32 - 128.0) / 128.0)
            .collect();
        Ok(Some(AudioChunk {
            pts_ns: packet.pts_ns,
            sample_rate: self.sample_rate,
            channels: self.channels,
            samples,
        }))
    }
    fn reset(&mut self) {}
    fn codec_name(&self) -> String {
        "Pure-Rust (PCM u8)".to_string()
    }
}

/// Blu-ray HDMV LPCM (stream type `0x80`): 4-byte packet header + big-endian PCM samples.
struct BlurayLpcmDecoder;

impl AudioDecoder for BlurayLpcmDecoder {
    fn decode(&mut self, packet: &Packet) -> Result<Option<AudioChunk>> {
        let d = &packet.data;
        if d.len() <= 4 {
            return Ok(None);
        }
        let ch_assign = (d[2] >> 4) & 0x0F;
        let sr_code = d[2] & 0x0F;
        let bps_code = (d[3] >> 6) & 0x03;

        let sample_rate = match sr_code {
            1 => 48_000,
            4 => 96_000,
            5 => 192_000,
            _ => 48_000,
        };
        let (channels, coded_channels) = match ch_assign {
            1 => (1u16, 2usize), // mono is padded to 2 channels in Blu-ray LPCM
            3 => (2, 2),
            4 | 5 => (3, 4),
            6 | 7 => (4, 4),
            8 => (5, 6),
            9 => (6, 6),
            10 => (7, 8),
            11 => (8, 8),
            _ => (2, 2),
        };
        let bits = match bps_code {
            1 => 16u16,
            2 => 20,
            3 => 24,
            _ => 16,
        };

        let raw = decode_be_pcm_bytes(&d[4..], if bits == 20 { 24 } else { bits });
        let samples = if coded_channels == channels as usize {
            raw
        } else {
            let mut trimmed = Vec::with_capacity((raw.len() / coded_channels) * channels as usize);
            for frame in raw.chunks_exact(coded_channels) {
                trimmed.extend_from_slice(&frame[..channels as usize]);
            }
            trimmed
        };
        if samples.is_empty() {
            return Ok(None);
        }
        Ok(Some(AudioChunk {
            pts_ns: packet.pts_ns,
            sample_rate,
            channels,
            samples,
        }))
    }
    fn reset(&mut self) {}
    fn codec_name(&self) -> String {
        "Pure-Rust (Blu-ray LPCM)".to_string()
    }
}

fn decode_be_pcm_bytes(d: &[u8], bits: u16) -> Vec<f32> {
    match bits {
        24 => d
            .chunks_exact(3)
            .map(|c| {
                let raw = ((c[0] as i32) << 24) | ((c[1] as i32) << 16) | ((c[2] as i32) << 8);
                (raw >> 8) as f32 / 8_388_608.0
            })
            .collect(),
        32 => d
            .chunks_exact(4)
            .map(|c| i32::from_be_bytes([c[0], c[1], c[2], c[3]]) as f32 / 2_147_483_648.0)
            .collect(),
        _ => d
            .chunks_exact(2)
            .map(|c| i16::from_be_bytes([c[0], c[1]]) as f32 / 32768.0)
            .collect(),
    }
}

struct AdpcmAudioDecoder {
    is_ms: bool,
    sample_rate: u32,
    channels: u16,
    block_align: usize,
}

impl AdpcmAudioDecoder {
    fn new(track: &AudioTrackInfo) -> Self {
        Self {
            is_ms: track.codec == AudioCodec::AdpcmMs,
            sample_rate: track.sample_rate.max(8000),
            channels: track.channels.clamp(1, 2),
            block_align: track.block_align as usize,
        }
    }
}

impl AudioDecoder for AdpcmAudioDecoder {
    fn decode(&mut self, packet: &Packet) -> Result<Option<AudioChunk>> {
        let d = &packet.data;
        if d.is_empty() {
            return Ok(None);
        }
        let ch = self.channels as usize;
        let blk = if self.block_align > 0 && d.len() >= self.block_align {
            self.block_align
        } else {
            d.len()
        };
        let mut samples = Vec::new();
        for block in d.chunks(blk) {
            if self.is_ms {
                decode_ms_adpcm_block(block, ch, &mut samples);
            } else {
                decode_ima_adpcm_block(block, ch, &mut samples);
            }
        }
        if samples.is_empty() {
            return Ok(None);
        }
        Ok(Some(AudioChunk {
            pts_ns: packet.pts_ns,
            sample_rate: self.sample_rate,
            channels: self.channels,
            samples,
        }))
    }
    fn reset(&mut self) {}
    fn codec_name(&self) -> String {
        if self.is_ms {
            "Pure-Rust (MS ADPCM)".to_string()
        } else {
            "Pure-Rust (IMA ADPCM)".to_string()
        }
    }
}

fn decode_ms_adpcm_block(block: &[u8], ch: usize, out: &mut Vec<f32>) {
    const ADAPT: [i32; 16] = [
        230, 230, 230, 230, 307, 409, 512, 614, 768, 614, 512, 409, 307, 230, 230, 230,
    ];
    const COEF1: [i32; 7] = [256, 512, 0, 192, 240, 460, 392];
    const COEF2: [i32; 7] = [0, -256, 0, 64, 0, -208, -232];

    let hdr_len = ch * 7;
    if block.len() < hdr_len {
        return;
    }
    let mut pred = [0usize; 2];
    let mut delta = [0i32; 2];
    let mut s1 = [0i32; 2];
    let mut s2 = [0i32; 2];
    for c in 0..ch {
        pred[c] = (block[c] as usize).min(6);
    }
    for c in 0..ch {
        let o = ch + c * 2;
        delta[c] = i16::from_le_bytes([block[o], block[o + 1]]) as i32;
    }
    for c in 0..ch {
        let o = ch * 3 + c * 2;
        s1[c] = i16::from_le_bytes([block[o], block[o + 1]]) as i32;
    }
    for c in 0..ch {
        let o = ch * 5 + c * 2;
        s2[c] = i16::from_le_bytes([block[o], block[o + 1]]) as i32;
    }
    // Emit initial 2 header samples per channel
    for c in 0..ch {
        out.push(s2[c] as f32 / 32768.0);
    }
    for c in 0..ch {
        out.push(s1[c] as f32 / 32768.0);
    }

    let mut cur_ch = 0usize;
    for &byte in &block[hdr_len..] {
        for nib in [(byte >> 4) & 0x0F, byte & 0x0F] {
            let signed = if nib >= 8 { nib as i32 - 16 } else { nib as i32 };
            let c = cur_ch;
            let p = ((s1[c] * COEF1[pred[c]] + s2[c] * COEF2[pred[c]]) / 256)
                + signed * delta[c];
            let clamped = p.clamp(-32768, 32767);
            s2[c] = s1[c];
            s1[c] = clamped;
            delta[c] = ((ADAPT[nib as usize] * delta[c]) / 256).max(16);
            out.push(clamped as f32 / 32768.0);
            cur_ch = (cur_ch + 1) % ch;
        }
    }
}

fn decode_ima_adpcm_block(block: &[u8], ch: usize, out: &mut Vec<f32>) {
    const INDEX_TAB: [i32; 16] = [-1, -1, -1, -1, 2, 4, 6, 8, -1, -1, -1, -1, 2, 4, 6, 8];
    const STEP_TAB: [i32; 89] = [
        7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 19, 21, 23, 25, 28, 31, 34, 37, 41, 45, 50, 55, 60,
        66, 73, 80, 88, 97, 107, 118, 130, 143, 157, 173, 190, 209, 230, 253, 279, 307, 337, 371,
        408, 449, 494, 544, 598, 658, 724, 796, 876, 963, 1060, 1166, 1282, 1411, 1552, 1707, 1878,
        2066, 2272, 2499, 2749, 3024, 3327, 3660, 4026, 4428, 4871, 5358, 5894, 6484, 7132, 7845,
        8630, 9493, 10442, 11487, 12635, 13899, 15289, 16818, 18500, 20350, 22385, 24623, 27086,
        29794, 32767,
    ];

    if block.len() < ch * 4 {
        return;
    }
    let mut pred = [0i32; 2];
    let mut idx = [0i32; 2];
    for c in 0..ch {
        let o = c * 4;
        pred[c] = i16::from_le_bytes([block[o], block[o + 1]]) as i32;
        idx[c] = (block[o + 2] as i32).clamp(0, 88);
    }
    for c in 0..ch {
        out.push(pred[c] as f32 / 32768.0);
    }

    let mut step_sample = |c: usize, nib: u8| -> f32 {
        let step = STEP_TAB[idx[c] as usize];
        let mut diff = step >> 3;
        if (nib & 1) != 0 {
            diff += step >> 2;
        }
        if (nib & 2) != 0 {
            diff += step >> 1;
        }
        if (nib & 4) != 0 {
            diff += step;
        }
        if (nib & 8) != 0 {
            pred[c] -= diff;
        } else {
            pred[c] += diff;
        }
        pred[c] = pred[c].clamp(-32768, 32767);
        idx[c] = (idx[c] + INDEX_TAB[nib as usize]).clamp(0, 88);
        pred[c] as f32 / 32768.0
    };

    let mut pos = ch * 4;
    if ch == 1 {
        while pos < block.len() {
            let b = block[pos];
            out.push(step_sample(0, b & 0x0F));
            out.push(step_sample(0, (b >> 4) & 0x0F));
            pos += 1;
        }
    } else {
        // WAV IMA stereo interleaves 4 bytes (8 nibbles) per channel
        while pos + 8 <= block.len() {
            let mut ch0 = [0.0f32; 8];
            let mut ch1 = [0.0f32; 8];
            for k in 0..4 {
                let b = block[pos + k];
                ch0[k * 2] = step_sample(0, b & 0x0F);
                ch0[k * 2 + 1] = step_sample(0, (b >> 4) & 0x0F);
            }
            for k in 0..4 {
                let b = block[pos + 4 + k];
                ch1[k * 2] = step_sample(1, b & 0x0F);
                ch1[k * 2 + 1] = step_sample(1, (b >> 4) & 0x0F);
            }
            for k in 0..8 {
                out.push(ch0[k]);
                out.push(ch1[k]);
            }
            pos += 8;
        }
    }
}

// ============================================================================
// Linear Resampler + Channel Mixer -> Device Format (1.0x pitch-neutral)
// ============================================================================

pub fn convert_audio_chunk(
    chunk: &AudioChunk,
    dst_rate: u32,
    dst_channels: u16,
) -> Vec<f32> {
    let src_ch = chunk.channels.max(1) as usize;
    let dst_ch = dst_channels.max(1) as usize;
    let src_frames = chunk.samples.len() / src_ch;
    if src_frames == 0 {
        return Vec::new();
    }

    let ratio = chunk.sample_rate.max(1) as f64 / dst_rate.max(1) as f64;
    let dst_frames = ((src_frames as f64) / ratio).round().max(1.0) as usize;

    let mut out = Vec::with_capacity(dst_frames * dst_ch);
    for i in 0..dst_frames {
        let src_pos = i as f64 * ratio;
        let idx0 = (src_pos.floor() as usize).min(src_frames - 1);
        let idx1 = (idx0 + 1).min(src_frames - 1);
        let frac = (src_pos - idx0 as f64) as f32;

        // Read interpolated source frame into L/R or multi-channel
        let sample_at = |ch: usize| -> f32 {
            let s0 = chunk.samples[idx0 * src_ch + ch];
            let s1 = chunk.samples[idx1 * src_ch + ch];
            s0 + (s1 - s0) * frac
        };

        if src_ch == dst_ch {
            for c in 0..dst_ch {
                out.push(sample_at(c));
            }
        } else if src_ch == 1 {
            let s = sample_at(0);
            for _ in 0..dst_ch {
                out.push(s);
            }
        } else if dst_ch == 2 && src_ch >= 6 {
            // Standard 5.1 (FL, FR, FC, LFE, BL, BR) downmix to stereo
            let fl = sample_at(0);
            let fr = sample_at(1);
            let fc = sample_at(2) * 0.707;
            let bl = sample_at(4) * 0.707;
            let br = sample_at(5) * 0.707;
            out.push((fl + fc + bl).clamp(-1.0, 1.0));
            out.push((fr + fc + br).clamp(-1.0, 1.0));
        } else if dst_ch == 1 {
            let mut sum = 0.0f32;
            for c in 0..src_ch {
                sum += sample_at(c);
            }
            out.push(sum / src_ch as f32);
        } else {
            for c in 0..dst_ch {
                out.push(sample_at(c % src_ch));
            }
        }
    }
    out
}

// ============================================================================
// Pure-Rust WSOLA Pitch-Preserving Time Stretcher
// ============================================================================

struct WsolaStretcher {
    channels: usize,
    /// Full Hann window length in frames (even, ~40 ms).
    win: usize,
    /// Synthesis hop in frames (`win / 2`, ~20 ms, COLA-exact for Hann).
    syn_hop: usize,
    /// Cross-correlation search radius in frames (~12 ms).
    tolerance: usize,
    /// Precomputed periodic Hann window (`win` elements).
    hann: Vec<f32>,
    /// Unconsumed interleaved input frames at device sample rate.
    in_buf: Vec<f32>,
    /// Second half of the previous chosen grain (`syn_hop * channels` samples).
    prev_tail: Vec<f32>,
    /// Fractional next nominal analysis frame index inside `in_buf`.
    analysis_pos: f64,
    initialized: bool,
}

impl WsolaStretcher {
    fn new(sample_rate: u32, channels: u16) -> Self {
        let sr = sample_rate.max(8000) as usize;
        let ch = channels.max(1) as usize;
        let mut win = (sr * 40 / 1000).max(256);
        if win % 2 != 0 {
            win += 1;
        }
        let syn_hop = win / 2;
        let tolerance = (sr * 12 / 1000).max(64).min(syn_hop);
        let hann = (0..win)
            .map(|i| 0.5 * (1.0 - (2.0 * std::f32::consts::PI * i as f32 / win as f32).cos()))
            .collect();
        Self {
            channels: ch,
            win,
            syn_hop,
            tolerance,
            hann,
            in_buf: Vec::with_capacity((win + tolerance * 4) * ch),
            prev_tail: vec![0.0; syn_hop * ch],
            analysis_pos: 0.0,
            initialized: false,
        }
    }

    fn reset(&mut self) {
        self.in_buf.clear();
        self.prev_tail.fill(0.0);
        self.analysis_pos = 0.0;
        self.initialized = false;
    }

    fn process(&mut self, input: &[f32], speed: f32) -> Vec<f32> {
        let speed = speed.clamp(0.25, 4.0);
        if (speed - 1.0).abs() < 0.01 {
            // 1.0x fast path: zero latency and zero CPU overhead
            if !self.in_buf.is_empty() || self.initialized {
                let mut out = Vec::with_capacity(self.in_buf.len() + input.len());
                if !self.in_buf.is_empty() {
                    let start_frame = (self.analysis_pos.floor() as usize)
                        .min(self.in_buf.len() / self.channels);
                    out.extend_from_slice(&self.in_buf[start_frame * self.channels..]);
                }
                self.reset();
                out.extend_from_slice(input);
                return out;
            }
            return input.to_vec();
        }

        self.in_buf.extend_from_slice(input);
        let ch = self.channels;
        let mut out = Vec::with_capacity(((input.len() as f32 / speed) as usize) + self.syn_hop * ch);

        if !self.initialized {
            let total_frames = self.in_buf.len() / ch;
            if total_frames < self.win {
                return out;
            }
            // Emit the first `syn_hop` frames directly and seed `prev_tail` with the next `syn_hop`
            out.extend_from_slice(&self.in_buf[..self.syn_hop * ch]);
            self.prev_tail
                .copy_from_slice(&self.in_buf[self.syn_hop * ch..self.win * ch]);
            self.analysis_pos = self.syn_hop as f64 * speed as f64;
            self.initialized = true;
        }

        loop {
            let total_frames = self.in_buf.len() / ch;
            let nom = self.analysis_pos.round() as isize;
            let min_cand = (nom - self.tolerance as isize).max(0) as usize;
            let max_cand = (nom + self.tolerance as isize).max(0) as usize;
            if max_cand + self.win > total_frames {
                break;
            }

            let best = self.find_best_offset(min_cand, max_cand);

            // Overlap-add `prev_tail` (falling Hann half) with `in_buf[best..best+syn_hop]` (rising Hann half)
            let base = best * ch;
            for i in 0..self.syn_hop {
                let w_in = self.hann[i];
                let w_prev = self.hann[self.syn_hop + i];
                let pi = i * ch;
                let bi = base + pi;
                for c in 0..ch {
                    out.push(self.prev_tail[pi + c] * w_prev + self.in_buf[bi + c] * w_in);
                }
            }

            // Save second half of chosen grain as the next overlap tail / correlation target
            let tail_start = (best + self.syn_hop) * ch;
            let tail_end = (best + self.win) * ch;
            self.prev_tail
                .copy_from_slice(&self.in_buf[tail_start..tail_end]);

            self.analysis_pos += self.syn_hop as f64 * speed as f64;

            // Compact consumed prefix periodically so `in_buf` stays bounded
            let safe_drop = (self.analysis_pos.floor() as isize - self.tolerance as isize - 4)
                .max(0) as usize;
            if safe_drop >= self.win {
                self.in_buf.drain(..safe_drop * ch);
                self.analysis_pos -= safe_drop as f64;
            }
        }

        out
    }

    /// Coarse-to-fine normalized cross-correlation against `prev_tail` on mono-summed samples.
    fn find_best_offset(&self, min_cand: usize, max_cand: usize) -> usize {
        let ch = self.channels;
        // Decimate correlation stride slightly for speed while preserving phase accuracy
        let sample_step = 4usize;
        let eval_score = |cand: usize| -> f32 {
            let mut dot = 0.0f32;
            let mut energy = 1e-6f32;
            let base = cand * ch;
            let mut i = 0;
            while i < self.syn_hop {
                let pi = i * ch;
                let bi = base + pi;
                let mut a = 0.0f32;
                let mut b = 0.0f32;
                for c in 0..ch {
                    a += self.prev_tail[pi + c];
                    b += self.in_buf[bi + c];
                }
                dot += a * b;
                energy += b * b;
                i += sample_step;
            }
            dot / energy.sqrt()
        };

        let mut best_pos = min_cand;
        let mut best_score = f32::NEG_INFINITY;
        let mut cand = min_cand;
        while cand <= max_cand {
            let sc = eval_score(cand);
            if sc > best_score {
                best_score = sc;
                best_pos = cand;
            }
            cand += 3;
        }
        // Fine ±2 refinement around coarse peak
        let fine_lo = best_pos.saturating_sub(2).max(min_cand);
        let fine_hi = (best_pos + 2).min(max_cand);
        for c in fine_lo..=fine_hi {
            let sc = eval_score(c);
            if sc > best_score {
                best_score = sc;
                best_pos = c;
            }
        }
        best_pos
    }
}

/// Transparent linear pass below 0.85, smooth `tanh` soft-knee limiting approaching ±1.0.
#[inline]
fn soft_limit(x: f32) -> f32 {
    let ax = x.abs();
    if ax <= 0.85 {
        x
    } else {
        let over = (ax - 0.85) / 0.15;
        x.signum() * (0.85 + 0.15 * over.tanh())
    }
}

// ============================================================================
// CPAL Live Audio Output + Master Clock
// ============================================================================

struct AudioBufferState {
    /// Queued interleaved f32 samples at device sample rate & channel count.
    queue: VecDeque<f32>,
    /// Playback PTS in nanoseconds corresponding to the sample at the front of `queue`.
    clock_pts_ns: i64,
    /// Whether we have anchored `clock_pts_ns` to an incoming audio packet.
    clock_valid: bool,
    /// Current playback speed for advancing clock per played frame.
    speed: f32,
    /// Envelope tracker for Night Mode dynamic range compression.
    drc_env: f32,
}

pub struct AudioOutput {
    _stream: Option<cpal::Stream>,
    pub sample_rate: u32,
    pub channels: u16,
    state: Arc<Mutex<AudioBufferState>>,
    stretcher: Mutex<WsolaStretcher>,
    paused: Arc<AtomicBool>,
    muted: Arc<AtomicBool>,
    night_mode: Arc<AtomicBool>,
    volume_bits: Arc<AtomicU32>,
}

impl AudioOutput {
    pub fn open() -> Self {
        let state = Arc::new(Mutex::new(AudioBufferState {
            queue: VecDeque::with_capacity(48000 * 2 * 2),
            clock_pts_ns: 0,
            clock_valid: false,
            speed: 1.0,
            drc_env: 0.05,
        }));
        let paused = Arc::new(AtomicBool::new(false));
        let muted = Arc::new(AtomicBool::new(false));
        let night_mode = Arc::new(AtomicBool::new(false));
        let volume_bits = Arc::new(AtomicU32::new(1.0f32.to_bits()));

        let host = cpal::default_host();
        let Some(device) = host.default_output_device() else {
            log::warn!("No default audio output device found; running with silent clock");
            return Self {
                _stream: None,
                sample_rate: 48000,
                channels: 2,
                state,
                stretcher: Mutex::new(WsolaStretcher::new(48000, 2)),
                paused,
                muted,
                night_mode,
                volume_bits,
            };
        };

        let config = match device.default_output_config() {
            Ok(c) => c,
            Err(e) => {
                log::warn!("Failed querying default audio config: {e}");
                return Self {
                    _stream: None,
                    sample_rate: 48000,
                    channels: 2,
                    state,
                    stretcher: Mutex::new(WsolaStretcher::new(48000, 2)),
                    paused,
                    muted,
                    night_mode,
                    volume_bits,
                };
            }
        };

        let sample_rate = config.sample_rate();
        let channels = config.channels();
        let sample_format = config.sample_format();
        let stream_config: cpal::StreamConfig = config.into();

        let st = Arc::clone(&state);
        let p_flag = Arc::clone(&paused);
        let m_flag = Arc::clone(&muted);
        let n_flag = Arc::clone(&night_mode);
        let v_bits = Arc::clone(&volume_bits);

        let err_fn = |err| log::error!("CPAL audio stream error: {err}");

        let stream_res = match sample_format {
            cpal::SampleFormat::F32 => device.build_output_stream(
                stream_config,
                move |data: &mut [f32], _| {
                    fill_audio_buffer(
                        data,
                        sample_rate,
                        channels,
                        &st,
                        &p_flag,
                        &m_flag,
                        &n_flag,
                        &v_bits,
                    );
                },
                err_fn,
                None,
            ),
            cpal::SampleFormat::I16 => device.build_output_stream(
                stream_config,
                move |data: &mut [i16], _| {
                    let mut tmp = vec![0.0f32; data.len()];
                    fill_audio_buffer(
                        &mut tmp,
                        sample_rate,
                        channels,
                        &st,
                        &p_flag,
                        &m_flag,
                        &n_flag,
                        &v_bits,
                    );
                    for (d, s) in data.iter_mut().zip(tmp.iter()) {
                        *d = (s.clamp(-1.0, 1.0) * i16::MAX as f32) as i16;
                    }
                },
                err_fn,
                None,
            ),
            _ => {
                log::warn!("Unsupported CPAL sample format {sample_format:?}");
                return Self {
                    _stream: None,
                    sample_rate,
                    channels,
                    state,
                    stretcher: Mutex::new(WsolaStretcher::new(sample_rate, channels)),
                    paused,
                    muted,
                    night_mode,
                    volume_bits,
                };
            }
        };

        let stream = match stream_res {
            Ok(s) => {
                if let Err(e) = s.play() {
                    log::warn!("CPAL stream.play() failed: {e}");
                    None
                } else {
                    log::info!(
                        "Audio output opened: {} Hz, {} ch ({:?})",
                        sample_rate,
                        channels,
                        sample_format
                    );
                    Some(s)
                }
            }
            Err(e) => {
                log::warn!("Failed building CPAL output stream: {e}");
                None
            }
        };

        Self {
            _stream: stream,
            sample_rate,
            channels,
            state,
            stretcher: Mutex::new(WsolaStretcher::new(sample_rate, channels)),
            paused,
            muted,
            night_mode,
            volume_bits,
        }
    }

    pub fn is_active(&self) -> bool {
        self._stream.is_some()
    }

    pub fn set_paused(&self, pause: bool) {
        self.paused.store(pause, Ordering::Relaxed);
    }

    pub fn set_muted(&self, mute: bool) {
        self.muted.store(mute, Ordering::Relaxed);
    }

    pub fn set_night_mode(&self, on: bool) {
        self.night_mode.store(on, Ordering::Relaxed);
    }

    pub fn set_volume(&self, vol: f32) {
        self.volume_bits
            .store(vol.clamp(0.0, 2.0).to_bits(), Ordering::Relaxed);
    }

    pub fn set_speed(&self, speed: f32) {
        if let Ok(mut g) = self.state.lock() {
            g.speed = speed.clamp(0.25, 4.0);
        }
    }

    pub fn clear(&self) {
        if let Ok(mut g) = self.state.lock() {
            g.queue.clear();
            g.clock_valid = false;
        }
        if let Ok(mut s) = self.stretcher.lock() {
            s.reset();
        }
    }

    pub fn queued_duration_ms(&self) -> u64 {
        if let Ok(g) = self.state.lock() {
            let frames = g.queue.len() / self.channels.max(1) as usize;
            (frames as u64 * 1000) / self.sample_rate.max(1) as u64
        } else {
            0
        }
    }

    pub fn push_chunk(&self, chunk: &AudioChunk, speed: f32) {
        let base = convert_audio_chunk(chunk, self.sample_rate, self.channels);
        if base.is_empty() {
            return;
        }
        let converted = match self.stretcher.lock() {
            Ok(mut st) => st.process(&base, speed),
            Err(_) => base,
        };
        if converted.is_empty() {
            return;
        }
        if let Ok(mut g) = self.state.lock() {
            if !g.clock_valid {
                g.clock_pts_ns = chunk.pts_ns;
                g.clock_valid = true;
            } else {
                // Gently correct clock drift if buffer was empty or jumped
                let queued_frames = g.queue.len() / self.channels.max(1) as usize;
                let queued_ns = ((queued_frames as f64 / self.sample_rate.max(1) as f64)
                    * 1e9
                    * g.speed as f64) as i64;
                let expected_tail = g.clock_pts_ns + queued_ns;
                let diff = chunk.pts_ns - expected_tail;
                if diff.abs() > 150_000_000 {
                    g.clock_pts_ns = chunk.pts_ns - queued_ns;
                }
            }
            g.queue.extend(converted);
        }
    }

    pub fn clock_pts_ns(&self) -> Option<i64> {
        if let Ok(g) = self.state.lock() {
            if g.clock_valid && self._stream.is_some() {
                return Some(g.clock_pts_ns);
            }
        }
        None
    }
}

#[allow(clippy::too_many_arguments)]
fn fill_audio_buffer(
    out: &mut [f32],
    sample_rate: u32,
    channels: u16,
    state: &Arc<Mutex<AudioBufferState>>,
    paused: &Arc<AtomicBool>,
    muted: &Arc<AtomicBool>,
    night_mode: &Arc<AtomicBool>,
    volume_bits: &Arc<AtomicU32>,
) {
    if paused.load(Ordering::Relaxed) {
        out.fill(0.0);
        return;
    }

    let gain = if muted.load(Ordering::Relaxed) {
        0.0
    } else {
        f32::from_bits(volume_bits.load(Ordering::Relaxed))
    };
    let drc = night_mode.load(Ordering::Relaxed);

    let Ok(mut g) = state.lock() else {
        out.fill(0.0);
        return;
    };

    let mut env = g.drc_env;
    let mut written = 0usize;
    for dst in out.iter_mut() {
        if let Some(mut s) = g.queue.pop_front() {
            if drc {
                // Smooth dynamic range compressor: lifts quiet dialogue, tames sudden loud peaks
                let level = s.abs();
                let coeff = if level > env { 0.015 } else { 0.00025 };
                env += coeff * (level - env);
                let target = 0.22f32;
                let comp_gain = (target / env.max(0.035)).clamp(0.45, 2.8);
                s = (s * comp_gain).tanh();
            }
            *dst = soft_limit(s * gain);
            written += 1;
        } else {
            *dst = 0.0;
        }
    }
    g.drc_env = env;

    if written > 0 && g.clock_valid {
        let frames_played = written / channels.max(1) as usize;
        let delta_ns =
            ((frames_played as f64 / sample_rate.max(1) as f64) * 1e9 * g.speed as f64) as i64;
        g.clock_pts_ns += delta_ns;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_wsola_preserves_pitch_and_duration() {
        let sr = 48_000u32;
        let freq = 440.0f32;
        let total_frames = sr as usize; // 1.0s mono sine
        let sine: Vec<f32> = (0..total_frames)
            .map(|i| (2.0 * std::f32::consts::PI * freq * i as f32 / sr as f32).sin() * 0.5)
            .collect();

        // Count rising zero-crossings per second (fundamental frequency estimate)
        let estimate_hz = |samples: &[f32]| -> f32 {
            let mut crossings = 0usize;
            for w in samples.windows(2) {
                if w[0] <= 0.0 && w[1] > 0.0 {
                    crossings += 1;
                }
            }
            crossings as f32 * sr as f32 / samples.len().max(1) as f32
        };

        for &speed in &[1.5f32, 0.75f32] {
            let mut wsola = WsolaStretcher::new(sr, 1);
            let mut out = Vec::new();
            for chunk in sine.chunks(1024) {
                out.extend_from_slice(&wsola.process(chunk, speed));
            }
            let expected_len = (total_frames as f32 / speed) as usize;
            let len_err = (out.len() as isize - expected_len as isize).unsigned_abs();
            // Within 2 window hops of ideal length
            assert!(
                len_err < 4096,
                "speed={speed}: got {} frames, expected ~{expected_len}",
                out.len()
            );
            let hz = estimate_hz(&out[2000..out.len().saturating_sub(2000)]);
            assert!(
                (hz - freq).abs() < 15.0,
                "speed={speed}: pitch shifted to {hz:.1} Hz (expected ~{freq} Hz)"
            );
        }

        // Soft limiter stays linear below 0.85 and smoothly caps boosted audio under 1.0
        assert!((soft_limit(0.5) - 0.5).abs() < 1e-6);
        assert!(soft_limit(1.8) > 0.95 && soft_limit(1.8) <= 1.0);
        assert!(soft_limit(-1.8) < -0.95 && soft_limit(-1.8) >= -1.0);
    }
}
