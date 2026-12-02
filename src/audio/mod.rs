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
// Linear Resampler + Channel Mixer -> Device Format
// ============================================================================

pub fn convert_audio_chunk(
    chunk: &AudioChunk,
    dst_rate: u32,
    dst_channels: u16,
    speed: f32,
) -> Vec<f32> {
    let src_ch = chunk.channels.max(1) as usize;
    let dst_ch = dst_channels.max(1) as usize;
    let src_frames = chunk.samples.len() / src_ch;
    if src_frames == 0 {
        return Vec::new();
    }

    let eff_src_rate = chunk.sample_rate.max(1) as f64 * (speed as f64).clamp(0.25, 4.0);
    let ratio = eff_src_rate / dst_rate.max(1) as f64;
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
        let converted = convert_audio_chunk(chunk, self.sample_rate, self.channels, speed);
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
            *dst = (s * gain).clamp(-1.0, 1.0);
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
