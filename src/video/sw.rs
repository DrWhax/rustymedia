//! Pure-Rust software video decoders: WMV2, WMV3, VC-1 (via `wmv-decoder`) and VP8 fallback (via `vp8-decoder`).

use super::{VideoDecoder, VideoFrame};
use crate::demux::{Packet, VideoCodec, VideoTrackInfo};
use anyhow::{Result, anyhow, bail};
use wmv_decoder::{Wmv2Decoder, Wmv3Decoder, Wvc1Decoder, YuvFrame};

fn yuv_frame_to_video_frame(f: &YuvFrame, pts_ns: i64, backend: &'static str) -> VideoFrame {
    let y_stride = f.width as usize;
    let uv_stride = f.width.div_ceil(2) as usize;
    VideoFrame::from_i420(
        f.width,
        f.height,
        &f.y,
        y_stride,
        &f.cb,
        uv_stride,
        &f.cr,
        uv_stride,
        pts_ns,
        backend,
    )
}

enum WmvInner {
    Wmv2(Wmv2Decoder),
    Wmv3(Wmv3Decoder),
    Vc1(Wvc1Decoder),
}

pub struct WmvSwDecoder {
    track: VideoTrackInfo,
    inner: WmvInner,
    backend: &'static str,
}

impl WmvSwDecoder {
    fn build_inner(track: &VideoTrackInfo) -> Result<(WmvInner, &'static str)> {
        match track.codec {
            VideoCodec::Wmv2 => Ok((
                WmvInner::Wmv2(Wmv2Decoder::new(
                    track.width,
                    track.height,
                    &track.extradata,
                )),
                "Pure-Rust SW (WMV2)",
            )),
            VideoCodec::Wmv3 => {
                let d = Wmv3Decoder::new(track.width, track.height, &track.extradata)
                    .map_err(|e| anyhow!("WMV3 init failed: {e}"))?;
                Ok((WmvInner::Wmv3(d), "Pure-Rust SW (WMV3)"))
            }
            VideoCodec::Vc1 => {
                let d = Wvc1Decoder::new(track.width, track.height, &track.extradata)
                    .map_err(|e| anyhow!("VC-1 init failed: {e}"))?;
                Ok((WmvInner::Vc1(d), "Pure-Rust SW (VC-1)"))
            }
            _ => bail!("not a WMV/VC-1 codec: {}", track.codec),
        }
    }
}

pub fn create_wmv_decoder(track: &VideoTrackInfo) -> Result<Box<dyn VideoDecoder>> {
    let (inner, backend) = WmvSwDecoder::build_inner(track)?;
    Ok(Box::new(WmvSwDecoder {
        track: track.clone(),
        inner,
        backend,
    }))
}

impl VideoDecoder for WmvSwDecoder {
    fn decode(&mut self, packet: &Packet) -> Result<Vec<VideoFrame>> {
        let pts_ms = (packet.pts_ns.max(0) / 1_000_000) as u32;
        let res = match &mut self.inner {
            WmvInner::Wmv2(d) => d.decode_frame_owned(&packet.data, packet.is_keyframe),
            WmvInner::Wmv3(d) => d.decode_frame_owned(&packet.data, packet.is_keyframe, pts_ms),
            WmvInner::Vc1(d) => d.decode_frame_owned(&packet.data, packet.is_keyframe, pts_ms),
        };
        match res {
            Ok(Some(yuv)) => Ok(vec![yuv_frame_to_video_frame(
                &yuv,
                packet.pts_ns,
                self.backend,
            )]),
            Ok(None) => Ok(Vec::new()),
            Err(e) => {
                log::warn!("{} frame decode error at pts={}ms: {e}", self.backend, pts_ms);
                Ok(Vec::new())
            }
        }
    }

    fn flush(&mut self) -> Result<Vec<VideoFrame>> {
        Ok(Vec::new())
    }

    fn reset(&mut self) -> Result<()> {
        let (inner, _) = Self::build_inner(&self.track)?;
        self.inner = inner;
        Ok(())
    }

    fn backend_name(&self) -> &'static str {
        self.backend
    }

    fn is_hardware(&self) -> bool {
        false
    }
}

// ============================================================================
// VP8 Pure-Rust Software Fallback Decoder (`vp8-decoder`)
// ============================================================================

pub struct Vp8SwDecoder {
    dec: vp8_decoder::Decoder,
}

impl Vp8SwDecoder {
    pub fn new() -> Self {
        Self {
            dec: vp8_decoder::Decoder::new(),
        }
    }
}

impl VideoDecoder for Vp8SwDecoder {
    fn decode(&mut self, packet: &Packet) -> Result<Vec<VideoFrame>> {
        let backend = self.backend_name();
        match self.dec.decode(&packet.data) {
            Ok(Some(pic)) => Ok(vec![VideoFrame::from_i420(
                pic.width,
                pic.height,
                pic.y,
                pic.y_stride,
                pic.u,
                pic.uv_stride,
                pic.v,
                pic.uv_stride,
                packet.pts_ns,
                backend,
            )]),
            Ok(None) => Ok(Vec::new()),
            Err(vp8_decoder::DecodeError::NeedKeyframe) => Ok(Vec::new()),
            Err(e) => {
                log::warn!("VP8 SW decode error: {e}");
                Ok(Vec::new())
            }
        }
    }

    fn flush(&mut self) -> Result<Vec<VideoFrame>> {
        Ok(Vec::new())
    }

    fn reset(&mut self) -> Result<()> {
        self.dec = vp8_decoder::Decoder::new();
        Ok(())
    }

    fn backend_name(&self) -> &'static str {
        "Pure-Rust SW (VP8)"
    }

    fn is_hardware(&self) -> bool {
        false
    }
}
