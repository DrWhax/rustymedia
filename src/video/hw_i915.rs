//! Intel Gen12 `i915-rs` pure-Rust hardware video decoders (H.264, HEVC/H.265, VP9, AV1, VP8).

use super::bitstream::{AvccToAnnexB, HvccToAnnexB};
use super::hw_zc::{Av1ZcDecoder, H264ZcDecoder, HevcZcDecoder, Vp9ZcDecoder};
use super::legacy_hw::{MjpegHwDecoder, Mpeg2HwDecoder};
use super::vp8_hw::Vp8HwDecoder;
use super::{VideoDecoder, VideoFrame};
use crate::demux::{Packet, VideoCodec, VideoTrackInfo};
use anyhow::{Result, anyhow, bail};
use i915_rs::av1dec::Av1Decoder;
use i915_rs::decoder::{Decoder as H264Decoder, Frame as HwFrame};
use i915_rs::drm::Device;
use i915_rs::hevcstream::HevcStreamDecoder;
use i915_rs::vp9dec::Vp9Decoder;
use std::cmp::Reverse;
use std::collections::BinaryHeap;

fn default_render_node(override_node: Option<&str>) -> String {
    override_node
        .map(|s| s.to_string())
        .unwrap_or_else(i915_rs::test_device)
}

pub fn create_hw_decoder(
    track: &VideoTrackInfo,
    render_node: Option<&str>,
    zero_copy: bool,
) -> Result<Box<dyn VideoDecoder>> {
    let node = default_render_node(render_node);
    match track.codec {
        VideoCodec::H264 => {
            if zero_copy {
                Ok(Box::new(H264ZcDecoder::new(node, &track.extradata)?))
            } else {
                Ok(Box::new(H264HwDecoder::new(node, &track.extradata)?))
            }
        }
        VideoCodec::Hevc => {
            if zero_copy {
                Ok(Box::new(HevcZcDecoder::new(node, &track.extradata)?))
            } else {
                Ok(Box::new(HevcHwDecoder::new(node, &track.extradata)?))
            }
        }
        VideoCodec::Vp9 => {
            if zero_copy {
                Ok(Box::new(Vp9ZcDecoder::new(node)?))
            } else {
                Ok(Box::new(Vp9HwDecoder::new(node)?))
            }
        }
        VideoCodec::Av1 => {
            if zero_copy {
                Ok(Box::new(Av1ZcDecoder::new(node)?))
            } else {
                Ok(Box::new(Av1HwDecoder::new(node)?))
            }
        }
        VideoCodec::Vp8 => {
            let dev = Device::open(&node)
                .map_err(|e| anyhow!("open i915-rs device {node}: {e}"))?;
            Ok(Box::new(Vp8HwDecoder::new(dev, zero_copy)?))
        }
        VideoCodec::Mpeg2 => {
            let dev = Device::open(&node)
                .map_err(|e| anyhow!("open i915-rs device {node}: {e}"))?;
            Ok(Box::new(Mpeg2HwDecoder::new(dev, &track.extradata, zero_copy)?))
        }
        VideoCodec::Mjpeg => {
            let dev = Device::open(&node)
                .map_err(|e| anyhow!("open i915-rs device {node}: {e}"))?;
            Ok(Box::new(MjpegHwDecoder::new(dev, zero_copy)?))
        }
        _ => bail!("codec {} is not supported by i915-rs hardware decode", track.codec),
    }
}

fn hw_frame_to_video_frame(f: HwFrame, pts_ns: i64, backend: &'static str) -> VideoFrame {
    VideoFrame::from_nv12_or_p010(
        f.width,
        f.height,
        f.bit_depth,
        f.nv12,
        pts_ns,
        backend,
        true,
    )
}

// ============================================================================
// H.264 / AVC Hardware Decoder
// ============================================================================

struct H264HwDecoder {
    node: String,
    dec: H264Decoder,
    conv: AvccToAnnexB,
    annex_buf: Vec<u8>,
    pts_heap: BinaryHeap<Reverse<i64>>,
    last_pts: i64,
}

impl H264HwDecoder {
    fn new(node: String, extradata: &[u8]) -> Result<Self> {
        let dev = Device::open(&node).map_err(|e| anyhow!("open {node}: {e}"))?;
        let mut dec = H264Decoder::new(dev).map_err(|e| anyhow!("i915-rs H.264 init: {e}"))?;
        dec.set_pipelined(true);
        Ok(Self {
            node,
            dec,
            conv: AvccToAnnexB::new(extradata),
            annex_buf: Vec::with_capacity(65536),
            pts_heap: BinaryHeap::new(),
            last_pts: 0,
        })
    }

    fn pop_pts(&mut self) -> i64 {
        if let Some(Reverse(p)) = self.pts_heap.pop() {
            self.last_pts = p;
            p
        } else {
            self.last_pts
        }
    }
}

impl VideoDecoder for H264HwDecoder {
    fn decode(&mut self, packet: &Packet) -> Result<Vec<VideoFrame>> {
        self.conv
            .convert(&packet.data, packet.is_keyframe, &mut self.annex_buf);
        if self.annex_buf.is_empty() {
            return Ok(Vec::new());
        }
        self.pts_heap.push(Reverse(packet.pts_ns));

        let mut raw_frames = self
            .dec
            .push(&self.annex_buf)
            .map_err(|e| anyhow!("i915-rs H.264 decode: {e}"))?;
        while self.dec.has_backlog() {
            let more = self
                .dec
                .push(&[])
                .map_err(|e| anyhow!("i915-rs H.264 drain: {e}"))?;
            if more.is_empty() {
                break;
            }
            raw_frames.extend(more);
        }

        let mut out = Vec::with_capacity(raw_frames.len());
        for f in raw_frames {
            let pts = self.pop_pts();
            out.push(hw_frame_to_video_frame(f, pts, self.backend_name()));
        }
        Ok(out)
    }

    fn flush(&mut self) -> Result<Vec<VideoFrame>> {
        let raw_frames = self
            .dec
            .flush()
            .map_err(|e| anyhow!("i915-rs H.264 flush: {e}"))?;
        let mut out = Vec::with_capacity(raw_frames.len());
        for f in raw_frames {
            let pts = self.pop_pts();
            out.push(hw_frame_to_video_frame(f, pts, self.backend_name()));
        }
        Ok(out)
    }

    fn reset(&mut self) -> Result<()> {
        let dev = Device::open(&self.node).map_err(|e| anyhow!("reopen {}: {e}", self.node))?;
        let mut dec = H264Decoder::new(dev).map_err(|e| anyhow!("i915-rs H.264 reinit: {e}"))?;
        dec.set_pipelined(true);
        self.dec = dec;
        self.conv.reset();
        self.pts_heap.clear();
        Ok(())
    }

    fn recycle_frame(&mut self, frame: VideoFrame) {
        self.dec.recycle(HwFrame {
            width: frame.width,
            height: frame.height,
            bit_depth: frame.bit_depth,
            nv12: frame.data,
        });
    }

    fn backend_name(&self) -> &'static str {
        "i915-rs HW (H.264)"
    }

    fn is_hardware(&self) -> bool {
        true
    }
}

// ============================================================================
// HEVC / H.265 Hardware Decoder (8-bit & 10-bit P010)
// ============================================================================

struct HevcHwDecoder {
    node: String,
    dec: HevcStreamDecoder,
    conv: HvccToAnnexB,
    annex_buf: Vec<u8>,
    pts_heap: BinaryHeap<Reverse<i64>>,
    last_pts: i64,
}

impl HevcHwDecoder {
    fn new(node: String, extradata: &[u8]) -> Result<Self> {
        let dev = Device::open(&node).map_err(|e| anyhow!("open {node}: {e}"))?;
        let mut dec =
            HevcStreamDecoder::new(dev).map_err(|e| anyhow!("i915-rs HEVC init: {e}"))?;
        dec.set_pipelined(true);
        Ok(Self {
            node,
            dec,
            conv: HvccToAnnexB::new(extradata),
            annex_buf: Vec::with_capacity(65536),
            pts_heap: BinaryHeap::new(),
            last_pts: 0,
        })
    }

    fn pop_pts(&mut self) -> i64 {
        if let Some(Reverse(p)) = self.pts_heap.pop() {
            self.last_pts = p;
            p
        } else {
            self.last_pts
        }
    }
}

impl VideoDecoder for HevcHwDecoder {
    fn decode(&mut self, packet: &Packet) -> Result<Vec<VideoFrame>> {
        self.conv
            .convert(&packet.data, packet.is_keyframe, &mut self.annex_buf);
        if self.annex_buf.is_empty() {
            return Ok(Vec::new());
        }
        self.pts_heap.push(Reverse(packet.pts_ns));

        let mut raw_frames = self
            .dec
            .push(&self.annex_buf)
            .map_err(|e| anyhow!("i915-rs HEVC decode: {e}"))?;
        while self.dec.has_backlog() {
            let more = self
                .dec
                .push(&[])
                .map_err(|e| anyhow!("i915-rs HEVC drain: {e}"))?;
            if more.is_empty() {
                break;
            }
            raw_frames.extend(more);
        }

        let mut out = Vec::with_capacity(raw_frames.len());
        for f in raw_frames {
            let pts = self.pop_pts();
            out.push(hw_frame_to_video_frame(f, pts, self.backend_name()));
        }
        Ok(out)
    }

    fn flush(&mut self) -> Result<Vec<VideoFrame>> {
        let raw_frames = self
            .dec
            .flush()
            .map_err(|e| anyhow!("i915-rs HEVC flush: {e}"))?;
        let mut out = Vec::with_capacity(raw_frames.len());
        for f in raw_frames {
            let pts = self.pop_pts();
            out.push(hw_frame_to_video_frame(f, pts, self.backend_name()));
        }
        Ok(out)
    }

    fn reset(&mut self) -> Result<()> {
        let dev = Device::open(&self.node).map_err(|e| anyhow!("reopen {}: {e}", self.node))?;
        let mut dec =
            HevcStreamDecoder::new(dev).map_err(|e| anyhow!("i915-rs HEVC reinit: {e}"))?;
        dec.set_pipelined(true);
        self.dec = dec;
        self.conv.reset();
        self.pts_heap.clear();
        Ok(())
    }

    fn recycle_frame(&mut self, frame: VideoFrame) {
        self.dec.recycle(HwFrame {
            width: frame.width,
            height: frame.height,
            bit_depth: frame.bit_depth,
            nv12: frame.data,
        });
    }

    fn backend_name(&self) -> &'static str {
        "i915-rs HW (HEVC)"
    }

    fn is_hardware(&self) -> bool {
        true
    }
}

// ============================================================================
// VP9 Hardware Decoder (8-bit & 10-bit P010)
// ============================================================================

struct Vp9HwDecoder {
    node: String,
    dec: Vp9Decoder,
}

impl Vp9HwDecoder {
    fn new(node: String) -> Result<Self> {
        let dev = Device::open(&node).map_err(|e| anyhow!("open {node}: {e}"))?;
        let mut dec = Vp9Decoder::new(dev).map_err(|e| anyhow!("i915-rs VP9 init: {e}"))?;
        // Non-pipelined keeps exact 1:1 PTS mapping even with VP9 invisible/altref frames.
        dec.set_pipelined(false);
        Ok(Self { node, dec })
    }
}

impl VideoDecoder for Vp9HwDecoder {
    fn decode(&mut self, packet: &Packet) -> Result<Vec<VideoFrame>> {
        if packet.data.is_empty() {
            return Ok(Vec::new());
        }
        let raw_frames = self
            .dec
            .push(&packet.data)
            .map_err(|e| anyhow!("i915-rs VP9 decode: {e}"))?;
        Ok(raw_frames
            .into_iter()
            .map(|f| hw_frame_to_video_frame(f, packet.pts_ns, self.backend_name()))
            .collect())
    }

    fn flush(&mut self) -> Result<Vec<VideoFrame>> {
        let raw_frames = self
            .dec
            .flush()
            .map_err(|e| anyhow!("i915-rs VP9 flush: {e}"))?;
        Ok(raw_frames
            .into_iter()
            .map(|f| hw_frame_to_video_frame(f, 0, self.backend_name()))
            .collect())
    }

    fn reset(&mut self) -> Result<()> {
        let dev = Device::open(&self.node).map_err(|e| anyhow!("reopen {}: {e}", self.node))?;
        let mut dec = Vp9Decoder::new(dev).map_err(|e| anyhow!("i915-rs VP9 reinit: {e}"))?;
        dec.set_pipelined(false);
        self.dec = dec;
        Ok(())
    }

    fn recycle_frame(&mut self, frame: VideoFrame) {
        self.dec.recycle(HwFrame {
            width: frame.width,
            height: frame.height,
            bit_depth: frame.bit_depth,
            nv12: frame.data,
        });
    }

    fn backend_name(&self) -> &'static str {
        "i915-rs HW (VP9)"
    }

    fn is_hardware(&self) -> bool {
        true
    }
}

// ============================================================================
// AV1 Hardware Decoder (8-bit & 10-bit P010)
// ============================================================================

struct Av1HwDecoder {
    node: String,
    dec: Av1Decoder,
}

impl Av1HwDecoder {
    fn new(node: String) -> Result<Self> {
        let dev = Device::open(&node).map_err(|e| anyhow!("open {node}: {e}"))?;
        let mut dec = Av1Decoder::new(dev).map_err(|e| anyhow!("i915-rs AV1 init: {e}"))?;
        dec.set_pipelined(false);
        Ok(Self { node, dec })
    }
}

impl VideoDecoder for Av1HwDecoder {
    fn decode(&mut self, packet: &Packet) -> Result<Vec<VideoFrame>> {
        if packet.data.is_empty() {
            return Ok(Vec::new());
        }
        let mut raw_frames = self
            .dec
            .push(&packet.data)
            .map_err(|e| anyhow!("i915-rs AV1 decode: {e}"))?;
        while self.dec.has_backlog() {
            let more = self
                .dec
                .push(&[])
                .map_err(|e| anyhow!("i915-rs AV1 drain: {e}"))?;
            if more.is_empty() {
                break;
            }
            raw_frames.extend(more);
        }
        Ok(raw_frames
            .into_iter()
            .map(|f| hw_frame_to_video_frame(f, packet.pts_ns, self.backend_name()))
            .collect())
    }

    fn flush(&mut self) -> Result<Vec<VideoFrame>> {
        let raw_frames = self
            .dec
            .flush()
            .map_err(|e| anyhow!("i915-rs AV1 flush: {e}"))?;
        Ok(raw_frames
            .into_iter()
            .map(|f| hw_frame_to_video_frame(f, 0, self.backend_name()))
            .collect())
    }

    fn reset(&mut self) -> Result<()> {
        let dev = Device::open(&self.node).map_err(|e| anyhow!("reopen {}: {e}", self.node))?;
        let mut dec = Av1Decoder::new(dev).map_err(|e| anyhow!("i915-rs AV1 reinit: {e}"))?;
        dec.set_pipelined(false);
        self.dec = dec;
        Ok(())
    }

    fn recycle_frame(&mut self, frame: VideoFrame) {
        self.dec.recycle(HwFrame {
            width: frame.width,
            height: frame.height,
            bit_depth: frame.bit_depth,
            nv12: frame.data,
        });
    }

    fn backend_name(&self) -> &'static str {
        "i915-rs HW (AV1)"
    }

    fn is_hardware(&self) -> bool {
        true
    }
}
