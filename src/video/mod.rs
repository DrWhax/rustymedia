pub mod bitstream;
#[cfg(all(target_os = "linux", feature = "hw-i915"))]
pub mod hw_i915;
#[cfg(all(target_os = "linux", feature = "hw-i915"))]
pub mod hw_zc;
#[cfg(all(target_os = "linux", feature = "hw-i915"))]
pub mod legacy_hw;
pub mod sw;
#[cfg(all(target_os = "linux", feature = "hw-i915"))]
pub mod vp8_hw;

use crate::demux::{Packet, VideoCodec, VideoTrackInfo};
use anyhow::{Result, bail};
#[cfg(target_os = "linux")]
use std::os::fd::OwnedFd;
#[cfg(target_os = "linux")]
use std::sync::Arc;

/// Intel Gen12 Y-tiled DRM format modifier (`I915_FORMAT_MOD_Y_TILED`).
#[cfg(target_os = "linux")]
pub const I915_FORMAT_MOD_Y_TILED: u64 = (1u64 << 56) | 2;

/// Zero-copy GPU-resident NV12/P010 surface exported via DMA-BUF.
#[cfg(target_os = "linux")]
#[derive(Debug, Clone)]
pub struct DmabufSurface {
    /// Exported PRIME DMA-BUF file descriptor (shared across pooled reuses).
    pub fd: Arc<OwnedFd>,
    /// Non-zero stable ID for pooled surfaces so the GL renderer can cache EGLImages/textures.
    /// Zero indicates a one-shot DMA-BUF imported and released per frame.
    pub surface_id: u64,
    /// Full coded luma plane width in pixels (before cropping).
    pub coded_width: u32,
    /// Full coded luma plane height in pixels (before cropping).
    pub coded_height: u32,
    /// Left crop offset in luma pixels.
    pub crop_x: u32,
    /// Top crop offset in luma pixels.
    pub crop_y: u32,
    /// Row stride in bytes (shared by luma and interleaved chroma planes).
    pub pitch: u32,
    /// Byte offset of the interleaved UV plane (`pitch * aligned_height`).
    pub chroma_offset: u32,
    /// DRM format modifier describing tiling (e.g. `I915_FORMAT_MOD_Y_TILED`).
    pub modifier: u64,
    /// Keeps pooled decoder surfaces from being overwritten while queued or displayed.
    pub _display_guard: Option<Arc<()>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PixelFormat {
    /// 8-bit 4:2:0 semi-planar: Y plane followed by interleaved UV plane.
    Nv12,
    /// 10-bit 4:2:0 semi-planar stored in upper 10 bits of little-endian u16:
    /// Y16 plane followed by interleaved UV16 plane.
    P010,
    /// 8-bit 4:2:0 planar: Y, U, V planes.
    I420,
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct VideoFrame {
    pub width: u32,
    pub height: u32,
    pub pts_ns: i64,
    pub format: PixelFormat,
    pub bit_depth: u8,
    pub y_stride: usize,
    pub uv_stride: usize,
    pub u_offset: usize,
    pub v_offset: usize,
    pub data: Vec<u8>,
    pub backend: &'static str,
    pub is_hardware: bool,
    #[cfg(target_os = "linux")]
    pub dmabuf: Option<DmabufSurface>,
}

impl VideoFrame {
    /// Create a zero-copy GPU DMA-BUF frame (no CPU pixel buffer allocated).
    #[cfg(target_os = "linux")]
    pub fn from_dmabuf(
        width: u32,
        height: u32,
        bit_depth: u8,
        dmabuf: DmabufSurface,
        pts_ns: i64,
        backend: &'static str,
    ) -> Self {
        let format = if bit_depth > 8 {
            PixelFormat::P010
        } else {
            PixelFormat::Nv12
        };
        Self {
            width,
            height,
            pts_ns,
            format,
            bit_depth,
            y_stride: dmabuf.pitch as usize,
            uv_stride: dmabuf.pitch as usize,
            u_offset: dmabuf.chroma_offset as usize,
            v_offset: dmabuf.chroma_offset as usize,
            data: Vec::new(),
            backend,
            is_hardware: true,
            dmabuf: Some(dmabuf),
        }
    }

    /// Create a packed NV12 or P010 frame directly from `i915-rs` frame bytes.
    pub fn from_nv12_or_p010(
        width: u32,
        height: u32,
        bit_depth: u8,
        nv12: Vec<u8>,
        pts_ns: i64,
        backend: &'static str,
        is_hardware: bool,
    ) -> Self {
        let bytes_per_sample = if bit_depth > 8 { 2 } else { 1 };
        let y_stride = width as usize * bytes_per_sample;
        let u_offset = y_stride * height as usize;
        let format = if bit_depth > 8 {
            PixelFormat::P010
        } else {
            PixelFormat::Nv12
        };
        Self {
            width,
            height,
            pts_ns,
            format,
            bit_depth,
            y_stride,
            uv_stride: y_stride,
            u_offset,
            v_offset: u_offset,
            data: nv12,
            backend,
            is_hardware,
            #[cfg(target_os = "linux")]
            dmabuf: None,
        }
    }

    /// Create a planar I420 frame by packing Y, U, V slices into a single buffer.
    pub fn from_i420(
        width: u32,
        height: u32,
        y: &[u8],
        y_stride: usize,
        u: &[u8],
        u_stride: usize,
        v: &[u8],
        v_stride: usize,
        pts_ns: i64,
        backend: &'static str,
    ) -> Self {
        let w = width as usize;
        let h = height as usize;
        let cw = w.div_ceil(2);
        let ch = h.div_ceil(2);
        let u_offset = w * h;
        let v_offset = u_offset + cw * ch;
        let mut data = vec![0u8; v_offset + cw * ch];

        for row in 0..h {
            let src_start = row * y_stride;
            let src_end = (src_start + w).min(y.len());
            if src_end > src_start {
                let dst_start = row * w;
                data[dst_start..dst_start + (src_end - src_start)]
                    .copy_from_slice(&y[src_start..src_end]);
            }
        }
        for row in 0..ch {
            let src_start = row * u_stride;
            let src_end = (src_start + cw).min(u.len());
            if src_end > src_start {
                let dst_start = u_offset + row * cw;
                data[dst_start..dst_start + (src_end - src_start)]
                    .copy_from_slice(&u[src_start..src_end]);
            }
        }
        for row in 0..ch {
            let src_start = row * v_stride;
            let src_end = (src_start + cw).min(v.len());
            if src_end > src_start {
                let dst_start = v_offset + row * cw;
                data[dst_start..dst_start + (src_end - src_start)]
                    .copy_from_slice(&v[src_start..src_end]);
            }
        }

        Self {
            width,
            height,
            pts_ns,
            format: PixelFormat::I420,
            bit_depth: 8,
            y_stride: w,
            uv_stride: cw,
            u_offset,
            v_offset,
            data,
            backend,
            is_hardware: false,
            #[cfg(target_os = "linux")]
            dmabuf: None,
        }
    }

    /// CPU fallback conversion to RGBA8888 (used by headless verification/tests or fallback).
    pub fn to_rgba8(&self) -> Vec<u8> {
        let w = self.width as usize;
        let h = self.height as usize;
        let bt709 = self.height >= 720;
        let mut rgba = vec![255u8; w * h * 4];
        match self.format {
            PixelFormat::Nv12 => {
                for y in 0..h {
                    let y_row = y * self.y_stride;
                    let uv_row = self.u_offset + (y / 2) * self.uv_stride;
                    for x in 0..w {
                        let yv = self.data.get(y_row + x).copied().unwrap_or(16) as f32;
                        let uv_idx = uv_row + (x & !1);
                        let u = self.data.get(uv_idx).copied().unwrap_or(128) as f32;
                        let v = self.data.get(uv_idx + 1).copied().unwrap_or(128) as f32;
                        let (r, g, b) = yuv_to_rgb(yv, u, v, bt709);
                        let p = (y * w + x) * 4;
                        rgba[p] = r;
                        rgba[p + 1] = g;
                        rgba[p + 2] = b;
                    }
                }
            }
            PixelFormat::P010 => {
                for y in 0..h {
                    let y_row = y * self.y_stride;
                    let uv_row = self.u_offset + (y / 2) * self.uv_stride;
                    for x in 0..w {
                        let yi = y_row + x * 2;
                        let y16 = if yi + 1 < self.data.len() {
                            u16::from_le_bytes([self.data[yi], self.data[yi + 1]])
                        } else {
                            16 << 8
                        };
                        let uvi = uv_row + (x & !1) * 2;
                        let u16v = if uvi + 1 < self.data.len() {
                            u16::from_le_bytes([self.data[uvi], self.data[uvi + 1]])
                        } else {
                            128 << 8
                        };
                        let v16v = if uvi + 3 < self.data.len() {
                            u16::from_le_bytes([self.data[uvi + 2], self.data[uvi + 3]])
                        } else {
                            128 << 8
                        };
                        let (r, g, b) = yuv_to_rgb(
                            (y16 >> 8) as f32,
                            (u16v >> 8) as f32,
                            (v16v >> 8) as f32,
                            bt709,
                        );
                        let p = (y * w + x) * 4;
                        rgba[p] = r;
                        rgba[p + 1] = g;
                        rgba[p + 2] = b;
                    }
                }
            }
            PixelFormat::I420 => {
                for y in 0..h {
                    let y_row = y * self.y_stride;
                    let u_row = self.u_offset + (y / 2) * self.uv_stride;
                    let v_row = self.v_offset + (y / 2) * self.uv_stride;
                    for x in 0..w {
                        let yv = self.data.get(y_row + x).copied().unwrap_or(16) as f32;
                        let u = self.data.get(u_row + x / 2).copied().unwrap_or(128) as f32;
                        let v = self.data.get(v_row + x / 2).copied().unwrap_or(128) as f32;
                        let (r, g, b) = yuv_to_rgb(yv, u, v, bt709);
                        let p = (y * w + x) * 4;
                        rgba[p] = r;
                        rgba[p + 1] = g;
                        rgba[p + 2] = b;
                    }
                }
            }
        }
        rgba
    }
}

#[inline]
fn yuv_to_rgb(y: f32, u: f32, v: f32, bt709: bool) -> (u8, u8, u8) {
    let c = (y - 16.0) * 1.164383;
    let d = u - 128.0;
    let e = v - 128.0;
    let (r, g, b) = if bt709 {
        (
            c + 1.792741 * e,
            c - 0.213249 * d - 0.532909 * e,
            c + 2.112402 * d,
        )
    } else {
        (
            c + 1.596027 * e,
            c - 0.391762 * d - 0.812968 * e,
            c + 2.017232 * d,
        )
    };
    (
        r.clamp(0.0, 255.0) as u8,
        g.clamp(0.0, 255.0) as u8,
        b.clamp(0.0, 255.0) as u8,
    )
}

pub trait VideoDecoder {
    fn decode(&mut self, packet: &Packet) -> Result<Vec<VideoFrame>>;
    fn flush(&mut self) -> Result<Vec<VideoFrame>>;
    fn reset(&mut self) -> Result<()>;
    fn recycle_frame(&mut self, _frame: VideoFrame) {}
    fn backend_name(&self) -> &'static str;
    fn is_hardware(&self) -> bool;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecodePreference {
    /// Prefer hardware decoding (`i915-rs`), fall back to software when available.
    Auto,
    /// Require hardware decoding (`i915-rs`) for supported codecs.
    HardwareOnly,
    /// Prefer software decoding when available.
    SoftwareOnly,
}

pub fn create_video_decoder(
    track: &VideoTrackInfo,
    pref: DecodePreference,
    render_node: Option<&str>,
    zero_copy: bool,
) -> Result<Box<dyn VideoDecoder>> {
    match track.codec {
        VideoCodec::Wmv2 | VideoCodec::Wmv3 | VideoCodec::Vc1 => {
            return sw::create_wmv_decoder(track);
        }
        _ => {}
    }

    #[cfg(all(target_os = "linux", feature = "hw-i915"))]
    if pref != DecodePreference::SoftwareOnly {
        match hw_i915::create_hw_decoder(track, render_node, zero_copy) {
            Ok(dec) => {
                log::info!(
                    "Video track {} ({}) using {} hardware decoder",
                    track.id,
                    track.codec,
                    dec.backend_name()
                );
                return Ok(dec);
            }
            Err(err) => {
                if pref == DecodePreference::HardwareOnly {
                    return Err(err);
                }
                log::warn!(
                    "i915-rs hardware decode init failed for {}: {err}; trying software fallback",
                    track.codec
                );
            }
        }
    }

    #[cfg(not(all(target_os = "linux", feature = "hw-i915")))]
    let _ = (render_node, zero_copy);

    if track.codec == VideoCodec::Vp8 {
        return Ok(Box::new(sw::Vp8SwDecoder::new()));
    }

    bail!(
        "No available decoder for video codec {} (preference: {:?})",
        track.codec,
        pref
    )
}
