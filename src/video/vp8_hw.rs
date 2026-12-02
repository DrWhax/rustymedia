//! Pure-Rust RFC 6386 VP8 frame header parser + Intel Gen12 `i915-rs` hardware VP8 decoder.

use super::hw_zc::alloc_surface_id;
use super::{DmabufSurface, I915_FORMAT_MOD_Y_TILED, VideoDecoder, VideoFrame};
use crate::demux::Packet;
use anyhow::{Result, anyhow, bail};
use i915_rs::drm::{Bo, Context, Device};
use i915_rs::legacy::{Vp8Params, Vp8State, decode_vp8};
use i915_rs::surface::{Detile, Nv12Layout};
use std::os::fd::OwnedFd;
use std::rc::Rc;
use std::sync::Arc;
use vp8_decoder::tables::{
    COEFF_UPDATE_PROBS, DEFAULT_COEFF_PROBS, DEFAULT_MV_PROBS, DEFAULT_UV_MODE_PROBS,
    DEFAULT_YMODE_PROBS, KF_UV_MODE_PROBS, KF_YMODE_PROBS, MV_UPDATE_PROBS,
};

struct BoolDecoder<'a> {
    data: &'a [u8],
    pos: usize,
    value: u32,
    range: u32,
    bit_count: i32,
}

impl<'a> BoolDecoder<'a> {
    fn new(data: &'a [u8]) -> Result<Self> {
        if data.len() < 2 {
            bail!("VP8 partition 0 too short");
        }
        let value = ((data[0] as u32) << 8) | (data[1] as u32);
        Ok(Self {
            data,
            pos: 2,
            value,
            range: 255,
            bit_count: 8,
        })
    }

    fn read_bool(&mut self, prob: u8) -> u8 {
        let split = 1 + (((self.range - 1) * prob as u32) >> 8);
        let split_shifted = split << 8;
        let bit = if self.value >= split_shifted {
            self.value -= split_shifted;
            self.range -= split;
            1
        } else {
            self.range = split;
            0
        };
        while self.range < 128 {
            self.range <<= 1;
            self.value <<= 1;
            self.bit_count -= 1;
            if self.bit_count == 0 {
                let next = self.data.get(self.pos).copied().unwrap_or(0) as u32;
                self.pos = (self.pos + 1).min(self.data.len());
                self.value |= next;
                self.bit_count = 8;
            }
        }
        bit
    }

    fn read_flag(&mut self) -> bool {
        self.read_bool(128) != 0
    }

    fn read_uint(&mut self, bits: u32) -> u32 {
        let mut v = 0u32;
        for _ in 0..bits {
            v = (v << 1) | self.read_bool(128) as u32;
        }
        v
    }

    fn read_signed(&mut self, bits: u32) -> i32 {
        let mag = self.read_uint(bits) as i32;
        if self.read_flag() { -mag } else { mag }
    }

    /// Returns `(macroblock_offset_bits, bool_range, bool_value_top8, bool_count_va)` matching
    /// VA-API `VABoolCoderContextVPX` & `i915_rs::legacy::decode_vp8`.
    fn va_state(&self) -> (u32, u8, u8, u8) {
        // Total bits pulled into `value` is `pos * 8`, unread bits in low part = `bit_count`,
        // top 8 bits are currently in `value >> 8`.
        // VA-API macroblock_offset is bits consumed from start of partition 0 BEFORE the 8-bit window:
        // Wait: `pos * 8 - 8 - bit_count` = exact bits shifted out.
        let consumed = (self.pos as i32) * 8 - 8 - self.bit_count;
        let mb_offset = consumed.max(0) as u32;
        let range = self.range as u8;
        let value = ((self.value >> 8) & 0xFF) as u8;
        let count = self.bit_count.clamp(0, 8) as u8;
        (mb_offset, range, value, count)
    }
}

#[derive(Clone)]
struct PersistentProbs {
    coeff: [[[[u8; 11]; 3]; 8]; 4],
    mv: [[u8; 19]; 2],
    y_mode: [u8; 4],
    uv_mode: [u8; 3],
}

impl Default for PersistentProbs {
    fn default() -> Self {
        Self {
            coeff: DEFAULT_COEFF_PROBS,
            mv: DEFAULT_MV_PROBS,
            y_mode: DEFAULT_YMODE_PROBS,
            uv_mode: DEFAULT_UV_MODE_PROBS,
        }
    }
}

#[derive(Clone, Default)]
struct SegmentState {
    enabled: bool,
    abs_delta: bool,
    quant_delta: [i8; 4],
    lf_delta: [i8; 4],
    tree_probs: [u8; 3],
}

#[derive(Clone, Default)]
struct LoopFilterDeltaState {
    enabled: bool,
    ref_deltas: [i8; 4],
    mode_deltas: [i8; 4],
}

struct RefSurface {
    bo: Bo,
    layout: Nv12Layout,
    dmabuf: Option<(Arc<OwnedFd>, u64)>,
    guard: Arc<()>,
}

pub struct Vp8HwDecoder {
    dev: Device,
    ctx: Context,
    state: Vp8State,
    detile: Detile,
    zero_copy: bool,
    width: u32,
    height: u32,
    probs: PersistentProbs,
    seg: SegmentState,
    lf_deltas: LoopFilterDeltaState,
    pool: Vec<Rc<RefSurface>>,
    ref_last: Option<Rc<RefSurface>>,
    ref_golden: Option<Rc<RefSurface>>,
    ref_altref: Option<Rc<RefSurface>>,
}

impl Vp8HwDecoder {
    pub fn new(dev: Device, zero_copy: bool) -> Result<Self> {
        let ctx = dev.create_context()?;
        Ok(Self {
            dev,
            ctx,
            state: Vp8State::default(),
            detile: Detile::default(),
            zero_copy,
            width: 0,
            height: 0,
            probs: PersistentProbs::default(),
            seg: SegmentState::default(),
            lf_deltas: LoopFilterDeltaState::default(),
            pool: Vec::new(),
            ref_last: None,
            ref_golden: None,
            ref_altref: None,
        })
    }

    fn acquire_surface(&mut self, layout: Nv12Layout) -> Result<Rc<RefSurface>> {
        self.pool.retain(|s| {
            s.layout == layout || Rc::strong_count(s) > 1 || Arc::strong_count(&s.guard) > 1
        });
        if let Some(s) = self.pool.iter().find(|s| {
            s.layout == layout
                && Rc::strong_count(s) == 1
                && Arc::strong_count(&s.guard) == 1
                && s.bo.waiter().is_none()
        }) {
            return Ok(s.clone());
        }
        let bo = self.dev.create_bo(layout.size())?;
        let dmabuf = if self.zero_copy {
            let fd = Arc::new(bo.export_dmabuf()?);
            Some((fd, alloc_surface_id()))
        } else {
            None
        };
        let s = Rc::new(RefSurface {
            bo,
            layout,
            dmabuf,
            guard: Arc::new(()),
        });
        self.pool.push(s.clone());
        Ok(s)
    }

    fn decode_vp8_frame(&mut self, data: &[u8], pts_ns: i64) -> Result<Option<VideoFrame>> {
        if data.len() < 3 {
            return Ok(None);
        }

        // 3-byte uncompressed frame tag (RFC 6386 Section 9.1)
        let tag = (data[0] as u32) | ((data[1] as u32) << 8) | ((data[2] as u32) << 16);
        let key_frame = (tag & 1) == 0;
        let version = ((tag >> 1) & 7) as u8;
        let show_frame = ((tag >> 4) & 1) != 0;
        let first_part_size = (tag >> 5) as usize;

        let slice_data_offset: usize;
        if key_frame {
            if data.len() < 10 {
                bail!("VP8 keyframe header truncated");
            }
            if data[3] != 0x9D || data[4] != 0x01 || data[5] != 0x2A {
                bail!("VP8 invalid keyframe start code");
            }
            let raw_w = u16::from_le_bytes([data[6], data[7]]);
            let raw_h = u16::from_le_bytes([data[8], data[9]]);
            self.width = (raw_w & 0x3FFF) as u32;
            self.height = (raw_h & 0x3FFF) as u32;
            slice_data_offset = 10;

            self.probs = PersistentProbs::default();
            self.seg = SegmentState::default();
            self.seg.tree_probs = [255; 3];
            self.lf_deltas = LoopFilterDeltaState::default();
        } else {
            if self.width == 0 || self.height == 0 || self.ref_last.is_none() {
                // Waiting for first keyframe after open/seek
                return Ok(None);
            }
            slice_data_offset = 3;
        }

        if slice_data_offset + first_part_size > data.len() {
            bail!("VP8 partition 0 exceeds frame length");
        }
        let part0 = &data[slice_data_offset..slice_data_offset + first_part_size];
        let mut bd = BoolDecoder::new(part0)?;

        if key_frame {
            let _color_space = bd.read_flag();
            let _clamping_type = bd.read_flag();
        }

        // Segmentation (RFC 6386 Section 9.3)
        self.seg.enabled = bd.read_flag();
        let mut update_mb_seg_map = false;
        if self.seg.enabled {
            update_mb_seg_map = bd.read_flag();
            let update_seg_data = bd.read_flag();
            if update_seg_data {
                self.seg.abs_delta = bd.read_flag();
                for q in &mut self.seg.quant_delta {
                    *q = if bd.read_flag() {
                        bd.read_signed(7) as i8
                    } else {
                        0
                    };
                }
                for lf in &mut self.seg.lf_delta {
                    *lf = if bd.read_flag() {
                        bd.read_signed(6) as i8
                    } else {
                        0
                    };
                }
            }
            if update_mb_seg_map {
                for p in &mut self.seg.tree_probs {
                    *p = if bd.read_flag() {
                        bd.read_uint(8) as u8
                    } else {
                        255
                    };
                }
            }
        }

        // Loop filter header (RFC 6386 Section 9.4)
        let filter_type = bd.read_flag();
        let lf_level = bd.read_uint(6) as i32;
        let sharpness_level = bd.read_uint(3) as u8;

        self.lf_deltas.enabled = bd.read_flag();
        if self.lf_deltas.enabled {
            let delta_update = bd.read_flag();
            if delta_update {
                for d in &mut self.lf_deltas.ref_deltas {
                    if bd.read_flag() {
                        *d = bd.read_signed(6) as i8;
                    }
                }
                for d in &mut self.lf_deltas.mode_deltas {
                    if bd.read_flag() {
                        *d = bd.read_signed(6) as i8;
                    }
                }
            }
        }

        // Token partitions (RFC 6386 Section 9.5)
        let log2_tok_parts = bd.read_uint(2) as usize;
        let num_tok_parts = 1usize << log2_tok_parts;

        // Quantization indices (RFC 6386 Section 9.6)
        let y_ac_qi = bd.read_uint(7) as i32;
        let y_dc_delta = if bd.read_flag() { bd.read_signed(4) } else { 0 };
        let y2_dc_delta = if bd.read_flag() { bd.read_signed(4) } else { 0 };
        let y2_ac_delta = if bd.read_flag() { bd.read_signed(4) } else { 0 };
        let uv_dc_delta = if bd.read_flag() { bd.read_signed(4) } else { 0 };
        let uv_ac_delta = if bd.read_flag() { bd.read_signed(4) } else { 0 };

        // Reference frame management flags (RFC 6386 Section 9.7)
        let mut refresh_golden = false;
        let mut refresh_altref = false;
        let mut copy_buffer_to_golden = 0u32;
        let mut copy_buffer_to_altref = 0u32;
        let mut sign_bias_golden = false;
        let mut sign_bias_alternate = false;
        let refresh_entropy_probs: bool;
        let mut refresh_last = true;

        if key_frame {
            refresh_entropy_probs = bd.read_flag();
        } else {
            refresh_golden = bd.read_flag();
            refresh_altref = bd.read_flag();
            if !refresh_golden {
                copy_buffer_to_golden = bd.read_uint(2);
            }
            if !refresh_altref {
                copy_buffer_to_altref = bd.read_uint(2);
            }
            sign_bias_golden = bd.read_flag();
            sign_bias_alternate = bd.read_flag();
            refresh_entropy_probs = bd.read_flag();
            refresh_last = bd.read_flag();
        }

        // Save persistent probabilities if refresh_entropy_probs == false
        let saved_probs = if !refresh_entropy_probs {
            Some(self.probs.clone())
        } else {
            None
        };

        // Token probability updates (RFC 6386 Section 9.9 / 13.4)
        for i in 0..4 {
            for j in 0..8 {
                for k in 0..3 {
                    for l in 0..11 {
                        if bd.read_bool(COEFF_UPDATE_PROBS[i][j][k][l]) != 0 {
                            self.probs.coeff[i][j][k][l] = bd.read_uint(8) as u8;
                        }
                    }
                }
            }
        }

        // mb_no_coeff_skip (RFC 6386 Section 9.10)
        let mb_no_coeff_skip = bd.read_flag();
        let prob_skip_false = if mb_no_coeff_skip {
            bd.read_uint(8) as u8
        } else {
            0
        };

        // Interframe mode & MV probabilities
        let mut prob_intra = 0u8;
        let mut prob_last = 0u8;
        let mut prob_gf = 0u8;
        if !key_frame {
            prob_intra = bd.read_uint(8) as u8;
            prob_last = bd.read_uint(8) as u8;
            prob_gf = bd.read_uint(8) as u8;

            if bd.read_flag() {
                for p in &mut self.probs.y_mode {
                    *p = bd.read_uint(8) as u8;
                }
            }
            if bd.read_flag() {
                for p in &mut self.probs.uv_mode {
                    *p = bd.read_uint(8) as u8;
                }
            }
            for comp in 0..2 {
                for i in 0..19 {
                    if bd.read_bool(MV_UPDATE_PROBS[comp][i]) != 0 {
                        let v = bd.read_uint(7) as u8;
                        self.probs.mv[comp][i] = if v == 0 { 1 } else { v << 1 };
                    }
                }
            }
        }

        // Capture bool coder state right at the start of macroblock data
        let (macroblock_offset, bool_range, bool_value, bool_count) = bd.va_state();

        // Compute per-segment quantization indices & loop filter levels
        let mut quant_index = [[0u16; 6]; 4];
        let mut loop_filter_level = [0u8; 4];
        for seg in 0..4 {
            let base_q = if self.seg.enabled {
                if self.seg.abs_delta {
                    self.seg.quant_delta[seg] as i32
                } else {
                    y_ac_qi + self.seg.quant_delta[seg] as i32
                }
            } else {
                y_ac_qi
            };
            let clamp_q = |v: i32| v.clamp(0, 127) as u16;
            quant_index[seg] = [
                clamp_q(base_q),
                clamp_q(base_q + y_dc_delta),
                clamp_q(base_q + y2_dc_delta),
                clamp_q(base_q + y2_ac_delta),
                clamp_q(base_q + uv_dc_delta),
                clamp_q(base_q + uv_ac_delta),
            ];

            let lf = if self.seg.enabled {
                if self.seg.abs_delta {
                    self.seg.lf_delta[seg] as i32
                } else {
                    lf_level + self.seg.lf_delta[seg] as i32
                }
            } else {
                lf_level
            };
            loop_filter_level[seg] = lf.clamp(0, 63) as u8;
        }

        // Flatten coeff_probs [4][8][3][11] -> [u8; 1056]
        let mut coeff_flat = [0u8; 1056];
        let mut idx = 0usize;
        for i in 0..4 {
            for j in 0..8 {
                for k in 0..3 {
                    for l in 0..11 {
                        coeff_flat[idx] = self.probs.coeff[i][j][k][l];
                        idx += 1;
                    }
                }
            }
        }

        // Compute partition sizes:
        // partition_size[0] = remaining bytes in partition 0 per VA-API / i915_rs::legacy::decode_vp8
        let mut partition_size = [0u32; 9];
        let consumed_bytes = ((macroblock_offset + 7) >> 3) as usize;
        partition_size[0] = first_part_size.saturating_sub(consumed_bytes) as u32;

        let tok_hdr_start = slice_data_offset + first_part_size;
        let tok_hdr_bytes = (num_tok_parts - 1) * 3;
        if tok_hdr_start + tok_hdr_bytes > data.len() {
            bail!("VP8 token partition size table truncated");
        }
        let mut tok_pos = tok_hdr_start + tok_hdr_bytes;
        for i in 0..(num_tok_parts - 1) {
            let p = tok_hdr_start + i * 3;
            let sz = (data[p] as u32) | ((data[p + 1] as u32) << 8) | ((data[p + 2] as u32) << 16);
            partition_size[1 + i] = sz;
            tok_pos += sz as usize;
        }
        if tok_pos > data.len() {
            bail!("VP8 token partition sizes exceed frame size");
        }
        partition_size[num_tok_parts] = (data.len() - tok_pos) as u32;

        let params = Vp8Params {
            width: self.width,
            height: self.height,
            key_frame,
            version,
            segmentation_enabled: self.seg.enabled,
            update_mb_seg_map,
            filter_type,
            sharpness_level,
            loop_filter_adj_enable: self.lf_deltas.enabled,
            sign_bias_golden,
            sign_bias_alternate,
            mb_no_coeff_skip,
            loop_filter_disable: lf_level == 0 && !self.seg.enabled,
            mb_segment_tree_probs: self.seg.tree_probs,
            loop_filter_level,
            loop_filter_deltas_ref: self.lf_deltas.ref_deltas,
            loop_filter_deltas_mode: self.lf_deltas.mode_deltas,
            prob_skip_false,
            prob_intra,
            prob_last,
            prob_gf,
            y_mode_probs: if key_frame {
                KF_YMODE_PROBS
            } else {
                self.probs.y_mode
            },
            uv_mode_probs: if key_frame {
                KF_UV_MODE_PROBS
            } else {
                self.probs.uv_mode
            },
            mv_probs: self.probs.mv,
            bool_range,
            bool_value,
            bool_count,
            quant_index,
            coeff_probs: coeff_flat,
            slice_data_offset: slice_data_offset as u32,
            macroblock_offset,
            num_partitions: (num_tok_parts + 1) as u8,
            partition_size,
        };

        // Acquire macroblock-aligned Y-tiled NV12 destination surface
        let layout = Nv12Layout::new(
            self.width.next_multiple_of(16),
            self.height.next_multiple_of(16),
        );
        let current = self.acquire_surface(layout)?;
        let refs = [
            self.ref_last.as_ref().map(|r| &r.bo),
            self.ref_golden.as_ref().map(|r| &r.bo),
            self.ref_altref.as_ref().map(|r| &r.bo),
        ];

        decode_vp8(
            &self.dev,
            &self.ctx,
            &mut self.state,
            &params,
            data,
            &current.bo,
            &layout,
            refs,
        )
        .map_err(|e| anyhow!("i915-rs VP8 hardware decode error: {e}"))?;

        // Restore probs if not persistent
        if let Some(prev) = saved_probs {
            self.probs = prev;
        }

        let out_frame = if show_frame {
            if let Some((ref fd, surface_id)) = current.dmabuf {
                let dmabuf = DmabufSurface {
                    fd: Arc::clone(fd),
                    surface_id,
                    coded_width: layout.width,
                    coded_height: layout.height,
                    crop_x: 0,
                    crop_y: 0,
                    pitch: layout.pitch,
                    chroma_offset: layout.pitch * layout.aligned_height,
                    modifier: I915_FORMAT_MOD_Y_TILED,
                    _display_guard: Some(Arc::clone(&current.guard)),
                };
                Some(VideoFrame::from_dmabuf(
                    self.width,
                    self.height,
                    8,
                    dmabuf,
                    pts_ns,
                    self.backend_name(),
                ))
            } else {
                if !current.bo.wait(5_000_000_000)? {
                    bail!("i915-rs VP8 hardware decode timed out");
                }
                let crop = [0, layout.width - self.width, 0, layout.height - self.height];
                let mut nv12 = Vec::new();
                let map = current.bo.map()?;
                let done = match layout.detile_direct(
                    current.bo.size(),
                    |band, out| map.scatter(band, out),
                    crop,
                    &mut nv12,
                )? {
                    Some(done) => done,
                    None => {
                        nv12.clear();
                        let read = |at: usize, into: &mut [u8]| map.read(at, into);
                        layout.detile(
                            current.bo.size(),
                            read,
                            crop,
                            1,
                            &mut self.detile,
                            &mut nv12,
                        )?
                    }
                };
                drop(map);
                if !done {
                    bail!("VP8 hardware detile failed");
                }
                Some(VideoFrame::from_nv12_or_p010(
                    self.width,
                    self.height,
                    8,
                    nv12,
                    pts_ns,
                    self.backend_name(),
                    true,
                ))
            }
        } else {
            None
        };

        // Update reference frame slots (RFC 6386 Section 9.7)
        if key_frame {
            self.ref_last = Some(current.clone());
            self.ref_golden = Some(current.clone());
            self.ref_altref = Some(current);
        } else {
            let old_last = self.ref_last.clone();
            let old_golden = self.ref_golden.clone();
            let old_altref = self.ref_altref.clone();

            if refresh_altref {
                self.ref_altref = Some(current.clone());
            } else {
                match copy_buffer_to_altref {
                    1 => self.ref_altref = old_last.clone(),
                    2 => self.ref_altref = old_golden.clone(),
                    _ => {}
                }
            }

            if refresh_golden {
                self.ref_golden = Some(current.clone());
            } else {
                match copy_buffer_to_golden {
                    1 => self.ref_golden = old_last.clone(),
                    2 => self.ref_golden = old_altref,
                    _ => {}
                }
            }

            if refresh_last {
                self.ref_last = Some(current);
            }
        }

        Ok(out_frame)
    }
}

impl VideoDecoder for Vp8HwDecoder {
    fn decode(&mut self, packet: &Packet) -> Result<Vec<VideoFrame>> {
        match self.decode_vp8_frame(&packet.data, packet.pts_ns)? {
            Some(frame) => Ok(vec![frame]),
            None => Ok(Vec::new()),
        }
    }

    fn flush(&mut self) -> Result<Vec<VideoFrame>> {
        Ok(Vec::new())
    }

    fn reset(&mut self) -> Result<()> {
        self.ref_last = None;
        self.ref_golden = None;
        self.ref_altref = None;
        self.pool.clear();
        self.probs = PersistentProbs::default();
        self.seg = SegmentState::default();
        self.lf_deltas = LoopFilterDeltaState::default();
        Ok(())
    }

    fn backend_name(&self) -> &'static str {
        if self.zero_copy {
            "i915-rs ZC (VP8)"
        } else {
            "i915-rs HW (VP8)"
        }
    }

    fn is_hardware(&self) -> bool {
        true
    }
}
