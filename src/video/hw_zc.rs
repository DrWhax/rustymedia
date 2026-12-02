//! Zero-copy DMA-BUF hardware video decoders for Intel Gen12 (`i915-rs`).
//!
//! Drives `i915-rs`'s public stateless GPU decode APIs asynchronously (`VCS0`) and
//! exports Y-tiled NV12 / P010 surfaces via PRIME DMA-BUF (`export_dmabuf()`)
//! with pooled buffer reuse so 1080p and 4K60 streams run with zero CPU readback
//! and zero per-frame buffer allocations in steady state.

use super::bitstream::{AvccToAnnexB, HvccToAnnexB};
use super::{DmabufSurface, I915_FORMAT_MOD_Y_TILED, VideoDecoder, VideoFrame};
use crate::demux::Packet;
use anyhow::{Result, anyhow};
use i915_rs::av1;
use i915_rs::av1::frame::{
    FrameHeader as Av1FrameHeader, NUM_REF_FRAMES as AV1_REF_FRAMES, RefInfo as Av1RefInfo,
    parse_frame_header as av1_parse_frame_header, parse_tile_group as av1_parse_tile_group,
};
use i915_rs::av1::seq::SequenceHeader as Av1SeqHeader;
use i915_rs::av1dec::{Av1Decoder, Decoded as Av1Decoded, StatelessTile as Av1StatelessTile};
use i915_rs::dpb::{Dpb, RefPic};
use i915_rs::drm::{Bo, Context, Device};
use i915_rs::h264::{self, Pps as H264Pps, SliceHeader as H264SliceHeader, Sps as H264Sps, Structure};
use i915_rs::hcp::{HevcPic, HevcSliceState, HevcWeight, Vp9Segment};
use i915_rs::hevc::{
    self, NAL_AUD, NAL_CRA, NAL_EOB, NAL_EOS, NAL_PPS as HEVC_NAL_PPS, NAL_SPS as HEVC_NAL_SPS,
    NalHeader as HevcNalHeader, Pps as HevcPps, SLICE_B as HEVC_SLICE_B, SLICE_I as HEVC_SLICE_I,
    SliceHeader as HevcSliceHeader, Sps as HevcSps,
};
use i915_rs::hevcdec::{
    Decoded as HevcDecoded, HevcDecoder, HevcParams, HevcReference, HevcSlice,
    MAX_REFERENCES as HEVC_MAX_REFERENCES,
};
use i915_rs::stateless::{
    H264ListEntry, H264Reference, H264Slice, Surface as H264Surface, decode_h264_async,
};
use i915_rs::surface::Nv12Layout;
use i915_rs::vp9::{
    self, FEATURE_FILTER, FEATURE_QUANTISER, FEATURE_REFERENCE, FEATURE_SKIP,
    FrameHeader as Vp9FrameHeader, REF_SLOTS as VP9_REF_SLOTS, REFS as VP9_REFS,
    SEGMENTS as VP9_SEGMENTS,
};
use i915_rs::vp9::tables::{AC_Q, AC_Q_10, DC_Q, DC_Q_10};
use i915_rs::vp9dec::{Decoded as Vp9Decoded, Vp9Decoder, Vp9Params};
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::os::fd::OwnedFd;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_SURFACE_ID: AtomicU64 = AtomicU64::new(1);

pub(crate) fn alloc_surface_id() -> u64 {
    NEXT_SURFACE_ID.fetch_add(1, Ordering::Relaxed)
}

fn dmabuf_from_layout(
    fd: Arc<OwnedFd>,
    surface_id: u64,
    layout: &Nv12Layout,
    bit_depth: u8,
    crop_x: u32,
    crop_y: u32,
    display_guard: Option<Arc<()>>,
) -> DmabufSurface {
    let bytes_per_sample = if bit_depth > 8 { 2 } else { 1 };
    DmabufSurface {
        fd,
        surface_id,
        coded_width: layout.width / bytes_per_sample,
        coded_height: layout.height,
        crop_x,
        crop_y,
        pitch: layout.pitch,
        chroma_offset: layout.pitch * layout.aligned_height,
        modifier: I915_FORMAT_MOD_Y_TILED,
        _display_guard: display_guard,
    }
}

// ============================================================================
// H.264 / AVC Zero-Copy DMA-BUF Decoder
// ============================================================================

const H264_MAX_PICTURE_BYTES: usize = 64 << 20;
const H264_MAX_PPS_BYTES: usize = 64 << 10;

struct H264PoolSlot {
    surface: Rc<H264Surface>,
    fd: Arc<OwnedFd>,
    surface_id: u64,
    guard: Arc<()>,
}

#[derive(Clone)]
struct H264Stored {
    surface: Rc<H264Surface>,
    id: u16,
    referenced_ids: Vec<u16>,
}

struct H264Pair {
    slot_idx: usize,
    surface: Rc<H264Surface>,
    id: u16,
    key: (u64, i32),
    crop: [u32; 4],
    display: (u32, u32),
}

struct H264PendingOut {
    key: (u64, i32),
    width: u32,
    height: u32,
    dmabuf: DmabufSurface,
}

pub struct H264ZcDecoder {
    node: String,
    dev: Device,
    ctx: Context,
    conv: AvccToAnnexB,
    annex_buf: Vec<u8>,
    nal_buf: Vec<u8>,
    sps: Vec<Option<H264Sps>>,
    pps: Vec<Option<H264Pps>>,
    pending: Vec<(H264SliceHeader, Vec<u8>)>,
    dpb: Dpb<H264Stored>,
    pool: Vec<H264PoolSlot>,
    next_id: u16,
    sequence: u64,
    output_from: Option<(u64, i32)>,
    recovery_sei: Option<u32>,
    awaiting_frame_num: Option<u32>,
    recovering_frame: bool,
    pair: Option<H264Pair>,
    reorder_depth: usize,
    reorder_buf: Vec<H264PendingOut>,
    pts_heap: BinaryHeap<Reverse<i64>>,
    last_pts: i64,
}

impl H264ZcDecoder {
    pub fn new(node: String, extradata: &[u8]) -> Result<Self> {
        let dev = Device::open(&node).map_err(|e| anyhow!("open {node}: {e}"))?;
        let ctx = dev.create_context().map_err(|e| anyhow!("i915-rs context: {e}"))?;
        Ok(Self {
            node,
            dev,
            ctx,
            conv: AvccToAnnexB::new(extradata),
            annex_buf: Vec::with_capacity(65536),
            nal_buf: Vec::new(),
            sps: vec![None; 32],
            pps: vec![None; 256],
            pending: Vec::new(),
            dpb: Dpb::default(),
            pool: Vec::new(),
            next_id: 0,
            sequence: 0,
            output_from: None,
            recovery_sei: None,
            awaiting_frame_num: None,
            recovering_frame: false,
            pair: None,
            reorder_depth: 16,
            reorder_buf: Vec::new(),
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

    fn params(&self, pps_id: u8) -> Option<(&H264Sps, &H264Pps)> {
        let pps = self.pps[pps_id as usize].as_ref()?;
        let sps = self.sps[pps.sps_id as usize].as_ref()?;
        Some((sps, pps))
    }

    fn acquire_slot(&mut self, width: u32, height: u32) -> Result<usize> {
        let target_layout = Nv12Layout::new(width.next_multiple_of(16), height.next_multiple_of(16));
        // Evict idle slots of mismatched geometry
        self.pool.retain(|s| {
            s.surface.layout == target_layout
                || Rc::strong_count(&s.surface) > 1
                || Arc::strong_count(&s.guard) > 1
        });
        for (idx, slot) in self.pool.iter().enumerate() {
            if slot.surface.layout == target_layout
                && Rc::strong_count(&slot.surface) == 1
                && Arc::strong_count(&slot.guard) == 1
                && slot.surface.picture().waiter().is_none()
            {
                return Ok(idx);
            }
        }
        let surface = Rc::new(
            H264Surface::new(&self.dev, width, height)
                .map_err(|e| anyhow!("H.264 surface alloc: {e}"))?,
        );
        let fd = Arc::new(
            surface
                .picture()
                .export_dmabuf()
                .map_err(|e| anyhow!("H.264 export_dmabuf: {e}"))?,
        );
        let slot = H264PoolSlot {
            surface,
            fd,
            surface_id: alloc_surface_id(),
            guard: Arc::new(()),
        };
        self.pool.push(slot);
        Ok(self.pool.len() - 1)
    }

    fn fresh_id(&mut self) -> u16 {
        loop {
            let id = self.next_id;
            self.next_id = if id >= 0xfffe { 0 } else { id + 1 };
            let taken = self
                .dpb
                .refs()
                .iter()
                .flat_map(|r| &r.data)
                .any(|d| d.id == id || d.referenced_ids.contains(&id));
            if !taken {
                return id;
            }
        }
    }

    fn emit_slot(
        &mut self,
        slot_idx: usize,
        crop: [u32; 4],
        display: (u32, u32),
        key: (u64, i32),
        ready: &mut Vec<VideoFrame>,
    ) {
        if std::mem::take(&mut self.recovering_frame) {
            self.output_from = Some(key);
        }
        if self.output_from.is_none_or(|from| key < from) {
            return;
        }
        let slot = &self.pool[slot_idx];
        let dmabuf = dmabuf_from_layout(
            Arc::clone(&slot.fd),
            slot.surface_id,
            &slot.surface.layout,
            8,
            crop[0],
            crop[2],
            Some(Arc::clone(&slot.guard)),
        );
        self.reorder_buf.push(H264PendingOut {
            key,
            width: display.0,
            height: display.1,
            dmabuf,
        });
        self.release(self.reorder_depth, key.0, ready);
    }

    fn release(&mut self, keep: usize, sequence: u64, ready: &mut Vec<VideoFrame>) {
        loop {
            let Some(next) = (0..self.reorder_buf.len()).min_by_key(|&i| self.reorder_buf[i].key)
            else {
                return;
            };
            if self.reorder_buf.len() <= keep && self.reorder_buf[next].key.0 >= sequence {
                return;
            }
            let item = self.reorder_buf.remove(next);
            let pts = self.pop_pts();
            ready.push(VideoFrame::from_dmabuf(
                item.width,
                item.height,
                8,
                item.dmabuf,
                pts,
                self.backend_name(),
            ));
        }
    }

    fn handle_nal(&mut self, nal: &[u8], ready: &mut Vec<VideoFrame>) -> Result<()> {
        if nal.is_empty() {
            return Ok(());
        }
        match nal[0] & 0x1f {
            h264::NAL_SPS => {
                self.finish_picture(ready)?;
                if let Ok(sps) = H264Sps::parse(&nal[1..]) {
                    let id = sps.id as usize;
                    if id < self.sps.len() {
                        self.sps[id] = Some(sps);
                    }
                }
            }
            h264::NAL_PPS => {
                self.finish_picture(ready)?;
                if nal.len() <= H264_MAX_PPS_BYTES {
                    if let Ok(pps) = H264Pps::parse(&nal[1..]) {
                        let id = pps.id as usize;
                        if id < self.pps.len() {
                            self.pps[id] = Some(pps);
                        }
                    }
                }
            }
            h264::NAL_SLICE | h264::NAL_IDR => {
                let Ok(header) = H264SliceHeader::parse(nal, |id| self.params(id)) else {
                    return Ok(());
                };
                if self
                    .pending
                    .last()
                    .is_some_and(|(prev, _)| header.starts_new_picture(prev))
                {
                    self.finish_picture(ready)?;
                }
                let total: usize = self.pending.iter().map(|(_, n)| n.len()).sum();
                if total + nal.len() <= H264_MAX_PICTURE_BYTES {
                    self.pending.push((header, nal.to_vec()));
                }
            }
            h264::NAL_SEI => {
                if let Some(count) = h264::recovery_point(&nal[1..]) {
                    self.recovery_sei = Some(count);
                }
            }
            _ => {}
        }
        Ok(())
    }

    fn finish_picture(&mut self, ready: &mut Vec<VideoFrame>) -> Result<()> {
        let pending = std::mem::take(&mut self.pending);
        let Some((first, _)) = pending.first() else {
            return Ok(());
        };
        let Some((sps, pps)) = self.params(first.pps_id) else {
            return Ok(());
        };
        let (sps, pps) = (sps.clone(), pps.clone());
        let width_px = sps.width_mbs * 16;
        let height_px = sps.height_mbs() * 16;
        let layout = Nv12Layout::new(width_px, height_px);
        self.reorder_depth = sps.reorder_depth();

        let recovery = self.recovery_sei.take();
        if !self.dpb.started() && !first.idr && recovery.is_none() {
            return Ok(());
        }

        let max_frame_num = 1u32 << sps.log2_max_frame_num;
        let mut recovers_here = false;
        if let Some(count) = recovery {
            if !self.dpb.started() {
                self.dpb.start_at_intra(first);
                let stand_slot = self.acquire_slot(width_px, height_px)?;
                let stand_surface = self.pool[stand_slot].surface.clone();
                let stand_in = H264Stored {
                    surface: stand_surface,
                    id: self.fresh_id(),
                    referenced_ids: Vec::new(),
                };
                self.dpb.insert_stand_in(
                    (first.frame_num + max_frame_num - 1) % max_frame_num,
                    stand_in,
                );
            }
            self.awaiting_frame_num = Some((first.frame_num + count) % max_frame_num);
        }
        if self.awaiting_frame_num == Some(first.frame_num) {
            self.awaiting_frame_num = None;
            recovers_here = true;
        }

        if self
            .pair
            .as_ref()
            .is_some_and(|p| p.surface.layout != layout)
        {
            if let Some(p) = self.pair.take() {
                self.emit_slot(p.slot_idx, p.crop, p.display, p.key, ready);
            }
        }
        if !first.idr
            && self
                .dpb
                .refs()
                .iter()
                .filter_map(|r| r.data.as_ref())
                .any(|st| st.surface.layout != layout)
        {
            return Ok(());
        }

        let Ok(current) = self.dpb.begin_picture(&sps, first) else {
            return Ok(());
        };
        if first.idr && !current.second_field {
            self.awaiting_frame_num = None;
        }
        if !current.second_field {
            if let Some(p) = self.pair.take() {
                self.emit_slot(p.slot_idx, p.crop, p.display, p.key, ready);
            }
            if first.idr {
                self.sequence += 1;
                self.output_from = Some((self.sequence, i32::MIN));
            } else if recovers_here {
                self.recovering_frame = true;
            }
        }

        let (slot_idx, target, id) = match (&self.pair, current.second_field) {
            (Some(p), true) if p.surface.layout == layout => (p.slot_idx, p.surface.clone(), p.id),
            (_, true) => return Ok(()),
            (_, false) => {
                let idx = self.acquire_slot(width_px, height_px)?;
                (idx, self.pool[idx].surface.clone(), self.fresh_id())
            }
        };

        let order = self.dpb.store_order(first, &sps);
        let dpb_refs = self.dpb.refs();
        let refs: Vec<H264Reference<'_>> = order
            .iter()
            .filter_map(|&i| {
                let r = &dpb_refs[i];
                let stored = r.data.as_ref()?;
                let mut fields = r.short | r.long;
                let mut poc = r.poc;
                if current.second_field && stored.id == id && first.nal_ref_idc != 0 {
                    fields |= current.structure.mask();
                    poc[(current.structure == Structure::Bottom) as usize] = current.order();
                }
                Some(H264Reference {
                    surface: &stored.surface,
                    poc: [
                        if fields & 1 != 0 { poc[0] } else { 0 },
                        if fields & 2 != 0 { poc[1] } else { 0 },
                    ],
                    id: stored.id,
                })
            })
            .collect();

        let make_entry = |p: RefPic| -> H264ListEntry {
            let store = order.iter().position(|&i| i == p.index).unwrap_or(0) as u8;
            let long_term = dpb_refs[p.index].long & p.structure.mask() != 0;
            H264ListEntry {
                reference: store,
                structure: p.structure,
                long_term,
            }
        };

        let mut slices: Vec<H264Slice<'_>> = Vec::with_capacity(pending.len());
        for (header, nal) in &pending {
            let Ok(lists) = self.dpb.ref_lists(&sps, header, &current) else {
                return Ok(());
            };
            slices.push(H264Slice {
                nal: nal.as_slice(),
                lists: [
                    lists[0].iter().copied().map(make_entry).collect(),
                    lists[1].iter().copied().map(make_entry).collect(),
                ],
            });
        }

        decode_h264_async(
            &self.dev,
            &self.ctx,
            &sps,
            &pps,
            &target,
            current.poc,
            &refs,
            &slices,
        )
        .map_err(|e| anyhow!("i915-rs H.264 zero-copy decode: {e}"))?;

        let referenced_ids = refs.iter().map(|r| r.id).collect();
        drop(refs);
        let stored = H264Stored {
            surface: target.clone(),
            id,
            referenced_ids,
        };
        let reset = self
            .dpb
            .end_picture(&sps, first, &current, stored)
            .map_err(|e| anyhow!("H.264 DPB update: {e}"))?;

        let first_key = self.pair.take().map(|p| p.key);
        let key = match first_key {
            Some((seq, poc)) if current.second_field => (seq, poc.min(current.order())),
            _ => (self.sequence, current.order()),
        };
        if current.structure != Structure::Frame && !current.second_field {
            self.pair = Some(H264Pair {
                slot_idx,
                surface: target,
                id,
                key,
                crop: sps.crop,
                display: sps.display_size(),
            });
        } else {
            self.emit_slot(slot_idx, sps.crop, sps.display_size(), key, ready);
        }
        if reset {
            self.sequence += 1;
        }
        Ok(())
    }
}

impl VideoDecoder for H264ZcDecoder {
    fn decode(&mut self, packet: &Packet) -> Result<Vec<VideoFrame>> {
        self.conv
            .convert(&packet.data, packet.is_keyframe, &mut self.annex_buf);
        if self.annex_buf.is_empty() {
            return Ok(Vec::new());
        }
        self.pts_heap.push(Reverse(packet.pts_ns));

        // Feed Annex B NAL units directly (each container packet holds one access unit)
        self.nal_buf.clear();
        self.nal_buf.extend_from_slice(&self.annex_buf);
        let nals: Vec<Vec<u8>> = h264::nal_units(&self.nal_buf)
            .map(|n| n.to_vec())
            .collect();

        let mut ready = Vec::new();
        for nal in &nals {
            self.handle_nal(nal, &mut ready)?;
        }
        // Complete the access unit immediately so frames don't wait for the next packet
        self.finish_picture(&mut ready)?;
        Ok(ready)
    }

    fn flush(&mut self) -> Result<Vec<VideoFrame>> {
        let mut ready = Vec::new();
        self.finish_picture(&mut ready)?;
        self.pair = None;
        self.release(0, u64::MAX, &mut ready);
        Ok(ready)
    }

    fn reset(&mut self) -> Result<()> {
        let dev = Device::open(&self.node).map_err(|e| anyhow!("reopen {}: {e}", self.node))?;
        let ctx = dev.create_context().map_err(|e| anyhow!("i915-rs context: {e}"))?;
        self.dev = dev;
        self.ctx = ctx;
        self.conv.reset();
        self.nal_buf.clear();
        self.sps.fill(None);
        self.pps.fill(None);
        self.pending.clear();
        self.dpb = Dpb::default();
        self.pool.clear();
        self.next_id = 0;
        self.sequence = 0;
        self.output_from = None;
        self.recovery_sei = None;
        self.awaiting_frame_num = None;
        self.recovering_frame = false;
        self.pair = None;
        self.reorder_buf.clear();
        self.pts_heap.clear();
        Ok(())
    }

    fn backend_name(&self) -> &'static str {
        "i915-rs ZC (H.264)"
    }

    fn is_hardware(&self) -> bool {
        true
    }
}

// ============================================================================
// HEVC / H.265 Zero-Copy DMA-BUF Decoder (8-bit NV12 & 10-bit P010)
// ============================================================================

const HEVC_MAX_NAL_BYTES: usize = 64 << 20;

#[derive(Clone, Copy, PartialEq)]
enum HevcMarking {
    Unused,
    ShortTerm,
    LongTerm,
}

struct HevcStored {
    picture: HevcDecoded,
    poc: i32,
    marking: HevcMarking,
    wanted: bool,
    crop: [u32; 4],
}

struct HevcPending {
    nal: HevcNalHeader,
    sps: Rc<HevcSps>,
    pps: Rc<HevcPps>,
    slices: Vec<(HevcSliceHeader, usize, usize)>,
    data: Vec<u8>,
}

pub struct HevcZcDecoder {
    node: String,
    hw: HevcDecoder,
    conv: HvccToAnnexB,
    annex_buf: Vec<u8>,
    sps: Vec<Option<(Rc<HevcSps>, Vec<u8>)>>,
    pps: Vec<Option<Rc<HevcPps>>>,
    pending: Option<HevcPending>,
    dpb: Vec<HevcStored>,
    anchor: (u32, i32),
    fresh: bool,
    after_end: bool,
    last_size: (u32, u32),
    waiting: bool,
    skip_rasl: bool,
    pts_heap: BinaryHeap<Reverse<i64>>,
    last_pts: i64,
}

impl HevcZcDecoder {
    pub fn new(node: String, extradata: &[u8]) -> Result<Self> {
        let dev = Device::open(&node).map_err(|e| anyhow!("open {node}: {e}"))?;
        let mut hw = HevcDecoder::new(dev).map_err(|e| anyhow!("i915-rs HEVC init: {e}"))?;
        hw.set_pipelined(true);
        Ok(Self {
            node,
            hw,
            conv: HvccToAnnexB::new(extradata),
            annex_buf: Vec::with_capacity(65536),
            sps: vec![None; 16],
            pps: vec![None; 64],
            pending: None,
            dpb: Vec::new(),
            anchor: (0, 0),
            fresh: true,
            after_end: false,
            last_size: (0, 0),
            waiting: true,
            skip_rasl: false,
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

    fn emit_decoded(
        &mut self,
        picture: &HevcDecoded,
        crop: [u32; 4],
        ready: &mut Vec<VideoFrame>,
    ) -> Result<()> {
        let (bo, layout) = picture.surface();
        let (w, h) = picture.size();
        let bit_depth = picture.bit_depth();
        let vis_w = w.saturating_sub(crop[0] + crop[1]);
        let vis_h = h.saturating_sub(crop[2] + crop[3]);
        if vis_w == 0 || vis_h == 0 {
            return Ok(());
        }
        let fd = Arc::new(
            bo.export_dmabuf()
                .map_err(|e| anyhow!("HEVC export_dmabuf: {e}"))?,
        );
        let dmabuf = dmabuf_from_layout(fd, 0, layout, bit_depth, crop[0], crop[2], None);
        let pts = self.pop_pts();
        ready.push(VideoFrame::from_dmabuf(
            vis_w,
            vis_h,
            bit_depth,
            dmabuf,
            pts,
            self.backend_name(),
        ));
        Ok(())
    }

    fn put_out_one(&mut self, ready: &mut Vec<VideoFrame>) -> Result<()> {
        let next = self
            .dpb
            .iter_mut()
            .filter(|s| s.wanted)
            .min_by_key(|s| s.poc)
            .map(|s| {
                s.wanted = false;
                (s.picture.clone(), s.crop)
            });
        if let Some((pic, crop)) = next {
            self.emit_decoded(&pic, crop, ready)?;
        }
        Ok(())
    }

    fn put_out_all(&mut self, ready: &mut Vec<VideoFrame>) -> Result<()> {
        while self.dpb.iter().any(|s| s.wanted) {
            self.put_out_one(ready)?;
        }
        Ok(())
    }

    fn handle_nal(&mut self, nal: &[u8], ready: &mut Vec<VideoFrame>) -> Result<()> {
        let Ok(header) = HevcNalHeader::parse(nal) else {
            return Ok(());
        };
        if header.layer != 0 {
            return Ok(());
        }
        if !header.is_slice() {
            self.finish_picture(ready)?;
            match header.kind {
                HEVC_NAL_SPS => {
                    if let Ok(sps) = HevcSps::parse(nal) {
                        let id = sps.id as usize;
                        if id < self.sps.len()
                            && self.sps[id].as_ref().is_none_or(|(_, b)| b != nal)
                        {
                            if self.sps[id].is_some() {
                                self.fresh = true;
                            }
                            self.sps[id] = Some((Rc::new(sps), nal.to_vec()));
                        }
                    }
                }
                HEVC_NAL_PPS => {
                    if let Ok(pps) = HevcPps::parse(nal) {
                        let id = pps.id as usize;
                        if id < self.pps.len() {
                            self.pps[id] = Some(Rc::new(pps));
                        }
                    }
                }
                NAL_EOS | NAL_EOB => {
                    self.fresh = true;
                    self.after_end = true;
                }
                NAL_AUD => {}
                _ => {}
            }
            return Ok(());
        }

        let Ok(pps_id) = hevc::slice_pps_id(nal, header) else {
            return Ok(());
        };
        let Some(pps) = self.pps.get(pps_id as usize).and_then(|p| p.clone()) else {
            return Ok(());
        };
        let Some(sps) = self
            .sps
            .get(pps.sps_id as usize)
            .and_then(|s| s.as_ref().map(|(s, _)| s.clone()))
        else {
            return Ok(());
        };
        let prev = self
            .pending
            .as_ref()
            .and_then(|p| p.slices.last())
            .map(|(h, _, _)| h.clone());
        let Ok(h) = hevc::parse_slice_header(nal, header, &sps, &pps, prev.as_ref()) else {
            return Ok(());
        };
        if h.first_in_picture {
            self.finish_picture(ready)?;
            self.pending = Some(HevcPending {
                nal: header,
                sps,
                pps,
                slices: Vec::new(),
                data: Vec::new(),
            });
        }
        let Some(pending) = self.pending.as_mut() else {
            return Ok(());
        };
        if pending.data.len() + nal.len() <= HEVC_MAX_NAL_BYTES && pending.slices.len() < 600 {
            let at = pending.data.len();
            pending.data.extend_from_slice(nal);
            pending.slices.push((h, at, nal.len()));
        }
        Ok(())
    }

    fn finish_picture(&mut self, ready: &mut Vec<VideoFrame>) -> Result<()> {
        let Some(pending) = self.pending.take() else {
            return Ok(());
        };
        let (nal, sps, pps) = (pending.nal, &*pending.sps, &*pending.pps);
        let Some((first, _, _)) = pending.slices.first() else {
            return Ok(());
        };
        if sps.chroma_format_idc != 1 || sps.profile > 3 {
            return Ok(());
        }

        let starts_sequence = nal.is_irap() && (nal.is_idr() || nal.is_bla() || self.fresh);
        if nal.is_irap() {
            self.skip_rasl = starts_sequence && !nal.is_idr();
            self.waiting = false;
        }
        if self.waiting || (nal.is_rasl() && self.skip_rasl) {
            return Ok(());
        }
        self.fresh = false;
        let after_end = std::mem::take(&mut self.after_end);
        let same_size =
            std::mem::replace(&mut self.last_size, (sps.width, sps.height)) == (sps.width, sps.height);

        let max_lsb = 1i32 << sps.log2_max_poc_lsb;
        let lsb = first.poc_lsb as i32;
        let msb = if starts_sequence {
            0
        } else {
            let (before_lsb, before_msb) = (self.anchor.0 as i32, self.anchor.1);
            if lsb < before_lsb && before_lsb - lsb >= max_lsb / 2 {
                before_msb.wrapping_add(max_lsb)
            } else if lsb > before_lsb && lsb - before_lsb > max_lsb / 2 {
                before_msb.wrapping_sub(max_lsb)
            } else {
                before_msb
            }
        };
        let poc = msb.wrapping_add(lsb);
        if nal.temporal_id == 0
            && !nal.is_rasl()
            && !nal.is_radl()
            && !nal.is_sublayer_non_reference()
        {
            self.anchor = (first.poc_lsb, msb);
        }

        if starts_sequence {
            let discard = if nal.kind == NAL_CRA {
                after_end
            } else {
                first.no_output_of_prior_pics && same_size
            };
            if discard {
                for stored in &mut self.dpb {
                    stored.wanted = false;
                }
            }
            self.put_out_all(ready)?;
            self.dpb.clear();
        }

        let mut before = Vec::new();
        let mut after = Vec::new();
        let mut long = Vec::new();
        let mut kept = vec![false; self.dpb.len()];
        if !nal.is_idr() {
            let bit_depth = sps.bit_depth_luma as u8;
            for (list, deltas) in [
                (&mut before, &first.short_term.before),
                (&mut after, &first.short_term.after),
            ] {
                for &(delta, used) in deltas {
                    let target = poc.wrapping_add(delta);
                    let found = self
                        .dpb
                        .iter()
                        .position(|s| s.marking == HevcMarking::ShortTerm && s.poc == target);
                    match (found, used) {
                        (Some(i), _) => {
                            kept[i] = true;
                            if used {
                                list.push(i);
                            }
                        }
                        (None, true) => {
                            let picture = self
                                .hw
                                .blank(sps.width, sps.height, bit_depth)
                                .map_err(|e| anyhow!("HEVC blank ref: {e}"))?;
                            self.dpb.push(HevcStored {
                                picture,
                                poc: target,
                                marking: HevcMarking::ShortTerm,
                                wanted: false,
                                crop: [0; 4],
                            });
                            kept.push(true);
                            list.push(self.dpb.len() - 1);
                        }
                        (None, false) => {}
                    }
                }
            }
            for lt in &first.long_term {
                let (target, exact) = match lt.msb_cycle {
                    Some(cycle) => (
                        poc.wrapping_sub((cycle as i32).wrapping_mul(max_lsb))
                            .wrapping_sub(poc & (max_lsb - 1))
                            .wrapping_add(lt.poc_lsb as i32),
                        true,
                    ),
                    None => (lt.poc_lsb as i32, false),
                };
                let found = self.dpb.iter().position(|s| {
                    s.marking != HevcMarking::Unused
                        && if exact {
                            s.poc == target
                        } else {
                            s.poc & (max_lsb - 1) == target
                        }
                });
                let index = match (found, lt.used) {
                    (Some(i), _) => i,
                    (None, true) => {
                        let picture = self
                            .hw
                            .blank(sps.width, sps.height, bit_depth)
                            .map_err(|e| anyhow!("HEVC blank lt ref: {e}"))?;
                        self.dpb.push(HevcStored {
                            picture,
                            poc: target,
                            marking: HevcMarking::LongTerm,
                            wanted: false,
                            crop: [0; 4],
                        });
                        kept.push(true);
                        self.dpb.len() - 1
                    }
                    (None, false) => continue,
                };
                kept[index] = true;
                self.dpb[index].marking = HevcMarking::LongTerm;
                if lt.used {
                    long.push(index);
                }
            }
        }
        for (stored, &k) in self.dpb.iter_mut().zip(&kept) {
            if !k {
                stored.marking = HevcMarking::Unused;
            }
        }

        let mut places = Vec::new();
        for &i in before.iter().chain(&after).chain(&long) {
            if !places.contains(&i) {
                places.push(i);
            }
        }
        if places.len() > HEVC_MAX_REFERENCES
            || places
                .iter()
                .any(|&i| self.dpb[i].picture.size() != (sps.width, sps.height))
        {
            return Ok(());
        }

        let mut slices = Vec::with_capacity(pending.slices.len());
        for (h, at, len) in &pending.slices {
            let mut lists: [Vec<u8>; 2] = [Vec::new(), Vec::new()];
            let mut weights: [Vec<HevcWeight>; 2] = [Vec::new(), Vec::new()];
            let mut low_delay = true;
            let count = match h.slice_type {
                HEVC_SLICE_I => 0,
                HEVC_SLICE_B => 2,
                _ => 1,
            };
            for l in 0..count {
                let order: Vec<usize> = if l == 0 {
                    before.iter().chain(&after).chain(&long).copied().collect()
                } else {
                    after.iter().chain(&before).chain(&long).copied().collect()
                };
                if order.is_empty() {
                    return Ok(());
                }
                let wanted = h.num_ref_idx_active[l] as usize;
                for i in 0..wanted {
                    let entry = match &h.list_entries[l] {
                        Some(entries) => match entries.get(i) {
                            Some(&e) => e as usize,
                            None => return Ok(()),
                        },
                        None => i,
                    };
                    if entry >= order.len().max(wanted) {
                        return Ok(());
                    }
                    let index = order[entry % order.len()];
                    low_delay &= self.dpb[index].poc < poc;
                    let Some(place) = places.iter().position(|&p| p == index) else {
                        return Ok(());
                    };
                    lists[l].push(place as u8);
                }
                weights[l] = h.weights[l]
                    .iter()
                    .map(|w| HevcWeight {
                        luma: w.luma,
                        chroma: w.chroma,
                    })
                    .collect();
            }
            let state = HevcSliceState {
                start: (0, 0),
                next: (0, 0),
                slice_start: (0, 0),
                slice_type: h.slice_type,
                last: false,
                dependent: h.dependent,
                temporal_mvp: h.temporal_mvp,
                qp: pps.init_qp + h.qp_delta,
                cb_qp_offset: h.cb_qp_offset,
                cr_qp_offset: h.cr_qp_offset,
                deblocking_disabled: h.deblocking_disabled,
                tc_offset_div2: h.tc_offset_div2,
                beta_offset_div2: h.beta_offset_div2,
                loop_filter_across_slices: h.loop_filter_across_slices,
                sao_luma: h.sao_luma,
                sao_chroma: h.sao_chroma,
                mvd_l1_zero: h.mvd_l1_zero,
                low_delay,
                collocated_from_l0: h.collocated_from_l0,
                luma_log2_weight_denom: h.luma_log2_weight_denom,
                chroma_log2_weight_denom: h.chroma_log2_weight_denom,
                cabac_init: h.cabac_init,
                max_merge_idx: h.max_merge_idx,
                collocated_ref_idx: h.collocated_ref_idx,
                header_bytes: h.header_bytes as u32,
            };
            slices.push(HevcSlice {
                data_offset: *at,
                data_len: *len,
                state,
                address: h.address,
                lists,
                weights,
            });
        }

        let Ok((tile_columns, tile_rows)) = pps.tile_layout(sps) else {
            return Ok(());
        };
        let scaling = match (sps.scaling_list_enabled, &pps.scaling, &sps.scaling) {
            (false, ..) => None,
            (true, Some(l), _) | (true, None, Some(l)) => Some(l.clone()),
            (true, None, None) => Some(hevc::default_scaling_lists()),
        };
        let params = HevcParams {
            width: sps.width,
            height: sps.height,
            chroma_format_idc: sps.chroma_format_idc,
            pic: HevcPic {
                width_min_cbs: sps.width >> sps.log2_min_cb,
                height_min_cbs: sps.height >> sps.log2_min_cb,
                log2_min_cb: sps.log2_min_cb,
                log2_ctb: sps.log2_ctb,
                log2_min_tb: sps.log2_min_tb,
                log2_max_tb: sps.log2_max_tb,
                log2_min_pcm: sps.log2_min_pcm,
                log2_max_pcm: sps.log2_max_pcm,
                sample_adaptive_offset: sps.sample_adaptive_offset,
                pcm: sps.pcm,
                cu_qp_delta: pps.cu_qp_delta,
                diff_cu_qp_delta_depth: pps.diff_cu_qp_delta_depth,
                pcm_loop_filter_disabled: sps.pcm_loop_filter_disabled,
                constrained_intra_pred: pps.constrained_intra_pred,
                log2_parallel_merge_level_minus2: pps.log2_parallel_merge_level_minus2,
                sign_data_hiding: pps.sign_data_hiding,
                loop_filter_across_tiles: pps.loop_filter_across_tiles,
                entropy_coding_sync: pps.entropy_coding_sync,
                tiles: pps.tiles,
                weighted_pred: pps.weighted_pred,
                weighted_bipred: pps.weighted_bipred,
                transform_skip: pps.transform_skip,
                amp: sps.amp,
                transquant_bypass: pps.transquant_bypass,
                strong_intra_smoothing: sps.strong_intra_smoothing,
                cb_qp_offset: pps.cb_qp_offset,
                cr_qp_offset: pps.cr_qp_offset,
                max_transform_hierarchy_depth_intra: sps.max_transform_hierarchy_depth_intra,
                max_transform_hierarchy_depth_inter: sps.max_transform_hierarchy_depth_inter,
                pcm_bit_depth_luma_minus1: sps.pcm_bit_depth_luma_minus1,
                pcm_bit_depth_chroma_minus1: sps.pcm_bit_depth_chroma_minus1,
                bit_depth_luma: sps.bit_depth_luma,
                bit_depth_chroma: sps.bit_depth_chroma,
            },
            tile_columns,
            tile_rows,
            scaling,
            poc,
        };
        let references: Vec<HevcReference<'_>> = places
            .iter()
            .map(|&i| HevcReference {
                picture: &self.dpb[i].picture,
                poc: self.dpb[i].poc,
                long_term: self.dpb[i].marking == HevcMarking::LongTerm,
            })
            .collect();
        let decoded = self
            .hw
            .decode_stateless(&params, &references, &slices, &pending.data, None)
            .map_err(|e| anyhow!("i915-rs HEVC zero-copy decode: {e}"))?;
        drop(references);

        self.dpb.push(HevcStored {
            picture: decoded,
            poc,
            marking: HevcMarking::ShortTerm,
            wanted: first.pic_output,
            crop: sps.crop,
        });
        loop {
            let waiting = self.dpb.iter().filter(|s| s.wanted).count();
            self.dpb
                .retain(|s| s.wanted || s.marking != HevcMarking::Unused);
            if waiting > sps.max_num_reorder as usize
                || (waiting > 0 && self.dpb.len() > sps.max_dec_pic_buffering as usize)
            {
                self.put_out_one(ready)?;
            } else {
                break;
            }
        }
        Ok(())
    }
}

impl VideoDecoder for HevcZcDecoder {
    fn decode(&mut self, packet: &Packet) -> Result<Vec<VideoFrame>> {
        self.conv
            .convert(&packet.data, packet.is_keyframe, &mut self.annex_buf);
        if self.annex_buf.is_empty() {
            return Ok(Vec::new());
        }
        self.pts_heap.push(Reverse(packet.pts_ns));

        let nals: Vec<Vec<u8>> = h264::nal_units(&self.annex_buf)
            .map(|n| n.to_vec())
            .collect();
        let mut ready = Vec::new();
        for nal in &nals {
            self.handle_nal(nal, &mut ready)?;
        }
        self.finish_picture(&mut ready)?;
        Ok(ready)
    }

    fn flush(&mut self) -> Result<Vec<VideoFrame>> {
        let mut ready = Vec::new();
        self.finish_picture(&mut ready)?;
        self.put_out_all(&mut ready)?;
        Ok(ready)
    }

    fn reset(&mut self) -> Result<()> {
        let dev = Device::open(&self.node).map_err(|e| anyhow!("reopen {}: {e}", self.node))?;
        let mut hw = HevcDecoder::new(dev).map_err(|e| anyhow!("i915-rs HEVC reinit: {e}"))?;
        hw.set_pipelined(true);
        self.hw = hw;
        self.conv.reset();
        self.sps.fill(None);
        self.pps.fill(None);
        self.pending = None;
        self.dpb.clear();
        self.anchor = (0, 0);
        self.fresh = true;
        self.after_end = false;
        self.last_size = (0, 0);
        self.waiting = true;
        self.skip_rasl = false;
        self.pts_heap.clear();
        Ok(())
    }

    fn backend_name(&self) -> &'static str {
        "i915-rs ZC (HEVC)"
    }

    fn is_hardware(&self) -> bool {
        true
    }
}

// ============================================================================
// VP9 Zero-Copy DMA-BUF Decoder (8-bit NV12 & 10-bit P010, pooled BO reuse)
// ============================================================================

struct Vp9SlotEntry {
    decoded: Vp9Decoded,
    fd: Arc<OwnedFd>,
    surface_id: u64,
    guard: Arc<()>,
}

struct PooledBo {
    bo: Bo,
    fd: Arc<OwnedFd>,
    surface_id: u64,
}

struct Vp9InFlight {
    decoded: Vp9Decoded,
    fd: Arc<OwnedFd>,
    surface_id: u64,
    guard: Arc<()>,
}

pub struct Vp9ZcDecoder {
    node: String,
    hw: Vp9Decoder,
    slots: [Option<Vp9SlotEntry>; VP9_REF_SLOTS],
    in_flight: Vec<Vp9InFlight>,
    idle_bos: Vec<PooledBo>,
    ref_deltas: [i8; 4],
    mode_deltas: [i8; 2],
    features_absolute: bool,
    features: [[Option<i16>; 4]; VP9_SEGMENTS],
}

impl Vp9ZcDecoder {
    pub fn new(node: String) -> Result<Self> {
        let dev = Device::open(&node).map_err(|e| anyhow!("open {node}: {e}"))?;
        let mut hw = Vp9Decoder::new(dev).map_err(|e| anyhow!("i915-rs VP9 init: {e}"))?;
        hw.set_pipelined(true);
        Ok(Self {
            node,
            hw,
            slots: std::array::from_fn(|_| None),
            in_flight: Vec::new(),
            idle_bos: Vec::new(),
            ref_deltas: [1, 0, -1, -1],
            mode_deltas: [0; 2],
            features_absolute: false,
            features: [[None; 4]; VP9_SEGMENTS],
        })
    }

    fn reclaim_idle_bos(&mut self) {
        let mut i = 0;
        while i < self.in_flight.len() {
            if Arc::strong_count(&self.in_flight[i].guard) == 1 {
                let entry = self.in_flight.swap_remove(i);
                if let Some(bo) = entry.decoded.into_surface() {
                    if self.idle_bos.len() < 16 {
                        self.idle_bos.push(PooledBo {
                            bo,
                            fd: entry.fd,
                            surface_id: entry.surface_id,
                        });
                    }
                }
            } else {
                i += 1;
            }
        }
    }

    fn take_reuse_bo(&mut self, min_size: u64) -> Option<PooledBo> {
        self.reclaim_idle_bos();
        let idx = self
            .idle_bos
            .iter()
            .position(|b| b.bo.size() >= min_size && b.bo.waiter().is_none())?;
        Some(self.idle_bos.swap_remove(idx))
    }

    fn segment(&self, h: &Vp9FrameHeader, id: usize, bit_depth: u8) -> Vp9Segment {
        let features = if h.segmentation.enabled {
            self.features[id]
        } else {
            [None; 4]
        };
        let adjusted = |base: u8, feature: Option<i16>, max: i32| -> i32 {
            match feature {
                Some(value) if self.features_absolute => value as i32,
                Some(value) => base as i32 + value as i32,
                None => base as i32,
            }
            .clamp(0, max)
        };
        let level = adjusted(h.loop_filter.level, features[FEATURE_FILTER], 63);
        let mut filter_levels = [[level as u8; 2]; 4];
        if level == 0 {
            filter_levels = [[0; 2]; 4];
        } else if h.loop_filter.delta_enabled {
            let shift = level >> 5;
            let clamp = |v: i32| v.clamp(0, 63) as u8;
            filter_levels[0] = [clamp(level + ((self.ref_deltas[0] as i32) << shift)); 2];
            for reference in 1..4 {
                for mode in 0..2 {
                    let delta =
                        self.ref_deltas[reference] as i32 + self.mode_deltas[mode] as i32;
                    filter_levels[reference][mode] = clamp(level + (delta << shift));
                }
            }
        }
        let q = adjusted(h.base_q_idx, features[FEATURE_QUANTISER], 255);
        let index = |delta: i8| (q + delta as i32).clamp(0, 255) as usize;
        let (dc_q, ac_q) = if bit_depth > 8 {
            (&DC_Q_10, &AC_Q_10)
        } else {
            (&DC_Q, &AC_Q)
        };
        let quantisers = [
            dc_q[index(h.delta_q_y_dc)],
            ac_q[index(0)],
            dc_q[index(h.delta_q_uv_dc)],
            ac_q[index(h.delta_q_uv_ac)],
        ];
        Vp9Segment {
            skip: features[FEATURE_SKIP].is_some(),
            reference: features[FEATURE_REFERENCE].map(|r| r as u8),
            filter_levels,
            quantisers,
        }
    }

    fn decode_one(&mut self, data: &[u8], pts_ns: i64, out: &mut Vec<VideoFrame>) -> Result<()> {
        let ref_sizes: [Option<(u32, u32)>; VP9_REF_SLOTS] =
            std::array::from_fn(|i| self.slots[i].as_ref().map(|s| s.decoded.size()));
        let Ok(h) = vp9::parse_frame_header(data, &ref_sizes) else {
            return Ok(());
        };
        if let Some(idx) = h.show_existing_frame {
            if let Some(slot) = &self.slots[idx as usize] {
                let (_, layout) = slot.decoded.surface();
                let (w, h_px) = slot.decoded.size();
                let bit_depth = slot.decoded.bit_depth();
                let dmabuf = dmabuf_from_layout(
                    Arc::clone(&slot.fd),
                    slot.surface_id,
                    layout,
                    bit_depth,
                    0,
                    0,
                    Some(Arc::clone(&slot.guard)),
                );
                self.in_flight.push(Vp9InFlight {
                    decoded: slot.decoded.clone(),
                    fd: Arc::clone(&slot.fd),
                    surface_id: slot.surface_id,
                    guard: Arc::clone(&slot.guard),
                });
                out.push(VideoFrame::from_dmabuf(
                    w,
                    h_px,
                    bit_depth,
                    dmabuf,
                    pts_ns,
                    self.backend_name(),
                ));
            }
            return Ok(());
        }

        let intra = h.intra();
        let mut refs: Vec<Vp9Decoded> = Vec::new();
        if !intra {
            for i in 0..VP9_REFS {
                let Some(slot) = &self.slots[h.ref_frame_idx[i] as usize] else {
                    return Ok(());
                };
                refs.push(slot.decoded.clone());
            }
        }
        let bit_depth = if intra {
            h.bit_depth
        } else {
            refs[0].bit_depth()
        };
        let supported = (h.profile == 0 && bit_depth == 8) || (h.profile == 2 && bit_depth == 10);
        if !supported || h.subsampling != (true, true) {
            return Ok(());
        }

        if intra || h.error_resilient_mode {
            self.ref_deltas = [1, 0, -1, -1];
            self.mode_deltas = [0; 2];
            self.features_absolute = false;
            self.features = [[None; 4]; VP9_SEGMENTS];
        }
        for (delta, update) in self
            .ref_deltas
            .iter_mut()
            .zip(h.loop_filter.ref_delta_updates)
        {
            *delta = update.unwrap_or(*delta);
        }
        for (delta, update) in self
            .mode_deltas
            .iter_mut()
            .zip(h.loop_filter.mode_delta_updates)
        {
            *delta = update.unwrap_or(*delta);
        }
        if let Some((absolute, features)) = h.segmentation.update_data {
            self.features_absolute = absolute;
            self.features = features;
        }

        let params = Vp9Params {
            profile: h.profile,
            bit_depth,
            width: h.width,
            height: h.height,
            key_frame: h.key_frame,
            intra_only: h.intra_only,
            show_frame: h.show_frame,
            error_resilient_mode: h.error_resilient_mode,
            reset_frame_context: h.reset_frame_context,
            frame_context_idx: h.frame_context_idx,
            refresh_frame_context: h.refresh_frame_context,
            frame_parallel_decoding_mode: h.frame_parallel_decoding_mode,
            allow_high_precision_mv: h.allow_high_precision_mv,
            interpolation_filter: h.interpolation_filter,
            ref_frame_sign_bias: h.ref_frame_sign_bias,
            filter_level: h.loop_filter.level,
            sharpness: h.loop_filter.sharpness,
            lossless: h.lossless(),
            segmentation_enabled: h.segmentation.enabled,
            segmentation_update_map: h.segmentation.update_map,
            segmentation_temporal_update: h.segmentation.temporal_update,
            tree_probs: h.segmentation.tree_probs,
            pred_probs: h.segmentation.pred_probs,
            tile_cols_log2: h.tile_cols_log2,
            tile_rows_log2: h.tile_rows_log2,
            uncompressed_size: h.uncompressed_size,
            compressed_size: h.compressed_size,
            segments: std::array::from_fn(|id| self.segment(&h, id, bit_depth)),
        };

        let sample_bytes = if bit_depth > 8 { 2 } else { 1 };
        let est_layout = Nv12Layout::new(
            h.width.next_multiple_of(8) * sample_bytes,
            h.height.next_multiple_of(8),
        );
        let reused = self.take_reuse_bo(est_layout.size());
        let (reuse_bo, reused_meta) = match reused {
            Some(p) => (Some(p.bo), Some((p.fd, p.surface_id))),
            None => (None, None),
        };

        let references = match refs.as_slice() {
            [last, golden, alt] => Some([last, golden, alt]),
            _ => None,
        };
        let decoded = self
            .hw
            .decode_stateless(&params, data, references, reuse_bo)
            .map_err(|e| anyhow!("i915-rs VP9 zero-copy decode: {e}"))?;
        drop(refs);

        let (bo, layout) = decoded.surface();
        let (fd, surface_id) = match reused_meta {
            Some(pair) => pair,
            None => (
                Arc::new(
                    bo.export_dmabuf()
                        .map_err(|e| anyhow!("VP9 export_dmabuf: {e}"))?,
                ),
                alloc_surface_id(),
            ),
        };
        let guard = Arc::new(());

        if h.show_frame {
            let dmabuf = dmabuf_from_layout(
                Arc::clone(&fd),
                surface_id,
                layout,
                bit_depth,
                0,
                0,
                Some(Arc::clone(&guard)),
            );
            out.push(VideoFrame::from_dmabuf(
                h.width,
                h.height,
                bit_depth,
                dmabuf,
                pts_ns,
                self.backend_name(),
            ));
        }

        // Track in-flight so the BO is reclaimed once GUI drops it and slots release it
        self.in_flight.push(Vp9InFlight {
            decoded: decoded.clone(),
            fd: Arc::clone(&fd),
            surface_id,
            guard: Arc::clone(&guard),
        });

        for i in 0..VP9_REF_SLOTS {
            if (h.refresh_frame_flags >> i) & 1 == 1 {
                self.slots[i] = Some(Vp9SlotEntry {
                    decoded: decoded.clone(),
                    fd: Arc::clone(&fd),
                    surface_id,
                    guard: Arc::clone(&guard),
                });
            }
        }
        Ok(())
    }
}

impl VideoDecoder for Vp9ZcDecoder {
    fn decode(&mut self, packet: &Packet) -> Result<Vec<VideoFrame>> {
        let frames = vp9::frames(&packet.data).map_err(|e| anyhow!("VP9 superframe: {e}"))?;
        let mut out = Vec::new();
        for frame in frames {
            self.decode_one(frame, packet.pts_ns, &mut out)?;
        }
        Ok(out)
    }

    fn flush(&mut self) -> Result<Vec<VideoFrame>> {
        Ok(Vec::new())
    }

    fn reset(&mut self) -> Result<()> {
        let dev = Device::open(&self.node).map_err(|e| anyhow!("reopen {}: {e}", self.node))?;
        let mut hw = Vp9Decoder::new(dev).map_err(|e| anyhow!("i915-rs VP9 reinit: {e}"))?;
        hw.set_pipelined(true);
        self.hw = hw;
        self.slots = std::array::from_fn(|_| None);
        self.in_flight.clear();
        self.idle_bos.clear();
        self.ref_deltas = [1, 0, -1, -1];
        self.mode_deltas = [0; 2];
        self.features_absolute = false;
        self.features = [[None; 4]; VP9_SEGMENTS];
        Ok(())
    }

    fn backend_name(&self) -> &'static str {
        "i915-rs ZC (VP9)"
    }

    fn is_hardware(&self) -> bool {
        true
    }
}

// ============================================================================
// AV1 Zero-Copy DMA-BUF Decoder (8-bit NV12 & 10-bit P010, pooled BO reuse)
// ============================================================================

struct Av1SlotEntry {
    decoded: Av1Decoded,
    fd: Arc<OwnedFd>,
    surface_id: u64,
    guard: Arc<()>,
}

struct Av1InFlight {
    decoded: Av1Decoded,
    fd: Arc<OwnedFd>,
    surface_id: u64,
    guard: Arc<()>,
}

pub struct Av1ZcDecoder {
    node: String,
    hw: Av1Decoder,
    seq: Option<Av1SeqHeader>,
    ref_info: [Option<Av1RefInfo>; AV1_REF_FRAMES],
    slots: [Option<Av1SlotEntry>; AV1_REF_FRAMES],
    in_flight: Vec<Av1InFlight>,
    idle_bos: Vec<PooledBo>,
    header: Option<Av1FrameHeader>,
    tiles: Vec<Av1StatelessTile>,
    tile_groups: u32,
    output_layer: bool,
}

impl Av1ZcDecoder {
    pub fn new(node: String) -> Result<Self> {
        let dev = Device::open(&node).map_err(|e| anyhow!("open {node}: {e}"))?;
        let mut hw = Av1Decoder::new(dev).map_err(|e| anyhow!("i915-rs AV1 init: {e}"))?;
        hw.set_pipelined(true);
        Ok(Self {
            node,
            hw,
            seq: None,
            ref_info: std::array::from_fn(|_| None),
            slots: std::array::from_fn(|_| None),
            in_flight: Vec::new(),
            idle_bos: Vec::new(),
            header: None,
            tiles: Vec::new(),
            tile_groups: 0,
            output_layer: true,
        })
    }

    fn reclaim_idle_bos(&mut self) {
        let mut i = 0;
        while i < self.in_flight.len() {
            if Arc::strong_count(&self.in_flight[i].guard) == 1 {
                let entry = self.in_flight.swap_remove(i);
                if let Some(bo) = entry.decoded.into_surface() {
                    if self.idle_bos.len() < 16 {
                        self.idle_bos.push(PooledBo {
                            bo,
                            fd: entry.fd,
                            surface_id: entry.surface_id,
                        });
                    }
                }
            } else {
                i += 1;
            }
        }
    }

    fn take_reuse_bo(&mut self, min_size: u64) -> Option<PooledBo> {
        self.reclaim_idle_bos();
        let idx = self
            .idle_bos
            .iter()
            .position(|b| b.bo.size() >= min_size && b.bo.waiter().is_none())?;
        Some(self.idle_bos.swap_remove(idx))
    }

    fn emit_av1(
        &mut self,
        decoded: &Av1Decoded,
        fd: &Arc<OwnedFd>,
        surface_id: u64,
        guard: &Arc<()>,
        grain: Option<&av1::frame::FilmGrain>,
        pts_ns: i64,
        out: &mut Vec<VideoFrame>,
    ) -> Result<()> {
        if !self.output_layer {
            return Ok(());
        }
        // If film grain synthesis is requested, fall back cleanly to CPU readback + grain apply
        if grain.is_some() {
            let f = self
                .hw
                .read(decoded, grain)
                .map_err(|e| anyhow!("AV1 film-grain readback: {e}"))?;
            out.push(VideoFrame::from_nv12_or_p010(
                f.width,
                f.height,
                f.bit_depth,
                f.nv12,
                pts_ns,
                self.backend_name(),
                true,
            ));
            return Ok(());
        }
        let (_, layout) = decoded.surface();
        let (w, h) = decoded.size();
        let bit_depth = decoded.bit_depth();
        let dmabuf = dmabuf_from_layout(
            Arc::clone(fd),
            surface_id,
            layout,
            bit_depth,
            0,
            0,
            Some(Arc::clone(guard)),
        );
        self.in_flight.push(Av1InFlight {
            decoded: decoded.clone(),
            fd: Arc::clone(fd),
            surface_id,
            guard: Arc::clone(guard),
        });
        out.push(VideoFrame::from_dmabuf(
            w,
            h,
            bit_depth,
            dmabuf,
            pts_ns,
            self.backend_name(),
        ));
        Ok(())
    }

    fn handle_tile_group(
        &mut self,
        payload: &[u8],
        start: usize,
        pts_ns: i64,
        out: &mut Vec<VideoFrame>,
    ) -> Result<()> {
        let Some(h) = self.header.as_ref() else {
            return Ok(());
        };
        let Ok(tiles) = av1_parse_tile_group(payload, start, &h.tiles) else {
            return Ok(());
        };
        let count = (h.tiles.cols() * h.tiles.rows()) as u32;
        let expected = self.tiles.last().map_or(0, |t| t.number + 1);
        if tiles.first().map(|t| t.number) != Some(expected) {
            return Ok(());
        }
        let n = tiles.len();
        for (i, t) in tiles.into_iter().enumerate() {
            self.tiles.push(Av1StatelessTile {
                number: t.number,
                group: self.tile_groups,
                index_in_group: i as u32,
                last_in_group: i + 1 == n,
                data: payload[t.offset..t.offset + t.len].to_vec(),
            });
        }
        self.tile_groups += 1;
        if self.tiles.len() as u32 == count {
            let h = self.header.take().expect("checked");
            let tiles = std::mem::take(&mut self.tiles);
            let Some(seq) = self.seq.clone() else {
                return Ok(());
            };
            let bytes_per_sample = if seq.bit_depth > 8 { 2 } else { 1 };
            let est_layout = Nv12Layout::new(
                h.upscaled_width.next_multiple_of(8) * bytes_per_sample,
                h.frame_height.next_multiple_of(8),
            );
            let reused = self.take_reuse_bo(est_layout.size());
            let (reuse_bo, reused_meta) = match reused {
                Some(p) => (Some(p.bo), Some((p.fd, p.surface_id))),
                None => (None, None),
            };
            let slot_refs: [Option<&Av1Decoded>; AV1_REF_FRAMES] =
                std::array::from_fn(|i| self.slots[i].as_ref().map(|s| &s.decoded));
            let decoded = match self
                .hw
                .decode_stateless(&seq, &h, tiles, slot_refs, reuse_bo)
            {
                Ok(d) => d,
                Err(_) => return Ok(()),
            };
            let (bo, _) = decoded.surface();
            let (fd, surface_id) = match reused_meta {
                Some(pair) => pair,
                None => (
                    Arc::new(
                        bo.export_dmabuf()
                            .map_err(|e| anyhow!("AV1 export_dmabuf: {e}"))?,
                    ),
                    alloc_surface_id(),
                ),
            };
            let guard = Arc::new(());
            if h.show_frame {
                self.emit_av1(
                    &decoded,
                    &fd,
                    surface_id,
                    &guard,
                    h.film_grain.as_ref(),
                    pts_ns,
                    out,
                )?;
            }
            self.in_flight.push(Av1InFlight {
                decoded: decoded.clone(),
                fd: Arc::clone(&fd),
                surface_id,
                guard: Arc::clone(&guard),
            });
            let info = h.ref_info();
            for i in 0..AV1_REF_FRAMES {
                if (h.refresh_frame_flags >> i) & 1 == 1 {
                    self.ref_info[i] = Some(info.clone());
                    self.slots[i] = Some(Av1SlotEntry {
                        decoded: decoded.clone(),
                        fd: Arc::clone(&fd),
                        surface_id,
                        guard: Arc::clone(&guard),
                    });
                }
            }
        }
        Ok(())
    }
}

impl VideoDecoder for Av1ZcDecoder {
    fn decode(&mut self, packet: &Packet) -> Result<Vec<VideoFrame>> {
        let mut out = Vec::new();
        for obu_res in av1::obus(&packet.data) {
            let Ok(obu) = obu_res else {
                break;
            };
            let idc = self.seq.as_ref().map_or(0, |s| s.operating_points[0].0);
            if obu.kind != av1::OBU_SEQUENCE_HEADER && obu.has_extension && idc != 0 {
                let in_t = (idc >> obu.temporal_id) & 1 == 1;
                let in_s = (idc >> (obu.spatial_id + 8)) & 1 == 1;
                if !in_t || !in_s {
                    continue;
                }
            }
            self.output_layer = idc == 0 || (idc >> 8) >> obu.spatial_id <= 1;
            match obu.kind {
                av1::OBU_SEQUENCE_HEADER => {
                    if let Ok(seq) = Av1SeqHeader::parse(obu.payload) {
                        if self.seq.as_ref().is_some_and(|cur| *cur != seq) {
                            self.header = None;
                            self.tiles.clear();
                            self.ref_info = std::array::from_fn(|_| None);
                            self.slots = std::array::from_fn(|_| None);
                        }
                        self.seq = Some(seq);
                    }
                }
                av1::OBU_FRAME_HEADER | av1::OBU_REDUNDANT_FRAME_HEADER | av1::OBU_FRAME => {
                    if self.header.is_some() {
                        continue;
                    }
                    let Some(seq) = self.seq.as_ref() else {
                        continue;
                    };
                    let Ok(h) = av1_parse_frame_header(
                        obu.payload,
                        seq,
                        &self.ref_info,
                        obu.temporal_id,
                        obu.spatial_id,
                    ) else {
                        continue;
                    };
                    if h.show_existing_frame {
                        let idx = h.frame_to_show_map_idx as usize;
                        if let Some(slot) = self.slots[idx].as_ref() {
                            let dec = slot.decoded.clone();
                            let fd = Arc::clone(&slot.fd);
                            let sid = slot.surface_id;
                            let guard = Arc::clone(&slot.guard);
                            self.emit_av1(
                                &dec,
                                &fd,
                                sid,
                                &guard,
                                h.film_grain.as_ref(),
                                packet.pts_ns,
                                &mut out,
                            )?;
                            if h.refresh_frame_flags != 0 {
                                let info = self.ref_info[idx].clone();
                                for i in 0..AV1_REF_FRAMES {
                                    if (h.refresh_frame_flags >> i) & 1 == 1 {
                                        self.ref_info[i] = info.clone();
                                        self.slots[i] = Some(Av1SlotEntry {
                                            decoded: dec.clone(),
                                            fd: Arc::clone(&fd),
                                            surface_id: sid,
                                            guard: Arc::clone(&guard),
                                        });
                                    }
                                }
                            }
                        }
                        continue;
                    }
                    let start = h.header_bits.div_ceil(8) * 8;
                    self.header = Some(h);
                    self.tiles.clear();
                    self.tile_groups = 0;
                    if obu.kind == av1::OBU_FRAME {
                        self.handle_tile_group(obu.payload, start, packet.pts_ns, &mut out)?;
                    }
                }
                av1::OBU_TILE_GROUP => {
                    self.handle_tile_group(obu.payload, 0, packet.pts_ns, &mut out)?;
                }
                av1::OBU_TEMPORAL_DELIMITER => {
                    self.header = None;
                    self.tiles.clear();
                }
                _ => {}
            }
        }
        Ok(out)
    }

    fn flush(&mut self) -> Result<Vec<VideoFrame>> {
        Ok(Vec::new())
    }

    fn reset(&mut self) -> Result<()> {
        let dev = Device::open(&self.node).map_err(|e| anyhow!("reopen {}: {e}", self.node))?;
        let mut hw = Av1Decoder::new(dev).map_err(|e| anyhow!("i915-rs AV1 reinit: {e}"))?;
        hw.set_pipelined(true);
        self.hw = hw;
        self.seq = None;
        self.ref_info = std::array::from_fn(|_| None);
        self.slots = std::array::from_fn(|_| None);
        self.in_flight.clear();
        self.idle_bos.clear();
        self.header = None;
        self.tiles.clear();
        self.tile_groups = 0;
        Ok(())
    }

    fn backend_name(&self) -> &'static str {
        "i915-rs ZC (AV1)"
    }

    fn is_hardware(&self) -> bool {
        true
    }
}
