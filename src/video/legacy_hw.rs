//! Intel Gen12 `i915-rs` zero-copy hardware decoders for MPEG-2 and MJPEG (`legacy.rs`).

use super::{DmabufSurface, I915_FORMAT_MOD_Y_TILED, VideoDecoder, VideoFrame};
use crate::demux::Packet;
use anyhow::{Result, anyhow, bail};
use i915_rs::drm::{Bo, Context, Device};
use i915_rs::legacy::{
    JpegComponent, JpegHuffTable, JpegParams, JpegSlice, MPEG2_DEFAULT_INTRA_QM, Mpeg2Params,
    Mpeg2Slice, decode_jpeg, decode_mpeg2,
};
use i915_rs::surface::{Detile, Nv12Layout};
use std::os::fd::OwnedFd;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_LEGACY_SURFACE_ID: AtomicU64 = AtomicU64::new(3_000_000);

struct LegacySurface {
    bo: Bo,
    layout: Nv12Layout,
    dmabuf: Option<(Arc<OwnedFd>, u64)>,
    guard: Arc<()>,
}

struct SurfacePool {
    pool: Vec<Arc<LegacySurface>>,
    zero_copy: bool,
    detile: Detile,
}

impl SurfacePool {
    fn new(zero_copy: bool) -> Self {
        Self {
            pool: Vec::with_capacity(8),
            zero_copy,
            detile: Detile::default(),
        }
    }

    fn acquire(&mut self, dev: &Device, layout: Nv12Layout) -> Result<Arc<LegacySurface>> {
        for s in &self.pool {
            if s.layout.width == layout.width
                && s.layout.height == layout.height
                && Arc::strong_count(s) == 1
                && Arc::strong_count(&s.guard) == 1
            {
                return Ok(Arc::clone(s));
            }
        }
        let bo = dev
            .create_bo(layout.size() as u64)
            .map_err(|e| anyhow!("allocate legacy NV12 BO: {e}"))?;
        let dmabuf = if self.zero_copy {
            match bo.export_dmabuf() {
                Ok(fd) => Some((
                    Arc::new(fd),
                    NEXT_LEGACY_SURFACE_ID.fetch_add(1, Ordering::Relaxed),
                )),
                Err(e) => {
                    log::warn!("Legacy HW export_dmabuf failed: {e}; falling back to CPU detile");
                    None
                }
            }
        } else {
            None
        };
        let surf = Arc::new(LegacySurface {
            bo,
            layout,
            dmabuf,
            guard: Arc::new(()),
        });
        if self.pool.len() < 12 {
            self.pool.push(Arc::clone(&surf));
        }
        Ok(surf)
    }

    fn to_video_frame(
        &mut self,
        surf: &Arc<LegacySurface>,
        width: u32,
        height: u32,
        pts_ns: i64,
        backend: &'static str,
    ) -> Result<VideoFrame> {
        let layout = surf.layout;
        if let Some((ref fd, surface_id)) = surf.dmabuf {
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
                _display_guard: Some(Arc::clone(&surf.guard)),
            };
            Ok(VideoFrame::from_dmabuf(
                width, height, 8, dmabuf, pts_ns, backend,
            ))
        } else {
            if !surf.bo.wait(5_000_000_000)? {
                bail!("{backend} hardware decode timed out");
            }
            let crop = [
                0,
                layout.width.saturating_sub(width),
                0,
                layout.height.saturating_sub(height),
            ];
            let mut nv12 = Vec::new();
            let map = surf.bo.map()?;
            let done = match layout.detile_direct(
                surf.bo.size(),
                |band, out| map.scatter(band, out),
                crop,
                &mut nv12,
            )? {
                Some(done) => done,
                None => {
                    nv12.clear();
                    let read = |at: usize, into: &mut [u8]| map.read(at, into);
                    layout.detile(
                        surf.bo.size(),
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
                bail!("{backend} hardware detile failed");
            }
            Ok(VideoFrame::from_nv12_or_p010(
                width, height, 8, nv12, pts_ns, backend, true,
            ))
        }
    }
}

// ============================================================================
// MPEG-2 Hardware Decoder (I / P / B frames with DPB reordering)
// ============================================================================

struct BufferedRef {
    surface: Arc<LegacySurface>,
    width: u32,
    height: u32,
    pts_ns: i64,
    emitted: bool,
}

pub struct Mpeg2HwDecoder {
    dev: Device,
    ctx: Context,
    surfaces: SurfacePool,
    width: u32,
    height: u32,
    intra_qm: [u8; 64],
    non_intra_qm: [u8; 64],
    prev_ref: Option<BufferedRef>,
    curr_ref: Option<BufferedRef>,
    zero_copy: bool,
}

impl Mpeg2HwDecoder {
    pub fn new(dev: Device, extradata: &[u8], zero_copy: bool) -> Result<Self> {
        let ctx = dev
            .create_context()
            .map_err(|e| anyhow!("create MPEG-2 video context: {e}"))?;
        let mut dec = Self {
            dev,
            ctx,
            surfaces: SurfacePool::new(zero_copy),
            width: 0,
            height: 0,
            intra_qm: MPEG2_DEFAULT_INTRA_QM,
            non_intra_qm: [16u8; 64],
            prev_ref: None,
            curr_ref: None,
            zero_copy,
        };
        if !extradata.is_empty() {
            dec.parse_sequence_headers(extradata);
        }
        Ok(dec)
    }

    fn parse_sequence_headers(&mut self, data: &[u8]) {
        for (code, body, _) in iter_mpeg2_start_codes(data) {
            match code {
                0xB3 => self.parse_seq_header(body),
                0xB5 => self.parse_extension(body, &mut Mpeg2PicExt::default()),
                _ => {}
            }
        }
    }

    fn parse_seq_header(&mut self, body: &[u8]) {
        if body.len() < 8 {
            return;
        }
        let w = ((body[0] as u32) << 4) | ((body[1] as u32) >> 4);
        let h = (((body[1] as u32) & 0x0F) << 8) | (body[2] as u32);
        if w > 0 && h > 0 {
            self.width = w;
            self.height = h;
        }
        // Bit offset 62 = load_intra_quantiser_matrix
        let mut br = BitReader::new(body);
        if br.skip(62).is_none() {
            return;
        }
        if br.flag().unwrap_or(false) {
            let mut qm = [16u8; 64];
            for slot in &mut qm {
                if let Some(v) = br.u(8) {
                    *slot = v.max(1) as u8;
                }
            }
            self.intra_qm = qm;
        } else {
            self.intra_qm = MPEG2_DEFAULT_INTRA_QM;
        }
        if br.flag().unwrap_or(false) {
            let mut qm = [16u8; 64];
            for slot in &mut qm {
                if let Some(v) = br.u(8) {
                    *slot = v.max(1) as u8;
                }
            }
            self.non_intra_qm = qm;
        } else {
            self.non_intra_qm = [16u8; 64];
        }
    }

    fn parse_extension(&mut self, body: &[u8], pic_ext: &mut Mpeg2PicExt) {
        let mut br = BitReader::new(body);
        let Some(ext_id) = br.u(4) else { return };
        match ext_id {
            1 => {
                // Sequence Extension
                if br.skip(8 + 1 + 2).is_none() {
                    return;
                }
                if let (Some(w_ext), Some(h_ext)) = (br.u(2), br.u(2)) {
                    self.width = (self.width & 0x0FFF) | (w_ext << 12);
                    self.height = (self.height & 0x0FFF) | (h_ext << 12);
                }
            }
            3 => {
                // Quant Matrix Extension
                if br.flag().unwrap_or(false) {
                    for slot in &mut self.intra_qm {
                        if let Some(v) = br.u(8) {
                            *slot = v.max(1) as u8;
                        }
                    }
                }
                if br.flag().unwrap_or(false) {
                    for slot in &mut self.non_intra_qm {
                        if let Some(v) = br.u(8) {
                            *slot = v.max(1) as u8;
                        }
                    }
                }
            }
            8 => {
                // Picture Coding Extension
                let Some(f00) = br.u(4) else { return };
                let Some(f01) = br.u(4) else { return };
                let Some(f10) = br.u(4) else { return };
                let Some(f11) = br.u(4) else { return };
                let Some(intra_dc) = br.u(2) else { return };
                let Some(pic_struct) = br.u(2) else { return };
                let Some(tff) = br.flag() else { return };
                let Some(fpfd) = br.flag() else { return };
                let Some(cmv) = br.flag() else { return };
                let Some(q_scale_type) = br.flag() else { return };
                let Some(intra_vlc) = br.flag() else { return };
                let Some(alt_scan) = br.flag() else { return };
                pic_ext.present = true;
                pic_ext.f_code = ((f00 as u16) << 12)
                    | ((f01 as u16) << 8)
                    | ((f10 as u16) << 4)
                    | (f11 as u16);
                pic_ext.intra_dc_precision = intra_dc as u8;
                pic_ext.picture_structure = pic_struct.clamp(1, 3) as u8;
                pic_ext.top_field_first = tff;
                pic_ext.frame_pred_frame_dct = fpfd;
                pic_ext.concealment_motion_vectors = cmv;
                pic_ext.q_scale_type = q_scale_type;
                pic_ext.intra_vlc_format = intra_vlc;
                pic_ext.alternate_scan = alt_scan;
            }
            _ => {}
        }
    }
}

#[derive(Default)]
struct Mpeg2PicExt {
    present: bool,
    f_code: u16,
    intra_dc_precision: u8,
    picture_structure: u8,
    top_field_first: bool,
    frame_pred_frame_dct: bool,
    concealment_motion_vectors: bool,
    q_scale_type: bool,
    intra_vlc_format: bool,
    alternate_scan: bool,
}

impl VideoDecoder for Mpeg2HwDecoder {
    fn decode(&mut self, packet: &Packet) -> Result<Vec<VideoFrame>> {
        let data = &packet.data;
        if data.len() < 8 {
            return Ok(Vec::new());
        }

        let mut picture_coding_type = 0u8;
        let mut mpeg1_fcode = 0xFFFFu16;
        let mut pic_ext = Mpeg2PicExt {
            picture_structure: 3,
            frame_pred_frame_dct: true,
            f_code: 0xFFFF,
            ..Default::default()
        };
        let mut slices: Vec<Mpeg2Slice> = Vec::new();

        for (code, body, sc_start) in iter_mpeg2_start_codes(data) {
            match code {
                0xB3 => self.parse_seq_header(body),
                0xB5 => self.parse_extension(body, &mut pic_ext),
                0x00 => {
                    // Picture Header
                    let mut br = BitReader::new(body);
                    let _temp_ref = br.u(10);
                    if let Some(pct) = br.u(3) {
                        picture_coding_type = pct as u8;
                    }
                    let _vbv_delay = br.u(16);
                    if picture_coding_type == 2 || picture_coding_type == 3 {
                        let _fp = br.flag();
                        let fwd = br.u(3).unwrap_or(1) as u16;
                        let bwd = if picture_coding_type == 3 {
                            let _fpb = br.flag();
                            br.u(3).unwrap_or(1) as u16
                        } else {
                            0xF
                        };
                        mpeg1_fcode = (fwd << 12) | (fwd << 8) | (bwd << 4) | bwd;
                    }
                }
                0x01..=0xAF => {
                    // Slice
                    let mut br = BitReader::new(body);
                    let mut v_pos = (code - 1) as u32;
                    if self.height > 2800 {
                        if let Some(v_ext) = br.u(3) {
                            v_pos += v_ext << 7;
                        }
                    }
                    let Some(q_scale) = br.u(5) else { continue };
                    while br.flag().unwrap_or(false) {
                        if br.skip(8).is_none() {
                            break;
                        }
                    }
                    // Header starts at `sc_start` (`00 00 01 code` = 4 bytes = 32 bits)
                    let macroblock_offset = 32 + br.bit_pos as u32;
                    let slice_size = (body.len() + 4) as u32;
                    if (macroblock_offset >> 3) < slice_size {
                        slices.push(Mpeg2Slice {
                            data_offset: sc_start as u32,
                            data_size: slice_size,
                            macroblock_offset,
                            h_pos: 0,
                            v_pos,
                            quantiser_scale_code: q_scale as u8,
                        });
                    }
                }
                _ => {}
            }
        }

        if self.width == 0 || self.height == 0 || !(1..=3).contains(&picture_coding_type) || slices.is_empty() {
            return Ok(Vec::new());
        }

        // Skip B-frames until we have both references (e.g. right after seek)
        if picture_coding_type == 3 && (self.prev_ref.is_none() || self.curr_ref.is_none()) {
            return Ok(Vec::new());
        }
        // Skip P-frames until we have an I-frame reference
        if picture_coding_type == 2 && self.curr_ref.is_none() {
            return Ok(Vec::new());
        }

        let layout = Nv12Layout::new(
            self.width.next_multiple_of(16),
            self.height.next_multiple_of(16),
        );
        let dest = self.surfaces.acquire(&self.dev, layout)?;

        let f_code = if pic_ext.present {
            pic_ext.f_code
        } else {
            mpeg1_fcode
        };
        let params = Mpeg2Params {
            width: self.width,
            height: self.height,
            picture_coding_type,
            f_code,
            intra_dc_precision: pic_ext.intra_dc_precision,
            picture_structure: pic_ext.picture_structure,
            top_field_first: pic_ext.top_field_first,
            frame_pred_frame_dct: pic_ext.frame_pred_frame_dct,
            concealment_motion_vectors: pic_ext.concealment_motion_vectors,
            q_scale_type: pic_ext.q_scale_type,
            intra_vlc_format: pic_ext.intra_vlc_format,
            alternate_scan: pic_ext.alternate_scan,
            intra_qm: self.intra_qm,
            non_intra_qm: self.non_intra_qm,
        };

        let fwd_ref = match picture_coding_type {
            2 => self.curr_ref.as_ref().map(|r| &r.surface.bo),
            3 => self.prev_ref.as_ref().map(|r| &r.surface.bo),
            _ => None,
        };
        let bwd_ref = if picture_coding_type == 3 {
            self.curr_ref.as_ref().map(|r| &r.surface.bo)
        } else {
            None
        };

        decode_mpeg2(
            &self.dev,
            &self.ctx,
            &params,
            &slices,
            data,
            &dest.bo,
            &layout,
            fwd_ref,
            bwd_ref,
        )
        .map_err(|e| anyhow!("i915-rs MPEG-2 hardware decode error: {e}"))?;

        let mut out = Vec::new();
        if picture_coding_type == 3 {
            // B-frame is immediately in display order
            let frame = self.surfaces.to_video_frame(
                &dest,
                self.width,
                self.height,
                packet.pts_ns,
                self.backend_name(),
            )?;
            out.push(frame);
        } else {
            // I or P frame: emit previously buffered `curr_ref`, then shift DPB
            if let Some(mut old_curr) = self.curr_ref.take() {
                if !old_curr.emitted {
                    let frame = self.surfaces.to_video_frame(
                        &old_curr.surface,
                        old_curr.width,
                        old_curr.height,
                        old_curr.pts_ns,
                        self.backend_name(),
                    )?;
                    out.push(frame);
                    old_curr.emitted = true;
                }
                self.prev_ref = Some(old_curr);
            }
            self.curr_ref = Some(BufferedRef {
                surface: dest,
                width: self.width,
                height: self.height,
                pts_ns: packet.pts_ns,
                emitted: false,
            });
        }
        Ok(out)
    }

    fn flush(&mut self) -> Result<Vec<VideoFrame>> {
        let mut out = Vec::new();
        if let Some(mut cur) = self.curr_ref.take() {
            if !cur.emitted {
                let frame = self.surfaces.to_video_frame(
                    &cur.surface,
                    cur.width,
                    cur.height,
                    cur.pts_ns,
                    self.backend_name(),
                )?;
                out.push(frame);
                cur.emitted = true;
            }
            self.prev_ref = Some(cur);
        }
        Ok(out)
    }

    fn reset(&mut self) -> Result<()> {
        self.prev_ref = None;
        self.curr_ref = None;
        Ok(())
    }

    fn backend_name(&self) -> &'static str {
        if self.zero_copy {
            "i915-rs ZC (MPEG-2)"
        } else {
            "i915-rs (MPEG-2)"
        }
    }

    fn is_hardware(&self) -> bool {
        true
    }
}

/// Yields `(start_code_byte, slice_after_4byte_sc, offset_of_00_00_01_code)` for MPEG-2 bitstreams.
fn iter_mpeg2_start_codes(data: &[u8]) -> Vec<(u8, &[u8], usize)> {
    let mut positions: Vec<(usize, u8)> = Vec::new();
    let mut i = 0usize;
    while i + 3 < data.len() {
        if data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1 {
            positions.push((i, data[i + 3]));
            i += 4;
        } else {
            i += 1;
        }
    }
    let mut out = Vec::with_capacity(positions.len());
    for (idx, &(pos, code)) in positions.iter().enumerate() {
        let end = positions
            .get(idx + 1)
            .map(|&(p, _)| p)
            .unwrap_or(data.len());
        let body_start = pos + 4;
        if body_start <= end {
            out.push((code, &data[body_start..end], pos));
        }
    }
    out
}

// ============================================================================
// MJPEG Baseline Hardware Decoder (4:2:0 -> Zero-Copy NV12)
// ============================================================================

pub struct MjpegHwDecoder {
    dev: Device,
    ctx: Context,
    surfaces: SurfacePool,
    zero_copy: bool,
}

impl MjpegHwDecoder {
    pub fn new(dev: Device, zero_copy: bool) -> Result<Self> {
        let ctx = dev
            .create_context()
            .map_err(|e| anyhow!("create MJPEG video context: {e}"))?;
        Ok(Self {
            dev,
            ctx,
            surfaces: SurfacePool::new(zero_copy),
            zero_copy,
        })
    }
}

impl VideoDecoder for MjpegHwDecoder {
    fn decode(&mut self, packet: &Packet) -> Result<Vec<VideoFrame>> {
        let data = &packet.data;
        let Some((params, slices)) = parse_jpeg_frame(data) else {
            return Ok(Vec::new());
        };
        if params.width == 0 || params.height == 0 {
            return Ok(Vec::new());
        }

        let layout = Nv12Layout::new(
            params.width.next_multiple_of(16),
            params.height.next_multiple_of(16),
        );
        let dest = self.surfaces.acquire(&self.dev, layout)?;

        decode_jpeg(
            &self.dev,
            &self.ctx,
            &params,
            &slices,
            data,
            &dest.bo,
            &layout,
        )
        .map_err(|e| anyhow!("i915-rs MJPEG hardware decode error: {e}"))?;

        let frame = self.surfaces.to_video_frame(
            &dest,
            params.width,
            params.height,
            packet.pts_ns,
            self.backend_name(),
        )?;
        Ok(vec![frame])
    }

    fn flush(&mut self) -> Result<Vec<VideoFrame>> {
        Ok(Vec::new())
    }

    fn reset(&mut self) -> Result<()> {
        Ok(())
    }

    fn backend_name(&self) -> &'static str {
        if self.zero_copy {
            "i915-rs ZC (MJPEG)"
        } else {
            "i915-rs (MJPEG)"
        }
    }

    fn is_hardware(&self) -> bool {
        true
    }
}

fn parse_jpeg_frame(data: &[u8]) -> Option<(JpegParams, Vec<JpegSlice>)> {
    if data.len() < 16 {
        return None;
    }
    let mut width = 0u32;
    let mut height = 0u32;
    let mut num_components = 0u8;
    let mut components = [JpegComponent {
        id: 0,
        h_sampling: 1,
        v_sampling: 1,
        q_selector: 0,
    }; 4];
    let mut quant_tables = [[16u8; 64]; 4];
    let mut huff_tables = [
        JpegHuffTable {
            load: false,
            dc_bits: [0; 16],
            dc_values: [0; 12],
            ac_bits: [0; 16],
            ac_values: [0; 162],
        },
        JpegHuffTable {
            load: false,
            dc_bits: [0; 16],
            dc_values: [0; 12],
            ac_bits: [0; 16],
            ac_values: [0; 162],
        },
    ];
    let mut restart_interval = 0u16;
    let mut slices = Vec::new();

    let mut pos = 0usize;
    while pos + 1 < data.len() {
        if data[pos] != 0xFF {
            pos += 1;
            continue;
        }
        while pos < data.len() && data[pos] == 0xFF {
            pos += 1;
        }
        if pos >= data.len() {
            break;
        }
        let marker = data[pos];
        pos += 1;

        match marker {
            0xD8 | 0x00 | 0x01 | 0xD0..=0xD7 => continue,
            0xD9 => break, // EOI
            _ => {}
        }

        if pos + 2 > data.len() {
            break;
        }
        let seg_len = u16::from_be_bytes([data[pos], data[pos + 1]]) as usize;
        if seg_len < 2 || pos + seg_len > data.len() {
            break;
        }
        let seg = &data[pos + 2..pos + seg_len];
        pos += seg_len;

        match marker {
            0xDB => {
                // DQT
                let mut i = 0usize;
                while i < seg.len() {
                    let pq = seg[i] >> 4;
                    let tq = (seg[i] & 0x0F) as usize;
                    i += 1;
                    if pq == 0 && i + 64 <= seg.len() {
                        if tq < 4 {
                            quant_tables[tq].copy_from_slice(&seg[i..i + 64]);
                        }
                        i += 64;
                    } else if pq == 1 && i + 128 <= seg.len() {
                        if tq < 4 {
                            for k in 0..64 {
                                let v = u16::from_be_bytes([seg[i + k * 2], seg[i + k * 2 + 1]]);
                                quant_tables[tq][k] = v.min(255) as u8;
                            }
                        }
                        i += 128;
                    } else {
                        break;
                    }
                }
            }
            0xC4 => {
                // DHT
                let mut i = 0usize;
                while i + 17 <= seg.len() {
                    let tc = seg[i] >> 4; // 0 = DC, 1 = AC
                    let th = (seg[i] & 0x0F) as usize;
                    i += 1;
                    let mut counts = [0u8; 16];
                    counts.copy_from_slice(&seg[i..i + 16]);
                    i += 16;
                    let total: usize = counts.iter().map(|&c| c as usize).sum();
                    if i + total > seg.len() {
                        break;
                    }
                    let vals = &seg[i..i + total];
                    i += total;
                    if th < 2 {
                        huff_tables[th].load = true;
                        if tc == 0 {
                            huff_tables[th].dc_bits = counts;
                            let n = total.min(12);
                            huff_tables[th].dc_values[..n].copy_from_slice(&vals[..n]);
                        } else {
                            huff_tables[th].ac_bits = counts;
                            let n = total.min(162);
                            huff_tables[th].ac_values[..n].copy_from_slice(&vals[..n]);
                        }
                    }
                }
            }
            0xDD => {
                // DRI
                if seg.len() >= 2 {
                    restart_interval = u16::from_be_bytes([seg[0], seg[1]]);
                }
            }
            0xC0 => {
                // SOF0 Baseline DCT
                if seg.len() >= 6 {
                    height = u16::from_be_bytes([seg[1], seg[2]]) as u32;
                    width = u16::from_be_bytes([seg[3], seg[4]]) as u32;
                    num_components = seg[5].min(4);
                    for c in 0..num_components as usize {
                        let off = 6 + c * 3;
                        if off + 3 <= seg.len() {
                            components[c] = JpegComponent {
                                id: seg[off],
                                h_sampling: seg[off + 1] >> 4,
                                v_sampling: seg[off + 1] & 0x0F,
                                q_selector: seg[off + 2],
                            };
                        }
                    }
                }
            }
            0xDA => {
                // SOS: entropy-coded scan follows immediately at `pos`
                if seg.is_empty() {
                    break;
                }
                let ns = seg[0].min(4);
                let mut sels = [0u8; 4];
                for c in 0..ns as usize {
                    let off = 1 + c * 2;
                    if off < seg.len() {
                        sels[c] = seg[off];
                    }
                }
                let scan_start = pos;
                let mut scan_end = data.len();
                let mut k = scan_start;
                while k + 1 < data.len() {
                    if data[k] == 0xFF {
                        let next = data[k + 1];
                        if next == 0x00 || (0xD0..=0xD7).contains(&next) {
                            k += 2;
                            continue;
                        }
                        if next == 0xFF {
                            k += 1;
                            continue;
                        }
                        scan_end = k;
                        break;
                    }
                    k += 1;
                }
                if scan_end > scan_start {
                    slices.push(JpegSlice {
                        data_offset: scan_start as u32,
                        data_size: (scan_end - scan_start) as u32,
                        h_pos: 0,
                        v_pos: 0,
                        num_components: ns,
                        comp_selectors: sels,
                        restart_interval,
                        num_mcus: 0,
                    });
                }
                pos = scan_end;
            }
            _ => {}
        }
    }

    if width == 0 || height == 0 || slices.is_empty() {
        return None;
    }

    Some((
        JpegParams {
            width,
            height,
            num_components,
            components,
            quant_tables,
            huff_tables,
        },
        slices,
    ))
}

struct BitReader<'a> {
    data: &'a [u8],
    bit_pos: usize,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, bit_pos: 0 }
    }

    fn flag(&mut self) -> Option<bool> {
        if self.bit_pos >= self.data.len() * 8 {
            return None;
        }
        let b = (self.data[self.bit_pos >> 3] >> (7 - (self.bit_pos & 7))) & 1;
        self.bit_pos += 1;
        Some(b != 0)
    }

    fn u(&mut self, n: usize) -> Option<u32> {
        if n > 32 || self.bit_pos + n > self.data.len() * 8 {
            return None;
        }
        let mut v = 0u32;
        for _ in 0..n {
            v = (v << 1) | u32::from(self.flag()?);
        }
        Some(v)
    }

    fn skip(&mut self, n: usize) -> Option<()> {
        if self.bit_pos + n > self.data.len() * 8 {
            return None;
        }
        self.bit_pos += n;
        Some(())
    }
}
