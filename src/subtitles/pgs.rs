//! Pure-Rust Blu-ray PGS (`S_HDMV/PGS` / `.sup`) bitmap subtitle decoder.
//!
//! Decodes Presentation Composition Segments (`0x16`), Palette Definition Segments (`0x14`),
//! Object Definition Segments (`0x15`, including multi-fragment objects and RLE decompression),
//! and End of Display Set (`0x80`) into premultiplied/unmultiplied RGBA bitmaps.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

const SEG_PDS: u8 = 0x14;
const SEG_ODS: u8 = 0x15;
const SEG_PCS: u8 = 0x16;
const SEG_WDS: u8 = 0x17;
const SEG_END: u8 = 0x80;

static NEXT_BITMAP_ID: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Clone)]
pub struct BitmapSubtitle {
    /// Unique monotonic ID for `egui` texture caching.
    pub id: u64,
    /// Composition video canvas width in pixels (e.g. 1920).
    pub canvas_w: u32,
    /// Composition video canvas height in pixels (e.g. 1080).
    pub canvas_h: u32,
    /// Top-left X offset on the composition canvas.
    pub x: u32,
    /// Top-left Y offset on the composition canvas.
    pub y: u32,
    /// Cropped bitmap width in pixels.
    pub width: u32,
    /// Cropped bitmap height in pixels.
    pub height: u32,
    /// Straight RGBA8 pixel data (`width * height * 4`).
    pub rgba: Arc<Vec<u8>>,
}

#[derive(Debug, Clone)]
pub enum PgsEvent {
    /// Display a new bitmap subtitle starting at `pts_ns` (valid until next Clear/Display).
    Display { pts_ns: i64, bitmap: BitmapSubtitle },
    /// Clear any currently displayed PGS subtitle at `pts_ns`.
    Clear { pts_ns: i64 },
}

#[derive(Debug, Clone)]
struct CompObject {
    object_id: u16,
    x: u32,
    y: u32,
    crop: Option<(u32, u32, u32, u32)>,
}

#[derive(Debug, Clone)]
struct PendingPcs {
    pts_ns: i64,
    video_w: u32,
    video_h: u32,
    palette_id: u8,
    objects: Vec<CompObject>,
}

#[derive(Debug, Clone)]
struct DecodedObject {
    width: u32,
    height: u32,
    pixels: Vec<u8>,
}

#[derive(Debug, Clone)]
struct InProgressObject {
    width: u32,
    height: u32,
    expected_len: usize,
    rle_data: Vec<u8>,
}

#[derive(Debug, Clone, Default)]
pub struct PgsDecoder {
    palettes: HashMap<u8, [[u8; 4]; 256]>,
    objects: HashMap<u16, DecodedObject>,
    building: HashMap<u16, InProgressObject>,
    pending_pcs: Option<PendingPcs>,
}

impl PgsDecoder {
    pub fn new() -> Self {
        Self::default()
    }

    /// Feed a single Matroska `S_HDMV/PGS` packet (one or more raw PGS segments at `pts_ns`).
    pub fn push_packet(&mut self, data: &[u8], pts_ns: i64) -> Vec<PgsEvent> {
        let mut events = Vec::new();
        let mut pos = 0usize;
        let mut saw_end = false;
        let mut saw_pcs = false;

        while pos < data.len() {
            // Handle optional `.sup` 10-byte `PG` framing header if present
            let seg_pts = if pos + 13 <= data.len() && &data[pos..pos + 2] == b"PG" {
                let pts90k = u32::from_be_bytes([
                    data[pos + 2],
                    data[pos + 3],
                    data[pos + 4],
                    data[pos + 5],
                ]) as i64;
                pos += 10;
                (pts90k * 100_000) / 9
            } else {
                pts_ns
            };

            if pos + 3 > data.len() {
                break;
            }
            let seg_type = data[pos];
            let seg_len = u16::from_be_bytes([data[pos + 1], data[pos + 2]]) as usize;
            pos += 3;
            if pos + seg_len > data.len() {
                break;
            }
            let payload = &data[pos..pos + seg_len];
            pos += seg_len;

            match seg_type {
                SEG_PCS => {
                    saw_pcs = true;
                    self.parse_pcs(payload, seg_pts);
                }
                SEG_WDS => {}
                SEG_PDS => {
                    let bt709 = self
                        .pending_pcs
                        .as_ref()
                        .map(|p| p.video_h >= 720)
                        .unwrap_or(true);
                    self.parse_pds(payload, bt709);
                }
                SEG_ODS => {
                    self.parse_ods(payload);
                }
                SEG_END => {
                    saw_end = true;
                    if let Some(ev) = self.commit_display_set() {
                        events.push(ev);
                    }
                }
                _ => {}
            }
        }

        // Some Matroska muxers omit the trailing 0x80 END segment in single-block display sets.
        if saw_pcs && !saw_end {
            let ready = self.pending_pcs.as_ref().is_some_and(|pcs| {
                pcs.objects.is_empty()
                    || pcs
                        .objects
                        .iter()
                        .all(|o| self.objects.contains_key(&o.object_id))
            });
            if ready {
                if let Some(ev) = self.commit_display_set() {
                    events.push(ev);
                }
            }
        }

        events
    }

    /// Parse a standalone Blu-ray `.sup` file into a list of PGS events.
    pub fn parse_sup_file(data: &[u8]) -> Vec<PgsEvent> {
        let mut dec = Self::new();
        dec.push_packet(data, 0)
    }

    fn parse_pcs(&mut self, data: &[u8], pts_ns: i64) {
        if data.len() < 11 {
            return;
        }
        let video_w = u16::from_be_bytes([data[0], data[1]]) as u32;
        let video_h = u16::from_be_bytes([data[2], data[3]]) as u32;
        let comp_state = data[7];
        let palette_id = data[9];
        let num_objects = data[10] as usize;

        // Epoch Start (0x80) clears cached palettes and objects
        if comp_state == 0x80 {
            self.palettes.clear();
            self.objects.clear();
            self.building.clear();
        }

        let mut objects = Vec::with_capacity(num_objects);
        let mut off = 11usize;
        for _ in 0..num_objects {
            if off + 8 > data.len() {
                break;
            }
            let object_id = u16::from_be_bytes([data[off], data[off + 1]]);
            let cropped_flag = data[off + 3];
            let x = u16::from_be_bytes([data[off + 4], data[off + 5]]) as u32;
            let y = u16::from_be_bytes([data[off + 6], data[off + 7]]) as u32;
            off += 8;
            let crop = if (cropped_flag & 0x80) != 0 && off + 8 <= data.len() {
                let cx = u16::from_be_bytes([data[off], data[off + 1]]) as u32;
                let cy = u16::from_be_bytes([data[off + 2], data[off + 3]]) as u32;
                let cw = u16::from_be_bytes([data[off + 4], data[off + 5]]) as u32;
                let ch = u16::from_be_bytes([data[off + 6], data[off + 7]]) as u32;
                off += 8;
                Some((cx, cy, cw, ch))
            } else {
                None
            };
            objects.push(CompObject {
                object_id,
                x,
                y,
                crop,
            });
        }

        self.pending_pcs = Some(PendingPcs {
            pts_ns,
            video_w: video_w.max(1),
            video_h: video_h.max(1),
            palette_id,
            objects,
        });
    }

    fn parse_pds(&mut self, data: &[u8], bt709: bool) {
        if data.len() < 2 {
            return;
        }
        let palette_id = data[0];
        let pal = self
            .palettes
            .entry(palette_id)
            .or_insert_with(|| [[0, 0, 0, 0]; 256]);
        let mut off = 2usize;
        while off + 5 <= data.len() {
            let id = data[off] as usize;
            let y = data[off + 1] as f32;
            let cr = data[off + 2] as f32;
            let cb = data[off + 3] as f32;
            let a = data[off + 4];
            let (r, g, b) = ycrcb_to_rgb(y, cr, cb, bt709);
            pal[id] = [r, g, b, a];
            off += 5;
        }
    }

    fn parse_ods(&mut self, data: &[u8]) {
        if data.len() < 4 {
            return;
        }
        let object_id = u16::from_be_bytes([data[0], data[1]]);
        let seq_flag = data[3];
        let is_first = (seq_flag & 0x80) != 0;
        let is_last = (seq_flag & 0x40) != 0;

        if is_first {
            if data.len() < 11 {
                return;
            }
            let total_len =
                ((data[4] as usize) << 16) | ((data[5] as usize) << 8) | (data[6] as usize);
            let width = u16::from_be_bytes([data[7], data[8]]) as u32;
            let height = u16::from_be_bytes([data[9], data[10]]) as u32;
            if width == 0 || height == 0 || width > 4096 || height > 4096 {
                return;
            }
            let expected_rle = total_len.saturating_sub(4);
            let mut rle_data = Vec::with_capacity(expected_rle.min(2 << 20));
            rle_data.extend_from_slice(&data[11..]);
            self.building.insert(
                object_id,
                InProgressObject {
                    width,
                    height,
                    expected_len: expected_rle,
                    rle_data,
                },
            );
        } else if let Some(obj) = self.building.get_mut(&object_id) {
            if obj.rle_data.len() + (data.len() - 4) <= 4 << 20 {
                obj.rle_data.extend_from_slice(&data[4..]);
            }
        }

        if is_last {
            if let Some(obj) = self.building.remove(&object_id) {
                let _ = obj.expected_len;
                let pixels = decode_pgs_rle(&obj.rle_data, obj.width as usize, obj.height as usize);
                self.objects.insert(
                    object_id,
                    DecodedObject {
                        width: obj.width,
                        height: obj.height,
                        pixels,
                    },
                );
            }
        }
    }

    fn commit_display_set(&mut self) -> Option<PgsEvent> {
        let pcs = self.pending_pcs.take()?;
        if pcs.objects.is_empty() {
            return Some(PgsEvent::Clear { pts_ns: pcs.pts_ns });
        }
        let palette = self.palettes.get(&pcs.palette_id)?;

        // Compute tight union bounding box of all composition objects on the video canvas
        let mut min_x = u32::MAX;
        let mut min_y = u32::MAX;
        let mut max_x = 0u32;
        let mut max_y = 0u32;

        struct Resolved<'a> {
            obj: &'a DecodedObject,
            dst_x: u32,
            dst_y: u32,
            src_x: u32,
            src_y: u32,
            w: u32,
            h: u32,
        }

        let mut resolved = Vec::new();
        for co in &pcs.objects {
            let Some(obj) = self.objects.get(&co.object_id) else {
                continue;
            };
            let (src_x, src_y, w, h) = match co.crop {
                Some((cx, cy, cw, ch)) => (
                    cx.min(obj.width),
                    cy.min(obj.height),
                    cw.min(obj.width.saturating_sub(cx)),
                    ch.min(obj.height.saturating_sub(cy)),
                ),
                None => (0, 0, obj.width, obj.height),
            };
            if w == 0 || h == 0 {
                continue;
            }
            let x0 = co.x.min(pcs.video_w);
            let y0 = co.y.min(pcs.video_h);
            let x1 = x0.saturating_add(w).min(pcs.video_w);
            let y1 = y0.saturating_add(h).min(pcs.video_h);
            if x1 <= x0 || y1 <= y0 {
                continue;
            }
            min_x = min_x.min(x0);
            min_y = min_y.min(y0);
            max_x = max_x.max(x1);
            max_y = max_y.max(y1);
            resolved.push(Resolved {
                obj,
                dst_x: x0,
                dst_y: y0,
                src_x,
                src_y,
                w: x1 - x0,
                h: y1 - y0,
            });
        }

        if resolved.is_empty() || max_x <= min_x || max_y <= min_y {
            return Some(PgsEvent::Clear { pts_ns: pcs.pts_ns });
        }

        let out_w = max_x - min_x;
        let out_h = max_y - min_y;
        let mut rgba = vec![0u8; (out_w * out_h * 4) as usize];

        for r in resolved {
            let dx_base = (r.dst_x - min_x) as usize;
            let dy_base = (r.dst_y - min_y) as usize;
            let obj_w = r.obj.width as usize;
            for row in 0..r.h as usize {
                let src_row = (r.src_y as usize + row) * obj_w + r.src_x as usize;
                let dst_row = (dy_base + row) * out_w as usize + dx_base;
                for col in 0..r.w as usize {
                    let idx = r.obj.pixels.get(src_row + col).copied().unwrap_or(0) as usize;
                    let col_rgba = palette[idx];
                    if col_rgba[3] > 0 {
                        let p = (dst_row + col) * 4;
                        rgba[p..p + 4].copy_from_slice(&col_rgba);
                    }
                }
            }
        }

        Some(PgsEvent::Display {
            pts_ns: pcs.pts_ns,
            bitmap: BitmapSubtitle {
                id: NEXT_BITMAP_ID.fetch_add(1, Ordering::Relaxed),
                canvas_w: pcs.video_w,
                canvas_h: pcs.video_h,
                x: min_x,
                y: min_y,
                width: out_w,
                height: out_h,
                rgba: Arc::new(rgba),
            },
        })
    }
}

fn decode_pgs_rle(rle: &[u8], width: usize, height: usize) -> Vec<u8> {
    let mut out = vec![0u8; width * height];
    let mut x = 0usize;
    let mut y = 0usize;
    let mut i = 0usize;

    while i < rle.len() && y < height {
        let b = rle[i];
        i += 1;
        if b != 0 {
            if x < width {
                out[y * width + x] = b;
            }
            x += 1;
            continue;
        }
        if i >= rle.len() {
            break;
        }
        let f = rle[i];
        i += 1;
        if f == 0 {
            // End of line
            x = 0;
            y += 1;
            continue;
        }
        let (run_len, color) = match f & 0xC0 {
            0x00 => ((f & 0x3F) as usize, 0u8),
            0x40 => {
                if i >= rle.len() {
                    break;
                }
                let len = (((f & 0x3F) as usize) << 8) | (rle[i] as usize);
                i += 1;
                (len, 0u8)
            }
            0x80 => {
                if i >= rle.len() {
                    break;
                }
                let color = rle[i];
                i += 1;
                ((f & 0x3F) as usize, color)
            }
            _ => {
                if i + 1 >= rle.len() {
                    break;
                }
                let len = (((f & 0x3F) as usize) << 8) | (rle[i] as usize);
                let color = rle[i + 1];
                i += 2;
                (len, color)
            }
        };
        let row_off = y * width;
        let end = (x + run_len).min(width);
        if x < end {
            out[row_off + x..row_off + end].fill(color);
        }
        x += run_len;
    }

    out
}

#[inline]
fn ycrcb_to_rgb(y: f32, cr: f32, cb: f32, bt709: bool) -> (u8, u8, u8) {
    let c = (y - 16.0) * 1.164383;
    let d = cb - 128.0;
    let e = cr - 128.0;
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

#[cfg(test)]
mod tests {
    use super::*;

    fn push_seg(dst: &mut Vec<u8>, seg_type: u8, payload: &[u8]) {
        dst.push(seg_type);
        dst.extend_from_slice(&(payload.len() as u16).to_be_bytes());
        dst.extend_from_slice(payload);
    }

    #[test]
    fn test_pgs_decode_and_clear() {
        let mut pkt = Vec::new();
        // PCS: 1920x1080, epoch start (0x80), palette 0, 1 object (id=1 at 100, 900)
        let mut pcs = vec![0u8; 19];
        pcs[0..2].copy_from_slice(&1920u16.to_be_bytes());
        pcs[2..4].copy_from_slice(&1080u16.to_be_bytes());
        pcs[7] = 0x80;
        pcs[9] = 0;
        pcs[10] = 1;
        pcs[11..13].copy_from_slice(&1u16.to_be_bytes());
        pcs[15..17].copy_from_slice(&100u16.to_be_bytes());
        pcs[17..19].copy_from_slice(&900u16.to_be_bytes());
        push_seg(&mut pkt, SEG_PCS, &pcs);

        // PDS: palette 0, entry 1 = white opaque (Y=235, Cr=128, Cb=128, A=255)
        let pds = vec![0, 0, 1, 235, 128, 128, 255];
        push_seg(&mut pkt, SEG_PDS, &pds);

        // ODS: object 1, first+last (0xC0), 4x2 pixels: row0 = 4x color 1, row1 = 2x transparent + 2x color 1
        let rle = vec![0x00, 0x84, 0x01, 0x00, 0x00, 0x00, 0x02, 0x01, 0x01, 0x00, 0x00];
        let total = (4 + rle.len()) as u32;
        let mut ods = vec![
            0, 1, 0, 0xC0,
            ((total >> 16) & 0xFF) as u8,
            ((total >> 8) & 0xFF) as u8,
            (total & 0xFF) as u8,
            0, 4, 0, 2,
        ];
        ods.extend_from_slice(&rle);
        push_seg(&mut pkt, SEG_ODS, &ods);
        push_seg(&mut pkt, SEG_END, &[]);

        let mut dec = PgsDecoder::new();
        let evs = dec.push_packet(&pkt, 2_000_000_000);
        assert_eq!(evs.len(), 1);
        match &evs[0] {
            PgsEvent::Display { pts_ns, bitmap } => {
                assert_eq!(*pts_ns, 2_000_000_000);
                assert_eq!((bitmap.canvas_w, bitmap.canvas_h), (1920, 1080));
                assert_eq!((bitmap.x, bitmap.y, bitmap.width, bitmap.height), (100, 900, 4, 2));
                // Row 0 pixel 0 should be near-white opaque
                assert!(bitmap.rgba[0] >= 250 && bitmap.rgba[3] == 255);
                // Row 1 pixel 0 should be transparent
                assert_eq!(bitmap.rgba[4 * 4 + 3], 0);
                // Row 1 pixel 2 should be white opaque
                assert_eq!(bitmap.rgba[(4 + 2) * 4 + 3], 255);
            }
            _ => panic!("expected Display event"),
        }

        // Clear display set (0 objects)
        let mut clear_pkt = Vec::new();
        let mut pcs_clear = vec![0u8; 11];
        pcs_clear[0..2].copy_from_slice(&1920u16.to_be_bytes());
        pcs_clear[2..4].copy_from_slice(&1080u16.to_be_bytes());
        push_seg(&mut clear_pkt, SEG_PCS, &pcs_clear);
        push_seg(&mut clear_pkt, SEG_END, &[]);
        let evs2 = dec.push_packet(&clear_pkt, 5_000_000_000);
        assert!(matches!(evs2.as_slice(), [PgsEvent::Clear { pts_ns: 5_000_000_000 }]));
    }
}
