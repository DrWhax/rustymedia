//! Pure-Rust DVD VobSub (`S_VOBSUB`) bitmap subtitle decoder.
//!
//! Parses MKV `CodecPrivate` `.idx` palette & canvas size headers and decodes DVD SPU
//! packets (DCSQ control commands + interlaced 2-bit nibble RLE) into RGBA `BitmapSubtitle`s.

use super::pgs::BitmapSubtitle;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_VOBSUB_ID: AtomicU64 = AtomicU64::new(1 << 48);

#[derive(Debug, Clone)]
pub struct VobSubDecoder {
    canvas_w: u32,
    canvas_h: u32,
    palette: [[u8; 3]; 16],
}

impl VobSubDecoder {
    pub fn from_idx_header(extradata: &[u8]) -> Self {
        let mut canvas_w = 720u32;
        let mut canvas_h = 480u32;
        let mut palette = default_palette();

        let text = String::from_utf8_lossy(extradata);
        for raw_line in text.lines() {
            let line = raw_line.trim();
            if let Some(rest) = line.strip_prefix("size:") {
                let rest = rest.trim();
                if let Some((ws, hs)) = rest.split_once('x').or_else(|| rest.split_once('X')) {
                    if let (Ok(w), Ok(h)) = (ws.trim().parse::<u32>(), hs.trim().parse::<u32>()) {
                        if w > 0 && h > 0 {
                            canvas_w = w;
                            canvas_h = h;
                        }
                    }
                }
            } else if let Some(rest) = line.strip_prefix("palette:") {
                for (i, tok) in rest.split(',').take(16).enumerate() {
                    let hex = tok.trim().trim_start_matches('#');
                    if hex.len() >= 6 {
                        if let Ok(rgb) = u32::from_str_radix(&hex[..6], 16) {
                            palette[i] = [
                                ((rgb >> 16) & 0xFF) as u8,
                                ((rgb >> 8) & 0xFF) as u8,
                                (rgb & 0xFF) as u8,
                            ];
                        }
                    }
                }
            }
        }

        Self {
            canvas_w,
            canvas_h,
            palette,
        }
    }

    /// Decodes a single DVD SPU packet at `pts_ns` (with optional container `fallback_dur_ns`).
    /// Returns `(start_ns, end_ns, BitmapSubtitle)` on success.
    pub fn decode_packet(
        &self,
        data: &[u8],
        pts_ns: i64,
        fallback_dur_ns: i64,
    ) -> Option<(i64, i64, BitmapSubtitle)> {
        if data.len() < 4 {
            return None;
        }
        let pkt_size = u16::from_be_bytes([data[0], data[1]]) as usize;
        let ctrl_off = u16::from_be_bytes([data[2], data[3]]) as usize;
        let limit = if pkt_size >= 4 && pkt_size <= data.len() {
            pkt_size
        } else {
            data.len()
        };
        if ctrl_off < 4 || ctrl_off + 4 > limit {
            return None;
        }

        let mut color_idx = [0u8, 1, 2, 3];
        let mut alpha = [0u8, 255, 255, 255];
        let mut rect: Option<(u32, u32, u32, u32)> = None; // x1, y1, x2, y2
        let mut field_offs: Option<(usize, usize)> = None;
        let mut start_delay_ns: i64 = 0;
        let mut stop_delay_ns: Option<i64> = None;

        let mut dcsq_pos = ctrl_off;
        for _ in 0..32 {
            if dcsq_pos + 4 > limit {
                break;
            }
            let delay_ticks = u16::from_be_bytes([data[dcsq_pos], data[dcsq_pos + 1]]) as i64;
            let next_off = u16::from_be_bytes([data[dcsq_pos + 2], data[dcsq_pos + 3]]) as usize;
            let delay_ns = (delay_ticks * 1024 * 1_000_000_000) / 90_000;

            let mut pos = dcsq_pos + 4;
            while pos < limit {
                let cmd = data[pos];
                pos += 1;
                match cmd {
                    0x00 | 0x01 => {
                        start_delay_ns = delay_ns;
                    }
                    0x02 => {
                        stop_delay_ns = Some(delay_ns);
                    }
                    0x03 => {
                        if pos + 2 > limit {
                            break;
                        }
                        let b0 = data[pos];
                        let b1 = data[pos + 1];
                        pos += 2;
                        color_idx[3] = (b0 >> 4) & 0x0F;
                        color_idx[2] = b0 & 0x0F;
                        color_idx[1] = (b1 >> 4) & 0x0F;
                        color_idx[0] = b1 & 0x0F;
                    }
                    0x04 => {
                        if pos + 2 > limit {
                            break;
                        }
                        let b0 = data[pos];
                        let b1 = data[pos + 1];
                        pos += 2;
                        alpha[3] = ((b0 >> 4) & 0x0F) * 17;
                        alpha[2] = (b0 & 0x0F) * 17;
                        alpha[1] = ((b1 >> 4) & 0x0F) * 17;
                        alpha[0] = (b1 & 0x0F) * 17;
                    }
                    0x05 => {
                        if pos + 6 > limit {
                            break;
                        }
                        let x1 = ((data[pos] as u32) << 4) | ((data[pos + 1] as u32) >> 4);
                        let x2 = (((data[pos + 1] & 0x0F) as u32) << 8) | (data[pos + 2] as u32);
                        let y1 = ((data[pos + 3] as u32) << 4) | ((data[pos + 4] as u32) >> 4);
                        let y2 = (((data[pos + 4] & 0x0F) as u32) << 8) | (data[pos + 5] as u32);
                        pos += 6;
                        if x2 >= x1 && y2 >= y1 {
                            rect = Some((x1, y1, x2, y2));
                        }
                    }
                    0x06 => {
                        if pos + 4 > limit {
                            break;
                        }
                        let top = u16::from_be_bytes([data[pos], data[pos + 1]]) as usize;
                        let bot = u16::from_be_bytes([data[pos + 2], data[pos + 3]]) as usize;
                        pos += 4;
                        field_offs = Some((top, bot));
                    }
                    0x07 => {
                        if pos + 2 > limit {
                            break;
                        }
                        let chg_len = u16::from_be_bytes([data[pos], data[pos + 1]]) as usize;
                        pos = pos.saturating_add(chg_len.max(2));
                    }
                    0xFF => break,
                    _ => break,
                }
            }

            if next_off <= dcsq_pos || next_off >= limit {
                break;
            }
            dcsq_pos = next_off;
        }

        let (x1, y1, x2, y2) = rect?;
        let (top_off, bot_off) = field_offs?;
        let width = (x2 - x1 + 1).min(4096) as usize;
        let height = (y2 - y1 + 1).min(4096) as usize;
        if width == 0 || height == 0 || top_off >= ctrl_off || bot_off >= ctrl_off {
            return None;
        }

        let mut indices = vec![0u8; width * height];
        decode_spu_field(
            &data[top_off..bot_off.max(top_off).min(ctrl_off)],
            width,
            height,
            0,
            &mut indices,
        );
        decode_spu_field(&data[bot_off..ctrl_off], width, height, 1, &mut indices);

        // Convert 2-bit indices -> straight RGBA8 using SET_COLOR + SET_CONTR + .idx palette
        let mut rgba = vec![0u8; width * height * 4];
        let mut any_opaque = false;
        for (i, &px) in indices.iter().enumerate() {
            let slot = (px & 3) as usize;
            let a = alpha[slot];
            if a > 0 {
                any_opaque = true;
                let rgb = self.palette[(color_idx[slot] & 0x0F) as usize];
                let p = i * 4;
                rgba[p] = rgb[0];
                rgba[p + 1] = rgb[1];
                rgba[p + 2] = rgb[2];
                rgba[p + 3] = a;
            }
        }
        if !any_opaque {
            return None;
        }

        let start_ns = pts_ns.saturating_add(start_delay_ns);
        let dur_ns = match stop_delay_ns {
            Some(stop) if stop > start_delay_ns => stop - start_delay_ns,
            _ if fallback_dur_ns > 0 => fallback_dur_ns,
            _ => 3_500_000_000,
        };
        let end_ns = start_ns.saturating_add(dur_ns);

        let canvas_w = self.canvas_w.max(x2 + 1);
        let canvas_h = self.canvas_h.max(y2 + 1);
        let bmp = BitmapSubtitle {
            id: NEXT_VOBSUB_ID.fetch_add(1, Ordering::Relaxed),
            canvas_w,
            canvas_h,
            x: x1,
            y: y1,
            width: width as u32,
            height: height as u32,
            rgba: Arc::new(rgba),
        };
        Some((start_ns, end_ns, bmp))
    }
}

struct NibbleReader<'a> {
    data: &'a [u8],
    nibble_pos: usize,
}

impl<'a> NibbleReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            nibble_pos: 0,
        }
    }

    fn next(&mut self) -> Option<u8> {
        let byte_idx = self.nibble_pos >> 1;
        let b = *self.data.get(byte_idx)?;
        let val = if (self.nibble_pos & 1) == 0 {
            (b >> 4) & 0x0F
        } else {
            b & 0x0F
        };
        self.nibble_pos += 1;
        Some(val)
    }

    fn align_byte(&mut self) {
        if (self.nibble_pos & 1) != 0 {
            self.nibble_pos += 1;
        }
    }
}

fn decode_spu_field(
    src: &[u8],
    width: usize,
    height: usize,
    start_row: usize,
    dst: &mut [u8],
) {
    let mut r = NibbleReader::new(src);
    let mut y = start_row;
    let mut x = 0usize;

    while y < height {
        let Some(n0) = r.next() else {
            break;
        };
        let (run_len, color) = if n0 >= 4 {
            ((n0 >> 2) as usize, n0 & 3)
        } else {
            let Some(n1) = r.next() else {
                break;
            };
            let v = ((n0 as u16) << 4) | (n1 as u16);
            if v >= 16 {
                ((v >> 2) as usize, (v & 3) as u8)
            } else {
                let Some(n2) = r.next() else {
                    break;
                };
                let v = (v << 4) | (n2 as u16);
                if v >= 64 {
                    ((v >> 2) as usize, (v & 3) as u8)
                } else {
                    let Some(n3) = r.next() else {
                        break;
                    };
                    let v = (v << 4) | (n3 as u16);
                    ((v >> 2) as usize, (v & 3) as u8)
                }
            }
        };

        let count = if run_len == 0 {
            width.saturating_sub(x)
        } else {
            run_len.min(width.saturating_sub(x))
        };
        if count > 0 {
            let row_off = y * width;
            dst[row_off + x..row_off + x + count].fill(color);
            x += count;
        }
        if x >= width || run_len == 0 {
            r.align_byte();
            x = 0;
            y += 2;
        }
    }
}

fn default_palette() -> [[u8; 3]; 16] {
    [
        [0, 0, 0],
        [255, 255, 255],
        [128, 128, 128],
        [240, 220, 60],
        [200, 200, 200],
        [64, 64, 64],
        [255, 255, 255],
        [0, 0, 0],
        [255, 255, 255],
        [128, 128, 128],
        [192, 192, 192],
        [32, 32, 32],
        [240, 220, 60],
        [255, 255, 255],
        [128, 128, 128],
        [0, 0, 0],
    ]
}

/// Parse an external VobSub `.idx` + sibling `.sub` file pair into `(start_ns, end_ns, BitmapSubtitle)` cues.
pub fn parse_idx_sub_files(idx_path: &std::path::Path) -> anyhow::Result<Vec<(i64, i64, BitmapSubtitle)>> {
    let idx_bytes = std::fs::read(idx_path)?;
    let dec = VobSubDecoder::from_idx_header(&idx_bytes);

    let sub_path = {
        let lower = idx_path.with_extension("sub");
        if lower.is_file() {
            lower
        } else {
            let upper = idx_path.with_extension("SUB");
            if upper.is_file() {
                upper
            } else {
                anyhow::bail!("missing sibling .sub file for {}", idx_path.display());
            }
        }
    };
    let sub_data = std::fs::read(&sub_path)?;

    let text = String::from_utf8_lossy(&idx_bytes);
    let mut langidx: usize = 0;
    let mut cur_track: Option<usize> = None;
    let mut tracks: std::collections::BTreeMap<usize, Vec<(i64, usize)>> =
        std::collections::BTreeMap::new();

    for raw in text.lines() {
        let line = raw.trim();
        if let Some(rest) = line.strip_prefix("langidx:") {
            if let Ok(v) = rest.trim().parse::<usize>() {
                langidx = v;
            }
        } else if line.starts_with("id:") {
            if let Some(pos) = line.find("index:") {
                if let Ok(idx) = line[pos + 6..].trim().parse::<usize>() {
                    cur_track = Some(idx);
                }
            }
        } else if let Some(rest) = line.strip_prefix("timestamp:") {
            if let Some((ts_str, fp_part)) = rest.split_once(',') {
                if let Some(fp_str) = fp_part.trim().strip_prefix("filepos:") {
                    if let (Some(pts_ns), Ok(filepos)) = (
                        parse_idx_timestamp(ts_str.trim()),
                        usize::from_str_radix(fp_str.trim(), 16),
                    ) {
                        let tid = cur_track.unwrap_or(0);
                        tracks.entry(tid).or_default().push((pts_ns, filepos));
                    }
                }
            }
        }
    }

    let entries = tracks
        .remove(&langidx)
        .or_else(|| tracks.into_values().next())
        .unwrap_or_default();

    let mut cues = Vec::new();
    for (i, &(pts_ns, filepos)) in entries.iter().enumerate() {
        if filepos >= sub_data.len() {
            continue;
        }
        let next_pos = entries
            .get(i + 1)
            .map(|&(_, p)| p)
            .filter(|&p| p > filepos)
            .unwrap_or(sub_data.len())
            .min(sub_data.len());
        let spu = extract_spu_from_mpeg_ps(&sub_data[filepos..next_pos]);
        if spu.len() >= 4 {
            if let Some((s, e, bmp)) = dec.decode_packet(&spu, pts_ns, 0) {
                cues.push((s, e, bmp));
            }
        }
    }
    Ok(cues)
}

fn parse_idx_timestamp(s: &str) -> Option<i64> {
    // Format: HH:MM:SS:mmm (optional leading '-')
    let (neg, s) = if let Some(rest) = s.strip_prefix('-') {
        (true, rest)
    } else {
        (false, s)
    };
    let parts: Vec<&str> = s.split(':').collect();
    if parts.len() != 4 {
        return None;
    }
    let h: i64 = parts[0].parse().ok()?;
    let m: i64 = parts[1].parse().ok()?;
    let sec: i64 = parts[2].parse().ok()?;
    let ms: i64 = parts[3].parse().ok()?;
    let ns = ((h * 3600 + m * 60 + sec) * 1000 + ms) * 1_000_000;
    Some(if neg { -ns } else { ns })
}

fn extract_spu_from_mpeg_ps(slice: &[u8]) -> Vec<u8> {
    let mut spu = Vec::new();
    let mut target_len: Option<usize> = None;
    let mut i = 0usize;
    while i + 6 <= slice.len() {
        if slice[i] == 0x00 && slice[i + 1] == 0x00 && slice[i + 2] == 0x01 && slice[i + 3] == 0xBD
        {
            let pes_len = u16::from_be_bytes([slice[i + 4], slice[i + 5]]) as usize;
            let pes_end = (i + 6 + pes_len).min(slice.len());
            let body = &slice[i + 6..pes_end];
            if body.len() >= 3 && (body[0] & 0xC0) == 0x80 {
                let hdr_len = body[2] as usize;
                let payload_start = 3 + hdr_len;
                if payload_start + 1 < body.len() {
                    let sub_id = body[payload_start];
                    if (0x20..=0x3F).contains(&sub_id) {
                        let chunk = &body[payload_start + 1..];
                        if target_len.is_none() && chunk.len() >= 2 {
                            target_len = Some(u16::from_be_bytes([chunk[0], chunk[1]]) as usize);
                        }
                        spu.extend_from_slice(chunk);
                        if let Some(tl) = target_len {
                            if spu.len() >= tl {
                                spu.truncate(tl);
                                break;
                            }
                        }
                    }
                }
            }
            i = pes_end.max(i + 4);
        } else {
            i += 1;
        }
    }
    spu
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_vobsub_decode_spu() {
        let idx = b"size: 720x480\npalette: 000000, ffffff, 808080, ffff00\n";
        let dec = VobSubDecoder::from_idx_header(idx);
        assert_eq!((dec.canvas_w, dec.canvas_h), (720, 480));
        assert_eq!(dec.palette[1], [255, 255, 255]);

        // Build minimal 4x2 SPU packet:
        // Header (4 bytes) + top field RLE (2 bytes: 0x00, 0x01 => fill line with color 1) + bot field RLE (2 bytes: 0x00, 0x03 => fill line with color 3)
        // Wait: 4-nibble end-of-line code is 0x000c (run_len=0, color=c): 0001 -> color 1, 0003 -> color 3!
        let top_off = 4u16;
        let bot_off = 6u16;
        let ctrl_off = 8u16;

        let mut spu = vec![0u8; 4];
        spu.extend_from_slice(&[0x00, 0x01]); // top row: fill color 1
        spu.extend_from_slice(&[0x00, 0x03]); // bot row: fill color 3

        // DCSQ 0 at offset 8 (delay=0, next=off_dcsq1)
        let dcsq0_pos = spu.len();
        spu.extend_from_slice(&[0x00, 0x00, 0x00, 0x00]); // delay=0, next filled below
        // SET_COLOR: e2=3, e1=2, p=1, b=0 -> 0x32, 0x10
        spu.extend_from_slice(&[0x03, 0x32, 0x10]);
        // SET_CONTR: e2=15, e1=15, p=15, b=0 -> 0xFF, 0xF0
        spu.extend_from_slice(&[0x04, 0xFF, 0xF0]);
        // SET_DAREA: x1=100, x2=103 (w=4), y1=400, y2=401 (h=2)
        spu.extend_from_slice(&[
            0x05,
            (100 >> 4) as u8,
            (((100 & 0xF) << 4) | (103 >> 8)) as u8,
            (103 & 0xFF) as u8,
            (400 >> 4) as u8,
            (((400 & 0xF) << 4) | (401 >> 8)) as u8,
            (401 & 0xFF) as u8,
        ]);
        // SET_DSPXA: top=4, bot=6
        spu.extend_from_slice(&[0x06, 0, top_off as u8, 0, bot_off as u8]);
        // STA_DSP + END
        spu.extend_from_slice(&[0x01, 0xFF]);

        // DCSQ 1: STP_DSP at delay=176 ticks (~2.0s)
        let dcsq1_pos = spu.len() as u16;
        spu[dcsq0_pos + 2..dcsq0_pos + 4].copy_from_slice(&dcsq1_pos.to_be_bytes());
        spu.extend_from_slice(&176u16.to_be_bytes());
        spu.extend_from_slice(&dcsq1_pos.to_be_bytes());
        spu.extend_from_slice(&[0x02, 0xFF]);

        let total = spu.len() as u16;
        spu[0..2].copy_from_slice(&total.to_be_bytes());
        spu[2..4].copy_from_slice(&ctrl_off.to_be_bytes());

        let (s, e, bmp) = dec.decode_packet(&spu, 1_000_000_000, 0).expect("valid SPU");
        assert_eq!(s, 1_000_000_000);
        assert!(e > s + 1_900_000_000 && e < s + 2_100_000_000);
        assert_eq!((bmp.x, bmp.y, bmp.width, bmp.height), (100, 400, 4, 2));
        // Top row pixel 0: white opaque
        assert_eq!(&bmp.rgba[0..4], &[255, 255, 255, 255]);
        // Bottom row pixel 0: yellow opaque (palette[3] = ffff00)
        assert_eq!(&bmp.rgba[4 * 4..4 * 4 + 4], &[255, 255, 0, 255]);
    }
}
