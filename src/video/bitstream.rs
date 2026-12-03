//! Bitstream format converters (AVCC -> Annex B for H.264, HVCC -> Annex B for HEVC).

const START_CODE: [u8; 4] = [0x00, 0x00, 0x00, 0x01];

/// Converts length-prefixed AVCC packets (MP4 / MKV) into Annex B byte streams for H.264.
pub struct AvccToAnnexB {
    nal_length_size: usize,
    param_sets_annex_b: Vec<u8>,
    sent_params: bool,
    passthrough_annex_b: bool,
}

impl AvccToAnnexB {
    pub fn new(extradata: &[u8]) -> Self {
        if extradata.len() >= 7 && extradata[0] == 1 {
            let nal_length_size = ((extradata[4] & 0x03) + 1) as usize;
            let mut params = Vec::new();
            let mut pos = 5usize;
            if pos < extradata.len() {
                let num_sps = (extradata[pos] & 0x1F) as usize;
                pos += 1;
                for _ in 0..num_sps {
                    if pos + 2 > extradata.len() {
                        break;
                    }
                    let len = u16::from_be_bytes([extradata[pos], extradata[pos + 1]]) as usize;
                    pos += 2;
                    if pos + len <= extradata.len() {
                        params.extend_from_slice(&START_CODE);
                        params.extend_from_slice(&extradata[pos..pos + len]);
                    }
                    pos += len;
                }
            }
            if pos < extradata.len() {
                let num_pps = extradata[pos] as usize;
                pos += 1;
                for _ in 0..num_pps {
                    if pos + 2 > extradata.len() {
                        break;
                    }
                    let len = u16::from_be_bytes([extradata[pos], extradata[pos + 1]]) as usize;
                    pos += 2;
                    if pos + len <= extradata.len() {
                        params.extend_from_slice(&START_CODE);
                        params.extend_from_slice(&extradata[pos..pos + len]);
                    }
                    pos += len;
                }
            }
            Self {
                nal_length_size,
                param_sets_annex_b: params,
                sent_params: false,
                passthrough_annex_b: false,
            }
        } else {
            // Already Annex B (or raw H.264 with in-band SPS/PPS)
            let params = if has_annex_b_start_code(extradata) {
                extradata.to_vec()
            } else {
                Vec::new()
            };
            Self {
                nal_length_size: 4,
                param_sets_annex_b: params,
                sent_params: false,
                passthrough_annex_b: true,
            }
        }
    }

    pub fn reset(&mut self) {
        self.sent_params = false;
    }

    pub fn convert(&mut self, packet: &[u8], is_keyframe: bool, out: &mut Vec<u8>) {
        out.clear();
        if (!self.sent_params || is_keyframe) && !self.param_sets_annex_b.is_empty() {
            out.extend_from_slice(&self.param_sets_annex_b);
            self.sent_params = true;
        }
        if self.passthrough_annex_b {
            out.extend_from_slice(packet);
            return;
        }

        let mut pos = 0usize;
        let len_sz = self.nal_length_size;
        while pos + len_sz <= packet.len() {
            let nal_len = read_be_len(&packet[pos..pos + len_sz]);
            pos += len_sz;
            if nal_len == 0 || pos + nal_len > packet.len() {
                break;
            }
            out.extend_from_slice(&START_CODE);
            out.extend_from_slice(&packet[pos..pos + nal_len]);
            pos += nal_len;
        }
    }
}

/// Converts length-prefixed HVCC packets (MP4 / MKV) into Annex B byte streams for HEVC/H.265.
pub struct HvccToAnnexB {
    nal_length_size: usize,
    param_sets_annex_b: Vec<u8>,
    sent_params: bool,
    passthrough_annex_b: bool,
}

impl HvccToAnnexB {
    pub fn new(extradata: &[u8]) -> Self {
        if extradata.len() >= 23 && (extradata[0] == 1 || extradata[0] == 0) && !has_annex_b_start_code(extradata) {
            let nal_length_size = ((extradata[21] & 0x03) + 1) as usize;
            let num_arrays = extradata[22] as usize;
            let mut params = Vec::new();
            let mut pos = 23usize;
            for _ in 0..num_arrays {
                if pos + 3 > extradata.len() {
                    break;
                }
                let _nal_type = extradata[pos] & 0x3F;
                let num_nalus = u16::from_be_bytes([extradata[pos + 1], extradata[pos + 2]]) as usize;
                pos += 3;
                for _ in 0..num_nalus {
                    if pos + 2 > extradata.len() {
                        break;
                    }
                    let len = u16::from_be_bytes([extradata[pos], extradata[pos + 1]]) as usize;
                    pos += 2;
                    if pos + len <= extradata.len() {
                        params.extend_from_slice(&START_CODE);
                        params.extend_from_slice(&extradata[pos..pos + len]);
                    }
                    pos += len;
                }
            }
            Self {
                nal_length_size,
                param_sets_annex_b: params,
                sent_params: false,
                passthrough_annex_b: false,
            }
        } else {
            let params = if has_annex_b_start_code(extradata) {
                extradata.to_vec()
            } else {
                Vec::new()
            };
            Self {
                nal_length_size: 4,
                param_sets_annex_b: params,
                sent_params: false,
                passthrough_annex_b: true,
            }
        }
    }

    pub fn reset(&mut self) {
        self.sent_params = false;
    }

    pub fn convert(&mut self, packet: &[u8], is_keyframe: bool, out: &mut Vec<u8>) {
        out.clear();
        if (!self.sent_params || is_keyframe) && !self.param_sets_annex_b.is_empty() {
            out.extend_from_slice(&self.param_sets_annex_b);
            self.sent_params = true;
        }
        if self.passthrough_annex_b {
            out.extend_from_slice(packet);
            return;
        }

        let mut pos = 0usize;
        let len_sz = self.nal_length_size;
        while pos + len_sz <= packet.len() {
            let nal_len = read_be_len(&packet[pos..pos + len_sz]);
            pos += len_sz;
            if nal_len == 0 || pos + nal_len > packet.len() {
                break;
            }
            out.extend_from_slice(&START_CODE);
            out.extend_from_slice(&packet[pos..pos + nal_len]);
            pos += nal_len;
        }
    }
}

fn read_be_len(bytes: &[u8]) -> usize {
    let mut val = 0usize;
    for &b in bytes {
        val = (val << 8) | b as usize;
    }
    val
}

fn has_annex_b_start_code(data: &[u8]) -> bool {
    (data.len() >= 4 && data[0] == 0 && data[1] == 0 && data[2] == 0 && data[3] == 1)
        || (data.len() >= 3 && data[0] == 0 && data[1] == 0 && data[2] == 1)
}

// ============================================================================
// Pure-Rust H.264 & HEVC SPS VUI Color Metadata Extractor (HDR fallback)
// ============================================================================

use crate::demux::{ColorInfo, VideoCodec};

/// Extracts `(width, height, Option<ColorInfo>)` from H.264 (`avcC`/Annex B) or HEVC (`hvcC`/Annex B) SPS.
pub fn parse_sps_info(codec: VideoCodec, data: &[u8]) -> Option<(u32, u32, Option<ColorInfo>)> {
    if data.is_empty() {
        return None;
    }
    match codec {
        VideoCodec::H264 => {
            let mut conv = AvccToAnnexB::new(data);
            let mut annex = Vec::new();
            conv.convert(&[], true, &mut annex);
            let scan = if annex.is_empty() { data } else { &annex };
            for nal in iter_annex_b_nals(scan) {
                if !nal.is_empty() && (nal[0] & 0x1F) == 7 {
                    let rbsp = remove_emulation_prevention(&nal[1..]);
                    if let Some(info) = parse_h264_sps(&rbsp) {
                        return Some(info);
                    }
                }
            }
            None
        }
        VideoCodec::Hevc => {
            let mut conv = HvccToAnnexB::new(data);
            let mut annex = Vec::new();
            conv.convert(&[], true, &mut annex);
            let scan = if annex.is_empty() { data } else { &annex };
            for nal in iter_annex_b_nals(scan) {
                if nal.len() > 2 && ((nal[0] >> 1) & 0x3F) == 33 {
                    let rbsp = remove_emulation_prevention(&nal[2..]);
                    if let Some(info) = parse_hevc_sps(&rbsp) {
                        return Some(info);
                    }
                }
            }
            None
        }
        _ => None,
    }
}

/// Extracts VUI color metadata (primaries, transfer, matrix, range) from H.264 (`avcC`/Annex B)
/// or HEVC (`hvcC`/Annex B) extradata when container color boxes are missing or incomplete.
pub fn parse_sps_color_info(codec: VideoCodec, extradata: &[u8]) -> Option<ColorInfo> {
    parse_sps_info(codec, extradata).and_then(|(_, _, c)| c)
}

fn iter_annex_b_nals(data: &[u8]) -> Vec<&[u8]> {
    let mut nals = Vec::new();
    let mut i = 0usize;
    let mut nal_start: Option<usize> = None;
    while i + 2 < data.len() {
        let sc_len = if i + 3 < data.len()
            && data[i] == 0
            && data[i + 1] == 0
            && data[i + 2] == 0
            && data[i + 3] == 1
        {
            4
        } else if data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1 {
            3
        } else {
            0
        };
        if sc_len > 0 {
            if let Some(s) = nal_start {
                if i > s {
                    nals.push(&data[s..i]);
                }
            }
            i += sc_len;
            nal_start = Some(i);
        } else {
            i += 1;
        }
    }
    if let Some(s) = nal_start {
        if data.len() > s {
            nals.push(&data[s..]);
        }
    }
    nals
}

fn remove_emulation_prevention(src: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(src.len());
    let mut zeros = 0u32;
    for &b in src {
        if zeros >= 2 && b == 3 {
            zeros = 0;
            continue;
        }
        out.push(b);
        if b == 0 {
            zeros += 1;
        } else {
            zeros = 0;
        }
    }
    out
}

struct BitReader<'a> {
    data: &'a [u8],
    bit_pos: usize,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, bit_pos: 0 }
    }

    fn bits_left(&self) -> usize {
        (self.data.len() * 8).saturating_sub(self.bit_pos)
    }

    fn flag(&mut self) -> Option<bool> {
        if self.bit_pos >= self.data.len() * 8 {
            return None;
        }
        let byte = self.data[self.bit_pos >> 3];
        let bit = (byte >> (7 - (self.bit_pos & 7))) & 1;
        self.bit_pos += 1;
        Some(bit != 0)
    }

    fn u(&mut self, n: usize) -> Option<u32> {
        if n > 32 || self.bits_left() < n {
            return None;
        }
        let mut v = 0u32;
        for _ in 0..n {
            v = (v << 1) | u32::from(self.flag()?);
        }
        Some(v)
    }

    fn skip(&mut self, n: usize) -> Option<()> {
        if self.bits_left() < n {
            return None;
        }
        self.bit_pos += n;
        Some(())
    }

    fn ue(&mut self) -> Option<u32> {
        let mut zeros = 0usize;
        while !self.flag()? {
            zeros += 1;
            if zeros > 31 {
                return None;
            }
        }
        if zeros == 0 {
            return Some(0);
        }
        let suffix = self.u(zeros)?;
        Some(((1u32 << zeros) - 1).checked_add(suffix)?)
    }

    fn se(&mut self) -> Option<i32> {
        let v = self.ue()?;
        let mag = ((v + 1) >> 1) as i32;
        Some(if v & 1 == 1 { mag } else { -mag })
    }
}

fn parse_h264_sps(rbsp: &[u8]) -> Option<(u32, u32, Option<ColorInfo>)> {
    let mut r = BitReader::new(rbsp);
    let profile_idc = r.u(8)?;
    r.skip(16)?; // constraint flags + level_idc
    let _sps_id = r.ue()?;

    let mut chroma_format_idc = 1u32;
    let mut separate_colour_plane = false;
    if matches!(
        profile_idc,
        100 | 110 | 122 | 244 | 44 | 83 | 86 | 118 | 128 | 138 | 139 | 134 | 135
    ) {
        chroma_format_idc = r.ue()?;
        if chroma_format_idc == 3 {
            separate_colour_plane = r.flag()?;
        }
        let _bit_depth_luma = r.ue()?;
        let _bit_depth_chroma = r.ue()?;
        r.skip(1)?; // qpprime_y_zero_transform_bypass_flag
        if r.flag()? {
            let count = if chroma_format_idc != 3 { 8 } else { 12 };
            for i in 0..count {
                if r.flag()? {
                    let sz = if i < 6 { 16 } else { 64 };
                    let mut last = 8i32;
                    let mut next = 8i32;
                    for _ in 0..sz {
                        if next != 0 {
                            next = (last + r.se()? + 256) % 256;
                        }
                        if next != 0 {
                            last = next;
                        }
                    }
                }
            }
        }
    }

    let _log2_max_frame_num = r.ue()?;
    let poc_type = r.ue()?;
    if poc_type == 0 {
        let _ = r.ue()?;
    } else if poc_type == 1 {
        r.skip(1)?;
        let _ = r.se()?;
        let _ = r.se()?;
        let n = r.ue()? as usize;
        for _ in 0..n.min(256) {
            let _ = r.se()?;
        }
    }
    let _max_refs = r.ue()?;
    r.skip(1)?; // gaps_in_frame_num_value_allowed_flag
    let w_mbs = r.ue()? + 1;
    let h_mbs = r.ue()? + 1;
    let frame_mbs_only = r.flag()?;
    if !frame_mbs_only {
        r.skip(1)?; // mb_adaptive_frame_field_flag
    }
    r.skip(1)?; // direct_8x8_inference_flag
    let (crop_l, crop_r, crop_t, crop_b) = if r.flag()? {
        (r.ue()?, r.ue()?, r.ue()?, r.ue()?)
    } else {
        (0, 0, 0, 0)
    };
    let (sub_w, sub_h) = if separate_colour_plane || chroma_format_idc == 0 {
        (1u32, 1u32)
    } else if chroma_format_idc == 1 {
        (2, 2)
    } else if chroma_format_idc == 2 {
        (2, 1)
    } else {
        (1, 1)
    };
    let frame_mult = if frame_mbs_only { 1u32 } else { 2u32 };
    let width = (w_mbs * 16).saturating_sub((crop_l + crop_r) * sub_w);
    let height = (h_mbs * 16 * frame_mult).saturating_sub((crop_t + crop_b) * sub_h * frame_mult);

    let color = if r.flag().unwrap_or(false) {
        parse_vui_color_block(&mut r)
    } else {
        None
    };
    Some((width, height, color))
}

fn parse_hevc_sps(rbsp: &[u8]) -> Option<(u32, u32, Option<ColorInfo>)> {
    let mut r = BitReader::new(rbsp);
    r.skip(4)?; // sps_video_parameter_set_id
    let max_sub_layers_m1 = r.u(3)? as usize;
    r.skip(1)?; // sps_temporal_id_nesting_flag

    // profile_tier_level(1, max_sub_layers_m1)
    r.skip(88)?; // general profile/flags/constraints
    r.skip(8)?; // general_level_idc
    let mut sub_profile = [false; 8];
    let mut sub_level = [false; 8];
    for i in 0..max_sub_layers_m1 {
        sub_profile[i] = r.flag()?;
        sub_level[i] = r.flag()?;
    }
    if max_sub_layers_m1 > 0 {
        for _ in max_sub_layers_m1..8 {
            r.skip(2)?;
        }
    }
    for i in 0..max_sub_layers_m1 {
        if sub_profile[i] {
            r.skip(88)?;
        }
        if sub_level[i] {
            r.skip(8)?;
        }
    }

    let _sps_id = r.ue()?;
    let chroma_format_idc = r.ue()?;
    let mut separate_colour_plane = false;
    if chroma_format_idc == 3 {
        separate_colour_plane = r.flag()?;
    }
    let coded_w = r.ue()?;
    let coded_h = r.ue()?;
    let (crop_l, crop_r, crop_t, crop_b) = if r.flag()? {
        (r.ue()?, r.ue()?, r.ue()?, r.ue()?)
    } else {
        (0, 0, 0, 0)
    };
    let (sub_w, sub_h) = if separate_colour_plane || chroma_format_idc == 0 {
        (1u32, 1u32)
    } else if chroma_format_idc == 1 {
        (2, 2)
    } else if chroma_format_idc == 2 {
        (2, 1)
    } else {
        (1, 1)
    };
    let width = coded_w.saturating_sub((crop_l + crop_r) * sub_w);
    let height = coded_h.saturating_sub((crop_t + crop_b) * sub_h);
    let _bd_luma = r.ue()?;
    let _bd_chroma = r.ue()?;
    let log2_max_poc_lsb_m4 = r.ue()? as usize;
    let sub_layer_ordering = r.flag()?;
    let start_layer = if sub_layer_ordering { 0 } else { max_sub_layers_m1 };
    for _ in start_layer..=max_sub_layers_m1 {
        let _ = r.ue()?;
        let _ = r.ue()?;
        let _ = r.ue()?;
    }
    let _ = r.ue()?; // log2_min_luma_coding_block_size_minus3
    let _ = r.ue()?; // log2_diff_max_min_luma_coding_block_size
    let _ = r.ue()?; // log2_min_luma_transform_block_size_minus2
    let _ = r.ue()?; // log2_diff_max_min_luma_transform_block_size
    let _ = r.ue()?; // max_transform_hierarchy_depth_inter
    let _ = r.ue()?; // max_transform_hierarchy_depth_intra

    if r.flag()? {
        // scaling_list_enabled_flag
        if r.flag()? {
            // sps_scaling_list_data_present_flag
            for size_id in 0..4usize {
                let step = if size_id == 3 { 3 } else { 1 };
                let mut m = 0usize;
                while m < 6 {
                    if !r.flag()? {
                        let _ = r.ue()?;
                    } else {
                        let coef_num = (1usize << (4 + (size_id << 1))).min(64);
                        if size_id > 1 {
                            let _ = r.se()?;
                        }
                        for _ in 0..coef_num {
                            let _ = r.se()?;
                        }
                    }
                    m += step;
                }
            }
        }
    }
    r.skip(1)?; // amp_enabled_flag
    r.skip(1)?; // sample_adaptive_offset_enabled_flag
    if r.flag()? {
        // pcm_enabled_flag
        r.skip(8)?; // pcm bit depths
        let _ = r.ue()?;
        let _ = r.ue()?;
        r.skip(1)?;
    }

    // Short-term reference picture sets
    let num_st_rps = r.ue()? as usize;
    let mut num_delta_pocs = Vec::with_capacity(num_st_rps.min(64));
    for idx in 0..num_st_rps.min(64) {
        let inter_ref = if idx > 0 { r.flag()? } else { false };
        if inter_ref {
            let delta_idx_m1 = 0usize;
            let ref_idx = idx.saturating_sub(delta_idx_m1 + 1);
            let ref_count = num_delta_pocs.get(ref_idx).copied().unwrap_or(0);
            r.skip(1)?; // delta_rps_sign
            let _ = r.ue()?; // abs_delta_rps_minus1
            let mut count = 0usize;
            for _ in 0..=ref_count {
                let used = r.flag()?;
                let keep = if used { true } else { r.flag()? };
                if keep {
                    count += 1;
                }
            }
            num_delta_pocs.push(count);
        } else {
            let num_neg = r.ue()? as usize;
            let num_pos = r.ue()? as usize;
            for _ in 0..num_neg.min(32) {
                let _ = r.ue()?;
                r.skip(1)?;
            }
            for _ in 0..num_pos.min(32) {
                let _ = r.ue()?;
                r.skip(1)?;
            }
            num_delta_pocs.push(num_neg + num_pos);
        }
    }

    if r.flag()? {
        // long_term_ref_pics_present_flag
        let n = r.ue()? as usize;
        let poc_bits = (log2_max_poc_lsb_m4 + 4).min(16);
        for _ in 0..n.min(32) {
            r.skip(poc_bits + 1)?;
        }
    }
    r.skip(2)?; // sps_temporal_mvp_enabled_flag + strong_intra_smoothing_enabled_flag
    let color = if r.flag().unwrap_or(false) {
        parse_vui_color_block(&mut r)
    } else {
        None
    };
    Some((width, height, color))
}

fn parse_vui_color_block(r: &mut BitReader<'_>) -> Option<ColorInfo> {
    if r.flag()? {
        // aspect_ratio_info_present_flag
        let idc = r.u(8)?;
        if idc == 255 {
            r.skip(32)?; // sar_width + sar_height
        }
    }
    if r.flag()? {
        // overscan_info_present_flag
        r.skip(1)?;
    }
    if !r.flag()? {
        // video_signal_type_present_flag
        return None;
    }
    r.skip(3)?; // video_format
    let full_range = r.flag()?;
    let (primaries, transfer, matrix) = if r.flag()? {
        // colour_description_present_flag
        (r.u(8)? as u16, r.u(8)? as u16, r.u(8)? as u16)
    } else {
        (2, 2, 2)
    };
    Some(ColorInfo::from_cicp(primaries, transfer, matrix, full_range))
}
