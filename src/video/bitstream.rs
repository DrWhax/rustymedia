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
        if self.passthrough_annex_b || has_annex_b_start_code(packet) {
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
        if self.passthrough_annex_b || has_annex_b_start_code(packet) {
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
