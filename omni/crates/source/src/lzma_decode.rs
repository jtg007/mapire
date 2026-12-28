//! Reader for LZMA data, which some maps use to store their parts and their packed files.

const MATCH_MIN: usize = 2;
const POS_STATES: usize = 1 << 4;
const LEN_TO_POS_STATES: usize = 4;
const END_POS_MODEL: usize = 14;
const FULL_DISTANCES: usize = 1 << (END_POS_MODEL / 2);
const PROB_INIT: u16 = 1 << 10;
const TOP: u32 = 1 << 24;

struct RangeDecoder<'a> {
    data: &'a [u8],
    pos: usize,
    range: u32,
    code: u32,
}

impl<'a> RangeDecoder<'a> {
    fn new(data: &'a [u8]) -> Option<Self> {
        let start = data.get(..5)?;
        Some(Self {
            data,
            pos: 5,
            range: u32::MAX,
            code: u32::from_be_bytes([start[1], start[2], start[3], start[4]]),
        })
    }

    fn normalize(&mut self) {
        if self.range < TOP {
            self.range <<= 8;
            let byte = self.data.get(self.pos).copied().unwrap_or(0);
            self.code = (self.code << 8) | u32::from(byte);
            self.pos += 1;
        }
    }

    /// `true` once more bytes were used than there are, so the data is cut off or damaged.
    fn ran_out(&self) -> bool {
        self.pos > self.data.len() + 5
    }

    fn bit(&mut self, prob: &mut u16) -> usize {
        let bound = (self.range >> 11) * u32::from(*prob);
        let bit = if self.code < bound {
            self.range = bound;
            *prob += ((1 << 11) - *prob) >> 5;
            0
        } else {
            self.range -= bound;
            self.code -= bound;
            *prob -= *prob >> 5;
            1
        };
        self.normalize();
        bit
    }

    fn direct_bits(&mut self, count: usize) -> usize {
        let mut out = 0;
        for _ in 0..count {
            self.range >>= 1;
            let one = self.code >= self.range;
            if one {
                self.code -= self.range;
            }
            out = (out << 1) | usize::from(one);
            self.normalize();
        }
        out
    }

    fn tree(&mut self, probs: &mut [u16], bits: usize) -> usize {
        let mut m = 1;
        for _ in 0..bits {
            m = (m << 1) | self.bit(&mut probs[m]);
        }
        m - (1 << bits)
    }

    fn reverse_tree(&mut self, probs: &mut [u16], bits: usize) -> usize {
        let (mut m, mut out) = (1, 0);
        for i in 0..bits {
            let bit = self.bit(&mut probs[m]);
            m = (m << 1) | bit;
            out |= bit << i;
        }
        out
    }
}

struct LengthCoder {
    choice: [u16; 2],
    low: [[u16; 8]; POS_STATES],
    mid: [[u16; 8]; POS_STATES],
    high: [u16; 256],
}

impl LengthCoder {
    fn new() -> Self {
        Self {
            choice: [PROB_INIT; 2],
            low: [[PROB_INIT; 8]; POS_STATES],
            mid: [[PROB_INIT; 8]; POS_STATES],
            high: [PROB_INIT; 256],
        }
    }

    fn decode(&mut self, rc: &mut RangeDecoder<'_>, pos_state: usize) -> usize {
        if rc.bit(&mut self.choice[0]) == 0 {
            rc.tree(&mut self.low[pos_state], 3)
        } else if rc.bit(&mut self.choice[1]) == 0 {
            8 + rc.tree(&mut self.mid[pos_state], 3)
        } else {
            16 + rc.tree(&mut self.high, 8)
        }
    }
}

/// Unpacks raw LZMA `data` with its five property bytes. `None` if it does not give `out_len` bytes.
pub(crate) fn decode_lzma(props: &[u8], data: &[u8], out_len: usize) -> Option<Vec<u8>> {
    let packed = usize::from(*props.first()?);
    if packed >= 9 * 5 * 5 {
        return None;
    }
    let (lc, lp, pb) = (packed % 9, packed / 9 % 5, packed / 45);
    let mut rc = RangeDecoder::new(data)?;
    let mut literal = vec![PROB_INIT; 0x300 << (lc + lp)];
    let mut is_match = [[PROB_INIT; POS_STATES]; 12];
    let mut is_rep = [[PROB_INIT; 12]; 4];
    let mut is_rep0_long = [[PROB_INIT; POS_STATES]; 12];
    let mut pos_slot = [[PROB_INIT; 64]; LEN_TO_POS_STATES];
    let mut pos_special = [PROB_INIT; 1 + FULL_DISTANCES - END_POS_MODEL];
    let mut align = [PROB_INIT; 16];
    let (mut match_len, mut rep_len) = (LengthCoder::new(), LengthCoder::new());

    let mut out: Vec<u8> = Vec::with_capacity(out_len.min(data.len().saturating_mul(16)));
    let (mut state, mut reps) = (0usize, [0usize; 4]);
    while out.len() < out_len {
        if rc.ran_out() {
            return None;
        }
        let pos_state = out.len() & ((1 << pb) - 1);
        if rc.bit(&mut is_match[state][pos_state]) == 0 {
            let before = usize::from(out.last().copied().unwrap_or(0));
            let context = ((out.len() & ((1 << lp) - 1)) << lc) + (before >> (8 - lc));
            let probs = &mut literal[0x300 * context..0x300 * (context + 1)];
            let mut symbol = 1;
            if state >= 7 {
                let mut matched = usize::from(*out.get(out.len().checked_sub(reps[0] + 1)?)?);
                while symbol < 0x100 {
                    let match_bit = (matched >> 7) & 1;
                    matched <<= 1;
                    let bit = rc.bit(&mut probs[((1 + match_bit) << 8) + symbol]);
                    symbol = (symbol << 1) | bit;
                    if match_bit != bit {
                        break;
                    }
                }
            }
            while symbol < 0x100 {
                symbol = (symbol << 1) | rc.bit(&mut probs[symbol]);
            }
            out.push((symbol & 0xFF) as u8);
            state = match state {
                0..=3 => 0,
                4..=9 => state - 3,
                _ => state - 6,
            };
            continue;
        }
        let len = if rc.bit(&mut is_rep[0][state]) == 0 {
            reps = [reps[0], reps[0], reps[1], reps[2]];
            let len = match_len.decode(&mut rc, pos_state);
            state = if state < 7 { 7 } else { 10 };
            let slot = rc.tree(&mut pos_slot[len.min(LEN_TO_POS_STATES - 1)], 6);
            reps[0] = if slot < 4 {
                slot
            } else {
                let bits = (slot >> 1) - 1;
                let base = (2 | (slot & 1)) << bits;
                if slot < END_POS_MODEL {
                    base + rc.reverse_tree(&mut pos_special[base - slot..], bits)
                } else {
                    base + (rc.direct_bits(bits - 4) << 4) + rc.reverse_tree(&mut align, 4)
                }
            };
            len
        } else {
            let mut single = false;
            if rc.bit(&mut is_rep[1][state]) == 0 {
                single = rc.bit(&mut is_rep0_long[state][pos_state]) == 0;
            } else if rc.bit(&mut is_rep[2][state]) == 0 {
                reps.swap(0, 1);
            } else if rc.bit(&mut is_rep[3][state]) == 0 {
                reps = [reps[2], reps[0], reps[1], reps[3]];
            } else {
                reps = [reps[3], reps[0], reps[1], reps[2]];
            }
            if single {
                state = if state < 7 { 9 } else { 11 };
                out.push(*out.get(out.len().checked_sub(reps[0] + 1)?)?);
                continue;
            }
            state = if state < 7 { 8 } else { 11 };
            rep_len.decode(&mut rc, pos_state)
        };
        // A distance before the first byte is the end mark or damaged data.
        let from = out.len().checked_sub(reps[0].checked_add(1)?)?;
        for i in 0..(len + MATCH_MIN).min(out_len - out.len()) {
            out.push(out[from + i]);
        }
    }
    Some(out)
}

/// Unpacks a map part that starts with Valve's own `LZMA` header.
pub(crate) fn decode_valve_lzma(part: &[u8], max_len: usize) -> Option<Vec<u8>> {
    if part.get(..4)? != b"LZMA" {
        return None;
    }
    let size =
        |at: usize| Some(u32::from_le_bytes(part.get(at..at + 4)?.try_into().ok()?) as usize);
    let (unpacked, packed) = (size(4)?, size(8)?);
    let data = part.get(17..)?;
    let data = data.get(..packed).unwrap_or(data);
    (unpacked <= max_len).then(|| decode_lzma(part.get(12..17)?, data, unpacked))?
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Written by `lzma` of Python with a dictionary of 64 KiB.
    const PACKED: &str = "0026984a06ab905774ec5e55dce2367f6d6f6d5ec371be935fcc710c78b80d113b566d59a6b371f196b98e9d74f0241a41e7a7e505668a63107af242ebad088b061afc9f69bac43b6bfd097f40";

    #[test]
    fn unpacks_real_data_and_survives_damage() {
        let hex = |i: usize| u8::from_str_radix(&PACKED[i * 2..i * 2 + 2], 16).unwrap();
        let packed: Vec<u8> = (0..PACKED.len() / 2).map(hex).collect();
        let mut wanted = b"Mapire rescues old maps. ".repeat(12);
        wanted.extend(0..40u8);
        let mut part = b"LZMA".to_vec();
        part.extend((wanted.len() as u32).to_le_bytes());
        part.extend((packed.len() as u32).to_le_bytes());
        part.extend([0x5d, 0, 0, 1, 0]);
        part.extend(&packed);
        assert_eq!(decode_valve_lzma(&part, 1 << 20), Some(wanted));
        assert_eq!(decode_valve_lzma(&part, 100), None, "larger than allowed");
        for i in 0..part.len() {
            let _ = decode_valve_lzma(&part[..i], 1 << 20);
            let mut broken = part.clone();
            broken[i] ^= 0x5a;
            let _ = decode_valve_lzma(&broken, 1 << 20);
        }
    }
}
