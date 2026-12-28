//! CPU half of the encoder: parameter sets, slice headers, and joining the
//! macroblock bit strings produced by the GPU into complete NAL units.

pub const WORDS: usize = 256;
const SKIPPED: u32 = u32::MAX;

/// Values for the video usability information, as numbered by the standard.
#[derive(Clone, Copy)]
pub struct Color {
    pub primaries: u8,
    pub transfer: u8,
    pub matrix: u8,
}

pub struct Stream {
    pub width: usize,
    pub height: usize,
    pub rate: (u32, u32),
    pub color: Color,
    pub qp: i32,
}

#[derive(Default)]
struct Writer {
    bytes: Vec<u8>,
    pending: u64,
    count: u32,
}

impl Writer {
    #[inline]
    fn put(&mut self, value: u32, bits: u32) {
        self.pending = self.pending << bits | u64::from(value);
        self.count += bits;
        if self.count >= 32 {
            self.count -= 32;
            let word = (self.pending >> self.count) as u32;
            self.bytes.extend_from_slice(&word.to_be_bytes());
        }
    }

    fn flag(&mut self, value: bool) {
        self.put(value.into(), 1);
    }

    #[inline]
    fn unsigned(&mut self, value: u32) {
        let bits = (value + 1).ilog2();
        self.put(0, bits);
        self.put(value + 1, bits + 1);
    }

    fn signed(&mut self, value: i32) {
        self.unsigned(if value > 0 {
            2 * value as u32 - 1
        } else {
            2 * value.unsigned_abs()
        });
    }

    fn finish(mut self) -> Vec<u8> {
        self.flag(true);
        while !self.count.is_multiple_of(8) {
            self.flag(false);
        }
        while self.count > 0 {
            self.count -= 8;
            self.bytes.push((self.pending >> self.count) as u8);
        }
        self.bytes
    }
}

/// Appends `payload`, inserting a 3 wherever it would imitate a start code.
fn escape(payload: &[u8], out: &mut Vec<u8>) {
    let (mut start, mut i) = (0, 0);
    while i + 2 < payload.len() {
        // The third byte alone rules out most positions, three at a time.
        if payload[i + 2] > 3 {
            i += 3;
        } else if payload[i] == 0 && payload[i + 1] == 0 {
            out.extend_from_slice(&payload[start..i + 2]);
            out.push(3);
            start = i + 2;
            i += 2;
        } else {
            i += 1;
        }
    }
    out.extend_from_slice(&payload[start..]);
}

impl Stream {
    fn blocks(&self) -> (usize, usize) {
        (self.width.div_ceil(16), self.height.div_ceil(16))
    }

    /// The lowest level whose limits hold for this size, frame rate, and
    /// average bit rate.
    fn level(&self, bits_per_second: f64) -> u8 {
        let (w, h) = self.blocks();
        let size = (w * h) as f64;
        let speed = size * f64::from(self.rate.0) / f64::from(self.rate.1);
        // level_idc, macroblocks per second, macroblocks per frame, kbit/s
        const LEVELS: [(u8, f64, f64, f64); 11] = [
            (31, 108_000.0, 3_600.0, 14_000.0),
            (32, 216_000.0, 5_120.0, 20_000.0),
            (40, 245_760.0, 8_192.0, 20_000.0),
            (41, 245_760.0, 8_192.0, 50_000.0),
            (42, 522_240.0, 8_704.0, 50_000.0),
            (50, 589_824.0, 22_080.0, 135_000.0),
            (51, 983_040.0, 36_864.0, 240_000.0),
            (52, 2_073_600.0, 36_864.0, 240_000.0),
            (60, 4_177_920.0, 139_264.0, 240_000.0),
            (61, 8_355_840.0, 139_264.0, 480_000.0),
            (62, 16_711_680.0, 139_264.0, 800_000.0),
        ];
        let side = w.max(h) as f64;
        LEVELS
            .iter()
            .find(|l| {
                speed <= l.1
                    && size <= l.2
                    && side <= (8.0 * l.2).sqrt()
                    && bits_per_second <= l.3 * 1000.0
            })
            .map_or(62, |l| l.0)
    }

    /// Sequence and picture parameter sets, without start codes.
    pub fn parameter_sets(&self, bits_per_second: f64) -> (Vec<u8>, Vec<u8>) {
        let (w, h) = self.blocks();
        let mut s = Writer::default();
        // Main profile. The stream uses no tool beyond Constrained Baseline.
        s.put(77, 8);
        s.put(0b0100_0000, 8);
        s.put(self.level(bits_per_second).into(), 8);
        s.unsigned(0); // sequence id
        s.unsigned(4); // 8-bit frame_num
        s.unsigned(2); // output order is decoding order
        s.unsigned(1); // reference frames
        s.flag(false);
        s.unsigned(w as u32 - 1);
        s.unsigned(h as u32 - 1);
        s.flag(true); // progressive
        s.flag(true); // direct_8x8_inference
        let crop = (w * 16 - self.width, h * 16 - self.height);
        s.flag(crop != (0, 0));
        if crop != (0, 0) {
            s.unsigned(0);
            s.unsigned(crop.0 as u32 / 2);
            s.unsigned(0);
            s.unsigned(crop.1 as u32 / 2);
        }
        s.flag(true); // usability information
        s.flag(true); // square pixels
        s.put(1, 8);
        s.flag(false); // overscan
        s.flag(true); // video signal type
        s.put(5, 3);
        s.flag(false); // limited range
        s.flag(true);
        s.put(self.color.primaries.into(), 8);
        s.put(self.color.transfer.into(), 8);
        s.put(self.color.matrix.into(), 8);
        s.flag(false); // chroma location
        s.flag(true); // timing: two ticks per frame
        s.put(self.rate.1, 32);
        s.put(2 * self.rate.0, 32);
        s.flag(true);
        s.flag(false); // no NAL or VCL decoder model
        s.flag(false);
        s.flag(false);
        s.flag(true); // bitstream restrictions
        s.flag(true);
        s.unsigned(0);
        s.unsigned(0);
        s.unsigned(12);
        s.unsigned(12);
        s.unsigned(0); // no reordering, so decoders need not delay output
        s.unsigned(1);

        let mut p = Writer::default();
        p.unsigned(0);
        p.unsigned(0);
        p.flag(false); // CAVLC
        p.flag(false);
        p.unsigned(0); // one slice group
        p.unsigned(0);
        p.unsigned(0);
        p.flag(false);
        p.put(0, 2);
        p.signed(self.qp - 26);
        p.signed(0);
        p.signed(0);
        p.flag(true); // slices control deblocking
        p.flag(false);
        p.flag(false);
        let nal = |header: u8, w: Writer| {
            let mut out = vec![header];
            escape(&w.finish(), &mut out);
            out
        };
        (nal(0x67, s), nal(0x68, p))
    }

    /// One frame as a length-prefixed NAL unit. `position` counts frames since
    /// the last key frame. None if a macroblock overflowed its buffer.
    pub fn frame(
        &self,
        position: usize,
        group: usize,
        lengths: &[u32],
        words: &[u32],
    ) -> Option<Vec<u8>> {
        let key = position == 0;
        let total: u64 = lengths
            .iter()
            .filter(|&&n| n != SKIPPED)
            .map(|&n| u64::from(n) + 8)
            .sum();
        let mut w = Writer {
            bytes: Vec::with_capacity(total as usize / 8 + 64),
            ..Writer::default()
        };
        w.unsigned(0);
        w.unsigned(if key { 7 } else { 5 });
        w.unsigned(0);
        w.put(position as u32 & 255, 8);
        if key {
            w.unsigned(group as u32 & 1); // adjacent key frames must differ
            w.flag(false);
            w.flag(false);
        } else {
            w.flag(false); // default reference count
            w.flag(false); // default reference order
            w.flag(false); // sliding window
        }
        w.signed(0);
        w.unsigned(1); // no deblocking
        let mut skipped = 0;
        for (&bits, block) in lengths.iter().zip(words.as_chunks::<WORDS>().0) {
            if bits == SKIPPED {
                skipped += 1;
                continue;
            }
            if bits as usize > WORDS * 32 {
                return None;
            }
            if !key {
                w.unsigned(skipped);
                skipped = 0;
            }
            let (full, rest) = (bits as usize / 32, bits % 32);
            for &word in &block[..full] {
                w.put(word, 32);
            }
            if rest > 0 {
                w.put(block[full] >> (32 - rest), rest);
            }
        }
        if skipped > 0 {
            w.unsigned(skipped);
        }
        let payload = w.finish();
        let mut out = Vec::with_capacity(payload.len() + payload.len() / 64 + 16);
        out.extend_from_slice(&[0; 4]);
        out.push(if key { 0x65 } else { 0x61 });
        escape(&payload, &mut out);
        let size = (out.len() - 4) as u32;
        out[..4].copy_from_slice(&size.to_be_bytes());
        Some(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn escapes_start_codes_at_every_alignment() {
        for lead in 0..4 {
            for value in 0..=4 {
                let mut raw = vec![9; lead];
                raw.extend([0, 0, value, 0, 0, 0, 0, 1, 7]);
                let mut out = Vec::new();
                escape(&raw, &mut out);
                assert!(!out.windows(3).any(|w| w[0] == 0 && w[1] == 0 && w[2] < 3));
                // A decoder drops each 3 that follows two zeros.
                let (mut back, mut zeros) = (Vec::new(), 0);
                for &b in &out {
                    if zeros >= 2 && b == 3 {
                        zeros = 0;
                        continue;
                    }
                    zeros = if b == 0 { zeros + 1 } else { 0 };
                    back.push(b);
                }
                assert_eq!(back, raw);
            }
        }
    }

    #[test]
    fn writes_exponential_golomb_codes_across_words() {
        let mut w = Writer::default();
        for v in [0, 1, 2, 7] {
            w.unsigned(v);
        }
        w.signed(-1);
        w.put(u32::MAX, 32);
        let bits = format!("1010011{}{}{}1", "0001000", "011", "1".repeat(32));
        let padded = format!("{bits:0<width$}", width = bits.len().next_multiple_of(8));
        let expected: Vec<u8> = padded
            .as_bytes()
            .chunks(8)
            .map(|b| u8::from_str_radix(std::str::from_utf8(b).unwrap(), 2).unwrap())
            .collect();
        assert_eq!(w.finish(), expected);
    }
}
