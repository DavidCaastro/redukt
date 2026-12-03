//! Range coder for arithmetic compression.
//!
//! Carry-propagation range coder with 24-bit CDF precision.
//! Supports encoding/decoding over large alphabets (65K tokens).
//!
//! Design: Schindler-style carry propagation with u64 low.
//! shift_low handles byte output and carry resolution only.
//! Range normalization is done separately in encode/decode loops.

use std::fmt;

const TOP: u32 = 1 << 24;

/// Errors that can occur during arithmetic decoding.
#[derive(Debug, Clone)]
pub enum DecodeError {
    /// Range divided by total == 0 (stream corruption or CDF mismatch).
    RangeUnderflow { range: u32, total: u32 },
    /// Decoded symbol index exceeds expected vocabulary size.
    SymbolOutOfRange { symbol: usize, vocab_size: usize },
}

impl fmt::Display for DecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DecodeError::RangeUnderflow { range, total } =>
                write!(f, "decoder range underflow: range={} / total={} = 0", range, total),
            DecodeError::SymbolOutOfRange { symbol, vocab_size } =>
                write!(f, "decoded symbol {} out of range [0, {})", symbol, vocab_size),
        }
    }
}

/// Which range coder a stream uses (R-124). Declared in the RDKT header (PROFILE bit 7).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum CoderKind {
    /// 32-bit range, CDF total 2^24: AZTH v2-v5 and RDKT v5 archives written before R-124.
    Range32,
    /// 64-bit range, CDF total 2^28, shortest tail: what the encoder writes since R-124.
    Range64,
}

impl CoderKind {
    /// The coder this build writes.
    pub const CURRENT: CoderKind = CoderKind::Range64;

    /// Total of the quantized CDF the coder works with. The 32-bit range cannot afford more
    /// than 2^24; the 64-bit one keeps `range / total >= 2^28` with 2^28, and the minimum
    /// frequency of 1 then reserves 16 times less probability mass. 2^28 was chosen by
    /// measurement (2026-12-03, totals 2^24..2^30 on five files): a larger total helps
    /// cheap tokens (logs, XML) and makes a badly mispredicted token dearer (prose).
    pub fn cdf_total(self) -> u32 {
        match self {
            CoderKind::Range32 => TOP,
            CoderKind::Range64 => WIDE_CDF_TOTAL,
        }
    }
}

impl fmt::Display for CoderKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            CoderKind::Range32 => "32-bit range",
            CoderKind::Range64 => "64-bit range",
        })
    }
}

/// Quantized cumulative distribution function for range coding.
pub struct Cdf {
    cdf: Vec<u32>,
    pub total: u32,
}

impl Cdf {
    /// Build CDF from probability distribution.
    /// Every symbol gets minimum frequency 1. Total = 2^24 (the 32-bit coder's CDF).
    #[cfg(test)]
    pub fn from_probs(probs: &[f32]) -> Self {
        Self::from_probs_total(probs, TOP)
    }

    /// `from_probs` with an explicit total (`CoderKind::cdf_total`, at most 2^31).
    pub fn from_probs_total(probs: &[f32], total: u32) -> Self {
        let n = probs.len();
        let min_alloc = n as u64;
        assert!((total as u64) > min_alloc, "vocab {} exceeds CDF total {}", n, total);
        let remaining = total as u64 - min_alloc;

        let mut freqs = vec![1u32; n];
        let sum_p: f64 = probs.iter().map(|&p| p as f64).sum();
        let inv = if sum_p > 0.0 { 1.0 / sum_p } else { 0.0 };

        let mut extra_used = 0u64;
        for i in 0..n {
            // R-046: round-to-nearest instead of truncation (Nacrith audit)
            let extra = (probs[i] as f64 * inv * remaining as f64 + 0.5) as u64;
            freqs[i] += extra as u32;
            extra_used += extra;
        }

        // Fix rounding error on highest-frequency symbol
        let diff = remaining as i64 - extra_used as i64;
        if diff != 0 {
            let max_i = freqs.iter().enumerate()
                // SAFETY: freqs has n elements (from probs), n >= 1
                .max_by_key(|(_, &f)| f).unwrap().0;
            freqs[max_i] = (freqs[max_i] as i64 + diff) as u32;
        }

        let mut cdf = Vec::with_capacity(n + 1);
        cdf.push(0u32);
        let mut cum = 0u32;
        for &f in &freqs {
            cum += f;
            cdf.push(cum);
        }
        debug_assert_eq!(cum, total);

        Cdf { cdf, total }
    }

    /// Uniform CDF: all symbols equally likely.
    pub fn uniform(n: usize) -> Self {
        let freq_each = TOP / n as u32;
        let total = freq_each * n as u32;
        let mut cdf = Vec::with_capacity(n + 1);
        for i in 0..=n {
            cdf.push(i as u32 * freq_each);
        }
        Cdf { cdf, total }
    }

    /// CDF range for a known symbol: (cdf_low, cdf_high).
    #[inline]
    pub fn range(&self, symbol: usize) -> (u32, u32) {
        (self.cdf[symbol], self.cdf[symbol + 1])
    }

    /// Look up symbol from cumulative frequency (binary search).
    /// Returns (symbol, cdf_low, cdf_high).
    pub fn lookup(&self, cum_freq: u32) -> (usize, u32, u32) {
        let n = self.cdf.len() - 1;
        let mut lo = 0usize;
        let mut hi = n;
        while lo < hi {
            let mid = (lo + hi) / 2;
            if self.cdf[mid + 1] <= cum_freq {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        (lo, self.cdf[lo], self.cdf[lo + 1])
    }
}

/// Range encoder with carry propagation.
pub struct RangeEncoder {
    low: u64,
    range: u32,
    cache: u8,
    ff_count: u64,
    first: bool,
    output: Vec<u8>,
}

impl RangeEncoder {
    pub fn new() -> Self {
        Self {
            low: 0,
            range: 0xFFFF_FFFF,
            cache: 0,
            ff_count: 0,
            first: true,
            output: Vec::new(),
        }
    }

    /// Output one byte from the top of low, handling carry propagation.
    /// Does NOT touch range — caller manages range normalization.
    fn shift_low(&mut self) {
        let low32 = self.low as u32;
        if low32 < 0xFF00_0000 || (self.low >> 32) != 0 {
            let carry = (self.low >> 32) as u8;
            if !self.first {
                self.output.push(self.cache.wrapping_add(carry));
            }
            self.first = false;
            for _ in 0..self.ff_count {
                self.output.push(0xFF_u8.wrapping_add(carry));
            }
            self.ff_count = 0;
            self.cache = ((self.low >> 24) & 0xFF) as u8;
        } else {
            self.ff_count += 1;
        }
        self.low = (self.low & 0x00FF_FFFF) << 8;
    }

    /// Encode symbol with CDF range [cdf_low, cdf_high) out of total.
    pub fn encode(&mut self, cdf_low: u32, cdf_high: u32, total: u32) {
        let r = (self.range / total) as u64;
        debug_assert!(r > 0, "range underflow: {} / {}", self.range, total);
        self.low += cdf_low as u64 * r;
        self.range = if cdf_high < total {
            (r * (cdf_high - cdf_low) as u64) as u32
        } else {
            self.range - (r * cdf_low as u64) as u32
        };
        while self.range < TOP {
            self.shift_low();
            self.range <<= 8;
        }
    }

    /// Encode a symbol using a Cdf table.
    pub fn encode_symbol(&mut self, symbol: usize, cdf: &Cdf) {
        let (lo, hi) = cdf.range(symbol);
        self.encode(lo, hi, cdf.total);
    }

    /// Finish encoding. Returns compressed bytes.
    pub fn finish(mut self) -> Vec<u8> {
        // Flush remaining state: 5 shift_low calls to push out all pending bytes
        for _ in 0..5 {
            self.shift_low();
        }
        // Output the final cache byte (shift_low caches one byte ahead)
        if !self.first {
            self.output.push(self.cache);
            for _ in 0..self.ff_count {
                self.output.push(0xFF);
            }
        }
        self.output
    }

    /// Current output size estimate.
    pub fn size(&self) -> usize {
        self.output.len() + if self.first { 0 } else { 1 } + self.ff_count as usize
    }

}

/// Range decoder (mirrors encoder state transitions).
pub struct RangeDecoder<'a> {
    low: u32,
    range: u32,
    code: u32,
    input: std::borrow::Cow<'a, [u8]>,
    pos: usize,
}

impl<'a> RangeDecoder<'a> {
    pub fn new(input: &'a [u8]) -> Self {
        Self::from_cow(std::borrow::Cow::Borrowed(input))
    }

    /// Decoder that owns its input (R-100: lockstep slots outlive any borrow).
    /// Identical state transitions to `new`.
    pub fn new_owned(input: Vec<u8>) -> RangeDecoder<'static> {
        RangeDecoder::from_cow(std::borrow::Cow::Owned(input))
    }

    fn from_cow(input: std::borrow::Cow<'a, [u8]>) -> Self {
        let mut dec = Self {
            low: 0,
            range: 0xFFFF_FFFF,
            code: 0,
            input,
            pos: 0,
        };
        // Read 4 bytes to fill code (encoder uses `first` flag to suppress leading byte)
        for _ in 0..4 {
            dec.code = (dec.code << 8) | dec.next_byte() as u32;
        }
        dec
    }

    fn next_byte(&mut self) -> u8 {
        if self.pos < self.input.len() {
            let b = self.input[self.pos];
            self.pos += 1;
            b
        } else {
            0
        }
    }

    /// Get cumulative frequency for current position.
    fn get_freq(&self, total: u32) -> Result<u32, DecodeError> {
        let r = self.range / total;
        if r == 0 {
            return Err(DecodeError::RangeUnderflow { range: self.range, total });
        }
        Ok((self.code.wrapping_sub(self.low) / r).min(total - 1))
    }

    /// Update state after decoding symbol with range [cdf_low, cdf_high).
    fn update(&mut self, cdf_low: u32, cdf_high: u32, total: u32) {
        let r = self.range / total;
        self.low = self.low.wrapping_add(r * cdf_low);
        self.range = if cdf_high < total {
            r * (cdf_high - cdf_low)
        } else {
            self.range - r * cdf_low
        };
        while self.range < TOP {
            self.code = (self.code << 8) | self.next_byte() as u32;
            self.low <<= 8;
            self.range <<= 8;
        }
    }

    /// Decode one symbol using a Cdf table.
    /// Returns `Err` on range underflow (corrupted stream) or out-of-range symbol.
    pub fn decode_symbol(&mut self, cdf: &Cdf) -> Result<usize, DecodeError> {
        let cum = self.get_freq(cdf.total)?;
        let (sym, lo, hi) = cdf.lookup(cum);
        self.update(lo, hi, cdf.total);
        Ok(sym)
    }

    /// Decode one symbol, validating it falls within `[0, vocab_size)`.
    #[cfg(test)]
    pub fn decode_symbol_checked(
        &mut self, cdf: &Cdf, vocab_size: usize,
    ) -> Result<usize, DecodeError> {
        let sym = self.decode_symbol(cdf)?;
        if sym >= vocab_size {
            return Err(DecodeError::SymbolOutOfRange { symbol: sym, vocab_size });
        }
        Ok(sym)
    }
}

/// Lower bound of the normalized 64-bit range.
const WIDE_TOP: u64 = 1 << 56;
/// CDF total used with the 64-bit range (`CoderKind::Range64`). Frozen in the format.
const WIDE_CDF_TOTAL: u32 = 1 << 28;

/// Range encoder with a 64-bit range (R-124): the coder of archives with PROFILE bit 7.
///
/// Same carry-propagation scheme as `RangeEncoder`, with the range kept in [2^56, 2^64).
/// Against a CDF total of 2^28 the quotient `range / total` is at least 2^28, so the
/// truncation of the division wastes less than 2^-28 of the range per symbol (the 32-bit
/// coder keeps the quotient in 1..=255 and wastes up to half of it). `finish` writes the
/// shortest tail that still identifies the final interval; the decoder pads with zeros.
pub struct WideRangeEncoder {
    /// Bits 0..64 are the current window, bit 64 is a pending carry.
    low: u128,
    range: u64,
    cache: u8,
    ff_count: u64,
    first: bool,
    output: Vec<u8>,
}

impl WideRangeEncoder {
    pub fn new() -> Self {
        Self { low: 0, range: u64::MAX, cache: 0, ff_count: 0, first: true, output: Vec::new() }
    }

    /// Output the top byte of the window, resolving a pending carry.
    fn shift_low(&mut self) {
        let carry = (self.low >> 64) as u8;
        let top = (self.low >> 56) as u8;
        if top != 0xFF || carry != 0 {
            if !self.first {
                self.output.push(self.cache.wrapping_add(carry));
            }
            self.first = false;
            for _ in 0..self.ff_count {
                self.output.push(0xFF_u8.wrapping_add(carry));
            }
            self.ff_count = 0;
            self.cache = top;
        } else {
            self.ff_count += 1;
        }
        self.low = (self.low & (WIDE_TOP as u128 - 1)) << 8;
    }

    /// Encode symbol with CDF range [cdf_low, cdf_high) out of total.
    pub fn encode(&mut self, cdf_low: u32, cdf_high: u32, total: u32) {
        let r = self.range / total as u64;
        self.low += cdf_low as u128 * r as u128;
        self.range = if cdf_high < total {
            r * (cdf_high - cdf_low) as u64
        } else {
            self.range - r * cdf_low as u64
        };
        while self.range < WIDE_TOP {
            self.shift_low();
            self.range <<= 8;
        }
    }

    /// Encode a symbol using a Cdf table.
    pub fn encode_symbol(&mut self, symbol: usize, cdf: &Cdf) {
        let (lo, hi) = cdf.range(symbol);
        self.encode(lo, hi, cdf.total);
    }

    /// Current output size estimate.
    pub fn size(&self) -> usize {
        self.output.len() + if self.first { 0 } else { 1 } + self.ff_count as usize
    }

    /// Finish encoding. Returns compressed bytes.
    pub fn finish(mut self) -> Vec<u8> {
        // Shortest tail: the value inside [low, low + range) with the most trailing zero
        // bytes. `kept` = how many bytes of the window are written.
        let mut kept = 0u32;
        let value = loop {
            let mask: u128 = if kept >= 8 { 0 } else { (1u128 << (64 - 8 * kept)) - 1 };
            let v = (self.low + mask) & !mask;
            if kept >= 8 || v - self.low < self.range as u128 {
                break v;
            }
            kept += 1;
        };
        self.low = value;
        for _ in 0..kept {
            self.shift_low();
        }
        // With `kept == 0` the value can be the bare carry, still pending here.
        let carry = (self.low >> 64) as u8;
        if !self.first {
            self.output.push(self.cache.wrapping_add(carry));
            for _ in 0..self.ff_count {
                self.output.push(0xFF_u8.wrapping_add(carry));
            }
        }
        self.output
    }
}

/// Decoder for `WideRangeEncoder`. `code` is kept relative to the low end of the interval.
pub struct WideRangeDecoder<'a> {
    range: u64,
    code: u64,
    input: std::borrow::Cow<'a, [u8]>,
    pos: usize,
}

impl<'a> WideRangeDecoder<'a> {
    pub fn new(input: &'a [u8]) -> Self {
        Self::from_cow(std::borrow::Cow::Borrowed(input))
    }

    /// Decoder that owns its input (lockstep slots outlive any borrow).
    pub fn new_owned(input: Vec<u8>) -> WideRangeDecoder<'static> {
        WideRangeDecoder::from_cow(std::borrow::Cow::Owned(input))
    }

    fn from_cow(input: std::borrow::Cow<'a, [u8]>) -> Self {
        let mut dec = Self { range: u64::MAX, code: 0, input, pos: 0 };
        for _ in 0..8 {
            dec.code = (dec.code << 8) | dec.next_byte() as u64;
        }
        dec
    }

    fn next_byte(&mut self) -> u8 {
        let b = self.input.get(self.pos).copied().unwrap_or(0);
        self.pos += 1;
        b
    }

    /// Cumulative frequency the stream points at, in [0, total).
    pub fn target(&self, total: u32) -> u32 {
        let r = self.range / total as u64;
        (self.code / r).min(total as u64 - 1) as u32
    }

    /// Consume the symbol whose CDF range [cdf_low, cdf_high) contains `target`.
    pub fn advance(&mut self, cdf_low: u32, cdf_high: u32, total: u32) {
        let r = self.range / total as u64;
        self.code = self.code.wrapping_sub(r * cdf_low as u64);
        self.range = if cdf_high < total {
            r * (cdf_high - cdf_low) as u64
        } else {
            self.range - r * cdf_low as u64
        };
        while self.range < WIDE_TOP {
            self.code = (self.code << 8) | self.next_byte() as u64;
            self.range <<= 8;
        }
    }

    /// Decode one symbol using a Cdf table.
    pub fn decode_symbol(&mut self, cdf: &Cdf) -> usize {
        let (sym, lo, hi) = cdf.lookup(self.target(cdf.total));
        self.advance(lo, hi, cdf.total);
        sym
    }
}

/// The encoder of one coded stream, of the kind the header declares.
pub enum StreamEncoder {
    Narrow(RangeEncoder),
    Wide(WideRangeEncoder),
}

impl StreamEncoder {
    pub fn new(kind: CoderKind) -> Self {
        match kind {
            CoderKind::Range32 => StreamEncoder::Narrow(RangeEncoder::new()),
            CoderKind::Range64 => StreamEncoder::Wide(WideRangeEncoder::new()),
        }
    }

    pub fn encode_symbol(&mut self, symbol: usize, cdf: &Cdf) {
        match self {
            StreamEncoder::Narrow(e) => e.encode_symbol(symbol, cdf),
            StreamEncoder::Wide(e) => e.encode_symbol(symbol, cdf),
        }
    }

    /// Current output size estimate.
    pub fn size(&self) -> usize {
        match self {
            StreamEncoder::Narrow(e) => e.size(),
            StreamEncoder::Wide(e) => e.size(),
        }
    }

    pub fn finish(self) -> Vec<u8> {
        match self {
            StreamEncoder::Narrow(e) => e.finish(),
            StreamEncoder::Wide(e) => e.finish(),
        }
    }
}

/// The decoder of one coded stream, of the kind the header declares.
pub enum StreamDecoder<'a> {
    Narrow(RangeDecoder<'a>),
    Wide(WideRangeDecoder<'a>),
}

impl<'a> StreamDecoder<'a> {
    pub fn new(kind: CoderKind, input: &'a [u8]) -> Self {
        match kind {
            CoderKind::Range32 => StreamDecoder::Narrow(RangeDecoder::new(input)),
            CoderKind::Range64 => StreamDecoder::Wide(WideRangeDecoder::new(input)),
        }
    }

    /// Decoder that owns its input (lockstep slots outlive any borrow).
    pub fn new_owned(kind: CoderKind, input: Vec<u8>) -> StreamDecoder<'static> {
        match kind {
            CoderKind::Range32 => StreamDecoder::Narrow(RangeDecoder::new_owned(input)),
            CoderKind::Range64 => StreamDecoder::Wide(WideRangeDecoder::new_owned(input)),
        }
    }

    /// Decode one symbol, validating it falls within `[0, vocab_size)`.
    pub fn decode_symbol_checked(&mut self, cdf: &Cdf, vocab_size: usize) -> Result<usize, DecodeError> {
        let sym = match self {
            StreamDecoder::Narrow(d) => d.decode_symbol(cdf)?,
            StreamDecoder::Wide(d) => d.decode_symbol(cdf),
        };
        if sym >= vocab_size {
            return Err(DecodeError::SymbolOutOfRange { symbol: sym, vocab_size });
        }
        Ok(sym)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic pseudo-random stream for the wide coder tests.
    fn lcg(state: &mut u64) -> u64 {
        *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *state >> 33
    }

    fn skewed_cdf(n: usize, hot: usize, p_hot: f32) -> Cdf {
        let mut probs = vec![(1.0 - p_hot) / (n as f32 - 1.0); n];
        probs[hot] = p_hot;
        Cdf::from_probs(&probs)
    }

    #[test]
    fn wide_roundtrip_varying_distributions() {
        let mut seed = 7u64;
        let uniform = Cdf::uniform(50_280); // total below 2^24, as the first token of a stream
        let mut cdfs = Vec::new();
        let mut symbols = Vec::new();
        for i in 0..4000usize {
            let n = 2 + (lcg(&mut seed) as usize % 600);
            let hot = lcg(&mut seed) as usize % n;
            let p = [0.5f32, 0.9, 0.999, 0.999_99][i % 4];
            cdfs.push(skewed_cdf(n, hot, p));
            // Mostly the likely symbol, sometimes any other one (first and last included).
            symbols.push(match lcg(&mut seed) % 10 {
                0 => 0,
                1 => n - 1,
                2 => lcg(&mut seed) as usize % n,
                _ => hot,
            });
        }
        let mut enc = WideRangeEncoder::new();
        enc.encode_symbol(12_345, &uniform);
        for (s, c) in symbols.iter().zip(cdfs.iter()) {
            enc.encode_symbol(*s, c);
        }
        let bytes = enc.finish();
        let mut dec = WideRangeDecoder::new(&bytes);
        assert_eq!(dec.decode_symbol(&uniform), 12_345);
        for (i, (s, c)) in symbols.iter().zip(cdfs.iter()).enumerate() {
            assert_eq!(dec.decode_symbol(c), *s, "mismatch at position {}", i);
        }
    }

    #[test]
    fn wide_roundtrip_runs_of_ff_and_carry() {
        // Last-symbol-heavy streams push the low end up: long 0xFF runs and carries.
        let n = 256;
        let cdf = skewed_cdf(n, n - 1, 0.999_9);
        let mut seed = 99u64;
        let symbols: Vec<usize> = (0..20_000)
            .map(|_| if lcg(&mut seed) % 50 == 0 { lcg(&mut seed) as usize % n } else { n - 1 })
            .collect();
        let mut enc = WideRangeEncoder::new();
        for &s in &symbols {
            enc.encode_symbol(s, &cdf);
        }
        let bytes = enc.finish();
        let mut dec = WideRangeDecoder::new(&bytes);
        for (i, &s) in symbols.iter().enumerate() {
            assert_eq!(dec.decode_symbol(&cdf), s, "mismatch at position {}", i);
        }
    }

    #[test]
    fn wide_tail_is_short() {
        assert!(WideRangeEncoder::new().finish().is_empty());
        let cdf = Cdf::uniform(256);
        for len in 1..40usize {
            let symbols: Vec<usize> = (0..len).map(|i| (i * 37 + 11) % 256).collect();
            let mut enc = WideRangeEncoder::new();
            for &s in &symbols {
                enc.encode_symbol(s, &cdf);
            }
            let bytes = enc.finish();
            // `len` bytes of information: at most one byte of overhead.
            assert!(bytes.len() <= len + 1, "{} symbols coded in {} bytes", len, bytes.len());
            let mut dec = WideRangeDecoder::new(&bytes);
            for &s in &symbols {
                assert_eq!(dec.decode_symbol(&cdf), s);
            }
        }
    }

    #[test]
    fn wide_coder_reaches_the_ideal_length_on_cheap_symbols() {
        // 50,000 symbols of probability ~0.999: the regime where the 32-bit coder loses most.
        let cdf = skewed_cdf(1000, 3, 0.999);
        let (lo, hi) = cdf.range(3);
        let count = 50_000usize;
        let ideal_bits = count as f64 * -((hi - lo) as f64 / cdf.total as f64).log2();
        let mut wide = WideRangeEncoder::new();
        let mut legacy = RangeEncoder::new();
        for _ in 0..count {
            wide.encode_symbol(3, &cdf);
            legacy.encode_symbol(3, &cdf);
        }
        let wide_bits = wide.finish().len() as f64 * 8.0;
        let legacy_bits = legacy.finish().len() as f64 * 8.0;
        assert!(wide_bits <= ideal_bits + 16.0, "wide {} bits vs ideal {:.1}", wide_bits, ideal_bits);
        assert!(legacy_bits > wide_bits * 1.5, "legacy {} bits vs wide {}", legacy_bits, wide_bits);
    }

    #[test]
    fn wide_decoder_survives_garbage() {
        let cdf = skewed_cdf(300, 5, 0.9);
        let garbage: Vec<u8> = (0..64u32).map(|i| (i * 151 + 17) as u8).collect();
        for input in [&garbage[..], &[0xFF; 32][..], &[][..]] {
            let mut dec = WideRangeDecoder::new(input);
            for _ in 0..500 {
                assert!(dec.decode_symbol(&cdf) < 300);
            }
        }
    }

    #[test]
    fn roundtrip_uniform() {
        let n = 256;
        let cdf = Cdf::uniform(n);
        let symbols: Vec<usize> = (0..1000).map(|i| i % n).collect();

        let mut enc = RangeEncoder::new();
        for &s in &symbols {
            enc.encode_symbol(s, &cdf);
        }
        let compressed = enc.finish();

        let mut dec = RangeDecoder::new(&compressed);
        for (i, &expected) in symbols.iter().enumerate() {
            let got = dec.decode_symbol(&cdf).unwrap();
            assert_eq!(got, expected, "mismatch at position {}", i);
        }
    }

    #[test]
    fn roundtrip_skewed() {
        let n = 100;
        let mut probs = vec![0.001f32; n];
        probs[0] = 0.90;
        let sum: f32 = probs.iter().sum();
        for p in &mut probs { *p /= sum; }

        let cdf = Cdf::from_probs(&probs);
        let symbols: Vec<usize> = vec![0, 0, 0, 1, 0, 0, 50, 0, 99, 0, 0, 0, 42, 0];

        let mut enc = RangeEncoder::new();
        for &s in &symbols {
            enc.encode_symbol(s, &cdf);
        }
        let compressed = enc.finish();

        let mut dec = RangeDecoder::new(&compressed);
        for (i, &expected) in symbols.iter().enumerate() {
            let got = dec.decode_symbol(&cdf).unwrap();
            assert_eq!(got, expected, "mismatch at position {}", i);
        }
    }

    #[test]
    fn roundtrip_large_alphabet() {
        let n = 65536;
        let mut probs = vec![1e-8f32; n];
        probs[0] = 0.3;
        probs[1] = 0.2;
        probs[2] = 0.1;
        for i in 3..100 { probs[i] = 0.004; }
        let sum: f32 = probs.iter().sum();
        for p in &mut probs { *p /= sum; }

        let cdf = Cdf::from_probs(&probs);
        let symbols: Vec<usize> = vec![0, 1, 2, 50, 1000, 65535, 0, 0, 32768, 2];

        let mut enc = RangeEncoder::new();
        for &s in &symbols {
            enc.encode_symbol(s, &cdf);
        }
        let compressed = enc.finish();

        let mut dec = RangeDecoder::new(&compressed);
        for (i, &expected) in symbols.iter().enumerate() {
            let got = dec.decode_symbol(&cdf).unwrap();
            assert_eq!(got, expected, "mismatch at position {}", i);
        }
    }

    #[test]
    fn roundtrip_varying_distributions() {
        let n = 256;
        let symbols = vec![10, 200, 50, 100, 0, 255, 128];

        let mut enc = RangeEncoder::new();
        let mut cdfs = Vec::new();

        for &s in &symbols {
            let mut probs = vec![0.001f32; n];
            probs[s] = 0.5;
            probs[(s + 1) % n] = 0.2;
            let sum: f32 = probs.iter().sum();
            for p in &mut probs { *p /= sum; }

            let cdf = Cdf::from_probs(&probs);
            enc.encode_symbol(s, &cdf);
            cdfs.push(cdf);
        }

        let compressed = enc.finish();

        let mut dec = RangeDecoder::new(&compressed);
        for (i, &expected) in symbols.iter().enumerate() {
            let got = dec.decode_symbol(&cdfs[i]).unwrap();
            assert_eq!(got, expected, "mismatch at position {}", i);
        }
    }

    #[test]
    fn compression_efficiency() {
        let n = 256;
        let mut probs = vec![0.0001f32; n];
        probs[0] = 0.5;
        probs[1] = 0.3;
        probs[2] = 0.1;
        let sum: f32 = probs.iter().sum();
        for p in &mut probs { *p /= sum; }

        let cdf = Cdf::from_probs(&probs);
        let count = 10000;
        let mut enc = RangeEncoder::new();
        for _ in 0..count {
            enc.encode_symbol(0, &cdf);
        }
        let compressed = enc.finish();

        let actual_bits = compressed.len() as f64 * 8.0;
        let expected_bits = count as f64 * (-0.5f64.log2());
        let ratio = actual_bits / expected_bits;
        assert!(ratio < 1.05, "compression ratio {:.4} too far from 1.0", ratio);
        assert!(ratio > 0.95, "compression ratio {:.4} suspiciously low", ratio);
    }

    #[test]
    fn decode_symbol_checked_rejects_out_of_range() {
        let n = 256;
        let cdf = Cdf::uniform(n);
        let mut enc = RangeEncoder::new();
        enc.encode_symbol(200, &cdf);
        let compressed = enc.finish();

        let mut dec = RangeDecoder::new(&compressed);
        // vocab_size=100 but symbol 200 was encoded with n=256 CDF
        // The symbol decodes correctly as 200, but checked rejects it
        let result = dec.decode_symbol_checked(&cdf, 100);
        assert!(result.is_err());
        match result.unwrap_err() {
            DecodeError::SymbolOutOfRange { symbol, vocab_size } => {
                assert_eq!(symbol, 200);
                assert_eq!(vocab_size, 100);
            }
            other => panic!("expected SymbolOutOfRange, got: {}", other),
        }
    }

    #[test]
    fn decode_empty_stream_does_not_panic() {
        // Decoding from an empty stream should return valid results (zero-padded)
        // or an error, but never panic.
        let cdf = Cdf::uniform(256);
        let mut dec = RangeDecoder::new(&[]);
        // The decoder zero-pads missing bytes; this should not crash.
        let result = dec.decode_symbol(&cdf);
        assert!(result.is_ok());
    }

    #[test]
    fn decode_corrupted_stream_detected() {
        // Encode valid data, corrupt the stream, verify CRC would catch it
        // (the decoder may still decode "something" — CRC is the final guard).
        let n = 256;
        let cdf = Cdf::uniform(n);
        let symbols: Vec<usize> = vec![10, 20, 30, 40, 50];

        let mut enc = RangeEncoder::new();
        for &s in &symbols {
            enc.encode_symbol(s, &cdf);
        }
        let mut compressed = enc.finish();

        // Flip bits in the middle of the stream
        if compressed.len() > 2 {
            compressed[1] ^= 0xFF;
        }

        let mut dec = RangeDecoder::new(&compressed);
        let mut mismatch = false;
        for &expected in &symbols {
            match dec.decode_symbol(&cdf) {
                Ok(got) if got != expected => { mismatch = true; break; }
                Err(_) => { mismatch = true; break; }
                _ => {}
            }
        }
        // With corrupted data, we expect at least one mismatch or error
        assert!(mismatch, "corrupted stream should produce different symbols");
    }
}
