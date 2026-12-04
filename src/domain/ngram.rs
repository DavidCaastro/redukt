//! Token-level N-gram model for online prediction.
//!
//! Maintains hash tables for token N-grams (orders 1-4).
//! Produces logit biases that are added to the neural model's logits
//! before softmax (log-space mixing, softmax-invariant).
//!
//! Reference: Nacrith (Tacconelli, 2026) — token-level N-gram ensemble.
//! Reference: StateSMix — logit-bias mechanism for N-gram contribution.

use std::collections::HashMap;

/// Maximum entries per N-gram order table.
/// At 65K vocab, each entry is ~(8 key + ~64 counts + 4 total) ≈ 100-500 bytes.
/// 500K entries × ~500 bytes ≈ 250 MB worst case per order (4 orders = 1 GB cap).
/// In practice much smaller since most contexts have few unique continuations.
const MAX_NGRAM_ENTRIES: usize = 500_000;

/// Token-level N-gram predictor (orders 1 through max_order).
/// Uses hash tables with count-based probability estimation.
pub struct TokenNgram {
    max_order: usize,
    vocab_size: usize,
    scale: f32, // multiplier on logit bias weights
    // For each order, a map from context hash → count distribution
    // Key: hash of last `order` tokens. Value: (token → count) map + total count.
    tables: Vec<HashMap<u64, NgramEntry>>,
    // Ring buffer of recent tokens for context lookup
    history: Vec<u32>,
    history_len: usize,
    frozen_orders: Vec<bool>, // per-order freeze flag
}

struct NgramEntry {
    counts: HashMap<u32, u32>,
    total: u32,
}

impl TokenNgram {
    pub fn new(max_order: usize, vocab_size: usize, scale: f32) -> Self {
        let tables = (0..max_order).map(|_| HashMap::new()).collect();
        let frozen_orders = vec![false; max_order];
        Self {
            max_order,
            vocab_size,
            scale,
            tables,
            history: Vec::with_capacity(max_order),
            history_len: 0,
            frozen_orders,
        }
    }

    /// Observe a token: update all N-gram counts.
    /// Tables that exceed MAX_NGRAM_ENTRIES freeze (still predict, stop learning).
    pub fn observe(&mut self, token: u32) {
        for order in 1..=self.max_order.min(self.history_len) {
            if self.frozen_orders[order - 1] {
                continue;
            }
            let ctx_hash = self.context_hash(order);
            let table = &mut self.tables[order - 1];
            // Only insert new context if under cap, always update existing
            if !table.contains_key(&ctx_hash) && table.len() >= MAX_NGRAM_ENTRIES {
                self.frozen_orders[order - 1] = true;
                eprintln!("[ngram] order {} frozen at {} entries — predictions continue",
                    order, MAX_NGRAM_ENTRIES);
                continue;
            }
            let entry = table
                .entry(ctx_hash)
                .or_insert_with(|| NgramEntry {
                    counts: HashMap::new(),
                    total: 0,
                });
            *entry.counts.entry(token).or_insert(0) += 1;
            entry.total = entry.total.saturating_add(1);
        }

        // Update history ring buffer
        if self.history.len() < self.max_order {
            self.history.push(token);
        } else {
            let idx = self.history_len % self.max_order;
            self.history[idx] = token;
        }
        self.history_len += 1;
    }

    /// Produce logit biases for next-token prediction.
    /// `logits` are the RWKV logits (modified in-place).
    /// `neural_entropy` if Some, enables StateSMix-style entropy-adaptive scaling:
    ///   effective_scale = scale * clip((1-β) + β * H/H₀, 0.2, 2.5)
    ///   where H = neural model entropy, H₀ = 5.5 nats, β = 0.6
    /// If None, uses static `self.scale`.
    pub fn predict(&self, logits: &mut [f32], neural_entropy: Option<f32>) {
        assert_eq!(logits.len(), self.vocab_size);

        let effective_scale = match neural_entropy {
            Some(h) => {
                // StateSMix formula: s = clip((1-β) + β * H/H₀, s_min, s_max)
                let beta = 0.6f32;
                let h0 = 5.5f32; // reference entropy in nats
                let s = (1.0 - beta) + beta * (h / h0);
                self.scale * s.clamp(0.2, 2.5)
            }
            None => self.scale,
        };

        // Interpolation weights per order (exponentially increasing)
        let weights: [f32; 4] = [0.05, 0.15, 0.30, 0.50];

        for order in 1..=self.max_order.min(self.history_len) {
            let ctx_hash = self.context_hash(order);
            if let Some(entry) = self.tables[order - 1].get(&ctx_hash) {
                if entry.total == 0 { continue; }

                let w = weights[(order - 1).min(3)];

                // Add log-probability bias: log(count / total) weighted by w
                // Laplace smoothing: (count + alpha) / (total + alpha * V)
                let alpha = 0.01f32;
                let denom = entry.total as f32 + alpha * self.vocab_size as f32;

                for (&tok, &count) in &entry.counts {
                    let prob = (count as f32 + alpha) / denom;
                    let base_prob = alpha / denom;
                    logits[tok as usize] += w * effective_scale
                        * crate::domain::tensor::portable_lnf(prob / base_prob);
                }
            }
        }
    }

    /// `compute_bias_into` without the full zero fill (R-118): the entries listed in `touched` (written
    /// by the previous call) are cleared, the new ones are written and listed. Same values, entry by
    /// entry, as the dense variant; an index may be listed more than once.
    pub fn compute_bias_sparse(&self, buf: &mut [f32], touched: &mut Vec<u32>, neural_entropy: Option<f32>) {
        debug_assert_eq!(buf.len(), self.vocab_size);
        for &i in touched.iter() {
            buf[i as usize] = 0.0;
        }
        touched.clear();
        for order in 1..=self.max_order.min(self.history_len) {
            let ctx_hash = self.context_hash(order);
            if let Some(entry) = self.tables[order - 1].get(&ctx_hash) {
                touched.extend(entry.counts.keys().copied());
            }
        }
        self.predict(buf, neural_entropy);
    }

    /// Compute the N-gram logit bias as a standalone vector (for adaptive mixer).
    /// Returns Vec<f32> of size vocab_size with bias values.
    /// Zero-alloc variant: write bias into caller-provided buffer (must be vocab_size).
    /// Buffer is zeroed before prediction.
    #[cfg(test)] // the dense reference; the product uses `compute_bias_sparse` (R-118)
    pub fn compute_bias_into(&self, buf: &mut [f32], neural_entropy: Option<f32>) {
        debug_assert_eq!(buf.len(), self.vocab_size);
        for v in buf.iter_mut() { *v = 0.0; }
        self.predict(buf, neural_entropy);
    }

    fn context_hash(&self, order: usize) -> u64 {
        let mut hash = 0xcbf29ce484222325u64; // FNV-1a offset basis
        for i in 0..order {
            let idx = if self.history_len <= self.max_order {
                self.history_len - order + i
            } else {
                (self.history_len - order + i) % self.max_order
            };
            let tok = self.history[idx] as u64;
            hash ^= tok;
            hash = hash.wrapping_mul(0x100000001b3); // FNV-1a prime
        }
        // Bit-plane features: MSB and upper nibble of most recent token's low byte.
        // Separates contexts that share token sequences but differ in bit structure
        // (sign bits in floats, case in ASCII, type markers in structured formats).
        let last_idx = if self.history_len <= self.max_order {
            self.history_len - 1
        } else {
            (self.history_len - 1) % self.max_order
        };
        let low_byte = self.history[last_idx] & 0xFF;
        hash ^= ((low_byte >> 7) as u64) << 32; // MSB
        hash ^= ((low_byte >> 4) as u64) << 40; // upper nibble
        hash = hash.wrapping_mul(0x100000001b3);
        hash
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ngram_basic() {
        let mut ng = TokenNgram::new(2, 10, 1.0);
        // Feed sequence: 1, 2, 3, 1, 2
        for &tok in &[1u32, 2, 3, 1, 2] {
            ng.observe(tok);
        }
        // After seeing [1, 2] twice, predicting next after [1, 2] should favor 3
        let mut logits = vec![0.0f32; 10];
        ng.predict(&mut logits, None);
        // Token 3 should have a positive bias (seen after context [1,2] once)
        // This is a basic sanity check
        assert!(ng.history_len == 5);
    }
}
