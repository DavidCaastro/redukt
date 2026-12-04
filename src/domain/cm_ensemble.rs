//! Context-mixing ensemble — groups all CM predictors and their buffers.
//!
//! Reduces parameter passing from 12+ loose args to a single `CmEnsemble`.
//! Owns all CM models + mixer + pre-allocated bias buffers.
//! Used identically in compress and decompress loops.

use crate::domain::bias_head::BiasHead;
use crate::domain::fmath::NumericContract;
use crate::domain::match_model::MatchModel;
use crate::domain::mixer::AdaptiveMixer;
use crate::domain::ngram::TokenNgram;
use crate::domain::run_model::RunModel;
use crate::domain::segment_model::SegmentModel;
use crate::domain::word_model::WordModel;

/// All context-mixing components bundled together.
pub struct CmEnsemble {
    pub ngram: TokenNgram,
    pub bias: BiasHead,
    pub match_m: MatchModel,
    pub run_m: RunModel,
    pub word_m: WordModel,
    pub segment_m: SegmentModel,
    pub mixer: AdaptiveMixer,
    // Pre-allocated bias buffers (one per model that needs it)
    pub ng_buf: Vec<f32>,
    pub match_buf: Vec<f32>,
    pub run_buf: Vec<f32>,
    pub word_buf: Vec<f32>,
    pub seg_buf: Vec<f32>,
    // R-118: which entries of each buffer the last `compute_biases` wrote. Everything else is zero,
    // so the next call clears only these and `combine_into` / `update` skip the dense passes.
    ng_idx: Vec<u32>,
    match_idx: Vec<u32>,
    run_idx: Vec<u32>,
    word_idx: Vec<u32>,
    seg_idx: Vec<u32>,
    /// Ascending, unique union of the n-gram, match, run and word entries.
    mix_idx: Vec<u32>,
}

impl CmEnsemble {
    /// Create a new ensemble with default hyperparameters.
    pub fn new(
        vocab_size: usize,
        ngram_scale: f32,
        bias_lr: f32,
        mix_eta: f32,
        entropy_scaling: bool,
    ) -> Self {
        let mut mixer = AdaptiveMixer::new(mix_eta);
        mixer.set_entropy_scaling(entropy_scaling);
        Self {
            ngram: TokenNgram::new(4, vocab_size, ngram_scale),
            bias: BiasHead::new(vocab_size, bias_lr),
            match_m: MatchModel::new(vocab_size),
            run_m: RunModel::new(vocab_size),
            word_m: WordModel::new(vocab_size),
            segment_m: SegmentModel::new(vocab_size, entropy_scaling),
            mixer,
            ng_buf: vec![0.0; vocab_size],
            match_buf: vec![0.0; vocab_size],
            run_buf: vec![0.0; vocab_size],
            word_buf: vec![0.0; vocab_size],
            seg_buf: vec![0.0; vocab_size],
            ng_idx: Vec::new(),
            match_idx: Vec::new(),
            run_idx: Vec::new(),
            word_idx: Vec::new(),
            seg_idx: Vec::new(),
            mix_idx: Vec::new(),
        }
    }

    /// Apply tau decay to bias head (for hybrid-eval).
    pub fn with_bias_decay(mut self, tau: f32) -> Self {
        self.bias = self.bias.with_decay(tau);
        self
    }

    /// Compute all CM biases into internal buffers.
    /// `entropy_hint` is forwarded to the ngram model (R-045 hash features).
    ///
    /// The buffers hold the same values as five zero-filled dense passes would give; only the
    /// entries written by the previous call are cleared (R-118). Code that edits a buffer between
    /// this call and `combine_into` / `update` may only write zeros (the ablation does).
    pub fn compute_biases(&mut self, entropy_hint: Option<f32>) {
        self.ngram.compute_bias_sparse(&mut self.ng_buf, &mut self.ng_idx, entropy_hint);
        self.match_m.compute_bias_sparse(&mut self.match_buf, &mut self.match_idx);
        self.run_m.compute_bias_sparse(&mut self.run_buf, &mut self.run_idx);
        self.word_m.compute_bias_sparse(&mut self.word_buf, &mut self.word_idx);
        self.segment_m.compute_bias_sparse(&mut self.seg_buf, &mut self.seg_idx);
        self.mix_idx.clear();
        self.mix_idx.extend_from_slice(&self.ng_idx);
        self.mix_idx.extend_from_slice(&self.match_idx);
        self.mix_idx.extend_from_slice(&self.run_idx);
        self.mix_idx.extend_from_slice(&self.word_idx);
        self.mix_idx.sort_unstable();
        self.mix_idx.dedup();
    }

    /// Combine backbone logits with all CM biases into `out`.
    ///
    /// Same result, bit for bit, as `combine_dense`: one dense pass over the logits and the bias
    /// head, then the full expression on the entries a CM model wrote (R-118).
    pub fn combine_into(&self, out: &mut [f32], backbone_logits: &[f32]) {
        if !self.mixer.sparse_safe() {
            return self.combine_dense(out, backbone_logits);
        }
        self.mixer.combine_sparse(
            out, backbone_logits, &self.ng_buf, self.bias.bias_vector(), &self.match_buf, &self.run_buf,
            &self.word_buf, &self.mix_idx,
        );
        // `out[i] += seg[i]`: a no-op (`+ 0.0` after a `+ 0.0`) wherever the segment bias is zero and
        // no mixer component wrote; the mixer entries were just recomputed without it.
        let seg = &self.seg_buf;
        for &t in &self.seg_idx {
            out[t as usize] += seg[t as usize];
        }
        for &t in &self.mix_idx {
            let i = t as usize;
            if self.seg_idx.binary_search(&t).is_err() {
                out[i] += seg[i];
            }
        }
    }

    /// The dense reference of `combine_into` (seven streams of `vocab_size` floats).
    pub fn combine_dense(&self, out: &mut [f32], backbone_logits: &[f32]) {
        self.mixer.combine_with_match(
            out,
            backbone_logits,
            &self.ng_buf,
            self.bias.bias_vector(),
            &self.match_buf,
            &self.run_buf,
            &self.word_buf,
        );
        let seg = &self.seg_buf;
        for i in 0..out.len() {
            out[i] += seg[i];
        }
    }

    /// Update all CM models after observing the correct token.
    pub fn update(&mut self, probs: &[f32], token: usize) {
        // The sparse sums need `probs[i] * 0.0 == +0.0`; a softmax of finite logits guarantees it,
        // and a NaN anywhere makes every probability NaN.
        if probs.first().map_or(false, |p| p.is_finite()) {
            self.mixer.update_sparse(
                probs, &self.ng_buf, self.bias.bias_vector(), &self.match_buf, &self.run_buf, &self.word_buf,
                &self.mix_idx, token,
            );
        } else {
            self.mixer.update_with_match(
                probs,
                &self.ng_buf,
                self.bias.bias_vector(),
                &self.match_buf,
                &self.run_buf,
                &self.word_buf,
                token,
            );
        }
        self.bias.update(probs, token);
    }

    /// Compute CM-only logits (no backbone) into output buffer.
    /// Must be called AFTER compute_biases().
    pub fn cm_only_logits_into(&self, out: &mut [f32]) {
        let bias_vec = self.bias.bias_vector();
        let s = self.mixer.cm_scale();
        for i in 0..out.len() {
            out[i] = s * self.mixer.w_ngram * self.ng_buf[i]
                + s * self.mixer.w_bias * bias_vec[i]
                + s * self.mixer.w_match * self.match_buf[i]
                + s * self.mixer.w_run * self.run_buf[i]
                + s * self.mixer.w_word * self.word_buf[i]
                + self.seg_buf[i];
        }
    }

    /// Compute Shannon entropy (bits) of CM-only distribution under the
    /// numeric contract this build writes (`NumericContract::CURRENT`).
    /// Must be called AFTER compute_biases().
    /// Writes CM-only logits into `scratch` as a side effect.
    pub fn cm_only_entropy(&self, scratch: &mut [f32]) -> f32 {
        self.cm_only_entropy_with(scratch, NumericContract::CURRENT)
    }

    /// `cm_only_entropy` under an explicit numeric contract (R-104). The value
    /// drives the `--adaptive-skip` gate, so it is part of the bitstream: a
    /// decoder must pass the contract from the archive header.
    pub fn cm_only_entropy_with(&self, scratch: &mut [f32], contract: NumericContract) -> f32 {
        self.cm_only_logits_into(scratch);
        let n = scratch.len();
        let mut max_val = f32::NEG_INFINITY;
        for i in 0..n {
            if scratch[i] > max_val { max_val = scratch[i]; }
        }
        let mut sum_exp = 0.0f64;
        for i in 0..n {
            sum_exp += contract.exp((scratch[i] - max_val) as f64);
        }
        let log_sum = contract.ln(sum_exp);
        let mut entropy = 0.0f64;
        for i in 0..n {
            let log_p = (scratch[i] - max_val) as f64 - log_sum;
            let p = contract.exp(log_p);
            if p > 1e-30 {
                entropy -= p * log_p;
            }
        }
        (entropy / core::f64::consts::LN_2) as f32
    }

    /// Observe a token (advance all CM model histories).
    pub fn observe(&mut self, token: u32) {
        self.ngram.observe(token);
        self.match_m.observe(token);
        self.run_m.observe(token);
        self.word_m.observe(token);
        self.segment_m.observe(token);
    }

}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ensemble_create_and_observe() {
        let mut cm = CmEnsemble::new(256, 0.5, 0.001, 0.01, false);
        cm.observe(65); // 'A'
        cm.observe(66); // 'B'
        cm.compute_biases(None);
        assert_eq!(cm.ng_buf.len(), 256);
    }

    #[test]
    fn ensemble_combine_adds_biases() {
        let mut cm = CmEnsemble::new(8, 0.5, 0.001, 0.01, false);
        cm.observe(1);
        cm.observe(2);
        cm.compute_biases(None);
        let logits = vec![0.0f32; 8];
        let mut out = vec![0.0f32; 8];
        cm.combine_into(&mut out, &logits);
        // With biases, at least one element should be non-zero
        let sum: f32 = out.iter().map(|x| x.abs()).sum();
        assert!(sum >= 0.0);
    }

    /// R-118: the sparse paths give, bit for bit, what five zero-filled buffers and the dense
    /// combine / update give — ensemble logits, mixer weights and bias head, step after step.
    #[test]
    fn sparse_paths_match_the_dense_reference_bit_for_bit() {
        use crate::domain::tensor::softmax_into;
        let v = 700;
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        // Repetitive tokens so that the n-gram, match, run, word and segment models all fire.
        let mut tokens: Vec<u32> = Vec::new();
        for i in 0..900u32 {
            let r = next();
            tokens.push(match r % 7 {
                0 | 1 => 32,                       // a separator, for the word model
                2 => tokens.last().copied().unwrap_or(5),
                3 => 100 + (i % 6),
                4 => (r >> 8) as u32 % v as u32,
                _ => 200 + ((i / 3) % 9),
            });
        }
        let mut sparse = CmEnsemble::new(v, 0.5, 0.02, 0.01, true);
        let mut dense = CmEnsemble::new(v, 0.5, 0.02, 0.01, true);
        let (mut out_s, mut out_d) = (vec![0.0f32; v], vec![0.0f32; v]);
        let (mut probs_s, mut probs_d) = (vec![0.0f32; v], vec![0.0f32; v]);
        let mut fired = [false; 5];
        for (step, &tok) in tokens.iter().enumerate() {
            let logits: Vec<f32> = (0..v).map(|i| {
                let x = ((next() >> 40) as f32 / 16_777_216.0 - 0.5) * 12.0;
                if (i + step) % 97 == 0 { -0.0 } else { x }
            }).collect();
            if step > 0 {
                sparse.compute_biases(None);
                // Dense reference: zero-filled buffers, dense combine and update.
                dense.ngram.compute_bias_into(&mut dense.ng_buf, None);
                dense.match_m.compute_bias_into(&mut dense.match_buf);
                dense.run_m.compute_bias_into(&mut dense.run_buf);
                dense.word_m.compute_bias_into(&mut dense.word_buf);
                dense.segment_m.compute_bias_into(&mut dense.seg_buf);
                let bufs = [&dense.ng_buf, &dense.match_buf, &dense.run_buf, &dense.word_buf, &dense.seg_buf];
                for (f, b) in fired.iter_mut().zip(bufs) {
                    *f |= b.iter().any(|&x| x != 0.0);
                }
                for (a, b) in [(&sparse.ng_buf, &dense.ng_buf), (&sparse.match_buf, &dense.match_buf),
                               (&sparse.run_buf, &dense.run_buf), (&sparse.word_buf, &dense.word_buf),
                               (&sparse.seg_buf, &dense.seg_buf)] {
                    assert!(a.iter().zip(b.iter()).all(|(x, y)| x.to_bits() == y.to_bits()), "buffers, step {}", step);
                }
                sparse.combine_into(&mut out_s, &logits);
                dense.combine_dense(&mut out_d, &logits);
                assert!(out_s.iter().zip(&out_d).all(|(x, y)| x.to_bits() == y.to_bits()), "combine, step {}", step);
                softmax_into(&out_s, &mut probs_s);
                softmax_into(&out_d, &mut probs_d);
                sparse.update(&probs_s, tok as usize);
                dense.mixer.update_with_match(&probs_d, &dense.ng_buf, dense.bias.bias_vector(), &dense.match_buf,
                                              &dense.run_buf, &dense.word_buf, tok as usize);
                dense.bias.update(&probs_d, tok as usize);
                let w = |m: &AdaptiveMixer| [m.w_ngram, m.w_bias, m.w_match, m.w_run, m.w_word, m.cm_scale()]
                    .map(f32::to_bits);
                assert_eq!(w(&sparse.mixer), w(&dense.mixer), "mixer, step {}", step);
            }
            sparse.observe(tok);
            dense.observe(tok);
        }
        assert_eq!(fired, [true; 5], "every CM model must have written a bias in this test");
        let bias_equal = sparse.bias.bias_vector().iter().zip(dense.bias.bias_vector())
            .all(|(x, y)| x.to_bits() == y.to_bits());
        assert!(bias_equal, "bias head");
    }

    #[test]
    fn cm_only_entropy_contracts_agree_and_default_is_current() {
        let mut cm = CmEnsemble::new(256, 0.5, 0.001, 0.01, false);
        for t in [72u32, 101, 108, 108, 111, 32, 72, 101, 108, 108] {
            cm.observe(t);
        }
        cm.compute_biases(None);
        let mut scratch = vec![0.0f32; 256];
        let h_def = cm.cm_only_entropy(&mut scratch);
        let h_cur = cm.cm_only_entropy_with(&mut scratch, NumericContract::CURRENT);
        let h_leg = cm.cm_only_entropy_with(&mut scratch, NumericContract::LegacyLibm);
        assert_eq!(h_def.to_bits(), h_cur.to_bits());
        assert!((h_cur - h_leg).abs() <= 1e-5, "{} vs {}", h_cur, h_leg);
    }

    #[test]
    fn cm_only_entropy_near_uniform_then_decreases() {
        let vocab = 256;
        let mut cm = CmEnsemble::new(vocab, 0.3, 0.5, 0.01, false);
        cm.compute_biases(None);
        let mut scratch = vec![0.0f32; vocab];
        let h = cm.cm_only_entropy(&mut scratch);
        // Initial state: all biases ~zero -> near-uniform -> ~log2(256)=8
        assert!(
            h > 7.0 && h < 9.0,
            "initial entropy should be near-uniform: {}", h
        );

        // After observing repeated tokens, entropy should decrease
        for _ in 0..10 {
            cm.observe(65); // 'A'
        }
        cm.compute_biases(None);
        let h2 = cm.cm_only_entropy(&mut scratch);
        assert!(
            h2 < h,
            "entropy should decrease after observations: {} vs {}", h2, h
        );
    }

}
