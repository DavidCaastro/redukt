//! Adaptive component mixer via online gradient descent.
//!
//! Learns optimal weights for ensemble components (N-gram, bias head,
//! match model, run-length model, word model) by tracking each
//! component's gradient contribution to cross-entropy.
//!
//! At each step:
//!   1. Ensemble: final[i] = rwkv[i] + s * Σ w_k * comp_k[i]
//!   2. After observing correct token, compute gradient of loss w.r.t. weights:
//!      dL/dw_k = sum(prob[i] * comp_k[i]) - comp_k[correct]
//!   3. SGD update: w_k -= eta * gradient
//!
//! R-043: entropy-adaptive CM scaling — `s` (cm_scale) modulates all CM
//! contributions based on the model's per-token cross-entropy.  When the
//! model is more uncertain than average (high CE), CM gets boosted; when
//! confident, CM is reduced.

/// Number of mixer components.
const N_COMPONENTS: usize = 5;

pub struct AdaptiveMixer {
    pub w_ngram: f32,
    pub w_bias: f32,
    pub w_match: f32,
    pub w_run: f32,
    pub w_word: f32,
    eta: f32,
    // R-043: entropy-adaptive CM scaling
    cm_scale: f32,
    ce_ema: f32,
    entropy_scaling: bool,
}

impl AdaptiveMixer {
    pub fn new(eta: f32) -> Self {
        Self {
            w_ngram: 1.0,
            w_bias: 1.0,
            w_match: 1.0,
            w_run: 1.0,
            w_word: 1.0,
            eta,
            cm_scale: 1.0,
            ce_ema: 3.0,
            entropy_scaling: false,
        }
    }

    /// Enable or disable entropy-adaptive CM scaling (R-043).
    pub fn set_entropy_scaling(&mut self, enabled: bool) {
        self.entropy_scaling = enabled;
    }

    /// Current CM scale factor (R-077: needed by entropy gate).
    pub fn cm_scale(&self) -> f32 { self.cm_scale }

    /// Zero-alloc combine: RWKV logits + all CM components.
    /// When entropy_scaling is enabled, CM contributions are scaled by cm_scale.
    pub fn combine_with_match(
        &self, out: &mut [f32], rwkv_logits: &[f32],
        ngram_bias: &[f32], bias_vec: &[f32], match_bias: &[f32],
        run_bias: &[f32], word_bias: &[f32],
    ) {
        debug_assert_eq!(out.len(), rwkv_logits.len());
        let s = self.cm_scale;
        for i in 0..rwkv_logits.len() {
            out[i] = rwkv_logits[i]
                + s * self.w_ngram * ngram_bias[i]
                + s * self.w_bias * bias_vec[i]
                + s * self.w_match * match_bias[i]
                + s * self.w_run * run_bias[i]
                + s * self.w_word * word_bias[i];
        }
    }

    /// True when the four sparse coefficients are positive and finite, so that a zero bias entry
    /// contributes exactly `+0.0` to `combine_with_match` (the premise of the sparse paths, R-118).
    pub fn sparse_safe(&self) -> bool {
        let s = self.cm_scale;
        [s * self.w_ngram, s * self.w_match, s * self.w_run, s * self.w_word]
            .iter().all(|c| c.is_finite() && *c > 0.0)
    }

    /// `combine_with_match` when the n-gram, match, run and word biases are zero outside `touched`
    /// (ascending, unique) — R-118. Bit-identical to the dense function: an untouched entry adds
    /// `+0.0` terms, which only turn a `-0.0` partial sum into `+0.0`, and `(x + 0.0) + 0.0` does that.
    /// Requires `sparse_safe()`.
    pub fn combine_sparse(
        &self, out: &mut [f32], rwkv_logits: &[f32],
        ngram_bias: &[f32], bias_vec: &[f32], match_bias: &[f32],
        run_bias: &[f32], word_bias: &[f32], touched: &[u32],
    ) {
        debug_assert_eq!(out.len(), rwkv_logits.len());
        let s = self.cm_scale;
        let cb = s * self.w_bias;
        for i in 0..rwkv_logits.len() {
            out[i] = ((rwkv_logits[i] + 0.0) + cb * bias_vec[i]) + 0.0;
        }
        for &t in touched {
            let i = t as usize;
            out[i] = rwkv_logits[i]
                + s * self.w_ngram * ngram_bias[i]
                + s * self.w_bias * bias_vec[i]
                + s * self.w_match * match_bias[i]
                + s * self.w_run * run_bias[i]
                + s * self.w_word * word_bias[i];
        }
    }

    /// `update_with_match` when the n-gram, match, run and word biases are zero outside `touched`
    /// (ascending, unique) — R-118. Every gradient is the same sequential sum: the skipped terms are
    /// `probs[i] * 0.0 = +0.0`, reproduced by one `+ 0.0` per gap. `probs` must be finite.
    pub fn update_sparse(
        &mut self, probs: &[f32], ngram_bias: &[f32], bias_vec: &[f32],
        match_bias: &[f32], run_bias: &[f32], word_bias: &[f32],
        touched: &[u32], correct_token: usize,
    ) {
        let mut g_ng = -ngram_bias[correct_token];
        let mut g_m = -match_bias[correct_token];
        let mut g_r = -run_bias[correct_token];
        let mut g_w = -word_bias[correct_token];
        let mut next = 0usize; // first index not yet accounted for
        for &t in touched {
            let i = t as usize;
            if i > next {
                g_ng += 0.0;
                g_m += 0.0;
                g_r += 0.0;
                g_w += 0.0;
            }
            g_ng += probs[i] * ngram_bias[i];
            g_m += probs[i] * match_bias[i];
            g_r += probs[i] * run_bias[i];
            g_w += probs[i] * word_bias[i];
            next = i + 1;
        }
        if next < probs.len() {
            g_ng += 0.0;
            g_m += 0.0;
            g_r += 0.0;
            g_w += 0.0;
        }
        let mut g_b = -bias_vec[correct_token];
        for i in 0..probs.len() {
            g_b += probs[i] * bias_vec[i];
        }
        self.apply_gradients([g_ng, g_b, g_m, g_r, g_w], probs, correct_token);
    }

    /// Update all weights via SGD, then update entropy tracking (R-043).
    pub fn update_with_match(
        &mut self, probs: &[f32], ngram_bias: &[f32], bias_vec: &[f32],
        match_bias: &[f32], run_bias: &[f32], word_bias: &[f32],
        correct_token: usize,
    ) {
        let mut grads = [0.0f32; N_COMPONENTS];
        grads[0] = -ngram_bias[correct_token];
        grads[1] = -bias_vec[correct_token];
        grads[2] = -match_bias[correct_token];
        grads[3] = -run_bias[correct_token];
        grads[4] = -word_bias[correct_token];
        for i in 0..probs.len() {
            grads[0] += probs[i] * ngram_bias[i];
            grads[1] += probs[i] * bias_vec[i];
            grads[2] += probs[i] * match_bias[i];
            grads[3] += probs[i] * run_bias[i];
            grads[4] += probs[i] * word_bias[i];
        }
        self.apply_gradients(grads, probs, correct_token);
    }

    /// SGD step on the five weights from their gradients, then the entropy tracking of R-043.
    fn apply_gradients(&mut self, grads: [f32; N_COMPONENTS], probs: &[f32], correct_token: usize) {
        self.w_ngram = (self.w_ngram - self.eta * grads[0]).clamp(0.01, 5.0);
        self.w_bias = (self.w_bias - self.eta * grads[1]).clamp(0.01, 5.0);
        self.w_match = (self.w_match - self.eta * grads[2]).clamp(0.01, 5.0);
        self.w_run = (self.w_run - self.eta * grads[3]).clamp(0.01, 5.0);
        self.w_word = (self.w_word - self.eta * grads[4]).clamp(0.01, 5.0);

        // R-043: update entropy-adaptive scaling for next step
        if self.entropy_scaling {
            let prob = probs[correct_token].max(1e-30);
            let ce = -crate::domain::tensor::portable_lnf(prob);
            self.ce_ema = 0.99 * self.ce_ema + 0.01 * ce;
            self.cm_scale = (ce / self.ce_ema.max(0.01)).clamp(1.0, 1.2);
        }
    }
}
