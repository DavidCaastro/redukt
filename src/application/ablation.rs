//! `cm-ablate` (R-117): what each context-mixing component buys on top of the backbone.
//!
//! One backbone pass over the input; every variant keeps its own `CmEnsemble` and scores the
//! same logits. Variants: the product pipeline (`full`), the backbone alone, leave-one-out for
//! each CM component, and `full` fed with the top-K backbone logits plus a flat tail that
//! carries the true residual mass (what a host would see if the device sent K entries and one
//! escape mass instead of the whole vocabulary).
//!
//! The figures are ideal code lengths (cross-entropy of the f32 softmax), not archive sizes:
//! the range coder and the header are the same for every variant, so differences carry over.
//! Evaluation only — nothing here writes an archive.
//!
//! R-124: the `full` variant also codes its token stream for real, with the product CDF
//! (`cdf_from_logits`), through the 32-bit range coder of the format and through the 64-bit
//! `WideRangeEncoder`. The `coder-*` rows give the stream sizes (no header, no CRC) and the
//! code length the quantized CDF allows; the wide stream is decoded back and checked.

use std::sync::Mutex;

use crate::application::codec::cdf_from_logits;
use crate::application::model_loader;
use crate::domain::backbone::{Backbone, WeightProfile};
use crate::domain::cm_ensemble::CmEnsemble;
use crate::domain::coder::{Cdf, RangeEncoder, WideRangeDecoder, WideRangeEncoder};
use crate::domain::error::{next_arg, parse_arg, AzError, AzResult};
use crate::domain::fmath::{exp_f64, log_f64};
use crate::domain::par_pool;
use crate::domain::tensor::softmax_into;

/// Components that leave-one-out can drop, in `Variant::drop` order.
const COMPONENTS: [&str; 6] = ["ngram", "bias", "match", "run", "word", "segment"];
/// Top-K sizes scored with the full CM.
const TOP_KS: [usize; 4] = [64, 256, 1024, 4096];

/// Real coding of one token stream with both range coders (R-124).
struct CoderProbe {
    legacy: RangeEncoder,
    wide: WideRangeEncoder,
    /// (cdf_low, cdf_high, total) of every coded token, to decode the wide stream back.
    intervals: Vec<(u32, u32, u32)>,
    /// Code length the quantized CDF allows: sum of -log2((high - low) / total).
    cdf_bits: f64,
}

impl CoderProbe {
    fn new() -> CoderProbe {
        CoderProbe { legacy: RangeEncoder::new(), wide: WideRangeEncoder::new(), intervals: Vec::new(), cdf_bits: 0.0 }
    }

    fn code(&mut self, cdf: &Cdf, tok: usize) {
        let (lo, hi) = cdf.range(tok);
        self.legacy.encode(lo, hi, cdf.total);
        self.wide.encode(lo, hi, cdf.total);
        self.intervals.push((lo, hi, cdf.total));
        let share = (hi - lo) as f64 / cdf.total as f64;
        self.cdf_bits += -share.log2(); // libm-ok: printed code length, never coded
    }

    /// (CDF bits, legacy stream bytes, wide stream bytes); fails if the wide stream does not
    /// decode back to the coded intervals.
    fn finish(self) -> AzResult<(f64, usize, usize)> {
        let legacy_bytes = self.legacy.finish().len();
        let wide = self.wide.finish();
        let mut dec = WideRangeDecoder::new(&wide);
        for (i, &(lo, hi, total)) in self.intervals.iter().enumerate() {
            let target = dec.target(total);
            if target < lo || target >= hi {
                return Err(AzError::Decode {
                    token_idx: i,
                    detail: format!("wide coder roundtrip: target {} outside [{}, {})", target, lo, hi),
                });
            }
            dec.advance(lo, hi, total);
        }
        Ok((self.cdf_bits, legacy_bytes, wide.len()))
    }
}

struct Variant {
    name: String,
    /// No CM at all: plain softmax of the backbone logits.
    backbone_only: bool,
    drop: [bool; 6],
    /// 0 = whole vocabulary; otherwise keep the K largest logits and flatten the tail.
    top_k: usize,
    cm: CmEnsemble,
    source: Vec<f32>,
    mixed: Vec<f32>,
    probs: Vec<f32>,
    sorted: Vec<f32>,
    ce_bits: f64,
    /// Only on `full`: the stream coded for real.
    coder: Option<CoderProbe>,
}

impl Variant {
    fn new(name: &str, v: usize, hp: (f32, f32, f32)) -> Variant {
        Variant {
            name: name.to_string(),
            backbone_only: false,
            drop: [false; 6],
            top_k: 0,
            cm: CmEnsemble::new(v, hp.0, hp.1, hp.2, true),
            source: vec![0.0; v],
            mixed: vec![0.0; v],
            probs: vec![0.0; v],
            sorted: vec![0.0; v],
            ce_bits: 0.0,
            coder: None,
        }
    }

    /// Score `tok` against `logits` (the forward of the previous token), then learn from it.
    fn step(&mut self, logits: &[f32], tok: usize) {
        if self.top_k > 0 {
            flatten_tail(logits, self.top_k, &mut self.sorted, &mut self.source);
        } else {
            self.source.copy_from_slice(logits);
        }
        if self.backbone_only {
            softmax_into(&self.source, &mut self.probs);
            self.ce_bits += -(self.probs[tok].max(1e-30) as f64).log2();
            return;
        }
        let cm = &mut self.cm;
        cm.compute_biases(None);
        let buffers = [&mut cm.ng_buf, &mut cm.match_buf, &mut cm.run_buf, &mut cm.word_buf, &mut cm.seg_buf];
        for (buf, &slot) in buffers.into_iter().zip([0usize, 2, 3, 4, 5].iter()) {
            if self.drop[slot] {
                buf.fill(0.0);
            }
        }
        // A dropped bias head is never updated, so its vector stays at zero.
        cm.mixer.combine_with_match(
            &mut self.mixed, &self.source, &cm.ng_buf, cm.bias.bias_vector(), &cm.match_buf, &cm.run_buf,
            &cm.word_buf,
        );
        for (m, s) in self.mixed.iter_mut().zip(cm.seg_buf.iter()) {
            *m += s;
        }
        if let Some(probe) = self.coder.as_mut() {
            probe.code(&cdf_from_logits(&self.mixed), tok);
        }
        softmax_into(&self.mixed, &mut self.probs);
        self.ce_bits += -(self.probs[tok].max(1e-30) as f64).log2();
        cm.mixer.update_with_match(
            &self.probs, &cm.ng_buf, cm.bias.bias_vector(), &cm.match_buf, &cm.run_buf, &cm.word_buf, tok,
        );
        if !self.drop[1] {
            cm.bias.update(&self.probs, tok);
        }
    }
}

/// Keep the `k` largest logits; every other entry gets one shared value chosen so that the
/// tail keeps its true total probability mass.
fn flatten_tail(logits: &[f32], k: usize, sorted: &mut [f32], out: &mut [f32]) {
    out.copy_from_slice(logits);
    if k >= logits.len() {
        return;
    }
    sorted.copy_from_slice(logits);
    sorted.select_nth_unstable_by(k - 1, |a, b| b.total_cmp(a));
    let threshold = sorted[k - 1];
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let (mut tail_mass, mut tail_n) = (0.0f64, 0usize);
    for &l in logits.iter().filter(|&&l| l < threshold) {
        tail_mass += exp_f64(l as f64 - max);
        tail_n += 1;
    }
    if tail_n == 0 || tail_mass <= 0.0 {
        return;
    }
    let flat = (max + log_f64(tail_mass / tail_n as f64)) as f32;
    for o in out.iter_mut().filter(|o| **o < threshold) {
        *o = flat;
    }
}

fn build_variants(v: usize, hp: (f32, f32, f32)) -> Vec<Variant> {
    let mut full = Variant::new("full", v, hp);
    full.coder = Some(CoderProbe::new());
    let mut all = vec![full];
    let mut alone = Variant::new("backbone-only", v, hp);
    alone.backbone_only = true;
    all.push(alone);
    for (i, name) in COMPONENTS.iter().enumerate() {
        let mut var = Variant::new(&format!("no-{}", name), v, hp);
        var.drop[i] = true;
        all.push(var);
    }
    for &k in TOP_KS.iter() {
        let mut var = Variant::new(&format!("full-top{}", k), v, hp);
        var.top_k = k;
        all.push(var);
    }
    let mut alone_k = Variant::new("backbone-only-top256", v, hp);
    alone_k.backbone_only = true;
    alone_k.top_k = 256;
    all.push(alone_k);
    all
}

/// `redukt cm-ablate --input FILE [--bytes N] [--weights DIR] [--quant f32|q8] [--reset-every N]`
pub fn cmd_cm_ablate(args: &[String]) -> AzResult<()> {
    let mut input_path = String::new();
    let mut weights_dir = "weights/mamba-130m".to_string();
    let mut max_bytes: usize = 0;
    let mut quant = String::new();
    let mut reset_every: u64 = 4096;
    let hp = (0.5f32, 0.30f32, 0.01f32); // ngram scale, bias lr, mixer eta: the compress defaults

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--input" => input_path = next_arg(args, &mut i, "--input")?.to_string(),
            "--weights" => weights_dir = next_arg(args, &mut i, "--weights")?.to_string(),
            "--bytes" => max_bytes = parse_arg(next_arg(args, &mut i, "--bytes")?, "--bytes")?,
            "--quant" => quant = next_arg(args, &mut i, "--quant")?.to_string(),
            "--reset-every" => {
                reset_every = parse_arg(next_arg(args, &mut i, "--reset-every")?, "--reset-every")?
            }
            other => return Err(AzError::Format(format!("cm-ablate: unknown argument '{}'", other))),
        }
        i += 1;
    }
    let profile = WeightProfile::from_cli(&quant)
        .map_err(|e| AzError::Parse { context: "--quant".into(), value: e })?
        .unwrap_or(model_loader::AUTO_MAMBA_PROFILE);

    let raw = crate::domain::error::read_file(&input_path)?;
    let total = if max_bytes > 0 { max_bytes.min(raw.len()) } else { raw.len() };
    let (model, tokenizer) = model_loader::load_mamba_model_and_tokenizer(&weights_dir, profile);
    let v = model.vocab_size();
    let tokens = tokenizer.encode(&raw[..total]);
    eprintln!("[cm-ablate] {} ({} bytes, {} tokens), reset every {}", input_path, total, tokens.len(), reset_every);

    let mut variants = build_variants(v, hp);
    let mut state = model.create_state();
    state.set_reset_every(reset_every);
    let mut scratch = model.create_scratch();
    let mut logits = vec![0.0f32; v];
    let first_ce_bits = -(1.0f64 / v as f64).log2(); // uniform first symbol, as in compress
    let t0 = std::time::Instant::now();

    for (t, &tok) in tokens.iter().enumerate() {
        let tok = tok as usize;
        if t > 0 {
            let parts: Vec<Mutex<&mut Variant>> = variants.iter_mut().map(Mutex::new).collect();
            let shared = &logits;
            par_pool::global().run(parts.len(), &|j| {
                let mut g = parts[j].lock().unwrap_or_else(|p| p.into_inner());
                g.step(shared, tok);
            });
        } else if let Some(probe) = variants[0].coder.as_mut() {
            probe.code(&Cdf::uniform(v), tok); // first token: uniform, as in compress
        }
        for var in variants.iter_mut().filter(|var| !var.backbone_only) {
            var.cm.observe(tok as u32);
        }
        model.forward_into(tok, &mut state, &mut scratch, &mut logits);
        if t % 500 == 0 {
            eprint!("\r[cm-ablate] {} / {} tokens, {:.1} tok/s   ", t, tokens.len(),
                t as f64 / t0.elapsed().as_secs_f64().max(1e-9));
        }
    }
    eprintln!();

    let base = variants[0].ce_bits + first_ce_bits;
    println!("file,bytes,tokens,variant,bits,bpb,delta_pct_vs_full");
    for var in &variants {
        let bits = var.ce_bits + first_ce_bits;
        println!("{},{},{},{},{:.1},{:.4},{:+.2}", input_path, total, tokens.len(), var.name, bits,
            bits / total as f64, 100.0 * (bits - base) / base);
    }
    if let Some(probe) = variants[0].coder.take() {
        let (cdf_bits, legacy_bytes, wide_bytes) = probe.finish()?;
        let rows = [
            ("coder-cdf-ideal", cdf_bits),
            ("coder-legacy-u32-stream", legacy_bytes as f64 * 8.0),
            ("coder-wide-u64-stream", wide_bytes as f64 * 8.0),
        ];
        for (name, bits) in rows {
            println!("{},{},{},{},{:.1},{:.4},{:+.2}", input_path, total, tokens.len(), name, bits,
                bits / total as f64, 100.0 * (bits - base) / base);
        }
        eprintln!("[cm-ablate] coder streams: 32-bit {} B, 64-bit {} B (decoded back OK)", legacy_bytes, wide_bytes);
    }
    Ok(())
}
