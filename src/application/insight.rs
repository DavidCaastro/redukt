//! Analytic by-products of the compression pass (Fase 23, R-132 to R-134).
//!
//! Four commands built on the lockstep engine and its taps (R-131):
//! - `pack`: split the input into independent segments, each a whole RDKT archive, inside an
//!   `RDKS` container with an index; optionally write what the pass computed anyway as plain
//!   sidecar files (per segment, per line, per token, segment embeddings, a logit digest).
//! - `unpack`: restore everything, a byte range or a segment range, or the token ids, decoding
//!   only the segments involved, in parallel.
//! - `synth`: run the decoder on a pseudo-random stream; the output is a sample of the model
//!   that depends only on the seed and the options.
//! - `similarity`: code length of an input alone against its code length after each reference.
//!
//! Nothing here changes the RDKT format: a segment is exactly what `compress` would write for
//! those bytes with preprocessing off (the lockstep identity contract), so it also decodes with
//! `decompress` once extracted.

use std::time::Instant;

use crate::application::codec::{
    extract_stream_and_crc_v, parse_backbone_flag, parse_header, parse_numeric_flag, resolve_compress_profile,
    resolve_reset_log2, validate_magic, HeaderInfo, DEFAULT_BIAS_LR, DEFAULT_MIX_ETA, DEFAULT_NGRAM_SCALE,
};
use crate::application::lockstep::{
    self, Admission, BatchOptions, EncodeMeta, GroupKey, RunStats, Sampling, StreamOptions, StreamResult, Tap,
    TapSpec,
};
use crate::application::model_loader;
use crate::domain::backbone::{Backbone, BackboneChoice, BackendTokenizer, WeightProfile};
use crate::domain::coder::CoderKind;
use crate::domain::crc32;
use crate::domain::error::{next_arg, parse_arg, read_file, write_file, AzError, AzResult};
use crate::domain::fmath::NumericContract;

/// Magic of the segmented container (version 1).
pub const RDKS_MAGIC: &[u8; 8] = b"RDKS\x01\x00\x00\x00";
const RDKS_HEADER: usize = 32;
const RDKS_ENTRY: usize = 24;
/// Default nominal segment size: close to the 4096-token reset of the Mamba family on text.
const DEFAULT_SEGMENT_BYTES: usize = 16 * 1024;
/// Without a reset the Mamba family degenerates beyond ~16K tokens (R-108).
const MAX_UNRESET_TOKENS: usize = 12_000;

fn fmt_err(msg: impl Into<String>) -> AzError {
    AzError::Format(msg.into())
}

// ---- Model options shared by the four commands ----

struct ModelArgs {
    weights: String,
    backbone: String,
    quant: String,
    numeric: String,
    reset_every: String,
    jobs: usize,
}

/// What every stream of a run shares: which model wrote it and how.
#[derive(Clone, Copy)]
struct StreamBase {
    backbone: BackboneChoice,
    profile: WeightProfile,
    reset_log2: u8,
    contract: NumericContract,
}

impl StreamBase {
    fn meta(&self, total_bytes: usize, crc: u32) -> EncodeMeta {
        EncodeMeta {
            total_bytes, crc, e8e9: false, shuffle: 0, delta: 0, backbone: self.backbone, profile: self.profile,
            bias_lr: DEFAULT_BIAS_LR, ngram_scale: DEFAULT_NGRAM_SCALE, mix_eta: DEFAULT_MIX_ETA,
            emb_surgery: String::new(), reset_log2: self.reset_log2,
        }
    }

    /// Header of a stream that is decoded as a sample (never written to disk).
    fn sample_header(&self, total_bytes: usize) -> HeaderInfo {
        HeaderInfo {
            version: 5, total_bytes, token_count: None, bias_lr: DEFAULT_BIAS_LR,
            ngram_scale: DEFAULT_NGRAM_SCALE, mix_eta: DEFAULT_MIX_ETA, emb_surgery: String::new(), e8e9: false,
            shuffle_stride: 0, delta_stride: 0, skip_threshold: 0, backbone: self.backbone, enhanced_cm: true,
            profile: self.profile, numeric_contract: self.contract, reset_log2: self.reset_log2,
            coder: CoderKind::CURRENT, header_size: 0,
        }
    }
}

impl ModelArgs {
    fn new() -> ModelArgs {
        ModelArgs {
            weights: "weights/rwkv7-0.1b".into(), backbone: String::new(), quant: String::new(),
            numeric: String::new(), reset_every: String::new(), jobs: lockstep::DEFAULT_SLOTS,
        }
    }

    /// Consume `args[*i]` if it is a model option. `Ok(false)` = not one of ours.
    fn take(&mut self, args: &[String], i: &mut usize) -> AzResult<bool> {
        let flag = args[*i].as_str();
        let slot = match flag {
            "--weights" => &mut self.weights,
            "--backbone" => &mut self.backbone,
            "--quant" => &mut self.quant,
            "--numeric" => &mut self.numeric,
            "--reset-every" => &mut self.reset_every,
            "--jobs" => {
                self.jobs = parse_arg(next_arg(args, i, "--jobs")?, "--jobs")?;
                return Ok(true);
            }
            _ => return Ok(false),
        };
        *slot = next_arg(args, i, flag)?.to_string();
        Ok(true)
    }

    fn batch_options(&self) -> BatchOptions {
        BatchOptions {
            slots: self.jobs, weights_dir: self.weights.clone(), quant: self.quant.clone(),
            emb_surgery: String::new(), max_bytes: 0, bias_lr: DEFAULT_BIAS_LR, ngram_scale: DEFAULT_NGRAM_SCALE,
            mix_eta: DEFAULT_MIX_ETA, e8e9_mode: "off".into(), shuffle_mode: "off".into(),
            delta_mode: "off".into(), backbone: self.backbone.clone(), reset_every: self.reset_every.clone(),
        }
    }

    /// Model for writing streams: backbone from `--backbone` (default Mamba), profile from `--quant`.
    fn load_for_writing(&self, default_reset: &str) -> AzResult<Loaded> {
        model_loader::set_process_contract(parse_numeric_flag(&self.numeric)?);
        let backbone = parse_backbone_flag(&self.backbone)?.unwrap_or(BackboneChoice::Mamba);
        let profile = resolve_compress_profile(&self.quant, backbone)?;
        let reset = if self.reset_every.is_empty() { default_reset } else { self.reset_every.as_str() };
        let reset_log2 = resolve_reset_log2(reset, backbone)?;
        self.load(GroupKey { backbone, profile, emb_surgery: String::new() }, reset_log2)
    }

    fn load(&self, key: GroupKey, reset_log2: u8) -> AzResult<Loaded> {
        let slots = self.jobs.clamp(1, lockstep::MAX_SLOTS);
        let (model, tokenizer) = lockstep::load_group_model(&key, &self.batch_options(), slots)?;
        let contract = match key.backbone {
            BackboneChoice::Rwkv => NumericContract::CURRENT,
            _ => model_loader::process_contract(),
        };
        let base = StreamBase { backbone: key.backbone, profile: key.profile, reset_log2, contract };
        Ok(Loaded { model, tokenizer, base, slots })
    }
}

struct Loaded {
    model: model_loader::DynModel,
    tokenizer: model_loader::DynTokenizer,
    base: StreamBase,
    slots: usize,
}

/// Run every admission through the lockstep engine; results come back in admission order.
/// Admission names are overwritten with the position, which is how results are matched.
fn run_all<M: Backbone, T: BackendTokenizer>(
    model: &M, tokenizer: &T, slots: usize, adms: Vec<Admission>,
) -> AzResult<(Vec<StreamResult>, RunStats)> {
    let n = adms.len();
    let mut slots_out: Vec<Option<StreamResult>> = (0..n).map(|_| None).collect();
    let stats = {
        let mut it = adms.into_iter();
        let mut source = || it.next().map(Ok);
        let mut on_result = |r: StreamResult| {
            if let Some(slot) = r.name.parse::<usize>().ok().and_then(|i| slots_out.get_mut(i)) {
                *slot = Some(r);
            }
        };
        lockstep::run_lockstep(model, tokenizer, slots.min(n).max(1), None, &mut source, &mut on_result)?
    };
    let mut out = Vec::with_capacity(n);
    for (i, r) in slots_out.into_iter().enumerate() {
        out.push(r.ok_or_else(|| fmt_err(format!("stream {} produced no result", i)))?);
    }
    Ok((out, stats))
}

fn tapped(adm: Admission, tap: TapSpec, sample: Option<Sampling>) -> Admission {
    Admission::With(Box::new(adm), StreamOptions { tap, sample })
}

// ---- Plain output files: NumPy arrays and JSON Lines / CSV tables ----

/// NumPy `.npy` version 1.0 header for a little-endian array of `descr` and `shape`.
fn npy_header(descr: &str, shape: &[usize]) -> Vec<u8> {
    let dims: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
    let tuple = if dims.len() == 1 { format!("({},)", dims[0]) } else { format!("({})", dims.join(", ")) };
    let mut dict = format!("{{'descr': '{}', 'fortran_order': False, 'shape': {}, }}", descr, tuple);
    // Magic (6) + version (2) + length (2) + dict + '\n' must be a multiple of 64 bytes.
    let pad = (64 - (10 + dict.len() + 1) % 64) % 64;
    dict.push_str(&" ".repeat(pad));
    dict.push('\n');
    let mut out = Vec::with_capacity(10 + dict.len());
    out.extend_from_slice(b"\x93NUMPY\x01\x00");
    out.extend_from_slice(&(dict.len() as u16).to_le_bytes());
    out.extend_from_slice(dict.as_bytes());
    out
}

fn npy_f32(shape: &[usize], data: &[f32]) -> Vec<u8> {
    let mut out = npy_header("<f4", shape);
    out.reserve(data.len() * 4);
    for x in data {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

/// Token ids as `uint16` when the vocabulary allows it, else `uint32`.
fn npy_tokens(tokens: &[u32], vocab: usize) -> Vec<u8> {
    let narrow = vocab <= 1 << 16;
    let mut out = npy_header(if narrow { "<u2" } else { "<u4" }, &[tokens.len()]);
    for &t in tokens {
        if narrow {
            out.extend_from_slice(&(t as u16).to_le_bytes());
        } else {
            out.extend_from_slice(&t.to_le_bytes());
        }
    }
    out
}

enum Cell {
    Int(u64),
    Float(f64),
    Bool(bool),
    Text(String),
}

impl Cell {
    fn render(&self, json: bool) -> String {
        match self {
            Cell::Int(v) => v.to_string(),
            Cell::Float(v) => format!("{:.4}", v),
            Cell::Bool(v) => v.to_string(),
            Cell::Text(s) if json => json_string(s),
            Cell::Text(s) => format!("\"{}\"", s.replace('"', "\"\"")),
        }
    }
}

fn json_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// A table written as JSON Lines (one object per row) or CSV (header + rows).
struct Table {
    columns: Vec<&'static str>,
    rows: Vec<Vec<Cell>>,
}

impl Table {
    fn render(&self, json: bool) -> String {
        let mut out = String::new();
        if !json {
            out.push_str(&self.columns.join(","));
            out.push('\n');
        }
        for row in &self.rows {
            let cells: Vec<String> = row.iter().zip(self.columns.iter())
                .map(|(c, name)| if json { format!("\"{}\":{}", name, c.render(true)) } else { c.render(false) })
                .collect();
            out.push_str(&if json { format!("{{{}}}", cells.join(",")) } else { cells.join(",") });
            out.push('\n');
        }
        out
    }
}

fn parse_format(s: &str) -> AzResult<bool> {
    match s {
        "jsonl" => Ok(true),
        "csv" => Ok(false),
        other => Err(AzError::Parse { context: "--format".into(), value: format!("{} (expected jsonl|csv)", other) }),
    }
}

// ---- RDKS container ----

/// One segment of a container: where its bytes sit in the original and where its archive sits in the file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SegEntry {
    raw_offset: u64,
    raw_len: u32,
    archive_len: u32,
    archive_offset: u64,
}

#[derive(Debug, PartialEq, Eq)]
struct Container {
    total_bytes: u64,
    segment_bytes: u32,
    split_lines: bool,
    entries: Vec<SegEntry>,
}

/// `RDKS`: 32-byte header, index of 24-byte entries, CRC-32 of header + index, then the archives.
fn build_container(segment_bytes: usize, split_lines: bool, segs: &[(usize, usize)], archives: &[Vec<u8>]) -> Vec<u8> {
    let total: u64 = segs.iter().map(|s| s.1 as u64).sum();
    let mut out = Vec::new();
    out.extend_from_slice(RDKS_MAGIC);
    out.extend_from_slice(&total.to_le_bytes());
    out.extend_from_slice(&(segs.len() as u32).to_le_bytes());
    out.extend_from_slice(&(segment_bytes as u32).to_le_bytes());
    out.push(split_lines as u8);
    out.extend_from_slice(&[0u8; 7]);
    let mut archive_offset = (RDKS_HEADER + segs.len() * RDKS_ENTRY + 4) as u64;
    for (seg, archive) in segs.iter().zip(archives.iter()) {
        out.extend_from_slice(&(seg.0 as u64).to_le_bytes());
        out.extend_from_slice(&(seg.1 as u32).to_le_bytes());
        out.extend_from_slice(&(archive.len() as u32).to_le_bytes());
        out.extend_from_slice(&archive_offset.to_le_bytes());
        archive_offset += archive.len() as u64;
    }
    let crc = crc32::crc32(&out);
    out.extend_from_slice(&crc.to_le_bytes());
    for archive in archives {
        out.extend_from_slice(archive);
    }
    out
}

fn le_u32(data: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([data[at], data[at + 1], data[at + 2], data[at + 3]])
}

fn le_u64(data: &[u8], at: usize) -> u64 {
    (le_u32(data, at) as u64) | ((le_u32(data, at + 4) as u64) << 32)
}

fn parse_container(data: &[u8]) -> AzResult<Container> {
    if data.len() < RDKS_HEADER + 4 || &data[..8] != RDKS_MAGIC {
        return Err(fmt_err("not an RDKS container (bad magic or truncated header)"));
    }
    let count = le_u32(data, 16) as usize;
    let index_end = RDKS_HEADER + count.saturating_mul(RDKS_ENTRY);
    if count == 0 || index_end + 4 > data.len() {
        return Err(fmt_err("RDKS index is empty or truncated"));
    }
    if crc32::crc32(&data[..index_end]) != le_u32(data, index_end) {
        return Err(AzError::Integrity("RDKS index CRC-32 mismatch".into()));
    }
    let mut entries = Vec::with_capacity(count);
    let mut expected_raw = 0u64;
    for k in 0..count {
        let at = RDKS_HEADER + k * RDKS_ENTRY;
        let e = SegEntry {
            raw_offset: le_u64(data, at), raw_len: le_u32(data, at + 8), archive_len: le_u32(data, at + 12),
            archive_offset: le_u64(data, at + 16),
        };
        let end = e.archive_offset.saturating_add(e.archive_len as u64);
        if e.raw_offset != expected_raw || e.archive_offset < index_end as u64 + 4 || end > data.len() as u64 {
            return Err(fmt_err(format!("RDKS index entry {} is inconsistent", k)));
        }
        expected_raw += e.raw_len as u64;
        entries.push(e);
    }
    let total_bytes = le_u64(data, 8);
    if expected_raw != total_bytes {
        return Err(fmt_err("RDKS segments do not add up to TOTAL_BYTES"));
    }
    Ok(Container { total_bytes, segment_bytes: le_u32(data, 20), split_lines: data[24] != 0, entries })
}

/// Cut `data` into pieces of at most `size` bytes: (offset, length). With `lines`, a piece ends
/// after the last newline inside its window when there is one, so no line straddles two pieces.
fn split_segments(data: &[u8], size: usize, lines: bool) -> Vec<(usize, usize)> {
    let size = size.max(1);
    let mut out = Vec::new();
    let mut pos = 0;
    while pos < data.len() {
        let mut end = (pos + size).min(data.len());
        if lines && end < data.len() {
            if let Some(nl) = data[pos..end].iter().rposition(|&b| b == b'\n') {
                end = pos + nl + 1;
            }
        }
        out.push((pos, end - pos));
        pos = end;
    }
    out
}

// ---- pack ----

/// What `pack` writes besides the container.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
struct Emit {
    summary: bool,
    segments: bool,
    lines: bool,
    tokens: bool,
    bits: bool,
    embeddings: bool,
    digest: bool,
}

const EMIT_NAMES: &str = "summary, segments, lines, tokens, bits, embeddings, digest, all, none";

fn parse_emit(s: &str) -> AzResult<Emit> {
    let mut e = Emit::default();
    for name in s.split(',').map(str::trim).filter(|n| !n.is_empty()) {
        match name {
            "summary" => e.summary = true,
            "segments" => e.segments = true,
            "lines" => e.lines = true,
            "tokens" => e.tokens = true,
            "bits" => e.bits = true,
            "embeddings" => e.embeddings = true,
            "digest" => e.digest = true,
            "all" => {
                e = Emit { summary: true, segments: true, lines: true, tokens: true, bits: true, embeddings: true,
                    digest: true };
            }
            "none" => e = Emit::default(),
            other => {
                let value = format!("{} (valid: {})", other, EMIT_NAMES);
                return Err(AzError::Parse { context: "--emit".into(), value });
            }
        }
    }
    Ok(e)
}

impl Emit {
    fn tap(self) -> TapSpec {
        TapSpec { bits: true, tokens: self.tokens || self.lines, hidden: self.embeddings, digest: self.digest }
    }
}

/// One packed segment: its place in the input, its archive and what the pass recorded.
struct Packed {
    offset: usize,
    len: usize,
    archive: Vec<u8>,
    tap: Tap,
}

/// Compress every segment as its own stream, all in lockstep.
fn pack_core<M: Backbone, T: BackendTokenizer>(
    model: &M, tokenizer: &T, base: &StreamBase, slots: usize, data: &[u8], segs: &[(usize, usize)], tap: TapSpec,
) -> AzResult<(Vec<Packed>, RunStats)> {
    let mut adms = Vec::with_capacity(segs.len());
    for (k, &(offset, len)) in segs.iter().enumerate() {
        let bytes = &data[offset..offset + len];
        let meta = base.meta(len, crc32::crc32(bytes));
        let adm = Admission::Encode { name: k.to_string(), tokens: tokenizer.encode(bytes), meta };
        adms.push(tapped(adm, tap, None));
    }
    let (results, stats) = run_all(model, tokenizer, slots, adms)?;
    let mut out = Vec::with_capacity(segs.len());
    for (r, &(offset, len)) in results.into_iter().zip(segs.iter()) {
        let tap = r.tap.ok_or_else(|| fmt_err("segment came back without its tap"))?;
        out.push(Packed { offset, len, archive: r.output?, tap });
    }
    Ok((out, stats))
}

fn digest_of(packed: &[Packed]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for p in packed {
        h = (h ^ p.tap.digest).wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn segment_table(packed: &[Packed], emit: Emit) -> Table {
    let mut columns = vec!["segment", "offset", "bytes", "tokens", "archive_bytes", "bpb", "bits",
        "mean_token_bits", "max_token_bits"];
    if emit.digest {
        columns.push("digest");
    }
    let mut rows = Vec::with_capacity(packed.len());
    for (k, p) in packed.iter().enumerate() {
        let bits: f64 = p.tap.bits.iter().map(|&b| b as f64).sum();
        let max = p.tap.bits.iter().copied().fold(0.0f32, f32::max) as f64;
        let n = p.tap.bits.len().max(1) as f64;
        let mut row = vec![
            Cell::Int(k as u64), Cell::Int(p.offset as u64), Cell::Int(p.len as u64),
            Cell::Int(p.tap.bits.len() as u64), Cell::Int(p.archive.len() as u64),
            Cell::Float(p.archive.len() as f64 * 8.0 / p.len.max(1) as f64), Cell::Float(bits),
            Cell::Float(bits / n), Cell::Float(max),
        ];
        if emit.digest {
            row.push(Cell::Text(format!("{:016x}", p.tap.digest)));
        }
        rows.push(row);
    }
    Table { columns, rows }
}

/// Per-line code lengths. A token belongs to the line that holds its first byte, so a token
/// that spans a newline counts for the line it starts in.
fn line_table<T: BackendTokenizer>(tokenizer: &T, data: &[u8], packed: &[Packed]) -> Table {
    let mut starts = vec![0usize];
    starts.extend(data.iter().enumerate().filter(|(i, &b)| b == b'\n' && i + 1 < data.len()).map(|(i, _)| i + 1));
    // (tokens, bits, max token bits, segment of the first token)
    let mut acc: Vec<(u64, f64, f32, Option<usize>)> = vec![(0, 0.0, 0.0, None); starts.len()];
    for (k, p) in packed.iter().enumerate() {
        let mut at = p.offset;
        for (&tok, &bits) in p.tap.tokens.iter().zip(p.tap.bits.iter()) {
            let line = starts.partition_point(|&s| s <= at) - 1;
            let a = &mut acc[line];
            *a = (a.0 + 1, a.1 + bits as f64, a.2.max(bits), a.3.or(Some(k)));
            at += tokenizer.decode_token(tok).len();
        }
    }
    let seg_starts: Vec<usize> = packed.iter().map(|p| p.offset).collect();
    let mut rows = Vec::with_capacity(starts.len());
    for (i, (&start, a)) in starts.iter().zip(acc.iter()).enumerate() {
        let end = starts.get(i + 1).copied().unwrap_or(data.len());
        let seg = a.3.unwrap_or_else(|| seg_starts.partition_point(|&s| s <= start) - 1);
        rows.push(vec![
            Cell::Int(i as u64 + 1), Cell::Int(start as u64), Cell::Int((end - start) as u64), Cell::Int(a.0),
            Cell::Float(a.1), Cell::Float(a.1 / (end - start).max(1) as f64), Cell::Float(a.2 as f64),
            Cell::Int(seg as u64), Cell::Bool(seg_starts.binary_search(&start).is_ok()),
        ]);
    }
    let columns = vec!["line", "offset", "bytes", "tokens", "bits", "bits_per_byte", "max_token_bits", "segment",
        "first_in_segment"];
    Table { columns, rows }
}

/// Mean final hidden vector of every segment, row by row (zeros for a segment with no forward).
fn embedding_matrix(packed: &[Packed]) -> (usize, Vec<f32>) {
    let dim = packed.iter().map(|p| p.tap.hidden_sum.len()).max().unwrap_or(0);
    let mut out = Vec::with_capacity(packed.len() * dim);
    for p in packed {
        let n = p.tap.hidden_count.max(1) as f64;
        let row = p.tap.hidden_sum.iter().map(|&s| (s / n) as f32);
        out.extend(row.chain(std::iter::repeat(0.0)).take(dim));
    }
    (dim, out)
}

struct PackOptions {
    segment_bytes: usize,
    split_lines: bool,
    emit: Emit,
    json: bool,
    max_bytes: usize,
}

/// Pack one file into `output` (+ sidecars named `output.<what>.<ext>`).
fn pack_file(loaded: &Loaded, input: &str, output: &str, opt: &PackOptions) -> AzResult<()> {
    let mut data = read_file(input)?;
    if opt.max_bytes > 0 {
        data.truncate(opt.max_bytes);
    }
    if data.is_empty() {
        return Err(fmt_err(format!("{}: empty input", input)));
    }
    let segs = split_segments(&data, opt.segment_bytes, opt.split_lines);
    eprintln!("[pack] {}: {} bytes in {} segment(s) of up to {} bytes ({})", input, data.len(), segs.len(),
        opt.segment_bytes, if opt.split_lines { "cut at line ends" } else { "fixed size" });
    let t0 = Instant::now();
    let Loaded { model, tokenizer, base, slots } = loaded;
    let (packed, stats) = pack_core(model, tokenizer, base, *slots, &data, &segs, opt.emit.tap())?;
    let archives: Vec<Vec<u8>> = packed.iter().map(|p| p.archive.clone()).collect();
    let container = build_container(opt.segment_bytes, opt.split_lines, &segs, &archives);
    write_file(output, &container)?;

    let ext = if opt.json { "jsonl" } else { "csv" };
    let vocab = model.vocab_size();
    let tokens: usize = packed.iter().map(|p| p.tap.bits.len()).sum();
    if opt.emit.segments {
        let table = segment_table(&packed, opt.emit);
        write_file(&format!("{}.segments.{}", output, ext), table.render(opt.json).as_bytes())?;
    }
    if opt.emit.lines {
        let table = line_table(tokenizer, &data, &packed);
        write_file(&format!("{}.lines.{}", output, ext), table.render(opt.json).as_bytes())?;
    }
    if opt.emit.tokens {
        let all: Vec<u32> = packed.iter().flat_map(|p| p.tap.tokens.iter().copied()).collect();
        write_file(&format!("{}.tokens.npy", output), &npy_tokens(&all, vocab))?;
    }
    if opt.emit.bits {
        let all: Vec<f32> = packed.iter().flat_map(|p| p.tap.bits.iter().copied()).collect();
        write_file(&format!("{}.token_bits.npy", output), &npy_f32(&[all.len()], &all))?;
    }
    if opt.emit.embeddings {
        let (dim, matrix) = embedding_matrix(&packed);
        write_file(&format!("{}.embeddings.npy", output), &npy_f32(&[packed.len(), dim], &matrix))?;
    }
    let bpb = container.len() as f64 * 8.0 / data.len() as f64;
    if opt.emit.summary {
        let digest = if opt.emit.digest { format!("\"{:016x}\"", digest_of(&packed)) } else { "null".into() };
        let summary = format!(
            "{{\"input\":{},\"bytes\":{},\"segments\":{},\"segment_bytes\":{},\"split\":\"{}\",\"tokens\":{},\
             \"container_bytes\":{},\"bpb\":{:.4},\"backbone\":\"{}\",\"profile\":\"{}\",\"reset_log2\":{},\
             \"vocab\":{},\"digest\":{}}}\n",
            json_string(input), data.len(), segs.len(), opt.segment_bytes,
            if opt.split_lines { "lines" } else { "bytes" }, tokens, container.len(), bpb, base.backbone,
            base.profile, base.reset_log2, vocab, digest);
        write_file(&format!("{}.summary.json", output), summary.as_bytes())?;
    }
    eprintln!("[pack] {} -> {} ({} -> {} bytes, {:.4} BPB, {} tokens, {:.1} tok/s aggregate, {:.1}s)",
        input, output, data.len(), container.len(), bpb, tokens, stats.tokens as f64 / stats.secs.max(1e-9),
        t0.elapsed().as_secs_f64());
    if opt.emit.digest {
        eprintln!("[pack] logit digest {:016x}", digest_of(&packed));
    }
    Ok(())
}

fn dir_files(dir: &str) -> AzResult<Vec<std::path::PathBuf>> {
    let mut files: Vec<std::path::PathBuf> = std::fs::read_dir(dir)
        .map_err(|e| AzError::Io { path: dir.to_string(), source: e })?
        .filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.is_file()).collect();
    files.sort();
    if files.is_empty() {
        return Err(fmt_err(format!("no files found in {}", dir)));
    }
    Ok(files)
}

/// `redukt pack --input FILE --output FILE.rdks` or `--input-dir DIR --output-dir DIR`.
pub fn cmd_pack(args: &[String]) -> AzResult<()> {
    let mut m = ModelArgs::new();
    let (mut input, mut output) = (String::new(), String::new());
    let (mut input_dir, mut output_dir) = (String::new(), String::new());
    let mut opt = PackOptions {
        segment_bytes: DEFAULT_SEGMENT_BYTES, split_lines: true, json: true, max_bytes: 0,
        emit: Emit { summary: true, segments: true, ..Emit::default() },
    };
    let mut i = 0;
    while i < args.len() {
        if m.take(args, &mut i)? {
            i += 1;
            continue;
        }
        match args[i].as_str() {
            "--input" => input = next_arg(args, &mut i, "--input")?.to_string(),
            "--output" => output = next_arg(args, &mut i, "--output")?.to_string(),
            "--input-dir" => input_dir = next_arg(args, &mut i, "--input-dir")?.to_string(),
            "--output-dir" => output_dir = next_arg(args, &mut i, "--output-dir")?.to_string(),
            "--bytes" => opt.max_bytes = parse_arg(next_arg(args, &mut i, "--bytes")?, "--bytes")?,
            "--segment-bytes" => {
                opt.segment_bytes = parse_arg(next_arg(args, &mut i, "--segment-bytes")?, "--segment-bytes")?
            }
            "--split" => opt.split_lines = parse_split(next_arg(args, &mut i, "--split")?)?,
            "--emit" => opt.emit = parse_emit(next_arg(args, &mut i, "--emit")?)?,
            "--format" => opt.json = parse_format(next_arg(args, &mut i, "--format")?)?,
            other => return Err(fmt_err(format!("pack: unknown argument '{}'", other))),
        }
        i += 1;
    }
    if opt.segment_bytes < 256 || opt.segment_bytes > u32::MAX as usize {
        return Err(AzError::Parse { context: "--segment-bytes".into(), value: "expected 256..4294967295".into() });
    }
    let single = !input.is_empty() && !output.is_empty();
    let batch = !input_dir.is_empty() && !output_dir.is_empty();
    if single == batch {
        return Err(fmt_err("pack: give --input + --output, or --input-dir + --output-dir"));
    }
    let loaded = m.load_for_writing("")?;
    if opt.emit.embeddings && loaded.model.hidden(&loaded.model.create_scratch()).is_empty() {
        return Err(fmt_err("--emit embeddings: this backbone does not expose its hidden vector \
            (available with the Mamba family on CPU)"));
    }
    if single {
        return pack_file(&loaded, &input, &output, &opt);
    }
    std::fs::create_dir_all(&output_dir).map_err(|e| AzError::Io { path: output_dir.clone(), source: e })?;
    for path in dir_files(&input_dir)? {
        let name = path.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
        let out = std::path::Path::new(&output_dir).join(format!("{}.rdks", name));
        pack_file(&loaded, &path.to_string_lossy(), &out.to_string_lossy(), &opt)?;
    }
    Ok(())
}

fn parse_split(s: &str) -> AzResult<bool> {
    match s {
        "lines" => Ok(true),
        "bytes" => Ok(false),
        other => Err(AzError::Parse { context: "--split".into(), value: format!("{} (expected lines|bytes)", other) }),
    }
}

// ---- unpack ----

/// Segments [first, last) that cover the request, and the bytes to drop at both ends.
fn select_segments(
    c: &Container, segments: Option<(usize, usize)>, range: Option<(u64, u64)>,
) -> AzResult<(usize, usize)> {
    let n = c.entries.len();
    match (segments, range) {
        (Some(_), Some(_)) => Err(fmt_err("unpack: --segments and --range are exclusive")),
        (Some((a, b)), None) if a < b && b <= n => Ok((a, b)),
        (Some((a, b)), None) => Err(fmt_err(format!("--segments {}:{} outside 0:{}", a, b, n))),
        (None, None) => Ok((0, n)),
        (None, Some((off, len))) => {
            let end = off.saturating_add(len);
            if len == 0 || end > c.total_bytes {
                return Err(fmt_err(format!("--range {}:{} outside the {} original bytes", off, len, c.total_bytes)));
            }
            let first = c.entries.partition_point(|e| e.raw_offset + e.raw_len as u64 <= off);
            let last = c.entries.partition_point(|e| e.raw_offset < end);
            Ok((first, last))
        }
    }
}

/// Decode admissions for segments [first, last) of a container; all must share one model.
fn decode_admissions(
    data: &[u8], c: &Container, first: usize, last: usize, tap: TapSpec,
) -> AzResult<(GroupKey, Vec<Admission>)> {
    let mut key: Option<GroupKey> = None;
    let mut adms = Vec::with_capacity(last - first);
    for (k, e) in c.entries[first..last].iter().enumerate() {
        let archive = &data[e.archive_offset as usize..(e.archive_offset + e.archive_len as u64) as usize];
        validate_magic(archive)?;
        let hdr = parse_header(archive)?;
        let this = GroupKey { backbone: hdr.backbone, profile: hdr.profile, emb_surgery: hdr.emb_surgery.clone() };
        if key.get_or_insert_with(|| this.clone()) != &this {
            return Err(fmt_err("RDKS segments were written with different models"));
        }
        let (stream, crc) = extract_stream_and_crc_v(archive, hdr.header_size, hdr.version)?;
        let expected_crc = crc.ok_or_else(|| fmt_err("segment archive without CRC-32"))?;
        let adm = Admission::Decode { name: k.to_string(), stream: stream.to_vec(), expected_crc, hdr };
        adms.push(if tap.any() { tapped(adm, tap, None) } else { adm });
    }
    let key = key.ok_or_else(|| fmt_err("no segment selected"))?;
    Ok((key, adms))
}

fn parse_pair<A: std::str::FromStr, B: std::str::FromStr>(s: &str, flag: &str) -> AzResult<(A, B)> {
    let bad = || AzError::Parse { context: flag.to_string(), value: format!("{} (expected A:B)", s) };
    let (a, b) = s.split_once(':').ok_or_else(bad)?;
    Ok((a.parse().map_err(|_| bad())?, b.parse().map_err(|_| bad())?))
}

fn list_container(input: &str, c: &Container) {
    println!("segment,offset,bytes,archive_offset,archive_bytes,bpb");
    for (k, e) in c.entries.iter().enumerate() {
        println!("{},{},{},{},{},{:.4}", k, e.raw_offset, e.raw_len, e.archive_offset, e.archive_len,
            e.archive_len as f64 * 8.0 / e.raw_len.max(1) as f64);
    }
    eprintln!("[unpack] {}: {} bytes in {} segment(s), nominal {} bytes, split {}", input, c.total_bytes,
        c.entries.len(), c.segment_bytes, if c.split_lines { "lines" } else { "bytes" });
}

/// `redukt unpack --input FILE.rdks --list`, or
/// `redukt unpack --input FILE.rdks --output FILE [--segments A:B | --range OFFSET:LENGTH] [--emit bytes|tokens]`
pub fn cmd_unpack(args: &[String]) -> AzResult<()> {
    let mut m = ModelArgs::new();
    let (mut input, mut output, mut emit) = (String::new(), String::new(), "bytes".to_string());
    let (mut segments, mut range, mut list) = (None, None, false);
    let mut i = 0;
    while i < args.len() {
        if m.take(args, &mut i)? {
            i += 1;
            continue;
        }
        match args[i].as_str() {
            "--input" => input = next_arg(args, &mut i, "--input")?.to_string(),
            "--output" => output = next_arg(args, &mut i, "--output")?.to_string(),
            "--segments" => segments = Some(parse_pair(next_arg(args, &mut i, "--segments")?, "--segments")?),
            "--range" => range = Some(parse_pair(next_arg(args, &mut i, "--range")?, "--range")?),
            "--emit" => emit = next_arg(args, &mut i, "--emit")?.to_string(),
            "--list" => list = true,
            other => return Err(fmt_err(format!("unpack: unknown argument '{}'", other))),
        }
        i += 1;
    }
    let tokens_out = match emit.as_str() {
        "bytes" => false,
        "tokens" => true,
        other => {
            let value = format!("{} (expected bytes|tokens)", other);
            return Err(AzError::Parse { context: "--emit".into(), value });
        }
    };
    let data = read_file(&input)?;
    let c = parse_container(&data)?;
    if list {
        list_container(&input, &c);
        return Ok(());
    }
    if output.is_empty() {
        return Err(AzError::Parse { context: "--output".into(), value: "(required unless --list)".into() });
    }
    let (first, last) = select_segments(&c, segments, range)?;
    let tap = TapSpec { tokens: tokens_out, ..TapSpec::default() };
    let (key, adms) = decode_admissions(&data, &c, first, last, tap)?;
    let first_hdr = parse_header(&data[c.entries[first].archive_offset as usize..])?;
    let fma = key.backbone != BackboneChoice::Rwkv && first_hdr.numeric_contract.uses_fma();
    model_loader::set_process_contract(if fma { NumericContract::FmaV1 } else { NumericContract::CURRENT });
    let loaded = m.load(key, first_hdr.reset_log2)?;
    let t0 = Instant::now();
    let (results, stats) = run_all(&loaded.model, &loaded.tokenizer, loaded.slots, adms)?;
    let mut bytes = Vec::new();
    let mut tokens = Vec::new();
    for r in results {
        bytes.extend_from_slice(&r.output?);
        tokens.extend(r.tap.map(|t| t.tokens).unwrap_or_default());
    }
    let written = if tokens_out {
        write_file(&output, &npy_tokens(&tokens, loaded.model.vocab_size()))?;
        format!("{} token ids", tokens.len())
    } else {
        let base = c.entries[first].raw_offset;
        let (from, to) = match range {
            Some((off, len)) => ((off - base) as usize, (off - base + len) as usize),
            None => (0, bytes.len()),
        };
        write_file(&output, &bytes[from..to])?;
        format!("{} bytes", to - from)
    };
    eprintln!("[unpack] {} -> {}: {} from segments {}..{} of {} (CRC-32 verified, {:.1} tok/s aggregate, {:.1}s)",
        input, output, written, first, last, c.entries.len(), stats.tokens as f64 / stats.secs.max(1e-9),
        t0.elapsed().as_secs_f64());
    Ok(())
}

// ---- synth ----

/// `len` pseudo-random bytes from `seed` (splitmix64, little-endian words).
fn random_stream(seed: u64, len: usize) -> Vec<u8> {
    let mut state = seed;
    let mut out = Vec::with_capacity(len + 8);
    while out.len() < len {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        out.extend_from_slice(&(z ^ (z >> 31)).to_le_bytes());
    }
    out.truncate(len);
    out
}

/// One sample: its seed, the generated bytes (prompt included) and the bits the decoder consumed.
struct Sample {
    seed: u64,
    bytes: Vec<u8>,
    tokens: usize,
    bits: f64,
}

/// Decode `count` pseudo-random streams (seeds `seed`, `seed + 1`, ...) as samples of the model.
/// Every sample starts with `prompt` and runs until at least `bytes` more bytes are out.
fn synth_core<M: Backbone, T: BackendTokenizer>(
    model: &M, tokenizer: &T, base: &StreamBase, slots: usize, seed: u64, count: usize, bytes: usize,
    temperature: f32, prompt: &[u8],
) -> AzResult<Vec<Sample>> {
    let prompt_tokens = tokenizer.encode(prompt);
    let total = prompt.len() + bytes;
    let mut adms = Vec::with_capacity(count);
    for k in 0..count {
        // A token costs at most 28 bits (CDF total 2^28) and yields at least one byte.
        let stream = random_stream(seed.wrapping_add(k as u64), 4 * bytes + 64);
        let hdr = base.sample_header(total);
        let adm = Admission::Decode { name: k.to_string(), stream, expected_crc: 0, hdr };
        let sample = Sampling { temperature, prompt: prompt_tokens.clone() };
        adms.push(tapped(adm, TapSpec { bits: true, ..TapSpec::default() }, Some(sample)));
    }
    let (results, _) = run_all(model, tokenizer, slots, adms)?;
    let mut out = Vec::with_capacity(count);
    for (k, r) in results.into_iter().enumerate() {
        let tap = r.tap.ok_or_else(|| fmt_err("sample came back without its tap"))?;
        let bits = tap.bits.iter().skip(prompt_tokens.len()).map(|&b| b as f64).sum();
        out.push(Sample { seed: seed.wrapping_add(k as u64), bytes: r.output?, tokens: tap.bits.len(), bits });
    }
    Ok(out)
}

/// `redukt synth (--output FILE | --output-dir DIR --count N) [--seed S] [--bytes N] [--temperature T]
/// [--prompt TEXT | --prompt-file FILE] [--keep-prompt]`
pub fn cmd_synth(args: &[String]) -> AzResult<()> {
    let mut m = ModelArgs::new();
    let (mut output, mut output_dir) = (String::new(), String::new());
    let (mut seed, mut count, mut bytes, mut temperature) = (1u64, 1usize, 1024usize, 1.0f32);
    let (mut prompt, mut keep_prompt) = (b"\n".to_vec(), false);
    let mut i = 0;
    while i < args.len() {
        if m.take(args, &mut i)? {
            i += 1;
            continue;
        }
        match args[i].as_str() {
            "--output" => output = next_arg(args, &mut i, "--output")?.to_string(),
            "--output-dir" => output_dir = next_arg(args, &mut i, "--output-dir")?.to_string(),
            "--seed" => seed = parse_arg(next_arg(args, &mut i, "--seed")?, "--seed")?,
            "--count" => count = parse_arg(next_arg(args, &mut i, "--count")?, "--count")?,
            "--bytes" => bytes = parse_arg(next_arg(args, &mut i, "--bytes")?, "--bytes")?,
            "--temperature" => temperature = parse_arg(next_arg(args, &mut i, "--temperature")?, "--temperature")?,
            "--prompt" => prompt = next_arg(args, &mut i, "--prompt")?.as_bytes().to_vec(),
            "--prompt-file" => prompt = read_file(next_arg(args, &mut i, "--prompt-file")?)?,
            "--keep-prompt" => keep_prompt = true,
            other => return Err(fmt_err(format!("synth: unknown argument '{}'", other))),
        }
        i += 1;
    }
    if !(temperature.is_finite() && temperature > 0.0) {
        return Err(AzError::Parse { context: "--temperature".into(), value: "expected a number > 0".into() });
    }
    if count == 0 || bytes == 0 || bytes > 1 << 24 {
        return Err(fmt_err("synth: --count must be >= 1 and --bytes in 1..16777216"));
    }
    if output.is_empty() == output_dir.is_empty() || (!output.is_empty() && count != 1) {
        return Err(fmt_err("synth: give --output FILE (one sample) or --output-dir DIR (with --count N)"));
    }
    let loaded = m.load_for_writing("")?;
    let Loaded { model, tokenizer, base, slots } = &loaded;
    let prompt_tokens = tokenizer.encode(&prompt).len();
    if base.reset_log2 == 0 && prompt_tokens + bytes > MAX_UNRESET_TOKENS {
        eprintln!("[synth] WARNING: more than {} tokens without a state reset; quality degrades (R-108)",
            MAX_UNRESET_TOKENS);
    }
    let t0 = Instant::now();
    let samples = synth_core(model, tokenizer, base, *slots, seed, count, bytes, temperature, &prompt)?;
    let skip = if keep_prompt { 0 } else { prompt.len() };
    let mut manifest = Table { columns: vec!["sample", "seed", "file", "bytes", "tokens", "bits", "bits_per_byte"],
        rows: Vec::new() };
    if !output_dir.is_empty() {
        std::fs::create_dir_all(&output_dir).map_err(|e| AzError::Io { path: output_dir.clone(), source: e })?;
    }
    for (k, s) in samples.iter().enumerate() {
        let text = &s.bytes[skip.min(s.bytes.len())..];
        let name = if output.is_empty() { format!("sample-{}.txt", s.seed) } else { output.clone() };
        let path = if output.is_empty() {
            std::path::Path::new(&output_dir).join(&name).to_string_lossy().to_string()
        } else {
            name.clone()
        };
        write_file(&path, text)?;
        manifest.rows.push(vec![
            Cell::Int(k as u64), Cell::Int(s.seed), Cell::Text(name), Cell::Int(text.len() as u64),
            Cell::Int(s.tokens as u64), Cell::Float(s.bits), Cell::Float(s.bits / text.len().max(1) as f64),
        ]);
    }
    if !output_dir.is_empty() {
        let path = std::path::Path::new(&output_dir).join("manifest.jsonl");
        write_file(&path.to_string_lossy(), manifest.render(true).as_bytes())?;
    }
    let total: usize = samples.iter().map(|s| s.bytes.len()).sum();
    eprintln!("[synth] {} sample(s), {} bytes, seed {}, temperature {}, {} / {} / reset 2^{} in {:.1}s", count, total,
        seed, temperature, base.backbone, base.profile, base.reset_log2, t0.elapsed().as_secs_f64());
    Ok(())
}

// ---- similarity ----

/// Code length of the input alone and after one reference.
struct Similarity {
    reference: String,
    reference_bytes: usize,
    bits_alone: f64,
    bits_given: f64,
}

/// Score `input` alone and after each reference: one stream per reference holds the reference
/// tokens followed by the input tokens, and only the input part is counted.
fn similarity_core<M: Backbone, T: BackendTokenizer>(
    model: &M, tokenizer: &T, base: &StreamBase, slots: usize, input: &[u8], refs: &[(String, Vec<u8>)],
) -> AzResult<Vec<Similarity>> {
    let target = tokenizer.encode(input);
    let tap = TapSpec { bits: true, ..TapSpec::default() };
    let alone = Admission::Encode { name: "0".into(), tokens: target.clone(), meta: base.meta(input.len(), 0) };
    let mut adms = vec![tapped(alone, tap, None)];
    let mut prefix_tokens = Vec::with_capacity(refs.len());
    for (k, (_, bytes)) in refs.iter().enumerate() {
        let mut tokens = tokenizer.encode(bytes);
        prefix_tokens.push(tokens.len());
        tokens.extend_from_slice(&target);
        if base.reset_log2 == 0 && tokens.len() > MAX_UNRESET_TOKENS {
            return Err(fmt_err(format!("reference + input = {} tokens without a state reset (limit {}): \
                lower --bytes or --reference-bytes", tokens.len(), MAX_UNRESET_TOKENS)));
        }
        let meta = base.meta(bytes.len() + input.len(), 0);
        adms.push(tapped(Admission::Encode { name: (k + 1).to_string(), tokens, meta }, tap, None));
    }
    let (results, _) = run_all(model, tokenizer, slots, adms)?;
    let mut sums = Vec::with_capacity(results.len());
    for (k, r) in results.into_iter().enumerate() {
        r.output?;
        let tap = r.tap.ok_or_else(|| fmt_err("stream came back without its tap"))?;
        let skip = if k == 0 { 0 } else { prefix_tokens[k - 1] };
        sums.push(tap.bits.iter().skip(skip).map(|&b| b as f64).sum::<f64>());
    }
    let bits_alone = sums[0];
    Ok(refs.iter().zip(sums.iter().skip(1)).map(|((name, bytes), &bits_given)| Similarity {
        reference: name.clone(), reference_bytes: bytes.len(), bits_alone, bits_given,
    }).collect())
}

/// Last `max` bytes of a file (0 = all), starting after a newline when one is near.
fn read_tail(path: &str, max: usize) -> AzResult<Vec<u8>> {
    let data = read_file(path)?;
    if max == 0 || data.len() <= max {
        return Ok(data);
    }
    let start = data.len() - max;
    let skip = data[start..].iter().position(|&b| b == b'\n').map_or(0, |p| p + 1);
    Ok(data[start + if skip < max / 2 { skip } else { 0 }..].to_vec())
}

/// `redukt similarity --input FILE (--reference FILE ... | --reference-dir DIR) [--bytes N]
/// [--reference-bytes N] [--format csv|jsonl]`
pub fn cmd_similarity(args: &[String]) -> AzResult<()> {
    let mut m = ModelArgs::new();
    let (mut input, mut references, mut reference_dir) = (String::new(), Vec::new(), String::new());
    let (mut max_bytes, mut reference_bytes, mut json) = (4096usize, 8192usize, false);
    let mut i = 0;
    while i < args.len() {
        if m.take(args, &mut i)? {
            i += 1;
            continue;
        }
        match args[i].as_str() {
            "--input" => input = next_arg(args, &mut i, "--input")?.to_string(),
            "--reference" => references.push(next_arg(args, &mut i, "--reference")?.to_string()),
            "--reference-dir" => reference_dir = next_arg(args, &mut i, "--reference-dir")?.to_string(),
            "--bytes" => max_bytes = parse_arg(next_arg(args, &mut i, "--bytes")?, "--bytes")?,
            "--reference-bytes" => {
                reference_bytes = parse_arg(next_arg(args, &mut i, "--reference-bytes")?, "--reference-bytes")?
            }
            "--format" => json = parse_format(next_arg(args, &mut i, "--format")?)?,
            other => return Err(fmt_err(format!("similarity: unknown argument '{}'", other))),
        }
        i += 1;
    }
    if !reference_dir.is_empty() {
        references.extend(dir_files(&reference_dir)?.iter().map(|p| p.to_string_lossy().to_string()));
    }
    if input.is_empty() || references.is_empty() {
        return Err(fmt_err("similarity: give --input and at least one --reference (or --reference-dir)"));
    }
    let mut target = read_file(&input)?;
    if max_bytes > 0 {
        target.truncate(max_bytes);
    }
    if target.is_empty() {
        return Err(fmt_err(format!("{}: empty input", input)));
    }
    let mut refs = Vec::with_capacity(references.len());
    for path in &references {
        refs.push((path.clone(), read_tail(path, reference_bytes)?));
    }
    // The reference must stay in the state while the input is scored: no periodic reset by default.
    let loaded = m.load_for_writing("0")?;
    let Loaded { model, tokenizer, base, slots } = &loaded;
    let mut rows = similarity_core(model, tokenizer, base, *slots, &target, &refs)?;
    rows.sort_by(|a, b| a.bits_given.total_cmp(&b.bits_given));
    let table = Table {
        columns: vec!["reference", "reference_bytes", "input_bytes", "bits_alone", "bits_given", "saving_pct"],
        rows: rows.iter().map(|r| vec![
            Cell::Text(r.reference.clone()), Cell::Int(r.reference_bytes as u64), Cell::Int(target.len() as u64),
            Cell::Float(r.bits_alone), Cell::Float(r.bits_given),
            Cell::Float(100.0 * (1.0 - r.bits_given / r.bits_alone.max(1e-9))),
        ]).collect(),
    };
    print!("{}", table.render(json));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::backbone::{BackboneScratch, BackboneState};
    use crate::infrastructure::mamba::byte_tokenizer::ByteTokenizer;

    /// Toy backbone over bytes with a 3-float state it also exposes as its hidden vector.
    struct Toy;
    struct ToyState([f32; 3]);
    struct ToyScratch([f32; 3]);
    impl BackboneState for ToyState {
        fn reset(&mut self) { self.0 = [0.0; 3]; }
    }
    impl BackboneScratch for ToyScratch {}
    impl Backbone for Toy {
        type State = ToyState;
        type Scratch = ToyScratch;
        fn vocab_size(&self) -> usize { 256 }
        fn create_state(&self) -> ToyState { ToyState([0.0; 3]) }
        fn create_scratch(&self) -> ToyScratch { ToyScratch([0.0; 3]) }
        fn forward_into(&self, token: usize, st: &mut ToyState, sc: &mut ToyScratch, out: &mut [f32]) {
            let s = &mut st.0;
            s[0] = s[0] * 0.8 + token as f32 * 0.2;
            s[1] = s[1] * 0.5 + (token % 5) as f32;
            s[2] += 1.0;
            sc.0 = *s;
            for (i, o) in out.iter_mut().enumerate() {
                let d = i as f32 - s[0];
                *o = -(d * d) * 0.004 + if i == token { 2.5 } else { 0.0 } + s[1] * ((i % 2) as f32) * 0.1;
            }
        }
        fn hidden<'a>(&self, scratch: &'a ToyScratch) -> &'a [f32] { &scratch.0 }
    }

    fn base() -> StreamBase {
        StreamBase { backbone: BackboneChoice::Mamba, profile: WeightProfile::F32, reset_log2: 0,
            contract: NumericContract::CURRENT }
    }

    fn text() -> Vec<u8> {
        let mut out = Vec::new();
        for i in 0..60u32 {
            out.extend_from_slice(format!("line {} of the sample, value {}\n", i, i * 7919 % 101).as_bytes());
        }
        out
    }

    fn all_taps() -> TapSpec {
        TapSpec { bits: true, tokens: true, hidden: true, digest: true }
    }

    #[test]
    fn segments_cover_the_input_and_respect_lines() {
        let data = text();
        for (size, lines) in [(100usize, true), (100, false), (7, true), (1 << 20, true)] {
            let segs = split_segments(&data, size, lines);
            let mut pos = 0;
            for &(off, len) in &segs {
                assert_eq!(off, pos);
                assert!(len > 0 && len <= size);
                pos += len;
            }
            assert_eq!(pos, data.len());
            if lines && size >= 100 {
                assert!(segs.iter().all(|&(o, l)| data[o + l - 1] == b'\n'));
            }
        }
        assert!(split_segments(&[], 10, true).is_empty());
    }

    #[test]
    fn container_roundtrips_and_rejects_damage() {
        let segs = [(0usize, 10usize), (10, 5)];
        let archives = vec![vec![1u8; 7], vec![2u8; 3]];
        let bytes = build_container(4096, true, &segs, &archives);
        let c = parse_container(&bytes).unwrap();
        assert_eq!((c.total_bytes, c.segment_bytes, c.split_lines, c.entries.len()), (15, 4096, true, 2));
        let e = c.entries[1];
        assert_eq!(&bytes[e.archive_offset as usize..][..e.archive_len as usize], &archives[1][..]);
        let mut bad = bytes.clone();
        bad[RDKS_HEADER + 8] ^= 1; // raw_len of the first entry
        assert!(matches!(parse_container(&bad), Err(AzError::Integrity(_))));
        assert!(parse_container(&bytes[..RDKS_HEADER]).is_err());
        assert!(parse_container(b"RDKT\x05\x00\x00\x00 not a container at all, just padding").is_err());
    }

    #[test]
    fn npy_header_is_aligned_and_describes_the_array() {
        for shape in [vec![0usize], vec![12345], vec![3, 768]] {
            let h = npy_header("<f4", &shape);
            assert_eq!(h.len() % 64, 0);
            assert_eq!(&h[..6], b"\x93NUMPY");
            assert_eq!(u16::from_le_bytes([h[8], h[9]]) as usize, h.len() - 10);
            assert_eq!(*h.last().unwrap(), b'\n');
        }
        let text = String::from_utf8(npy_header("<u2", &[5])[10..].to_vec()).unwrap();
        assert!(text.starts_with("{'descr': '<u2', 'fortran_order': False, 'shape': (5,), }"));
        assert_eq!(npy_tokens(&[1, 2, 3], 256).len() % 64, 6);
        assert_eq!(npy_tokens(&[1, 2, 3], 100_000).len() % 64, 12);
    }

    #[test]
    fn taps_do_not_change_the_archives_and_bits_match_their_size() {
        let (data, tok) = (text(), ByteTokenizer::new());
        let segs = split_segments(&data, 300, true);
        let (plain, _) = pack_core(&Toy, &tok, &base(), 3, &data, &segs, TapSpec { bits: true, ..TapSpec::default() })
            .unwrap();
        for slots in [1usize, 4] {
            let (full, _) = pack_core(&Toy, &tok, &base(), slots, &data, &segs, all_taps()).unwrap();
            for (a, b) in plain.iter().zip(full.iter()) {
                assert_eq!(a.archive, b.archive, "taps or slot count changed an archive");
                assert_eq!(b.tap.tokens.len(), b.len);
                assert_eq!(b.tap.hidden_count, b.len - 1);
                let bits: f64 = b.tap.bits.iter().map(|&x| x as f64).sum();
                let stream = (b.archive.len() - 14 - 4) as f64 * 8.0;
                assert!((bits - stream).abs() < 80.0, "bits {} vs stream {}", bits, stream);
            }
            assert_eq!(digest_of(&full), digest_of(&pack_core(&Toy, &tok, &base(), 2, &data, &segs, all_taps())
                .unwrap().0));
        }
    }

    #[test]
    fn packed_segments_decode_alone_and_in_ranges() {
        let (data, tok) = (text(), ByteTokenizer::new());
        let segs = split_segments(&data, 256, true);
        let (packed, _) = pack_core(&Toy, &tok, &base(), 4, &data, &segs, all_taps()).unwrap();
        let archives: Vec<Vec<u8>> = packed.iter().map(|p| p.archive.clone()).collect();
        let file = build_container(256, true, &segs, &archives);
        let c = parse_container(&file).unwrap();
        // Whole file, tokens included.
        let tap = TapSpec { tokens: true, ..TapSpec::default() };
        let (_, adms) = decode_admissions(&file, &c, 0, c.entries.len(), tap).unwrap();
        let (results, _) = run_all(&Toy, &tok, 3, adms).unwrap();
        let mut restored = Vec::new();
        for (r, p) in results.into_iter().zip(packed.iter()) {
            assert_eq!(r.tap.unwrap().tokens, p.tap.tokens);
            restored.extend_from_slice(&r.output.unwrap());
        }
        assert_eq!(restored, data);
        // A byte range touches only the segments that hold it.
        let (off, len) = (300u64, 400u64);
        let (first, last) = select_segments(&c, None, Some((off, len))).unwrap();
        assert!(last - first < c.entries.len() && first > 0);
        let (_, adms) = decode_admissions(&file, &c, first, last, TapSpec::default()).unwrap();
        let (results, _) = run_all(&Toy, &tok, 2, adms).unwrap();
        let part: Vec<u8> = results.into_iter().flat_map(|r| r.output.unwrap()).collect();
        let skip = (off - c.entries[first].raw_offset) as usize;
        assert_eq!(&part[skip..skip + len as usize], &data[off as usize..(off + len) as usize]);
        assert!(select_segments(&c, Some((1, 1)), None).is_err());
        assert!(select_segments(&c, None, Some((0, c.total_bytes + 1))).is_err());
        assert!(select_segments(&c, Some((0, 1)), Some((0, 1))).is_err());
    }

    #[test]
    fn line_table_accounts_for_every_token_and_bit() {
        let (data, tok) = (text(), ByteTokenizer::new());
        let segs = split_segments(&data, 256, true);
        let (packed, _) = pack_core(&Toy, &tok, &base(), 2, &data, &segs, all_taps()).unwrap();
        let table = line_table(&tok, &data, &packed);
        assert_eq!(table.rows.len(), 60);
        let (mut tokens, mut bits, mut firsts) = (0u64, 0.0f64, 0usize);
        for row in &table.rows {
            if let (Cell::Int(t), Cell::Float(b), Cell::Bool(f)) = (&row[3], &row[4], &row[8]) {
                tokens += t;
                bits += b;
                firsts += *f as usize;
            }
        }
        let total: f64 = packed.iter().flat_map(|p| p.tap.bits.iter()).map(|&b| b as f64).sum();
        assert_eq!(tokens as usize, data.len());
        assert!((bits - total).abs() < 1e-6 * total);
        assert_eq!(firsts, segs.len());
        let (dim, matrix) = embedding_matrix(&packed);
        assert_eq!((dim, matrix.len()), (3, 3 * segs.len()));
        assert!(matrix.iter().all(|x| x.is_finite()));
        let json = segment_table(&packed, Emit { digest: true, ..Emit::default() }).render(true);
        assert_eq!(json.lines().count(), segs.len());
        assert!(json.starts_with("{\"segment\":0,\"offset\":0,"));
        assert!(line_table(&tok, &data, &packed).render(false).starts_with("line,offset,bytes,"));
    }

    #[test]
    fn samples_depend_only_on_seed_and_options() {
        let tok = ByteTokenizer::new();
        let run = |slots: usize, seed: u64, temp: f32| -> Vec<Vec<u8>> {
            synth_core(&Toy, &tok, &base(), slots, seed, 3, 200, temp, b"ab").unwrap()
                .into_iter().map(|s| s.bytes).collect()
        };
        let a = run(1, 42, 1.0);
        assert_eq!(a, run(3, 42, 1.0), "slot count changed a sample");
        assert!(a.iter().all(|s| s.len() >= 202 && s.starts_with(b"ab")));
        assert_ne!(a[0], a[1], "consecutive seeds must differ");
        assert_ne!(a, run(1, 43, 1.0));
        assert_eq!(a[1], run(1, 43, 1.0)[0], "sample k of seed s is sample 0 of seed s + k");
        assert_ne!(a, run(1, 42, 0.5));
        let s = synth_core(&Toy, &tok, &base(), 1, 7, 1, 64, 1.0, b"").unwrap();
        assert!(s[0].bits > 0.0 && s[0].tokens >= 64);
        assert_eq!(random_stream(5, 20), random_stream(5, 20));
        assert_ne!(random_stream(5, 20), random_stream(6, 20));
    }

    #[test]
    fn a_reference_that_repeats_the_input_scores_best() {
        let tok = ByteTokenizer::new();
        let input = b"zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz".to_vec();
        let refs = vec![
            ("same".to_string(), b"zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz".to_vec()),
            ("other".to_string(), b"abcdefghijklmnopqrstuvwxyzabcdefghijklmnopqrstuvwxyz0123456789ABCDEFGHIJ".to_vec()),
        ];
        let rows = similarity_core(&Toy, &tok, &base(), 3, &input, &refs).unwrap();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].bits_alone, rows[1].bits_alone);
        assert!(rows[0].bits_given < rows[1].bits_given, "{} vs {}", rows[0].bits_given, rows[1].bits_given);
        assert!(rows[0].bits_given < rows[0].bits_alone);
    }

    #[test]
    fn emit_and_pair_parsing() {
        assert_eq!(parse_emit("none").unwrap(), Emit::default());
        let e = parse_emit("lines, digest").unwrap();
        assert!(e.lines && e.digest && !e.tokens);
        assert!(e.tap().tokens && e.tap().bits && e.tap().digest && !e.tap().hidden);
        assert!(parse_emit("all").unwrap().embeddings);
        assert!(parse_emit("line").is_err());
        assert_eq!(parse_pair::<usize, usize>("3:9", "--segments").unwrap(), (3, 9));
        assert!(parse_pair::<usize, usize>("3-9", "--segments").is_err());
        assert!(parse_split("words").is_err() && parse_format("xml").is_err());
        assert_eq!(json_string("a\"b\\c\n"), "\"a\\\"b\\\\c\\u000a\"");
    }
}
