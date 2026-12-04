# Redukt

Neural lossless compression engine: a pretrained state-space backbone (Mamba-130M by default, RWKV-7 0.1B for
generic binaries) feeds an online-adaptive context-mixing ensemble and an arithmetic coder. Pure Rust, zero
dependencies, single binary, CPU reference implementation with an optional CUDA plugin.

## Highlights

- **Strong ratio on text, logs and XML at small window sizes**: enwik8 0.964 bpb, apache log 0.216, facturae XML 0.389
  (10 KB windows, actual RDKT output). See "Competitive position" below for what those figures do and do not mean.
- **18 domains validated**: Silesia corpus (12 files), enwik8, industry files (5)
- **Zero dependencies**: Pure Rust, single binary, CPU-only reference; GPU is a plugin, never a requirement
- **Deterministic by contract**: byte-identical output batch == single file, Windows == Linux (x86-64-v3), API == CLI;
  weight profile and numeric contract are declared in the RDKT v5 header. CRC-32 verified on decompression.

## Quick Start

```bash
# 1. Download weights (~400 MB per backbone, requires Python 3 + torch + safetensors + huggingface_hub)
bash scripts/download-weights.sh          # RWKV-7 0.1B
bash scripts/download-mamba-weights.sh    # Mamba-130M (default backbone)

# 2. Build
cargo build --release

# 3. Compress
./target/release/redukt compress --input data.txt --output data.rdkt

# 4. Decompress (lossless — byte-identical output guaranteed)
./target/release/redukt decompress --input data.rdkt --output restored.txt
```

## How It Works

A pretrained sequence model (Mamba-130M, or RWKV-7 0.1B when the router classifies the input as generic binary)
produces per-token probabilities. A context-mixing ensemble of fast online models (order-N and token n-grams, a bias
head) is blended with the backbone by an adaptive SGD mixer, and the resulting distribution drives a 64-bit range
coder (28-bit CDF; R-124, 2026-12-03).
Binary inputs can be preprocessed with E8E9, byte-plane shuffle and delta coding.

```
Input → Tokenize → [Mamba-130M | RWKV-7 + CM ensemble + adaptive mixer] → Arithmetic Coder → .rdkt
```

## Performance (12 files, 10 KB windows, actual RDKT compression, measured 2026-12-04)

All BPB = `compressed_size × 8 / original_size` (actual file output, not cross-entropy). **These are 10 KB
windows**: classical codecs improve far more than Redukt when they see the whole file (see the last column), so the
10 KB margin must not be quoted as a product-level advantage.

| File | Domain | Redukt BPB (10 KB) | brotli-11 (10 KB) | vs brotli (10 KB) | brotli-11 whole file |
|---|---|---|---|---|---|
| apache-access.log | Server logs | **0.184** | 0.466 | -61% | 0.313 (171 KB) |
| facturae-batch.xml | E-invoicing | **0.367** | 0.890 | -59% | 0.395 (39 KB) |
| ubl-invoice-batch.xml | E-invoicing UBL | **0.424** | 0.888 | -52% | 0.247 (83 KB) |
| samba | Source code | **0.257** | 2.220 | -88% | 1.395 (21 MB) |
| dickens | Text/literature | **0.627** | 2.778 | -77% | 2.220 (10 MB) |
| enwik8 | Text/encyclopedia | **0.925** | 2.352 | -61% | 2.061 (100 MB) |

Mamba-130M Q8 (the default), 64-bit range coder, state reset every 4096 tokens
(`data/benchmark/results/reference-tables-r124-2026-12-04/`). Wins 8/12 files vs brotli-11 at 10 KB; loses on
binary and high-entropy data (sao +54%, ooffice +49%, x-ray +28%, mr +1.5%).
**Whole-file results (Kaggle T4, 2026-11-10, `data/benchmark/results/kaggle-fullsize/`)**: with the current Mamba
backbone the ratio collapses with length — enwik8 0.964 (10 KB) → 1.63 (100 KB) → 3.91 (2 MB), and all five whole
industry files lose to brotli-11/xz. The cause is Mamba-130M's recurrent state degenerating beyond ~16K tokens
(reproduced with the HF reference implementation). A periodic state reset
is now the default (R-108): the Mamba backbone state is zeroed every 4096 tokens and the period is recorded in the RDKT
header (`compress --reset-every N`, 0 = off). It restores 0.995 bpb on the 100 KB prefix and wins the five whole
industry files again (apache 0.185 vs brotli 0.313, UBL 0.235 vs 0.247). 10 KB references grow by one header byte
(enwik8 F32 0.9648, Q8 0.9695). Measured on a T4 with the reset (`data/benchmark/results/kaggle-fullsize/`): enwik8
0.9648 (10 KB) → 0.9925 (100 KB) → 0.9697 (500 KB) → 0.9781 (1 MB) → 0.9998 (2 MB), where brotli-11 gives 2.24 and
xz -9e 2.17. With the 64-bit range coder (2026-12-04): enwik8 on the T4 0.9219 (10 KB) → 0.9610 (100 KB) → 0.9448
(1 MB) → 0.9658 (2 MB); whole industry files (CPU, Q8) apache 0.153, facturae 0.216, UBL 0.204, syslog 0.218,
openssh 0.175. The table above is still a 10 KB-window table.

Throughput (Mamba backbone, i5-1235U laptop, measured 2026-11-10): 53.6 tok/s single-stream F32, 111-127 tok/s Q8
weight-only, 315-322 tok/s aggregate with lockstep batching (N=32 streams), 366 tok/s with `--numeric fma`.
Kaggle T4 CUDA plugin: 151 tok/s single stream, 1,117 tok/s at batch 128 (FFI level). One BPE token ≈ 3.8 bytes of
English text. Batch/archival workloads only.
Full results: `data/benchmark/results/dual-backbone-benchmark.csv`, `competitors-fullsize-2026-11-01.csv`.

## Competitive position (2026-11-10)

Honest summary of `docs/internal/research/competitive-position-2026-11-10/REPORT.md`:

- No commercial product sells neural lossless compression for text/XML/logs. The category is empty because compute
  costs more than the bytes it saves (CIDR 2026 "Waiting to Decompress": ~2x ratio for >400x cost), not because the
  technique is unknown.
- On ratio Redukt is not the leader: Nacrith (SmolLM2-135M + CM, Apache-2.0, consumer GPU with CPU fallback) reaches
  0.9389 bpb on the full enwik8; the 2026 Hutter Prize lineage (cmix + a pretrained 6M-param transformer) reaches
  0.73-0.78 bpb on enwik9 on a single CPU core at 4.5-9 KB/s, 50-90x Redukt's per-core speed.
- On cost: cmix v21 gives 1.170 bpb for ~$3/GB of spot CPU; Redukt costs ~$50-60/GB on CPU and ~$9-17/GB on a T4 for
  0.96 bpb. xz/zstd cost $0.002-0.007/GB, and the bytes Redukt saves over them are worth $0.06-0.33/GB over 7 years in
  S3 Standard. Parser-based log compressors (CLP, LogReducer, LogShrink) beat Redukt's apache figure at MB/s.
- What is unique: the packaging (single Rust binary with a ≥100M pretrained backbone decodable on CPU), the numeric
  contract declared in the header, and accepting any file type. Redukt is deterministic within a tier; the GPU plugin
  stream differs from the CPU stream (R-104 F2/F3 pending).

Roadmap consequences: `docs/ROADMAP.md` Fase 19 (R-103 GPU kernels, R-105 fast tier, metered-link segments).

## Batch (lockstep)

`--jobs N` runs N files as lockstep streams: every step advances one token in each stream and shares a single fetch of
the model weights (GEMV becomes GEMM), so aggregate throughput grows with N until the CPU is compute-bound (N~8-32).
Each `.rdkt` is byte-identical to the single-file output regardless of N.

```bash
./target/release/redukt compress --input-dir logs/ --output-dir out/ --jobs 16
./target/release/redukt decompress --input-dir out/ --output-dir restored/ --jobs 16
```

Measured aggregate throughput (12 files x 10 KB, Q8, laptop): N=1 111, N=8 266, N=32 315 tok/s (F32: 58 -> 322 tok/s).
`--quant auto` (the default) selects the weight-only Q8 profile for Mamba (+0.6% to +1.2% BPB); `--quant f32` is
recommended for batches of 16 or more files. `REDUKT_THREADS=N` sets the worker pool size. With `--backbone plugin`
the lockstep runs one FFI v2 `forward_batch` per step over per-stream device slots (R-109; validated on a T4:
batch == single sha256, 1,401 B/s aggregate at N=12 including model load).

## API

`redukt api` has byte-for-byte parity with the CLI (same backbone routing, preprocessing and profiles; verified
sha256 API == CLI). Flags: `--bind/--host`, `--port`, `--weights`, `--backbone`, `--quant`; `/v1/status` reports backbones,
profile, readable formats and version. It serves one request at a time.

## Deploy (GCP)

Reference deployment for Cloud Run (API), Cloud Batch (bulk compression) and GCE with GPU:
[`deploy/gcp/README.md`](deploy/gcp/README.md). Build the CPU image from the repo root with
`docker build -f deploy/gcp/Dockerfile -t redukt:cpu .` (the former root `Dockerfile` was removed; the canonical one is
`deploy/gcp/Dockerfile`). Verified locally (not yet on a live GCP project). The CUDA plugin and its batch interface were
validated on a Kaggle T4 (roundtrip, BPB == CPU); see [`docs/api/PLUGIN-FFI-V2.md`](docs/api/PLUGIN-FFI-V2.md).

## Requirements

- Rust 1.89+
- Mamba-130M weights (default) and RWKV-7 0.1B weights (binary routing), ~400 MB each
- 4+ GB RAM

## Benchmark Your Data

```bash
# Evaluate Redukt vs gzip-9/brotli-11 on your files (JSON report)
./target/release/redukt benchmark --input /path/to/logs/ --output report.json

# Single file, custom window size
./target/release/redukt benchmark --input mydata.log --output report.json --bytes 50000

# Full benchmark suite (Python, includes zstd-19)
pip install brotli zstandard
python scripts/benchmark-suite.py --bytes 10240
```

The `benchmark` command runs actual RDKT compression on your data and compares against gzip-9
and brotli-11 (auto-detected). Add `--verify` for roundtrip decompression check. Output: JSON
with per-file BPB (actual compressed size), compression ratio, throughput, coder efficiency,
and storage savings projection. All results are deterministic and CRC-verified. Compare against
whole-file classical output, not 10 KB windows, before drawing conclusions.

## Testing

```bash
# Unit tests (no weights needed) — 295 unit + 5 integration tests
cargo test

# End-to-end roundtrip: compress → decompress → verify byte-identical (requires weights)
cargo test --release --test roundtrip -- --ignored

# Verbose timing breakdown
./target/release/redukt compress --input data.txt --output data.rdkt --verbose
```

## Format

Output format: RDKT v5 (adds a PROFILE byte with the weight profile and the numeric contract; since R-104 the encoder
always writes v5, F32 included). The decoder accepts v2-v5.
Since 2026-12-03 (R-124) the stream is written with a 64-bit range coder, declared in PROFILE bit 7: archives are
3-5 % smaller on prose and 13-16 % smaller on logs and invoice XML (5 files measured) at no compute cost. Archives
written before that date still decode; binaries older than that date cannot read new archives. The 10 KB table
above was re-measured with it on 2026-12-04; archives are byte-identical between Windows and Linux x86-64
(enwik8 10 KB: 0.9250 bpb Q8 / 0.9219 F32).
See `docs/api/FORMAT-SPEC.md` for full specification.
Includes CRC-32 integrity verification, hyperparameter validation, and u32 overflow protection.

## License

Apache 2.0 — see [LICENSE](LICENSE) and [NOTICE](NOTICE).

## Acknowledgments

Built on [Mamba](https://github.com/state-spaces/mamba) (Albert Gu, Tri Dao; Apache 2.0 weights
`state-spaces/mamba-130m`) and [RWKV-7](https://github.com/BlinkDL/RWKV-LM) by Bo Peng (BlinkDL), licensed under
Apache 2.0. Context Mixing techniques inspired by [PAQ](http://mattmahoney.net/dc/) (Matt Mahoney, public domain).
