# Redukt Notebooks

## gpu-validation.py

Kaggle kernel script for validating the GPU backend plugin.

### Usage

```bash
# 1. Setup (one-time)
scripts/kaggle-setup.sh

# 2. Push and run on Kaggle GPU
scripts/kaggle-push.sh

# 3. Check status / download results
scripts/kaggle-status.sh --wait
```

### What it does

1. Installs Rust toolchain on Kaggle
2. Clones and builds Redukt + GPU plugin
3. Downloads Mamba-130M weights
4. Runs CPU baseline benchmark (9 files x 10KB)
5. Tests GPU plugin loading
6. Verifies determinism (2 identical runs)
7. Verifies roundtrip (compress -> decompress -> diff)
8. Saves results to `/kaggle/working/`

## Fase 21 kernels (2026-12-03)

| Kernel | What it measures | State |
|---|---|---|
| `fase21-host-split.py` | R-117: where one token-stream goes on the T4 tier (lockstep wall split, host sub-phases, device call vs logits copy, kernels vs device-to-host copy), N = 12 / 32 / 128, compress and decompress | pushed 2026-12-03 (version 1, commit 5c4fa90, i.e. the 32-bit coder: the host split does not depend on it); ran on 2026-12-03 after hours in Kaggle's GPU queue (56.6 min); results in `fase21-host-split-t4/run-1` |
| `two-level-head.py` | R-117: extra bits of a two-level output head (K = 224) distilled on the frozen Mamba-130M, with a bootstrap interval; `SMOKE=1` runs the logic on a random tiny model | version 1 failed on 2026-12-03 (GPU out of memory: 16 windows of 4,096 tokens per batch in the reference Mamba scan); version 2 (2 windows per batch) ran the same day (45 min); results in `two-level-head/run-1` |

## Kernels of 2026-12-04

| Kernel | What it measures | State |
|---|---|---|
| `r124-linux-gate.py` (CPU) | cross-OS gate for the 64-bit coder and the R-118 host kernels: tests, goldens, enwik8 10 KB / 100 KB sha256 against the Windows values, scalar tier, a Windows archive decoded on Linux | three runs (ecd8bdd, f988839, 8d5a067); run 3 passes 17/17; results in `linux-gate-r124/` |
| `fase21-host-split.py` version 2 | the run-1 configurations at commit ecd8bdd (after R-118) and the enwik8 scale curve through the plugin with the 64-bit coder | ran on 2026-12-04 (216.5 min, most of it the curve); results in `fase21-host-split-t4/run-2` |
| `fase21-host-split.py` version 3 | the host-split runs at commit 1b8fbe2 (sparse CM buffers), no curve (`RUN_CURVE=1` re-enables it) | ran on 2026-12-04 (47 min); results in `fase21-host-split-t4/run-3` |
| `gpu-ceiling-probe.py` | PyTorch on the T4, no Redukt binary: tok/s of Mamba-130M step and prefill with the probability pipeline on the device (fp32 / fp16), bits lost by fp16, determinism across batch shapes and between prefill and step | ran on 2026-12-04 (8 min, after ~5 h in the queue); results in `gpu-ceiling-probe/run-1` |
| `rwkv4-ceiling-probe.py` | the same probe with RWKV-4 Pile 169M (vector state, 13x less state per stream than Mamba-130M): bpb with and without reset, step tok/s up to N=8192, determinism | ran on 2026-12-04 (9 min, version 2; version 1 loaded the wrong weights file); results in `rwkv4-ceiling-probe/run-2` |
| `exact-integer-probe.py` | Fase 22 gate 1 (R-126): RWKV-4 169M with products on integer operands exact in fp32 and an integer probability pipeline; bpb lost, identity of the coder integers across batch shapes, rows and GPU / CPU, tok/s | ratio and batch-shape identity measured on the laptop (`exact-integer-probe/local`); version 2 ran on 2026-12-05 (17 min, `exact-integer-probe/run-1`: W8 A12 -0.06 %, identical across shapes, GPU != CPU with library exp / sigmoid / layer norm); version 3 (portable engine, `VARIANTS` with `:p`) ran the same day (25 min, `run-2`: -0.05 % bpb, GPU == CPU 100 %) |
| `kernel-ceiling-probe.py` | Fase 22 gates 2 and 3 (R-127, R-128), no model: `cublasGemmEx` products with integer operands (fp16 -> fp32, int8 -> int32 / fp32) against int64, six fused CUDA kernels for the work between the products of a layer (bit for bit against PyTorch operations), division-free pipeline kernels; tok/s-equivalent of the sum of parts | versions 2 and 3 ran on 2026-12-05 (0.5 and 1.3 min; `kernel-ceiling-probe/run-1`, `run-2`): sustained synthetic step 40,252 tok/s = $0.47/GB, gate 3 not met, Fase 22 stopped |
| `short-message-bench.py` (CPU) | the 480 short messages of R-113 with the 64-bit coder (commit ecd8bdd) | ran (22 min); results in `short-message-bench/run-2` |

Results go to `data/benchmark/results/fase21-host-split-t4/run-1` and `data/benchmark/results/two-level-head/run-1`
(`docs/internal/research/fase21-r117-part2-2026-12-03.md`, sections 3 and 4).

## Kaggle account clean-up (2026-11-16)

The owner asked to remove the kernels from Kaggle. Checked before deleting: the code of every kernel against this
directory, and every result file (CSV, logs, reports) against `data/benchmark/results/`.

| Kernel | Code on Kaggle vs this repo | Kept from its output | Kaggle |
|---|---|---|---|
| `redukt-gpu-fullsize-bench` | identical | results in `kaggle-fullsize/` (tracked); two Linux archives in `data/test-fixtures/linux-x86_64/` | deleted |
| `redukt-gpu-fullsize-bench-b` | identical | results in `kaggle-fullsize/` (tracked) | deleted |
| `short-message-bench` | identical | results in `short-message-bench/run-1` | deleted |
| `reset-period-sweep` | identical | results in `reset-period-sweep/run-1` | deleted |
| `log-specialist-train` | one line older than the repo (`.contiguous()` fix) | results in `log-specialist/run-1`; the four trained models (`lstm-xs/s/m.pt`, `tf-s.pt`, 22 MB) downloaded to `log-specialist/run-1/models/` (gitignored, laptop only) | deleted |
| `small-backbone-probe` | one line differs (last run defaulted `PROBE_ONLY` to `l3tc`) | results in `small-backbone-probe/` | deleted |
| `redukt-gpu-cuda-test` | one line older (reference bpb before R-108) | results in `kaggle-cuda/` | deleted |
| `mambabyte-50m-validation` | two leading `# %% [code]` markers | log in `mambabyte-50m-v4/`; no output files | deleted |
| `strata-ladder` | identical | integer weights tracked in `weights/strata/` (see `weights/MANIFEST.md`) | **kept**: its output is the only copy of the training checkpoints `ckpt.pt` outside the laptop |

Not kept anywhere else (regenerable from public corpora with these scripts): the working directories of the runs
(repository clones, downloaded corpora, cut messages, the 128 batch archives of `-bench-b`, third-party L3TC
checkpoints).

The raw kernel logs (`*.log`) are gitignored: they exist only on the laptop, next to the tracked CSV and report
files of each run.
