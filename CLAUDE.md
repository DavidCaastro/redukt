# CLAUDE.md — Redukt

> Authority for engineering decisions in this repository.
> Maximum reasoning (ultrathink) for all analysis and deliverables.

---

## Identity

Redukt: neural compression engine.
Hybrid CM (5 models + adaptive SGD mixer) + RWKV-7/Mamba (pretrained) + arithmetic coding.
CPU-only, zero external dependencies, single Rust binary.

Origin: extracted from original research project.
Purpose: production-grade compression product for batch workloads where bytes are expensive
(hot object storage, metered links, regulated retention). Deep/cold archive is NOT a target.

## Commercial Target (2026-11-10)

Viability metric: compute cost per raw GB must be below the client's cumulative saving over its
retention horizon (model: `scripts/breakeven.py`). Reference thresholds (7 years, spot compute):
<= $0.33/GB for text in hot object storage (enwik8-like), <= $0.12/GB for e-invoice XML,
<= $0.06/GB for logs. Bytes saved in cold/deep archive ($0.001/GB-month) are worth ~0.
Measured status (2026-11-10): CPU lockstep ~1,180 B/s on 12 vCPU = $50-60/GB (spot) / ~$19 (dedicated);
GPU T4 batch N=128 ~4.2 KB/s = $9-17/GB. Gap to threshold: 30x-500x.
Kaggle re-measurement (2026-11-10, `data/benchmark/results/kaggle-fullsize/README.md`): 4-vCPU Xeon lockstep Q8 69 B/s per vCPU
= $56/GB (c7i spot); T4 through the CLI was single-stream only (405 B/s = $169/GB) until R-109 wired the FFI v2
slot batch into the lockstep: T4 CLI jobs=12 = 1,401 B/s incl. model load (~$49/GB at g4dn spot).
CLI batch scaling measured 2026-11-11 (`kaggle-fullsize/run-e-batch`): N=12/32/64/128 = 530/573/582/559 tok/s
(1.8-2.1 KB/s) = **$33-38/GB spot, $70-81 on-demand**; flat from N=12 and half the FFI harness (1,117 tok/s), so
the $9-17/GB FFI figure is NOT reachable through the product until the host pipeline is fixed (R-110).
Admitted paths to close it (every new phase must justify itself against one of them):
1. GPU kernels at cuBLAS/tensor-core efficiency. The binding T4 limit at N=128 is recurrent-state traffic (~4.8 MB per
   token and stream in F32, ~55k tok/s ceiling), not the 65 TFLOPS: the plugin's 1,117 tok/s is ~2% of that ceiling and
   the realistic headroom with kernels at 30-50% of roofline is 15-25x (not 60x). Reaches the text threshold, not logs.
   Precondition (R-110, measured 2026-11-11): through the CLI every token-stream costs ~1.75 ms regardless of N
   (FFI alone 0.90 ms); the ~0.85 ms around the device call (50,280 F32 logits copied to the host + CDF/CM/coder
   on 4 vCPU; split not yet measured) caps the product at ~1,150 tok/s (~$17/GB) even with an infinitely fast
   forward. Fix the host pipeline (CDF on device, pinned transfer, more host vCPU) before any kernel work.
2. Fast tier: 3-30M-param backbone + CM recipe (R-105). External references, correctly attributed: L3TC-3.2M 1.105 bpb
   enwik8 at 2.5 MB/s on an A100; L3TC-200K 1.404 bpb at 11-27 KB/s on an iPhone CPU; Hutter 2026 lineage (cmix + 6M
   pretrained transformer) 0.78 bpb enwik9 at 7.5 KB/s on one CPU core. Gate = KB/s per vCPU vs R* (`breakeven.py`).
   Measured 2026-11-11 (`docs/internal/research/small-backbone-probe-2026-11-11.md`, backbone-only bpb, Kaggle T4):
   NO published smaller backbone keeps the ratio. Pythia 14M/31M/70M (same tokenizer and corpus as Mamba-130M):
   enwik8 500 KB 1.45/1.28/1.19 bpb vs 0.94, and they lose to brotli/xz on XML and logs. L3TC 200K-12M match
   Mamba only on enwik8, their TRAINING file (3.2M: 1.04-1.10); on unseen enwik9 1.46 (+46%), on XML/logs
   4.3-7.3 bpb; the L3TC repo has no license. Never cite "L3TC-3.2M 1.105 bpb" as general evidence. Cheapest
   candidate (L3TC-200K, 72x cheaper per byte) projects to ~$0.77/GB vs $0.18/GB of value. The fast tier is
   therefore only viable as a domain specialist trained by us on real client-like corpora (open question:
   generalization to unseen systems, not size). SmolLM2-135M beats Mamba-130M at equal cost on text (-5..-11%)
   and XML (-19..-21%), loses on logs (+3..+8%). Side finding: halving the reset period (4096 -> 2048 tokens)
   costs 18-75% bpb on XML/logs but 1.5-3% on text -> measure 8192 / overlapped reset on industry files.
   Step 2 measured the same day (`docs/internal/research/log-specialist-2026-11-11.md`): byte-level specialists
   (0.28M-3.6M) trained by us on 11 Loghub systems give 4.0-9.2 bpb on 5 UNSEEN systems (11-38x worse than xz);
   with online adaptation 0.452 mean vs 0.295 best classical vs 0.202 Mamba-130M. Logs cap the value at
   ~$0.07/GB anyway. **Path 2 is closed (NO-GO) in both variants.**
3. Segments where bytes are expensive to move or retention is regulated (satellite/IoT links,
   egress, compliance), where the threshold is far lower than storage savings.
   Quantified 2026-11-11 (`docs/internal/research/path3-expensive-bytes-2026-11-11.md`; reseller prices):
   Iridium SBD $0.79-3.15M/GB, IMT $300-500K, Certus 100 / BGAN $3.5-15K — the ONLY segment worth more than the
   compute; cellular IoT $28-210, Starlink maritime $1-6 and cloud egress $0.05-0.12 are not viable. Short
   messages (480 real messages of 128-2048 B, CPU path, roundtrip 24/24): `.azth` is 41-53% smaller than
   brotli -11 (30/30 cells); vs zstd -19 with a domain dictionary it wins 16/30 (all text, everything at 2 KB)
   and loses on short log/JSON messages because of the 19-byte header (payload alone wins 24/30, -26..-42%).
   Re-measured 2026-12-04 with the 64-bit coder (`short-message-bench/run-2`, roundtrip 24/24): archives 5-8 %
   smaller on average, -38..-62 % against brotli (30/30), **20/30 against zstd + dictionary, payload 27/30**;
   E3 not re-run (its ratios move by the same 6-14 %, conclusions unchanged — DERIVED).
   Viable WITH CONDITIONS: compact message framing (R-114), the sender terminal must run a 130 MB model and
   ARM <-> x86 determinism (R-115, reactivates R-104 F2), unverified market size (R-116), text-like traffic.
   R-116 desk research 2026-11-15 (`docs/internal/research/r116-path3-market-2026-11-15.md`, third-party figures
   REPORTED): NOT validated and pointing against. Iridium IoT: 2.16M subscribers at $7.63 per month ARPU (falling),
   about $198M per year of airtime in total; a typical device moves kilobytes per month of hand-packed binary
   telemetry. Direct-to-cell (T-Satellite ~$10 per month, Apple free) makes human off-grid texting flat-rate: the
   free-text traffic where Mamba wins leaves the byte-priced links; NB-IoT NTN is $0.01-0.05 per KB, still far
   above compute, but it is machine traffic (no advantage, E3 / E3b). Illustrative prize: a few $M per year at
   100 % adoption. Sailing e-mail compression (XGate, OCENS, PredictMail) is a paying but occupied niche. Corpus
   and integrator conversation still undone. Do not write path-3 code (R-114, R-115) without that conversation.
**Verdict of Fase 20 (2026-11-11): Redukt is NOT viable as a storage-saving product** (cost 100-170x the value;
paths 1 and 2 closed by measurement). The only candidate segment is narrowband satellite messaging. Do not
start storage-oriented optimization work (kernels, quantization, fast tier) without new evidence.
**Fase 21 (opened 2026-12-03 as a plan, nothing measured; `docs/internal/research/cost-wall-plan-2026-12-03.md`,
ROADMAP Fase 21, R-117 to R-123):** the owner asked for a route through the cost wall. New evidence: (1) CODE — per
token and stream the host runs 15-20 passes over the 50,280-entry vocabulary, two of them full softmaxes
(`lockstep.rs:312-316`, `cm_ensemble.rs:68-106`, `codec.rs:785-798`), about $5/GB of host alone (DERIVED);
(2) REPORTED — ts_zip (RWKV 169M) at 1 MB/s on an RTX 4090 = $0.04-0.13/GB at 2026 rental prices, ~500x Redukt's
CLI on a T4. Path 1 is reopened in a different order: R-117 measure (host split, CM ablation, top-k / two-level
head loss) -> R-118 no duplicate softmax -> R-119 device-side CM mix + softmax + CDF (absorbs R-110) -> R-120
prefill encoding of 4096-token segments -> R-121 decode kernels -> R-122 distilled factorized output head (only
if <= +5 % bpb) -> R-123 head-to-head with ts_zip and paq8px. Only R-117 is unconditional; stop rule: if CLI
tok/s stay flat with N after R-119, the phase stops. Text only (E2 holds outside prose); the Fase 20 verdict
stands until these gates are measured, and market size is not addressed (net ~$0.10-0.18/GB of text over 7 years
at $0.15/GB).
**R-117 local baseline, MEASURED 2026-12-03** (`docs/internal/research/fase21-baseline-2026-12-03.md`,
`data/benchmark/results/cm-ablation-2026-12-03/`; i5-1235U thermally limited, Mamba-130M Q8, ideal code lengths
for the ablation): host thread time per token-stream 1.57 ms (1 stream) / 2.93 ms (12 streams); the two full
softmaxes (`cdf` + `softmax`) are 64-77 % of it, the range coder 0.05 %. **On the CPU tier the host is not the
wall**: Phase A is 6.6-9.9 % of lockstep wall-clock, so host work only pays on the GPU tier. CM value: prose
+0.6..+1.5 % without it (nothing at 10 KB), apache +8.2 % (ngram), facturae **+76.7 %** (match model alone +44 %);
run, word and segment models buy nothing on any of 5 files. Top-K logits with a flat tail: K=4096 <= +0.5 %,
K=1024 +0.8..+1.6 %, K=256 +2.6..+7.9 %. **Finding (-> R-124, proposed): the range coder loses 0.07-0.12 bits per
token** (`u32` range in [2^24, 2^32) against a 2^24 CDF total): archives are +3.3..+3.6 % over the ideal length on
prose and **+17..+22 % on facturae and apache**; a 64-bit range would recover it at zero compute, but it changes
the coded stream (format decision). **R-124 DONE 2026-12-03 (owner approved the format change;
`docs/internal/research/fase21-r124-wide-coder-2026-12-03.md`, `data/benchmark/results/range-coder-r124-2026-12-03/`):**
PROFILE bit 7 = WIDE_CODER; every encoder (CLI single, lockstep batch, plugin path, `redukt api`) now writes a
64-bit range coder (`domain/coder.rs`: `CoderKind`, `StreamEncoder` / `StreamDecoder`) with a CDF total of 2^28,
and every decoder takes the coder from the header (older archives, bit 7 clear, still decode with the 32-bit
coder). Real archives, MEASURED (Q8, roundtrip 5/5, batch == single): enwik8 10 KB 1,241 -> **1,184 B** (-4.6 %),
enwik8 100 KB 12,737 -> **12,334 B** (-3.2 %), dickens 100 KB 13,377 -> 12,924 B (-3.4 %), facturae 39 KB 1,224 ->
**1,063 B (-13.2 %)**, apache 50 KB 1,273 -> **1,065 B (-16.3 %)**; the stream is within +0.11 % of the ideal
length on all of them. The CDF total was chosen by a measured sweep (2^24..2^30): larger totals help cheap tokens
(2^24 costs +0.7..+0.9 % on logs / XML) and penalize mispredicted ones (2^30 costs +0.05..+0.10 % on prose); 2^28
is within 0.06 % of the best on every file. `compress --coder 32` (single file) reproduces pre-R-124 archives byte
for byte. **Closed 2026-12-04** (`docs/internal/research/fase21-r118-host-kernels-2026-12-04.md`): Windows == Linux
MEASURED on Kaggle (Linux x86-64, Xeon with AVX2; enwik8 10 KB Q8 / F32 and 100 KB Q8 with the Windows sha256,
goldens reproduced, scalar tier identical, a Windows archive decoded on Linux; 17/17, `linux-gate-r124/`), and the
reference tables re-measured (12 files at 10 KB, five whole industry files, 480 short messages, the T4 enwik8
curve); the GPU plugin path passes batch == single and roundtrip 128/128 with the new coder. `sao` is the one measured file where the 64-bit coder is worse (+0.83 %).
PROFILE has no reserved bit left. It is ratio at zero compute and does not change the Fase 20 verdict. **R-117 host split on the T4, MEASURED
2026-12-03** (Kaggle, `fase21-r117-part2-2026-12-03.md` section 3, `data/benchmark/results/fase21-host-split-t4/run-1/`;
plugin F32, 4 vCPU, one run per configuration): per token-stream at N=128, **1.789 ms = host Phase A 0.742 (41.5 %)
+ GPU kernels 0.858 (48 %) + device-to-host copy 0.047 + host copy of the logits 0.041 + other 0.102**; 559 tok/s.
The transfers are 5 % (not the problem R-110 assumed); the host wall is compute (two softmaxes = 74 % of 2.91 ms of
thread time, on 2 physical cores); **the kernels cost the same per row at N = 12 / 32 / 128 (0.98 / 0.79 / 0.86 ms)**,
which is why tok/s are flat with N. Ceilings, each alone (DERIVED): R-118 1.14x, R-119 perfect 1.71x (955 tok/s),
infinitely fast kernels 1.92x, R-119 perfect + 10x kernels 6.5x. **The measurements predict that the phase's stop
rule fires after R-119 alone** (the product would sit on the flat per-row kernel cost): evaluate it after R-119 +
R-121 together or stop — owner's decision, not taken. **R-117 two-level head, MEASURED 2026-12-03: gate NOT met**
(section 4, `data/benchmark/results/two-level-head/run-1/`; K = 224, exact level 2, level 1 distilled on the frozen
backbone, 1.49 M tokens of enwik9, backbone-only code lengths): best variant (k-means clusters + 1,024-unit layer,
24-30x fewer head multiply-adds) **+12.7 % on enwik8, +13.2 % on unseen enwik9, +28 % on dickens, 2.3-5.6x the bits
on invoice XML and logs**; the cheap linear variant (112-126x fewer) +27 % on enwik8. R-122 (condition <= +5 %)
has no support and stays closed unless a different design (joint backbone training, more data, larger K — not
run) shows the loss. R-117 is done. **R-118 DONE 2026-12-04 in its identical-output form**
(`fase21-r118-host-kernels-2026-12-04.md`, `data/benchmark/results/reference-tables-r124-2026-12-04/`): the f64
exponential of the CDF and the f32 exponential of the CM softmax run in AVX2 with bit-identical results
(`NumericContract::exp_shifted_into`, `tensor::exp_shifted_ps`), the CDF is built straight from the exponentials
(`Cdf::from_exps_total`, AVX2 quantization, no per-token vectors). Host thread time per token-stream, MEASURED on
the laptop: **1.49 -> 0.92 ms with 1 stream, 2.93 -> 1.59 ms with 12**; same sha256 before / after, batch ==
single, SIMD == scalar, Windows == Linux. One softmax could NOT be removed without changing the stream (f64 for
the CDF, f32 for the CM), and three sequential 50,280-term sums remain (~0.15 ms). On CPU it is worth 3-4 % of
wall-clock at most (Phase A 6.6 % -> 4.7 %). AVX2 gathers measured no faster than scalar table loads. With 12
streams the CM buffers (biases + combine + update, 0.89 ms) now cost more than the two softmaxes (0.70 ms): the
next identical-output candidate, not done. **On the T4 (MEASURED, Kaggle, `fase21-host-split-t4/run-2/`, one run):
N=128 559 -> 654 tok/s (1.17x), decompress 574 -> 692; per token-stream 1.789 -> 1.528 ms = host Phase A 0.440
(29 %, was 0.742) + GPU kernels 0.901 (59 %) + copies 0.088 + other 0.100**; the kernel time moves 5-17 % between
sessions, the size of the effect. The CPU tier on the same host did not move. About $28-32 per raw GB (DERIVED):
the verdict stands. **Second step the same day (1b8fbe2): sparse CM buffers** — the CM models list the entries
they write (`compute_bias_sparse`), `AdaptiveMixer::combine_sparse` / `update_sparse` skip the zero terms with an
explicit `+ 0.0` so every sum stays bit-identical; host 1.67 -> 1.02 ms with 12 streams on the laptop, same
sha256 on the 12 reference files. **T4 after both steps (MEASURED, `run-3/`): N=128 695 tok/s (559 at the start
of the day, 1.24x), decompress 753 (1.31x); host 25 %, kernels 62 %; the two softmaxes are 76 % of the host**
and cannot be merged without changing the stream. **R-119 perfect is now worth at most 1.33x (was 1.71x)**. The
owner delegated the decisions on 2026-12-04; taken: measure the GPU ceiling (`notebooks/gpu-ceiling-probe.py`)
before building R-119 / R-120 / R-121. **Ceiling probe, MEASURED 2026-12-04** (section 8 of the same document,
`data/benchmark/results/gpu-ceiling-probe/run-1/`; PyTorch library kernels on the T4, pipeline on the device, no
CM, one run): fp16 matrix products with an fp32 scan lose 0.000 % bpb (full fp16 yields NaN); **best valid point
4,999 tok/s in step mode at N=2048 = $3.77 per raw GB** (fp32 3,801 = $4.96), 4.7x the plugin's kernels per row;
the integers the coder would see are identical run to run and inside a fixed batch shape but **differ across
batch shapes and between prefill and step** (R-120 is not possible with library kernels); no prefill timing of a
numerically valid variant exists (out of memory). The text threshold needs 57,000 tok/s on a T4, which is the
card's state-traffic bound. **Decision under the delegation: R-119 / R-120 / R-121 are not built; the build part
of Fase 21 stops; the Fase 20 verdict stands with a measurement of our own.** Reversible by the owner; a larger
card is not measured.
**Fase 22 (opened 2026-12-05; `docs/internal/research/fase22-gpu-native-engine-2026-12-05.md`, ROADMAP Fase 22,
R-125 to R-130):** the owner asked to rebuild the product from scratch with what was learned (GPU-native, CPU /
edge not required) until a viable cost / benefit point is found, **with no hidden costs: laptop and free Kaggle
quota only, no cloud deployments, no rented hardware without explicit approval**. Design derived from the
measurements: vector recurrent state, independent segments (all parallelism is across segments; decoding inside
a segment is sequential by definition), coder integers exact by construction, pretrained weights before any
training. **R-125 MEASURED 2026-12-04** (`data/benchmark/results/rwkv4-ceiling-probe/run-2/`, T4, one run, same
harness and segments as the Mamba ceiling probe): RWKV-4 Pile 169M (Apache-2.0; 46K floats of state per stream
against Mamba's 590K) gives **1.0199 bpb on enwik8 (+10.3 % vs Mamba-130M), +0.6 % without reset (no collapse),
19,772 tok/s with fp16 products = $0.95 per raw GB** (Mamba $3.77), saturated from N=512; layers 62 %, head 17 %,
softmax + CDF 21 %; coder integers still depend on batch shape and row. 2.9x from the text threshold (57,000
tok/s on a T4). **R-126, laptop part MEASURED 2026-12-05**
(`data/benchmark/results/exact-integer-probe/local/`, CPU, 30 KB of enwik8): matrix products on integer operands
(W8 per row x A-bit activations) run in fp32 split into column chunks with every partial sum provably below 2^24,
plus an integer probability pipeline (fixed-point logits, table exp, int64): the pipeline costs 0.000 %, **W8 A12
+0.10 % bpb and W8 A10 +0.80 %** when activations are clipped at the calibration maximum (A8 +8.8 %; clipping at
the 0.9999 quantile costs +2.2..+3.9 % at any width), and **the coder integers are identical across batch shapes,
rows and neighbours** (fp32: 12.5 %). The **portable engine** (`PortableEngine`, same script; `local/run-4-portable-engine.txt`)
removes the last library floating point (`exp` / `sigmoid` as a Horner polynomial of single IEEE operations with
the power of two written through the exponent bits, layer-norm statistics from int64 sums): **W8 A12 +0.08 %**,
W8 A10 +0.95 %; with scales calibrated on enwik8 and scored on `dickens`, +0.42 %. **R-127, ratio part MEASURED**: a division-free pipeline (frequency = table value + 1, total =
their sum, two-level decoder search) costs **-0.004 %**; its criterion was amended (the head is 29.6 % of a
step's multiply-adds, so "head + pipeline <= 15 %" was unreachable; now: pipeline <= 0.00175 ms per row and step).
**R-126 on the T4, MEASURED 2026-12-05** (`exact-integer-probe/run-1/`, 359 KB of enwik8, one run): fp32
1.01988 bpb; exact W8 A12 **-0.06 %** (A10 +0.66 %, A8 +9.6 %); exact engines 100 % identical across N = 1 / 8 /
128, rows and neighbours (fp32 4-8 %); **GPU against CPU only 3-18 % identical for the exact engine** — the
products are exact, the library `exp`, `sigmoid` and layer norm are not, so the portable engine is mandatory. **Portable engine on the T4
(`run-2/`): W8 A12 -0.05 % bpb and 100 % identical integers between the T4 and the CPU, across batch shapes, rows
and neighbours (R-126 DONE, criterion met); 3,944-5,405 tok/s as PyTorch operations**; as PyTorch operations the exact engine runs at 5,177-6,982
tok/s ($2.70-3.64 per raw GB; fp32 9,677 in the same run). 10-bit activations into the head only (one exact
chunk) cost +0.16 % in total (laptop). **R-127 and R-128, MEASURED 2026-12-05
(`notebooks/kernel-ceiling-probe.py`, `data/benchmark/results/kernel-ceiling-probe/run-2/`, T4, no model, random
data with the real shapes; `run-1/` has a void fp16 reference):** exact products exist in cuBLAS at tensor-core
speed (`cublasGemmEx` fp16 operands with fp32 accumulation 31-42 TFLOPS on the layer shapes, int8 with int32
accumulation 41-70, both equal to int64; column chunks through the library cost 10x; the head runs at 12-13
TFLOPS and int8 -> int32 refuses it); six fused CUDA kernels for the work between the products of a layer are
bit for bit identical to the PyTorch operations and 19x faster; the division-free pipeline kernels cost 0.00185
ms per row (6 % over the amended criterion). **A synthetic exact step run back to back for 20 s gives 40,252
tok/s = $0.468 per raw GB against the 57,000 tok/s of the text threshold; the card is power-capped (1,485 ->
1,260 MHz) and not even the non-exact fp16 product reaches the threshold in bursts (51,985). Gate 3 NOT met: the
stop rule fired, Fase 22 is STOPPED, R-129 and R-130 are not built, and the Fase 20 verdict stands.** Cost on the
same T4: $28-32 (product) -> $3.77 -> $0.95 -> $0.47. Reusable: the portable arithmetic (identical integers on
GPU and CPU for any batch at no ratio cost) and the probes. Plain summary of the position after the stop (what the product does, distance to brotli, neural
alternatives; nothing new measured): `docs/internal/research/position-after-fase22-2026-12-05.md`. Owner's decisions, none taken: a paid measurement
on a larger card, market validation first (ts_zip, REPORTED from its page on 2026-12-05, already offers RWKV 169M
at up to 1 MB/s on an RTX 4090 with output that "does not depend on the exact GPU or CPU model"), or closing the
storage line. Do not start engine work without one of them. Stop rule: above $0.33/GB on a T4 after R-126 + R-128 -> stop. The value side is unchanged (prose only,
market not validated, ts_zip REPORTED near the same point). **Fase 23 (opened 2026-12-05; `docs/internal/research/fase23-analytic-byproducts-2026-12-05.md`, ROADMAP Fase 23,
R-131 to R-135):** the owner dropped the commercial storage goal and asked for the value the compression pass can
give to analytics and AI / ML: surprisal per token / line / segment, token ids, segment embeddings, independent
segments with an index, reproducible synthetic text, an inference digest and conditional code lengths, all
selected at run time. Rules: no change to the RDKT format or to any archive byte, $0, and it does not change the
Fase 20 verdict (every by-product costs one model pass).
Stop rule: read since 2026-12-04 as "evaluate after R-119 + R-121" (the author's
reading of the owner's "proceed with everything"; the owner can correct it). Tools: `compress` /
`decompress --input-dir` print a "host phases" line; `redukt cm-ablate --input F [--bytes N]` scores full /
backbone-only / leave-one-out / top-K in one backbone pass, codes the real stream with the 32-bit coder, the
64-bit coder on the old CDF and the product coder, and scores CDF totals 2^25..2^30 (evaluation only).
The metric is cost per GB (throughput per vCPU or per GPU-hour), NOT throughput per machine.
Competitive reference (2026-11-10, `docs/internal/research/competitive-position-2026-11-10/REPORT.md`): no
commercial neural lossless compressor exists for text/XML/logs (the category is empty for cost reasons, CIDR 2026
"Waiting to Decompress");
Nacrith 0.9389 bpb on full enwik8 (GPU, CPU fallback, binaries via LZMA); cmix v21 1.170 bpb at ~$3/GB; Hutter 2026
lineage 0.73-0.78 bpb enwik9 at 4.5-9 KB/s single core (~$0.65-1.07/GB); xz/zstd $0.002-0.007/GB. Redukt is unique only
in packaging (single zero-dep binary, CPU-decodable 130M backbone) and in the header-declared numeric contract.
Market update 2026-11-15 (`docs/internal/research/market-position-2026-11-15.md`, web search, third-party figures
REPORTED and not reproduced): the category is still empty; ts_zip (RWKV 169M) 1.084 bpb enwik9 at up to 1 MB/s on
an RTX 4090; CLP (open source, Uber) ~2.2x zstd on logs with search; OpenZL (Meta) beats xz / zstd on structured
data at hundreds of MB/s; no language-model compressor found for narrowband satellite messaging. Redukt is level
with the neural text compressors in ratio and has no product advantage outside natural-language text.

## Portability Principle (hardware-agnostic by design)

The product must be demonstrable on CPU and on any accelerator (GPU today, TPU/NPU/other tomorrow)
through the same format and the same CLI/API. The goal is to find the best operating point per
deployment, never to discard a technology. Rules:
- CPU is the reference implementation: always functional, always able to decode anything produced
  anywhere. An accelerator is an addition (plugin, FFI v1/v2), never a replacement or a dependency.
- Any new architecture plugs in via the `Backbone` trait or the plugin ABI (docs/api/PLUGIN-FFI-V2.md)
  without touching the core; it must pass the same gates (roundtrip + CRC, BPB vs CPU reference,
  determinism within its own tier, batch == single).
- Numeric tiers are declared in the AZTH header (PROFILE: quant + numeric contract) so that
  encoder/decoder mismatches fail early; bit-identity across tiers is a goal (R-104), not a
  precondition for shipping a new tier.
- Optimizations are evaluated per architecture: a lever that is useless on one (e.g. Q6 on a
  compute-bound CPU) may be the right one on another. Document the operating point, keep the option.
- Deployment artifacts (deploy/) must stay buildable for every supported target (CPU image, CUDA
  image, future accelerators) from the same source tree.

## Product Scope

This repo is COMPRESSION ONLY. No chat, no generation, no QA, no probes.
Commands: compress, decompress, hybrid-eval, baseline, cm-eval, cm-ablate (evaluation), api.

## Architecture

`Domain <- Application <- Infrastructure` (dependency rule).

```
Bytes -> RWKV-7(pretrained) + TokenNgram + BiasHead -> AdaptiveMixer -> RangeEncoder -> RDKT
RDKT -> RangeDecoder + identical model -> original bytes (lossless, deterministic)
```

### Format name (2026-11-16): RDKT, formerly AZTH
The archive format is **RDKT** (extension `.rdkt`, magic `RDKT`); AZTH / `.azth` was the working name. Only the
four magic bytes changed: RDKT starts at v5 with the AZTH v5 layout, the encoder always writes `RDKT\x05`, the
decoder still reads legacy `AZTH` v2-v5 and `.azth` files. `.rdk` was avoided (commercial robot-simulation
station files). Every archive sha256 changed with the magic; hashes and the name AZTH in sections and
documents dated before 2026-11-16 refer to the old magic (bytes 4 onward are identical). Strata amendment 9.

### Legacy AZTH Format (v4 — F32 profile; v5 adds PROFILE, see below)
```
MAGIC:       8B  "AZTH\x04\x00\x00\x00"
TOTAL_BYTES: 4B  LE (original size, validated ≤ u32::MAX)
FLAGS:       1B  (0x01=HP, 0x02=emb, 0x04=E8E9, 0x08=shuffle, 0x10=delta, 0x20=skip, 0x40=backbone)
[BIAS_LR]:   4B  LE f32 (only if FLAGS & 0x01)
[NGRAM_SCALE]:4B  LE f32 (only if FLAGS & 0x01)
[MIX_ETA]:   4B  LE f32 (only if FLAGS & 0x01)
[EMB_METHOD]:1B  (only if FLAGS & 0x02; 0=none,1=center,2=norm,3=spread)
[EMB_ALPHA]: 4B  LE f32 (only if FLAGS & 0x02)
[BACKBONE]:  1B  (only if FLAGS & 0x40; 0=RWKV, 1=Mamba)
STREAM:      var (arithmetic coded probability stream)
CRC32:       4B  LE (CRC-32 IEEE of original data)
```

Header: 13B (defaults) up to 34B (all flags). v3 was 28B (fixed).
TOKEN_COUNT removed in v4 — decoder terminates by byte count.
Decompression requires IDENTICAL model + weights.
CRC-32 verified on decompression (v3+). Decoder accepts legacy AZTH v2 to v5 and RDKT v5 (the encoder always
writes RDKT v5, see below).
Max file size: ~4 GB (u32 TOTAL_BYTES). Validated at compression time.

### RDKT v5 = AZTH Format v5 (weight profile + numeric contract — R-098, R-104; current)
v4 plus one PROFILE byte right after FLAGS. Authoritative layout: `docs/api/FORMAT-SPEC.md`.
```
MAGIC:       8B  "RDKT\x05\x00\x00\x00" (legacy: "AZTH\x05...")
TOTAL_BYTES: 4B  LE
FLAGS:       1B  (same bits as v4)
PROFILE:     1B  (bits 0-3 QUANT: 0=F32, 1=Q8, 2=Q6 reserved;
                  bits 4-5 NUMERIC_CONTRACT: 0=legacy libm, 1=fmath-v1, 2=fma-v1, 3=error before model load;
                  bit 6 RESET_PERIOD -> 1 B RESET_LOG2 follows (R-108);
                  bit 7 WIDE_CODER (R-124): 1 = 64-bit range coder, CDF total 2^28 (always written);
                  0 = 32-bit range coder, CDF total 2^24 (archives before 2026-12-03))
[optional blocks as v4]  STREAM  CRC32 (4B)
```
Header: 14B up to 36B. R-108 (2026-11-10): PROFILE bit 6 = RESET_PERIOD, followed by 1 B RESET_LOG2 (8..=20); the
Mamba family and the GPU plugin (same Mamba-130M) write it by default (12 = 4096 forwards: PROFILE 0x50 F32 /
0x51 Q8; plugin 0x50), `--reset-every 0` omits it, RWKV never. Decoder applies the period from the header;
pre-R-108 decoders reject it up front. R-124 (2026-12-03): bit 7 is always set, so default archives carry
PROFILE 0xD0 (F32) / 0xD1 (Q8), 0xE0 / 0xE1 with `--numeric fma`, RWKV 0x90; pre-R-124 decoders reject them up
front ("reserved bits"). `compress --coder 32` writes the old bytes (0x50 / 0x51).
Since R-104 F1 (51dafd9) the encoder ALWAYS writes v5: F32 -> PROFILE 0x10, Q8 -> 0x11
(contract 1 = pure-Rust `fmath` exp/log, `src/domain/fmath.rs`). The coded stream is identical to v4/libm (6/6 cases);
only the header changes (+1 B for F32). v2-v4 and early v5 (bits 4-5 = 0) decode via the legacy libm branch.
The decoder rejects a conflicting `--quant`; `decompress` takes profile and contract from the header.

## Constraints

### Hard Rules
- NO external crate dependencies (compile-time). Only rustc + stdlib.
- This is a STANDALONE product repo.
- NO push without explicit authorization.
- NO destructive git operations without confirmation.
- NEVER delete weights/ directory or MANIFEST.md.
- NEVER use `run_in_background` — causes ghost tasks on Windows.

### Code Rules
- Edition 2021, zero-dep compilation
- Lines <= 120 chars, nesting <= 3 levels
- Zero dead code (warnings = errors)
- Conventional commits in English: `type(scope): description`
- Co-Authored-By on AI-assisted commits

### Build Profiles
```toml
[profile.release]
opt-level = 3, lto = "fat", codegen-units = 1, panic = "unwind"

[profile.maxperf]
inherits = "release", panic = "abort", strip = true
```

## Legal & Compliance

### License: Apache-2.0
- Compatible with RWKV-7 weights (Apache-2.0, BlinkDL)
- Permissive: allows commercial use, modification, distribution
- Patent grant included (protects users from patent claims)
- Compatible with: MIT, BSD, GPL (one-way), LGPL, MPL-2.0
- Compliant with EU, US, APAC jurisdictions

### NOTICE File Required
Apache-2.0 requires a NOTICE file with:
1. Project name and copyright holder
2. Third-party attributions (RWKV-7 weights)
3. Modifications disclaimer

### Export Control
- NO encryption in this product (compression only)
- No ITAR/EAR classification required
- No dual-use technology designation
- Safe for export to any non-embargoed jurisdiction

### Data Sovereignty
- Compression is a mathematical transform — no data leaves the process
- No telemetry phones home, no external API calls
- Weights are downloaded once, used locally
- Client data never touches our servers (in Transparent Proxy model,
  data transits through our proxy but is never stored)

### GDPR / Privacy
- The compressor processes bytes, not personal data
- No PII extraction, no profiling, no tracking
- If used on personal data: client is data controller, we are processor
- DPA (Data Processing Agreement) template should be provided for EU clients

### Patent Safety
- Arithmetic coding: IBM patents expired 2003-2006
- Range coding (Schindler): no active patents
- RWKV: Apache-2.0 with explicit patent grant
- Context mixing: public domain (Matt Mahoney, PAQ series)
- LSTM: patent-free (Hochreiter & Schmidhuber, 1997, academic)

### Regulatory Compliance by Region
| Region | Requirement | Status |
|---|---|---|
| EU | GDPR, AI Act (not high-risk) | Compliant |
| US | SOX (financial data retention) | Compatible |
| Spain | Ley Crea y Crece, RGPD | Compatible |
| UK | UK GDPR, Data Protection Act | Compliant |
| Japan | APPI | Compatible |
| Brazil | LGPD | Compatible |
| Australia | Privacy Act | Compatible |
| China | PIPL, DSL | Requires local deployment review |
| India | DPDP Act 2023 | Compatible |

### Certification Path (Future)
- SOC 2 Type II: for enterprise/financial clients
- ISO 27001: for healthcare/government
- HIPAA BAA: for US medical imaging (requires encryption layer)

## Weights Policy

Weights stored in `weights/` (gitignored).
Download via `scripts/download-weights.sh`.
Provenance documented in `weights/MANIFEST.md`.

**NEVER delete rwkv7-0.1b** — all baselines depend on it.

## Quality Gates

### Before Any Commit
1. `cargo build --release` — zero warnings
2. `cargo test` — all pass (especially coder roundtrip tests)
3. Roundtrip: compress -> decompress -> diff (byte-identical)
3b. If lockstep/GEMM/threading code changed: batch `.azth` sha256 == single-file `.azth` sha256 on all reference files
3c. If a SIMD or scalar kernel changed: the same `.azth` sha256 with and without `REDUKT_NO_SIMD=1` on the reference
    files, and both cross-tier decodes (R-104 F2, `docs/api/FORMAT-SPEC.md` "SIMD tier")
4. No new `unwrap()`/`panic!()` in codec or coder paths (see ROADMAP R-006)

### Before Any Release
1. All quality gates above
2. BPB validation: hybrid-eval enwik8 10KB ≈ 1.28 (Q8 or F32 — difference <2%)
2b. Cross-OS gate (R-104): same sha256 and byte-identical roundtrip Windows <-> Linux (x86-64-v3) on
    enwik8/facturae/apache, F32 and Q8 (re-verified 2026-11-10 with R-108 archives: enwik8 10 KB and 100 KB Q8
    sha256 d550671b… / d907ffc0… identical on the i5 and the Kaggle Xeon; since 2026-11-16 the Linux 10 KB
    archives are tracked in `data/test-fixtures/linux-x86_64/` and checked by the ignored test
    `linux_reference_archives_match` — they carry the legacy AZTH magic, identity is from byte 4 on and needs
    `--coder 32`; since 2026-12-04 the same directory holds the Linux archives of the 64-bit coder,
    `enwik8.10k.{q8,f32}.rdkt`, which a default compress must equal byte for byte; kernel
    `notebooks/r124-linux-gate.py` repeats the whole gate on Linux)
2c. API == CLI gate (R-102): `redukt api` compress output sha256 == CLI output sha256 (enwik8 10 KB, Q8 and F32)
3. Full benchmark matches verified results (see below)
4. NOTICE file up to date
5. README badges current

### BPB Budget for Optimizations
- Maximum allowed BPB regression from any optimization: **+5%**
- Measured on enwik8 10KB (reference) + at least 2 additional files
- Optimizations exceeding +5% BPB MUST be reverted or made opt-in
- Q4 quantization (+12.7%) remains NOT viable under this budget

## Benchmarks (Verified 2026-10-31, dual-backbone actual AZTH compression)

Primary metric: BPB (bits per byte) = `compressed_size × 8 / original_size`. Lower = better.
All Redukt BPB are actual AZTH file output, NOT cross-entropy estimates.
Dual backbone: Mamba-130M (default) + RWKV-7 0.1B (GenericBinary only).
Quantization: `--quant auto` = Q8 for Mamba since R-098 (ae7297a, `model_loader::AUTO_MAMBA_PROFILE`); RWKV `auto` =
fixed Q8 (`Rwkv7Model::AUTO_QUANT`, never timed since 2026-11-14; F32 vs Q8 difference: <2.5% on all files). RWKV
records no quant level in the header: an explicit `--quant f32|q4` must be repeated on decompress (owner decision
pending, `docs/internal/research/strata-backbone/07-legacy-fixes.md` section 7). `--quant f32` is recommended for batches >= 16 (~1% better BPB,
same aggregate throughput).
Use `--quant f32|q8|q4|auto` to force quantization, `--backbone rwkv|mamba|auto`.

### Reference BPB (enwik8 10KB)
- **compress (Mamba+CM Q8, RDKT v5 + R-124 64-bit coder, `--bytes 10240`)**: **0.9250 BPB (1,184 B)**, sha256
  3be9661a... [MEASURED: 2026-12-03 Windows, 2026-12-04 Linux, same bytes] — current reference; F32:
  **0.9219 BPB (1,180 B)**, sha256 f1bdf91d...
- **compress (Mamba+CM Q8, enwik8 100 KB, R-124)**: **0.9636 BPB (12,334 B)** [MEASURED: 2026-12-03]
- The entries below are the 32-bit coder (`compress --coder 32` reproduces them). The 12-file table, the
  industry whole-file figures and the T4 enwik8 curve further down were re-measured on 2026-12-04; the RWKV
  tables and the Fase 19 table were not.
- **compress (Mamba+CM F32, AZTH v5 + R-108 RESET_LOG2, `--bytes 10240`)**: 0.9648 BPB (1,235 B) [MEASURED: 2026-11-10]
  (current reference; 0.9641 before R-108 and 0.9633 under v4 — same coded stream, +1 B header each time)
- **compress (Mamba+CM Q8, AZTH v5 + R-108)**: 0.9695 BPB (1,241 B; 0.9688 before R-108) [MEASURED: 2026-11-10]
- **compress (Mamba+CM Q8, enwik8 100 KB, default reset 4096)**: 0.9951 BPB (12,737 B) [MEASURED: 2026-11-10];
  `--reset-every 0` reproduces the pre-R-108 1.6327 (20,899 B)
- compress (Mamba+CM, older binary): 0.9609 BPB [MEASURED: 2026-10-31] — outdated reference, not a platform
  divergence (R-104); the figures in the tables below were measured with that older binary
- **compress (RWKV+CM, AZTH v4)**: 1.3312 BPB [MEASURED: 2026-10-30]
- **cross-entropy (hybrid-eval, RWKV)**: 1.2813 BPB (Q8)
- **coder efficiency**: 94.5% on enwik8 Mamba, 96.0% RWKV with the 32-bit coder; since R-124 the stream is
  within +0.11 % of the ideal length (5 files)

### Strongest Results (Mamba-130M Q8, actual RDKT, 10 KB, 64-bit coder) [MEASURED: 2026-12-04]
| File | Redukt BPB | brotli-11 | Δ | Backbone |
|---|---|---|---|---|
| apache-access.log | **0.184** | 0.466 | **-61%** | Mamba |
| samba | **0.257** | 2.220 | **-88%** | Mamba |
| facturae-batch.xml | **0.367** | 0.890 | **-59%** | Mamba |
| ubl-invoice-batch.xml | **0.424** | 0.888 | **-52%** | Mamba |
| dickens | **0.627** | 2.778 | **-77%** | Mamba |
| enwik8 | **0.925** | 2.352 | **-61%** | Mamba |

### Full Benchmark (12 files, 10KB, Mamba Q8 default, reset 4096, 64-bit coder) [MEASURED: 2026-12-04]
`data/benchmark/results/reference-tables-r124-2026-12-04/ten-kb-12-files.csv`; one lockstep batch, roundtrip 12/12.
| File | BPB | Bytes | vs brotli | vs gzip | BPB 2026-10-31 (older binary) |
|---|---|---|---|---|---|
| apache-access.log | 0.1836 | 235 | -61% | -66% | 0.216 |
| samba | 0.2570 | 329 | -88% | -91% | 0.271 |
| facturae-batch.xml | 0.3672 | 470 | -59% | -66% | 0.389 |
| ubl-invoice-batch.xml | 0.4242 | 543 | -52% | -61% | 0.446 |
| nci | 0.5703 | 730 | -22% | -39% | 0.609 |
| dickens | 0.6273 | 803 | -77% | -83% | 0.652 |
| enwik8 | 0.9250 | 1,184 | -61% | -69% | 0.961 |
| mozilla | 1.8984 | 2,430 | -6% | -20% | 1.938 |
| mr | 2.4086 | 3,083 | +1.5% | -13% | 2.391 (RWKV) |
| ooffice | 4.0977 | 5,245 | +49% | +41% | 3.750 (RWKV) |
| x-ray | 5.8797 | 7,526 | +28% | +0.1% | 4.887 |
| sao | 9.2305 | 11,815 | +54% | +45% | 8.666 |

Wins 8/12 vs brotli-11, 9/12 vs gzip-9 (was 10: `x-ray` is now level with gzip). Average win margin: -53.3% vs
brotli (was -50.5%) — **10 KB windows only**. On whole files brotli-11 gives UBL 0.247 (Redukt 0.424 at 10 KB),
facturae 0.395 (0.367), apache 0.313 (0.184) (`competitors-fullsize-2026-11-01.csv`): the XML margin is a window
artifact and the log margin shrinks. Never quote the -53.3% externally without the 10 KB label.
Loses: sao +54%, ooffice +49%, x-ray +28%, mr +1.5% (binary/high-entropy). **The 2026-10-31 figures of `x-ray`,
`sao` and `ooffice` are NOT reproduced by the current pipeline (+20 %, +6.5 %, +6 %) and the coder is not the
cause** (`--coder 32`: x-ray 5.918, sao 9.155; `--reset-every 0`, F32 and `--shuffle off --delta off` do not
recover them either; `binary-files-check.csv`); not bisected. Check E4 (6 of 12 against the best public CM
compressor) was not re-run.
Older evidence (2026-10-31 binary): `data/benchmark/results/dual-backbone-benchmark.md`, `.csv`.

### RWKV-only Benchmark (19 files, 10KB Q8) [MEASURED: 2026-10-30]
Raw CSV: `data/benchmark/results/actual-compression-benchmark.csv`.

### Scale Test (batch mode, RWKV, model loaded once)
| File | 10KB | 50KB | 100KB | brotli 100KB | Δ 100KB |
|---|---|---|---|---|---|
| apache-access.log | 0.296 | 0.227 | 0.224 | 0.328 | -32% |
| dickens | 1.797 | 1.503 | 1.457 | 2.649 | -45% |
| samba | 1.298 | 1.356 | 1.206 | 1.944 | -38% |

That scale test is RWKV-only. **With the Mamba backbone the ratio COLLAPSES with length** (Kaggle T4 + local CPU,
2026-11-10, `data/benchmark/results/kaggle-fullsize/README.md`): enwik8 0.964 (10 KB), 1.054 (50 KB), 1.630 (100 KB), 3.31 (500 KB),
3.71 (1 MB), 3.91 (2 MB) — worse than gzip from ~500 KB. Whole industry files lose to brotli/xz on all five
(apache 0.494 vs 0.313, UBL 0.481 vs 0.252, syslog 1.11 vs 0.37). Cause: Mamba-130M's recurrent state degenerates
to near-uniform logits beyond ~16-18K tokens; reproduced with the HF reference implementation, so it is the model,
not the runtime (`data/benchmark/results/kaggle-fullsize/mamba-length-collapse-2026-11-10.md`). RWKV-7 does not drift (1.29 bpb at 100 KB).
Mitigation shipped (R-108): the backbone state is reset every 4096 tokens by default for the Mamba family and the
period is in the AZTH header (`--reset-every N`, 0 = off); it gives 0.9950 bpb on enwik8 100 KB (vs 1.6327) and wins all five whole industry files
again (apache 0.185 vs brotli 0.313, facturae 0.248 vs 0.395, UBL 0.235 vs 0.247, syslog 0.245 vs 0.379, openssh
0.202 vs 0.359) at zero extra compute. With the 64-bit coder (MEASURED 2026-12-04, local Q8, roundtrip 5/5,
`reference-tables-r124-2026-12-04/industry-whole-files.csv`): **apache 0.1534, facturae 0.2159, UBL 0.2040,
syslog 0.2182, openssh 0.1753** (-11 % to -17 % in bytes; -51 %, -45 %, -17 %, -42 %, -51 % against brotli-11;
E2 not re-run: paq8px was 27-41 % smaller than Mamba on such files with the old coder). Verified on the T4 tier (Kaggle, 56570a1): enwik8 curve 0.9648 (10 KB),
1.0372 (50 KB), 0.9925 (100 KB), 0.9697 (500 KB), 0.9781 (1 MB), 0.9998 (2 MB) — 2.2x smaller than xz/brotli at 2 MB;
with the 64-bit coder (T4, 2026-12-04, `fase21-host-split-t4/run-2/curve.csv`, roundtrip 5/5 up to 1 MB):
**0.9219 (10 KB), 1.0047 (50 KB), 0.9610 (100 KB), 0.9366 (500 KB), 0.9448 (1 MB), 0.9658 (2 MB)**;
industry whole files facturae 0.241, UBL 0.239, apache 0.185, syslog 0.245, openssh 0.201. Every headline Redukt figure is a 10 KB window inside the
regime where the backbone still works. RWKV throughput: 60-69 tok/s. Mamba: ~15-34 tok/s (2026-10-31 binary).
Scale CSV: `data/benchmark/results/scale-test-complete.csv`.

### Fase 19 — CPU Limit & Market Viability (2026-11-10, measured)
Audit (`docs/internal/research/throughput-properties-audit.md`) refuted three premises behind "34 tok/s = DRAM ceiling":
Mamba ran F32 in the hot path; the dev laptop is dual channel (42.7 GB/s, 41% used); in_proj/out_proj ran single-threaded.
Measured on i5-1235U, maxperf, 10 KB (thermally limited laptop):

| Step | Result | Status |
|---|---|---|
| Baseline (F32, 1 thread) | 34 tok/s | — |
| R-099 multithread F32 | 39.0 -> 53.6 tok/s single, `.azth` byte-identical (sha 384c3042) | done |
| R-098 Q8 weight-only (block-64) | 127 tok/s cold (111 warm); bytes/token 516.5 -> 153.6 MB | done |
| R-098 BPB F32 -> Q8 | enwik8 +0.57%, facturae +1.21%, apache +1.11% | within +5% budget |
| R-100 lockstep, Q8 aggregate N=1/2/4/8/16/32 | 111/134/236/266/292/315 tok/s | done |
| R-100 lockstep, F32 aggregate (same N) | 57.7/96.5/154.6/206.5/262.6/322.1 tok/s | done |
| R-100 re-measured, machine idle (`lockstep-throughput-2026-11-10.csv`) | Q8 N=8/16/32: 270.8/286.9/309.9; F32 N=16: 259.6 tok/s | confirms |
| R-104 F1 pure-Rust exp/log + numeric contract | 0 ulp on 43 golden values, <=1 ulp vs std over 1e6; Windows<->Linux OK | done |
| R-103 CUDA plugin on Kaggle T4 (`kaggle-cuda/`) | roundtrip OK, BPB 0.9641 == CPU F32; batch N=1/8/32/128 = 151/951/1,076/1,117 tok/s | validated |
| R-107 FMA numeric contract 2 (`--numeric fma`) | batch Q8 N=32 299 -> 366 tok/s (+22%), F32 N=32 303 -> 351; BPB identical; single unchanged | done, opt-in |
| Kaggle full-size run (T4 + 4 vCPU, `notebooks/redukt-gpu-fullsize-bench.py`) | Mamba length collapse: enwik8 0.964 -> 3.91 bpb from 10 KB to 2 MB; all 5 whole industry files lose to brotli/xz; per-vCPU 69 B/s; plugin `--jobs>1` corrupted predictions (1.949 vs 0.750 bpb) | measured, see `kaggle-fullsize/README.md` |
| R-108 periodic backbone state reset — in the format (PROFILE bit 6 + RESET_LOG2, default 4096 for Mamba) | enwik8 100 KB 1.6327 -> 0.9951 bpb; 5/5 whole industry files win again (-5% to -44% vs brotli); header-driven decompress roundtrip OK; `--reset-every 0` = old output; 10 KB references +1 B | done |
| Fase 20 R-111 reset period sweep (`reset-period-sweep/`, T4, real `.azth`, roundtrip 7/7) | 4096 stays: 8192 +1.0% bytes on the 5 industry files, 2048 +10.3%, 16384 +54%; overlapped reset (warm-up K=512-1024 tokens) -20..-22% bits on industry backbone-only at +12..+24% forwards, not implemented | default unchanged |
| Fase 20 R-112 log specialist (`log-specialist/`) | static 4.0-9.2 bpb on unseen systems; dynamic 0.452 vs 0.295 classical vs 0.202 Mamba-130M | NO-GO, path 2 closed |
| Fase 20 R-113 path 3 + short messages (`short-message-bench/`) | narrowband satellite $3.5K-3.15M/GB; `.azth` -41..-53% vs brotli, 16/30 vs zstd + dictionary (24/30 without the 19 B header) | viable with conditions |
| R-105 step 1: pretrained small-backbone probe (`small-backbone-probe/`, 2026-11-11) | backbone-only bpb, enwik8 500 KB: Mamba-130M 0.938, SmolLM2-135M 0.834, Pythia-160M/70M/31M/14M 1.026/1.193/1.283/1.448, L3TC-12M/3.2M/200K 0.850/1.039/1.318 (training file) but 1.467/1.455/1.628 on unseen enwik9 and 4.3-7.3 on XML/logs | NO-GO for published models; next = own domain specialist |
| R-109 CLI batch scaling on T4 (`run-e-batch`, 2026-11-11) | N=12/32/64/128 = 530/573/582/559 tok/s engine (1.8-2.1 KB/s, $33-38/GB spot); 128 x 50 KB 1.049 bpb at 552 tok/s; batch == single 3/3 at N=12 and N=128, batch roundtrip 32/32; saturated from N=12, half the FFI harness | measured -> R-110 |
| R-104 F3 libm lint (`tests/libm_lint.rs`, e93b72e) | fails on any platform transcendental on the codec path; found and fixed `log2` in content detection and 3 `powi`; output identical 6/6 | done (Mamba goldens tracked 2026-11-16) |
| R-109 plugin lockstep over FFI v2 slots | `prepare_streams` -> `batch_init(n)`, one slot per stream, `forward_multi` -> `forward_batch`; T4 jobs=12: bpb 0.7481 (was 1.949), batch == single 3/3, 1,401 B/s aggregate incl. load (CPU 4 vCPU 283 B/s) | done, validated on T4 |

R-100 is compute-bound from N~8 (130-190 GFLOPS, no FMA), ~4.9 MB per stream; 192/192 batch `.azth` are identical
to single-file output. Per-row Q8 scales failed (+7%); R-064 failed due to W8A8 + per-row scale on the tied head.
Aggregate gain ~9x per machine over the 34 tok/s start, but per-vCPU efficiency only ~1.5-2x (the baseline used
1-2 cores, lockstep saturates 12 threads): cost per raw GB stays ~$50-60 on CPU spot; GPU T4 $33-38 through the CLI (FFI-only N=128 ~$9-17).
See "Commercial Target". Next lever: host pipeline of the plugin lockstep (R-110), then GPU batch kernels.
The idle re-measurement (12 files = 75,398 tokens; 32 files = 198,844 tokens) and an independent review confirmed the BPB
gates exactly and batch-vs-single identity (N=1,2,3, both directions). `redukt api` has byte-for-byte parity with the CLI
(sha256 API == CLI on enwik8 10 KB Q8); it is single-threaded (one request at a time). Tests (2026-12-04, after R-118: 330 unit + 3 lint + 6 integration (329 + 3 + 6 also with `REDUKT_NO_SIMD=1` and
on Linux), and 14 + 2 ignored tests with real weights; the integration tests find the binary through
`CARGO_BIN_EXE_redukt`; 2026-12-03, after R-124: 326 unit + 3 lint + 6 integration, and all 20 + 2 integration
tests with real weights; before R-124 the same day: 324 unit; 2026-11-16: 319 unit; before, 2026-11-14): 318 unit + 3 lint +
5 integration (+ 6 / 15 ignored; all ignored integration tests pass with real weights, 07-legacy-fixes §11).
Status: R-098/R-099/R-100 done; R-102 GCP verified locally in a container (not deployed on real GCP); R-103 CUDA FFI v2
validated on Kaggle T4 (3a2e8be: roundtrip, BPB == CPU, batch 1,117 tok/s, ~2% of the state-bandwidth
ceiling, headroom 15-25x); R-109 measured through the CLI at N=12..128 (flat ~550 tok/s, $33-38/GB) -> R-110 (host
pipeline of the plugin lockstep) is the next GPU lever, before kernels; R-104 F1 done (libm replaced by `fmath`),
F3 lint done (golden fixtures `data/test-fixtures/golden.rdkt` / `.azth` read by the tests since 2026-11-16; no RWKV golden), F2 done 2026-11-14 (scalar kernels follow the AVX2 operation order:
same `.azth` with and without `REDUKT_NO_SIMD=1`, 12/12 Mamba/RWKV x F32/Q8 cells, cross-tier decodes OK; contract 2
decodes without FMA hardware through a pure-Rust FMA; ARM not measured yet — required by R-115 if path 3 is pursued); R-105 closed (steps 1 and 2 NO-GO); R-101, R-110, R-107 follow-ups, R-084..R-086, R-089 and Fase 18
DEPRECATED (ROADMAP "Prioridad vigente"). Fase 20 done: R-111, R-112, R-113; R-114/R-115/R-116 proposed.
Plan and gates: ROADMAP Fase 19.

## Strata Backbone Effort (opened 2026-11-12)

Integer backbone designed from scratch together with the codec. **Objective (owner, 2026-11-14, charter 1b): Strata
is the project's intended backbone, built on the lessons learned; find whether some Strata size has a compute cost
per raw GB below the storage value it saves against the best classical codec, and how close to Mamba-130M it gets**
(gate V7, the capacity ladder: `docs/internal/research/strata-backbone/08-capacity-ladder.md`). v1 itself stays scoped
to path 3 (a model far smaller than 130 MB on the sender terminal, ARM <-> x86 bit-identity by construction), and
nothing measured so far changes the Fase 20 storage verdict. Durable state: `docs/internal/research/strata-backbone/00-charter.md` (axioms A0-A8, test-independence rules
T1-T6, ledger); read sections 2, 3 and 5 before any Strata work.
- Spec `docs/api/BACKBONE-STRATA-SPEC.md` (arithmetic version 1) FROZEN for v1 after design gate G0 (2026-11-13):
  tier `cm` (width 0, 208 MAC/byte) for long inputs, tier `msg88` (width 88, ~113 KB weights) for messaging files.
  Gate V3 (vs zstd + same-source dictionary) is open.
- Position, MEASURED 2026-11-14 (design-stage code lengths, held-out; `python -I tools/strata/viability/viability.py`):
  the classical set now includes PPMd (amendment 4), and with it every Strata tier LOSES on text (`dickens` 500 KB:
  PPMd 1.968 bpb, Strata 2.04-2.13) and on markup, and wins only on logs (-15 % to -22 % in bytes over three
  systems). Mamba-130M is 1.2x smaller on logs and 1.9-2.0x on text. Never write "Strata beats the best classical
  codec" without "on logs" and without naming PPMd. Projected gate V1: FAIL for both v1 tiers.
- Storage economics, DERIVED: the saving per GB is linear in time and already counted over 7 years ($0.335/GB for
  text); break-even at today's cost is 690-1,250 years. A model can cost at most 14K-115K MAC/byte on logs and
  138K-1.1M on text even at Mamba's ratio (Mamba: ~35.7M). Strata's tiers (208 / 27,752 / 113,912) fit the cost;
  they lack the ratio. Measured slope: 4x compute bought 0.3-2.3 %. Reviewer re-check of the review fixes is pending;
  a reopened blocker withdraws the freeze.
- Every change to the frozen spec or to a gate needs a dated amendment in `05-gate-amendments.md` (rule T1).
  Amendment 3 (2026-11-14) reserves the accelerator path: trunk only, exact and undeclared in the header, deferred
  gate C12, reserved ABI `docs/api/PLUGIN-FFI-STRATA.md`. Amendment 4 (2026-11-14): PPMd in the classical set, gate
  V7 pre-registered (compute rungs up to 2M MAC/byte and general primers; cost, 10 % materiality, parity <= 1.10 x
  Mamba). Amendment 5 (2026-11-14): PPMd through stdin with 1 GB, extended decision slices, arm P / P-s primary points.
- **Gate V7 verdict, MEASURED 2026-11-15** (`docs/internal/research/strata-backbone/09-capacity-ladder-results.md`;
  `python -I tools/strata/viability/ladder_verdict.py`): the objective is NOT met. `text` O3 and `structured` O3 on
  both decision sets with every arm: the ladder retrained on 1.44 GB (widths 88 / 208 / 456) still loses to PPMd by
  2-6 % on text and 17 % on JSON / `nci`; Mamba-130M is 1.7-2.0x smaller on text. 43x more training bytes changed
  logs by -1.0 % to -2.8 % and text by +0.6 % (worse); 18x more compute (width 88 -> 456) bought 1-3 %; a general
  primer lowers the log saving. `logs` is O2 by the letter (width 88: saving 22-26 %, parity 1.05-1.17, cost passes
  only at the 10 G MAC/s hypothesis), but tier `cm` without a trunk has the larger net value ($0.008-0.014 against
  $0.003-0.005 per raw GB over 7 years): the trunk does not pay on the margin. What survives: `cm` (208 MAC/byte,
  ~34 KB, integer) codes unseen logs 15-23 % smaller than the best of PPMd / xz and within 8-28 % of Mamba-130M —
  a classical-class context mixer, in ideal code lengths, not yet a Rust codec. Do not start further capacity work
  (R4, wider trunks, more training data) without new evidence; whether the logs O2 is a product is the owner's call.
- **Check E2, MEASURED 2026-11-15** (amendment 6, `docs/internal/research/strata-backbone/10-strong-cm-check.md`):
  the classical set had no context-mixing compressor. Against that family `cm` is NO ASSET: 9-20 % larger on logs
  than lpaq1 (2007, 1.2 MB/s) / zpaq `-m5` (0.6 MB/s), 11-12 % larger on text; the "what survives" sentence above
  is withdrawn. `cm` speed (proxy, not the specified arithmetic): 0.53-1.45 us per byte = $0.002-0.006 per GB.
  **On identical bytes (171 KB - 1 MiB) paq8px v217 `-8` (11 KB/s on one thread) is 34-41 % smaller than Mamba-130M
  on logs, 27 % on JSON / `nci`, 39 % on synthetic invoices; paq8l and, on 1 MiB logs, zpaq `-m5` also beat Mamba.
  Mamba-130M keeps only prose (paq8px is 43-58 % larger there).** Never present the brotli / gzip margins on logs or
  XML as "better than the best CPU compressor"; the 10 KB headline windows have not been compared with this family yet (short messages: check E3 below). No compressor measured, at any speed, nets more than about $0.02 per raw GB
  over 7 years for storage: the prize is small and free tools already take it.
- **Check E3, MEASURED 2026-11-15** (amendment 7, `docs/internal/research/strata-backbone/11-short-message-cm-check.md`): the 480 R-113
  short messages against PRIMED public CM compressors (payload = difference of two archives; lpaq1, paq8l, paq8px;
  110 KB primer). Mamba-130M payload / best primed CM: text 0.75 (same-source primer) / 0.52 (foreign) -> KEEPS;
  logs 2.63 / 0.63 -> depends on the primer; JSON 1.46 / 1.32 -> LOST. lpaq1 with 9 MB of memory matches 1.5 GB.
  The path-3 claim that survives: short natural-language messages, and message types with no same-source sample on
  the terminal; repetitive machine traffic with a sample is 2.4-3x smaller with a primed CM coder. Never quote the
  R-113 margins (brotli, zstd + dictionary) without this. **E3b (amendment 8): Mamba primed by difference with
  8 KB halves its log bytes and is still LOST against paq8px + 110 KB (logs 1.24, JSON 1.22 / 1.12); it beats
  paq8px at equal 8 KB primers (-5 % logs, -26 % JSON) and lpaq1 level 0 with 110 KB (-17 %, -13 %).** Priming is
  not a product feature. **E4: on the 10 KB headline windows Redukt beats the best public CM compressor on 6 of
  12 files** (dickens -75 %, enwik8 -56 %, samba -87 %, invoice XML -30 / -32 %, apache -11 %; loses nci +44 % and
  the binaries) — quote this next to "8 of 12 against brotli". V3 results must be reported next to lpaq1
  level 0 primed (amendment 8).
  Owner, 2026-11-15: leaving CPU / edge is acceptable if viability needs it; CPU work so far counts as a functional
  demonstration.
- RDKT (formerly AZTH) BACKBONE id 4 is reserved for Strata; nothing is implemented in Rust yet (stage 4a) and the spec-only oracle
  (4b) has not started. GPU budget: 12 of 18.5 Kaggle hours, 3.8 used. The V7 ladder integer weights are tracked in `weights/strata/`
  (`weights/MANIFEST.md`); of the Kaggle kernels only `strata-ladder` remains (2026-11-16, `notebooks/README.md`). "Strata" is a working name (ROADMAP R-087
  cites an unrelated external `strata-inference`).

## Process Safety (Windows)

- FOREGROUND terminal only — NEVER use run_in_background
- `taskkill //F //IM redukt.exe` kills all instances
- Use `--bytes N` not `--limit N` (silently ignored)
- `cargo build --profile maxperf` for benchmarks
- `--numeric fma` on batches with N >= 8 (+12-22%); default stays contract 1. `redukt api` decodes every contract
  (2026-11-14) but still writes contract 1
- Misspelled values of `--backbone`, `--quant`, `--e8e9`, `--shuffle`, `--delta` are errors (2026-11-14; they used to
  fall back to a default silently). Unknown flag NAMES are still ignored silently by `compress`/`decompress`
- Agents/sessions that build Docker images MUST clean up: `docker rm -f` test containers, `docker rmi` test tags,
  `docker builder prune -af` at the end. Keep only base images (rust, nvidia/cuda) if a rebuild is expected.
- Claude Code hooks (.claude/settings.json): SessionEnd runs .claude/hooks/docker-cleanup.sh (redukt:* images,
  containers, build cache); PostToolUse Edit|Write on *.rs runs .claude/hooks/cargo-check.sh and feeds
  warnings/errors back to the model. Review with /hooks.
- `--jobs N` = N lockstep streams sharing every weight fetch (default 8; N=16-32 for large hosts);
  `decompress --input-dir` is supported. The old independent-thread batch mode was removed.
- `REDUKT_THREADS=N` overrides the persistent worker pool size (default: available parallelism)
