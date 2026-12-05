# Fase 22 — A GPU-native engine rebuilt from what was measured (opened 2026-12-05)

Owner's request (2026-12-04 / 05): rebuild the product as a new version from scratch with what was learned, with
mathematical coherence, parallel and scalable inside every stage; CPU / edge is not required; find a useful state
with a viable cost / benefit; decisions delegated to the author, **with no hidden costs** (no unnecessary cloud
deployments, no paid measurements). Everything below runs on the laptop and on the free Kaggle GPU quota: $0.

Labels: MEASURED (one Kaggle T4 run unless stated), DERIVED (arithmetic on measured figures), PROJECTED, REPORTED
(third party).

## 1. What the previous phases fixed as facts

| # | Fact | Source |
|---|---|---|
| F1 | Value exists only for natural-language text: at most $0.33 per raw GB over 7 years of hot storage; logs and XML belong to public CM compressors | Fase 20, checks E2 / E3 |
| F2 | The range coder and the host are not the wall (stream within +0.11 % of ideal; host 25 % after R-118) | R-124, R-118 |
| F3 | Mamba-130M with library kernels and no host: 4,999 tok/s on a T4 = $3.77 / GB, saturated from N = 512 | `gpu-ceiling-probe/run-1` |
| F4 | Floating-point matrix products give coder integers that change with the batch shape (and with prefill vs step) | same |
| F5 | Smaller general models lose ratio continuously; a factorized head distilled on a frozen backbone loses 12.7 % | R-105, R-117 |
| F6 | The CM mix is worth 0.6-1.5 % on prose | R-117 |
| F7 | Mamba-130M collapses with length and needs a reset every 4096 tokens | R-108 |

## 2. Design derived from them

1. **Cost equation first.** Cost per GB = price per hour / (tok/s x bytes per token x 3600). On a T4 at $0.25 / h
   and 3.687 bytes per token the text threshold is 57,000 tok/s; $0.10 / GB is 188,000 tok/s. Every design choice
   is judged against that number, on measured hardware.
2. **Vector recurrent state.** Per token every stream reads and writes its whole state. Mamba-130M: 590K floats;
   RWKV-4 169M: 46K floats for the same matrix work (~131M multiply-adds per token, head included).
3. **Independent segments.** The file is cut into segments coded as separate streams: thousands advance together
   in both directions. Inside a segment decoding is sequential by definition (token t needs token t-1); no
   factorization removes that, so all the parallelism is across segments and across the rows of each layer.
4. **Exact integers where the coder looks.** Matrix products on integer operands small enough to be exact in any
   summation order; integer probability pipeline. Identity between encoder and decoder then holds for any batch
   shape and any device, and a CPU can decode a GPU archive (slowly): the portability principle survives.
5. **Pretrained weights first.** RWKV-4 Pile 169M is Apache-2.0 and already gives the ratio; nothing is trained
   until a gate shows that the remaining gap is in the model and not in the engine (F5).
6. **No CM on the device at first** (F6); it stays an option.

## 3. Gate 0 — does a vector-state backbone scale on the card? (MEASURED, R-125)

`notebooks/rwkv4-ceiling-probe.py`, `data/benchmark/results/rwkv4-ceiling-probe/run-2/`; same harness, same 24
segments of enwik8 (359 KB) and same tokenizer as F3. The forward matches the Hugging Face reference (max abs
logit difference 8.8e-5, argmax 100 %).

| | RWKV-4 169M | Mamba-130M |
|---|---|---|
| bpb, backbone only, reset every 4096 tokens | 1.0199 (+10.3 %) | 0.9246 |
| bpb without reset, 16,384-token streams | 1.0263 (+0.6 %) | collapses (F7) |
| fp16 matrix products, fp32 state | 0.000 % loss | 0.000 % loss |
| tok/s at the best N, fp32 / fp16 products | 10,424 / **19,772** | 3,801 / 4,999 |
| cost per raw GB (T4, $0.25 / h) | **$0.95** | $3.77 |

- 4x, not the order of magnitude the state ratio suggested: saturated from N = 512. Per row at N = 8192 (fp16
  products): layers 0.031 ms (62 %), head 0.009 ms (17 %), softmax + CDF + lookup 0.011 ms (21 %).
- DERIVED: the layers run at ~5.9 TFLOPS and the head at ~9 TFLOPS, against 65 TFLOPS nominal fp16 on the card:
  the engine is now bound by how PyTorch drives the products, not by the state.
- Coder integers: identical run to run and when other rows change; different across batch shapes and with the
  row position (34 % of steps identical) — F4 again.
- **2.9x from the text threshold**, at a ratio 10 % worse than Mamba-130M (which lowers the value by about the
  same proportion of the bytes saved).

## 4. Gate 1 — coder integers exact by construction (R-126; laptop part MEASURED, GPU part queued)

`notebooks/exact-integer-probe.py`. Design: weights W8 per output row; activations A-bit with a fixed scale per
product input, calibrated on other text (4 segments after the scored ones); products in fp32 on those integer
operands, split into column chunks so that the largest possible partial sum of every chunk and row stays below
2^24 (checked per matrix at load time, so each product is exact in any summation order); chunk results added in
fp64; logits in fixed point (1/256 nat), table exponential, int64 frequencies and cumulative sums.

**Laptop, CPU, RWKV-4 169M, first 2 segments of enwik8 (30 KB), `data/benchmark/results/exact-integer-probe/local/`:**

| Engine | bpb | vs fp32 | Column chunks per matrix (85 matrices) |
|---|---|---|---|
| fp32 | 1.03313 | — | — |
| fp32 forward + integer pipeline | 1.03313 | 0.000 % | — |
| W8 A8, clip at the calibration maximum | 1.12432 | +8.83 % | 1 |
| **W8 A10, clip at the maximum** | 1.04142 | **+0.80 %** | 1 (73 matrices), 3-4 (12) |
| **W8 A12, clip at the maximum** | 1.03416 | **+0.10 %** | 4-6 (73), 13-14 (12) |
| W8 A8 / A10 / A12, clip at the 0.9999 quantile | 1.07335 / 1.05721 / 1.05601 | +3.89 / +2.33 / +2.22 % | 1 / 1-4 / 4-14 |

- **The integer pipeline is free** (0.000 %): fixed-point logits and a 5,632-entry table lose nothing measurable.
- **The loss of the first attempt was the clipping, not the bit widths**: the largest activation is up to 10.7x
  the 0.9999 quantile, and cutting it costs 2.2 % whatever the resolution. Clipping at the maximum, 12 bits lose
  0.10 % and 10 bits 0.80 %; 8 bits are not enough (+8.8 %). W10 and W12 weights were not needed (and need
  17-512 chunks per matrix).
- **Exactness**: the chunked fp32 product equals an int64 product on saturated random inputs (difference 0) for
  every variant.
- **Identity across batch shapes (CPU, 48 steps, quantile variants — the construction is the same)**: the exact
  engines give 100 % identical coder integers for N = 1 against N = 8 and N = 16, at other row positions and
  with other rows changed; the fp32 engine gives 12.5 % on the same checks.

**Criterion (<= +2 % bpb, identical integers): met on the laptop by W8 A10 and W8 A12 with maximum clipping.**
Two segments are a small sample; the Kaggle run scores the 24 segments of gate 0.

**Not measured yet (kernel `exact-integer-probe` version 2, in the Kaggle GPU queue):** identity between the GPU
and the CPU (it depends on the library's `exp`, `sigmoid` and layer-norm reductions, which are not integer yet),
and the tok/s of the exact engine. Expected cost of exactness (PROJECTED): the products run in fp32, so the
starting point is the 10,424 tok/s of gate 0 and not the 19,772 of fp16; an int8 tensor-core product (R-128)
is what would make the exact engine the fast one.

## 5. Gates ahead

| Task | Gate | Passes if | State |
|---|---|---|---|
| R-125 | 0: vector-state backbone on the T4 | faster than Mamba by a multiple at <= +15 % bpb | DONE: 4x, +10.3 % |
| R-126 | 1: exact integers (W8 x A-bit products, integer pipeline) | <= +2 % bpb vs fp32; identical integers across shapes, rows and devices | laptop part met (W8 A12 +0.10 %, W8 A10 +0.80 %; identical across shapes); GPU == CPU and tok/s queued |
| R-127 | 2: cheap integer pipeline (top-K or two-level cumulative sums) | head + pipeline <= 15 % of the step | not started |
| R-128 | 3: product kernels (int8 on tensor cores, fused step) measured in isolation | >= 57,000 tok/s-equivalent on a T4 | not started |
| R-129 | 4: engine in the product (CUDA plugin + Rust host, new BACKBONE id and numeric tier, CPU reference decoder) | roundtrip + CRC, batch == single, GPU == CPU bytes | not started, conditional on R-128 |
| R-130 | 5: head-to-head on prose with ts_zip and paq8px, cost per GB measured | a point no free tool already holds | not started, conditional on R-129 |

**Stop rule.** If after R-126 + R-128 the measured cost on a T4 is still above $0.33 per raw GB, the phase stops
and is documented: a larger card is a rented resource and is not measured without the owner's explicit approval.

## 6. What this phase does not change

- The value side (F1): prose only, market size not validated (R-116), net prize of the order of $0.1-0.2 per GB.
- ts_zip (REPORTED: RWKV 169M, 1.084 bpb on enwik9, up to 1 MB/s on an RTX 4090, free binary) already sits near
  the point this phase aims at. R-130 exists to say honestly whether anything is left to offer beyond it
  (open format, exact CPU decoding, declared numeric contract).
- The Fase 20 verdict stands until R-128 is measured.
