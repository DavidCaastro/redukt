# Fase 22 — A GPU-native engine rebuilt from what was measured (opened and stopped 2026-12-05)

> **Outcome.** Gates 0 and 1 passed, gate 2 half, **gate 3 did not: a native exact step sustains 40,252 tok/s on
> a T4 = $0.47 per raw GB, against a text threshold of $0.33 (57,000 tok/s)**, on a card that is power-capped
> under that load. The stop rule fired; R-129 and R-130 are not built. What the phase leaves: an engine
> arithmetic whose coder integers are identical on the GPU and on the CPU for any batch at no cost in ratio, and
> a measured cost floor for a 169M-parameter model on this card. Section 7 has the verdict.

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

## 4. Gate 1 — coder integers exact by construction (R-126; MEASURED on the laptop and on the T4)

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

**Portable engine (same day, `local/run-4-portable-engine.txt`).** The exact engine above still calls the
library for `exp`, `sigmoid` and the layer-norm reductions, the three places where two devices may round
differently. `PortableEngine` removes them: `exp` (arguments <= 0) is a range reduction, a degree-6 Horner
polynomial and a power of two written through the exponent bits; `sigmoid` is built on it with one IEEE division;
the layer-norm mean and variance come from int64 sums of `round(x * 2^12)`; the pipeline has no division (section
4b). Every operation of the step is then either exact or one correctly rounded IEEE operation on one element, so
there is nothing left whose result depends on the device or on the batch shape (DERIVED; the GPU == CPU check is
in the kernel).

| Engine (2 segments, CPU) | bpb | vs fp32 |
|---|---|---|
| fp32 forward + division-free pipeline | 1.03309 | -0.004 % |
| **portable W8 A12** | 1.03395 | **+0.08 %** |
| portable W8 A10 | 1.04296 | +0.95 % |

**Scales calibrated on one text, used on another** (`local/run-5-dickens-enwik8-calibration.txt`): a product
ships fixed scales, so the engine was calibrated on the first 16,384 tokens of enwik8 and scored on the first 2
segments of `dickens` (31 KB): fp32 0.83985 bpb, portable W8 A12 0.84337 = **+0.42 %** (in-domain it was
+0.08 %). Inside the +2 % criterion; the scales do carry some of the calibration text, so the product
calibration set must be broad.

On the tiny random model the portable engine gives 100 % identical integers across N = 1 / 8 / 16, rows and
neighbours. As PyTorch operations it is 3-4x slower than the exact engine (every polynomial step is a pass over
the tensor); that cost belongs to the op-by-op form, not to the arithmetic (gate 3 measures it fused).

## 4b. Gate 2 — probability pipeline without division (R-127; laptop part MEASURED)

The pipeline of gate 1 normalizes to 2^28 (a multiplication and a division per vocabulary entry) and takes a
50,277-term cumulative sum per row. The division-free form: frequency of token i = table value + 1, total = their
sum (below 2^47, which a 64-bit range coder accepts), so the encoder needs two sums per row and the decoder a
two-level search (block sums, then one block).

- **Ratio: -0.004 %** against fp32 (table above): normalizing was costing a little, not buying anything.
- **Decoder search checked**: on random logits it returns the coded token for the first, a middle and the last
  value of the interval (`two_level_find`).
- **Criterion amended.** As written ("head + pipeline <= 15 % of the step") it cannot be met by any pipeline: the
  head product is 38.6 M of the 130.6 M multiply-adds of a step (29.6 %), and the only way to shrink it is a
  factorized head, measured at +12.7 % bpb (R-117). Amended criterion: **pipeline alone <= 10 % of the threshold
  budget (<= 0.00175 ms per row and step on a T4) at <= +0.1 % bpb**. The ratio half is met; the time half is
  measured by `kernel-ceiling-probe` (one fused kernel per direction, cumulative order striped by token mod 256
  so that the row is read twice, coalesced).
- **Time, MEASURED on the T4 (`kernel-ceiling-probe/run-2`)**: the encode and decode kernels equal the PyTorch
  reference and find the coded token; **0.00185 ms per row at N = 2048** (3.49 / 3.79 ms), 0.00311 at N = 8192
  (25.5 / 20.1 ms): 13-22x faster than the gate 1 pipeline as PyTorch operations, and **6 % over the amended
  criterion** in the better case. The kernel reads the head output twice (maximum, then sums): 3.3 GB per step
  at N = 8192, which is what bounds it. **Gate 2: ratio met, time narrowly not met.**

**Head with fewer bits** (`local/run-6-head-a10-a11.txt`): with 12-bit activations the head product needs 4-6
column chunks, and each chunk is a 50,277-wide output. With 10 bits into the head only (12 elsewhere) its product
fits one chunk and the portable engine loses **+0.16 %** in total (11 bits: +0.10 %, two chunks).

### T4 run (`data/benchmark/results/exact-integer-probe/run-1/`, version 2 of the kernel, 24 segments = 359 KB)

| Engine | bpb | vs fp32 | Identical across batch shapes and rows | GPU == CPU (96 steps) | Best tok/s (PyTorch operations) |
|---|---|---|---|---|---|
| fp32 | 1.01988 | — | 4-8 % | 5 % | 9,677 |
| fp32 + integer pipeline | 1.01988 | 0.000 % | 30-35 % | — | 7,694 |
| exact W8 A8, maximum clip | 1.11794 | +9.62 % | 100 % | 100 % | 6,976 |
| exact W8 A10, maximum clip | 1.02664 | +0.66 % | 100 % | **17.7 %** | 6,982 |
| **exact W8 A12, maximum clip** | 1.01929 | **-0.06 %** | **100 %** | **3.1 %** | 5,177 |
| exact W8 A10, quantile clip | 1.04563 | +2.53 % | 100 % | 3.1 % | 6,970 |

- **Ratio and identity across batch shapes: confirmed on 12x more text.** W8 A12 costs nothing measurable
  (-0.06 %), and the exact engines give the same integers with N = 1, 8 and 128, at any row, whatever the other
  rows hold. The chunked product equals the int64 product on the card too (difference 0).
- **GPU == CPU fails for the exact engine, as its design note predicted**: 3-18 % of the steps identical (the
  100 % of A8 is the coarse grid hiding the differences over 96 steps). The products are exact; what differs is
  the library `exp`, `sigmoid` and the layer-norm reductions. The portable engine above is the answer; its GPU
  == CPU check is version 3 of the kernel.
- **Speed of the exact engine as PyTorch operations: 5,177-6,982 tok/s = $2.70-3.64 per raw GB**, below the fp32
  engine of the same run (9,677) and far below gate 0's fp16 (19,772): fp32 products, fp64 chunk sums and an
  int64 pipeline of 50,277 entries per row driven op by op. Exactness is not free in this form; whether it is
  cheap in a native form is what gate 3 measures.

### T4 run of the portable engine (`run-2/`, version 3 of the kernel, same 24 segments)

| Engine | bpb | vs fp32 | Identical across batch shapes and rows | GPU == CPU (96 steps) | Best tok/s (PyTorch operations) |
|---|---|---|---|---|---|
| fp32 + division-free pipeline | 1.01989 | +0.001 % | 23-24 % | — | 8,529 |
| exact W8 A12 (library exp / sigmoid / layer norm) | 1.01929 | -0.06 % | 100 % | 3.1 % | 5,065 |
| portable W8 A10 | 1.02628 | +0.63 % | 100 % | **100 %** | 5,405 |
| **portable W8 A12** | 1.01933 | **-0.05 %** | **100 %** | **100 %** | 3,944 |

**The archive no longer depends on the machine.** With the portable engine the integers the coder sees are the
same on the T4 and on the Xeon of the same host, for N = 1, 8 and 128, at any row, with any neighbours, at no
cost in ratio. This is the property the Mamba plugin never had (its tier is declared in the header because it
cannot be decoded elsewhere) and the one gate 0 lacked. Checked over 96 steps of one stream against the CPU and
256 steps across shapes; it follows from the construction (every operation exact or one correctly rounded IEEE
operation per element), which is why the check passed at the first attempt.

**Criterion (<= +2 % bpb; identical integers across shapes, rows and devices): MET by the portable engine.**
What it costs as PyTorch operations (3,944-5,405 tok/s, $3.5-4.8 per raw GB) is the cost of the op-by-op form:
gate 3 measures the native form.

## 4c. Gate 3 — what the parts of a native step cost on the T4 (R-128; MEASURED, NOT met)

`notebooks/kernel-ceiling-probe.py`, no model, random data with the real shapes; `kernel-ceiling-probe/run-1`
(version 2 of the kernel) and `run-2` (version 3), one run each. Budget at the threshold: 0.01754 ms per row and
step, which with 130.6 M multiply-adds means 14.9 TFLOPS sustained with everything else free.

**Products (`cublasGemmEx` of the library PyTorch loads, bursts of 5 repetitions, N = 8192, `run-2`):**

| Operands -> accumulation | Layer shapes | Head 768 -> 50,277 | Exact against int64 | All products of a step |
|---|---|---|---|---|
| fp32 | 4.5-7 TFLOPS | 4.5 | no | 377.5 ms |
| fp16 -> fp16 (what PyTorch uses) | 39-47 | 13.0 | no | 84.9 ms |
| **fp16 -> fp32** | 31-42 | 12.0 | **yes (difference 0, also at the worst case in 12 chunks)** | 96.6 ms |
| **int8 -> int32** | **41-70** | refused (status 15, also with 50,280 outputs) | **yes** | — |
| int8 -> fp32 | 3.8-7 | 3.8 | yes | 420.8 ms |
| fp16 -> fp32 in the 6 / 14 chunks 12-bit activations need, summed in fp64 | 2.4-3.4 | 11.7 (one chunk) | yes | 608.2 ms |

- **Exact products at tensor-core speed exist in the library**: fp16 operands holding integers with fp32
  accumulation cost 14 % more than the non-exact fp16 product, and int8 with int32 accumulation is faster than
  either on the layer shapes.
- **Column chunks through the library are not usable**: each chunk writes a full output that has to be added in
  a wider type, and that traffic costs 10x the product. A 12-bit activation therefore needs either two int8
  digits (two products at int8 speed, no bound to respect) or a one-chunk configuration. Laptop
  (`local/run-7-head-a8-w7a11-w6a12.txt`): W7 A11 +0.53 %, W6 A12 +1.35 %, and neither brings the twelve
  3072-wide matrices to one chunk (3-4); 8-bit activations into the head cost +2.5 %.
- The fp16 -> fp16 row of `run-1` is void (the scalars were passed as fp32 where cuBLAS reads fp16, so alpha was
  0 and nothing was multiplied: the "157-671 TFLOPS" in that report). `run-2` has the valid figures.
- The head is the slow product on every path (12-13 TFLOPS against 31-47): 55 % of the product time for 30 %
  of the multiply-adds.

**Work between the products of a layer** as six fused kernels: **bit for bit identical to the same formulas as
PyTorch operations** (13 buffers, 0 elements differ), which is the arithmetic of the portable engine; compiled
with no FMA. 3.93 ms per layer at N = 8192 = 0.00576 ms per row and step, 19.3x faster than the PyTorch
operations, bound by memory traffic (about 0.8 GB per layer).

**Sum of the parts in bursts (DERIVED), N = 8192:** fp16 -> fp32 exact 96.6 + 47.2 + 25.5 = 169.3 ms =
48,404 tok/s ($0.39 per raw GB); the non-exact fp16 product 51,985 tok/s ($0.36).

**Synthetic step run back to back for 20 s (`run-2` section 5):** all the products of a step as fp16 -> fp32 in
one chunk, the six kernels of the 12 layers, the head and the pipeline in blocks of 2,048 rows, on dummy
buffers, 100 steps:

| | ms per step of 8,192 rows |
|---|---|
| layer products | 76.9 (49.6 in bursts) |
| layer kernels | 52.3 |
| head | 57.4 |
| pipeline | 23.8 |
| **whole step, last third of the run** | **203.5 -> 40,252 tok/s = $0.468 per raw GB** |

The card reports throttle-reason mask 0x4 (software power cap in NVML's list) before and after, 70 C, and its
clock falls from 1,485 to 1,260 MHz during the run: **the T4 does not sustain what the bursts show**. The figure
is also optimistic by construction: it assumes one fp16 -> fp32 chunk for every product, which no measured
configuration gives for the twelve 3072-wide matrices; and it is a synthetic step on dummy buffers, not an
engine. The int8 two-digit step could not be timed whole (the head is refused).

**Gate 3: NOT met. 40,252 tok/s sustained against 57,000; 1.42x short.** Not even the non-exact library product
reaches the threshold in bursts (51,985).

## 5. Gates ahead

| Task | Gate | Passes if | State |
|---|---|---|---|
| R-125 | 0: vector-state backbone on the T4 | faster than Mamba by a multiple at <= +15 % bpb | DONE: 4x, +10.3 % |
| R-126 | 1: exact integers (W8 x A-bit products, integer pipeline) | <= +2 % bpb vs fp32; identical integers across shapes, rows and devices | DONE: portable W8 A12 -0.05 % on 359 KB; identical across shapes, rows and GPU / CPU (100 %); 3.9-5.4K tok/s as PyTorch operations |
| R-127 | 2: integer pipeline without division, two-level search | pipeline <= 0.00175 ms per row and step at <= +0.1 % bpb (amended, section 4b) | DONE: ratio met (-0.004 %); time 0.00185 ms, 6 % over |
| R-128 | 3: product kernels (cuBLAS on integer operands, fused layer kernels) measured in isolation | >= 57,000 tok/s-equivalent on a T4 | DONE, **NOT met**: 40,252 tok/s sustained ($0.47 per raw GB) |
| R-129 | 4: engine in the product (CUDA plugin + Rust host, new BACKBONE id and numeric tier, CPU reference decoder) | roundtrip + CRC, batch == single, GPU == CPU bytes | **not built** (stop rule) |
| R-130 | 5: head-to-head on prose with ts_zip and paq8px, cost per GB measured | a point no free tool already holds | **not built** (stop rule) |

**Stop rule.** If after R-126 + R-128 the measured cost on a T4 is still above $0.33 per raw GB, the phase stops
and is documented: a larger card is a rented resource and is not measured without the owner's explicit approval.

## 6. What this phase did not change

- The value side (F1): prose only, market size not validated (R-116), net prize of the order of $0.1-0.2 per GB.
- ts_zip (REPORTED: RWKV 169M, 1.084 bpb on enwik9, up to 1 MB/s on an RTX 4090, free binary) already sits near
  the point this phase aims at. R-130 exists to say honestly whether anything is left to offer beyond it
  (open format, exact CPU decoding, declared numeric contract).
- The Fase 20 verdict stands (section 7).

## 7. Verdict (2026-12-05)

**The stop rule fired at gate 3: the phase stops and R-129 / R-130 are not built.**

The route, each figure measured or derived on the same T4 at $0.25 per hour:

| Stage | tok/s | Cost per raw GB |
|---|---|---|
| Product (Mamba-130M plugin through the CLI, 2026-12-04) | 695 | $28-32 |
| Mamba-130M, library kernels, no host (Fase 21 ceiling probe) | 4,999 | $3.77 |
| RWKV-4 169M, PyTorch, fp16 products, integers not reproducible (gate 0) | 19,772 | $0.95 |
| RWKV-4 169M, portable exact engine as PyTorch operations (gate 1) | 3,944-5,405 | $3.5-4.8 |
| Native exact step, synthetic, sustained (gate 3) | 40,252 | **$0.47** |
| Text threshold (7 years of hot storage) | 57,000 | $0.33 |

1. **The cost fell 60-70x from the product and is still above what the bytes are worth**, with no margin left
   to find on this card: it is power-capped under the load, the non-exact library product does not reach the
   threshold either, and a working price needs to sit several times below the value, not at it ($0.10 per GB
   would be 188,000 tok/s; the fused kernels alone cap a T4 at about 170,000).
2. **What is reusable.** (a) The portable arithmetic: integer-valued operands, exact products, polynomial exp,
   integer layer-norm statistics, division-free integer pipeline — identical coder integers on GPU and CPU, for
   any batch, at -0.05 % bpb, measured. It answers the question the numeric tiers of the format left open
   (bit-identity across tiers, R-104) for any backbone made of matrix products and elementwise functions.
   (b) The measurement that exact products are available in cuBLAS at tensor-core speed (fp16 -> fp32, int8 ->
   int32) and that chunking through the library is not. (c) The probes themselves (`notebooks/`).
3. **What it would take, and whose decision it is.** A card with several times the T4's throughput per dollar
   is a rented resource: not measured, by the owner's rule. Before paying for that measurement it should be
   weighed that **ts_zip already occupies the target point** (REPORTED, its page read on 2026-12-05: RWKV 169M
   v4, 8-bit parameters evaluated in BF16, 1.106 bpb on enwik8 and 1.084 on enwik9, up to 1 MB/s on an RTX 4090,
   "evaluated in a deterministic and reproducible way ... does not depend on the exact GPU or CPU model nor on
   the number of configured threads", free binaries, text only, no licence stated, no backward compatibility
   promised). The reproducibility this phase built is therefore not a differentiator against it; an open format
   and source would be. And the market for paying to shrink prose is still not validated (R-116).
4. **Recommendation of the author** (the decision is the owner's): do not build the engine. Keep Redukt as what
   it measurably is — a working demonstrator with an honest cost model — unless a buyer of text storage at
   these prices appears first; if one does, the first step is a paid measurement of this same probe on a larger
   card (minutes of rental), not a build.
