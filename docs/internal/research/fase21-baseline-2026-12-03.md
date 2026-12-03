# Fase 21 baseline — where the host time goes, what the CM buys, what top-K costs, what the coder loses — 2026-12-03

> R-117 (ROADMAP Fase 21), local part. Asked by the owner: record in detail the baseline from which the cost
> work starts. Everything below is MEASURED on the development laptop unless a line says otherwise.
> Raw data: `data/benchmark/results/cm-ablation-2026-12-03/` (CSV per file, `host-phases.csv`,
> `coder-overhead.csv`). Plan and reasoning: `cost-wall-plan-2026-12-03.md`.
> Labels: MEASURED, DERIVED (arithmetic on measured values), CODE (read in the source), HYPOTHESIS.

## 0. Result first — weak points before anything else

1. **The laptop was thermally limited during the whole session.** Single-stream Q8 ran at 62-97 tok/s (reference
   111-127) and 12 streams at 158-163 tok/s (reference 270). Absolute times are pessimistic and noisy; the
   SHARES between phases and the code lengths (which do not depend on speed) are the usable results.
2. **Host sub-phases were measured on the CPU tier, not on the T4.** The host code is the same for the plugin
   (`code_step`), but the Kaggle host is a different CPU. The T4 run is still pending (section 7).
3. **Ablation and top-K figures are ideal code lengths** (cross-entropy of the f32 softmax), not archive sizes.
4. **Top-K was scored with the crudest tail (flat).** It is an upper bound of the loss, not the best scheme.
5. **The two-level (factorized) head has not been measured.** It needs training on a GPU (section 7).
6. **Finding outside the plan:** the range coder wastes 0.07-0.12 bits per token (section 5). It is the largest
   ratio lever found today and it costs no compute, but fixing it changes the coded stream (format decision).

## 1. Environment

| Item | Value |
|---|---|
| Date | 2026-12-03 |
| Code | commit 7d598e7 plus the working tree of this change (host sub-phase timers, `cm-ablate`) |
| Machine | i5-1235U (2 P + 8 E cores, 12 threads), 2 x 16 GB DDR4-2667, Windows 11, thermally limited |
| Toolchain | rustc 1.98.1, `cargo build --profile maxperf` |
| Model | Mamba-130M, profile Q8 (`--quant auto`), numeric contract 1, reset every 4096 tokens (R-108) |
| CM hyper-parameters | compress defaults: ngram scale 0.5, bias lr 0.30, mixer eta 0.01 |
| Gates after the change | `cargo build --release` 0 warnings; `cargo test` 319 unit + 3 lint + 6 integration pass; archive sha256 identical before and after the timers (enwik8 30 KB, `6d094ed7...`); roundtrip byte-identical 1/1 (N=1) and 3/3 checked of 12 (N=12) |

Commands (inputs are prefixes of the benchmark files; `S` is a scratch directory):

```
redukt compress   --input-dir S/in  --output-dir S/out --jobs N --weights weights   # prints "host phases:"
redukt decompress --input-dir S/out --output-dir S/dec --jobs N --weights weights
redukt cm-ablate  --input data/benchmark/enwik8 --bytes 102400                       # CSV on stdout
```

## 2. Host time per token (Phase A of the lockstep)

Thread-milliseconds per token-stream, by sub-phase, in the order `code_step` runs them
(`src/application/lockstep.rs`). "Coder" is the range coder itself.

| Run | Streams | Tokens | biases | combine | cdf | coder | softmax | update | total |
|---|---|---|---|---|---|---|---|---|---|
| enwik8 30 KB, compress | 1 | 8,646 | 0.189 | 0.088 | 0.677 | 0.001 | 0.527 | 0.092 | **1.574** |
| enwik8 30 KB, decompress | 1 | 8,646 | 0.171 | 0.076 | 0.688 | 0.001 | 0.565 | 0.084 | **1.584** |
| facturae + apache + dickens, compress | 3 | 65,101 | 0.218 | 0.111 | 0.721 | 0.000 | 0.543 | 0.140 | **1.733** |
| enwik8 12 x 10 KB, compress | 12 | 36,468 | 0.502 | 0.310 | 1.087 | 0.001 | 0.780 | 0.247 | **2.927** |
| enwik8 12 x 10 KB, decompress | 12 | 36,468 | 0.501 | 0.308 | 1.053 | 0.001 | 0.787 | 0.250 | **2.901** |

Reading:

- **The two exponential passes are 64-77 % of the host time** (`cdf` = f64 softmax + integer CDF with four
  vocabulary-sized allocations per token; `softmax` = second, f32 softmax for the CM update). MEASURED.
- The five CM bias buffers plus mixing plus update are 23-36 %. The range coder is 0.05 %.
- Compress and decompress cost the same on the host.
- At 12 streams the thread time per token doubles (E cores and memory contention): 2.9 ms.
- An earlier run of the same 30 KB file with the previous binary gave 1.157 ms per token in total (10.0 s for
  8,646 tokens) at 97 tok/s; the 1.57 ms above was taken with the machine hotter (62 tok/s).

**On the CPU tier the host is NOT the wall** (MEASURED, wall-clock of the lockstep):

| Run | Phase A (CM + coder) | Phase B (forward) | Phase A share |
|---|---|---|---|
| 1 stream, 8,646 tokens | 13.7 s | 124.3 s | 9.9 % |
| 12 streams, 36,468 tokens | 15.3 s | 207.6 s | 6.6 % |

Phase A runs in parallel across streams, so with 12 streams it is 0.42 ms of wall per token-stream. Removing
all of it would speed the CPU tier by 7-10 %. The host matters on the GPU tier, where the forward is 0.90 ms per
token-stream and the host 0.85 ms (run-e-batch, 2026-11-11, split not yet measured there).

## 3. What the context mixing buys (ablation)

Ideal code length in bits per byte of input; "delta" is the change in total bits against `full` (the product
pipeline). Positive = worse without the component.

| Variant | enwik8 10 KB | enwik8 100 KB | dickens 100 KB | facturae 39 KB | apache 50 KB |
|---|---|---|---|---|---|
| tokens | 3,611 | 26,969 | 28,749 | 18,143 | 18,209 |
| `full` (bpb) | 0.9118 | 0.9636 | 1.0090 | 0.2119 | 0.1631 |
| backbone only | -0.16 % | **+1.51 %** | **+0.60 %** | **+76.72 %** | **+8.20 %** |
| no ngram | -0.53 % | +0.07 % | +0.02 % | +0.62 % | +2.54 % |
| no bias head | -0.08 % | +0.43 % | +0.28 % | +2.85 % | +0.87 % |
| no match model | +0.14 % | +0.27 % | +0.05 % | **+44.25 %** | +0.24 % |
| no run model | -0.08 % | -0.02 % | -0.04 % | -0.25 % | 0.00 % |
| no word model | 0.00 % | 0.00 % | 0.00 % | -0.06 % | 0.00 % |
| no segment model | -0.01 % | +0.04 % | +0.02 % | -0.06 % | +0.10 % |

Reading:

- **On prose the whole CM is worth 0.6-1.5 %** (and nothing on a 10 KB window). The backbone does the work.
- **On structured data the CM is essential**: +77 % without it on invoices, +8 % on the web log. On invoices
  almost all of it is the match model (long repeats); on logs it is the token n-gram.
- **Run, word and segment models buy nothing measurable on any of the five files** (-0.25 % to +0.10 %). By the
  cut rule of R-117 (a component must buy 1-2 %) they leave any fast profile. They are part of the current
  coded stream, so removing them is a new profile, not a silent change.
- Leave-one-out understates components that overlap; the "backbone only" row is the joint value.

## 4. What sending only the top K logits costs

`full` pipeline fed with the K largest backbone logits; every other token shares one flat value that carries the
true residual mass (emulates a device that sends K entries plus one escape mass).

| K | entries vs 50,280 | enwik8 100 KB | dickens 100 KB | facturae 39 KB | apache 50 KB |
|---|---|---|---|---|---|
| 64 | 786x fewer | +15.52 % | +14.74 % | +20.30 % | +8.28 % |
| 256 | 196x fewer | +5.81 % | +5.53 % | +7.89 % | +2.56 % |
| 1,024 | 49x fewer | +1.37 % | +1.23 % | +1.58 % | +0.83 % |
| 4,096 | 12x fewer | +0.09 % | +0.19 % | +0.03 % | +0.46 % |

Reading: with a flat tail, K = 4,096 is free (<= 0.5 %) and K = 1,024 costs 0.8-1.6 %, inside the +5 % budget;
K = 256 is outside it on text. A tail shaped by a static prior instead of flat should lower these (HYPOTHESIS).
A top-K host pipeline is therefore a no-training alternative to the factorized head for cutting the
vocabulary-wide host work by 12-49x.

## 5. Finding: the range coder wastes 0.07-0.12 bits per token

Archive size against the ideal code length of the same pipeline (`coder-overhead.csv`):

| File | Tokens | Ideal bits | Archive bits | Overhead | After 19 B of header + CRC: bits per token |
|---|---|---|---|---|---|
| enwik8 100 KB | 26,969 | 98,676 | 101,896 (12,737 B, reference of 2026-11-10) | +3.26 % | 0.114 |
| dickens 100 KB | 28,749 | 103,324 | 107,016 (13,377 B) | +3.57 % | 0.123 |
| facturae 39 KB | 18,143 | 8,345 | 9,792 (1,224 B) | **+17.33 %** | 0.071 |
| apache 50 KB | 18,209 | 8,351 | 10,184 (1,273 B) | **+21.95 %** | 0.092 |

- **Cause (CODE, `src/domain/coder.rs`):** the range is a `u32` kept in [2^24, 2^32) and the CDF total is 2^24,
  so `r = range / total` is an integer between 1 and 255. The division throws away up to half of the range when
  `r` is small. A token predicted with probability near 1 barely shrinks the range, so the coder stays in the
  wasteful zone for many consecutive tokens. That is why the loss per token is nearly constant and the
  percentage is largest where tokens are cheapest (logs, XML).
- This is the "coder efficiency 94.5 %" already recorded in CLAUDE.md; it had been measured, not explained.
- **DERIVED:** a coder with a 64-bit range and the same 2^24 CDF loses less than 2^-24 per symbol. Expected
  archive change: about -3 % on prose and -15 % to -20 % on logs and invoices, at zero compute cost.
- It changes every coded stream: it needs a format decision (new version or a PROFILE bit), new goldens and
  cross-platform fixtures, and the legacy coder must stay for decoding. Proposed as **R-124**.
- Not verified by building the coder; the gap between ideal and actual is measured, the attribution is by
  reading the code and by the arithmetic matching (0.11 bits per token expected for `r` log-uniform in 1..255).

## 6. What this decides for Fase 21

| Question of R-117 | Answer |
|---|---|
| Where do the ~0.85 ms of host go? | 64-77 % in two full softmaxes, 23-36 % in CM buffers, 0.05 % in the coder (CPU tier; T4 pending) |
| Does R-118 (no duplicated work) pay on CPU? | Only 7-10 % of wall at best. It pays on the GPU tier. Merging the two softmaxes changes the coded stream (f64 vs f32 exponentials feed different consumers), so the identity-preserving part is limited to buffer reuse and a vectorized exponential |
| Which CM components stay in a fast text profile? | Backbone + bias head + match model (+ ngram for logs). Run, word and segment are out |
| Can the CM be dropped on prose? | Yes at a cost of 0.6-1.5 %. Not on structured data |
| Is top-K viable without training? | Yes: K = 1,024-4,096 costs <= 1.6 % with the crudest tail |
| Is the factorized head (R-122) needed? | Not to fix the host: top-K does that. It remains the only lever for the 30 % of forward FLOPs in the head and for the CPU reference decoder |
| New lever | R-124 wide range coder: -3 % (prose) to -20 % (logs, XML) bytes for free |

## 7. Still open in R-117

1. Host sub-phases on the T4 tier (Kaggle, N = 12 and 128). The binary now prints them; it needs one GPU run.
2. Two-level head distilled on the frozen backbone: bpb loss with its interval (PyTorch on a T4).
3. A re-run of section 2 with the machine cold, to replace the absolute times.
