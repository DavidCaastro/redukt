# Cost wall — where it is, why it is not physical, and the staged plan (Fase 21) — 2026-12-03

> Asked by the owner on 2026-12-03: review `docs/research/Factorización de Tokens y Embeddings.pdf`, then find a
> way through the operating-cost wall with the development resources available ("it is not possible" is not an
> accepted answer). Analysis only: no code, format or weight changed. Nothing in this document is a new
> measurement of Redukt; the Fase 20 verdict stands until the gates of Fase 21 are measured.
> Labels: MEASURED (own, document or file named), REPORTED (third party, source named, not reproduced here),
> DERIVED (arithmetic on the above), CODE (read in the source tree at commit 10575de), HYPOTHESIS (not measured).
> Web research: generic queries only (no project or owner identifiers).

> **Update, same day:** the local part of R-117 is measured — `fase21-baseline-2026-12-03.md`. It confirms the
> two softmaxes as 64-77 % of host time, shows that on the CPU tier the host is only 7-10 % of wall-clock, that
> top-K (1,024-4,096 entries) cuts the vocabulary-wide work without training, and finds a range-coder loss of
> 0.07-0.12 bits per token (R-124).

## 0. Result first — weak points before anything else

1. **Nothing here is measured yet.** The plan rests on one third-party existence proof (ts_zip), on reading the
   host code path, and on arithmetic. Stage 1 (R-117) exists to turn the hypotheses into measurements before any
   engineering is committed.
2. **Breaking the cost wall does not create a market.** At $0.15 per raw GB the net value on prose is about
   $0.10-0.18 per raw GB over 7 years (DERIVED from the $0.25-0.33 thresholds). Outside prose paq8px beats
   Mamba-130M regardless of cost (check E2), so the plan is a text plan.
3. **The cheapest GPU prices quoted are marketplace prices** (RTX 4090 at $0.14 per hour on a peer marketplace),
   not hyperscaler prices. With hyperscaler spot the repo's own earlier estimate is $0.10-0.30 per GB.
4. **GPU <-> CPU determinism of a device-side probability pipeline is unsolved here.** ts_zip shows it can be done
   (REPORTED) but its page does not say how.

## 1. The reviewed PDF

A 3-page export of a chat with a general-purpose assistant, not a paper; no compression or bpb figure in it.
It lists four ways to lighten the embedding layer of a language model:

| Technique | What it saves | Reading for Redukt |
|---|---|---|
| Factorized subword encoding (VQ-VAE, 3 sub-indices of 256) | size of the INPUT embedding table | the input embedding is a 768-value lookup, free in compute; the idea only matters on the OUTPUT side (section 3) |
| Attribute-factorized tokenization (part of speech, entity type) | compositional generalization | needs a language-dependent tagger; not applicable to a deterministic byte compressor |
| Byte Latent Transformer (entropy patching) | generation FLOPs | already NO-GO (`token-reduction-strategies.md` section 3.2); path 2 closed by R-105 / R-112 |
| RQ-VAE / multi-codebook | continuous representations | lossy quantization; not applicable |

The one usable idea: predict the token as two or three small factors instead of one of 50,280 symbols.

## 2. Why the wall is not physical

- **Existence proof (REPORTED, bellard.org/ts_zip, release 2024-03-02):** RWKV 169M v4, 8-bit weights, BF16
  evaluation, "compression and decompression speed: up to 1 MB/s on a RTX 4090"; the result "does not depend on
  the exact GPU or CPU model nor on the number of configured threads". enwik8 1.106 bpb, enwik9 1.084 bpb.
- **DERIVED:** 1 MB/s = 0.278 GPU-hours per GB. RTX 4090 rental was quoted at $0.14-0.48 per hour in
  September-November 2026 (REPORTED, price aggregators; the low end is a peer marketplace), so $0.04-0.13 per raw
  GB — under the text threshold ($0.33) and at the low end near the log threshold ($0.06).
- **MEASURED (run-e-batch, 2026-11-11):** Redukt through the CLI on a T4 gives 1.8-2.1 KB/s, flat from N=12.
  That is about 500x below ts_zip with a model of the same size class; the T4 -> 4090 hardware step explains
  roughly 10x of it (HYPOTHESIS from memory bandwidth and compute ratios). The rest is our pipeline.
- **Already in the repo (DERIVED, `competitive-position-2026-11-10/REPORT.md`):** with kernels at 30-50 % of the
  state-bandwidth ceiling, $0.43-0.71 per GB on a T4, $0.18-0.30 on an A10G, $0.10-0.13 with BF16 state. Path 1
  was closed in Fase 20 on the product measurement ($33-38 per GB), not on a hardware limit.

## 3. Where the wall actually is (CODE)

Per token and per stream the host runs 15-20 passes over the 50,280-entry vocabulary
(`src/application/lockstep.rs:312-316`, `src/domain/cm_ensemble.rs:68-106`, `src/application/codec.rs:785-798`):

1. `compute_biases`: five CM models each fill a vocabulary-wide bias buffer.
2. `combine_into`: six inputs mixed per entry, plus the segment buffer.
3. `cdf_from_logits`: a full softmax in f64 with the pure-Rust `exp`, two heap allocations, then the integer CDF.
4. `softmax_into`: a SECOND full softmax over the same mixed logits, for the CM update.
5. `cm.update`: SGD of the mixer and of the BiasHead over the vocabulary.

On the GPU tier add the copy of 50,280 F32 logits (about 200 KB) per token and stream.

- **MEASURED:** each token-stream costs about 1.75 ms through the CLI against 0.90 ms for `forward_batch` alone;
  the product is capped near 1,150 tok/s on 4 host vCPU even with an infinitely fast forward.
- **DERIVED:** about 290 tok/s per host vCPU; at 3.8 B per token and $0.022 per vCPU-hour the host alone costs
  about $5 per raw GB. To fit a $0.03-0.05 host budget the per-token host work must fall by more than 100x.
- **Consequence:** that factor cannot come from tuning constants. Either the vocabulary-wide work leaves the CPU
  (device-side pipeline) or it stops being vocabulary-wide (factorized output: 50,280 -> about 450 entries,
  about 110x fewer entries per pass). This is where the PDF's idea has leverage; the 30 % of forward FLOPs in
  the head (`token-reduction-strategies.md:461`) is the smaller half of its effect.

## 4. Levers

| # | Lever | Expected effect | Training | Main risk |
|---|---|---|---|---|
| A | Remove the second softmax and the per-token allocations | 1.3-1.5x on the host (HYPOTHESIS) | no | output must stay byte-identical |
| B | CM mix, softmax and CDF interval on the device; host receives only the coded interval | host from ~0.85 ms to microseconds (HYPOTHESIS) | no | fixed-order `exp` and sums in CUDA; new numeric tier |
| C | Kernels: BF16 state, tensor cores, device-side loop, N = 512-2048 | 15-25x over the FFI harness (DERIVED, CLAUDE.md path 1) | no | the longest piece of work |
| D | Prefill encoding: tokens are known, so run 4096-token segments layer by layer | removes recurrent-state traffic; about $0.15 per GB on a T4 at 30 % of peak FP16 (DERIVED: 0.26 GFLOP per token, ~75K tok/s) | no | bit identity between prefill and step-by-step decode |
| E | Distilled factorized head (the PDF's idea) | -30 % FLOPs, ~110x less vocabulary work, CPU reference >= 1.4x | head only, frozen backbone | bpb loss (budget +5 %); the CM must be redefined on factors |
| F | Top-k plus escape instead of 50,280 entries | part of E without training | no | bpb loss, measurable offline |
| G | Overlapped reset (R-111) | -20 % bits on industry files for +12-24 % forwards (MEASURED backbone-only) | no | only acts on files above 4096 tokens |

Lever D makes the cost asymmetric: compression is parallel and cheap, decompression stays sequential and is
paid only for the bytes that are read back, which in regulated retention is rare.

## 5. Stages and gates (ROADMAP Fase 21)

1. **R-117 — measure.** Split of the ~0.85 ms (copy / CDF / CM / coder); bpb contribution of each CM component on
   Mamba-130M; offline bpb loss of top-k and of a two-level head. Cut: a component that buys less than 1-2 % bpb
   leaves the fast profile. Decides whether the other stages are worth doing.
2. **R-118 — lever A** on CPU with the existing gates (same sha256, batch == single).
3. **R-119 — lever B** in the plugin (absorbs the deprecated R-110). Gate: CLI tok/s >= FFI harness (1,117) and
   growing with N. If it stays flat, the bottleneck is not the one assumed here and the phase stops.
4. **R-120 — lever D.** Gate: same archive as sequential mode, >= 20K tok/s on a T4.
5. **R-121 — lever C.** Gate: decompression <= $1 per raw GB.
6. **R-122 — lever E**, only if R-117 shows the loss fits in +5 %.
7. **R-123 — head-to-head** against ts_zip and paq8px on identical bytes with measured cost per GB; a content
   router to a classical CM engine outside prose is evaluated here, not built before.

Resources: free Kaggle T4 and the development laptop. Budget $0 through R-120.

## 6. What this does not fix

- Logs, JSON and invoices: paq8px is 27-41 % smaller than Mamba-130M (check E2). No lever above changes ratio
  in Mamba's favour except G.
- Market size: unchanged by any of this.
- The numeric contract across GPU and CPU for levers B and D is new design work, with amendments to the format
  spec when it is specified.

## Sources

- ts_zip: https://bellard.org/ts_zip/ (read in full 2026-12-03)
- GPU rental prices (aggregators, September-November 2026): https://www.hostinger.com/tutorials/cloud-gpu-pricing/ ,
  https://aimultiple.com/gpu-index , https://getdeploying.com/gpus
- Diffusion language models for lossless compression (LLaDA-8B on H100, about 21 KB/s at best — not a route for
  cost): https://arxiv.org/abs/2608.11249
- Own: `data/benchmark/results/kaggle-fullsize/README.md`, `docs/internal/research/token-reduction-strategies.md`,
  `docs/internal/research/throughput-properties-audit.md`,
  `docs/internal/research/competitive-position-2026-11-10/REPORT.md`,
  `docs/internal/research/strata-backbone/10-strong-cm-check.md`
