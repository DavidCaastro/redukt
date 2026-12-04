# Fase 21, R-118 — host probability kernels, and the open items of R-124 — 2026-12-04

> Continues `fase21-r124-wide-coder-2026-12-03.md` and `fase21-r117-part2-2026-12-03.md`. The owner answered the
> report of 2026-12-03 with "proceed with everything": read here as (a) close what R-124 left unverified, (b) do
> R-118, and (c) keep the phase open, with its stop rule evaluated after R-119 + R-121 instead of after R-119 alone
> (that reading of (c) is the author's, recorded so that the owner can correct it).
> Labels: MEASURED, DERIVED (arithmetic on measured values), CODE (read in the source), PROJECTED, HYPOTHESIS.
> Raw data: `data/benchmark/results/reference-tables-r124-2026-12-04/`, `linux-gate-r124/`,
> `short-message-bench/run-2/`, `fase21-host-split-t4/run-2/`.
> Every reference table of the project is now measured with the 64-bit coder except the RWKV tables, the Fase 19
> throughput table and checks E2 / E3 / E4.

## 0. Result first — weak points before anything else

1. **R-118 is a host-only gain and the host is not the wall on CPU.** Host thread time per token-stream fell from
   1.49 to 0.92 ms (1 stream) with byte-identical archives, but Phase A was 7-10 % of the CPU lockstep wall-clock
   and is now about 5 %: the CPU tier gains 3-4 % at most, below what this thermally limited laptop can resolve.
   On the T4 tier it is **559 -> 654 tok/s at N = 128 (1.17x)**, one run, with a kernel time that moves 5-17 %
   between sessions (section 3). About $28-32 per raw GB instead of $33-38 (DERIVED): the verdict does not move.
2. **One softmax could not be removed.** The CDF needs the f64 exponential and the CM update the f32 one; sharing
   them changes the coded stream. What was removed is the work around them. Three sequential sums over 50,280
   entries remain (their order is part of the stream): about 0.15 ms per token-stream that no identical-output
   change can touch.
3. **The 12-file table is not reproduced on the binary files, and R-124 is not the cause.** `x-ray` is +20 %,
   `sao` +6.5 % and `ooffice` +6 % against the Mamba figures of 2026-10-31. The coder accounts for -0.65 % and
   +0.83 % on `x-ray` and `sao`; the state reset, Q8 and the automatic shuffle / delta do not explain the rest
   either (section 5). The 2026-10-31 figures of those files were stale before this work; not bisected.
4. **R-124 costs bytes on one file**: `sao` (high-entropy binary, already expanding) is 0.83 % larger with the
   64-bit coder and its 2^28 CDF total than with the old coder. Every other file measured is smaller.
5. **gzip count drops from 10 to 9 of 12** on the 10 KB table (`x-ray` is now level with gzip -9, +0.1 %); the
   count against brotli -11 stays at 8 of 12.
6. The Linux gate ran on one Linux host (Kaggle Xeon, AVX2, no AVX-512). ARM is still not measured.
7. The short-message comparison against primed context-mixing compressors (check E3) was not re-run; only the
   Redukt side moved (section 6).

## 1. R-118 — what changed (CODE)

`code_step` (Phase A of the lockstep, and the same sequence in single-file compress / decompress and in `redukt api`)
runs, per token and stream: CM biases, combine, **CDF** (f64 softmax + quantization), coder, **f32 softmax**, CM
update. R-117 measured the two softmaxes at 64-77 % of the host thread time.

| Change | Where | Why the output is identical |
|---|---|---|
| f64 exponential of the CDF four lanes at a time (AVX2): `NumericContract::exp_shifted_into` | `src/domain/fmath.rs` | same operations in the same order as `exp_f64` (separate multiply and add, no fusion); a group with a lane outside the main path (|x| < 2^-54, |x| >= 512, infinity, NaN) goes to the scalar function; the legacy-libm contract stays scalar |
| CDF built straight from the exponentials: `Cdf::from_exps_total` replaces "normalize to a `Vec<f32>`, then `from_probs_total`" | `src/domain/coder.rs` | same f64 -> f32 -> f64 conversions and the same rounding; the two sums keep their element order; the rounding error still goes to the last of the largest frequencies |
| Frequency quantization in AVX2 (`freqs_avx2`) | `src/domain/coder.rs` | truncation of values in [0.5, 2^31) is the same in `cvttpd2dq` and in the scalar cast; used only when both sums are finite and positive |
| No per-token vectors: thread-local scratch for the exponentials, the CDF buffer of the last dropped `Cdf` is reused | `codec.rs`, `coder.rs` | memory only |
| f32 exponential of the CM softmax eight lanes at a time with the existing `fast_exp_ps` | `src/domain/tensor.rs` | `fast_exp_ps` was already tested bit-identical to `portable_expf`; a group holding a NaN goes to the scalar function; the sum keeps its order |

`REDUKT_NO_SIMD=1` and non-x86 targets take the scalar loops (same results). Tests added: slice exponentials
against the scalar functions on 40,003 and 20,011 values including every special input and odd lengths;
`from_exps_total` against the old two-step construction on 60 cases x 3 totals (ties for the maximum, zeros,
vocabularies of 1 to 50,280); `host_kernel_timing` (ignored) is the micro-benchmark used below.

Two things measured on the way (MEASURED, micro-benchmark, one 50,280-entry step, one thread):

| Kernel | ms |
|---|---|
| f64 exponential, scalar loop | 0.26-0.30 |
| f64 exponential, AVX2 with `vpgatherqq` for the table | 0.285 (no gain) |
| f64 exponential, AVX2 with scalar table loads (kept) | 0.16-0.19 |
| `cdf_from_logits`, before | 0.665 |
| `cdf_from_logits`, exponential vectorized only | 0.51 |
| `cdf_from_logits`, + quantization vectorized | 0.39 |
| `cdf_from_logits`, + CDF buffer reused (final) | 0.31-0.37 |
| `softmax_into`, final (0.53 before, product timer) | 0.10-0.17 |
| one sequential f64 sum of 50,280 terms | 0.046-0.055 |

The exponential was a quarter of the CDF cost, not most of it: half was the quantization pass and the four
allocations. The gather instruction is no faster than scalar loads here (and it is the instruction slowed by
the gather-data-sampling microcode mitigation on older Xeons — REPORTED, not measured), so it is not used.

## 2. R-118 — measured on the laptop (MEASURED)

i5-1235U, thermally limited, maxperf build, Mamba-130M Q8, 64-bit coder. Thread milliseconds per token-stream
("host phases" line). "Before" is the binary of commit 6705326; before / after runs alternated.

| Run | biases | combine | cdf | softmax | update | Total |
|---|---|---|---|---|---|---|
| enwik8 10 KB, 1 stream, before (2 runs) | 0.147 / 0.140 | 0.064 / 0.059 | 0.643 / 0.629 | 0.537 / 0.523 | 0.120 / 0.119 | **1.511 / 1.469** |
| same, softmax only vectorized (2 runs) | 0.145 / 0.138 | 0.062 / 0.058 | 0.643 / 0.624 | 0.187 / 0.179 | 0.124 / 0.120 | 1.161 / 1.120 |
| same, final (1 run) | 0.153 | 0.064 | **0.400** | **0.182** | 0.119 | **0.917** |
| 4 files x 10 KB, 4 streams, final | 0.221 | 0.115 | 0.411 | 0.184 | 0.133 | 1.065 |
| 12 files x 10 KB, 12 streams, final | 0.423 | 0.250 | 0.490 | 0.212 | 0.216 | 1.591 |
| 12 x enwik8 10 KB, 12 streams, 2026-12-03 (before) | 0.502 | 0.310 | 1.087 | 0.780 | 0.247 | 2.927 |
| 5 whole industry files, 5 streams, final | 0.300 | 0.144 | 0.523 | 0.231 | 0.169 | 1.369 |

- Host thread time: **1.49 -> 0.92 ms (1.62x) with one stream; 2.93 -> 1.59 ms (1.84x) with twelve** (the
  twelve-stream rows are different files on different days: indicative).
- The two softmaxes went from 78 % of the host time to 63 %; with twelve streams the CM buffers (biases +
  combine + update, 0.89 ms) are now larger than the softmaxes (0.70 ms).
- Lockstep wall-clock on CPU: Phase A is 20.2 s of 428.2 s (4.7 %) on the 12-file batch, against 6.6 % on
  2026-12-03. Aggregate tok/s in the alternated single-stream runs: 68.4 / 74.9 after against 68.7 / 69.7 before
  — inside the noise of this machine.

Gates (all MEASURED on the final build):

| Gate | Result |
|---|---|
| Same sha256 before / after | enwik8, dickens, facturae, apache (10 KB, Q8): 4/4 |
| batch == single | enwik8 10 KB: same sha256 alone and in the batch of 4 |
| SIMD tier == scalar tier (`REDUKT_NO_SIMD=1`) | 4/4 same sha256 |
| Roundtrip | 4/4 (archives of the old binary decoded by the new one), 12/12 on the 10 KB table |
| Unit / lint / integration | 329 + 3 + 6, also with `REDUKT_NO_SIMD=1` |
| Ignored tests with real weights | 14 (`roundtrip.rs`: goldens, Linux references with `--coder 32`, scalar tier, F32, contracts) + 2 (`api_parity.rs`) + 7 unit |
| Linux (section 4) | same sha256 as Windows, scalar and SIMD tiers |

## 3. R-118 on the T4 tier

MEASURED on Kaggle, kernel `fase21-host-split` version 2, commit ecd8bdd: Tesla T4 + 4 vCPU Xeon 2.0 GHz, the
128 enwik8 windows of run 1, plugin F32, one run per configuration. Raw:
`data/benchmark/results/fase21-host-split-t4/run-2/`. Run 1 (2026-12-03, before R-118) in brackets.

### Wall-clock per token-stream (ms)

| Run | tok/s | Total | Phase A (host) | GPU kernels | Device-to-host copy | Host copy | Other |
|---|---|---|---|---|---|---|---|
| compress N = 12 | 572 [519] | 1.747 [1.927] | 0.427 [0.763] | 1.145 [0.979] | 0.048 | 0.027 | 0.103 |
| compress N = 32 | 654 [577] | 1.529 [1.735] | 0.443 [0.750] | 0.897 [0.794] | 0.049 | 0.039 | 0.102 |
| **compress N = 128** | **654 [559]** | **1.528 [1.789]** | **0.440 [0.742]** | 0.901 [0.858] | 0.047 | 0.041 | 0.100 |
| decompress N = 12 | 589 [557] | 1.700 [1.794] | 0.421 [0.729] | 1.201 [0.988] | 0.048 | 0.028 | 0.000 |
| decompress N = 128 | 692 [574] | 1.445 [1.743] | 0.459 [0.795] | 0.897 [0.858] | 0.047 | 0.041 | 0.001 |
| compress N = 128, plugin timer off | 645 [553] | 1.550 | 0.456 | — | — | 0.041 | 0.105 |
| compress N = 32, 2 pool threads | 609 [543] | 1.642 | 0.585 [0.867] | 0.861 | 0.050 | 0.039 | 0.106 |
| compress N = 32, 1 pool thread | 474 [367] | 2.109 | 1.105 [1.639] | 0.805 | 0.054 | 0.037 | 0.108 |
| CPU Q8 lockstep, N = 4 / 12 | 94.3 / 106.6 [94.2 / 104.9] | 10.60 / 9.38 | 0.53 / 0.48 | — | — | — | 0.10 / 0.11 |

Host thread time per token-stream at N = 128: **2.909 -> 1.722 ms (1.69x)**; `cdf` 1.275 -> 0.688, `softmax`
0.879 -> 0.220. Checks inside the run: batch == single 3/3 at N = 12 and N = 128, batch roundtrip 12/12 and
128/128 — on the plugin path, with the 64-bit coder: this is also the "archive through the GPU plugin" item that
R-124 left open.

### Reading

1. **R-118 on the T4: 559 -> 654 tok/s at N = 128 (1.17x), 574 -> 692 on decompress (1.21x).** Phase A fell by
   0.30 ms of wall, as projected (0.742 -> 0.440; the projection said about 0.40). The total fell by 0.26 ms
   because the kernels of this session were 5 % slower than yesterday's (0.901 against 0.858 ms; at N = 12, 1.145
   against 0.979): **the kernel figure moves by 5-17 % between sessions**, which is the size of the effect being
   measured, so the 1.17x has that uncertainty. One run per configuration.
2. **The host is now 29 % of a token-stream, the kernels 59 %** (41.5 % and 48 % before). The device call is
   the larger wall by a factor of two.
3. **On the CPU tier nothing moved** (94 / 107 tok/s against 94 / 105): Phase A is 5 % of the wall-clock there.
4. Ceilings from the N = 128 row (DERIVED, each alone):

| Change | Wall per token-stream | tok/s | Against today |
|---|---|---|---|
| Today (after R-118) | 1.528 ms | 654 | — |
| R-119, perfect: Phase A entirely on the device at zero device cost | 1.088 ms | 919 | **1.40x** (was 1.71x before R-118) |
| Kernels infinitely fast, host as today | 0.627 ms | 1,595 | 2.44x (was 1.92x) |
| R-119 perfect + kernels 10x faster | 0.278 ms | about 3,600 | 5.5x |

5. **Cost (DERIVED from the $33-38 per raw GB measured at 530-582 tok/s on 2026-11-11): about $28-32 per raw GB
   at spot prices.** Two orders of magnitude above the value; the Fase 20 verdict stands.
6. **R-119 is now worth at most 1.40x and needs a new numeric tier, CUDA work and a CPU reference decoder.** The
   same host time can be attacked with identical output (the CM buffers, section 7) or with a declared top-K tier
   (R-117: K = 4096 costs at most +0.5 % of bits); neither moves the 0.90 ms of kernels. The author's
   recommendation, for the owner to decide: do not build R-119 as specified; if the phase continues, the next
   measurable step is the kernels (R-121), which is where 59 % of the time is.

### enwik8 scale curve through the plugin, 64-bit coder (MEASURED)

Plugin F32, state reset 4096. 10 KB to 1 MB in one lockstep batch of five, roundtrip 5/5 through the plugin;
2 MB alone, compress only. `run-2/curve.csv`.

| Prefix | Archive | bpb | 32-bit coder (T4, 2026-11-10) | Change |
|---|---|---|---|---|
| 10 KB | 1,180 B | **0.9219** | 0.9648 | -4.4 % |
| 50 KB | 6,430 B | **1.0047** | 1.0372 | -3.1 % |
| 100 KB | 12,301 B | **0.9610** | 0.9925 | -3.2 % |
| 500 KB | 59,940 B | **0.9366** | 0.9697 | -3.4 % |
| 1 MB | 123,833 B | **0.9448** | 0.9781 | -3.4 % |
| 2 MB | 253,191 B | **0.9658** | 0.9998 | -3.4 % |

The 10 KB archive of the plugin has the size of the CPU F32 one (1,180 B) and another sha256 (`198aef0f…` against
`f1bdf91d…`): the plugin is its own numeric tier, as before R-124; cross-tier identity (R-104) is not claimed.
Single-stream throughput on the long files (122 tok/s at N = 1, 190 at N = 5) is the old picture: the device
call costs 4.4-7.0 ms per row when few rows share it.

## 4. Windows == Linux with the 64-bit coder (MEASURED) — closes the open gate of R-124

Kaggle CPU kernel `notebooks/r124-linux-gate.py`: Linux x86-64, Xeon 2.2 GHz (4 vCPU, AVX2, no AVX-512), rustc
1.100.1, commit ecd8bdd (R-118 included). Raw: `data/benchmark/results/linux-gate-r124/`.

| Check | Result |
|---|---|
| `golden.rdkt` (64-bit coder) and `golden-coder32.rdkt` reproduced on Linux | byte-identical (2/2) |
| The three golden fixtures decode on Linux | 3/3 |
| enwik8 10 KB Q8, Linux sha256 == Windows | `3be9661a…`, 1,184 B |
| enwik8 10 KB F32 | `f1bdf91d…`, 1,180 B |
| enwik8 100 KB Q8 | `7172a652…`, 12,334 B |
| Roundtrip of the three on Linux | 3/3 |
| Scalar tier on Linux (`REDUKT_NO_SIMD=1`) writes the same archive; each tier decodes the other | 3/3 |
| A Windows-written archive (embedded in the kernel) decodes on Linux | yes |
| Unit + lint tests on Linux, with and without SIMD | 329 + 3 pass (the AVX2 identity tests of R-118 on a second CPU family) |

Three runs. Run 1 (ecd8bdd): every product check passed; the `cargo test` rows failed because five integration
tests looked for the binary next to the test executable, which Cargo on that host places elsewhere
(`target/release/build/redukt/<hash>/out/`). They now use `CARGO_BIN_EXE_redukt` (f988839). Run 2 (f988839):
`golden_fixtures_are_pinned` failed because the new fixtures were ignored by `*.rdkt` and missing from the commit —
a real defect of f988839 for any clean checkout, fixed in 8d5a067. Run 3 (8d5a067): **17 of 17 checks**, including
329 + 3 + 6 tests with and without SIMD.

The two 10 KB archives written on Linux are now fixtures (`data/test-fixtures/linux-x86_64/enwik8.10k.{q8,f32}.rdkt`);
`linux_reference_archives_match` requires a default compress on the current machine to equal them byte for byte
(passes on Windows, 2026-12-04).

## 5. Reference tables re-measured with the 64-bit coder (MEASURED)

Local, Windows, Mamba-130M Q8 (the product default), reset 4096, lockstep batches; real archives, roundtrip
verified. Raw: `data/benchmark/results/reference-tables-r124-2026-12-04/`.

### 12 files, first 10,240 bytes

| File | Archive | bpb | Mamba bpb 2026-10-31 | brotli -11 | vs brotli | vs gzip -9 |
|---|---|---|---|---|---|---|
| apache-access.log | 235 B | **0.1836** | 0.2164 | 0.4664 | -60.6 % | -66.4 % |
| samba | 329 B | **0.2570** | 0.2711 | 2.2200 | -88.4 % | -91.1 % |
| facturae-batch.xml | 470 B | **0.3672** | 0.3891 | 0.8904 | -58.8 % | -65.7 % |
| ubl-invoice-batch.xml | 543 B | **0.4242** | 0.4461 | 0.8880 | -52.2 % | -61.2 % |
| nci | 730 B | **0.5703** | 0.6094 | 0.7344 | -22.3 % | -39.0 % |
| dickens | 803 B | **0.6273** | 0.6523 | 2.7784 | -77.4 % | -82.7 % |
| enwik8 | 1,184 B | **0.9250** | 0.9609 | 2.3520 | -60.7 % | -68.9 % |
| mozilla | 2,430 B | 1.8984 | 1.9383 | 2.0208 | -6.1 % | -20.0 % |
| mr | 3,083 B | 2.4086 | 2.4430 (RWKV 2.3912) | 2.3728 | +1.5 % | -13.4 % |
| ooffice | 5,245 B | 4.0977 | 3.8539 (RWKV 3.7504) | 2.7424 | +49.4 % | +40.8 % |
| x-ray | 7,526 B | 5.8797 | 4.8867 | 4.5920 | +28.0 % | +0.1 % |
| sao | 11,815 B | 9.2305 | 8.6656 | 5.9880 | +54.1 % | +44.5 % |

Wins 8 of 12 against brotli -11 (unchanged), 9 of 12 against gzip -9 (was 10); mean margin on the eight wins
**-53.3 %** (was -50.5 %). It is still a 10 KB-window figure and must be quoted with that label; check E4 (6 of 12
against the best public context-mixing compressor) was not re-run.

The 2026-10-31 column was measured with an older binary (F32, no state reset, 32-bit coder, RWKV on two files),
so the differences mix several changes. On the text, XML and log files the gain (-3.7 % to -15.2 %) is consistent
with R-124. On the binary files it is not a coder effect:

| File | Configuration | Archive | bpb |
|---|---|---|---|
| x-ray | default (Q8, reset 4096, 64-bit coder) | 7,526 B | 5.8797 |
| x-ray | `--coder 32` | 7,575 B | 5.9180 |
| x-ray | `--reset-every 0`, Q8 / F32 | 7,370 / 7,368 B | 5.7578 / 5.7562 |
| x-ray | `--shuffle off --delta off` | 7,342 B | 5.7359 |
| x-ray | Mamba F32, binary of 2026-10-31 | (6,255 B) | 4.8867 |
| sao | default | 11,815 B | 9.2305 |
| sao | `--coder 32` | 11,718 B | 9.1547 |
| sao | `--reset-every 0`, Q8 / F32 | 11,896 / 11,792 B | 9.2937 / 9.2125 |
| sao | Mamba F32, binary of 2026-10-31 | (11,092 B) | 8.6656 |

No current option reproduces the 2026-10-31 figures of `x-ray` and `sao`: the pipeline changed between that
binary and R-108 in a way that costs 6-20 % on these two files, and it was not noticed because they are losses
either way. Not bisected (out of the phase's scope: text only). `sao` is the one file where the 64-bit coder is
worse than the 32-bit one (+0.83 %): its tokens are badly predicted, which is the case the larger CDF total
penalizes (`fase21-r124-wide-coder-2026-12-03.md`, section 3).

### Five whole industry files (local CRLF copies)

| File | Size | Archive | bpb | 32-bit coder (2026-11-10) | Change | brotli -11 | vs brotli |
|---|---|---|---|---|---|---|---|
| apache-access.log | 171,239 | 3,284 B | **0.1534** | 0.1850 | -17.1 % | 0.3132 | **-51.0 %** |
| facturae-batch.xml | 39,384 | 1,063 B | **0.2159** | 0.2484 | -13.1 % | 0.3951 | **-45.3 %** |
| ubl-invoice-batch.xml | 83,260 | 2,123 B | **0.2040** | 0.2348 | -13.1 % | 0.2470 | **-17.4 %** |
| linux-syslog.log | 216,485 | 5,904 B | **0.2182** | 0.2453 | -11.1 % | 0.3789 | **-42.4 %** |
| openssh-auth.log | 225,216 | 4,935 B | **0.1753** | 0.2015 | -13.0 % | 0.3592 | **-51.2 %** |

Roundtrip 5/5 (one lockstep batch of five, both directions). brotli -11 on the same bytes from `competitors-fullsize-2026-11-01.csv`. The warning of check E2 stands:
on logs, JSON and invoices paq8px was 27-41 % smaller than Mamba-130M with the 32-bit coder; an 11-17 % gain
narrows that gap and does not close it (DERIVED; E2 not re-run).

## 6. Short messages re-measured (MEASURED)

Kaggle CPU kernel `short-message-bench` at commit ecd8bdd: the same 480 messages (6 sources x 5 sizes x 16), same
19 bytes of framing, roundtrip 24/24. Raw: `data/benchmark/results/short-message-bench/run-2/`.

| Size | `.rdkt` mean, before -> after | Payload mean, before -> after |
|---|---|---|
| 128 B | 57.8 -> 52.9 B (-8.4 %) | 38.8 -> 33.9 B (-12.5 %) |
| 256 B | 74.0 -> 68.5 B (-7.5 %) | 55.0 -> 49.5 B (-10.0 %) |
| 512 B | 103.4 -> 96.9 B (-6.2 %) | 84.4 -> 77.9 B (-7.6 %) |
| 1,024 B | 150.1 -> 141.6 B (-5.7 %) | 131.1 -> 122.6 B (-6.5 %) |
| 2,048 B | 243.7 -> 231.3 B (-5.1 %) | 224.7 -> 212.3 B (-5.5 %) |

- Against brotli -11: **-38 % to -62 %**, 30 of 30 cells (was -41 % to -53 % as quoted in `CLAUDE.md`).
- Against zstd -19 with a 110 KB same-source dictionary: **20 of 30** cells (was 16); payload alone 27 of 30
  (was 24). The cells still lost are short Apache and OpenSSH log messages (128 to 1,024 B).
- The saving is close to a constant 5-6 bytes per message plus 3-5 % of the stream, which is why it weighs most
  on the shortest messages.
- Check E3 (primed lpaq1 / paq8px) was not re-run. With the Redukt payload 6-14 % smaller, the E3 ratios move by
  that much (logs with a same-source primer 2.63 -> about 2.3-2.4, JSON 1.46 -> about 1.3; DERIVED): the
  conclusions of E3 do not change.

## 7. Second step the same day: sparse CM buffers (MEASURED)

The owner delegated the next decisions ("proceed; decisions at your discretion, for the best result for the
objective"). Two were taken: (a) do the identical-output follow-up named below in the first version of this
document, because a sparse CM is also what any device-side pipeline needs from the host; (b) measure the
ceiling of the GPU before building R-119 / R-120 / R-121 (section 8). Commit 1b8fbe2.

CODE: the n-gram, match, run, word and segment models now clear and list only the entries they wrote
(`compute_bias_sparse`) instead of zero-filling five 200 KB buffers per token; `AdaptiveMixer::combine_sparse`
does one dense pass over the logits and the bias head and recomputes the full expression on the listed entries;
`update_sparse` skips the zero terms of four of the five gradient sums. Why it is bit-identical: an untouched
entry contributes `+0.0` terms, which can only turn a `-0.0` partial sum into `+0.0`; the dense pass and the
gradient sums reproduce that with an explicit `+ 0.0` (per gap, for the sums). A dense fallback covers
non-finite coefficients or probabilities. New test: 900 steps of the sparse ensemble against five zero-filled
buffers and the dense combine / update — buffers, ensemble logits, mixer weights and bias head equal bit for bit,
with every CM model firing.

Laptop, same session, runs alternated (the machine was cooler than in section 2: compare inside this table):

| Run | biases | combine | cdf | softmax | update | Total |
|---|---|---|---|---|---|---|
| enwik8 10 KB, 1 stream, R-118 kernels (2 runs) | 0.127 / 0.121 | 0.072 / 0.073 | 0.252 / 0.253 | 0.079 / 0.076 | 0.083 / 0.080 | 0.614 / 0.603 |
| same, sparse CM (2 runs) | 0.050 / 0.047 | 0.035 / 0.034 | 0.281 / 0.277 | 0.083 / 0.086 | 0.047 / 0.048 | **0.496 / 0.493** |
| 12 files x 10 KB, 12 streams, R-118 kernels | 0.351 | 0.322 | 0.535 | 0.197 | 0.268 | 1.674 |
| same, sparse CM | 0.088 | 0.123 | 0.535 | 0.198 | 0.077 | **1.020** |

The CM side went from 0.94 to 0.29 ms with twelve streams (0.28 -> 0.13 with one). Gates: same sha256 on the 12
reference files, on facturae and UBL whole and on enwik8 alone; roundtrip 12/12; 330 unit + 3 lint + 6
integration; 14 + 2 ignored tests with real weights.

T4, kernel `fase21-host-split` version 3 (`fase21-host-split-t4/run-3/`, one run per configuration):

| Run (N = 128 unless stated) | tok/s | Total ms | Phase A | GPU kernels | Copies | Other | Host thread ms |
|---|---|---|---|---|---|---|---|
| run 1, before R-118 | 559 | 1.789 | 0.742 | 0.858 | 0.088 | 0.102 | 2.909 |
| run 2, R-118 kernels | 654 | 1.528 | 0.440 | 0.901 | 0.088 | 0.100 | 1.722 |
| **run 3, + sparse CM** | **695** | **1.440** | **0.355** | 0.891 | 0.085 | 0.109 | **1.382** |
| run 3, decompress | 753 [574, 692] | 1.327 | 0.351 | 0.890 | 0.085 | 0.001 | 1.367 |
| run 3, N = 12 / N = 32 | 603 / 688 | 1.658 / 1.455 | 0.372 / 0.361 | 1.098 / 0.897 | — | — | 1.348 / 1.379 |
| run 3, 1 pool thread, N = 32 | 526 [367, 474] | 1.904 | 0.922 | 0.796 | — | — | 0.918 |

- **559 -> 695 tok/s over the day (1.24x), 574 -> 753 on decompress (1.31x)**, with byte-identical archives.
  batch == single 3/3 and roundtrip 128/128 again.
- The host is 25 % of a token-stream and the two softmaxes are 76 % of it (`cdf` 0.79 + `softmax` 0.26 of 1.38 ms
  of thread time on that Xeon). Nothing identical-output is left that is worth more than a few percent.
- Ceilings now (DERIVED): R-119 perfect 1.085 ms = 922 tok/s (**1.33x**); kernels infinitely fast with today's
  host 0.549 ms (2.6x). Cost about $27-31 per raw GB.

## 8. What the card can do: ceiling probe (MEASURED)

Kernel `gpu-ceiling-probe` version 2 (`notebooks/gpu-ceiling-probe.py`), Kaggle T4, 8.1 minutes, **one run**;
`data/benchmark/results/gpu-ceiling-probe/run-1/`. Mamba-130M in PyTorch 2.11 (library kernels), no Redukt
binary and **no CM**: backbone, softmax, integer CDF (total 2^28) and interval lookup all on the device. The
implementation agrees with the Hugging Face reference (max abs logit difference 3-4e-4, argmax 100 %). Costs use
$0.25 per T4 hour and 3.687 bytes per token (600 KB of enwik8).

What it is and is not: it is what the card gives with library kernels and no host in the loop, i.e. the level a
rewrite of the plugin on cuBLAS-class kernels could expect. It is not a physical bound of the T4.

**8.1 Ratio (step mode, 24 segments of 4096 tokens, 359 KB, backbone only)**

| Variant | bpb (integer CDF) | vs fp32 |
|---|---|---|
| fp32 | 0.92456 | — |
| fp16 matrix products + fp32 recurrent scan | 0.92456 | 0.000 % |
| fp16 everywhere | **broken**: cross-entropy NaN, 4.2755 bpb | +362 % |

Half precision costs nothing if the recurrent state stays in fp32. Full fp16 does not work as written (the mixed
variant localizes the failure to the scan; cause not diagnosed). Every fp16-only figure below is therefore a
timing of a pipeline whose numbers are wrong.

**8.2 Determinism of the integers the coder would see (256 steps, `determinism.csv`)**

| Check | fp32 | fp16 products + fp32 scan |
|---|---|---|
| run to run, same batch shape | identical | identical |
| fixed N = 128: other rows changed / row position 77 vs 3 | identical | identical |
| N = 1 vs N = 8 / N = 128 / N = 24 | **8.6-9.4 % of steps identical, first difference at step 0** | 0-0.8 % |
| prefill vs step, one segment of 4,095 tokens | **6.2 % identical, first difference at token 0** | 0.3 % |

(The fp16-only variant reports 100 % on every row; it is the broken variant and its agreement is not evidence.)

- With library kernels a stream decodes only if the decoder runs **the same batch shape** as the encoder. Inside a
  fixed shape a row does not depend on its position or on the other rows, so padding to a declared N would work.
- **Prefill and step do not produce the same integers.** Compressing in prefill and decompressing step by step
  (R-120 as specified) is not possible with library kernels; it would need kernels written for a fixed operation
  order in both modes, which is exactly the work whose speed is unknown.

**8.3 Throughput**

| Mode, variant | N = 16 | N = 128 | N = 512 | N = 2048 | Cost at the best N |
|---|---|---|---|---|---|
| step, fp32 | 1,224 | 3,440 | 3,721 | **3,801 tok/s** | $4.96 / GB |
| step, fp16 products + fp32 scan | 996 | 4,471 | 4,938 | **4,999 tok/s** (18.4 KB/s) | **$3.77 / GB** |
| step, fp16 only (wrong numbers) | 1,113 | 6,423 | 7,201 | 7,260 (7,311 at N = 4096) | $2.58 / GB |
| prefill, fp16 only (wrong numbers), B = 32 segments | | | | 8,461 tok/s | $2.23 / GB |
| same, the sequential scan loop not counted | | | | 29,524 (33,326 at B = 8) | $0.57-0.64 / GB |

- Step mode saturates from N = 512. fp32 and the mixed variant run out of the 14.6 GB at N = 4096, and their
  prefill did not fit at B = 8: **there is no prefill timing of a variant that computes correct numbers.**
- Per row at N = 2048 (mixed variant): layers 0.185 ms, head 0.003 ms, **softmax + CDF + lookup on the device
  0.012 ms**. The plugin's kernels cost 0.891 ms per row (section 7) and the host 0.355 ms: library kernels are
  4.7x faster than the plugin's, and the device-side pipeline is 30x cheaper than the host one (without the CM
  mix, which the probe does not have).
- "Prefill without the scan loop" is a hypothetical, not a measurement of a working mode: the scan is a Python
  loop over 4,096 positions (9.6-11 s of 10.6-15.5 s) and a real scan kernel costs something.

**8.4 Reading (DERIVED)**

1. Best valid point: **4,999 tok/s = $3.77 per raw GB**, compress and decompress alike (both must run step mode,
   8.2). That is 7-8x cheaper than today's product ($27-31) and **11x above the text threshold ($0.33)**; the
   XML and log thresholds ($0.12, $0.06) are 31x and 63x away.
2. The text threshold on a T4 needs 57,000 tok/s (210 KB/s). The state-traffic bound of the card derived on
   2026-11-10 is ~55,000 tok/s in F32: **on this card the threshold sits at the physical bound, not below it.**
3. Even the hypothetical prefill figure with a free scan ($0.57-0.64) is 1.7-1.9x above the threshold, comes from
   the variant with wrong numbers, and would cover compression only.
4. A larger card is NOT MEASURED. The 1 MB/s of ts_zip on an RTX 4090 remains a third-party figure; this probe
   neither supports nor refutes it, and it shows that reaching it needs hand-written deterministic kernels, not a
   port to library calls.

## 9. What this means for the phase

1. R-118 is done in its identical-output form, in two steps (sections 1-3 and 7). What remains on the host is the
   two softmaxes (three quarters of it) and they cannot be merged or shortened without changing the stream.
2. R-119 as specified (device-side pipeline behind the current plugin kernels) is worth at most 1.33x
   (section 7): not built.
3. The route measured in section 8 — library kernels, pipeline on the device, GPU-only archives with a declared
   batch shape — would reach about $3.8 per raw GB on a T4: a 7-8x improvement that still leaves the product 11x
   above the best threshold, with R-120 (prefill) blocked by determinism. **Decision taken under the owner's
   delegation of 2026-12-04: R-119, R-120 and R-121 are not built and the build part of Fase 21 stops here.** It
   is the author's decision and the owner can reverse it. What would reopen it: a measured (not reported)
   throughput on a card whose rental price puts 57,000 tok/s-equivalent cost within reach, with integers that are
   identical between the encoder's and the decoder's modes.
4. The Fase 20 verdict stands, now with a measurement of our own instead of a third-party figure. R-124 and
   R-118 together are ratio at zero compute and a faster host (T4 559 -> 695 tok/s); the cost per raw GB on the T4
   tier is still two orders of magnitude above the value, and one order above it at the measured ceiling of
   library kernels.
