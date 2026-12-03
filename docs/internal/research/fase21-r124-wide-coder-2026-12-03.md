# Fase 21, R-124 — the 64-bit range coder in the format — 2026-12-03

> Continues `fase21-r117-part2-2026-12-03.md` (the coder measured in evaluation). The owner approved the format
> change the same day ("proceed with everything"). This document records what was built, what was measured on
> real archives, the one decision taken on data (the CDF total), and what was not verified.
> Labels: MEASURED, DERIVED (arithmetic on measured values), CODE (read in the source), HYPOTHESIS.
> Raw data: `data/benchmark/results/range-coder-r124-2026-12-03/`.

## 0. Result first — weak points before anything else

1. **Windows only.** The cross-OS gate (Windows == Linux sha256) has NOT been run on an archive written with the
   new coder: there is no Linux toolchain on the laptop and the Kaggle queue did not start any kernel today. The
   new code is integer-only (`u64` / `u128`) and the CDF is built by the same f64 arithmetic as before with a
   different constant, so there is no known reason for a difference — but it is not measured. The old gate still
   holds: `compress --coder 32` reproduces the Linux archives of 2026-11-10 from byte 4 on (MEASURED today).
2. **Every reference figure of the project changes** and only five files were re-measured. The benchmark tables
   in `CLAUDE.md` (12 files at 10 KB, whole industry files, T4 curves, short messages) were measured with the
   32-bit coder and are now upper bounds; they have not been re-run.
3. **The GPU plugin path was not run.** The plugin goes through the same host code (`lockstep.rs`), which is
   covered on CPU (batch == single, both directions), but no archive was produced on a GPU with the new coder.
4. **It does not change the Fase 20 verdict.** It is ratio at zero compute, worth about half a cent per raw GB of
   text over 7 years; the cost side is untouched.
5. **PROFILE has no reserved bit left.** The next header extension needs a new format version.
6. **Old binaries cannot read new archives** (they stop with `PROFILE has reserved bits set`, before any model
   load). New binaries read everything older.
7. The CDF total was chosen on five files, two domains with cheap tokens and two prose files. It is a constant
   frozen in the format; the choice is within 0.06 % of the best total on each of those files, and nothing is
   known about other domains beyond the arithmetic of section 3.

## 1. What changed

| Change | Where |
|---|---|
| PROFILE bit 7 = WIDE_CODER: the stream is coded with the 64-bit range coder and a CDF total of 2^28. The encoder always sets it; clear = the 32-bit coder with a total of 2^24 (every older archive) | `docs/api/FORMAT-SPEC.md`, `codec.rs` (`V5_PROFILE_WIDE_CODER`, `HeaderInfo::coder`) |
| `CoderKind`, `StreamEncoder`, `StreamDecoder`: one encoder / decoder per stream, of the kind the header declares; `Cdf::from_probs_total` | `src/domain/coder.rs` |
| Single-file compress, lockstep batches (CPU and plugin) and `redukt api` write the new coder; every decoder takes coder and CDF total from the header | `codec.rs`, `lockstep.rs`, `api.rs` |
| `compress --coder 32` (single file only): writes the pre-R-124 archive byte for byte | `codec.rs`, `main.rs` |
| `cm-ablate` codes the stream three ways (32-bit / 2^24, 64-bit / 2^24, product) and scores CDF totals 2^25 to 2^30 | `ablation.rs` |
| Fixtures: `golden.rdkt` is the new archive (29 B); the previous one is kept as `golden-coder32.rdkt` (33 B) next to `golden.azth` | `data/test-fixtures/`, `tests/roundtrip.rs` |

Not changed: probabilities, context mixing, numeric contracts, reset period, header layout and size, CRC.
A default Mamba archive now carries PROFILE `0xD1` (Q8) / `0xD0` (F32) instead of `0x51` / `0x50`.

## 2. Real archives — MEASURED

Mamba-130M Q8, defaults, i5-1235U. "Before" is the archive of the same build with `--coder 32` or the figure on
record (identical: the 10 KB archive was reproduced byte for byte against the Linux reference).

| File | Before (32-bit coder) | After (R-124) | Change | bpb before -> after | Stream vs ideal length |
|---|---|---|---|---|---|
| enwik8 10 KB | 1,241 B | **1,184 B** | **-4.59 %** | 0.9695 -> 0.9250 | -0.26 % |
| enwik8 100 KB | 12,737 B | **12,334 B** | **-3.16 %** | 0.9951 -> 0.9636 | -0.17 % |
| dickens 100 KB | 13,377 B | **12,924 B** | **-3.39 %** | 1.0451 -> 1.0097 | -0.09 % |
| facturae 39 KB (whole) | 1,224 B | **1,063 B** | **-13.15 %** | 0.2486 -> 0.2159 | -0.02 % |
| apache 50 KB | 1,273 B | **1,065 B** | **-16.34 %** | 0.1989 -> 0.1664 | +0.11 % |
| enwik8 10 KB, F32 | 1,235 B | **1,180 B** | **-4.45 %** | 0.9648 -> 0.9219 | not computed |

"Stream vs ideal length" = (archive - 20 B of header and CRC) x 8 against the cross-entropy of the f32 softmax
of the same pipeline (`cm-ablate`, row `full`). Negative values are not a gain over the model: the product CDF
comes from an f64 softmax and the ideal figure from an f32 one. **The acceptance criterion of the ROADMAP
(overhead over the ideal length <= 0.5 % + header) is met on the four files it names** (worst: apache +0.11 %).

Against the projection made in evaluation (64-bit range on the 2^24 CDF: 1,185 / 12,327 / 12,924 / 1,071 /
1,074 B): prose within 7 B, facturae and apache 8-9 B smaller because of the larger CDF total (section 3).

## 3. The CDF total — chosen by measurement

With a 64-bit range the CDF total is no longer bound to 2^24. Every token keeps a minimum frequency of 1, so the
total trades two things (CODE, `Cdf::from_probs_total`):

- **floor mass**: 50,280 / total of the probability mass is reserved at every step. At 2^24 that is 0.3 %, about
  0.0043 bits per token — irrelevant on prose (3.6 bits per token), **0.7-0.9 % on logs and invoices** (0.46 bits
  per token);
- **cost of a badly mispredicted token**: a token the model gives less than 1 / total costs log2(total) bits. A
  larger total makes those rare tokens dearer.

HYPOTHESIS of part 2 ("a larger total removes the residue on logs and XML"): confirmed, with a cost on prose that
part 2 did not foresee. Bits the quantized CDF allows, same token stream, one total per column (`cm-ablate`,
`cdf-total-sweep.csv`):

| File | 2^24 | 2^25 | 2^26 | 2^27 | **2^28** | 2^29 | 2^30 |
|---|---|---|---|---|---|---|---|
| enwik8 100 KB | 98,455.8 | **98,449.3** | 98,464.5 | 98,485.9 | 98,507.9 | 98,528.7 | 98,547.3 |
| dickens 100 KB | 103,232.0 | **103,206.5** | 103,209.0 | 103,216.8 | 103,229.6 | 103,240.6 | 103,253.0 |
| facturae 39 KB | 8,402.1 | 8,368.9 | 8,354.1 | 8,347.7 | 8,345.3 | 8,345.2 | **8,344.9** |
| apache 50 KB | 8,426.5 | 8,388.2 | 8,369.6 | 8,360.4 | 8,355.7 | 8,353.4 | **8,352.2** |
| Excess over the best total, worst file | 0.890 % | 0.431 % | 0.208 % | 0.098 % | **0.060 %** | 0.081 % | 0.100 % |
| Excess over the best total, sum of four files | 1.606 % | 0.719 % | 0.336 % | 0.179 % | **0.129 %** | 0.132 % | 0.145 % |

Rule: smallest summed excess (stated after the first file was measured) and smallest worst-file excess (added
after the third, before dickens). **2^28 wins both.** 2^29 and 2^30 are within 0.04 % of it — the choice matters little above 2^27, and matters a
lot against 2^24 on cheap tokens. enwik8 10 KB shows no difference between 2^24 and 2^30 (9,315.5 vs 9,315.4 bits).

The first build of this session used 2^30; its real archives were enwik8 100 KB 12,339 B, dickens 12,927 B,
facturae 1,063 B, apache 1,064 B, enwik8 10 KB 1,185 B — that is where the cost on prose was first seen.

## 4. Gates — MEASURED

| Gate | Result |
|---|---|
| `cargo build --release` | 0 warnings |
| Unit tests | 326 pass (2 new: coder taken from the header and `--coder` parsing; both coders through the stream wrappers) |
| Lint (`libm_lint`) | 3 pass |
| Integration, real weights (`roundtrip.rs`, all 20, ignored included; final build) | 20 pass: roundtrips, golden (fresh == tracked, `--coder 32` == pre-R-124 fixture, the three fixtures decode), Linux references reproduced with `--coder 32` and decoded, batch == single both directions, scalar tier == SIMD tier, FMA contract, thread-count invariance |
| API == CLI (`api_parity.rs`, real weights; final build) | 2 pass |
| Roundtrip of the five files, lockstep batch of 5, compress and decompress (final build) | 5 of 5 byte-identical |
| batch == single, enwik8 10 KB Q8 (final build) | identical bytes (sha256 3be9661a...) |
| Old archives | `golden.azth`, `golden-coder32.rdkt` and both Linux archives decode to their input |
| Cross-OS, new coder | **NOT RUN** |
| GPU plugin, new coder | **NOT RUN** |

No new `unwrap` / `panic` on the codec or coder paths: the 64-bit decoder cannot underflow (range >= 2^56, total
<= 2^28) and reads zeros past the end of the stream; a corrupt stream ends in a symbol / size / CRC error as before.

## 5. What this does to the picture

- Prose: 3.2-4.6 % smaller archives at zero compute. Net value about $0.10-0.18 per raw GB over 7 years becomes
  about half a cent more (DERIVED). Cost through the CLI on a T4: unchanged at $33-38 per GB.
- Logs and invoices: 13-16 % smaller at 40-50 KB. Check E2 stands: paq8px was 34-41 % smaller than Mamba-130M on
  logs and 39 % on synthetic invoices at other file sizes; this closes part of that gap, it does not reverse it
  (DERIVED across different inputs, not a head-to-head).
- Short messages (R-113): the header is unchanged, the stream tail is 3-4 B shorter and the per-token loss is
  gone; not re-measured on the 480 messages.
- Every figure quoted for Redukt before 2026-12-03 is an archive of the 32-bit coder. Re-measuring the 12-file
  table and the whole-file tables is open work (CPU only, a few hours).

## 6. Open after this session

| Item | Why it is open |
|---|---|
| Windows == Linux on an archive of the new coder | no Linux toolchain locally; Windows values to compare against are in `data/test-fixtures/README.md` |
| An archive written through the GPU plugin | needs a T4 run; the pending Fase 21 kernel is pinned to the commit before R-124 |
| Re-measure the 12-file table at 10 KB, the whole industry files, the T4 length curve and the 480 short messages | every figure on record predates R-124 |
| New Linux reference fixtures (`linux-x86_64/`) for the new coder | same as the first row |
