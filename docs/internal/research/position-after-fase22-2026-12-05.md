# Position after Fase 22: what Redukt does, distance to brotli, and the neural alternatives (2026-12-05)

> Summary written for the owner after Fase 22 stopped. Nothing new is measured here: every figure comes from a
> document already in the repository and is labelled MEASURED (ours), DERIVED (arithmetic on our measurements) or
> REPORTED (third party, not reproduced). Sources are listed in section 5.

## 1. What Redukt does today

- **It compresses text, logs and XML far below brotli** (MEASURED 2026-12-04, Mamba-130M Q8, 64-bit coder). Whole
  industry files against brotli-11: apache -51 %, facturae -45 %, UBL -17 %, syslog -42 %, openssh -51 %. On
  enwik8 the curve is flat at 0.92-1.00 bpb up to 2 MB, about 2.2x smaller than xz / brotli at 2 MB.
- **It is a working product**: one zero-dependency binary, lossless with CRC, the same archive on Windows and
  Linux, on CPU or through the GPU plugin.
- **It is not for binaries**: on the 12 reference files at 10 KB it loses to brotli-11 on 4 (`sao`, `ooffice`,
  `x-ray`, `mr`).
- **Fase 22 added probes, not product**: an arithmetic that gives identical coder integers on GPU and CPU for
  any batch shape at -0.05 % bpb (RWKV-4 169M), and the measurement of what a T4 sustains. None of it is wired
  into the binary.

## 2. Distance to brotli

| | Brotli | Redukt, product | Redukt, measured ceiling on a T4 |
|---|---|---|---|
| Size on text | reference | ~2x smaller (MEASURED) | ~2x smaller (RWKV-4 1.02 bpb, MEASURED) |
| Speed | MB/s per core (not measured by us) | ~2.5 KB/s on a T4 (695 tok/s, MEASURED) | ~150 KB/s (40,252 tok/s, MEASURED, synthetic step) |
| Compute cost per raw GB | thousandths of a dollar (xz / zstd $0.002-0.007, REPORTED) | $28-32 (DERIVED) | $0.47 (DERIVED) |

- **Ratio**: no distance to close on text, logs and XML; Redukt is ahead.
- **Cost**: the product is thousands of times more expensive than a classical compressor and will never match
  it: a 130-169 M parameter model evaluated per token cannot cost what an LZ compressor costs.
- **The real target is not brotli's cost** but the value of the bytes saved: $0.33 per raw GB of text over 7
  years of hot storage. The product is about 90x above it (DERIVED: 28-32 / 0.33). The best measured ceiling is
  1.4x above it, and that figure is a synthetic step on dummy data, optimistic, not an engine.

With free hardware Redukt is not competitive with brotli as a storage-saving product; Fase 22 stopped for that
reason. Redukt has an advantage only where a byte is very expensive and the content is text.

## 3. Is Redukt unique? Neural alternatives

No. Several neural or neural-assisted lossless compressors exist, and at least one does the same job faster and
for free. What is still empty is the commercial category: nobody sells a neural lossless compressor for text,
logs or XML, for the same cost reason that stops Redukt. Third-party figures are REPORTED (market review of
2026-11-15; the ts_zip page was read on 2026-12-05).

| Project | What it is | Ratio on text | Speed |
|---|---|---|---|
| ts_zip (Bellard) | RWKV 169M, free binaries, text only | 1.084 bpb enwik9 | up to 1 MB/s on an RTX 4090 |
| Nacrith | language model on GPU, CPU fallback | 0.939 bpb on full enwik8 | not recorded |
| Hutter 2026 lineage | cmix + pretrained 6M transformer | 0.73-0.78 bpb enwik9 | 4.5-9 KB/s on one core |
| paq8px / cmix | context mixing with small networks, CPU | beats Mamba-130M on logs, XML, JSON (MEASURED, check E2) | ~11 KB/s (paq8px `-8`) |
| Redukt | Mamba-130M + context mixing | 0.94-0.97 bpb enwik8 (MEASURED) | ~2.5 KB/s on a T4 (MEASURED) |

- **ts_zip is the direct competitor**: the same model family measured in Fase 22, output declared independent
  of the exact GPU or CPU, about 400x the speed of our product (DERIVED: 1 MB/s against 2.5 KB/s) — on a card
  far larger than the T4, so it is not a like-for-like cost comparison.
- **In ratio Redukt is level with the group, not ahead.** Outside prose, paq8px is 27-41 % smaller than
  Mamba-130M on logs, JSON and invoices, on a CPU (MEASURED, check E2).

## 4. What still sets Redukt apart

- **Packaging**: a single zero-dependency binary with a 130M backbone that decodes on CPU.
- **Format**: the numeric contract is declared in the header; format and code are open (Apache-2.0). ts_zip
  states no licence and no backward compatibility between versions (REPORTED).
- **Scope**: Redukt accepts any file; ts_zip is text only.

These are engineering and licensing differences, not ratio or cost. Alone they do not justify a product unless
someone pays to compress prose (market not validated).

## 5. Sources

- `CLAUDE.md`, sections "Commercial Target" and "Benchmarks".
- `docs/internal/research/fase22-gpu-native-engine-2026-12-05.md` (section 7, verdict).
- `docs/internal/research/market-position-2026-11-15.md`, `competitive-position-2026-11-10/REPORT.md`.
- `docs/internal/research/strata-backbone/10-strong-cm-check.md` (check E2).
- `data/benchmark/results/reference-tables-r124-2026-12-04/`, `kernel-ceiling-probe/run-2/`.
