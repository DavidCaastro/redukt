# Wide range coder, measured (R-124 evidence) — 2026-12-03

Raw data of section 2 of `docs/internal/research/fase21-r117-part2-2026-12-03.md`.
Machine: i5-1235U; Mamba-130M Q8, reset 4096, compress default hyper-parameters; commit 5c4fa90.

Command (stdout is the CSV):

```
redukt cm-ablate --input <file> --bytes <N>
```

| File | Content |
|---|---|
| `enwik8-10k.csv`, `enwik8-100k.csv`, `dickens-100k.csv`, `facturae-39k.csv`, `apache-50k.csv` | all `cm-ablate` rows; the three new ones are `coder-cdf-ideal` (code length the quantized product CDF allows), `coder-legacy-u32-stream` (the coder of the format, bits of the real stream) and `coder-wide-u64-stream` (64-bit range, bits of the real stream) |
| `summary.csv` | one row per file: stream bytes with both coders, projected archive (stream + 20 B of header and CRC) |

Checks contained in the data:

- The ablation rows are identical to `../cm-ablation-2026-12-03/` (same pipeline, same code lengths).
- The 32-bit stream plus 20 B equals the real archive on the three files whose archive size was on record
  (enwik8 10 KB 1,241 B; enwik8 100 KB 12,737 B; dickens 100 KB 13,377 B), and is 1,224 B / 1,273 B on facturae and
  apache as in `coder-overhead.csv`: the probe codes exactly the product stream.
- Every 64-bit stream was decoded back in the same run (`decoded back OK`); a mismatch aborts the command.

The 64-bit archive sizes are PROJECTED (stream measured, header and CRC unchanged): no archive format uses the
wide coder.
