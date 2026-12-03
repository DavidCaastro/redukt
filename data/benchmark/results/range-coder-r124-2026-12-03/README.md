# R-124: the 64-bit range coder in the format — 2026-12-03

Raw data of `docs/internal/research/fase21-r124-wide-coder-2026-12-03.md`.
Machine: i5-1235U (Windows); Mamba-130M Q8 unless stated, reset 4096, compress defaults.

| File | Content |
|---|---|
| `archives.csv` | real archives written by the final build (PROFILE bit 7, 64-bit range, CDF total 2^28): size before / after, bpb, stream against the ideal length, sha256. The five Q8 files were compressed in one lockstep batch of 5 and decompressed back byte-identical; enwik8 10 KB was also compressed alone (same bytes) |
| `cdf-total-sweep.csv` | bits the quantized CDF allows for totals 2^24 to 2^30 on the same token stream, excess of every total over the best one per file, worst-file and summed excess: the evidence for 2^28 |
| `enwik8-100k.csv`, `dickens-100k.csv`, `facturae-39k.csv`, `apache-50k.csv` | full `cm-ablate` output of the sweep runs |
| `enwik8-10k.csv` | `cm-ablate` output of the first build (no sweep rows) |

The `cm-ablate` CSVs were written by an intermediate build whose product CDF total was 2^30: in them
`coder-cdf30-ideal` / `coder-product-stream` are the 2^30 total and `coder-cdf28-ideal` is the total the format
finally uses. The current build names the rows `coder-product-cdf-ideal` (2^28) and sweeps 25, 26, 27, 29, 30.

Commands:

```
redukt cm-ablate --input <file> [--bytes <N>]            # stdout is the CSV
redukt compress --input-dir <dir> --output-dir <out> --jobs 5
redukt decompress --input-dir <out> --output-dir <back> --jobs 5
```

"Before" sizes are the archives of the 32-bit coder on record (`../range-coder-wide-2026-12-03/`); the 10 KB one was
reproduced today with `compress --coder 32` (1,241 B, identical from byte 4 on to the Linux reference fixture).
