# Fase 21 baseline (R-117, local part) — 2026-12-03

Raw data of `docs/internal/research/fase21-baseline-2026-12-03.md`. Machine: i5-1235U, thermally limited;
Mamba-130M Q8, reset 4096, compress default hyper-parameters; commit 7d598e7 + host timers + `cm-ablate`.

| File | Content |
|---|---|
| `enwik8-10k.csv`, `enwik8-100k.csv`, `dickens-100k.csv`, `facturae-39k.csv`, `apache-50k.csv` | stdout of `redukt cm-ablate --input <file> --bytes <N>`: ideal code length per variant (full, backbone only, leave-one-out per CM component, top-K with a flat tail) |
| `host-phases.csv` | "host phases" line of `compress` / `decompress --input-dir` (thread-ms per token-stream by sub-phase) and the Phase A / Phase B wall split |
| `coder-overhead.csv` | archive bits against the ideal bits of the `full` variant; enwik8 100 KB archive size is the 2026-11-10 reference (12,737 B), the other three were compressed on 2026-12-03 |

`facturae-batch.xml` is 39,384 bytes long, so `--bytes 51200` reads the whole file.
