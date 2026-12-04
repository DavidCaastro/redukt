# Reference tables re-measured with the 64-bit coder, and R-118 host timing — 2026-12-04

Raw data of `docs/internal/research/fase21-r118-host-kernels-2026-12-04.md` (sections 2 and 5).
Machine: i5-1235U (Windows, thermally limited); Mamba-130M Q8 (product default), reset 4096, real archives.

| File | Content |
|---|---|
| `ten-kb-12-files.csv` | the 12 reference files, first 10,240 bytes, one lockstep batch of 12 (`compress --input-dir --jobs 12`), roundtrip 12/12: archive size, bpb, the Mamba and best figures of 2026-10-31 (`../dual-backbone-benchmark.csv`), brotli -11 and gzip -9 on the same windows (same source), sha256 |
| `industry-whole-files.csv` | the five whole industry files (local CRLF copies), one lockstep batch of 5: archive size, bpb, the 32-bit-coder figure of 2026-11-10 (`../kaggle-fullsize/README.md`), brotli -11 on the same bytes (`../competitors-fullsize-2026-11-01.csv`), sha256 |
| `binary-files-check.csv` | `x-ray` and `sao` (10 KB) under the default, `--coder 32`, `--reset-every 0` (Q8 and F32) and, for `x-ray`, `--shuffle off --delta off`: none reproduces the 2026-10-31 figure, so that gap is not the coder |
| `host-phases-r118.csv` | thread milliseconds per token-stream of every Phase A sub-phase before and after R-118 |
| `host-kernel-microbench.txt` | `cargo test --release host_kernel_timing -- --ignored --nocapture` on the final build and the intermediate figures |

The aggregate tok/s of these runs are not throughput figures (builds, tests and other runs shared the machine).

Commands:

```
redukt compress --input-dir <dir> --output-dir <out> --jobs 12      # 10 KB windows
redukt compress --input-dir <dir> --output-dir <out> --jobs 5       # whole industry files
redukt decompress --input-dir <out> --output-dir <back> --jobs N
redukt compress --input <file> --output <a> --coder 32 | --reset-every 0 [--quant f32] | --shuffle off --delta off
```
