# Cross-OS gate for the 64-bit coder (R-124) and the SIMD host kernels (R-118) — 2026-12-04

Kaggle CPU kernel `notebooks/r124-linux-gate.py`: Linux x86-64, Intel Xeon 2.2 GHz (4 vCPU, AVX2, no AVX-512),
rustc 1.100.1. Report: `docs/internal/research/fase21-r118-host-kernels-2026-12-04.md`, section 4.

| Run | Commit | Result |
|---|---|---|
| `run-1` | ecd8bdd | product checks 15/15; the two `cargo test` rows failed: five integration tests did not find the binary (test harness; fixed in f988839) |
| `run-2` | f988839 | product checks 15/15; `golden_fixtures_are_pinned` failed: the new Linux fixtures were git-ignored and missing from the commit (fixed in 8d5a067) |
| `run-3` | 8d5a067 | **17/17**, including 329 + 3 + 6 tests with and without `REDUKT_NO_SIMD=1` |

Each run holds `linux-gate.csv` (one row per check: bytes, sha256, expected sha256), `linux-gate-report.txt` and
the kernel log. The archives the kernel wrote are not tracked here (`*.rdkt` is ignored); the two that matter are
`data/test-fixtures/linux-x86_64/enwik8.10k.{q8,f32}.rdkt`.

Product checks: `golden.rdkt` and `golden-coder32.rdkt` reproduced byte for byte and decoded; enwik8 10 KB Q8
(1,184 B, `3be9661a…`), 10 KB F32 (1,180 B, `f1bdf91d…`) and 100 KB Q8 (12,334 B, `7172a652…`) equal to the Windows
archives, with roundtrip; the scalar tier writes the same archive and each tier decodes the other; a Windows-written
archive decodes on Linux.
