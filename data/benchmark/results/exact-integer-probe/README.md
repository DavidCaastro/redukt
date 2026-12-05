# Exact-integer engine probe (Fase 22 gate 1, R-126)

`notebooks/exact-integer-probe.py`; analysis in `docs/internal/research/fase22-gpu-native-engine-2026-12-05.md`,
section 4.

`local/` holds three laptop runs (i5-1235U, CPU, RWKV-4 Pile 169M, first 2 segments of enwik8 = 30 KB,
2026-12-05), each the report printed by the script:

| File | Environment besides `LOCAL_ENWIK8`, `ACC_SEGMENTS=2`, `SKIP_THROUGHPUT=1` | Content |
|---|---|---|
| `local/run-1-quantile-clip.txt` | `DET_STEPS=48 DET_BIG=16` (script before the variant option) | W8 A8 / A10 / A12 clipped at the 0.9999 quantile: +3.9 / +2.3 / +2.2 %; identity across batch shapes 100 % |
| `local/run-2-pipeline-and-max-clip.txt` | `VARIANTS=pipe,8:12:m,10:12:q,12:12:q SKIP_DETERMINISM=1` | integer pipeline alone 0.000 %; W8 A12 clipped at the maximum +0.10 %; stopped before W10 / W12 (17-512 chunks per matrix, not needed) |
| `local/run-3-max-clip-a8-a10.txt` | `VARIANTS=8:8:m,8:10:m SKIP_DETERMINISM=1` | W8 A8 +8.8 %, W8 A10 +0.80 % |

The GPU run (24 segments, GPU == CPU identity, tok/s) goes to `run-1/` when the Kaggle kernel completes.
