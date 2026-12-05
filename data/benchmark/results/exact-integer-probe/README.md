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
| `local/run-4-portable-engine.txt` | `VARIANTS=pipe2,8:12:m:p,8:10:m:p SKIP_DETERMINISM=1` (script with the portable engine) | division-free pipeline -0.004 %; portable engine (no library exp / sigmoid / layer-norm reductions) W8 A12 +0.08 %, W8 A10 +0.95 %; two-level decoder search finds the token |
| `local/run-5-dickens-enwik8-calibration.txt` | `LOCAL_ENWIK8=dickens LOCAL_CAL=enwik8 VARIANTS=8:12:m:p SKIP_DETERMINISM=1` | scales calibrated on enwik8, scored on 31 KB of `dickens`: fp32 0.83985 bpb, portable W8 A12 +0.42 % |
| `local/run-6-head-a10-a11.txt` | `VARIANTS=8:12:m:p:10,8:12:m:p:11 SKIP_DETERMINISM=1` | 10-bit activations into the head only (one exact chunk): +0.16 % in total; 11 bits (two chunks): +0.10 % |
| `local/run-7-head-a8-w7a11-w6a12.txt` | `VARIANTS=8:12:m:p:8,7:11:m:p,6:12:m:p SKIP_DETERMINISM=1` | 8-bit activations into the head +2.54 %; W7 A11 +0.53 %; W6 A12 +1.35 %; the 3072-wide matrices still need 3-4 chunks |

`run-1/` is the Kaggle T4 run of version 2 of the kernel (2026-12-05, 17 min, 24 segments of enwik8 = 359 KB):
`probe-report.txt`, `accuracy.csv`, `determinism.csv`, `throughput.csv`. fp32 1.01988 bpb; exact W8 A12 with
maximum clipping -0.06 %, W8 A10 +0.66 %, W8 A8 +9.6 %; exact engines 100 % identical across batch shapes and
rows; **GPU against CPU only 3-18 % identical** (library `exp`, `sigmoid`, layer norm); 5,177-6,982 tok/s as
PyTorch operations ($2.70-3.64 per raw GB). 
`run-2/` is version 3 of the kernel (same day, 25 min, same segments) with the portable engine: **portable W8
A12 -0.05 % bpb, 100 % identical across batch shapes, rows and between the T4 and the CPU** (the exact engine
with library functions: 3.1 % against the CPU); portable W8 A10 +0.63 %, also 100 %; division-free pipeline
+0.001 %; 3,944-5,405 tok/s as PyTorch operations.
