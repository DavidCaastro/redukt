# Kernel ceiling probe (Fase 22 gates 2 and 3, R-127 / R-128)

`notebooks/kernel-ceiling-probe.py`; analysis in `docs/internal/research/fase22-gpu-native-engine-2026-12-05.md`,
sections 4b, 4c and 7. Kaggle T4, no model, random data with the shapes of RWKV-4 169M, 2026-12-05, one run each.

| Directory | Kernel version | Content |
|---|---|---|
| `run-1/` | 2 (0.5 min) | products through `cublasGemmEx`, six fused layer kernels, pipeline kernels, sum of parts. **Its fp16 -> fp16 rows are void** (scalars passed as fp32 where cuBLAS reads fp16: alpha = 0, nothing multiplied) and so are the two summary rows built on them |
| `run-2/` | 3 (1.3 min) | the same with the scalars fixed, int8 outputs padded to a multiple of 4, and a synthetic step run back to back for 20 s (section 5 of the report) |

Files: `probe-report.txt`, `products.csv` (one product of each shape), `parts.csv` (kernels and pipeline),
`summary.csv` (sums and the sustained step).

Result (`run-2`): exact products exist at tensor-core speed (fp16 operands with fp32 accumulation 31-42 TFLOPS on
the layer shapes, int8 with int32 accumulation 41-70; both equal an int64 product); column chunks through the
library cost 10x; the head runs at 12-13 TFLOPS and int8 -> int32 refuses it (status 15); the fused layer
kernels are bit for bit identical to the PyTorch operations and 19x faster (0.0058 ms per row and step); the
division-free pipeline costs 0.00185-0.0031 ms per row. **Sustained synthetic step: 203.5 ms per 8,192 rows =
40,252 tok/s = $0.468 per raw GB, against the 57,000 tok/s of the text threshold**; the card is power-capped
(throttle mask 0x4, clock 1,485 -> 1,260 MHz, 70 C). Gate 3 not met; the phase stopped.
