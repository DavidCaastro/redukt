# GPU ceiling probe (Fase 21, 2026-12-04)

Kernel `gpu-ceiling-probe` version 2 (`notebooks/gpu-ceiling-probe.py`), Kaggle T4, one run, 8.1 minutes.
Mamba-130M in PyTorch with softmax, integer CDF (total 2^28) and interval lookup on the device; no Redukt
binary, no CM. Analysis: `docs/internal/research/fase21-r118-host-kernels-2026-12-04.md`, section 8.

| File | Content |
|---|---|
| `run-1/probe-report.txt` | the full report printed by the kernel |
| `run-1/accuracy.csv` | bpb per numeric variant (step mode, 24 segments, 359 KB of enwik8) |
| `run-1/determinism.csv` | fraction of steps with identical coder integers, per check |
| `run-1/throughput.csv` | tok/s, KB/s and $/GB ($0.25 per T4 hour) per mode, variant and batch |

Headline (MEASURED, one run): fp16 products + fp32 scan lose 0.000 % bpb; best valid point 4,999 tok/s
(step, N = 2048) = $3.77 per raw GB; integers differ across batch shapes and between prefill and step; the
fp16-only variant yields NaN, so its timings (including every prefill row) are of a pipeline with wrong numbers.
The kernel log is not tracked (`*.log` is git-ignored).
