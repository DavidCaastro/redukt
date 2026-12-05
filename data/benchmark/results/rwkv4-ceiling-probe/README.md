# RWKV-4 169M ceiling probe (2026-12-04)

Kernel `rwkv4-ceiling-probe` version 2 (`notebooks/rwkv4-ceiling-probe.py`), Kaggle T4, one run, 8.7 minutes.
RWKV-4 Pile 169M (Apache-2.0 weights, `RWKV-4-Pile-169M-20220807-8023.pth`) in PyTorch, step mode, with softmax,
integer CDF (total 2^28) and interval lookup on the device; no Redukt binary, no CM. Same 24 segments of enwik8
and same tokenizer as `gpu-ceiling-probe/run-1` (Mamba-130M). The forward agrees with the Hugging Face reference
(max abs logit difference 8.8e-5, argmax 100 %).

Version 1 loaded the wrong file of the weights repository (the 4b variant, another design) and its ratio figures
were invalid; it is not kept. The run directory is `run-2` for that reason.

MEASURED (one run):

| | RWKV-4 169M | Mamba-130M (`gpu-ceiling-probe/run-1`) |
|---|---|---|
| bpb, backbone only, reset every 4096 tokens | 1.0199 (+10.3 %) | 0.9246 |
| bpb without reset, 16,384-token streams | 1.0263 (+0.6 % over its own reset figure) | collapses (R-108) |
| fp16 matrix products, fp32 state | 0.000 % loss | 0.000 % loss |
| tok/s, fp32, best N | 10,424 | 3,801 |
| tok/s, fp16 products, best N | **19,772 (72.9 KB/s)** | 4,999 |
| cost per raw GB at $0.25 per T4 hour | **$0.95** | $3.77 |
| recurrent state per stream | 46K floats (184 KB) | 590K floats (2.4 MB) |

Saturated from N = 512. Per row at N = 8192 (fp16 products): layers 0.031 ms, head 0.009 ms, softmax + CDF +
lookup 0.011 ms. Coder integers: identical run to run and when the other rows change; they differ across batch
shapes and, unlike the Mamba engine, also with the row position inside a fixed shape (34 % of steps identical).
The kernel log is not tracked (`*.log` is git-ignored).
