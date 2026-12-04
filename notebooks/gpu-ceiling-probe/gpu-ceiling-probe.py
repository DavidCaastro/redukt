#!/usr/bin/env python3
"""
Redukt — Fase 21: what a T4 can actually do with Mamba-130M (Kaggle T4, PyTorch, no Redukt binary).

After R-118 the CLI on a T4 spends 59 % of a token-stream in the plugin kernels (0.90 ms per row at every batch
size, about 4 % of the card's FP32 peak) and 29 % on the host. Before building R-119 / R-120 / R-121 this probe
measures the ceiling of the design they aim at, on the same card and the same weights, with library GEMMs:

  step     one token for N streams (what decompression must do): recurrent state on the device, batched layers,
           head, and the probability pipeline on the device (softmax -> integer frequencies -> cumulative sums ->
           interval of the coded token / search of a decoder target). The host would only see three integers.
  prefill  whole 4096-token segments at once (what compression can do, the tokens are known): layer by layer,
           GEMMs over B x T rows, the selective scan as a sequential loop over T (eager PyTorch, an upper bound
           of its cost: a scan kernel keeps the state in registers).

Variants: fp32; fp16 GEMMs with the scan in fp32; fp16 everywhere (tensor cores on the T4 need fp16).

Questions:
  1. tok/s of the step and of the prefill at N = 1 .. 4096 -> cost per raw GB.
  2. bits lost by fp16 against fp32 (backbone only, enwik8, state reset every 4096 tokens).
  3. Determinism: are the integers the coder would see identical (a) run to run, (b) for the same stream at
     another batch size or batch position, (c) between prefill and step? (c) is what lets an encoder prefill.

`SMOKE=1` runs the logic on a tiny random model on the CPU.

Launch (repo root, after scripts/kaggle-setup.sh):
    cp notebooks/gpu-ceiling-probe.py notebooks/gpu-ceiling-probe/
    python -m kaggle kernels push -p notebooks/gpu-ceiling-probe
    python -m kaggle kernels output <user>/gpu-ceiling-probe -p data/benchmark/results/gpu-ceiling-probe/run-1

Outputs (/kaggle/working): probe-report.txt, throughput.csv, accuracy.csv, determinism.csv.

Copyright 2026 Redukt Contributors. Apache-2.0 License.
"""

import csv
import math
import os
import subprocess
import sys
import time

import torch
import torch.nn.functional as F

SMOKE = os.environ.get("SMOKE") == "1"
WORK_DIR = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.path.abspath("gpu-probe-out")
HF_ID = "state-spaces/mamba-130m-hf"
ENWIK8_URL = "http://mattmahoney.net/dc/enwik8.zip"
T_SEG = 64 if SMOKE else 4096            # state reset period (R-108)
ACC_SEGMENTS = 3 if SMOKE else 24        # segments scored for the fp16 loss (about 370 KB of enwik8)
CDF_TOTAL = 1 << 28                      # R-124
USD_PER_HOUR = 0.25                      # T4 spot instance, the figure behind the $33-38 per GB of R-109
T_START = time.time()
REPORT = []
THROUGHPUT, ACCURACY, DETERMINISM = [], [], []


def log(msg):
    print(msg, flush=True)
    REPORT.append(msg)


def section(title):
    log(f"\n{'=' * 72}\n  {title}   [t+{(time.time() - T_START) / 60:.1f} min]\n{'=' * 72}")


def flush():
    os.makedirs(WORK_DIR, exist_ok=True)
    with open(os.path.join(WORK_DIR, "probe-report.txt"), "w") as f:
        f.write("\n".join(REPORT) + "\n")
    for name, rows in (("throughput.csv", THROUGHPUT), ("accuracy.csv", ACCURACY),
                       ("determinism.csv", DETERMINISM)):
        if rows:
            with open(os.path.join(WORK_DIR, name), "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


# ---------------------------------------------------------------- weights

def tiny_weights():
    g = torch.Generator().manual_seed(0)
    d, di, ds, dr, layers, vocab = 32, 64, 4, 4, 2, 512
    r = lambda *shape, s=0.2: torch.randn(*shape, generator=g) * s
    w = dict(emb=r(vocab, d, s=0.5), norm_f=torch.ones(d), eps=1e-5, layers=[])
    for _ in range(layers):
        w["layers"].append(dict(norm=torch.ones(d), in_w=r(2 * di, d), conv_w=r(di, 4), conv_b=r(di),
                                x_w=r(dr + 2 * ds, di), dt_w=r(di, dr), dt_b=r(di), a_log=r(di, ds).abs(),
                                d_vec=torch.ones(di), out_w=r(d, di)))
    return w, None, None


def hf_weights():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(HF_ID)
    model = AutoModelForCausalLM.from_pretrained(HF_ID, torch_dtype=torch.float32).eval()
    sd = model.state_dict()
    n_layers = model.config.num_hidden_layers
    w = dict(emb=sd["backbone.embeddings.weight"], norm_f=sd["backbone.norm_f.weight"],
             eps=float(model.config.layer_norm_epsilon), layers=[])
    for i in range(n_layers):
        p = f"backbone.layers.{i}."
        w["layers"].append(dict(norm=sd[p + "norm.weight"], in_w=sd[p + "mixer.in_proj.weight"],
                                conv_w=sd[p + "mixer.conv1d.weight"].squeeze(1), conv_b=sd[p + "mixer.conv1d.bias"],
                                x_w=sd[p + "mixer.x_proj.weight"], dt_w=sd[p + "mixer.dt_proj.weight"],
                                dt_b=sd[p + "mixer.dt_proj.bias"], a_log=sd[p + "mixer.A_log"],
                                d_vec=sd[p + "mixer.D"], out_w=sd[p + "mixer.out_proj.weight"]))
    return w, tok, model


class Engine:
    """Mamba-1 forward with explicit state. `gd` = dtype of GEMMs and activations, `sd` = dtype of the scan."""

    def __init__(self, w, device, gd, sd):
        self.device, self.gd, self.sd, self.eps = device, gd, sd, w["eps"]
        self.emb = w["emb"].to(device, gd)
        self.norm_f = w["norm_f"].to(device, torch.float32)
        self.vocab, self.d = self.emb.shape
        self.layers = []
        for lw in w["layers"]:
            L = dict(norm=lw["norm"].to(device, torch.float32), in_w=lw["in_w"].to(device, gd),
                     conv_w=lw["conv_w"].to(device, gd), conv_b=lw["conv_b"].to(device, gd),
                     x_w=lw["x_w"].to(device, gd), dt_w=lw["dt_w"].to(device, gd), dt_b=lw["dt_b"].to(device, gd),
                     a=(-torch.exp(lw["a_log"].float())).to(device, sd), d_vec=lw["d_vec"].to(device, sd),
                     out_w=lw["out_w"].to(device, gd))
            self.layers.append(L)
        self.di, self.ds = self.layers[0]["a"].shape
        self.dr = self.layers[0]["dt_w"].shape[1]

    def rms(self, x, w):
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps) * w).to(self.gd)

    def new_state(self, n):
        conv = [torch.zeros(n, self.di, 3, device=self.device, dtype=self.gd) for _ in self.layers]
        ssm = [torch.zeros(n, self.di, self.ds, device=self.device, dtype=self.sd) for _ in self.layers]
        return conv, ssm

    def step_hidden(self, tokens, state):
        """One token per stream; updates `state` in place. Returns the final hidden rows (before the head)."""
        conv, ssm = state
        dr, ds, di, sd, gd = self.dr, self.ds, self.di, self.sd, self.gd
        x = self.emb[tokens]
        for li, L in enumerate(self.layers):
            xz = F.linear(self.rms(x, L["norm"]), L["in_w"])
            xs, z = xz[:, :di], xz[:, di:]
            c = (conv[li] * L["conv_w"][:, :3]).sum(-1) + xs * L["conv_w"][:, 3] + L["conv_b"]
            conv[li] = torch.cat([conv[li][:, :, 1:], xs.unsqueeze(-1)], dim=-1)
            xs = F.silu(c)
            zp = F.linear(xs, L["x_w"])
            dt = F.softplus(F.linear(zp[:, :dr], L["dt_w"], L["dt_b"])).to(sd)
            bm, cm = zp[:, dr:dr + ds].to(sd), zp[:, dr + ds:].to(sd)
            xss = xs.to(sd)
            ssm[li] = ssm[li] * torch.exp(dt.unsqueeze(-1) * L["a"]) + (dt * xss).unsqueeze(-1) * bm.unsqueeze(1)
            y = (ssm[li] * cm.unsqueeze(1)).sum(-1) + L["d_vec"] * xss
            x = x + F.linear(y.to(gd) * F.silu(z), L["out_w"])
        return self.rms(x, self.norm_f)

    def head(self, hidden):
        return F.linear(hidden, self.emb)

    def prefill_hidden(self, tokens, timers=None):
        """Whole segments [B, T] from a fresh state. Returns hidden [B, T, d]."""
        dr, ds, di, sd, gd = self.dr, self.ds, self.di, self.sd, self.gd
        b, t = tokens.shape
        x = self.emb[tokens]
        lap = time.time()

        def mark(key):
            nonlocal lap
            if timers is not None:
                sync(self.device)
                now = time.time()
                timers[key] = timers.get(key, 0.0) + now - lap
                lap = now

        for L in self.layers:
            xz = F.linear(self.rms(x, L["norm"]), L["in_w"])
            xs, z = xz[..., :di], xz[..., di:]
            c = F.conv1d(xs.transpose(1, 2), L["conv_w"].unsqueeze(1), L["conv_b"], padding=3, groups=di)[..., :t]
            xs = F.silu(c).transpose(1, 2)
            zp = F.linear(xs, L["x_w"])
            dt = F.softplus(F.linear(zp[..., :dr], L["dt_w"], L["dt_b"])).to(sd)
            bm, cm = zp[..., dr:dr + ds].to(sd), zp[..., dr + ds:].to(sd)
            xss = xs.to(sd)
            mark("gemm")
            state = torch.zeros(b, di, ds, device=self.device, dtype=sd)
            ys = torch.empty(b, t, di, device=self.device, dtype=sd)
            dtx = dt * xss
            for i in range(t):
                da = torch.exp(dt[:, i].unsqueeze(-1) * L["a"])
                state = state * da + dtx[:, i].unsqueeze(-1) * bm[:, i].unsqueeze(1)
                ys[:, i] = (state * cm[:, i].unsqueeze(1)).sum(-1)
            y = ys + L["d_vec"] * xss
            mark("scan")
            x = x + F.linear(y.to(gd) * F.silu(z), L["out_w"])
            del xz, xs, z, c, zp, dt, bm, cm, xss, ys, y, dtx
            mark("gemm")
        out = self.rms(x, self.norm_f)
        mark("gemm")
        return out


def device_code(logits, targets):
    """Probability pipeline on the device: integer frequencies and the interval of `targets`.

    Returns (low, freq, total) per row: all the host of an encoder needs. A decoder sends a value in [0, total)
    and reads the symbol back with `device_decode`."""
    p = torch.softmax(logits.float(), dim=-1)
    freq = (p * float(CDF_TOTAL - logits.shape[-1])).to(torch.int32) + 1
    cum = torch.cumsum(freq, dim=-1, dtype=torch.int32)
    f = freq.gather(1, targets.unsqueeze(1)).squeeze(1)
    hi = cum.gather(1, targets.unsqueeze(1)).squeeze(1)
    return hi - f, f, cum[:, -1], cum


def device_decode(cum, value):
    """Symbol whose interval holds `value` (what the device answers to a decoder)."""
    return torch.searchsorted(cum, value.unsqueeze(1), right=True).squeeze(1)


# ---------------------------------------------------------------- data

def run(cmd):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"command failed: {cmd}\n{r.stderr[-1500:]}")
    return r.stdout


def load_tokens(tok):
    """(ids, byte length of every token) for the first bytes of enwik8."""
    if SMOKE:
        g = torch.Generator().manual_seed(1)
        ids = torch.randint(0, 512, (T_SEG * (ACC_SEGMENTS + 1),), generator=g).tolist()
        return ids, [3] * len(ids)
    data = os.path.join(WORK_DIR, "data")
    os.makedirs(data, exist_ok=True)
    run(f"curl -sL --retry 3 {ENWIK8_URL} -o {data}/enwik8.zip && unzip -o -q {data}/enwik8.zip -d {data}")
    raw = open(os.path.join(data, "enwik8"), "rb").read(600_000)
    text = raw.decode("utf-8", errors="ignore")
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = enc["input_ids"]
    nbytes = [len(text[a:b].encode("utf-8")) for a, b in enc["offset_mapping"]]
    for name in ("enwik8", "enwik8.zip"):
        os.remove(os.path.join(data, name))
    log(f"  enwik8: {len(text.encode('utf-8')):,d} bytes -> {len(ids):,d} tokens "
        f"({sum(nbytes) / len(ids):.3f} bytes per token)")
    return ids, nbytes


# ---------------------------------------------------------------- checks

VARIANTS = [("fp32", torch.float32, torch.float32), ("fp16 gemm + fp32 scan", torch.float16, torch.float32),
            ("fp16", torch.float16, torch.float16)]


def reference_check(w, tok, model, device):
    section("2. Implementation against the HF reference (fp32)")
    if model is None:
        log("  smoke: no reference model")
        return
    eng = Engine(w, device, torch.float32, torch.float32)
    ids = tok("The quick brown fox jumps over the lazy dog. " * 4, add_special_tokens=False)["input_ids"]
    x = torch.tensor([ids], device=device)
    model = model.to(device)
    with torch.no_grad():
        ref = model(input_ids=x).logits[0]
        pre = eng.head(eng.prefill_hidden(x)[0])
        state = eng.new_state(1)
        stp = torch.stack([eng.head(eng.step_hidden(x[:, i], state))[0] for i in range(x.shape[1])])
    log(f"  {x.shape[1]} tokens: prefill vs HF max abs diff {float((pre - ref).abs().max()):.3e}; "
        f"step vs HF {float((stp - ref).abs().max()):.3e}; argmax agreement "
        f"{float((pre.argmax(-1) == ref.argmax(-1)).float().mean()):.3f} / "
        f"{float((stp.argmax(-1) == ref.argmax(-1)).float().mean()):.3f}")
    model.to("cpu")
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()


def accuracy(w, ids, nbytes, device):
    """Code lengths of ACC_SEGMENTS segments per variant (step mode), and the integers of each run."""
    section("3. Bits lost by fp16 (backbone only, step mode, reset every segment)")
    segs = torch.tensor([ids[s * T_SEG:(s + 1) * T_SEG] for s in range(ACC_SEGMENTS)], device=device)
    scored_bytes = sum(sum(nbytes[s * T_SEG + 1:(s + 1) * T_SEG]) for s in range(ACC_SEGMENTS))
    kept, base = {}, None
    for name, gd, sd in VARIANTS:
        eng = Engine(w, device, gd, sd)
        state = eng.new_state(ACC_SEGMENTS)
        ce_bits = cdf_bits = 0.0
        ints = []
        t0 = time.time()
        with torch.inference_mode():
            for i in range(T_SEG - 1):
                logits = eng.head(eng.step_hidden(segs[:, i], state))
                tgt = segs[:, i + 1]
                lo, f, total, _ = device_code(logits, tgt)
                logp = torch.log_softmax(logits.double(), dim=-1).gather(1, tgt.unsqueeze(1))
                ce_bits += float(-logp.sum()) / math.log(2.0)
                cdf_bits += float(torch.log2(total.double() / f.double()).sum())
                ints.append(torch.stack([lo, f, total], dim=1).cpu())
        kept[name] = torch.stack(ints, dim=1)                   # [segments, T-1, 3]
        bpb, bpb_cdf = ce_bits / scored_bytes, cdf_bits / scored_bytes
        base = base or bpb_cdf
        ACCURACY.append(dict(variant=name, segments=ACC_SEGMENTS, tokens=ACC_SEGMENTS * (T_SEG - 1),
                             bytes=scored_bytes, ce_bpb=f"{bpb:.5f}", cdf_bpb=f"{bpb_cdf:.5f}",
                             vs_fp32_pct=f"{(bpb_cdf / base - 1) * 100:+.3f}", seconds=f"{time.time() - t0:.1f}"))
        log(f"  {name:24s} cross-entropy {bpb:.5f} bpb, integer CDF {bpb_cdf:.5f} bpb "
            f"({(bpb_cdf / base - 1) * 100:+.3f} % vs fp32)  [{time.time() - t0:.0f} s]")
        del eng, state
        flush()
    return segs, kept


def same(a, b):
    return float((a == b).all(dim=-1).float().mean())


def determinism(w, segs, kept, device):
    section("4. Determinism of the integers the coder would see")
    steps = min(T_SEG - 1, 48 if SMOKE else 256)
    for name, gd, sd in VARIANTS:
        eng = Engine(w, device, gd, sd)

        def run_step(rows, pad_to=0, position=0, pad_seg=1):
            """Integers of stream `rows[0]` coded inside a batch; other rows are copies of segment `pad_seg`."""
            n = max(pad_to, len(rows))
            toks = segs[[pad_seg % len(segs)] * n].clone()
            for k, r in enumerate(rows):
                toks[(position + k) % n] = segs[r]
            state = eng.new_state(n)
            out = []
            with torch.inference_mode():
                for i in range(steps):
                    lo, f, total, _ = device_code(eng.head(eng.step_hidden(toks[:, i], state)), toks[:, i + 1])
                    out.append(torch.stack([lo, f, total], dim=1)[position].cpu())
            return torch.stack(out)

        big, far = (16, 7) if SMOKE else (128, 77)
        ref = run_step([0])
        fixed = run_step([0], pad_to=big, position=far)
        checks = [("run to run (N=1 twice)", run_step([0])),
                  ("N=1 vs N=8, position 0", run_step([0], pad_to=8)),
                  ("N=1 vs N=8, position 5", run_step([0], pad_to=8, position=5)),
                  ("N=1 vs N=128, position 77", run_step([0], pad_to=big, position=far)),
                  ("N=1 vs accuracy run (N=%d)" % len(segs), kept[name][0, :steps])]
        with torch.inference_mode():
            hid = eng.prefill_hidden(segs[:2])
            pre = []
            for r in range(2):
                lo, f, total, _ = device_code(eng.head(hid[r, :T_SEG - 1]), segs[r, 1:])
                pre.append(torch.stack([lo, f, total], dim=1).cpu())
        checks.append(("prefill (B=2) vs step, segment 0, %d tokens" % (T_SEG - 1), None))
        # Fixed batch shape: does a row depend on what the other rows hold, or on where it sits?
        shaped = [("fixed N=%d: other rows changed" % big, run_step([0], pad_to=big, position=far, pad_seg=2)),
                  ("fixed N=%d: position %d vs 3" % (big, far), run_step([0], pad_to=big, position=3))]
        for label, got in shaped:
            frac = same(fixed, got)
            first = int((~(fixed == got).all(dim=-1)).float().argmax()) if frac < 1.0 else -1
            DETERMINISM.append(dict(variant=name, check=label, identical_fraction=f"{frac:.5f}",
                                    first_difference_at=first))
            log(f"  {name:24s} {label:44s} identical {frac * 100:7.3f} %  first difference at {first}")
        for label, got in checks:
            if got is None:
                frac = same(pre[0], kept[name][0])
                first = int((~(pre[0] == kept[name][0]).all(dim=-1)).float().argmax()) if frac < 1.0 else -1
            else:
                frac = same(ref, got)
                first = int((~(ref == got).all(dim=-1)).float().argmax()) if frac < 1.0 else -1
            DETERMINISM.append(dict(variant=name, check=label, identical_fraction=f"{frac:.5f}",
                                    first_difference_at=first))
            log(f"  {name:24s} {label:44s} identical {frac * 100:7.3f} %  first difference at {first}")
        del eng, hid
        flush()


def throughput(w, device):
    section("5. Throughput")
    sizes = [1, 4, 16] if SMOKE else [1, 16, 128, 512, 2048, 4096]
    bytes_per_token = BYTES_PER_TOKEN[0]
    for name, gd, sd in VARIANTS:
        eng = Engine(w, device, gd, sd)
        for n in sizes:
            try:
                g = torch.Generator().manual_seed(n)
                toks = torch.randint(0, eng.vocab, (40, n), generator=g).to(device)
                state = eng.new_state(n)
                tb = th = tp = 0.0
                reps = 0
                with torch.inference_mode():
                    for i in range(3 if SMOKE else 24):
                        sync(device)
                        t0 = time.time()
                        hidden = eng.step_hidden(toks[i], state)
                        sync(device)
                        t1 = time.time()
                        logits = eng.head(hidden)
                        sync(device)
                        t2 = time.time()
                        lo, f, total, cum = device_code(logits, toks[i + 1])
                        sym = device_decode(cum, lo + f // 2)
                        sync(device)
                        t3 = time.time()
                        if i >= (1 if SMOKE else 4):
                            tb, th, tp, reps = tb + t1 - t0, th + t2 - t1, tp + t3 - t2, reps + 1
                        assert bool((sym == toks[i + 1]).all()), "device decode disagrees with the coded symbol"
                per = lambda secs: secs * 1e3 / reps
                tok_s = n * reps / (tb + th + tp)
                usd_gb = USD_PER_HOUR / (tok_s * bytes_per_token * 3600 / 1e9)
                THROUGHPUT.append(dict(mode="step", variant=name, streams=n, layers_ms=f"{per(tb):.3f}",
                                       head_ms=f"{per(th):.3f}", pipeline_ms=f"{per(tp):.3f}", scan_ms="",
                                       tok_s=f"{tok_s:.0f}", kb_s=f"{tok_s * bytes_per_token / 1e3:.1f}",
                                       usd_per_gb=f"{usd_gb:.3f}"))
                log(f"  step    {name:24s} N={n:<5d} layers {per(tb):8.2f} ms  head {per(th):7.2f}  pipeline "
                    f"{per(tp):7.2f}  -> {tok_s:9.0f} tok/s  {tok_s * bytes_per_token / 1e3:8.1f} KB/s  "
                    f"${usd_gb:.3f}/GB")
                del state, toks, hidden, logits, cum
            except RuntimeError as e:      # out of memory at the largest sizes
                log(f"  step    {name:24s} N={n:<5d} skipped: {str(e).splitlines()[0][:90]}")
            if device.type == "cuda":
                torch.cuda.empty_cache()
            flush()
        for b in ([2] if SMOKE else [8, 32]):
            try:
                g = torch.Generator().manual_seed(b)
                toks = torch.randint(0, eng.vocab, (b, T_SEG), generator=g).to(device)
                timers = {}
                with torch.inference_mode():
                    sync(device)
                    t0 = time.time()
                    hid = eng.prefill_hidden(toks, timers)
                    sync(device)
                    t1 = time.time()
                    flat, tg = hid[:, :T_SEG - 1].reshape(-1, eng.d), toks[:, 1:].reshape(-1)
                    for s in range(0, flat.shape[0], 4096):
                        device_code(eng.head(flat[s:s + 4096]), tg[s:s + 4096])
                    sync(device)
                    t2 = time.time()
                n_tok = b * T_SEG
                gemm, scan, head = timers.get("gemm", 0.0), timers.get("scan", 0.0), t2 - t1
                for label, secs in (("prefill", t2 - t0), ("prefill without the scan loop", gemm + head)):
                    tok_s = n_tok / secs
                    usd_gb = USD_PER_HOUR / (tok_s * bytes_per_token * 3600 / 1e9)
                    THROUGHPUT.append(dict(mode=label, variant=name, streams=b, layers_ms=f"{gemm * 1e3:.0f}",
                                           head_ms=f"{head * 1e3:.0f}", pipeline_ms="", scan_ms=f"{scan * 1e3:.0f}",
                                           tok_s=f"{tok_s:.0f}", kb_s=f"{tok_s * bytes_per_token / 1e3:.1f}",
                                           usd_per_gb=f"{usd_gb:.3f}"))
                    log(f"  {label:30s} {name:22s} B={b:<3d} gemm {gemm:6.2f} s  scan {scan:6.2f} s  head+pipeline "
                        f"{head:6.2f} s -> {tok_s:9.0f} tok/s  {tok_s * bytes_per_token / 1e3:8.1f} KB/s  "
                        f"${usd_gb:.3f}/GB")
                del hid, toks, flat
            except RuntimeError as e:
                log(f"  prefill {name:24s} B={b:<3d} skipped: {str(e).splitlines()[0][:90]}")
            if device.type == "cuda":
                torch.cuda.empty_cache()
            flush()
        del eng


BYTES_PER_TOKEN = [3.8]


def main():
    os.makedirs(WORK_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    section("1. Setup")
    log(f"  torch {torch.__version__}, device {device}"
        + (f", {torch.cuda.get_device_name(0)}" if device.type == "cuda" else ""))
    global VARIANTS
    if device.type != "cuda":
        VARIANTS = VARIANTS[:1]            # half-precision GEMMs are a GPU feature
    w, tok, model = tiny_weights() if SMOKE else hf_weights()
    ids, nbytes = load_tokens(tok)
    BYTES_PER_TOKEN[0] = sum(nbytes) / len(nbytes)
    reference_check(w, tok, model, device)
    segs, kept = accuracy(w, ids, nbytes, device)
    determinism(w, segs, kept, device)
    throughput(w, device)
    log(f"\nDONE in {(time.time() - T_START) / 60:.1f} min")


if __name__ == "__main__":
    try:
        main()
    finally:
        flush()
