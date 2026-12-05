#!/usr/bin/env python3
"""
Redukt — Fase 22 gate 0: does a vector-state backbone scale on a T4? (Kaggle T4, PyTorch, no Redukt binary.)

The ceiling probe of 2026-12-04 measured Mamba-130M with library kernels at 4,999 tok/s on a T4 ($3.77 per raw
GB), saturated from N = 512. DERIVED cause: the recurrent state. Mamba-130M carries 24 x 1536 x 16 = 590K floats
per stream (2.4 MB, read and written every token); RWKV-4 169M carries 12 x 5 x 768 = 46K floats (184 KB, 13x
less) with the same matrix work per token (~131M multiply-adds, head included). If the state traffic is the wall,
the same card should run RWKV-4 an order of magnitude faster. This probe measures that hypothesis before any
model is designed or trained around it:

  1. bpb of RWKV-4 169M (Pile) on the same 24 segments of enwik8 as the Mamba probe (0.92456 bpb), with the state
     reset every 4096 tokens and without reset on 16,384-token streams (RWKV does not collapse with length).
  2. tok/s in step mode at N = 1 .. 8192 with softmax, integer CDF and interval lookup on the device, in fp32 and
     with fp16 matrix products (state arithmetic in fp32) -> cost per raw GB.
  3. Determinism of the integers the coder would see: run to run, inside a fixed batch shape, across shapes.

`SMOKE=1` runs the logic on a tiny random model on the CPU.

Launch (repo root, after scripts/kaggle-setup.sh):
    cp notebooks/rwkv4-ceiling-probe.py notebooks/rwkv4-ceiling-probe/
    python -m kaggle kernels push -p notebooks/rwkv4-ceiling-probe
    python -m kaggle kernels output <user>/rwkv4-ceiling-probe -p data/benchmark/results/rwkv4-ceiling-probe/run-1

Outputs (/kaggle/working): probe-report.txt, throughput.csv, accuracy.csv, determinism.csv.

Copyright 2026 Redukt Contributors. Apache-2.0 License.
"""

import csv
import math
import os
import subprocess
import time

import torch
import torch.nn.functional as F

SMOKE = os.environ.get("SMOKE") == "1"
WORK_DIR = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.path.abspath("gpu-probe-out")
WEIGHTS_REPO = "BlinkDL/rwkv-4-pile-169m"
TOKENIZER_ID = "EleutherAI/gpt-neox-20b"       # the 20B tokenizer of the Pile models (also Mamba-130M's)
HF_REFERENCE = "RWKV/rwkv-4-169m-pile"
ENWIK8_URL = "http://mattmahoney.net/dc/enwik8.zip"
T_SEG = 64 if SMOKE else 4096            # state reset period of the Mamba probe (R-108)
ACC_SEGMENTS = 4 if SMOKE else 24        # the same 24 segments as the Mamba probe
LONG_STREAMS = 2 if SMOKE else 6         # streams of ACC_SEGMENTS / LONG_STREAMS segments without reset
MAMBA_BPB = 0.92456                      # Mamba-130M fp32 on these segments (gpu-ceiling-probe run-1)
CDF_TOTAL = 1 << 28                      # R-124
USD_PER_HOUR = 0.25                      # T4 spot instance, as in the Mamba probe
T_START = time.time()
REPORT = []
THROUGHPUT, ACCURACY, DETERMINISM = [], [], []
BYTES_PER_TOKEN = [3.7]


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
    d, layers, vocab = 32, 2, 512
    r = lambda *shape, s=0.2: torch.randn(*shape, generator=g) * s
    u = lambda: torch.rand(d, generator=g)
    ln = lambda: (torch.ones(d), torch.zeros(d))
    w = dict(emb=r(vocab, d, s=0.5), ln0=ln(), ln_out=ln(), head=r(vocab, d), layers=[])
    for _ in range(layers):
        w["layers"].append(dict(ln1=ln(), ln2=ln(), tmk=u(), tmv=u(), tmr=u(), tf=r(d), td=-torch.exp(r(d)),
                                kw=r(d, d), vw=r(d, d), rw=r(d, d), ow=r(d, d), fk=u(), fr=u(),
                                fkw=r(4 * d, d), fvw=r(d, 4 * d), frw=r(d, d)))
    return w, None


def pile_weights():
    from huggingface_hub import hf_hub_download, list_repo_files
    from transformers import AutoTokenizer
    files = sorted(f for f in list_repo_files(WEIGHTS_REPO) if f.endswith(".pth"))
    name = [f for f in files if "RWKV-4-Pile-169M" in f][0]      # 4a / 4b in the same repo are other designs
    log(f"  weights: {WEIGHTS_REPO} / {name}  (repo files: {files})")
    sd = torch.load(hf_hub_download(WEIGHTS_REPO, name), map_location="cpu")
    sd = {k: v.float() for k, v in sd.items()}
    n_layers = 1 + max(int(k.split(".")[1]) for k in sd if k.startswith("blocks."))
    ln = lambda p: (sd[p + ".weight"], sd[p + ".bias"])
    w = dict(emb=sd["emb.weight"], ln0=ln("blocks.0.ln0"), ln_out=ln("ln_out"), head=sd["head.weight"], layers=[])
    for i in range(n_layers):
        a, f = f"blocks.{i}.att.", f"blocks.{i}.ffn."
        w["layers"].append(dict(
            ln1=ln(f"blocks.{i}.ln1"), ln2=ln(f"blocks.{i}.ln2"),
            tmk=sd[a + "time_mix_k"].flatten(), tmv=sd[a + "time_mix_v"].flatten(),
            tmr=sd[a + "time_mix_r"].flatten(), tf=sd[a + "time_first"].flatten(),
            td=-torch.exp(sd[a + "time_decay"].flatten()),
            kw=sd[a + "key.weight"], vw=sd[a + "value.weight"], rw=sd[a + "receptance.weight"],
            ow=sd[a + "output.weight"], fk=sd[f + "time_mix_k"].flatten(), fr=sd[f + "time_mix_r"].flatten(),
            fkw=sd[f + "key.weight"], fvw=sd[f + "value.weight"], frw=sd[f + "receptance.weight"]))
    params = sum(v.numel() for v in sd.values())
    log(f"  {n_layers} layers, d = {w['emb'].shape[1]}, vocab = {w['emb'].shape[0]}, {params / 1e6:.1f} M parameters")
    return w, AutoTokenizer.from_pretrained(TOKENIZER_ID)


class Engine:
    """RWKV-4 forward with explicit state. `gd` = dtype of the matrix products; the state arithmetic is fp32."""

    GEMMS = ("kw", "vw", "rw", "ow", "fkw", "fvw", "frw")

    def __init__(self, w, device, gd, wide=()):
        self.device, self.gd = device, gd
        f32 = lambda t: t.to(device, torch.float32)
        self.emb = f32(F.layer_norm(w["emb"], w["emb"].shape[-1:], *w["ln0"]))     # ln0 folded into the table
        self.ln_out = tuple(f32(t) for t in w["ln_out"])
        self.head_w = w["head"].to(device, gd)
        self.vocab, self.d = w["emb"].shape
        self.layers = []
        for lw in w["layers"]:
            L = {k: (v.to(device, torch.float32 if k in wide else gd) if k in self.GEMMS else
                     tuple(f32(t) for t in v) if isinstance(v, tuple) else f32(v)) for k, v in lw.items()}
            self.layers.append(L)

    def new_state(self, n):
        z = lambda: torch.zeros(n, self.d, device=self.device)
        return [dict(xa=z(), xf=z(), aa=z(), bb=z(), pp=torch.full((n, self.d), -1e30, device=self.device))
                for _ in self.layers]

    def mm(self, x, w):
        return F.linear(x.to(w.dtype), w).float()

    def step_hidden(self, tokens, state):
        """One token per stream; updates `state` in place. Returns the final hidden rows (before the head)."""
        x = self.emb[tokens]
        for L, s in zip(self.layers, state):
            xx = F.layer_norm(x, (self.d,), *L["ln1"])
            xk = xx * L["tmk"] + s["xa"] * (1 - L["tmk"])
            xv = xx * L["tmv"] + s["xa"] * (1 - L["tmv"])
            xr = xx * L["tmr"] + s["xa"] * (1 - L["tmr"])
            s["xa"] = xx
            r = torch.sigmoid(self.mm(xr, L["rw"]))
            k, v = self.mm(xk, L["kw"]), self.mm(xv, L["vw"])
            ww = L["tf"] + k
            qq = torch.maximum(s["pp"], ww)
            e1, e2 = torch.exp(s["pp"] - qq), torch.exp(ww - qq)
            wkv = (e1 * s["aa"] + e2 * v) / (e1 * s["bb"] + e2)
            ww = s["pp"] + L["td"]
            qq = torch.maximum(ww, k)
            e1, e2 = torch.exp(ww - qq), torch.exp(k - qq)
            s["aa"], s["bb"], s["pp"] = e1 * s["aa"] + e2 * v, e1 * s["bb"] + e2, qq
            x = x + self.mm(r * wkv, L["ow"])
            xx = F.layer_norm(x, (self.d,), *L["ln2"])
            xk = xx * L["fk"] + s["xf"] * (1 - L["fk"])
            xr = xx * L["fr"] + s["xf"] * (1 - L["fr"])
            s["xf"] = xx
            r = torch.sigmoid(self.mm(xr, L["frw"]))
            k = torch.relu(self.mm(xk, L["fkw"])).square()
            x = x + r * self.mm(k, L["fvw"])
        return F.layer_norm(x, (self.d,), *self.ln_out)

    def head(self, hidden):
        return self.mm(hidden, self.head_w)


def device_code(logits, targets):
    """Probability pipeline on the device: integer frequencies and the interval of `targets`."""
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
    os.rmdir(data)
    log(f"  enwik8: {len(text.encode('utf-8')):,d} bytes -> {len(ids):,d} tokens "
        f"({sum(nbytes) / len(ids):.3f} bytes per token)")
    return ids, nbytes


# ---------------------------------------------------------------- checks

# (name, dtype of the matrix products, matrices kept in fp32). The input of the FFN value matrix is a square
# and can leave the fp16 range.
VARIANTS = [("fp32", torch.float32, ()), ("fp16 gemm + fp32 state", torch.float16, ()),
            ("fp16 gemm, fp32 ffn value", torch.float16, ("fvw",))]


def reference_check(w, tok, device):
    section("2. Implementation against the HF reference (fp32)")
    if tok is None:
        log("  smoke: no reference model")
        return
    try:
        from transformers import AutoModelForCausalLM
        model = AutoModelForCausalLM.from_pretrained(HF_REFERENCE).float().eval().to(device)
    except Exception as e:                      # the class may be gone from recent transformers
        log(f"  reference not available ({type(e).__name__}: {str(e).splitlines()[0][:100]}); "
            "the bpb of section 3 is the check")
        return
    eng = Engine(w, device, torch.float32)
    ids = tok("The quick brown fox jumps over the lazy dog. " * 4, add_special_tokens=False)["input_ids"]
    x = torch.tensor([ids], device=device)
    with torch.no_grad():
        ref = model(input_ids=x).logits[0].float()
        state = eng.new_state(1)
        stp = torch.stack([eng.head(eng.step_hidden(x[:, i], state))[0] for i in range(x.shape[1])])
    log(f"  {x.shape[1]} tokens: step vs HF max abs diff {float((stp - ref).abs().max()):.3e}; argmax agreement "
        f"{float((stp.argmax(-1) == ref.argmax(-1)).float().mean()):.3f}")
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()


def score(eng, segs, seg_bytes, keep):
    """Step-mode code lengths of the rows of `segs` (bits by cross-entropy, bits by integer CDF, integers)."""
    state = eng.new_state(segs.shape[0])
    ce_bits = cdf_bits = 0.0
    ints = []
    with torch.inference_mode():
        for i in range(segs.shape[1] - 1):
            logits = eng.head(eng.step_hidden(segs[:, i], state))
            tgt = segs[:, i + 1]
            lo, f, total, _ = device_code(logits, tgt)
            logp = torch.log_softmax(logits.double(), dim=-1).gather(1, tgt.unsqueeze(1))
            ce_bits += float(-logp.sum()) / math.log(2.0)
            cdf_bits += float(torch.log2(total.double() / f.double()).sum())
            if keep:
                ints.append(torch.stack([lo, f, total], dim=1).cpu())
    return ce_bits / seg_bytes, cdf_bits / seg_bytes, (torch.stack(ints, dim=1) if keep else None)


def accuracy(w, ids, nbytes, device):
    section("3. Ratio (backbone only, step mode)")
    n = ACC_SEGMENTS * T_SEG
    segs = torch.tensor(ids[:n], device=device).view(ACC_SEGMENTS, T_SEG)
    long = segs.view(LONG_STREAMS, -1)
    bytes_of = lambda rows, t: sum(sum(nbytes[r * t + 1:(r + 1) * t]) for r in range(rows))
    kept, base = {}, None
    plans = [(name, gd, wide, "reset every %d tokens" % T_SEG, segs, True) for name, gd, wide in VARIANTS]
    plans.append(("fp32", torch.float32, (), "no reset, %d-token streams" % long.shape[1], long, False))
    for name, gd, wide, mode, rows, keep in plans:
        t0 = time.time()
        scored = bytes_of(rows.shape[0], rows.shape[1])
        bpb, bpb_cdf, ints = score(Engine(w, device, gd, wide), rows, scored, keep)
        if keep:
            kept[name] = ints
        base = base or bpb_cdf
        ACCURACY.append(dict(variant=name, mode=mode, streams=rows.shape[0], bytes=scored, ce_bpb=f"{bpb:.5f}",
                             cdf_bpb=f"{bpb_cdf:.5f}", vs_fp32_reset_pct=f"{(bpb_cdf / base - 1) * 100:+.3f}",
                             vs_mamba_pct=f"{(bpb_cdf / MAMBA_BPB - 1) * 100:+.2f}",
                             seconds=f"{time.time() - t0:.1f}"))
        log(f"  {name:24s} {mode:32s} cross-entropy {bpb:.5f} bpb, integer CDF {bpb_cdf:.5f} "
            f"({(bpb_cdf / base - 1) * 100:+.3f} % vs fp32 reset, {(bpb_cdf / MAMBA_BPB - 1) * 100:+.2f} % vs "
            f"Mamba-130M {MAMBA_BPB})  [{time.time() - t0:.0f} s]")
        flush()
    return segs, kept


def same(a, b):
    return float((a == b).all(dim=-1).float().mean())


def determinism(w, segs, kept, device):
    section("4. Determinism of the integers the coder would see")
    steps = min(T_SEG - 1, 48 if SMOKE else 256)
    for name, gd, wide in VARIANTS:
        eng = Engine(w, device, gd, wide)

        def run_step(pad_to=1, position=0, pad_seg=1):
            """Integers of segment 0 coded inside a batch; the other rows are copies of segment `pad_seg`."""
            toks = segs[[pad_seg % len(segs)] * pad_to].clone()
            toks[position] = segs[0]
            state = eng.new_state(pad_to)
            out = []
            with torch.inference_mode():
                for i in range(steps):
                    lo, f, total, _ = device_code(eng.head(eng.step_hidden(toks[:, i], state)), toks[:, i + 1])
                    out.append(torch.stack([lo, f, total], dim=1)[position].cpu())
            return torch.stack(out)

        big, far = (16, 7) if SMOKE else (128, 77)
        ref, fixed = run_step(), run_step(big, far)
        checks = [("fixed N=%d: other rows changed" % big, fixed, run_step(big, far, pad_seg=2)),
                  ("fixed N=%d: position %d vs 3" % (big, far), fixed, run_step(big, 3)),
                  ("run to run (N=1 twice)", ref, run_step()),
                  ("N=1 vs N=8, position 5", ref, run_step(8, 5)),
                  ("N=1 vs N=%d, position %d" % (big, far), ref, fixed),
                  ("N=1 vs accuracy run (N=%d)" % len(segs), ref, kept[name][0, :steps])]
        for label, a, b in checks:
            frac = same(a, b)
            first = int((~(a == b).all(dim=-1)).float().argmax()) if frac < 1.0 else -1
            DETERMINISM.append(dict(variant=name, check=label, identical_fraction=f"{frac:.5f}",
                                    first_difference_at=first))
            log(f"  {name:24s} {label:36s} identical {frac * 100:7.3f} %  first difference at {first}")
        del eng
        flush()


def throughput(w, device):
    section("5. Throughput (step mode)")
    sizes = [1, 4, 16] if SMOKE else [1, 16, 128, 512, 2048, 4096, 8192]
    bytes_per_token = BYTES_PER_TOKEN[0]
    for name, gd, wide in VARIANTS:
        eng = Engine(w, device, gd, wide)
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
                                       head_ms=f"{per(th):.3f}", pipeline_ms=f"{per(tp):.3f}",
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
        del eng


def main():
    os.makedirs(WORK_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    section("1. Setup")
    log(f"  torch {torch.__version__}, device {device}"
        + (f", {torch.cuda.get_device_name(0)}" if device.type == "cuda" else ""))
    global VARIANTS
    if device.type != "cuda":
        VARIANTS = VARIANTS[:1]            # half-precision GEMMs are a GPU feature
    w, tok = tiny_weights() if SMOKE else pile_weights()
    ids, nbytes = load_tokens(tok)
    BYTES_PER_TOKEN[0] = sum(nbytes) / len(nbytes)
    reference_check(w, tok, device)
    segs, kept = accuracy(w, ids, nbytes, device)
    determinism(w, segs, kept, device)
    throughput(w, device)
    log(f"\nDONE in {(time.time() - T_START) / 60:.1f} min")


if __name__ == "__main__":
    try:
        main()
    finally:
        flush()
