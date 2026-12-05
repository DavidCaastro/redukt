#!/usr/bin/env python3
"""
Redukt — Fase 22 gate 1: an engine whose coder integers are exact by construction (Kaggle T4, PyTorch).

Gate 0 (`rwkv4-ceiling-probe`) measured RWKV-4 Pile 169M at 19.8K tok/s on a T4 and 1.020 bpb, with coder
integers that change with the batch shape and the row position: floating-point matrix products are summed in an
order the library chooses. An archive must decode years later on another card, so identity cannot depend on that.

Design measured here:
  * every matrix product runs on integer-valued operands (weights W8 per output row, activations A-bit with a
    fixed calibrated scale) in fp32, split into column chunks so that every partial sum stays below 2^24: each
    product and each sum is then exact in any order, on any device. Chunk results are added in fp64 (exact).
  * the probability pipeline is integer: fixed-point logits (1/256 nat), table exp, int64 sums and division.
  * the remaining floating-point work is elementwise (IEEE, order-free) plus the layer-norm reductions and the
    exp / sigmoid of the library, whose reproducibility is what the determinism section measures.

Questions:
  1. bpb lost by W8 with A8 / A10 / A12 activations and by the integer pipeline, against fp32 (1.0199 bpb).
     Laptop finding (2 segments): clipping the activations at the 0.9999 quantile costs +2.2 % with A12;
     clipping at the calibration maximum costs +0.10 %. Both are run here.
  2. are the coder integers identical across batch shapes, row positions, and between the GPU and the CPU?
  3. tok/s of the exact engine in step mode -> cost per raw GB.
  4. (version 3) the "portable" engine removes the last library floating point: `exp` and `sigmoid` are built
     from single IEEE operations (range reduction, Horner polynomial, power of two through the exponent bits),
     the layer-norm statistics are integer sums, and the pipeline has no division (frequency = table value + 1,
     total = their sum: R-127). Every operation is then either exact or a single correctly rounded IEEE
     operation, so GPU == CPU must hold by construction; the determinism section checks it.

`SMOKE=1` runs the logic on a tiny random model on the CPU. The ratio and the identity across batch shapes do not
need a GPU: `LOCAL_ENWIK8=path ACC_SEGMENTS=2 DET_STEPS=64 DET_BIG=32 SKIP_THROUGHPUT=1` runs them on a laptop.

Launch (repo root, after scripts/kaggle-setup.sh):
    cp notebooks/exact-integer-probe.py notebooks/exact-integer-probe/
    python -m kaggle kernels push -p notebooks/exact-integer-probe
    python -m kaggle kernels output <user>/exact-integer-probe -p data/benchmark/results/exact-integer-probe/run-1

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
WEIGHTS_FILE = "RWKV-4-Pile-169M-20220807-8023.pth"
TOKENIZER_ID = "EleutherAI/gpt-neox-20b"
ENWIK8_URL = "http://mattmahoney.net/dc/enwik8.zip"
T_SEG = 64 if SMOKE else 4096
ACC_SEGMENTS = int(os.environ.get("ACC_SEGMENTS", 4 if SMOKE else 24))   # 24 = the segments of gate 0
LOCAL_ENWIK8 = os.environ.get("LOCAL_ENWIK8")
LOCAL_CAL = os.environ.get("LOCAL_CAL")  # calibrate on the start of another file instead of the next segments
DET_STEPS = int(os.environ.get("DET_STEPS", 48 if SMOKE else 256))
DET_BIG = int(os.environ.get("DET_BIG", 16 if SMOKE else 128))
# Engines besides fp32: "pipe" = fp32 forward + integer pipeline; "W:A:c" = exact engine with W-bit weights,
# A-bit activations and clipping at the 0.9999 quantile (c = q) or at the calibration maximum (c = m);
# "pipe2" = fp32 forward + division-free pipeline; "W:A:c:p" = portable engine (see question 4);
# "W:A:c:p:H" = the same with H-bit activations into the head only (its product then fits one exact chunk).
VARIANT_SPEC = os.environ.get("VARIANTS", "pipe,pipe2,8:10:m,8:12:m,8:10:m:p,8:12:m:p").split(",")
CAL_SEGMENTS = 2 if SMOKE else 4         # calibration text: the segments right after the scored ones
CDF_TOTAL = 1 << 28
EXACT = float(1 << 24)                   # fp32 holds every integer up to here
LUT_STEP = 256                           # fixed-point logits: 1/256 nat
LUT_SIZE = 22 * LUT_STEP                 # exp(-22) * 2^30 < 1
USD_PER_HOUR = 0.25
T_START = time.time()
REPORT = []
THROUGHPUT, ACCURACY, DETERMINISM = [], [], []
BYTES_PER_TOKEN = [3.7]
GEMMS = ("kw", "vw", "rw", "ow", "fkw", "fvw", "frw")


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
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer
    sd = torch.load(hf_hub_download(WEIGHTS_REPO, WEIGHTS_FILE), map_location="cpu")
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
    log(f"  {WEIGHTS_FILE}: {n_layers} layers, d = {w['emb'].shape[1]}, vocab = {w['emb'].shape[0]}")
    return w, AutoTokenizer.from_pretrained(TOKENIZER_ID)


class Engine:
    """RWKV-4 forward with explicit state, fp32. `tap` (calibration) receives the input of every product."""

    pipeline = "float"

    def __init__(self, w, device):
        self.device, self.tap = device, None
        f32 = lambda t: t.to(device, torch.float32)
        self.emb = f32(F.layer_norm(w["emb"], w["emb"].shape[-1:], *w["ln0"]))
        self.ln_out = tuple(f32(t) for t in w["ln_out"])
        self.vocab, self.d = w["emb"].shape
        self.layers = [{k: (self.matrix(v, (i, k)) if k in GEMMS else
                            tuple(f32(t) for t in v) if isinstance(v, tuple) else f32(v)) for k, v in lw.items()}
                       for i, lw in enumerate(w["layers"])]
        self.head_w = self.matrix(w["head"], "head")

    def matrix(self, w, key):
        return (key, w.to(self.device, torch.float32))

    def mm(self, x, m):
        if self.tap is not None:
            self.tap(m[0], x)
        return F.linear(x, m[1])

    def norm(self, x, wb):
        return F.layer_norm(x, (self.d,), *wb)

    def exp(self, x):
        return torch.exp(x)

    def sigmoid(self, x):
        return torch.sigmoid(x)

    def new_state(self, n):
        z = lambda: torch.zeros(n, self.d, device=self.device)
        return [dict(xa=z(), xf=z(), aa=z(), bb=z(), pp=torch.full((n, self.d), -1e30, device=self.device))
                for _ in self.layers]

    def step_hidden(self, tokens, state):
        x = self.emb[tokens]
        for L, s in zip(self.layers, state):
            xx = self.norm(x, L["ln1"])
            xk = xx * L["tmk"] + s["xa"] * (1 - L["tmk"])
            xv = xx * L["tmv"] + s["xa"] * (1 - L["tmv"])
            xr = xx * L["tmr"] + s["xa"] * (1 - L["tmr"])
            s["xa"] = xx
            r = self.sigmoid(self.mm(xr, L["rw"]))
            k, v = self.mm(xk, L["kw"]), self.mm(xv, L["vw"])
            ww = L["tf"] + k
            qq = torch.maximum(s["pp"], ww)
            e1, e2 = self.exp(s["pp"] - qq), self.exp(ww - qq)
            wkv = (e1 * s["aa"] + e2 * v) / (e1 * s["bb"] + e2)
            ww = s["pp"] + L["td"]
            qq = torch.maximum(ww, k)
            e1, e2 = self.exp(ww - qq), self.exp(k - qq)
            s["aa"], s["bb"], s["pp"] = e1 * s["aa"] + e2 * v, e1 * s["bb"] + e2, qq
            x = x + self.mm(r * wkv, L["ow"])
            xx = self.norm(x, L["ln2"])
            xk = xx * L["fk"] + s["xf"] * (1 - L["fk"])
            xr = xx * L["fr"] + s["xf"] * (1 - L["fr"])
            s["xf"] = xx
            r = self.sigmoid(self.mm(xr, L["frw"]))
            k = torch.relu(self.mm(xk, L["fkw"])).square()
            x = x + r * self.mm(k, L["fvw"])
        return self.norm(x, self.ln_out)

    def head(self, hidden):
        return self.mm(hidden, self.head_w)


class PipeEngine(Engine):
    """fp32 forward with the integer pipeline: isolates what the fixed-point logits and the table cost."""

    pipeline = "int"

    def __init__(self, w, device, pipeline="int"):
        self.pipeline = pipeline
        super().__init__(w, device)

    def head(self, hidden):
        return torch.round(super().head(hidden).double() * LUT_STEP).long()


class ExactEngine(Engine):
    """Same forward; every matrix product runs on integers that fp32 represents exactly."""

    pipeline = "int"

    def __init__(self, w, device, act_bits, scales, w_bits=8, head_bits=None):
        self.amax, self.scales, self.chunk_log = float((1 << (act_bits - 1)) - 1), scales, {}
        self.head_amax = float((1 << ((head_bits or act_bits) - 1)) - 1)
        self.wmax = float((1 << (w_bits - 1)) - 1)
        super().__init__(w, device)

    def matrix(self, w, key):
        row_scale = self.wmax / w.abs().amax(dim=1, keepdim=True).clamp_min(1e-30)
        wq = torch.round(w * row_scale)                                  # integers in [-wmax, wmax]
        cols, chunks = w.shape[1], 1
        amax = self.head_amax if key == "head" else self.amax
        while True:                                                      # provable bound per chunk and row
            edges = [cols * c // chunks for c in range(chunks + 1)]
            worst = max(float(wq[:, a:b].abs().sum(dim=1).max()) for a, b in zip(edges, edges[1:]))
            if worst * amax < EXACT or chunks >= cols:
                break
            chunks += 1
        self.chunk_log[chunks] = self.chunk_log.get(chunks, 0) + 1
        if key == "head":
            self.head_chunks = chunks
        sa = amax / self.scales[key]
        inv = (1.0 / (row_scale.flatten().double() * sa)).to(self.device)
        return dict(w=wq.to(self.device), edges=edges, sa=sa, inv=inv, amax=amax)

    def exact(self, x, m):
        """Integer-valued result of the product, as fp64 (exact)."""
        xq = torch.clamp(torch.round(x * m["sa"]), -m["amax"], m["amax"])
        e = m["edges"]
        if len(e) == 2:
            return F.linear(xq, m["w"]).double()
        acc = F.linear(xq[:, :e[1]], m["w"][:, :e[1]]).double()
        for a, b in zip(e[1:], e[2:]):
            acc += F.linear(xq[:, a:b], m["w"][:, a:b])
        return acc

    def mm(self, x, m):
        return (self.exact(x, m) * m["inv"]).float()

    def head(self, hidden):
        """Fixed-point logits (int64, 1/LUT_STEP nat)."""
        m = self.head_w
        return torch.round(self.exact(hidden, m) * (m["inv"] * LUT_STEP)).long()


class PortableEngine(ExactEngine):
    """Exact products, and nothing else that a library may round differently on another device:
    exp / sigmoid from single IEEE operations, integer layer-norm statistics, division-free pipeline."""

    pipeline = "direct"
    NORM_SHIFT = 12                      # layer-norm statistics on x * 2^12 rounded to integers
    NORM_CLAMP = float(1 << 26)          # d * clamp^2 < 2^63 for d <= 2048

    def exp(self, x):
        """exp(x) for x <= 0; 0 below -87. Only *, +, -, floor and an exponent-bit shift."""
        xc = torch.clamp(x, min=-87.0)
        n = torch.floor(xc * 1.4426950408889634 + 0.5)
        r = (xc - n * 0.693359375) - n * -2.12194440e-4
        p = r * (1.0 / 720.0) + (1.0 / 120.0)
        for c in (1.0 / 24.0, 1.0 / 6.0, 0.5, 1.0, 1.0):
            p = p * r + c
        two_n = ((n.to(torch.int32) + 127) << 23).view(torch.float32)
        return torch.where(x < -87.0, torch.zeros_like(x), p * two_n)

    def sigmoid(self, x):
        e = self.exp(-x.abs())
        s = 1.0 / (1.0 + e)
        return torch.where(x >= 0, s, e * s)

    def norm(self, x, wb):
        q = torch.clamp(torch.round(x * float(1 << self.NORM_SHIFT)), -self.NORM_CLAMP, self.NORM_CLAMP).long()
        s1 = q.sum(dim=-1, keepdim=True).double()                       # exact integer sums
        s2 = (q * q).sum(dim=-1, keepdim=True).double()
        unit = float(1 << self.NORM_SHIFT)
        mean = s1 / (self.d * unit)
        var = (s2 / self.d - (s1 / self.d) * (s1 / self.d)) / (unit * unit)
        rstd = 1.0 / torch.sqrt(torch.clamp(var, min=0.0) + 1e-5)
        return ((x - mean.float()) * rstd.float()) * wb[0] + wb[1]


def calibrate(w, cal, device):
    """Per product input, (0.9999 quantile, maximum) of |x| on the calibration text (fp32 engine)."""
    eng = Engine(w, device)
    seen, top = {}, {}

    def tap(key, x):
        flat = x.abs().flatten()
        top[key] = max(top.get(key, 0.0), float(flat.max()))
        seen.setdefault(key, []).append(flat[torch.randint(0, flat.numel(), (4096,), device=flat.device)].cpu())

    eng.tap = tap
    state = eng.new_state(cal.shape[0])
    with torch.inference_mode():
        for i in range(cal.shape[1]):
            eng.head(eng.step_hidden(cal[:, i], state))
    out = {}
    for key, parts in seen.items():
        v = torch.cat(parts)
        v = v[torch.randperm(v.numel())[:2_000_000]].float()
        out[key] = (max(float(torch.quantile(v, 0.9999)), 1e-6), max(top[key], 1e-6))
    return out


# ---------------------------------------------------------------- probability pipelines

def float_code(logits, targets):
    """Gate 0 pipeline (fp32 softmax)."""
    p = torch.softmax(logits.float(), dim=-1)
    freq = (p * float(CDF_TOTAL - logits.shape[-1])).to(torch.int32) + 1
    cum = torch.cumsum(freq, dim=-1, dtype=torch.int32)
    f = freq.gather(1, targets.unsqueeze(1)).squeeze(1)
    hi = cum.gather(1, targets.unsqueeze(1)).squeeze(1)
    return hi - f, f, cum[:, -1], cum


LUT = [None]


def int_code_table(device):
    """Table built on the CPU in fp64 and rounded to integers: the same on every device."""
    if LUT[0] is None or LUT[0].device != device:
        steps = torch.arange(LUT_SIZE + 1, dtype=torch.float64)
        table = torch.round(torch.exp(-steps / LUT_STEP) * float(1 << 30)).long()
        table[-1] = 0
        LUT[0] = table.to(device)


def int_code(z, targets):
    """Integer pipeline: fixed-point logits -> table exp -> int64 frequencies. Exact on any device."""
    int_code_table(z.device)
    d = (z.amax(dim=-1, keepdim=True) - z).clamp_(max=LUT_SIZE)
    e = LUT[0][d]
    freq = (e * (CDF_TOTAL - z.shape[-1])) // e.sum(dim=-1, keepdim=True) + 1
    cum = torch.cumsum(freq, dim=-1)
    f = freq.gather(1, targets.unsqueeze(1)).squeeze(1)
    hi = cum.gather(1, targets.unsqueeze(1)).squeeze(1)
    return hi - f, f, cum[:, -1], cum


def direct_code(z, targets):
    """Division-free integer pipeline (R-127): frequency = table value + 1, total = their sum (< 2^47).
    The encoder needs two sums per row; a decoder finds the token with block sums (`two_level_find`)."""
    int_code_table(z.device)
    e = LUT[0][(z.amax(dim=-1, keepdim=True) - z).clamp_(max=LUT_SIZE)]
    below = torch.arange(z.shape[-1], device=z.device).unsqueeze(0) < targets.unsqueeze(1)
    lo = (e * below).sum(dim=-1) + targets
    f = e.gather(1, targets.unsqueeze(1)).squeeze(1) + 1
    return lo, f, e.sum(dim=-1) + z.shape[-1], e


def two_level_find(e, value, block=256):
    """Decoder side of `direct_code`: token whose [low, low + freq) holds `value`, without a full cumsum."""
    n, v = e.shape
    pad = (-v) % block
    fe = F.pad(e + 1, (0, pad)).view(n, -1, block)                      # padded entries have frequency 0
    bcum = torch.cumsum(fe.sum(dim=-1), dim=-1)
    b = torch.searchsorted(bcum, value.unsqueeze(1), right=True).clamp_(max=bcum.shape[1] - 1)
    base = torch.where(b > 0, bcum.gather(1, (b - 1).clamp_(min=0)), torch.zeros_like(b))
    inner = torch.cumsum(fe.gather(1, b.unsqueeze(-1).expand(n, 1, block)).squeeze(1), dim=-1)
    t = torch.searchsorted(inner, (value.unsqueeze(1) - base), right=True).clamp_(max=block - 1)
    return (b * block + t).squeeze(1)


PIPELINES = {"float": float_code, "int": int_code, "direct": direct_code}


def coded(eng, hidden, targets, rows=1024):
    """(low, freq, total) of `targets` with the pipeline of the engine, in row blocks (int64 is large)."""
    code = PIPELINES[eng.pipeline]
    parts = [code(eng.head(hidden[a:a + rows]), targets[a:a + rows])[:3] for a in range(0, hidden.shape[0], rows)]
    return tuple(torch.cat([p[k] for p in parts]) for k in range(3))


# ---------------------------------------------------------------- data

def run(cmd):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"command failed: {cmd}\n{r.stderr[-1500:]}")
    return r.stdout


def load_tokens(tok, path=LOCAL_ENWIK8):
    if SMOKE:
        g = torch.Generator().manual_seed(1)
        ids = torch.randint(0, 512, (T_SEG * (ACC_SEGMENTS + CAL_SEGMENTS),), generator=g).tolist()
        return ids, [3] * len(ids)
    data = os.path.join(WORK_DIR, "data")
    if path:
        raw = open(path, "rb").read(600_000)
    else:
        os.makedirs(data, exist_ok=True)
        run(f"curl -sL --retry 3 {ENWIK8_URL} -o {data}/enwik8.zip && unzip -o -q {data}/enwik8.zip -d {data}")
        raw = open(os.path.join(data, "enwik8"), "rb").read(600_000)
        for name in ("enwik8", "enwik8.zip"):
            os.remove(os.path.join(data, name))
        os.rmdir(data)
    text = raw.decode("utf-8", errors="ignore")
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = enc["input_ids"]
    nbytes = [len(text[a:b].encode("utf-8")) for a, b in enc["offset_mapping"]]
    log(f"  {os.path.basename(path or 'enwik8')}: {len(text.encode('utf-8')):,d} bytes -> {len(ids):,d} tokens "
        f"({sum(nbytes) / len(ids):.3f} bytes per token)")
    return ids, nbytes


# ---------------------------------------------------------------- sections

def integers(eng, toks, steps, position=None):
    """Coder integers of the rows of `toks` (or of one row) over `steps` steps."""
    state = eng.new_state(toks.shape[0])
    out = []
    with torch.inference_mode():
        for i in range(steps):
            lo, f, total = coded(eng, eng.step_hidden(toks[:, i], state), toks[:, i + 1])
            trio = torch.stack([lo, f, total], dim=1).long().cpu()
            out.append(trio if position is None else trio[position])
    return torch.stack(out, dim=0 if position is not None else 1)


def accuracy(engines, segs, nbytes, device):
    section("3. Ratio (backbone only, step mode, reset every segment)")
    scored = sum(sum(nbytes[r * T_SEG + 1:(r + 1) * T_SEG]) for r in range(segs.shape[0]))
    base = None
    for name, eng in engines:
        t0 = time.time()
        ints = integers(eng, segs, T_SEG - 1)
        bpb = float(torch.log2(ints[..., 2].double() / ints[..., 1].double()).sum()) / scored
        base = base or bpb
        ACCURACY.append(dict(variant=name, bytes=scored, cdf_bpb=f"{bpb:.5f}",
                             vs_fp32_pct=f"{(bpb / base - 1) * 100:+.3f}", seconds=f"{time.time() - t0:.1f}"))
        log(f"  {name:22s} integer CDF {bpb:.5f} bpb ({(bpb / base - 1) * 100:+.3f} % vs fp32)  "
            f"[{time.time() - t0:.0f} s]")
        flush()


def determinism(engines, cpu_engines, segs):
    section("4. Determinism of the coder integers")
    steps = min(T_SEG - 1, DET_STEPS)
    big, far = DET_BIG, DET_BIG * 3 // 5
    for name, eng in engines:
        def run_step(pad_to=1, position=0, pad_seg=1):
            toks = segs[[pad_seg % len(segs)] * pad_to].clone()
            toks[position] = segs[0]
            return integers(eng, toks, steps, position)

        ref = run_step()
        checks = [("run to run (N=1 twice)", run_step()),
                  ("N=1 vs N=8, position 5", run_step(8, 5)),
                  ("N=1 vs N=%d, position %d" % (big, far), run_step(big, far)),
                  ("N=1 vs N=%d, position 3, other rows changed" % big, run_step(big, 3, pad_seg=2))]
        if name in cpu_engines:
            cpu_steps = min(steps, 96)
            got = integers(cpu_engines[name], segs[:1].cpu(), cpu_steps, 0)
            checks.append(("this device vs CPU, %d steps" % cpu_steps, (ref[:cpu_steps], got)))
        for label, got in checks:
            a, b = got if isinstance(got, tuple) else (ref, got)
            eq = (a == b).all(dim=-1)
            frac = float(eq.float().mean())
            first = int((~eq).float().argmax()) if frac < 1.0 else -1
            DETERMINISM.append(dict(variant=name, check=label, identical_fraction=f"{frac:.5f}",
                                    first_difference_at=first))
            log(f"  {name:22s} {label:44s} identical {frac * 100:7.3f} %  first difference at {first}")
        flush()


def throughput(engines, device):
    section("5. Throughput (step mode)")
    sizes = [1, 4, 16] if SMOKE else [128, 512, 2048, 4096]
    bpt = BYTES_PER_TOKEN[0]
    for name, eng in engines:
        for n in sizes:
            try:
                g = torch.Generator().manual_seed(n)
                toks = torch.randint(0, eng.vocab, (16, n), generator=g).to(device)
                state = eng.new_state(n)
                tb = tp = 0.0
                reps = 0
                with torch.inference_mode():
                    for i in range(3 if SMOKE else 12):
                        sync(device)
                        t0 = time.time()
                        hidden = eng.step_hidden(toks[i], state)
                        sync(device)
                        t1 = time.time()
                        coded(eng, hidden, toks[i + 1])
                        sync(device)
                        t2 = time.time()
                        if i >= (1 if SMOKE else 3):
                            tb, tp, reps = tb + t1 - t0, tp + t2 - t1, reps + 1
                tok_s = n * reps / (tb + tp)
                usd_gb = USD_PER_HOUR / (tok_s * bpt * 3600 / 1e9)
                THROUGHPUT.append(dict(variant=name, streams=n, layers_ms=f"{tb * 1e3 / reps:.3f}",
                                       head_pipeline_ms=f"{tp * 1e3 / reps:.3f}", tok_s=f"{tok_s:.0f}",
                                       kb_s=f"{tok_s * bpt / 1e3:.1f}", usd_per_gb=f"{usd_gb:.3f}"))
                log(f"  {name:22s} N={n:<5d} layers {tb * 1e3 / reps:8.2f} ms  head + pipeline "
                    f"{tp * 1e3 / reps:8.2f} ms -> {tok_s:8.0f} tok/s  {tok_s * bpt / 1e3:6.1f} KB/s  ${usd_gb:.3f}/GB")
                del state, toks, hidden
            except RuntimeError as e:
                log(f"  {name:22s} N={n:<5d} skipped: {str(e).splitlines()[0][:90]}")
            if device.type == "cuda":
                torch.cuda.empty_cache()
            flush()


def exactness_check(eng, device):
    """The chunked fp32 product against an int64 product on the CPU, on saturated random inputs."""
    g = torch.Generator().manual_seed(7)
    worst = 0
    for m in (eng.layers[0]["fvw"], eng.layers[-1]["kw"], eng.head_w):
        x = (torch.rand(4, m["w"].shape[1], generator=g) * 2 - 1) * m["amax"] / m["sa"]
        got = eng.exact(x.to(device), m).cpu().long()
        xq = torch.clamp(torch.round(x * m["sa"]), -m["amax"], m["amax"]).long()
        want = xq @ m["w"].cpu().long().T
        worst = max(worst, int((got - want).abs().max()))
    return worst


def decoder_check(device):
    """`two_level_find` returns the token for the first, a middle and the last value of its interval."""
    g = torch.Generator().manual_seed(11)
    z = torch.round(torch.randn(64, 50277, generator=g) * 3 * LUT_STEP).long().to(device)
    targets = torch.randint(0, 50277, (64,), generator=g).to(device)
    targets[:3] = torch.tensor([0, 50276, 255], device=device)
    lo, f, total, e = direct_code(z, targets)
    ok = bool((lo + f <= total).all())
    for value in (lo, lo + f // 2, lo + f - 1):
        ok = ok and bool((two_level_find(e, value) == targets).all())
    return ok


def main():
    os.makedirs(WORK_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    section("1. Setup")
    log(f"  torch {torch.__version__}, device {device}"
        + (f", {torch.cuda.get_device_name(0)}" if device.type == "cuda" else ""))
    w, tok = tiny_weights() if SMOKE else pile_weights()
    ids, nbytes = load_tokens(tok)
    BYTES_PER_TOKEN[0] = sum(nbytes) / len(nbytes)
    n = ACC_SEGMENTS * T_SEG
    segs = torch.tensor(ids[:n], device=device).view(ACC_SEGMENTS, T_SEG)
    cal_ids = load_tokens(tok, LOCAL_CAL)[0] if LOCAL_CAL else ids[n:]
    cal = torch.tensor(cal_ids[:CAL_SEGMENTS * T_SEG], device=device).view(CAL_SEGMENTS, T_SEG)

    section("2. Calibration and exactness")
    scales = calibrate(w, cal, device)
    quant = [q for q, _ in scales.values()]
    log(f"  {len(scales)} product inputs calibrated on {cal.numel():,d} tokens; 0.9999 quantiles from "
        f"{min(quant):.3g} to {max(quant):.3g}; maximum / quantile up to "
        f"{max(m / q for q, m in scales.values()):.1f}")
    engines, cpu_engines = [("fp32", Engine(w, device))], {}
    for spec in VARIANT_SPEC:
        if spec in ("pipe", "pipe2"):
            kind = "int" if spec == "pipe" else "direct"
            engines.append((f"fp32 + {kind} pipeline", PipeEngine(w, device, kind)))
            continue
        wb, ab, clip, *extra = spec.split(":")
        cls = PortableEngine if extra else ExactEngine
        head_bits = int(extra[1]) if len(extra) > 1 else None
        chosen = {k: v[clip == "m"] for k, v in scales.items()}
        name = ("portable" if cls is PortableEngine else "exact") + f" W{wb} A{ab}" + (" max" if clip == "m" else "")
        name += f" head A{head_bits}" if head_bits else ""
        eng = cls(w, device, int(ab), chosen, int(wb), head_bits)
        engines.append((name, eng))
        log(f"  {name}: column chunks per matrix {dict(sorted(eng.chunk_log.items()))} (head {eng.head_chunks}); "
            f"max |fp32 chunked - int64| = {exactness_check(eng, device)}")
        if device.type == "cuda":
            cpu_engines[name] = cls(w, torch.device("cpu"), int(ab), chosen, int(wb), head_bits)
    if device.type == "cuda":
        cpu_engines["fp32"] = Engine(w, torch.device("cpu"))
    log(f"  two-level search of the division-free pipeline finds the coded token: {decoder_check(device)}")
    flush()
    accuracy(engines, segs, nbytes, device)
    if not os.environ.get("SKIP_DETERMINISM"):
        determinism(engines, cpu_engines, segs)
    if not os.environ.get("SKIP_THROUGHPUT"):
        throughput(engines, device)
    log(f"\nDONE in {(time.time() - T_START) / 60:.1f} min")


if __name__ == "__main__":
    try:
        main()
    finally:
        flush()
