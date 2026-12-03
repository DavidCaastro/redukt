#!/usr/bin/env python3
"""
Redukt — Fase 21, R-117: what a two-level (factorized) output head costs in bits, on the frozen Mamba-130M.

The full head scores 50,280 tokens per step (38.6 M multiply-adds, ~30 % of the forward). A two-level head
splits the vocabulary into K clusters and predicts P(token) = P(cluster | h) * P(token | cluster, h):

  level 2  P(token | cluster, h) = softmax of the ORIGINAL head rows of that cluster. Exact, nothing trained.
  level 1  P(cluster | h): the teacher value is the summed probability of the cluster under the full head.
           A small student (linear, or one hidden layer) is distilled to predict it from h.

So the whole loss is level 1: extra bits per token = log2(teacher cluster mass / student cluster mass) at the
true token. Measured on held-out text, markup and logs, with a block-bootstrap 95 % interval.

Clusterings (K = 224, about sqrt of the vocabulary): by training frequency rank, k-means on the head rows,
and the same k-means with a size cap (level-2 cost is the size of the cluster of the true token).
Training text: 16 windows of enwik9 between 120 MB and 540 MB (outside enwik8 and outside the evaluation tail).
Backbone-only code lengths, state reset every 4096 tokens as in the product; no context mixing, no coder.

Launch (repo root, after scripts/kaggle-setup.sh):
    cp notebooks/two-level-head.py notebooks/two-level-head/
    python -m kaggle kernels push -p notebooks/two-level-head
    python -m kaggle kernels output <user>/two-level-head -p data/benchmark/results/two-level-head/run-1

Outputs (/kaggle/working): two-level-head.csv, two-level-clusters.csv, two-level-report.txt.
SMOKE=1 runs the whole pipeline on a random tiny model without downloads (logic check only).

Copyright 2026 Redukt Contributors. Apache-2.0 License.
"""

import bz2
import csv
import math
import os
import shutil
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

SMOKE = os.environ.get("SMOKE") == "1"
REPO_URL = os.environ.get("REDUKT_REPO", "https://github.com/DavidCaastro/redukt.git")
REDUKT_REF = os.environ.get("REDUKT_REF", "5c4fa90")
WORK_DIR = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.path.abspath("two-level-out")
HF_ID = "state-spaces/mamba-130m-hf"
CHUNK = 64 if SMOKE else 4096          # state reset period (R-108)
K = 16 if SMOKE else 224
CAP_FACTOR = 2.0                       # size cap of the capped k-means, in units of the mean cluster size
TRAIN_WINDOWS, TRAIN_WINDOW_BYTES = 16, 320_000
EPOCHS, BATCH, LR = 4, 2048, 2e-3
HIDDEN = 1024                          # width of the one-hidden-layer student
BOOT_BLOCK, BOOT_REPS = 512, 2000
EVAL_BIG = 500_000
INDUSTRY = ["facturae-batch.xml", "ubl-invoice-batch.xml", "apache-access.log", "linux-syslog.log",
            "openssh-auth.log"]
LN2 = math.log(2.0)
T_START = time.time()
REPORT, ROWS, CLUSTER_ROWS = [], [], []


def log(msg):
    print(msg, flush=True)
    REPORT.append(msg)


def section(title):
    log(f"\n{'=' * 72}\n  {title}   [t+{(time.time() - T_START) / 60:.1f} min]\n{'=' * 72}")


def run(cmd, cwd=None, check=True):
    r = subprocess.run(cmd, shell=True, cwd=cwd, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stderr[-2000:], file=sys.stderr)
        if check:
            raise RuntimeError(f"command failed ({r.returncode}): {cmd}")
    return r


def flush():
    os.makedirs(WORK_DIR, exist_ok=True)
    with open(os.path.join(WORK_DIR, "two-level-head.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["clustering", "student", "dataset", "bytes", "tokens", "bits_full", "bpb_full", "bits_two_level",
                    "delta_pct", "ci95_lo_pct", "ci95_hi_pct", "level1_mac", "level2_mac_mean", "total_mac",
                    "full_head_mac", "mac_ratio"])
        w.writerows(ROWS)
    with open(os.path.join(WORK_DIR, "two-level-clusters.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["clustering", "clusters_used", "min_size", "median_size", "max_size"])
        w.writerows(CLUSTER_ROWS)
    with open(os.path.join(WORK_DIR, "two-level-report.txt"), "w") as f:
        f.write("\n".join(REPORT) + "\n")


# ---------------------------------------------------------------- data

def fetch(url, dst):
    if not os.path.isfile(dst):
        run(f"curl -sL --retry 3 '{url}' -o '{dst}'")
    return dst


def prepare_data():
    """(train pieces, {dataset: text}); every text is coded as one stream."""
    section("1. Data")
    data = os.path.join(WORK_DIR, "data")
    os.makedirs(data, exist_ok=True)
    fetch("http://mattmahoney.net/dc/enwik9.zip", os.path.join(data, "enwik9.zip"))
    run(f"unzip -o -q {data}/enwik9.zip -d {data}")
    train, sets = [], {}
    with open(os.path.join(data, "enwik9"), "rb") as f:
        sets["enwik8-500k"] = f.read(EVAL_BIG).decode("utf-8", errors="ignore")
        for i in range(TRAIN_WINDOWS):
            f.seek(120_000_000 + i * 28_000_000)
            train.append(f.read(TRAIN_WINDOW_BYTES).decode("utf-8", errors="ignore"))
        f.seek(600_000_000)
        sets["enwik9-tail-500k"] = f.read(EVAL_BIG).decode("utf-8", errors="ignore")
    os.remove(os.path.join(data, "enwik9"))
    os.remove(os.path.join(data, "enwik9.zip"))
    try:
        fetch("https://sun.aei.polsl.pl/~sdeor/corpus/dickens.bz2", os.path.join(data, "dickens.bz2"))
        dk = bz2.decompress(open(os.path.join(data, "dickens.bz2"), "rb").read())
        sets["dickens-500k"] = dk[:EVAL_BIG].decode("latin-1")
    except Exception as e:   # noqa: BLE001
        log(f"  dickens unavailable: {e}")
    repo = os.path.join(WORK_DIR, "redukt")
    if not os.path.isdir(repo):
        run(f"git clone -q {REPO_URL} {repo}")
        run(f"git checkout -q {REDUKT_REF}", cwd=repo)
    run(f"{sys.executable} scripts/prepare-benchmark-data.py", cwd=repo, check=False)
    for name in INDUSTRY:
        p = os.path.join(repo, "data", "benchmark", "industry", name)
        if os.path.isfile(p):
            sets[name] = open(p, "rb").read().decode("utf-8", errors="ignore")
        else:
            log(f"  MISSING {name}")
    log(f"  train: {len(train)} windows, {sum(len(t.encode('utf-8')) for t in train):,d} bytes")
    for k, v in sets.items():
        log(f"  eval {k:24s} {len(v.encode('utf-8')):>9,d} bytes")
    return train, sets


# ---------------------------------------------------------------- backbone

class TinyBackbone(torch.nn.Module):
    """SMOKE stand-in with the two attributes this script uses: `backbone(input_ids)` and `lm_head`."""

    def __init__(self, vocab=500, d=32):
        super().__init__()
        self.emb = torch.nn.Embedding(vocab, d)
        self.rnn = torch.nn.GRU(d, d, batch_first=True)
        self.lm_head = torch.nn.Linear(d, vocab, bias=False)

    def backbone(self, input_ids):
        out, _ = self.rnn(self.emb(input_ids))
        return type("O", (), {"last_hidden_state": out})


def load_backbone(device):
    section("2. Backbone")
    if SMOKE:
        torch.manual_seed(0)
        model = TinyBackbone().to(device).eval()
        return model, (lambda text: [b % 500 for b in text.encode("utf-8")])
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(HF_ID)
    model = AutoModelForCausalLM.from_pretrained(HF_ID, torch_dtype=torch.float32).to(device).eval()
    x = torch.tensor([tok("The quick brown fox jumps over the lazy dog.")["input_ids"]], device=device)
    with torch.no_grad():
        ref = model(input_ids=x).logits
        mine = model.lm_head(model.backbone(input_ids=x).last_hidden_state)
    log(f"  head(backbone(x)) vs model(x).logits: max abs diff {float((ref - mine).abs().max()):.2e}")
    return model, (lambda text: tok(text, add_special_tokens=False)["input_ids"])


def hidden_states(model, ids, device, batch=2):
    """H[t] = backbone output after reading ids[t], fresh state every CHUNK tokens; target Y[t] = ids[t + 1].

    `batch` stays small: the reference Mamba scan materializes [batch, 1536, CHUNK, 16] floats per layer
    (0.4 GB per window of 4096 tokens); 16 windows asked for 6 GB at once and ran out of memory on the T4."""
    n = len(ids) - 1
    width_of = lambda s: min(CHUNK, n - s)
    starts = list(range(0, n, CHUNK))
    full = [s for s in starts if width_of(s) == CHUNK]
    groups = [full[i:i + batch] for i in range(0, len(full), batch)]
    groups += [[s] for s in starts if width_of(s) < CHUNK]
    hid = None
    for g in groups:
        w = width_of(g[0])
        x = torch.tensor([ids[s:s + w] for s in g], device=device)
        with torch.no_grad():
            h = model.backbone(input_ids=x).last_hidden_state.float().cpu()
        if hid is None:
            hid = torch.empty((n, h.shape[-1]), dtype=torch.float32)
        for r, s in enumerate(g):
            hid[s:s + w] = h[r]
    return hid, torch.tensor(ids[1:], dtype=torch.long)


# ---------------------------------------------------------------- clusterings

def kmeans_rows(emb, k, iters=30, seed=0):
    """Spherical k-means on the head rows. Returns (assignment, similarity matrix to the final centroids)."""
    x = F.normalize(emb, dim=1)
    g = torch.Generator().manual_seed(seed)
    cent = x[torch.randperm(x.shape[0], generator=g)[:k].to(x.device)].clone()
    for _ in range(iters):
        assign = (x @ cent.T).argmax(1)
        new = torch.zeros_like(cent).index_add_(0, assign, x)
        empty = new.norm(dim=1) == 0
        new[empty] = cent[empty]
        cent = F.normalize(new, dim=1)
    sim = x @ cent.T
    return sim.argmax(1).cpu(), sim.cpu().numpy()


def capped(sim, cap):
    """Greedy capacity-limited assignment: most confident tokens choose first."""
    prefs = np.argsort(-sim, axis=1)
    order = np.argsort(-sim.max(axis=1))
    load = np.zeros(sim.shape[1], dtype=np.int64)
    out = np.zeros(sim.shape[0], dtype=np.int64)
    for t in order:
        for c in prefs[t]:
            if load[c] < cap:
                out[t] = c
                load[c] += 1
                break
    return torch.from_numpy(out)


def by_frequency(train_targets, vocab, k):
    counts = torch.bincount(train_targets, minlength=vocab)
    rank = torch.empty(vocab, dtype=torch.long)
    rank[torch.argsort(counts, descending=True, stable=True)] = torch.arange(vocab)
    return rank // math.ceil(vocab / k)


def build_clusterings(emb, train_targets):
    section("4. Clusterings")
    vocab = emb.shape[0]
    km, sim = kmeans_rows(emb, K)
    cap = int(CAP_FACTOR * vocab / K)
    out = {"freq-rank": by_frequency(train_targets, vocab, K), "kmeans": km, f"kmeans-cap{cap}": capped(sim, cap)}
    for name, cid in out.items():
        sizes = torch.bincount(cid, minlength=K)
        used = sizes[sizes > 0]
        CLUSTER_ROWS.append((name, int(used.numel()), int(used.min()), int(used.median()), int(used.max())))
        log(f"  {name:16s} clusters used {used.numel():>4d}  size min/median/max "
            f"{int(used.min())}/{int(used.median())}/{int(used.max())}")
    return out


# ---------------------------------------------------------------- students

def make_students(clusterings, emb, device):
    d = emb.shape[1]
    students = {}
    for name, cid in clusterings.items():
        lin = torch.nn.Linear(d, K)
        sizes = torch.bincount(cid, minlength=K).clamp(min=1).float()
        with torch.no_grad():      # start from "cluster logit = mean row . h + log size"
            lin.weight.copy_(torch.zeros(K, d).index_add_(0, cid, emb.cpu()) / sizes[:, None])
            lin.bias.copy_(sizes.log())
        mlp = torch.nn.Sequential(torch.nn.Linear(d, HIDDEN), torch.nn.GELU(), torch.nn.Linear(HIDDEN, K))
        students[(name, "linear")] = lin.to(device)
        students[(name, f"mlp{HIDDEN}")] = mlp.to(device)
    return students


def cluster_mass(probs, cid_dev):
    return torch.zeros((probs.shape[0], K), device=probs.device).index_add_(1, cid_dev, probs)


def train_students(students, clusterings, emb, hid, device):
    section("5. Distillation of level 1")
    cids = {name: cid.to(device) for name, cid in clusterings.items()}
    params = [p for s in students.values() for p in s.parameters()]
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
    steps = EPOCHS * math.ceil(hid.shape[0] / BATCH)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=steps, pct_start=0.05)
    g = torch.Generator().manual_seed(0)
    step = 0
    for epoch in range(EPOCHS):
        perm = torch.randperm(hid.shape[0], generator=g)
        for i in range(0, hid.shape[0], BATCH):
            h = hid[perm[i:i + BATCH]].to(device)
            with torch.no_grad():
                probs = F.softmax(h @ emb.T, dim=1)
                masses = {name: cluster_mass(probs, cid) for name, cid in cids.items()}
            losses = {key: -(masses[key[0]] * F.log_softmax(s(h), dim=1)).sum(1).mean() for key, s in students.items()}
            opt.zero_grad(set_to_none=True)
            sum(losses.values()).backward()
            opt.step()
            sched.step()
            step += 1
            if step % 200 == 0 or step == steps:
                shown = "  ".join(f"{k[0][:10]}/{k[1][:3]} {float(v.detach()):.4f}" for k, v in losses.items())
                log(f"  step {step}/{steps} epoch {epoch}  soft cross-entropy (nats): {shown}")


# ---------------------------------------------------------------- evaluation

def evaluate(students, clusterings, emb, hid, targets, device):
    """Per-token bits of the full head, and extra bits of every two-level head; level-2 size per token."""
    cids = {name: cid.to(device) for name, cid in clusterings.items()}
    sizes = {name: torch.bincount(cid, minlength=K).to(device) for name, cid in clusterings.items()}
    full, extra = [], {key: [] for key in students}
    level2 = {name: 0.0 for name in clusterings}
    for i in range(0, hid.shape[0], BATCH):
        h, y = hid[i:i + BATCH].to(device), targets[i:i + BATCH].to(device)
        with torch.no_grad():
            probs = F.softmax(h @ emb.T, dim=1)
            full.append((-probs.gather(1, y[:, None]).clamp_min(1e-30).log() / LN2).squeeze(1).cpu())
            for name, cid in cids.items():
                cy = cid[y][:, None]
                teacher = cluster_mass(probs, cid).gather(1, cy).clamp_min(1e-30).log()
                level2[name] += float(sizes[name][cy].sum())
                for key, s in students.items():
                    if key[0] == name:
                        student = F.log_softmax(s(h), dim=1).gather(1, cy)
                        extra[key].append(((teacher - student) / LN2).squeeze(1).cpu())
    n = hid.shape[0]
    return (torch.cat(full).numpy(), {k: torch.cat(v).numpy() for k, v in extra.items()},
            {name: v / n for name, v in level2.items()})


def bootstrap(full, extra, rng):
    """95 % interval of sum(extra) / sum(full) resampling blocks of BOOT_BLOCK consecutive tokens."""
    edges = np.arange(0, len(full), BOOT_BLOCK)
    f, x = np.add.reduceat(full, edges), np.add.reduceat(extra, edges)
    idx = rng.integers(0, len(f), size=(BOOT_REPS, len(f)))
    ratios = x[idx].sum(1) / f[idx].sum(1)
    return np.percentile(ratios, 2.5), np.percentile(ratios, 97.5)


def report(name, text, full, extra, level2, students, d, vocab):
    rng = np.random.default_rng(0)
    nbytes, base = len(text.encode("utf-8")), float(full.sum())
    full_mac = vocab * d
    log(f"  {name}: {len(full):,d} tokens, full head {base / nbytes:.4f} bpb")
    for key in students:
        x = extra[key]
        lo, hi = bootstrap(full, x, rng)
        level1 = sum(p.numel() for p in students[key].parameters() if p.dim() == 2)
        total = level1 + level2[key[0]] * d
        ROWS.append((key[0], key[1], name, nbytes, len(full), f"{base:.1f}", f"{base / nbytes:.4f}",
                     f"{base + float(x.sum()):.1f}", f"{100 * float(x.sum()) / base:+.3f}", f"{100 * lo:+.3f}",
                     f"{100 * hi:+.3f}", level1, f"{level2[key[0]] * d:.0f}", f"{total:.0f}", full_mac,
                     f"{full_mac / total:.1f}"))
        log(f"    {key[0]:16s} {key[1]:8s} {100 * float(x.sum()) / base:+7.3f} %  [{100 * lo:+.3f}, {100 * hi:+.3f}]  "
            f"head MAC {total / 1e6:.2f} M (x{full_mac / total:.0f} fewer)")
    flush()


# ---------------------------------------------------------------- main

def smoke_data():
    rng = np.random.default_rng(1)
    words = ["alpha", "beta", "gamma", "delta", "<tag>", "</tag>", "GET /index", "200", "error:", "\n"]
    make = lambda n: " ".join(words[i] for i in rng.integers(0, len(words), n))
    return [make(3000) for _ in range(2)], {"smoke-a": make(1500), "smoke-b": make(700)}


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log(f"device {device}; chunk {CHUNK}; K {K}; smoke {SMOKE}")
    train, sets = smoke_data() if SMOKE else prepare_data()
    model, encode = load_backbone(device)
    emb = model.lm_head.weight.detach().float()
    vocab, d = emb.shape

    section("3. Hidden states (frozen backbone)")
    t0 = time.time()
    parts = [hidden_states(model, encode(t), device) for t in train]
    hid, targets = torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts])
    log(f"  train: {hid.shape[0]:,d} tokens in {time.time() - t0:.0f} s ({hid.shape[0] / (time.time() - t0):.0f} tok/s)")
    evals = {}
    for name, text in sets.items():
        evals[name] = hidden_states(model, encode(text), device)
        log(f"  eval {name}: {evals[name][0].shape[0]:,d} tokens   [t+{(time.time() - T_START) / 60:.1f} min]")

    clusterings = build_clusterings(emb, targets)
    students = make_students(clusterings, emb, device)
    section("5a. Before training (level 1 = mean head row + log size)")
    for name in list(sets)[:1]:
        full, extra, level2 = evaluate(students, clusterings, emb, *evals[name], device)
        for key in students:
            log(f"  {name} {key[0]:16s} {key[1]:8s} {100 * extra[key].sum() / full.sum():+8.2f} %")
    train_students(students, clusterings, emb, hid, device)

    section("6. Held-out loss of the two-level head against the full head")
    for name, text in sets.items():
        full, extra, level2 = evaluate(students, clusterings, emb, *evals[name], device)
        report(name, text, full, extra, level2, students, d, vocab)
    log(f"\nDONE in {(time.time() - T_START) / 60:.1f} min")


if __name__ == "__main__":
    try:
        main()
    finally:
        flush()
        for sub in ("redukt", "data"):
            shutil.rmtree(os.path.join(WORK_DIR, sub), ignore_errors=True)
