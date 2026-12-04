#!/usr/bin/env python3
"""
Redukt — Fase 21, R-117: where the time of one token-stream goes on the GPU tier (Kaggle T4 + 4 vCPU).

run-e-batch (2026-11-11) measured ~1.75 ms per token-stream through the CLI against 0.90 ms for the bare FFI
call, regardless of N. This run splits both halves with the timers of commit 5c4fa90:

  host     Phase A of the lockstep (thread time): biases / combine / cdf / coder / softmax / update
  wall     Phase A, Phase B and the rest of the lockstep loop, per token-stream
  phase B  device call vs host copy of the logits (Rust side); kernels vs device-to-host copy (plugin side,
           REDUKT_GPU_TIMING=1: one extra stream synchronize, results unchanged)

Runs: plugin compress at N = 12 / 32 / 128 (128 enwik8 windows of 10 KB, the run-e-batch inputs), plugin
decompress at N = 12 and 128, N = 128 again without the plugin timer (control), N = 32 with 2 pool threads,
and the CPU Q8 lockstep on the same host. Gates re-checked because the plugin source changed: batch == single
sha256 and batch roundtrip.

Run 2 (2026-12-04, commit of R-118): the same runs after the host kernels were vectorized (the archives are
byte-identical, so every gate is re-checked on the plugin path with the 64-bit coder of R-124), plus the enwik8
scale curve through the plugin with the new coder (10 KB to 1 MB in one lockstep batch with roundtrip, 2 MB
alone): `curve.csv`. Download run 2 into `fase21-host-split-t4/run-2`.

Run 3 (2026-12-04, commit 1b8fbe2): the same host-split runs after the CM buffers went sparse; no curve
(`RUN_CURVE=1` re-enables it). Download into `fase21-host-split-t4/run-3`.

Launch (repo root, after scripts/kaggle-setup.sh):
    cp notebooks/fase21-host-split.py notebooks/fase21-host-split/
    python -m kaggle kernels push -p notebooks/fase21-host-split
    python -m kaggle kernels output <user>/fase21-host-split -p data/benchmark/results/fase21-host-split-t4/run-1

Outputs (/kaggle/working): host-split.csv, host-split-report.txt, stderr of every run in runs/*.txt.

Copyright 2026 Redukt Contributors. Apache-2.0 License.
"""

import csv
import hashlib
import os
import re
import shutil
import subprocess
import sys
import time

REPO_URL = os.environ.get("REDUKT_REPO", "https://github.com/DavidCaastro/redukt.git")
REDUKT_REF = os.environ.get("REDUKT_REF", "1b8fbe2")   # run 3: sparse CM buffers (run 1 5c4fa90, run 2 ecd8bdd)
RUN_CURVE = os.environ.get("RUN_CURVE", "0") == "1"     # the enwik8 curve takes 2.7 h; run 2 has it
CURVE = [("enwik8.10k", 10_240), ("enwik8.50k", 51_200), ("enwik8.100k", 102_400), ("enwik8.500k", 512_000),
         ("enwik8.1m", 1_048_576)]
CURVE_TAIL = ("enwik8.2m", 2_097_152)
CURVE_ROWS = []
WORK_DIR = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.path.abspath("host-split-out")
ENWIK8_URL = "http://mattmahoney.net/dc/enwik8.zip"
T_START = time.time()
PHASES = ["biases", "combine", "cdf", "coder", "softmax", "update"]
FIELDS = ["run", "op", "backbone", "streams", "pool_threads", "gpu_timer", "files", "input_bytes", "output_bytes",
          "tokens", "lockstep_s", "tok_s", "wall_ms_per_ts", "phase_a_wall_ms", "phase_b_wall_ms", "other_wall_ms",
          *[f"host_{p}_ms" for p in PHASES], "host_thread_ms", "ffi_call_ms", "host_copy_ms", "gpu_kernels_ms",
          "gpu_d2h_ms", "wall_s_incl_load", "note"]
ROWS, REPORT = [], []


def log(msg):
    print(msg, flush=True)
    REPORT.append(msg)


def section(title):
    log(f"\n{'=' * 72}\n  {title}   [t+{(time.time() - T_START) / 60:.1f} min]\n{'=' * 72}")


def run(cmd, cwd=None, check=True, env=None, quiet=False):
    if not quiet:
        print(f"$ {cmd}", flush=True)
    r = subprocess.run(cmd, shell=True, cwd=cwd, capture_output=True, text=True, env=env)
    if not quiet and r.stdout.strip():
        print(r.stdout[-1500:])
    if r.returncode != 0:
        print(r.stderr[-3000:], file=sys.stderr)
        if check:
            raise RuntimeError(f"command failed ({r.returncode}): {cmd}")
    return r


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def flush():
    with open(os.path.join(WORK_DIR, "host-split.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(ROWS)
    with open(os.path.join(WORK_DIR, "host-split-report.txt"), "w") as f:
        f.write("\n".join(REPORT) + "\n")
    if CURVE_ROWS:
        with open(os.path.join(WORK_DIR, "curve.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(CURVE_ROWS[0]))
            w.writeheader()
            w.writerows(CURVE_ROWS)


# ---------------------------------------------------------------- setup

def setup():
    section("1. Source, build, weights, data")
    os.makedirs(WORK_DIR, exist_ok=True)
    repo = os.path.join(WORK_DIR, "redukt")
    if not os.path.isdir(repo):
        run(f"git clone -q {REPO_URL} {repo}")
        run(f"git checkout -q {REDUKT_REF}", cwd=repo)
    log("  commit " + run("git rev-parse HEAD", cwd=repo, quiet=True).stdout.strip())
    os.environ["PATH"] = "/usr/local/cuda/bin:" + os.path.expanduser("~/.cargo/bin:") + os.environ["PATH"]
    for probe in ("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader",
                  "lscpu | grep -E 'Model name|^CPU\\(s\\)|Thread' | cut -c1-120", "free -g | head -2"):
        log(run(probe, check=False, quiet=True).stdout.rstrip())
    if run("cargo --version", check=False, quiet=True).returncode != 0:
        run("curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal")
    run("cargo build --profile maxperf", cwd=repo)
    plugin = os.path.join(repo, "plugins", "redukt-gpu-cuda")
    run("make clean all", cwd=plugin)
    exe_dir = os.path.join(repo, "target", "maxperf")
    shutil.copy(os.path.join(plugin, "libredukt_gpu.so"), exe_dir)

    wdir = os.path.join(repo, "weights", "mamba-130m")
    if not os.path.isfile(os.path.join(wdir, "model.safetensors")):
        run("pip install -q huggingface_hub safetensors")
        from huggingface_hub import snapshot_download
        snapshot_download("state-spaces/mamba-130m-hf", local_dir=wdir, allow_patterns=["*.safetensors", "*.json"])
    rbin = os.path.join(wdir, "model.rbin")
    if not os.path.isfile(rbin):
        run(f"{sys.executable} scripts/convert-weights-gpu.py --input {wdir}/model.safetensors --output {rbin} "
            f"--rbin-version 2 --tokenizer bpe", cwd=repo)

    data = os.path.join(WORK_DIR, "data")
    os.makedirs(data, exist_ok=True)
    if not os.path.isfile(os.path.join(data, "enwik8")):
        run(f"curl -sL {ENWIK8_URL} -o {data}/enwik8.zip && unzip -o -q {data}/enwik8.zip -d {data}")
    blob = open(os.path.join(data, "enwik8"), "rb").read()
    batch = os.path.join(data, "batch10k")       # the 128 windows of run-e-batch (700 KB apart)
    os.makedirs(batch, exist_ok=True)
    for i in range(128):
        open(os.path.join(batch, f"w{i:03d}.10k"), "wb").write(blob[i * 700_000:i * 700_000 + 10_240])
    for d, items in (("curve", CURVE), ("curve2m", [CURVE_TAIL])):
        os.makedirs(os.path.join(data, d), exist_ok=True)
        for name, size in items:
            open(os.path.join(data, d, name), "wb").write(blob[:size])
    return repo, os.path.join(exe_dir, "redukt"), wdir, batch


def subset(src, n, tag):
    d = os.path.join(WORK_DIR, "tmp", f"{tag}_{n}")
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    for f in sorted(os.listdir(src))[:n]:
        shutil.copy(os.path.join(src, f), d)
    return d


# ---------------------------------------------------------------- one measured run

def parse(stderr, row):
    def num(pattern, *groups):
        m = re.search(pattern, stderr)
        return [float(m.group(g)) for g in groups] if m else None

    eng = num(r"(\d+) tokens in ([\d.]+)s of lockstep = ([\d.]+) tok/s", 1, 2, 3)
    if not eng:
        row["note"] += "; no engine line"
        return
    tokens = eng[0]
    row.update(tokens=int(tokens), lockstep_s=eng[1], tok_s=eng[2], wall_ms_per_ts=f"{eng[1] * 1e3 / tokens:.4f}")
    walls = num(r"lockstep phases: CM\+coder ([\d.]+)s, forward ([\d.]+)s, other (-?[\d.]+)s", 1, 2, 3)
    if walls:
        for key, secs in zip(("phase_a_wall_ms", "phase_b_wall_ms", "other_wall_ms"), walls):
            row[key] = f"{secs * 1e3 / tokens:.4f}"
    host = re.search(r"host phases: (.*) = ([\d.]+) ms per token-stream", stderr)
    if host:
        for name, value in re.findall(r"(\w+) ([\d.]+)", host.group(1)):
            row[f"host_{name}_ms"] = value
        row["host_thread_ms"] = host.group(2)
    rust = num(r"forward_batch: \d+ calls, \d+ token-streams; device call ([\d.]+) ms \+ host copy ([\d.]+) ms", 1, 2)
    if rust:
        row.update(ffi_call_ms=rust[0], host_copy_ms=rust[1])
    gpu = num(r"timing: \d+ calls, \d+ rows; kernels ([\d.]+) ms \+ d2h copy ([\d.]+) ms per row", 1, 2)
    if gpu:
        row.update(gpu_kernels_ms=gpu[0], gpu_d2h_ms=gpu[1])
    back = re.search(r"model loaded in [\d.]+s: backbone (\S+), profile (\S+),", stderr)
    if back:
        row["backbone"] = f"{back.group(1).rstrip(',')} {back.group(2).rstrip(',')}"


def measure(ctx, name, op, src, out, jobs, backbone=None, quant=None, threads=None, gpu_timer=True, note=""):
    repo, redukt, wdir = ctx
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out)
    env = dict(os.environ)
    env["REDUKT_GPU_TIMING"] = "1" if gpu_timer else "0"
    if threads:
        env["REDUKT_THREADS"] = str(threads)
    flags = (f" --backbone {backbone}" if backbone else "") + (f" --quant {quant}" if quant else "")
    cmd = (f"{redukt} {op} --input-dir '{src}' --output-dir '{out}' --jobs {jobs}{flags} --weights {wdir} "
           f"--no-governor")
    t0 = time.time()
    r = run(cmd, cwd=repo, check=False, env=env, quiet=True)
    wall = time.time() - t0
    os.makedirs(os.path.join(WORK_DIR, "runs"), exist_ok=True)
    open(os.path.join(WORK_DIR, "runs", f"{name}.txt"), "w").write(f"$ {cmd}\n{r.stderr}")
    files = [f for f in os.listdir(src) if os.path.isfile(os.path.join(src, f))]
    row = {k: "" for k in FIELDS}
    row.update(run=name, op=op, backbone=backbone or "", streams=jobs, pool_threads=threads or "default",
               gpu_timer=int(gpu_timer), files=len(files),
               input_bytes=sum(os.path.getsize(os.path.join(src, f)) for f in files),
               output_bytes=sum(os.path.getsize(os.path.join(out, f)) for f in os.listdir(out)),
               wall_s_incl_load=f"{wall:.1f}", note=note if r.returncode == 0 else f"FAILED rc={r.returncode}")
    parse(r.stderr, row)
    ROWS.append(row)
    log(f"  {name:22s} N={jobs:<4} tokens={row['tokens']} tok/s={row['tok_s']} wall/ts={row['wall_ms_per_ts']} ms | "
        f"A {row['phase_a_wall_ms']} B {row['phase_b_wall_ms']} other {row['other_wall_ms']} | host thread "
        f"{row['host_thread_ms']} (cdf {row['host_cdf_ms']}, softmax {row['host_softmax_ms']}) | ffi "
        f"{row['ffi_call_ms']} copy {row['host_copy_ms']} | kernels {row['gpu_kernels_ms']} d2h {row['gpu_d2h_ms']} "
        f"| {row['note']}")
    flush()
    return row


def roundtrip_note(src, back):
    files = sorted(os.listdir(src))
    good = sum(1 for f in files if os.path.isfile(os.path.join(back, f))
               and open(os.path.join(back, f), "rb").read() == open(os.path.join(src, f), "rb").read())
    return f"batch roundtrip {good}/{len(files)} ({'PASS' if good == len(files) else 'FAIL'})"


def single_check(ctx, src, batch_out, count):
    """batch == single-file sha256 on the first `count` files (plugin, single stream)."""
    repo, redukt, wdir = ctx
    same = []
    for f in sorted(os.listdir(src))[:count]:
        single = os.path.join(WORK_DIR, "tmp", f"single_{f}.rdkt")
        r = run(f"{redukt} compress --input '{os.path.join(src, f)}' --output '{single}' --backbone plugin "
                f"--weights {wdir} --no-governor", cwd=repo, check=False, quiet=True)
        batch = [os.path.join(batch_out, g) for g in os.listdir(batch_out) if g.startswith(f + ".")]
        same.append(r.returncode == 0 and len(batch) == 1 and sha(single) == sha(batch[0]))
    return f"batch==single {sum(same)}/{len(same)} ({'PASS' if same and all(same) else 'FAIL'})"


def curve_rows(src, archives, back, row):
    """One line per file of a curve batch: archive size, bpb, sha256 and (when decoded) the roundtrip."""
    for f in sorted(os.listdir(src), key=lambda n: os.path.getsize(os.path.join(src, n))):
        hit = [os.path.join(archives, g) for g in os.listdir(archives) if g.startswith(f + ".")]
        if len(hit) != 1:
            log(f"    {f}: no archive")
            continue
        size, arch = os.path.getsize(os.path.join(src, f)), os.path.getsize(hit[0])
        rt = "not run"
        if back:
            restored = os.path.join(back, f)
            same = os.path.isfile(restored) and sha(restored) == sha(os.path.join(src, f))
            rt = "PASS" if same else "FAIL"
        CURVE_ROWS.append(dict(file=f, input_bytes=size, archive_bytes=arch, bpb=f"{arch * 8 / size:.4f}",
                               sha256=sha(hit[0]), roundtrip=rt, streams=row["streams"], tok_s=row["tok_s"]))
        log(f"    {f:14s} {size:>9} -> {arch:>8} B  {arch * 8 / size:.4f} bpb  roundtrip {rt}")
    flush()


def curve(ctx, out):
    section("6. enwik8 scale curve through the plugin, 64-bit coder (R-124)")
    data = os.path.join(WORK_DIR, "data")
    src = os.path.join(data, "curve")
    c = measure(ctx, "t4-curve-compress", "compress", src, out("curve"), len(CURVE), backbone="plugin",
                gpu_timer=False, note="10 KB to 1 MB prefixes in one batch")
    if c["note"].startswith("FAILED"):
        return
    d = measure(ctx, "t4-curve-decompress", "decompress", out("curve"), out("curve_back"), len(CURVE),
                gpu_timer=False)
    d["note"] = roundtrip_note(src, out("curve_back"))
    log(f"    {d['note']}")
    curve_rows(src, out("curve"), out("curve_back"), c)
    if time.time() - T_START > 5.5 * 3600:
        log("    2 MB point skipped: time guard")
        return
    src2 = os.path.join(data, "curve2m")
    c2 = measure(ctx, "t4-curve-compress-2m", "compress", src2, out("curve2m"), 1, backbone="plugin",
                 gpu_timer=False, note="2 MB prefix alone, compress only")
    if not c2["note"].startswith("FAILED"):
        curve_rows(src2, out("curve2m"), None, c2)


def main():
    repo, redukt, wdir, batch = setup()
    ctx = (repo, redukt, wdir)
    out = lambda tag: os.path.join(WORK_DIR, "out", tag)
    section("2. Plugin (T4) — compress, timers on")
    srcs = {n: subset(batch, n, "in") for n in (12, 32, 128)}
    for n in (12, 32, 128):
        row = measure(ctx, f"t4-compress-n{n}", "compress", srcs[n], out(f"c{n}"), n, backbone="plugin")
        if n in (12, 128) and not row["note"].startswith("FAILED"):
            row["note"] = single_check(ctx, srcs[n], out(f"c{n}"), 3)
            log(f"    {row['note']}")
            flush()

    section("3. Plugin (T4) — decompress, timers on")
    d12 = measure(ctx, "t4-decompress-n12", "decompress", out("c12"), out("d12"), 12)
    d12["note"] = roundtrip_note(srcs[12], out("d12"))
    log(f"    {d12['note']}")
    if d12["tok_s"] and float(d12["tok_s"]) > 250:      # header routed to the plugin, not to the CPU
        d128 = measure(ctx, "t4-decompress-n128", "decompress", out("c128"), out("d128"), 128)
        d128["note"] = roundtrip_note(srcs[128], out("d128"))
        log(f"    {d128['note']}")
    else:
        log("    decompress ran on the CPU backbone (or failed): N=128 decompress skipped")
    flush()

    section("4. Controls: plugin timer off (N=128), 2 pool threads (N=32)")
    measure(ctx, "t4-compress-n128-notimer", "compress", srcs[128], out("c128b"), 128, backbone="plugin",
            gpu_timer=False, note="no extra stream synchronize")
    measure(ctx, "t4-compress-n32-2thr", "compress", srcs[32], out("c32t2"), 32, backbone="plugin", threads=2)
    measure(ctx, "t4-compress-n32-1thr", "compress", srcs[32], out("c32t1"), 32, backbone="plugin", threads=1)

    section("5. CPU Q8 lockstep on the same host (4 vCPU)")
    measure(ctx, "cpu-q8-compress-n4", "compress", subset(batch, 4, "cpu"), out("cpu4"), 4, backbone="mamba",
            quant="q8")
    measure(ctx, "cpu-q8-compress-n12", "compress", srcs[12], out("cpu12"), 12, backbone="mamba", quant="q8")
    flush()
    if RUN_CURVE:
        curve(ctx, out)
    log(f"\nDONE in {(time.time() - T_START) / 60:.1f} min")
    flush()


if __name__ == "__main__":
    try:
        main()
    finally:
        flush()
        for d in ("redukt", "data", "tmp", "out"):      # keep the kernel output small: CSV, report, run logs
            shutil.rmtree(os.path.join(WORK_DIR, d), ignore_errors=True)
