#!/usr/bin/env python3
"""
Redukt — cross-OS gate (CLAUDE.md gate 2b) for the 64-bit range coder of R-124 and the SIMD host kernels
of R-118. Kaggle CPU (no GPU): Linux x86-64, 4-vCPU Xeon.

The archives of the format written since 2026-12-03 (PROFILE bit 7, CDF total 2^28) had only been produced on
Windows. This run builds the same commit on Linux and checks, against the Windows values pinned below:

  1. `cargo test --release` (unit + lint + integration without weights): includes the bit-identity tests of the
     AVX2 host kernels (R-118) on a second CPU family.
  2. The golden fixture: a fresh `compress --quant f32` of `golden-input.bin` equals `data/test-fixtures/golden.rdkt`,
     and `--coder 32` equals `golden-coder32.rdkt`.
  3. enwik8 first 10,240 bytes, Q8 and F32, and first 102,400 bytes, Q8: archive sha256 equals the Windows one.
  4. The same Q8 10 KB archive with `REDUKT_NO_SIMD=1` (scalar tier) and its decode, both directions.
  5. A Windows-written archive (embedded below, 1,184 bytes) decodes on Linux to the same 10,240 bytes.
  6. Roundtrip of everything written here.

Run 1 (commit ecd8bdd): every product check passed; the two `cargo test` rows failed because 5 integration tests
did not find the binary on Linux (test harness, fixed in f988839). Run 2 (commit f988839): same product
checks; `golden_fixtures_are_pinned` failed because the new Linux fixtures were git-ignored and missing from the
commit (fixed in 8d5a067). Run 3 (commit 8d5a067) repeats everything.

Outputs (/kaggle/working): linux-gate.csv, linux-gate-report.txt, archives/enwik8.10k.{q8,f32}.rdkt (the Linux
reference fixtures for `data/test-fixtures/linux-x86_64/`).

Launch (repo root, after scripts/kaggle-setup.sh):
    cp notebooks/r124-linux-gate.py notebooks/r124-linux-gate/
    python -m kaggle kernels push -p notebooks/r124-linux-gate
    python -m kaggle kernels output <user>/r124-linux-gate -p data/benchmark/results/linux-gate-r124/run-1

Copyright 2026 Redukt Contributors. Apache-2.0 License.
"""

import base64
import csv
import hashlib
import os
import shutil
import subprocess
import sys
import time

REPO_URL = os.environ.get("REDUKT_REPO", "https://github.com/DavidCaastro/redukt.git")
REDUKT_REF = os.environ.get("REDUKT_REF", "8d5a067")   # run 1 was ecd8bdd, run 2 f988839
WORK_DIR = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.path.abspath("linux-gate-out")
ENWIK8_URL = "http://mattmahoney.net/dc/enwik8.zip"
T_START = time.time()

# Archives written on Windows x86-64 (i5-1235U, AVX2) by the R-124 build, 2026-12-03.
WINDOWS = {
    ("enwik8.10k", "q8"): (1184, "3be9661a7b467a8b2a8ee28673dde338ee8d069c1a5ea1e91855240b63dad414"),
    ("enwik8.10k", "f32"): (1180, "f1bdf91d3cba12882d18442fcbf04a0506f91fec9550fc49864f7113d65c880b"),
    ("enwik8.100k", "q8"): (12334, "7172a652bd9d57a1e184c5ae88700f71014a4c8c2530ce8a862869a98f385cb5"),
}
WINDOWS_Q8_10K_B64 = (
    "UkRLVAUAAAAAKAAAwNEMAQAmpTOtApXfbMA05rel/57dgCsfKhAyBgT7TFMR/m3oupILg/VXdiK7Wsz1+jk3LDSGv+aoVhE6aLeb"
    "GMSCTUdU+7F0t7EAauayOTzklUfNH59rR9LvaO18h6uDNTlpHkmV4an3ceJs3FQ1ulFmDzdX51l8SK9EVGgzMZuRLTYzYArzA7Zr"
    "uApnCFpqR2P9evZv6k+iM/HCOncBnm8ZJ/zNoc8hhB4+qiwy9zwmkl2Df0OIjYeR9h17e5vrOkKu71GXGmufWFtwBwpkl3T6RdYJ"
    "m0/2d9kpLjnW+J187MsQ4ysg24PLsL42TW1TvQdl2ZiXPXytVmpSXTSr16CVXZu1Sn21H/+VwYUpqZdNdipD+2LyE5GET0c/Gxdk"
    "AE9FxfCmF2AH3mkWJ5ELvswHEsyTDf+JSxVd/8XqJK68nbtgFNVwN7pQZScW8PPiUnWPEw+60KyZ4XXVQV5koCQNaCa9xDR1sPzb"
    "5gGQesCEpXO+7RAvddFu1tZ+Fx4S3o50U37bK8Z16rqKrfyttq6FmrntRD0dC8E8B7dnY0Onx1UVzbNDCQnaMZtrg6T71gvItOO1"
    "1mZjkicl9+wj+o+xpGiHXM4/pBLlxkiG1EpPKgrHHi0HPGj01sREEUlz/IAbHRB9fCLEQcmQIjKbN1V3xJIDftBYm1ai5RvnqJhi"
    "qgKaiqLPTzKXYmqKzjcSuZM4cqykd9N402UF4HmazUMB9xyfIvM6dcDo190BfrGxcYrWQ62+u1/XlD5jzhGqC32NEDgm+c10gYI2"
    "o8YfdxByhNmsdEtH0Q3H03qiWInSLo5EGBLDRuPOr8NESX1Zphhb1j7BGtKNPDUGyrsypMjRvRQmrPWDX9OsVb3c+9MX71csYhmZ"
    "unv/udjTmBql2nTDcHhYp4Zs/7Kn7UGnkzxf9l4C9/TeXYc3lEyKgc2Fy0oJ5UahO4X627pufAWAzYqVhkaoCZC5Vhvg3NN7MgWT"
    "REAsf/uqACkW27lww9Dc+ITI8LYCVODVboksk3886hFI/toHno16EuJC5Z4Sy6tctSQ06W9KT0Xf6BvekGnIYXtnYonJfKzZyl2E"
    "zcCoUmaBQanDGgNyKCuNUEWaBxpb3FvuXn+YWBQCMJgRLJ/IFgORH5dTVGd4HxPL+LyaLbDorxhuH8rIkszcTH5O6cJ5VZhT+eoL"
    "KzIpjDYm3t0O/l7mX7Kj4GriVgeVE4qpOT0kdzLWpyFO1DqM8yH/ZRiTvgA3ZPoxY8sfqQJjiHyPOoss0iDe7yt/yptitDcQECjU"
    "h3bTYYcuNbqIpXfuGiffjERmw3pVtSnB9xo635T4lV/Q/PC6VPgM7T0lIhaJ4Gn+wrg0FD/pDyYhE4tH0me0bHISs/L1Wii0A9E5"
    "7NApepZrvLWttZyjdi6CHRjqdhdzVmIH1fI8H5yYyt2VW8hJob04Nw5/1WFWG3Ur8nyEQ4UG7CHi1ZhtRjQzMkW0kj4B0j/GR4EK"
    "Zc96x2vnGq6YmeUnHi7Wr12ROmi1DRrl0lLXDJ7zHjCcHlD/lk3rymlW4eJ4U9m61mEd7aJaxP6mlBw="
)

ROWS, REPORT = [], []
FIELDS = ["check", "file", "config", "bytes", "sha256", "expected_sha256", "result", "seconds"]


def log(msg):
    print(msg, flush=True)
    REPORT.append(msg)


def run(cmd, cwd=None, check=True, env=None):
    print(f"$ {cmd}", flush=True)
    r = subprocess.run(cmd, shell=True, cwd=cwd, capture_output=True, text=True, env=env)
    if r.returncode != 0:
        print(r.stdout[-2000:])
        print(r.stderr[-3000:], file=sys.stderr)
        if check:
            raise RuntimeError(f"command failed ({r.returncode}): {cmd}")
    return r


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def record(check, file, config, path, expected, ok, seconds=0.0):
    size = os.path.getsize(path) if path and os.path.isfile(path) else ""
    digest = sha(path) if size != "" else ""
    ROWS.append(dict(check=check, file=file, config=config, bytes=size, sha256=digest, expected_sha256=expected,
                     result="PASS" if ok else "FAIL", seconds=f"{seconds:.1f}"))
    log(f"  [{'PASS' if ok else 'FAIL'}] {check:28s} {file:14s} {config:18s} {size} B {digest[:16]}")
    flush()


def flush():
    with open(os.path.join(WORK_DIR, "linux-gate.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(ROWS)
    with open(os.path.join(WORK_DIR, "linux-gate-report.txt"), "w") as f:
        f.write("\n".join(REPORT) + "\n")


def main():
    os.makedirs(WORK_DIR, exist_ok=True)
    repo = os.path.join(WORK_DIR, "redukt")
    if not os.path.isdir(repo):
        run(f"git clone -q {REPO_URL} {repo}")
        run(f"git checkout -q {REDUKT_REF}", cwd=repo)
    log("commit " + run("git rev-parse HEAD", cwd=repo).stdout.strip())
    os.environ["PATH"] = os.path.expanduser("~/.cargo/bin:") + os.environ["PATH"]
    log(run("lscpu | grep -E 'Model name|^CPU\\(s\\)|Thread' | cut -c1-120", check=False).stdout.rstrip())
    log("avx2 " + run("grep -c -m1 avx2 /proc/cpuinfo", check=False).stdout.strip()
        + " avx512f " + run("grep -c -m1 avx512f /proc/cpuinfo", check=False).stdout.strip())
    if run("cargo --version", check=False).returncode != 0:
        run("curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal")
    log(run("rustc --version", cwd=repo).stdout.strip())

    # 1. tests
    t0 = time.time()
    run("cargo build --release", cwd=repo)
    tests = run("cargo test --release 2>&1 | grep -E -A2 '^test result|FAILED|panicked'", cwd=repo, check=False)
    log(tests.stdout.rstrip())
    lines = [l for l in tests.stdout.splitlines() if l.startswith("test result")]
    ok = bool(lines) and all("0 failed" in l and l.startswith("test result: ok") for l in lines)
    record("cargo test --release", "-", f"{len(lines)} suites", None, "", ok, time.time() - t0)
    simd_off = dict(os.environ, REDUKT_NO_SIMD="1")
    tests = run("cargo test --release 2>&1 | grep -E '^test result|FAILED|panicked'", cwd=repo, check=False,
                env=simd_off)
    lines = [l for l in tests.stdout.splitlines() if l.startswith("test result")]
    ok = bool(lines) and all("0 failed" in l and l.startswith("test result: ok") for l in lines)
    record("cargo test, REDUKT_NO_SIMD=1", "-", f"{len(lines)} suites", None, "", ok)

    wdir = os.path.join(repo, "weights", "mamba-130m")
    if not os.path.isfile(os.path.join(wdir, "model.safetensors")):
        run("pip install -q huggingface_hub safetensors")
        from huggingface_hub import snapshot_download
        snapshot_download("state-spaces/mamba-130m-hf", local_dir=wdir, allow_patterns=["*.safetensors", "*.json"])
    redukt = os.path.join(repo, "target", "release", "redukt")
    data = os.path.join(WORK_DIR, "data")
    out = os.path.join(WORK_DIR, "archives")
    os.makedirs(data, exist_ok=True)
    os.makedirs(out, exist_ok=True)
    run(f"curl -sL {ENWIK8_URL} -o {data}/enwik8.zip && unzip -o -q {data}/enwik8.zip -d {data}")
    blob = open(os.path.join(data, "enwik8"), "rb").read()
    inputs = {"enwik8.10k": blob[:10_240], "enwik8.100k": blob[:102_400]}
    for name, content in inputs.items():
        open(os.path.join(data, name), "wb").write(content)

    def compress(src, dst, flags="", env=None):
        t = time.time()
        r = run(f"{redukt} compress --input '{src}' --output '{dst}' --backbone mamba --weights {wdir} "
                f"--no-governor {flags}",
                cwd=repo, check=False, env=env)
        return r.returncode == 0, time.time() - t

    def decodes_to(archive, original, env=None):
        back = archive + ".back"
        r = run(f"{redukt} decompress --input '{archive}' --output '{back}' --weights {wdir} --no-governor",
                cwd=repo, check=False, env=env)
        return r.returncode == 0 and open(back, "rb").read() == original

    # 2. golden fixtures
    fx = os.path.join(repo, "data", "test-fixtures")
    golden_in = os.path.join(fx, "golden-input.bin")
    for fixture, flags in (("golden.rdkt", "--quant f32"), ("golden-coder32.rdkt", "--quant f32 --coder 32")):
        dst = os.path.join(out, "linux-" + fixture)
        ok, dt = compress(golden_in, dst, flags)
        want = sha(os.path.join(fx, fixture))
        record("golden fixture", fixture, flags, dst, want, ok and sha(dst) == want, dt)
    for fixture in ("golden.rdkt", "golden-coder32.rdkt", "golden.azth"):
        path = os.path.join(fx, fixture)
        record("golden fixture decodes", fixture, "-", path, "", decodes_to(path, open(golden_in, "rb").read()))

    # 3. Windows == Linux on real archives
    for (name, quant), (size, want) in WINDOWS.items():
        dst = os.path.join(out, f"{name}.{quant}.rdkt")
        ok, dt = compress(os.path.join(data, name), dst, f"--quant {quant}")
        same = ok and sha(dst) == want and os.path.getsize(dst) == size
        record("windows == linux", name, quant, dst, want, same, dt)
        record("roundtrip", name, quant, dst, "", ok and decodes_to(dst, inputs[name]))

    # 4. scalar tier
    want = WINDOWS[("enwik8.10k", "q8")][1]
    scalar = os.path.join(out, "enwik8.10k.q8.nosimd.rdkt")
    ok, dt = compress(os.path.join(data, "enwik8.10k"), scalar, "--quant q8", env=simd_off)
    record("scalar tier == simd tier", "enwik8.10k", "q8 NO_SIMD", scalar, want, ok and sha(scalar) == want, dt)
    simd = os.path.join(out, "enwik8.10k.q8.rdkt")
    record("scalar decodes simd", "enwik8.10k", "q8", simd, "", decodes_to(simd, inputs["enwik8.10k"], env=simd_off))
    record("simd decodes scalar", "enwik8.10k", "q8", scalar, "", ok and decodes_to(scalar, inputs["enwik8.10k"]))

    # 5. a Windows-written archive decodes here
    win = os.path.join(out, "windows-enwik8.10k.q8.rdkt")
    open(win, "wb").write(base64.b64decode(WINDOWS_Q8_10K_B64))
    record("windows archive decodes", "enwik8.10k", "q8", win, want,
           sha(win) == want and decodes_to(win, inputs["enwik8.10k"]))

    failed = [r for r in ROWS if r["result"] != "PASS"]
    log(f"\n{len(ROWS) - len(failed)}/{len(ROWS)} checks passed; DONE in {(time.time() - T_START) / 60:.1f} min")


if __name__ == "__main__":
    try:
        main()
    finally:
        flush()
        for name in os.listdir(os.path.join(WORK_DIR, "archives")) if os.path.isdir(
                os.path.join(WORK_DIR, "archives")) else []:
            if name.endswith(".back") or "100k" in name:
                os.remove(os.path.join(WORK_DIR, "archives", name))
        for d in ("redukt", "data"):
            shutil.rmtree(os.path.join(WORK_DIR, d), ignore_errors=True)
