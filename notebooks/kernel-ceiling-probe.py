#!/usr/bin/env python3
"""
Redukt — Fase 22 gates 2 and 3 (R-127, R-128): what the parts of an exact step cost on a T4, in isolation.

Gate 0 measured 19,772 tok/s with PyTorch driving RWKV-4 169M (fp16 products, not reproducible integers); the text
threshold is 57,000 tok/s. Gate 1 showed that integer-valued operands make the coder integers reproducible. This
probe has no model: it times, on random data with the real shapes, the three parts a native step would be made of.

  1. Products. One step of one row is 60 products 768 -> 768, 12 of 768 -> 3072, 12 of 3072 -> 768 and the head
     768 -> 50,277 (130.6 M multiply-adds). Candidates, all through cuBLAS `cublasGemmEx` on the same buffers:
       fp32 and fp16 (reference, not exact); fp16 operands with fp32 accumulation (exact while every partial sum
       is below 2^24: weights of 8 bits x activations of 12 bits, column chunks); int8 operands with int32 or fp32
       accumulation (exact; 12-bit activations as two int8 digits = two products).
     Each exact candidate is compared with an int64 product on the CPU.
  2. Everything between the products of a layer, fused into six CUDA kernels written with single IEEE operations
     (no contraction): layer-norm statistics from integer sums, state update with a polynomial exp, quantization.
     Checked bit for bit against the same formulas written as PyTorch operations.
  3. The probability pipeline without division (R-127): requantized logits -> table exp -> frequency = value + 1;
     the cumulative order is striped (token i belongs to class i mod 256) so that encoder and decoder need one
     maximum pass and one sum pass over the row, fully coalesced. Checked against the PyTorch reference.

Result: tok/s-equivalent of each combination = rows / (products + 12 x layer kernels + pipeline), and cost per GB.
It is a sum of parts measured in isolation (DERIVED), not an engine.

Version 3 (after the first run, `kernel-ceiling-probe/run-1`):
  * the fp16 -> fp16 reference of run 1 is void: its scalars were passed as fp32 where cuBLAS reads fp16, so alpha
    was 0 and nothing was multiplied (157-671 "TFLOPS"). Fixed.
  * int8 -> int32 refused the head (status 15) with 50,277 outputs; here int8 operands get the outputs padded to a
    multiple of 4.
  * section 5 runs a synthetic step (all the products of a step, the six kernels of the 12 layers, the head and
    the pipeline in blocks of 2,048 rows, on dummy buffers) back to back for 20 s: run 1 timed 5 repetitions of
    a fraction of a millisecond, which says nothing about what a 70 W card sustains.

`SMOKE=1` runs the PyTorch references on the CPU with small shapes (no cuBLAS, no CUDA kernels).

Launch (repo root, after scripts/kaggle-setup.sh):
    cp notebooks/kernel-ceiling-probe.py notebooks/kernel-ceiling-probe/
    python -m kaggle kernels push -p notebooks/kernel-ceiling-probe
    python -m kaggle kernels output <user>/kernel-ceiling-probe -p data/benchmark/results/kernel-ceiling-probe/run-1

Outputs (/kaggle/working): probe-report.txt, products.csv, parts.csv, summary.csv.

Copyright 2026 Redukt Contributors. Apache-2.0 License.
"""

import csv
import ctypes
import os
import subprocess
import sys
import time
import traceback

import torch

SMOKE = os.environ.get("SMOKE") == "1"
WORK_DIR = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.path.abspath("gpu-probe-out")
D = 32 if SMOKE else 768
V = 1000 if SMOKE else 50277
LAYERS = 12
SIZES = [8] if SMOKE else [2048, 8192]
BYTES_PER_TOKEN = 3.687                  # enwik8 with the gpt-neox tokenizer (gate 0)
USD_PER_HOUR = 0.25
THRESHOLD_TOK_S = 57_000
LUT_STEP, LUT_SIZE = 256, 22 * 256
STRIPE = 256
REQ_SHIFT = 24
T_START = time.time()
REPORT, PRODUCTS, PARTS, SUMMARY = [], [], [], []
# (name, inputs K, outputs M, products of this shape per step)
SHAPES = [("layer", D, D, 5 * LAYERS), ("ffn key", D, 4 * D, LAYERS), ("ffn value", 4 * D, D, LAYERS),
          ("head", D, V, 1)]
CUDA_R_32F, CUDA_R_16F, CUDA_R_8I, CUDA_R_32I = 0, 2, 3, 10
COMPUTE_16F, COMPUTE_32F, COMPUTE_32I = 64, 68, 72
CUDA_TYPE = {torch.float32: CUDA_R_32F, torch.float16: CUDA_R_16F, torch.int8: CUDA_R_8I, torch.int32: CUDA_R_32I}


def log(msg):
    print(msg, flush=True)
    REPORT.append(msg)


def section(title):
    log(f"\n{'=' * 72}\n  {title}   [t+{(time.time() - T_START) / 60:.1f} min]\n{'=' * 72}")


def flush():
    os.makedirs(WORK_DIR, exist_ok=True)
    with open(os.path.join(WORK_DIR, "probe-report.txt"), "w") as f:
        f.write("\n".join(REPORT) + "\n")
    for name, rows in (("products.csv", PRODUCTS), ("parts.csv", PARTS), ("summary.csv", SUMMARY)):
        if rows:
            with open(os.path.join(WORK_DIR, name), "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def timed(fn, device, reps=5, warm=2):
    for _ in range(warm):
        fn()
    sync(device)
    t0 = time.time()
    for _ in range(reps):
        fn()
    sync(device)
    return (time.time() - t0) / reps


def guarded(label, fn):
    """Run one measurement; a failure is reported and the probe goes on."""
    try:
        return fn()
    except Exception as e:                                               # noqa: BLE001 - report and continue
        log(f"  {label}: FAILED {type(e).__name__}: {str(e).splitlines()[0][:200] if str(e) else ''}")
        log("    " + traceback.format_exc().strip().splitlines()[-2].strip()[:200])
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return None


# ---------------------------------------------------------------- 1. products

class Cublas:
    """`cublasGemmEx` of the library PyTorch already loaded, on PyTorch tensors."""

    def __init__(self):
        a = torch.ones(4, 4, device="cuda")
        (a @ a).sum().item()                                             # makes PyTorch load cuBLAS
        path = None
        with open("/proc/self/maps") as f:
            for line in f:
                if "libcublas.so" in line:
                    path = line.split()[-1]
                    break
        if path is None:
            raise RuntimeError("libcublas is not mapped in this process")
        self.lib = ctypes.CDLL(path)
        self.handle = ctypes.c_void_p()
        status = self.lib.cublasCreate_v2(ctypes.byref(self.handle))
        if status != 0:
            raise RuntimeError(f"cublasCreate_v2 status {status}")
        self.lib.cublasSetMathMode(self.handle, 16)                      # no reduced-precision reductions
        p, i = ctypes.c_void_p, ctypes.c_int
        self.lib.cublasGemmEx.argtypes = [p, i, i, i, i, i, p, p, i, i, p, i, i, p, p, i, i, i, i]
        self.lib.cublasGemmEx.restype = i
        log(f"  cuBLAS: {path}")

    def gemm(self, x, w, out, compute, cols=None):
        """out (N x M) = x (N x K) . w (M x K)^T, optionally on the column range `cols` = (a, b) only."""
        n, k = x.shape
        m = w.shape[0]
        a, b = cols or (0, k)
        if compute == COMPUTE_16F:                                       # scalars in the compute type
            one, zero = ctypes.c_uint16(0x3C00), ctypes.c_uint16(0)
        else:
            scalar = ctypes.c_int if compute == COMPUTE_32I else ctypes.c_float
            one, zero = scalar(1), scalar(0)
        status = self.lib.cublasGemmEx(
            self.handle, 1, 0, m, n, b - a, ctypes.byref(one),
            w.data_ptr() + a * w.element_size(), CUDA_TYPE[w.dtype], k,
            x.data_ptr() + a * x.element_size(), CUDA_TYPE[x.dtype], k,
            ctypes.byref(zero), out.data_ptr(), CUDA_TYPE[out.dtype], m, compute, -1)
        if status != 0:
            raise RuntimeError(f"cublasGemmEx status {status}")


# (name, operand dtype, output dtype, compute type, largest |activation|, exact)
CANDIDATES = [
    ("fp32", torch.float32, torch.float32, COMPUTE_32F, 2047, False),
    ("fp16 -> fp16", torch.float16, torch.float16, COMPUTE_16F, 2047, False),
    ("fp16 -> fp32", torch.float16, torch.float32, COMPUTE_32F, 2047, True),
    ("int8 -> int32", torch.int8, torch.int32, COMPUTE_32I, 127, True),
    ("int8 -> fp32", torch.int8, torch.float32, COMPUTE_32F, 127, True),
]


def padded(m, dtype):
    """cuBLAS takes int8 operands only with the output count a multiple of 4 (run 1: status 15 at 50,277)."""
    return m + (-m % 4) if dtype is torch.int8 else m


def operands(n, k, m, dtype, amax, device, same_sign=False):
    g = torch.Generator().manual_seed(n + k + m)
    m = padded(m, dtype)
    if same_sign:
        x, w = torch.full((n, k), amax), torch.full((m, k), 127)
    else:
        x = torch.randint(-amax, amax + 1, (n, k), generator=g)
        w = torch.randint(-127, 128, (m, k), generator=g)
    return x.to(device, dtype), w.to(device, dtype)


def exactness(blas, device):
    """Each exact candidate against an int64 product on the CPU: random signs, and the worst case in chunks."""
    for name, dt, out_dt, compute, amax, exact in CANDIDATES:
        if not exact:
            continue

        def check(name=name, dt=dt, out_dt=out_dt, compute=compute, amax=amax):
            notes = []
            for label, same in (("random signs, K = 768", False), ("all operands at the maximum", True)):
                x, w = operands(64, D, D, dt, amax, device, same)
                bound = 127 * amax * D
                chunks = 1 if (out_dt is torch.int32 or not same) else -(-bound // ((1 << 24) - 1))
                edges = [D * c // chunks for c in range(chunks + 1)]
                out = torch.empty(64, D, device=device, dtype=out_dt)
                acc = torch.zeros(64, D, dtype=torch.int64)
                for a, b in zip(edges, edges[1:]):
                    blas.gemm(x, w, out, compute, (a, b))
                    acc += out.cpu().long()
                want = x.cpu().long() @ w.cpu().long().T
                notes.append(f"{label} ({chunks} chunk{'s' if chunks > 1 else ''}): max |difference| "
                             f"{int((acc - want).abs().max())}")
            log(f"  {name:14s} " + "; ".join(notes))

        guarded(f"{name} exactness", check)


def products(blas, device):
    section("2. Products (cublasGemmEx; one product of each shape, N rows)")
    log("  step of one row = 60 x layer + 12 x ffn key + 12 x ffn value + head = "
        f"{sum(c * k * m for _, k, m, c in SHAPES) / 1e6:.1f} M multiply-adds")
    step_ms = {}
    for n in SIZES:
        for name, dt, out_dt, compute, amax, exact in CANDIDATES:
            total = 0.0
            for shape, k, m, count in SHAPES:
                def one(k=k, m=m, shape=shape, count=count, dt=dt, out_dt=out_dt, compute=compute, amax=amax):
                    x, w = operands(n, k, m, dt, amax, device)
                    out = torch.empty(n, padded(m, dt), device=device, dtype=out_dt)
                    if blas is None:                                     # PyTorch's own product instead
                        if device.type == "cuda" and (dt is not out_dt or not dt.is_floating_point):
                            raise RuntimeError("needs cublasGemmEx")
                        xf, wt = x.float(), w.float().t().contiguous()
                        if device.type == "cuda":
                            xf, wt = xf.to(dt), wt.to(dt)
                        t = timed(lambda: torch.mm(xf, wt), device, reps=2, warm=1)
                    else:
                        t = timed(lambda: blas.gemm(x, w, out, compute), device)
                    PRODUCTS.append(dict(rows=n, candidate=name, shape=shape, inputs=k, outputs=m, per_step=count,
                                         ms=f"{t * 1e3:.3f}", tflops=f"{2 * n * k * m / t / 1e12:.2f}"))
                    log(f"  N={n:<5d} {name:14s} {shape:10s} {k:5d} -> {m:5d}  {t * 1e3:9.3f} ms  "
                        f"{2 * n * k * m / t / 1e12:6.2f} TFLOPS")
                    return t * count

                got = guarded(f"N={n} {name} {shape}", one)
                total = None if (got is None or total is None) else total + got
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            if total is not None:
                step_ms[(n, name)] = total * 1e3
                log(f"  N={n:<5d} {name:14s} all products of a step: {total * 1e3:9.2f} ms = "
                    f"{total * 1e3 / n:.5f} ms per row -> {n / total:9.0f} tok/s if nothing else cost anything")
            flush()
        if blas is not None:
            guarded(f"N={n} chunked", lambda: chunked(blas, device, n, step_ms))
    return step_ms


def chunked(blas, device, n, step_ms):
    """fp16 -> fp32 with the column chunks 12-bit activations need (laptop: 4-6 per 768 columns, 13-14 per
    3072); chunk results are added in fp64. The head stays in one chunk (10-bit activations there)."""
    total = 0.0
    for shape, k, m, count in SHAPES:
        chunks = 1 if shape == "head" else (14 if k == 4 * D else 6)
        x, w = operands(n, k, m, torch.float16, 2047, device)
        out = torch.empty(n, m, device=device, dtype=torch.float32)
        acc = torch.zeros(n, m, device=device, dtype=torch.float64) if chunks > 1 else None
        edges = [k * c // chunks for c in range(chunks + 1)]

        def run():
            for a, b in zip(edges, edges[1:]):
                blas.gemm(x, w, out, COMPUTE_32F, (a, b))
                if acc is not None:
                    acc.add_(out) if a else acc.copy_(out)

        t = timed(run, device)
        total += t * count
        PRODUCTS.append(dict(rows=n, candidate=f"fp16 -> fp32, {chunks} chunks", shape=shape, inputs=k, outputs=m,
                             per_step=count, ms=f"{t * 1e3:.3f}", tflops=f"{2 * n * k * m / t / 1e12:.2f}"))
        log(f"  N={n:<5d} fp16 -> fp32 in {chunks:2d} chunks  {shape:10s} {t * 1e3:9.3f} ms  "
            f"{2 * n * k * m / t / 1e12:6.2f} TFLOPS")
        del x, w, out, acc
        torch.cuda.empty_cache()
    step_ms[(n, "fp16 -> fp32, chunked")] = total * 1e3
    log(f"  N={n:<5d} fp16 -> fp32 chunked, all products of a step: {total * 1e3:9.2f} ms -> {n / total:9.0f} tok/s")


# ---------------------------------------------------------------- 2. fused layer kernels

CUDA_SRC = r"""
typedef long long i64;
#define MUL(a, b) __fmul_rn((a), (b))
#define ADD(a, b) __fadd_rn((a), (b))
#define SUB(a, b) __fadd_rn((a), -(b))

__device__ inline float pexp(float x) {            /* exp(x) for x <= 0; single IEEE operations only */
    if (x < -87.0f) return 0.0f;
    float n = floorf(ADD(MUL(x, 1.4426950408889634f), 0.5f));
    float r = SUB(SUB(x, MUL(n, 0.693359375f)), MUL(n, -2.12194440e-4f));
    float p = ADD(MUL(r, 1.0f / 720.0f), 1.0f / 120.0f);
    p = ADD(MUL(p, r), 1.0f / 24.0f);
    p = ADD(MUL(p, r), 1.0f / 6.0f);
    p = ADD(MUL(p, r), 0.5f);
    p = ADD(MUL(p, r), 1.0f);
    p = ADD(MUL(p, r), 1.0f);
    return MUL(p, __int_as_float(((int)n + 127) << 23));
}

__device__ inline float psig(float x) {
    float e = pexp(-fabsf(x));
    float s = 1.0f / ADD(1.0f, e);
    return x >= 0.0f ? s : MUL(e, s);
}

__device__ inline unsigned short q16(float x, float scale, float amax) {   /* quantize, write as fp16 bits */
    float q = rintf(MUL(x, scale));
    q = fminf(fmaxf(q, -amax), amax);
    int m = (int)fabsf(q);
    if (m == 0) return 0;
    int e = 31 - __clz(m);
    unsigned short bits = (unsigned short)(((e + 15) << 10) | ((m << (10 - e)) & 0x3FF));
    return q < 0.0f ? (bits | 0x8000) : bits;
}

__device__ inline float normed(float x, float mean, float rstd, float w, float b) {
    return ADD(MUL(MUL(SUB(x, mean), rstd), w), b);
}

__device__ inline float mixed(float xx, float prev, float mix) {
    return ADD(MUL(xx, mix), MUL(prev, SUB(1.0f, mix)));
}

extern "C" __global__ void mix3(const float* x, const float* mean, const float* rstd, const float* lw,
        const float* lb, float* xa, const float* mk, const float* mv, const float* mr, unsigned short* qk,
        unsigned short* qv, unsigned short* qr, float sk, float sv, float sr, float amax, int n, int d) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * d) return;
    int row = i / d, c = i % d;
    float xx = normed(x[i], mean[row], rstd[row], lw[c], lb[c]);
    float prev = xa[i];
    xa[i] = xx;
    qk[i] = q16(mixed(xx, prev, mk[c]), sk, amax);
    qv[i] = q16(mixed(xx, prev, mv[c]), sv, amax);
    qr[i] = q16(mixed(xx, prev, mr[c]), sr, amax);
}

extern "C" __global__ void mix2(const float* x, const float* mean, const float* rstd, const float* lw,
        const float* lb, float* xf, const float* mk, const float* mr, unsigned short* qk, unsigned short* qr,
        float sk, float sr, float amax, int n, int d) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * d) return;
    int row = i / d, c = i % d;
    float xx = normed(x[i], mean[row], rstd[row], lw[c], lb[c]);
    float prev = xf[i];
    xf[i] = xx;
    qk[i] = q16(mixed(xx, prev, mk[c]), sk, amax);
    qr[i] = q16(mixed(xx, prev, mr[c]), sr, amax);
}

extern "C" __global__ void wkv(const float* ka, const float* va, const float* ra, const float* ik,
        const float* iv, const float* ir, const float* tf, const float* td, float* aa, float* bb, float* pp,
        unsigned short* qo, float so, float amax, int n, int d) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * d) return;
    int c = i % d;
    float k = MUL(ka[i], ik[c]), v = MUL(va[i], iv[c]), r = psig(MUL(ra[i], ir[c]));
    float a = aa[i], b = bb[i], p = pp[i];
    float ww = ADD(tf[c], k);
    float qq = fmaxf(p, ww);
    float e1 = pexp(SUB(p, qq)), e2 = pexp(SUB(ww, qq));
    float out = ADD(MUL(e1, a), MUL(e2, v)) / ADD(MUL(e1, b), e2);
    ww = ADD(p, td[c]);
    qq = fmaxf(ww, k);
    e1 = pexp(SUB(ww, qq));
    e2 = pexp(SUB(k, qq));
    aa[i] = ADD(MUL(e1, a), MUL(e2, v));
    bb[i] = ADD(MUL(e1, b), e2);
    pp[i] = qq;
    qo[i] = q16(MUL(r, out), so, amax);
}

extern "C" __global__ void relu2q(const float* ka, const float* ik, unsigned short* q, float s, float amax,
        int n, int d) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * d) return;
    float k = fmaxf(MUL(ka[i], ik[i % d]), 0.0f);
    q[i] = q16(MUL(k, k), s, amax);
}

/* x += [sigmoid(gate)] * product, then the layer-norm statistics of the row from integer sums. One block per row. */
extern "C" __global__ void resnorm(float* x, const float* acc, const float* inv, const float* gacc,
        const float* ginv, int gate, float* mean, float* rstd, int d) {
    __shared__ i64 s1[256];
    __shared__ i64 s2[256];
    int row = blockIdx.x, tid = threadIdx.x;
    i64 a = 0, b = 0;
    for (int c = tid; c < d; c += 256) {
        i64 i = (i64)row * d + c;
        float y = MUL(acc[i], inv[c]);
        if (gate) y = MUL(psig(MUL(gacc[i], ginv[c])), y);
        float xv = ADD(x[i], y);
        x[i] = xv;
        float qf = fminf(fmaxf(rintf(MUL(xv, 4096.0f)), -67108864.0f), 67108864.0f);
        i64 q = (i64)qf;
        a += q;
        b += q * q;
    }
    s1[tid] = a;
    s2[tid] = b;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) { s1[tid] += s1[tid + s]; s2[tid] += s2[tid + s]; }
        __syncthreads();
    }
    if (tid == 0) {
        double t1 = (double)s1[0], t2 = (double)s2[0], dd = (double)d;
        double m1 = t1 / dd;
        double var = __dadd_rn(t2 / dd, -__dmul_rn(m1, m1)) / (4096.0 * 4096.0);
        if (var < 0.0) var = 0.0;
        mean[row] = (float)(t1 / (dd * 4096.0));
        rstd[row] = (float)(1.0 / sqrt(__dadd_rn(var, 1e-5)));
    }
}

/* ---- probability pipeline, striped cumulative order (class = token mod 256), no division ---- */

__device__ inline i64 freq_of(float acc, int mult, int top, const i64* lut, int lut_size) {
    int z = (int)(((i64)acc * (i64)mult + (1LL << 23)) >> 24);
    int dd = top - z;
    if (dd > lut_size) dd = lut_size;
    return lut[dd] + 1;
}

__device__ inline int row_max(const float* a, const int* mult, int v, int* smax) {
    int tid = threadIdx.x, m = -2147483647;
    for (int i = tid; i < v; i += 256) {
        int z = (int)(((i64)a[i] * (i64)mult[i] + (1LL << 23)) >> 24);
        if (z > m) m = z;
    }
    smax[tid] = m;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && smax[tid + s] > smax[tid]) smax[tid] = smax[tid + s];
        __syncthreads();
    }
    return smax[0];
}

extern "C" __global__ void encode(const float* acc, const int* mult, const i64* lut, const int* target,
        i64* out, int v, int lut_size) {
    __shared__ int smax[256];
    __shared__ i64 ssum[256];
    int row = blockIdx.x, tid = threadIdx.x;
    const float* a = acc + (i64)row * v;
    int top = row_max(a, mult, v, smax);
    int t = target[row], tc = t % 256;
    i64 sum = 0, part = 0;
    for (int i = tid; i < v; i += 256) {
        i64 e = freq_of(a[i], mult[i], top, lut, lut_size);
        sum += e;
        if (tid == tc && i < t) part += e;
    }
    ssum[tid] = sum;
    __syncthreads();
    if (tid == tc) {
        i64 low = part, total = 0;
        for (int c = 0; c < 256; c++) {
            total += ssum[c];
            if (c < tc) low += ssum[c];
        }
        out[(i64)row * 3] = low;
        out[(i64)row * 3 + 1] = freq_of(a[t], mult[t], top, lut, lut_size);
        out[(i64)row * 3 + 2] = total;
    }
}

extern "C" __global__ void decode(const float* acc, const int* mult, const i64* lut, const i64* value,
        int* token, int v, int lut_size) {
    __shared__ int smax[256];
    __shared__ i64 ssum[256];
    int row = blockIdx.x, tid = threadIdx.x;
    const float* a = acc + (i64)row * v;
    int top = row_max(a, mult, v, smax);
    i64 sum = 0;
    for (int i = tid; i < v; i += 256) sum += freq_of(a[i], mult[i], top, lut, lut_size);
    ssum[tid] = sum;
    __syncthreads();
    if (tid == 0) {
        i64 val = value[row], cum = 0;
        int c = 0;
        while (c < 255 && cum + ssum[c] <= val) { cum += ssum[c]; c++; }
        int tok = c;
        for (int i = c; i < v; i += 256) {
            i64 e = freq_of(a[i], mult[i], top, lut, lut_size);
            tok = i;
            if (cum + e > val) break;
            cum += e;
        }
        token[row] = tok;
    }
}
"""


def pexp_t(x):
    """The polynomial exp of the kernels as PyTorch operations (same as `PortableEngine.exp`)."""
    xc = torch.clamp(x, min=-87.0)
    n = torch.floor(xc * 1.4426950408889634 + 0.5)
    r = (xc - n * 0.693359375) - n * -2.12194440e-4
    p = r * (1.0 / 720.0) + (1.0 / 120.0)
    for c in (1.0 / 24.0, 1.0 / 6.0, 0.5, 1.0, 1.0):
        p = p * r + c
    return torch.where(x < -87.0, torch.zeros_like(x), p * ((n.to(torch.int32) + 127) << 23).view(torch.float32))


def psig_t(x):
    e = pexp_t(-x.abs())
    s = 1.0 / (1.0 + e)
    return torch.where(x >= 0, s, e * s)


def quant_t(x, scale, amax):
    return torch.clamp(torch.round(x * scale), -amax, amax)


def layer_data(n, device):
    """Random buffers with the shapes and magnitudes of one RWKV-4 layer."""
    g = torch.Generator().manual_seed(n)
    r = lambda *s, k=1.0: (torch.randn(*s, generator=g) * k).to(device)
    u = lambda *s: torch.rand(*s, generator=g).to(device)
    acc = lambda *s: torch.round(torch.randn(*s, generator=g) * 3e5).to(device)     # integer-valued fp32
    inv = lambda m: (u(m) + 0.5) * 3e-6
    return dict(
        x=r(n, D, k=3.0), xa=r(n, D), xf=r(n, D), aa=r(n, D), bb=u(n, D) + 0.5, pp=r(n, D, k=2.0),
        lw=u(D) + 0.5, lb=r(D, k=0.1), mk=u(D), mv=u(D), mr=u(D), tf=r(D), td=-torch.exp(r(D)),
        ka=acc(n, D), va=acc(n, D), ra=acc(n, D), oa=acc(n, D), fka=acc(n, 4 * D), fva=acc(n, D), fra=acc(n, D),
        ik=inv(D), iv=inv(D), ir=inv(D), io=inv(D), ifk=inv(4 * D), ifv=inv(D), ifr=inv(D),
        mean=torch.zeros(n, device=device), rstd=torch.ones(n, device=device),
        qk=torch.zeros(n, D, device=device, dtype=torch.float16),
        qv=torch.zeros(n, D, device=device, dtype=torch.float16),
        qr=torch.zeros(n, D, device=device, dtype=torch.float16),
        qo=torch.zeros(n, D, device=device, dtype=torch.float16),
        q4=torch.zeros(n, 4 * D, device=device, dtype=torch.float16))


def layer_reference(b, amax=2047.0, scale=400.0):
    """One layer's work between the products as PyTorch operations, in the order the kernels run."""
    o = {k: v.clone() for k, v in b.items()}

    def resnorm(acc, inv, gacc=None, ginv=None):
        y = acc * inv
        if gacc is not None:
            y = psig_t(gacc * ginv) * y
        o["x"] = o["x"] + y
        q = torch.clamp(torch.round(o["x"] * 4096.0), -67108864.0, 67108864.0).long()
        s1, s2 = q.sum(dim=-1).double(), (q * q).sum(dim=-1).double()
        var = (s2 / D - (s1 / D) * (s1 / D)) / (4096.0 * 4096.0)
        o["mean"] = (s1 / (D * 4096.0)).float()
        o["rstd"] = (1.0 / torch.sqrt(torch.clamp(var, min=0.0) + 1e-5)).float()

    def normed():
        return ((o["x"] - o["mean"].unsqueeze(1)) * o["rstd"].unsqueeze(1)) * o["lw"] + o["lb"]

    xx = normed()                                                        # mix3
    mix = lambda prev, m: xx * m + prev * (1.0 - m)
    o["qk"], o["qv"], o["qr"] = (quant_t(mix(o["xa"], o[m]), scale, amax).half() for m in ("mk", "mv", "mr"))
    o["xa"] = xx
    k, v, r = o["ka"] * o["ik"], o["va"] * o["iv"], psig_t(o["ra"] * o["ir"])          # wkv
    ww = o["tf"] + k
    qq = torch.maximum(o["pp"], ww)
    e1, e2 = pexp_t(o["pp"] - qq), pexp_t(ww - qq)
    out = (e1 * o["aa"] + e2 * v) / (e1 * o["bb"] + e2)
    ww = o["pp"] + o["td"]
    qq = torch.maximum(ww, k)
    e1, e2 = pexp_t(ww - qq), pexp_t(k - qq)
    o["aa"], o["bb"], o["pp"] = e1 * o["aa"] + e2 * v, e1 * o["bb"] + e2, qq
    o["qo"] = quant_t(r * out, scale, amax).half()
    resnorm(o["oa"], o["io"])                                            # residual + ln2 statistics
    xx = normed()                                                        # mix2
    o["qk"], o["qr"] = (quant_t(mix(o["xf"], o[m]), scale, amax).half() for m in ("mk", "mr"))
    o["xf"] = xx
    kk = torch.clamp(o["fka"] * o["ifk"], min=0.0)                       # relu2q
    o["q4"] = quant_t(kk * kk, scale, amax).half()
    resnorm(o["fva"], o["ifv"], o["fra"], o["ifr"])                      # gated residual + next statistics
    return o


def layer_kernels(mod, b, n, amax=2047.0, scale=400.0):
    """The same work as six fused kernels, in place on `b`."""
    import cupy as cp
    import numpy as np
    c = {k: cp.asarray(v) for k, v in b.items()}
    f, i = np.float32, np.int32
    grid, grid4 = (-(-n * D // 256),), (-(-n * 4 * D // 256),)
    fn = {name: mod.get_function(name) for name in ("mix3", "mix2", "wkv", "relu2q", "resnorm")}

    def run():
        fn["mix3"](grid, (256,), (c["x"], c["mean"], c["rstd"], c["lw"], c["lb"], c["xa"], c["mk"], c["mv"],
                                  c["mr"], c["qk"], c["qv"], c["qr"], f(scale), f(scale), f(scale), f(amax),
                                  i(n), i(D)))
        fn["wkv"](grid, (256,), (c["ka"], c["va"], c["ra"], c["ik"], c["iv"], c["ir"], c["tf"], c["td"], c["aa"],
                                 c["bb"], c["pp"], c["qo"], f(scale), f(amax), i(n), i(D)))
        fn["resnorm"]((n,), (256,), (c["x"], c["oa"], c["io"], c["oa"], c["io"], i(0), c["mean"], c["rstd"], i(D)))
        fn["mix2"](grid, (256,), (c["x"], c["mean"], c["rstd"], c["lw"], c["lb"], c["xf"], c["mk"], c["mr"],
                                  c["qk"], c["qr"], f(scale), f(scale), f(amax), i(n), i(D)))
        fn["relu2q"](grid4, (256,), (c["fka"], c["ifk"], c["q4"], f(scale), f(amax), i(n), i(4 * D)))
        fn["resnorm"]((n,), (256,), (c["x"], c["fva"], c["ifv"], c["fra"], c["ifr"], i(1), c["mean"], c["rstd"],
                                     i(D)))

    return run


def fused_layer(mod, device, parts):
    section("3. Work between the products of one layer, as six fused kernels")
    b = layer_data(256, device)
    want = layer_reference(b)
    layer_kernels(mod, b, 256)()
    sync(device)
    worst = {k: int((b[k] != want[k]).sum()) for k in ("x", "xa", "xf", "aa", "bb", "pp", "mean", "rstd", "qk",
                                                       "qr", "qv", "qo", "q4")}
    log(f"  kernels against the PyTorch operations (256 rows), elements that differ: {worst}")
    log(f"  bit for bit identical: {not any(worst.values())}")
    for n in SIZES:
        b = layer_data(n, device)
        run = layer_kernels(mod, b, n)
        t = timed(run, device)
        t_ref = timed(lambda: layer_reference(b), device, reps=2, warm=1)
        parts[(n, "layer kernels")] = t * 1e3
        PARTS.append(dict(rows=n, part="six fused kernels of one layer", ms=f"{t * 1e3:.3f}",
                          ms_per_row=f"{t * 1e3 / n:.6f}"))
        PARTS.append(dict(rows=n, part="same work as PyTorch operations", ms=f"{t_ref * 1e3:.3f}",
                          ms_per_row=f"{t_ref * 1e3 / n:.6f}"))
        log(f"  N={n:<5d} six fused kernels {t * 1e3:8.3f} ms per layer ({t * 1e3 / n * LAYERS:.5f} ms per row and "
            f"step); as PyTorch operations {t_ref * 1e3:8.3f} ms ({t_ref / t:.1f}x)")
        del b, run
        torch.cuda.empty_cache()
        flush()


# ---------------------------------------------------------------- 3. probability pipeline

def lut_table(device):
    steps = torch.arange(LUT_SIZE + 1, dtype=torch.float64)
    table = torch.round(torch.exp(-steps / LUT_STEP) * float(1 << 30)).long()
    table[-1] = 0
    return table.to(device)


def head_data(n, device):
    g = torch.Generator().manual_seed(n + 5)
    acc = torch.round(torch.randn(n, V, generator=g) * (1 << 18)).to(device)          # integer-valued fp32
    mult = torch.randint(40_000, 60_000, (V,), generator=g, dtype=torch.int32).to(device)
    target = torch.randint(0, V, (n,), generator=g, dtype=torch.int32).to(device)
    target[:3] = torch.tensor([0, V - 1, STRIPE - 1], dtype=torch.int32)
    return acc, mult, target


def requant_t(acc, mult):
    return (acc.long() * mult.long() + (1 << (REQ_SHIFT - 1))) >> REQ_SHIFT


def encode_reference(acc, mult, target, lut):
    """(low, freq, total) in the striped order, as PyTorch operations."""
    z = requant_t(acc, mult)
    e = lut[(z.amax(dim=-1, keepdim=True) - z).clamp_(max=LUT_SIZE)] + 1
    idx = torch.arange(V, device=acc.device)
    t = target.long().unsqueeze(1)
    cls, tcls = idx % STRIPE, t % STRIPE
    before = (cls.unsqueeze(0) < tcls) | ((cls.unsqueeze(0) == tcls) & (idx.unsqueeze(0) < t))
    return torch.stack([(e * before).sum(dim=-1), e.gather(1, t).squeeze(1), e.sum(dim=-1)], dim=1)


def old_pipeline(acc, mult, target, lut):
    """Gate 1 pipeline for comparison: normalized to 2^28 with a division and a full cumulative sum."""
    z = requant_t(acc, mult)
    e = lut[(z.amax(dim=-1, keepdim=True) - z).clamp_(max=LUT_SIZE)]
    freq = (e * ((1 << 28) - V)) // e.sum(dim=-1, keepdim=True) + 1
    return torch.cumsum(freq, dim=-1).gather(1, target.long().unsqueeze(1))


def pipeline(mod, device, parts):
    section("4. Probability pipeline without division (striped order)")
    lut = lut_table(device)
    acc, mult, target = head_data(64, device)
    want = encode_reference(acc, mult, target, lut)
    log(f"  reference: frequencies from {int(want[:, 1].min())} to {int(want[:, 1].max())}, totals up to "
        f"2^{float(torch.log2(want[:, 2].max().double())):.1f}")
    if mod is None:
        return
    import cupy as cp
    import numpy as np
    enc, dec = mod.get_function("encode"), mod.get_function("decode")

    def kernels(n, acc, mult, target, out, token, value):
        a, m, l = cp.asarray(acc), cp.asarray(mult), cp.asarray(lut)
        args = (np.int32(V), np.int32(LUT_SIZE))
        return (lambda: enc((n,), (256,), (a, m, l, cp.asarray(target), cp.asarray(out)) + args),
                lambda: dec((n,), (256,), (a, m, l, cp.asarray(value), cp.asarray(token)) + args))

    out = torch.zeros(64, 3, device=device, dtype=torch.int64)
    token = torch.zeros(64, device=device, dtype=torch.int32)
    value = torch.zeros(64, device=device, dtype=torch.int64)
    run_enc, run_dec = kernels(64, acc, mult, target, out, token, value)
    run_enc()
    sync(device)
    log(f"  encode kernel == PyTorch reference (low, freq, total): {bool((out == want).all())}")
    found = True
    for pick in (out[:, 0], out[:, 0] + out[:, 1] // 2, out[:, 0] + out[:, 1] - 1):
        value.copy_(pick)
        run_dec()
        sync(device)
        found = found and bool((token == target).all())
    log(f"  decode kernel finds the coded token at the first, middle and last value of its interval: {found}")
    for n in SIZES:
        acc, mult, target = head_data(n, device)
        out = torch.zeros(n, 3, device=device, dtype=torch.int64)
        token = torch.zeros(n, device=device, dtype=torch.int32)
        value = torch.zeros(n, device=device, dtype=torch.int64)
        run_enc, run_dec = kernels(n, acc, mult, target, out, token, value)
        te, td = timed(run_enc, device), timed(run_dec, device)
        rows = min(n, 512)
        t_old = timed(lambda: old_pipeline(acc[:rows], mult, target[:rows], lut), device, reps=2, warm=1) * n / rows
        parts[(n, "pipeline")] = max(te, td) * 1e3
        for part, t in (("encode kernel", te), ("decode kernel", td), ("gate 1 pipeline, PyTorch (scaled)", t_old)):
            PARTS.append(dict(rows=n, part=part, ms=f"{t * 1e3:.3f}", ms_per_row=f"{t * 1e3 / n:.6f}"))
        log(f"  N={n:<5d} encode {te * 1e3:8.3f} ms  decode {td * 1e3:8.3f} ms  ({max(te, td) * 1e3 / n:.5f} ms per "
            f"row); gate 1 pipeline as PyTorch operations {t_old * 1e3:9.1f} ms ({t_old / max(te, td):.0f}x)")
        del acc, out
        torch.cuda.empty_cache()
        flush()


# ---------------------------------------------------------------- summary

def summary(step_ms, parts):
    section("6. Sum of the parts timed in bursts (DERIVED from the isolated measurements)")
    log(f"  threshold for text at ${USD_PER_HOUR}/h: {THRESHOLD_TOK_S:,d} tok/s = "
        f"{1e3 / THRESHOLD_TOK_S:.5f} ms per row and step")
    for (n, name), prod in sorted(step_ms.items()):
        variants = [(name, prod)]
        if name == "int8 -> int32":
            variants.append((name + ", two digits (12-bit activations)", 2 * prod))
        for label, p in variants:
            kern, pipe = parts.get((n, "layer kernels")), parts.get((n, "pipeline"))
            if kern is None or pipe is None:
                total, note = p, " (products only: kernels not measured)"
            else:
                total, note = p + LAYERS * kern + pipe, ""
            tok_s = n / (total / 1e3)
            usd = USD_PER_HOUR / (tok_s * BYTES_PER_TOKEN * 3600 / 1e9)
            SUMMARY.append(dict(rows=n, products=label, products_ms=f"{p:.2f}",
                                layer_kernels_ms="" if kern is None else f"{LAYERS * kern:.2f}",
                                pipeline_ms="" if pipe is None else f"{pipe:.2f}", tok_s=f"{tok_s:.0f}",
                                usd_per_gb=f"{usd:.3f}", meets_threshold=tok_s >= THRESHOLD_TOK_S))
            log(f"  N={n:<5d} {label:48s} products {p:8.2f} ms"
                + ("" if kern is None else f" + kernels {LAYERS * kern:7.2f} + pipeline {pipe:6.2f}")
                + f" -> {tok_s:8.0f} tok/s  ${usd:.3f}/GB{note}")
    flush()


def gpu_state():
    for fields in ("temperature.gpu,power.draw,utilization.gpu,clocks.gr,clocks_throttle_reasons.active",
                   "temperature.gpu,power.draw,utilization.gpu"):
        r = subprocess.run(f"nvidia-smi --query-gpu={fields} --format=csv,noheader", shell=True,
                           capture_output=True, text=True)
        if r.returncode == 0 and r.stdout.strip():
            return r.stdout.strip().splitlines()[0]
    return "nvidia-smi query failed"


def spin(fn, device, seconds):
    """Run `fn` back to back for `seconds`; per-call times (first three, last third) in ms."""
    times, t_end = [], time.time() + seconds
    while time.time() < t_end or len(times) < 6:
        sync(device)
        t0 = time.time()
        fn()
        sync(device)
        times.append((time.time() - t0) * 1e3)
    tail = times[len(times) * 2 // 3:]
    return sum(times[:3]) / 3, sum(tail) / len(tail), len(times)


def sustained(blas, mod, device):
    section("5. Synthetic step run back to back (sustained load)")
    import cupy as cp
    import numpy as np
    n, block = SIZES[-1], 2048
    log(f"  N = {n}; head and pipeline in blocks of {block} rows; GPU before: {gpu_state()}")
    lut = lut_table(device)
    acc, mult, target = head_data(block, device)
    out3 = torch.zeros(block, 3, device=device, dtype=torch.int64)
    enc = mod.get_function("encode")
    enc_args = (cp.asarray(acc), cp.asarray(mult), cp.asarray(lut), cp.asarray(target), cp.asarray(out3),
                np.int32(V), np.int32(LUT_SIZE))
    pipeline_blocks = lambda: [enc((block,), (256,), enc_args) for _ in range(n // block)]
    layer = layer_kernels(mod, layer_data(n, device), n)
    kernels = lambda: [layer() for _ in range(LAYERS)]
    # (name, operand dtype, output dtype, compute type, largest |activation|, rows per stream)
    candidates = [("fp16 -> fp32, one chunk", torch.float16, torch.float32, COMPUTE_32F, 2047, 1),
                  ("int8 -> int32, two digits", torch.int8, torch.int32, COMPUTE_32I, 127, 2)]
    for name, dt, out_dt, compute, amax, mult_rows in candidates:
        def run(name=name, dt=dt, out_dt=out_dt, compute=compute, amax=amax, mult_rows=mult_rows):
            rows, hrows = n * mult_rows, block * mult_rows
            x, w = operands(rows, D, D, dt, amax, device)
            x4, wv = operands(rows, 4 * D, D, dt, amax, device)
            _, wk = operands(4, D, 4 * D, dt, amax, device)
            xh, wh = operands(hrows, D, V, dt, amax, device)
            o = torch.empty(rows, D, device=device, dtype=out_dt)
            o4 = torch.empty(rows, 4 * D, device=device, dtype=out_dt)
            oh = torch.empty(hrows, wh.shape[0], device=device, dtype=out_dt)

            def layer_products():
                for _ in range(LAYERS):
                    for _ in range(5):
                        blas.gemm(x, w, o, compute)
                    blas.gemm(x, wk, o4, compute)
                    blas.gemm(x4, wv, o, compute)

            head = lambda: [blas.gemm(xh, wh, oh, compute) for _ in range(n // block)]

            def step():
                layer_products()
                kernels()
                head()
                pipeline_blocks()

            first, steady, count = spin(step, device, 2.0 if SMOKE else 20.0)
            tok_s = n / (steady / 1e3)
            usd = USD_PER_HOUR / (tok_s * BYTES_PER_TOKEN * 3600 / 1e9)
            log(f"  {name:26s} {count:4d} steps: first three {first:8.2f} ms, last third {steady:8.2f} ms -> "
                f"{tok_s:8.0f} tok/s  ${usd:.3f}/GB   GPU after: {gpu_state()}")
            parts = {}
            for part, fn in (("layer products", layer_products), ("layer kernels", kernels), ("head", head),
                             ("pipeline", pipeline_blocks)):
                parts[part] = spin(fn, device, 0.5 if SMOKE else 4.0)[1]
            log("    parts alone, sustained 4 s each: " + ", ".join(f"{k} {v:.2f} ms" for k, v in parts.items())
                + f" (sum {sum(parts.values()):.2f} ms)")
            SUMMARY.append(dict(rows=n, products=name + ", synthetic step sustained 20 s",
                                products_ms=f"{parts['layer products'] + parts['head']:.2f}",
                                layer_kernels_ms=f"{parts['layer kernels']:.2f}",
                                pipeline_ms=f"{parts['pipeline']:.2f}", tok_s=f"{tok_s:.0f}",
                                usd_per_gb=f"{usd:.3f}", meets_threshold=tok_s >= THRESHOLD_TOK_S))

        guarded(f"sustained {name}", run)
        torch.cuda.empty_cache()
        flush()


def cuda_module():
    try:
        import cupy as cp
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "cupy-cuda12x"], check=False)
        import cupy as cp
    log(f"  cupy {cp.__version__}")
    mod = cp.RawModule(code=CUDA_SRC)
    mod.get_function("encode")                                           # compile now
    return mod


def main():
    os.makedirs(WORK_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    section("1. Setup")
    log(f"  torch {torch.__version__}, device {device}"
        + (f", {torch.cuda.get_device_name(0)}, CUDA {torch.version.cuda}" if device.type == "cuda" else ""))
    blas = mod = None
    if device.type == "cuda":
        blas = guarded("cuBLAS", Cublas)
        mod = guarded("CUDA kernels", cuda_module)
        if blas is not None:
            exactness(blas, device)
    flush()
    step_ms, parts = products(blas, device), {}
    if mod is not None:
        guarded("fused layer", lambda: fused_layer(mod, device, parts))
    else:
        b = layer_data(4, device)
        layer_reference(b)
        log("  layer reference ran on this device (no CUDA kernels here)")
    guarded("pipeline", lambda: pipeline(mod, device, parts))
    if blas is not None and mod is not None:
        guarded("sustained", lambda: sustained(blas, mod, device))
    summary(step_ms, parts)
    log(f"\nDONE in {(time.time() - T_START) / 60:.1f} min")


if __name__ == "__main__":
    try:
        main()
    finally:
        flush()
