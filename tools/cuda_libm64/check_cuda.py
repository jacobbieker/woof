"""Check cuda_libm64.cuh against CUDA itself, word for word, on the GPU this runs on (the transcription
holds on an RTX A6000, sm_86, whose reciprocal-seed table it carries).  For each function: random
operands over its whole range and the ranges woof.ad's units use, and every pair of special values.

pow with two NaN operands is not compared: CUDA returns one of the two NaNs, quieted, and which one depends
on how the calling kernel is compiled (the same A6000 gives the first operand's payload in one kernel and the
second's in another), so CUDA itself has no fixed word for it.  Every other NaN result is compared.

    python tools/cuda_libm64/check_cuda.py [MILLIONS_PER_RANGE]
    python tools/cuda_libm64/check_cuda.py --vectors OUT.npz [PER_RANGE]

``--vectors`` writes CUDA's own words for a sample of operands (every range, and the special values) to
OUT.npz: x, y and ``cuda`` (exp, log, pow(x, y), tanh, expm1, atan, log10 per row), for the Metal check
(tests/test_metal_cuda_libm.py reads tools/cuda_libm64/vectors_sm86.npz).
"""
import sys
from pathlib import Path

import cupy as cp
import numpy as np

HERE = Path(__file__).resolve().parent
OPTIONS = ("-std=c++17", "--fmad=false")
ONE = {"exp": "exp", "log": "log", "tanh": "tanh", "expm1": "expm1", "atan": "atan", "log10": "log10"}


def kernels():
    header = (HERE / "cuda_libm64.cuh").read_text(encoding="utf-8")
    body = [header]
    for name, fn in ONE.items():
        body.append(f"""extern "C" __global__ void c_{name}(const double* a, unsigned long long n, unsigned long long* bad,
                     double* first) {{
  for (unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x; i < n;
       i += (unsigned long long)gridDim.x * blockDim.x) {{
    double w = woof_cuda_{name}(a[i]), c = {fn}(a[i]);
    if (__double_as_longlong(w) != __double_as_longlong(c)) {{
      if (atomicAdd(bad, 1ULL) == 0ULL) {{ first[0] = a[i]; first[1] = w; first[2] = c; }}
    }}
  }}
}}""")
    body.append("""extern "C" __global__ void c_pow(const double* a, const double* b, unsigned long long n,
                     unsigned long long* bad, double* first) {
  for (unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x; i < n;
       i += (unsigned long long)gridDim.x * blockDim.x) {
    if (isnan(a[i]) && isnan(b[i])) continue;   // no fixed word: see the module docstring
    double w = woof_cuda_pow(a[i], b[i]), c = pow(a[i], b[i]);
    if (__double_as_longlong(w) != __double_as_longlong(c)) {
      if (atomicAdd(bad, 1ULL) == 0ULL) { first[0] = a[i]; first[1] = b[i]; first[2] = w; first[3] = c; }
    }
  }
}""")
    mod = cp.RawModule(code="\n".join(body), options=OPTIONS)
    return mod


SPECIAL = np.array([0.0, -0.0, np.inf, -np.inf, np.nan, 1.0, -1.0, 2.0, -2.0, 0.5, -0.5, 3.0, -3.0, 1e-310, -1e-310,
                    5e-324, -5e-324, 2.2250738585072014e-308, 1.7976931348623157e308, -1.7976931348623157e308,
                    709.782712893384, 709.8, -745.1, -745.2, 710.0, 1e-300, 1e300, 0.1, 1e-8, 1e-20, 22.0, 19.0,
                    0.6, 0.65, 0.66, 1.5, 1e16, 9007199254740993.0, 4503599627370496.5, -4503599627370497.0])


def ranges(rng, n):
    """Operand samples: the whole binary64 range (random words), and the working ranges."""
    yield "words", rng.integers(0, 1 << 64, n, dtype=np.uint64).view(np.float64)
    yield "log-uniform", np.exp(rng.uniform(-744, 709, n)) * rng.choice([-1.0, 1.0], n)
    yield "[-40, 40]", rng.uniform(-40, 40, n)
    yield "[-1, 1]", rng.uniform(-1, 1, n)
    yield "near 0", rng.uniform(-1e-3, 1e-3, n)
    yield "[0, 2e5]", rng.uniform(0, 2e5, n)
    yield "[-750, 720]", rng.uniform(-750, 720, n)


VECTORS = r"""extern "C" __global__ void k(const double* a, const double* b, double* o, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
  o[7*i] = exp(a[i]); o[7*i+1] = log(a[i]); o[7*i+2] = pow(a[i], b[i]); o[7*i+3] = tanh(a[i]);
  o[7*i+4] = expm1(a[i]); o[7*i+5] = atan(a[i]); o[7*i+6] = log10(a[i]); }"""


def vectors(out: str, per_range: int) -> int:
    rng = np.random.default_rng(20261214)
    x = np.concatenate([a for _, a in ranges(rng, per_range)] + [SPECIAL])
    half = x.size // 2
    y = np.concatenate([np.round(rng.uniform(-60, 60, half)), rng.uniform(-60, 60, x.size - half)])
    k = cp.RawKernel(VECTORS, "k", options=OPTIONS)
    o = cp.zeros(7 * x.size)
    k(((x.size + 127) // 128,), (128,), (cp.asarray(x), cp.asarray(y), o, np.int32(x.size)))
    dev = cp.cuda.runtime.getDeviceProperties(0)["name"].decode()
    np.savez_compressed(out, x=x, y=y, cuda=o.get().reshape(-1, 7), device=np.array(dev))
    print(dev, x.size, "operands ->", out)
    return 0


def main():
    if sys.argv[1:2] == ["--vectors"]:
        return vectors(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 256)
    millions = int(sys.argv[1]) if len(sys.argv) > 1 else 64
    n = millions * (1 << 20)
    mod = kernels()
    rng = np.random.default_rng(20261214)
    bad, first = cp.zeros(1, dtype=cp.uint64), cp.zeros(4)
    total = {}
    worst = 0
    for name in list(ONE) + ["pow"]:
        fn = mod.get_function("c_" + name)
        count = 0
        samples = list(ranges(rng, n)) + [("special", SPECIAL)]
        for label, a in samples:
            if name == "pow":
                if label == "special":
                    a, b = np.meshgrid(SPECIAL, SPECIAL)
                    a, b = a.ravel(), b.ravel()
                else:
                    b = np.concatenate([rng.uniform(-60, 60, a.size // 2),
                                        np.round(rng.uniform(-60, 60, a.size - a.size // 2))])
                    rng.shuffle(b)
                    if label == "words":
                        b = rng.integers(0, 1 << 64, a.size, dtype=np.uint64).view(np.float64)
                da, db = cp.asarray(a), cp.asarray(b)
                bad.fill(0)
                fn((4096,), (256,), (da, db, cp.uint64(a.size), bad, first))
            else:
                da = cp.asarray(a)
                bad.fill(0)
                fn((4096,), (256,), (da, cp.uint64(a.size), bad, first))
            cp.cuda.Stream.null.synchronize()
            k = int(bad.get()[0])
            count += a.size
            if k:
                worst += k
                print(f"{name} {label}: {k} of {a.size} differ; first {first.get().tolist()}", flush=True)
        total[name] = count
    dev = cp.cuda.runtime.getDeviceProperties(0)["name"].decode()
    print(dev, {k: v for k, v in total.items()}, "differing words:", worst)
    return 1 if worst else 0


if __name__ == "__main__":
    sys.exit(main())
