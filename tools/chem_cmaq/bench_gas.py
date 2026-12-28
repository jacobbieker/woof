"""Speed and accuracy of CMAQ's gas solver in double and in mixed precision, on the active backend.

    WOOF_BACKEND=mlx python tools/chem_cmaq/bench_gas.py [--copies N] [--forms double,mixed,single]

The oracle's points (tests/data/oracles/cmaq/ebi_cracmm2), repeated N times.  ``mixed``: state, reaction rates,
production, loss and the convergence test in binary32; rate constants and the four coupled groups' algebra
(HRG1-HRG4: quadratic equations with cancellation) in binary64.  ``single``: those groups in binary32 as well.
Errors are against the Fortran, over species above 1e-9 ppm (ug m-3 for particles).
"""
import argparse
import json
from pathlib import Path
import re
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
FIXTURE = ROOT / "tests/data/oracles/cmaq/ebi_cracmm2"
NUMBER = r"(?<![\w.])(\d+\.\d*(?:[eE][+-]?\d+)?|\d+[eE][+-]?\d+)(?![\w.])"


def to_single(text):
    text = re.sub(NUMBER, r"\1f", text)
    text = re.sub(r"\bD(ADD|SUB|MUL|DIV)\(", r"F\1(", text)
    text = text.replace("f2cu_maxd(", "f2cu_maxf(").replace("__dsqrt_rn(", "__fsqrt_rn(").replace("copysign(", "copysignf(")
    return re.sub(r"\bdouble\b", "float", text).replace("fabs(", "fabsf(")


def source(form):
    from woof.cmaq import gas
    text = gas.kernel_source("cracmm2")
    if form == "double":
        return text
    text = text.replace("#define CMAQ_WS double *ws", """#define FADD(a, b) __fadd_rn((a), (b))
#define FSUB(a, b) __fsub_rn((a), (b))
#define FMUL(a, b) __fmul_rn((a), (b))
#define FDIV(a, b) __fdiv_rn((a), (b))
#define CMAQ_WS float *ws""")
    for name in ("hrrates", "hrprodloss", *(f"hrg{i}" for i in (1, 2, 3, 4) if form == "single")):
        start = text.index("__device__ void cmaq_%s(" % name, text.index("cmaq_calc_rconst(CMAQ_WS, double blktemp, double blkpres, double blkh2o, const double *rjblk, const double *blkhet, bool lsunlight, double seawater, int numcells) {"))
        end = text.index("\n}\n", start)
        text = text[:start] + to_single(text[start:end]) + text[end:]
    if form == "mixed":  # the groups' results go back to the binary32 state explicitly
        text = re.sub(r"^(\s*YCP\(\d+\) = )(.*); //", r"\1(float)(\2); //", text, flags=re.M)
    text = re.sub(r"^(\s*RKI\(\w+\) = )(.*); //", r"\1(float)(\2); //", text, flags=re.M)
    if form == "single":
        text = re.sub(r"(void cmaq_hrg\d\(CMAQ_WS, )double dtc", r"\1float dtc", text)
    head, tail = text.split("// CMAQ's Euler backward iterative gas solver")
    solve, driver = tail.split("// HRDRIVER's loop body")
    solve = solve.replace("#define CMAQ_ZERO 1.0e-40", "#define CMAQ_ZERO 1.0e-30")
    solve = to_single(solve).replace("CMAQ_RTOL[s]", "(float)CMAQ_RTOL[s]")
    driver = driver.replace("double *state", "float *state").replace("double *ws", "float *ws")
    driver = driver.replace("YC(s) = (double)(", "YC(s) = (").replace("PROD(s) = 0.0", "PROD(s) = 0.0f")
    driver = driver.replace("LOSS(s) = 0.0", "LOSS(s) = 0.0f").replace("RXRAT(r) = 0.0", "RXRAT(r) = 0.0f")
    driver = driver.replace("n_steps, tmstep, keep", "n_steps, (float)tmstep, keep")
    driver = driver.replace("f2cu_maxd(YC(s), 1.0e-30)", "f2cu_maxd((double)YC(s), 1.0e-30)")
    return head + "// CMAQ's" + solve + "// HRDRIVER's loop body" + driver


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--copies", type=int, default=64)
    ap.add_argument("--forms", default="double,mixed,single")
    ap.add_argument("--batch", type=int, default=4096)
    args = ap.parse_args()
    from woof import backend  # before cupy: the facade must be installed first
    import cupy as cp
    from woof.cmaq import gas
    mech = gas.mechanism("cracmm2")
    ns, nj, nh = len(mech.species), len(mech.photolysis), len(mech.surface)
    one = np.fromfile(FIXTURE / "input.f4", "<f4").reshape(-1, 7 + nj + nh + ns)
    want = np.fromfile(FIXTURE / "gas.f4", "<f4").reshape(ns, -1)
    table = np.tile(one, (args.copies, 1))
    n = len(table)
    met, rj, het, conc = np.split(table, np.cumsum([7, nj, nh]), axis=1)
    up = lambda a: cp.asarray(np.ascontiguousarray(a, np.float32))
    t, p, qv, rho = (up(met[:, i].reshape(1, n)) for i in range(4))
    fixed = dict(temperature=t, pressure=p, qv=qv, density=rho, water=up(met[:, 4] + met[:, 5]), ice=up(met[:, 6]),
                 photolysis=up(rj.T.reshape(-1, 1, n)), surface=up(het.T.reshape(-1, 1, n)), seconds=450, batch=args.batch)
    for form in args.forms.split(","):
        text = source(form)
        t0 = time.time()
        kernel = cp.RawModule(code=text, options=("--std=c++17", "--fmad=false")).get_function("cmaq_gas")
        gas._kernel = lambda folder, k=kernel: k
        seconds = []
        for _ in range(3):
            rows = [up(conc[:, s].reshape(1, n)) for s in range(ns)]
            t1 = time.time()
            iterations = cp.asnumpy(gas.step(mech, rows, **fixed))
            cp.asnumpy(rows[0])
            seconds.append(time.time() - t1)
        got = np.stack([cp.asnumpy(r)[0, :len(one)] for r in rows]).astype(np.float64)
        ref = want.astype(np.float64)
        big = ref > 1.0e-9
        rel = np.abs(got - ref)[big] / ref[big]
        worst = np.argwhere(big)[rel.argmax()]
        print(json.dumps({
            "form": form, "backend": backend.active(), "points": n, "with_compile_s": round(time.time() - t0, 1),
            "best_s": round(min(seconds), 4), "us_per_point": round(1e6 * min(seconds) / n, 2),
            "iterations_mean": round(float(iterations.mean()), 1), "iterations_max": int(iterations.max()),
            "words_equal": bool((got.astype(np.float32) == want).all()),
            "rel_error_max": float(rel.max()), "rel_error_p99": float(np.quantile(rel, 0.99)),
            "rel_error_median": float(np.median(rel)), "worst": [mech.species[worst[0]], int(worst[1])]}), flush=True)


if __name__ == "__main__":
    main()
