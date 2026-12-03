"""Fixtures for the WRF v4.8.1 MYNN and Noah EPS hook oracle (run_eps481.F90).

    python make_inputs.py OUT_DIR [--seed N]

Writes OUT_DIR/inputs481.bin in run_eps481.F90's layout.  Deterministic
(numpy default_rng seeded); every value is a float32 word.  The patterns
follow tools/wrfsolar_eps_wrf471_oracle/make_inputs.py: STOCHPERT.TBL's
standard deviations clipped at 3 sigma, plus a stress share far outside
that so 1 + pert*factor crosses zero, exact zeros and signed zeros.  State
covers every clamp: zero, signed-zero, subnormal and negative mixing
ratios, TKE against QKE_MIN = 1e-4, soil moisture at and across both ends
of [0, 1].  Post-scheme stand-ins (MYNN's qv, qc, theta, qke, qke_adv; the
LSM's smois, tslb) carry the Remove_ statements over values the scheme
moved.  Six cases of the eight factors (MYNN qv qc t qke, Noah qv t smois
tslb).
"""
import argparse
import pathlib

import numpy as np

F = np.float32
# STOCHPERT.TBL (WRF v4.8.1 run/, = v4.7.1): std per field, cutoff 3.
STD = {"qvapor": 0.05, "qcloud": 0.10, "th": 0.001, "tke": 0.05,
       "smois": 0.10, "tsoil": 0.001}
ORDER = ("qvapor", "qcloud", "th", "tke", "smois", "tsoil")


def pert(rng, shape, std):
    p = np.clip(rng.normal(0.0, std, shape), -3 * std, 3 * std)
    stress = rng.random(shape) < 0.08
    p[stress] = rng.uniform(-4.0, 4.0, stress.sum())
    p[rng.random(shape) < 0.01] = 0.0
    neg0 = rng.random(shape) < 0.005
    p = p.astype(F)
    p[neg0] = F(-0.0)
    return p


def mixing(rng, shape, scale, tiny):
    q = rng.lognormal(np.log(scale), 2.0, shape)
    r = rng.random(shape)
    q[r < 0.15] = 0.0
    q[(r >= 0.15) & (r < 0.2)] = rng.uniform(0.0, tiny * 10, ((r >= 0.15) & (r < 0.2)).sum())
    q[(r >= 0.2) & (r < 0.23)] = -rng.uniform(0.0, tiny * 10, ((r >= 0.2) & (r < 0.23)).sum())
    q = q.astype(F)
    q[(r >= 0.23) & (r < 0.24)] = F(-0.0)
    sub = (r >= 0.24) & (r < 0.25)
    q[sub] = (rng.integers(1, 1 << 23, sub.sum()).astype(np.uint32)).view(F)
    q[(r >= 0.25) & (r < 0.26)] = F(tiny)
    return q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--seed", type=int, default=20261129)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    ni, nk, ns = 128, 24, 4
    kme = nk + 1
    shape = (kme, ni)            # written transposed: Fortran (ni, kme)
    soil = (ns, ni)

    cases = [
        # mynn: qv qc t qke | noah: qv t smois tslb
        [1.0] * 8,
        [0.0] * 8,
        [1.0, 0.0, 1.0, 2.0, 0.0, 1.0, 1.0, 0.0],
        [6.0, 8.0, 50.0, 9.0, 4.0, 40.0, 7.5, 30.0],
        [-1.5, -0.5, -10.0, -3.0, -2.0, -20.0, -4.0, -15.0],
        [0.3, 1.7, 0.7, 2.2, 0.9, 0.45, 1.3, 0.66],
    ]
    fac = np.array(cases, F)
    perts = [pert(rng, shape, STD[name]) for name in ORDER]

    qv = mixing(rng, shape, 5e-3, 1e-12)
    moist = rng.random(shape) < 0.5
    qv[moist] = rng.uniform(1e-6, 0.025, moist.sum()).astype(F)
    qc = mixing(rng, shape, 1e-4, 1e-12)
    th = rng.uniform(250.0, 450.0, shape).astype(F)
    t = rng.uniform(190.0, 315.0, shape).astype(F)
    qke = mixing(rng, shape, 0.5, 1e-4)
    qke_adv = mixing(rng, shape, 0.5, 1e-4)

    def smois_like():
        x = rng.uniform(0.0, 0.6, soil).astype(F)
        r = rng.random(soil)
        for i, value in enumerate((0.0, -0.0, 1.0, 0.99999994, 1e-40, 0.98, -0.02, 1.05)):
            x[(r >= i * 0.03) & (r < (i + 1) * 0.03)] = F(value)
        return x
    smois = smois_like()
    tslb = rng.uniform(250.0, 320.0, soil).astype(F)
    tslb[rng.random(soil) < 0.02] = F(0.0)

    def post(x):
        y = (x * rng.uniform(0.0, 2.0, x.shape)).astype(F)
        r = rng.random(x.shape)
        y[r < 0.1] = F(0.0)
        y[(r >= 0.1) & (r < 0.13)] = F(-0.0)
        y[(r >= 0.13) & (r < 0.18)] = rng.permutation(x.ravel()).reshape(x.shape)[(r >= 0.13) & (r < 0.18)]
        return y
    pbl_post = [post(x) for x in (qv, qc, qke, qke_adv)]
    pbl_post.insert(2, (th * rng.uniform(0.99, 1.01, shape)).astype(F))   # qv qc th qke qke_adv
    lsm_post = [smois_like(), (tslb + rng.normal(0.0, 1.0, soil)).astype(F)]
    lsm_post[1][rng.random(soil) < 0.02] = F(0.0)

    for arr in [*perts, qv, qc, th, t, qke, qke_adv, *pbl_post]:
        arr[nk] = F(0.0)                           # mass arrays' unused top

    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "inputs481.bin", "wb") as f:
        np.array([ni, nk, ns, len(cases)], "<i4").tofile(f)
        fac.astype("<f4").tofile(f)              # (ncase, 8) == Fortran (8, ncase)
        for arr in [*perts, qv, qc, th, t, qke, qke_adv, *pbl_post]:
            np.ascontiguousarray(arr).astype("<f4").tofile(f)   # (kme, ni) == Fortran (ni, kme)
        for arr in (smois, tslb, *lsm_post):
            np.ascontiguousarray(arr).astype("<f4").tofile(f)   # (ns, ni) == Fortran (ni, ns)
    print("wrote", out / "inputs481.bin", ni, nk, ns, len(cases))


if __name__ == "__main__":
    main()
