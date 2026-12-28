"""CMAQ's gas chemistry against its own Fortran (gfortran -O0), word for word.

Fixtures: tools/cmaq_oracle/ebi (build.sh, make_input.py, run_ebi.F90) on CMAQ's branch MPAS_CMAQ, commit
b5d2dcce2343: CHEM (hrdriver.F with hrsolver.F and the mechanism's routines) on every point, and each routine once
on the first eight.  Runs on whichever backend is active (CUDA, Metal or the host).
"""
from pathlib import Path

import numpy as np
import pytest

from woof.cmaq import gas

FIXTURE = Path(__file__).parent / "data" / "oracles" / "cmaq" / "ebi_cracmm2"
SECONDS = 450
PROBE = r"""
extern "C" __global__ void cmaq_probe(const double *in, double dtc, int points, double *state) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= points) return;
    double *ws = state + p;
    const int stride = points;
    // in: temperature, pressure (atm), vapour (ppm), sea, photolysis, surface, concentrations
    const double *x = in + (long long)p * (4 + CMAQ_NJ + CMAQ_NH + CMAQ_NS);
    double rj[CMAQ_NJ], het[CMAQ_NH];
    bool sun = false;
    for (int j = 0; j < CMAQ_NJ; ++j) { rj[j] = x[4 + j]; if (rj[j] > 0.0) sun = true; }
    for (int h = 0; h < CMAQ_NH; ++h) het[h] = x[4 + CMAQ_NJ + h];
    for (int s = 0; s < CMAQ_NS; ++s) {
        YC(s) = x[4 + CMAQ_NJ + CMAQ_NH + s];
        YC0(s) = YC(s);
        YCP(s) = PROD(s) = LOSS(s) = 0.0;
    }
    for (int r = 0; r < CMAQ_NR; ++r) RXRAT(r) = 0.0;
    cmaq_calc_rconst(CMAQ_WS_PASS, x[0], x[1], x[2], rj, het, sun, x[3], 1);
    cmaq_hrrates(CMAQ_WS_PASS);
    cmaq_hrg1(CMAQ_WS_PASS, dtc);
    cmaq_hrg2(CMAQ_WS_PASS, dtc);
    cmaq_hrg3(CMAQ_WS_PASS, dtc);
    cmaq_hrg4(CMAQ_WS_PASS, dtc);
    cmaq_hrprodloss(CMAQ_WS_PASS);
}
"""


@pytest.fixture(scope="module")
def case():
    mech = gas.mechanism("cracmm2")
    raw = np.fromfile(FIXTURE / "input.f4", "<f4")
    ns, nj, nh = len(mech.species), len(mech.photolysis), len(mech.surface)
    table = raw.reshape(-1, 7 + nj + nh + ns)
    return mech, table, np.split(table, np.cumsum([7, nj, nh]), axis=1)


def _step(case, **options):
    import cupy as cp
    mech, table, (met, rj, het, conc) = case
    n = len(table)
    up = lambda a: cp.asarray(np.ascontiguousarray(a, np.float32))
    rows = [up(conc[:, s].reshape(1, n)) for s in range(len(mech.species))]
    t, p, qv, rho = (up(met[:, i].reshape(1, n)) for i in range(4))
    iterations = gas.step(mech, rows, temperature=t, pressure=p, qv=qv, density=rho, water=up(met[:, 4] + met[:, 5]),
                          ice=up(met[:, 6]), photolysis=up(rj.T.reshape(-1, 1, n)), surface=up(het.T.reshape(-1, 1, n)),
                          seconds=SECONDS, **options)
    return np.stack([cp.asnumpy(r)[0] for r in rows]), cp.asnumpy(iterations)[0]


def test_every_routine_word_for_word(case):
    import cupy as cp
    mech, table, (met, rj, het, conc) = case
    want = np.fromfile(FIXTURE / "routines.f8", "<f8")
    ns, nr = len(mech.species), mech.reactions
    n = 8
    want = want.reshape(n, 2 * nr + 3 * ns)
    scalars = np.stack([met[:n, 0].astype(np.float64),
                        np.float64(np.float32(1) / gas.STDATMPA) * met[:n, 1].astype(np.float64),
                        np.maximum((np.float32(1e6) * gas.MWAIR / gas.MWWAT) * met[:n, 2], np.float32(0)).astype(np.float64),
                        np.maximum(0.0, ((met[:n, 4] + met[:n, 5]) - met[:n, 6]).astype(np.float64))], axis=1)
    x = np.concatenate([scalars, rj[:n], het[:n], np.maximum(conc[:n], np.float32(1e-30))], axis=1).astype(np.float64)
    module = cp.RawModule(code=gas.kernel_source("cracmm2") + PROBE, options=("--std=c++17", "--fmad=false"))
    state = cp.zeros(n * mech.state, cp.float64)
    module.get_function("cmaq_probe")((1,), (n,), (cp.asarray(x), np.float64(gas.solver_steps(SECONDS)[1]), np.int32(n), state))
    state = cp.asnumpy(state).reshape(mech.state, n).T
    got = dict(zip(("yc", "yc0", "ycp", "prod", "loss", "rki", "rxrat"),
                   np.split(state, np.cumsum([ns] * 5 + [nr]), axis=1)))
    for name, w in zip(("rki", "rxrat", "ycp", "prod", "loss"), np.split(want, np.cumsum([nr, nr, ns, ns]), axis=1)):
        bad = np.argwhere(got[name].view(np.uint64) != np.ascontiguousarray(w).view(np.uint64))
        assert not len(bad), f"{name}: {len(bad)} of {w.size} words differ, first (point, index) {bad[:5].tolist()}"


def test_whole_step_word_for_word(case):
    got, iterations = _step(case, keep_clock=False)
    want = np.fromfile(FIXTURE / "gas.f4", "<f4").reshape(got.shape)
    bad = np.argwhere(got.view(np.uint32) != want.view(np.uint32))
    assert not len(bad), f"{len(bad)} of {want.size} words differ, first (species, point) {bad[:5].tolist()}"
    assert iterations.min() > 0


def test_batches_do_not_change_the_answer(case):
    whole, _ = _step(case, keep_clock=False)
    split, _ = _step(case, keep_clock=False, batch=7)
    assert whole.tobytes() == split.tobytes()
