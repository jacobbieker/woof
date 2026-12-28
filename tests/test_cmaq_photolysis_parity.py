"""CMAQ's in-line photolysis against the unmodified Fortran (tools/cmaq_oracle/phot): sun, albedo, total ozone,
cross sections, rates with clouds, convective cloud and aerosol, light at the ground.  Word for word."""
from datetime import datetime
import hashlib
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("cupy")
FIXTURE = Path(__file__).parent / "data/oracles/cmaq/phot_cracmm2"
NZ, NWL, NJ = 20, 7, 32
CASES = {"june": (24, datetime(2016, 7, 1, 14), 450), "december": (12, datetime(2021, 12, 16, 3), 900)}
FIELDS = ("zmid", "ztop", "density", "temperature", "pressure", "qv", "qc", "qr", "qg", "qi", "qs", "cloud", "ozone", "no2")


def split(path, shapes):
    flat, out, at = np.fromfile(path, "<f4"), {}, 0
    for name, shape in shapes:
        n = int(np.prod(shape))
        out[name] = flat[at:at + n].reshape(shape)
        at += n
    assert at == len(flat)
    return out


@pytest.fixture(scope="module", params=sorted(CASES))
def case(request):
    n, start, seconds = CASES[request.param]
    for line in (FIXTURE / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split()
        assert hashlib.sha256((FIXTURE / name).read_bytes()).hexdigest() == digest
    given = split(FIXTURE / f"{request.param}.in.f4", [
        *((k, (n,)) for k in ("lat", "lon", "height", "seaice", "snow", "part")), ("landuse", (20, n)),
        *((k, (NZ, n)) for k in FIELDS), ("aerosol", (3, NWL, NZ, n)), ("subgrid", (5, NZ, n))])
    want = split(FIXTURE / f"{request.param}.out.f4", [
        ("coszen", (n,)), ("distance", (1,)), ("least", (1,)), ("albedo", (NWL, n)), ("ozone", (n,)), ("ground", (NWL, n)),
        ("rates", (NJ, NZ, n)), ("resolved", (NJ, NZ, n)), ("cs", (NJ, NWL, NZ)), ("qy", (NJ, NWL, NZ))])
    return start, seconds, given, want


def same(got, want, label):
    got = np.asarray(got)
    off = np.argwhere(got.view(np.int32) != want.view(np.int32))
    if len(off):
        i = tuple(off[0])
        rel = np.abs(got - want).max() / np.abs(want).max()
        pytest.fail(f"{label}: {len(off)} of {want.size} words differ, first {i}: {got[i]!r} {want[i]!r}, scaled max {rel:.2e}")


def run(case, corrected=False, **change):
    import cupy as cp
    from woof.cmaq import photolysis as ph
    start, seconds, given, _ = case
    up = {k: cp.asarray(np.ascontiguousarray(a)) for k, a in given.items()}
    middle = start.replace(minute=seconds // 120, second=seconds // 2 % 60)
    light = ph.sky(start=start, now=start, seconds=seconds, lat=up["lat"], lon=up["lon"], landuse=up["landuse"],
                   snow=up["snow"], seaice=up["seaice"], corrected=corrected)
    column = ph.total_ozone(ph.TotalOzone(FIXTURE / "ozone.dat"), middle, up["lat"], up["lon"])
    subgrid = dict(zip(ph.SUBGRID, (up["part"], *(cp.ascontiguousarray(a) for a in up["subgrid"]))))
    args = dict(now=start, height=up["height"], column_ozone=column, aerosol=up["aerosol"], subgrid=subgrid,
                corrected=corrected, **{k: up[k] for k in FIELDS if k not in ("pressure", "qv")})
    args.update(change)
    rates, ground = ph.rates("cracmm2", light, **args)
    return light, column, cp.asnumpy(rates), cp.asnumpy(ground)


def test_sun_albedo_and_ozone_are_the_sources_words(case):
    import cupy as cp
    from woof.cmaq import photolysis as ph
    start, _, _, want = case
    light, column, _, _ = run(case)
    same(cp.asnumpy(light["coszen"]), want["coszen"], "coszen")
    same(cp.asnumpy(light["albedo"]), want["albedo"], "albedo")
    same(cp.asnumpy(column), want["ozone"], "total ozone")
    same(np.array([ph.least_stratosphere(start)]), want["least"], "least stratosphere")


def test_cross_sections_and_yields_are_the_sources_words(case):
    import cupy as cp
    from woof.cmaq import build, photolysis as ph
    _, _, given, want = case
    probe = ph.kernel_source() + """
extern "C" __global__ void probe(const int *sizes, const int *adjust, const float *tables, const float *t, const float *dens, int nlay, float *cs, float *qy) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    CqTables T;
    T.nj = sizes[0]; T.nt = sizes[1]; T.nwl = sizes[2]; T.radical = sizes[5]; T.adjust = adjust;
    if (i >= T.nj * T.nwl * nlay) return;
    T.rtemp = tables; T.xs = T.rtemp + T.nj * T.nt; T.qy = T.xs + T.nj * T.nwl * T.nt; T.wl = T.qy + T.nj * T.nwl * T.nt;
    T.wn = T.wl + T.nwl; T.mgly0 = T.wl + 6 * T.nwl; T.mglyk = T.wl + 7 * T.nwl;
    cq_csqy(T, i / (T.nwl * nlay), i / nlay % T.nwl, t[i % nlay], dens[i % nlay] * """ + repr(float(ph.DENS_CONV)) + """f, cs + i, qy + i);
}"""
    kernel = build.module("photolysis_probe", probe).get_function("probe")
    sizes, adjust, floats, _ = ph.tables()
    cs, qy = cp.empty((NJ, NWL, NZ), np.float32), cp.empty((NJ, NWL, NZ), np.float32)
    column = lambda k: cp.asarray(np.ascontiguousarray(given[k][:, 0]))
    kernel((NJ * NWL * NZ // 64 + 1,), (64,), (cp.asarray(sizes), cp.asarray(adjust), cp.asarray(floats),
                                               column("temperature"), column("density"), np.int32(NZ), cs, qy))
    same(cp.asnumpy(cs), want["cs"], "cross sections")
    same(cp.asnumpy(qy), want["qy"], "yields")


def test_rates_and_ground_light_are_the_sources_words(case):
    _, _, _, want = case
    _, _, rates, ground = run(case, subgrid=None)
    same(rates, want["resolved"], "resolved-sky rates")
    _, _, rates, ground = run(case)
    same(rates, want["rates"], "rates")
    same(ground, want["ground"], "light at the ground")


def test_batches_do_not_change_the_rates(case):
    _, _, _, want = case
    same(run(case, batch=5)[2], want["rates"], "rates")


def test_the_corrected_cloud_tables_change_ice_cloud_only(case):
    """Correct mode reads the ice tables at the particle's own size; clear columns keep their rates."""
    import cupy as cp
    from woof.cmaq import photolysis as ph
    _, _, given, want = case
    clear = np.flatnonzero((given["cloud"] == 0.0).all(axis=0) & (given["part"] == 0.0))
    got = run(case, corrected=True)[2]
    lit = want["rates"][3].max(axis=0) > 0.0
    cloudy = np.setdiff1d(np.flatnonzero(lit), clear)
    assert len(cloudy) and (got[:, :, cloudy] != want["rates"][:, :, cloudy]).any()
    assert np.abs(got[3][:, lit] / want["rates"][3][:, lit] - 1.0).max() < 0.5


def test_fog_in_the_lowest_layer_dims_the_light(case):
    """``lowest_layer`` against the source's own solution of the same column on a 1 mm layer, which it leaves out."""
    import cupy as cp
    _, _, given, want = case
    up = lambda a: cp.asarray(np.ascontiguousarray(a, np.float32))  # noqa: E731
    fog = {k: given[k].copy() for k in ("cloud", "qc", "qr", "qg", "qi", "qs")}
    for k, value in (("cloud", 1.0), ("qc", 5e-4), ("qr", 0.0), ("qg", 0.0), ("qi", 0.0), ("qs", 0.0)):
        fog[k][0] = value
    now = dict(subgrid=None, **{k: up(a) for k, a in fog.items()})
    _, _, rates, ground = run(case, lowest_layer=True, **now)
    _, _, without, bright = run(case, lowest_layer=False, **now)
    below = {k: np.concatenate([a[:1], a]) for k, a in {**{k: given[k] for k in FIELDS if k not in ("pressure", "qv")}, **fog}.items()}
    below["cloud"][0] = 0.0
    below["ztop"][0], below["zmid"][0] = 1e-3, 5e-4
    aerosol = np.concatenate([given["aerosol"][:, :, :1], given["aerosol"]], axis=2)
    _, _, deeper, floor = run(case, lowest_layer=False, subgrid=None, aerosol=up(aerosol), **{k: up(a) for k, a in below.items()})
    lit = want["coszen"] > 0.1
    np.testing.assert_allclose(ground[:, lit], floor[:, lit], rtol=2e-3)
    np.testing.assert_allclose(rates[3][:, lit], deeper[3][1:][:, lit], rtol=2e-3)
    assert (ground[5, lit] < 0.95 * bright[5, lit]).all()
    assert (ground[:, want["coszen"] < 0.0] == 0.0).all()
