"""wrf_smag_flux_s_multi / wrf_smag_hd_s_multi (kernels/smag2d.cu): several
scalar rows per launch, word for word the per-row wrf_smag_flux_s and
wrf_smag_hd_s launches (dycore.launch_wrf_smag2d_hd, stagger "").

The face metrics (density and K averages, slope, face rdz, map factor) and
the cell metrics (map, slope averages, rdzw) are formed once per thread and
every row then evaluates the per-row statements; the words must match over
a theta row (full_theta, 1-D and 3-D base theta), moist and dry density,
periodic and bounded axes, 3-D base geopotential, and both address widths.
"""

from __future__ import annotations

import numpy as np
import pytest

import _numerics_child
from conftest import requires_gpu

NROWS = 5


def _grid(rng, nz, ny, nx, *, phb3d, moist, boundary):
    import cupy as cp

    f = lambda lo, hi, *shape: cp.asarray(rng.uniform(lo, hi, shape).astype(np.float32))
    z = (np.cumsum(np.full(nz + 1, 300.0, np.float32)) - 300.0) * np.float32(9.81)
    phb = (np.broadcast_to(z[:, None, None], (nz + 1, ny, nx))
           + rng.normal(0, 200.0, (nz + 1, ny, nx))).astype(np.float32) if phb3d else z
    eta = np.linspace(1.0, 0.0, nz + 1, dtype=np.float32)
    dnw = np.diff(eta).astype(np.float32)
    dn = np.concatenate([[dnw[0]], 0.5 * (dnw[1:] + dnw[:-1])]).astype(np.float32)
    # WRF-like stretched-level weights: 0.5 weights make every vertical
    # interpolation product exact and hide a contraction (the #475 lesson).
    fnm = (0.5 - 0.04 * np.sin(np.arange(nz) + 0.3)).astype(np.float32)
    fnm[0] = 0.0
    fnp = np.where(np.arange(nz) == 0, 0.0, 1.0 - fnm).astype(np.float32)
    args = dict(
        u=f(-10, 10, nz, ny, nx + 1), v=f(-10, 10, nz, ny + 1, nx),
        w=f(-1, 1, nz + 1, ny, nx), php=f(-50, 50, nz + 1, ny, nx),
        phb=cp.asarray(phb), alt=f(0.8, 1.2, nz, ny, nx), qv=f(0, 0.02, nz, ny, nx),
        msft=f(0.95, 1.05, ny, nx), msfu=f(0.95, 1.05, ny, nx + 1),
        msfv=f(0.95, 1.05, ny + 1, nx), fnm=cp.asarray(fnm), fnp=cp.asarray(fnp),
        dn=cp.asarray(dn), dnw=cp.asarray(dnw))
    scalars = (np.float32(1 / 3000.0), np.float32(1 / 3000.0), np.float32(3000.0),
               np.float32(3000.0), np.float32(1.5), np.float32(-0.5), np.float32(0.0),
               np.int32(moist))
    common = [args[k] for k in ("u", "v", "w", "php", "phb", "alt", "qv", "msft",
                                 "msfu", "msfv", "fnm", "fnp", "dn", "dnw")] + list(scalars)
    tail = [np.int32(nz), np.int32(ny), np.int32(nx), np.int32(phb3d),
            np.int32(boundary), np.int32(boundary)]
    return common, tail


def _kernels(nz, ny, nx, index32):
    from woof.core.kernels import get_kernel, get_kernel_int_defines
    names = ("wrf_smag_flux_s", "wrf_smag_hd_s", "wrf_smag_flux_s_multi", "wrf_smag_hd_s_multi")
    if index32:
        return [get_kernel_int_defines("smag2d", n, (("GPUWM_SMAG_INDEX32", 1),)) for n in names]
    return [get_kernel("smag2d", n) for n in names]


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("phb3d,moist,boundary,thb3d,index32", [
    (0, 1, 1, 0, True), (1, 1, 0, 1, True), (1, 0, 1, 0, False), (0, 1, 1, 1, False),
])
def test_multi_row_launches_match_the_per_row_words(phb3d, moist, boundary, thb3d, index32):
    import cupy as cp

    nz, ny, nx = 11, 13, 17
    tpb = 64
    rng = np.random.default_rng(29 + phb3d + 2 * moist + 4 * boundary)
    common, tail = _grid(rng, nz, ny, nx, phb3d=phb3d, moist=moist, boundary=boundary)
    u = lambda lo, hi, *shape: cp.asarray(rng.uniform(lo, hi, shape).astype(np.float32))
    kh = u(0, 500.0, nz, ny, nx)
    thb = (u(280, 320, nz, ny, nx) if thb3d
           else cp.asarray(np.linspace(290.0, 320.0, nz, dtype=np.float32)))
    fields = [u(-5, 5, nz, ny, nx) for _ in range(NROWS)]
    fields[0] = u(-3, 3, nz, ny, nx)             # the theta row (thp)
    full = [1, 0, 0, 0, 0]
    tend0 = [u(-1e-3, 1e-3, nz, ny, nx) for _ in range(NROWS)]
    flux_s, hd_s, flux_multi, hd_multi = _kernels(nz, ny, nx, index32)
    flux_grid = ((nx + 1 + tpb - 1) // tpb, ny + 1, nz)
    grid = ((nx + tpb - 1) // tpb, ny, nz)

    # per row
    ref_fx, ref_fy, ref_tend = [], [], []
    for r in range(NROWS):
        fx = cp.full((nz, ny, nx + 1), np.nan, cp.float32); fy = cp.full((nz, ny + 1, nx), np.nan, cp.float32)
        flux_s(flux_grid, (tpb, 1, 1), tuple(common + [fields[r], kh, thb, np.int32(full[r]),
                                                       np.int32(thb3d), fx, fy] + tail))
        tend = tend0[r].copy()
        hd_s(grid, (tpb, 1, 1), tuple(common + [fx, fy, tend] + tail))
        ref_fx.append(cp.asnumpy(fx).view(np.uint32)); ref_fy.append(cp.asnumpy(fy).view(np.uint32))
        ref_tend.append(cp.asnumpy(tend).view(np.uint32))

    # multi: two chunks (3 + 2 rows), by-value tables, launched with the
    # production block (dycore.SMAG_MULTI_BLOCK, 2-D: ny and ny + 1 leave
    # partial j blocks) against the per-row (tpb, 1, 1) words
    from woof.core.dycore import SMAG_MULTI_BLOCK
    bx, by, _ = SMAG_MULTI_BLOCK
    multi_flux_grid = ((nx + 1 + bx - 1) // bx, (ny + 1 + by - 1) // by, nz)
    multi_grid = ((nx + bx - 1) // bx, (ny + by - 1) // by, nz)
    got_fx, got_fy, got_tend = [None] * NROWS, [None] * NROWS, [None] * NROWS
    for start in (0, 3):
        rows = list(range(start, min(start + 3, NROWS)))
        # Poisoned faces: the multi launch must write every face it reads.
        pairs = [(cp.full((nz, ny, nx + 1), np.nan, cp.float32),
                  cp.full((nz, ny + 1, nx), np.nan, cp.float32)) for _ in rows]
        tends = [tend0[r].copy() for r in rows]
        table = np.zeros((8, 4), dtype=np.uint64)
        for k, r in enumerate(rows):
            table[k] = (fields[r].data.ptr, pairs[k][0].data.ptr, pairs[k][1].data.ptr, full[r])
        blob = table.reshape(-1).view(np.dtype(('V', table.nbytes)))
        flux_multi(multi_flux_grid, SMAG_MULTI_BLOCK, tuple(common + [kh, thb, np.int32(thb3d), blob,
                                                           np.int32(len(rows))] + tail))
        table = np.zeros((8, 4), dtype=np.uint64)
        for k, r in enumerate(rows):
            table[k] = (pairs[k][0].data.ptr, pairs[k][1].data.ptr, tends[k].data.ptr, 0)
        blob = table.reshape(-1).view(np.dtype(('V', table.nbytes)))
        hd_multi(multi_grid, SMAG_MULTI_BLOCK, tuple(common + [blob, np.int32(len(rows))] + tail))
        for k, r in enumerate(rows):
            got_fx[r] = cp.asnumpy(pairs[k][0]).view(np.uint32)
            got_fy[r] = cp.asnumpy(pairs[k][1]).view(np.uint32)
            got_tend[r] = cp.asnumpy(tends[k]).view(np.uint32)
    for r in range(NROWS):
        assert np.array_equal(ref_fx[r], got_fx[r]), ("fx", r)
        assert np.array_equal(ref_fy[r], got_fy[r]), ("fy", r)
        assert np.array_equal(ref_tend[r], got_tend[r]), ("tend", r)
        assert not np.array_equal(ref_tend[r], cp.asnumpy(tend0[r]).view(np.uint32)), r
        assert np.all(np.isfinite(ref_tend[r].view(np.float32))), r


def test_row_eligibility_and_chunking():
    """Host arrays, a second K or a shared tendency buffer take the per-row
    path; the chunk size is bounded by the kernel's table."""
    import woof.core.dycore as dy

    assert dy.SMAG_MULTI_ROWS <= 8
    a = np.zeros((2, 3, 4), np.float32)
    rows = [(a, a, a, False), (a, a, a.copy(), False)]
    assert dy._smag_multi_rows(rows, 2, 3, 4) is False      # host arrays
    assert dy._smag_multi_rows([], 2, 3, 4) is False


def test_dispatch_batches_the_mass_point_rows_around_the_w_row(monkeypatch):
    """The step's scalar specs carry the w row (stagger "z") among the
    mass-point rows: the mass-point rows must still take the multi launch,
    w its own, and every row its open-strip zeroing."""
    from types import SimpleNamespace

    import woof.core.dycore as dy

    calls = []
    monkeypatch.setattr(dy, "_smag_multi_rows", lambda rows, nz, ny, nx: bool(rows))
    monkeypatch.setattr(dy, "launch_wrf_smag2d_hd_multi",
                        lambda state, cfg, rows, *, time_t: calls.append(("multi", [r[3] for r in rows])))
    monkeypatch.setattr(dy, "launch_wrf_smag2d_hd",
                        lambda state, cfg, f, xk, buf, *, stagger, time_t, full_theta=False:
                        calls.append(("row", stagger, full_theta)))
    zeroed = []
    monkeypatch.setattr(dy, "_zero_open_strips_rows", lambda bufs, cfg, width: zeroed.extend(bufs))
    monkeypatch.setattr(dy, "chem_mix2_exempt_slots", lambda state, cfg: set())
    bufs = {}
    state = SimpleNamespace(thp=np.zeros((2, 3, 4), np.float32),
                            scratch=lambda shape, slot: bufs.setdefault(slot, np.zeros(shape, np.float32)))
    mass = np.zeros((2, 3, 4), np.float32); w = np.zeros((3, 3, 4), np.float32)
    specs = [(mass, None, mass, None, None, "smag_ru", "x"), (mass, None, mass, None, None, "smag_rv", "y"),
             (w, None, mass, None, None, "smag_rw", "z"), (mass, None, mass, None, None, "smag_rth", ""),
             (mass, None, mass, None, None, "smag_rqv", ""), (mass, None, mass, None, None, "smag_rqc", "")]
    dy._launch_wrf_smag_scalar_rows(state, SimpleNamespace(), specs, time_t=True)
    assert calls == [("multi", [True, False, False]), ("row", "z", False)]
    assert len(zeroed) == 4


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize(*_numerics_child.MODES)
def test_multi_row_words_hold_under_each_numerics(numerics, exact):
    """The battery runs strict; production runs fast (contraction allowed).
    Each mode in its own child process."""
    _numerics_child.run(__file__, ["test_multi_row_launches_match_the_per_row_words",
                         "test_every_row_count_gives_the_same_words"],
                        numerics, exact)


@pytest.mark.parametrize("rows", [1, 2, 3, 4])
def test_the_price_holds_the_face_pairs_the_row_count_takes(rows):
    """Preflight and the launch read one row count (woof.core.smag_rows)."""
    from woof.config import RunConfig
    from woof.core import preflight, smag_rows

    cfg = RunConfig(nx=16, ny=16, nz=30, dx=3000.0, dy=3000.0, dt=15.0,
                    ztop=15000.0, run_seconds=60.0, moist=True, mp_physics=8,
                    diff_opt=2, km_opt=4)
    with smag_rows.smag_rung_pricing(rows):
        priced = sorted(s for s in preflight.scratch_slot_registry(cfg)
                        if s.startswith(("smag_fx_", "smag_fy_")))
    assert priced == sorted(f"smag_{a}_{n}" for a in ("fx", "fy")
                            for n in range(1, rows))


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("phb3d,moist,boundary,thb3d", [(0, 1, 1, 0), (1, 0, 0, 1)])
def test_every_row_count_gives_the_same_words(monkeypatch, phb3d, moist,
                                              boundary, thb3d):
    """A forecast that does not fit at four rows per launch runs at fewer:
    launch_wrf_smag2d_hd_multi writes the same tendencies at every count and
    takes no face pair beyond it."""
    from types import SimpleNamespace

    import cupy as cp

    import woof.core.dycore as dy
    from woof.core import smag_rows

    nz, ny, nx = 11, 13, 17
    rng = np.random.default_rng(71 + phb3d + 2 * moist + 4 * boundary)
    common, _tail = _grid(rng, nz, ny, nx, phb3d=phb3d, moist=moist,
                          boundary=boundary)
    u = lambda lo, hi, *shape: cp.asarray(rng.uniform(lo, hi, shape).astype(np.float32))
    kh = u(0, 500.0, nz, ny, nx)
    thb = (u(280, 320, nz, ny, nx) if thb3d
           else cp.asarray(np.linspace(290.0, 320.0, nz, dtype=np.float32)))
    fields = [u(-5, 5, nz, ny, nx) for _ in range(NROWS)]
    tend0 = [u(-1e-3, 1e-3, nz, ny, nx) for _ in range(NROWS)]
    monkeypatch.setattr(dy, "_wrf_smag_grid_args",
                        lambda state, cfg, *, time_t: list(common))
    monkeypatch.setattr(dy, "smag_boundary_flags",
                        lambda cfg: (np.int32(boundary), np.int32(boundary)))
    words = {}
    for count in range(1, dy.SMAG_MULTI_ROWS + 1):
        held = {}
        state = SimpleNamespace(
            thb=thb, phb=common[4],
            scratch=lambda shape, slot: held.setdefault(
                slot, cp.full(shape, np.nan, cp.float32)))
        tends = [t.copy() for t in tend0]
        rows = [(fields[r], kh, tends[r], r == 0) for r in range(NROWS)]
        monkeypatch.setattr(smag_rows, "_PINNED", (count, True))
        dy.launch_wrf_smag2d_hd_multi(state, None, rows, time_t=True)
        assert len(held) == 2 * count, sorted(held)
        words[count] = [cp.asnumpy(t).view(np.uint32) for t in tends]
    for count, got in words.items():
        for r in range(NROWS):
            assert np.array_equal(words[1][r], got[r]), (count, r)
            assert not np.array_equal(got[r], cp.asnumpy(tend0[r]).view(np.uint32))


def test_the_ladder_ends_without_stored_coefficients_unless_the_user_chose(
        monkeypatch):
    """Rows first, the u/v coefficients last; WOOF_SMAG_UV_FACES wins."""
    from woof.core import dycore, smag_rows

    monkeypatch.delenv("WOOF_SMAG_UV_FACES", raising=False)
    assert smag_rows.rungs() == [(4, True), (3, True), (2, True), (1, True),
                                 (1, False)]
    with smag_rows.smag_rung_pricing(1, False):
        assert not dycore._smag_uv_faces_enabled()
        monkeypatch.setenv("WOOF_SMAG_UV_FACES", "1")
        assert dycore._smag_uv_faces_enabled()
    assert smag_rows.rungs()[-1] == (1, True)
    monkeypatch.setenv("WOOF_SMAG_UV_FACES", "0")
    assert not dycore._smag_uv_faces_enabled()
