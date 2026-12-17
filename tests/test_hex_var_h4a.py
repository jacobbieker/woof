"""Hex var H4a: :class:`~woof.hex.var.bmatrix.RdaB`'s ``normalise`` (the default) and ``synoptic`` (opt-in).

Option checks run anywhere; the covariance checks need WOOF-RDA's fast engine and a GPU backend
(CUDA, or Metal through woof's CuPy facade) and run on a synthetic 2,562-cell sphere mesh written
as an MPAS init file.
"""
from __future__ import annotations

import numpy as np
import pytest
from conftest import requires_gpu

from woof.hex.var import bmatrix as bm
from woof.hex.var import varchange as vc

NLEV = 12


@pytest.mark.parametrize("kwargs, match", [
    ({"normalise": False, "synoptic": {"weight": 0.5}}, "needs normalise"),
    ({"normalise": {"samples": 1}}, "samples"),
    ({"normalise": {"sample": 8}}, "unknown keys"),
    ({"normalise": "yes"}, "normalise is"),
    ({"normalise": True, "synoptic": {"weight": 1.5}}, "weight"),
    ({"normalise": True, "synoptic": {"weight": {"air_temperature": -0.1}}}, "weight"),
    ({"normalise": True, "synoptic": {"dx_km": 0}}, "dx_km"),
    ({"normalise": True, "synoptic": {"topology": "flat"}}, "topology"),
])
def test_rdab_option_refusals(tmp_path, kwargs, match):
    with pytest.raises(bm.BRefusal, match=match):
        bm.RdaB(tmp_path / "missing.nc", **kwargs)


def test_rdab_normalises_by_default():
    """The user's decision of 2026-12-17: normalised by default, false turns it off."""
    import inspect

    assert inspect.signature(bm.RdaB).parameters["normalise"].default is True
    assert bm._rda_normalise_options(None) == {"samples": 256, "seed": 0}
    assert bm._rda_normalise_options(True) == {"samples": 256, "seed": 0}
    assert bm._rda_normalise_options(False) is None


@requires_gpu
def test_default_rdab_has_unit_diagonal(init_nc):
    B = _build(init_nc, stddev={vc.T: 2.0})
    assert B.normalise == {"samples": 256, "seed": 0}
    t, _ = _diracs(B, [0, 100, 500, 1000], NLEV // 2)
    assert np.all(np.abs(t / 4.0 - 1.0) < 0.4), t


@pytest.fixture(scope="module")
def init_nc(tmp_path_factory):
    netCDF4 = pytest.importorskip("netCDF4")
    from woof.hex.graded_mesh import graded_sphere_mesh

    mesh = graded_sphere_mesh(level=4, dtype=np.float64)
    a, d = mesh.arrays, mesh.dimensions
    path = tmp_path_factory.mktemp("h4a") / "init.nc"
    with netCDF4.Dataset(path, "w") as ds:
        for name in ("nCells", "nEdges", "maxEdges"):
            ds.createDimension(name, d[name])
        ds.createDimension("TWO", 2)
        ds.createDimension("nVertLevelsP1", NLEV + 1)
        ds.createDimension("nVertLevels", NLEV)
        ds.on_a_sphere = "YES"
        for name, dims, val in (
            ("cellsOnCell", ("nCells", "maxEdges"), a["cellsOnCell"] + 1),
            ("edgesOnCell", ("nCells", "maxEdges"), a["edgesOnCell"] + 1),
            ("nEdgesOnCell", ("nCells",), a["nEdgesOnCell"]),
            ("cellsOnEdge", ("nEdges", "TWO"), a["cellsOnEdge"] + 1),
            ("dvEdge", ("nEdges",), a["dvEdge"]),
            ("angleEdge", ("nEdges",), np.zeros(d["nEdges"])),
            ("areaCell", ("nCells",), a["areaCell"]),
            ("latCell", ("nCells",), a["latCell"]),
            ("lonCell", ("nCells",), a["lonCell"]),
            ("zgrid", ("nCells", "nVertLevelsP1"),
             np.broadcast_to(np.linspace(0.0, 20000.0, NLEV + 1), (d["nCells"], NLEV + 1))),
        ):
            v = np.asarray(val)
            ds.createVariable(name, "i4" if v.dtype.kind in "iu" else "f8", dims)[:] = v
    return path


def _build(init_nc, **kwargs):
    try:
        return bm.RdaB(init_nc, scales=((0.5, 2, 1), (0.5, 6, 2)), **kwargs)
    except bm.BRefusal as exc:
        if "fast engine" not in str(exc):
            raise
        pytest.skip(str(exc))


def _random(B, rng):
    nc, nz = B.geom.nCells, B.geom.nVert
    return {n: rng.standard_normal(nc if n == vc.PS else (nc, nz)) for n in B.variables}


def _dot(a, b):
    return sum(float(np.vdot(a[n], b[n])) for n in a)


def _diracs(B, cells, level):
    """B e_i at (cell, level) of air_temperature and of surface pressure, read back at e_i."""
    nc, nz = B.geom.nCells, B.geom.nVert
    t, ps = [], []
    for c in cells:
        dx = {n: np.zeros(nc if n == vc.PS else (nc, nz)) for n in B.variables}
        dx[vc.T][c, level] = 1.0
        dx[vc.PS][c] = 1.0
        y = B.multiply(dx)
        t.append(y[vc.T][c, level])
        ps.append(y[vc.PS][c])
    return np.array(t), np.array(ps)


@requires_gpu
@pytest.mark.parametrize("synoptic", [None, {"weight": 0.4, "topology": "spherical"},
                                      {"weight": {vc.T: 0.3, vc.PS: 0.7}, "topology": "regional", "dx_km": 400.0}])
def test_normalised_rdab_is_a_symmetric_unit_diagonal_correlation(init_nc, synoptic):
    sigma = {vc.T: 0.7, vc.PS: 100.0}
    B = _build(init_nc, stddev=sigma, normalise={"samples": 1024, "seed": 3}, synoptic=synoptic)
    rng = np.random.default_rng(0)
    x, y = _random(B, rng), _random(B, rng)
    lhs, rhs = _dot(x, B.multiply(y)), _dot(B.multiply(x), y)
    assert abs(lhs - rhs) <= 1e-4 * max(abs(lhs), abs(rhs))
    assert _dot(x, B.multiply(x)) > 0.0
    # diag(B) = sigma^2 at sampled points, to the estimate's sampling error (about
    # sqrt(2 / 1024) = 4% a point on the variance; the mean over 40 points is tighter)
    cells = rng.choice(B.geom.nCells, 40, replace=False)
    t, ps = _diracs(B, cells, NLEV // 2)
    for got, s in ((t, sigma[vc.T]), (ps, sigma[vc.PS])):
        r = got / s**2
        assert abs(r.mean() - 1.0) < 0.05, r.mean()
        assert np.all(np.abs(r - 1.0) < 0.3), r


@requires_gpu
def test_unnormalised_rdab_is_h3s(init_nc):
    """With normalise: false, multiply is S S as H3 built it (and far from unit diagonal)."""
    B = _build(init_nc, normalise=False)
    rng = np.random.default_rng(1)
    x = _random(B, rng)
    y = B.multiply(x)
    import cupy as cp

    for n in B.variables:
        b = B.b_sfc if x[n].ndim == 1 else B.b
        f = x[n][:, None] if x[n].ndim == 1 else x[n]
        ref = cp.asnumpy(b.apply_sqrt(b.apply_sqrt(cp.asarray(f, dtype=cp.float32))))
        np.testing.assert_allclose(y[n], ref.reshape(y[n].shape), rtol=1e-6, atol=1e-6 * np.abs(ref).max())
    t, _ = _diracs(B, [0, 100], NLEV // 2)
    assert np.all(t < 0.5)


@requires_gpu
def test_normalised_variance_estimate_is_seeded(init_nc):
    a = _build(init_nc, normalise={"samples": 16, "seed": 7}).variance()[0]
    b = _build(init_nc, normalise={"samples": 16, "seed": 7}).variance()[0]
    np.testing.assert_allclose(a, b, rtol=1e-5)
