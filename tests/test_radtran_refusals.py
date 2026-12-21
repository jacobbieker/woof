"""woof.radtran refusals and host paths found by torch-hex (PLAN 13.6 H6, H8, H10, H11)."""

from __future__ import annotations

import datetime
import gc
import shutil
import warnings

import numpy as np
import pytest

from woof.radtran import solver


def _have_cxx():
    return any(shutil.which(c) for c in ("clang++", "g++", "c++"))


def _problem(nstr=16, L=3, g=0.95, ssa=0.9999):
    pm = np.array([g ** l for l in range(nstr + 1)])
    return dict(nstr=nstr, dtau=np.full((1, L), 2.0), ssa=np.full((1, L), ssa),
                pmom=np.broadcast_to(pm, (1, L, nstr + 1)).copy(), umu0=0.6, fbeam=1.0, albedo=0.1,
                outlev=[0, L], umu=[-0.8, -0.3, 0.3, 0.8], phi=[0.0, 90.0, 180.0])


@pytest.mark.parametrize("backend", ["host", "gpu"])
def test_tms_without_ptrue_is_refused(backend):
    # H6: the kernel read past a one-word buffer; refused before any launch
    with pytest.raises(ValueError, match="TMS needs ptrue"):
        solver.solve(flags=solver.TMS | solver.DELTAM, backend=backend, **_problem())
    with pytest.raises(ValueError, match="ptrue must hold"):
        solver.solve(flags=solver.TMS | solver.DELTAM, backend=backend, ptrue=np.ones((1, 3, 4, 2)),
                     **_problem())


@pytest.mark.skipif(not _have_cxx(), reason="needs a host C++ compiler")
def test_tms_outside_its_scope_needs_no_ptrue():
    # TMS applies only with delta-M and user angles
    p = _problem(g=0.5, ssa=0.9)
    f, r = solver.solve(flags=solver.TMS, backend="host", **p)
    assert np.isfinite(f).all() and np.isfinite(r).all()


@pytest.mark.skipif(not _have_cxx(), reason="needs a host C++ compiler")
def test_non_finite_radiances_are_refused():
    # H8: without delta-M the m >= 1 modes of a peaked phase function go NaN
    with pytest.raises(FloatingPointError, match="enable delta-M"):
        solver.solve(flags=0, backend="host", **_problem())
    f, r = solver.solve(flags=solver.DELTAM, backend="host", **_problem())
    assert np.isfinite(f).all() and np.isfinite(r).all()


def test_reader_lines_close_their_file(tmp_path):
    # H10: libRadtran readers iterated open() and left the file to the GC
    from woof.radtran import data
    p = tmp_path / "t.dat"
    p.write_text("# c\n1 2\n3 4\n")
    with warnings.catch_warnings():
        warnings.simplefilter("error", ResourceWarning)
        assert data.lines(p) == ["# c\n", "1 2\n", "3 4\n"]
        gc.collect()


@pytest.mark.skipif(not _have_cxx(), reason="needs a host C++ compiler")
def test_solar_cosine_host_path_matches_device():
    # H11: the cosine ran only through CuPy; the host build of the same unit gives the same words
    from woof.core.solar import solar_geometry_device
    from woof.core.swint import calendar_scalars
    from woof.hex.mpasphys.radtran_v842 import solar_cosine
    when = datetime.datetime(2026, 6, 21, 12, 30)
    lat = np.linspace(-89.5, 89.5, 41)
    lon = np.linspace(-180.0, 179.0, 41)
    julian, xtime, gmt = calendar_scalars(when, 0.0)
    ds, cz, hr = solar_geometry_device(julian, xtime, gmt, np.float32(lat), np.float32(lon), xp=np)
    assert isinstance(cz, np.ndarray) and cz.dtype == np.float32 and np.all(np.abs(cz) <= 1)
    mu0 = solar_cosine(when, lat, lon)
    assert mu0.dtype == np.float64
    try:
        import cupy as cp
    except ImportError:
        assert np.array_equal(mu0, cz.astype(np.float64))
        return
    dd, dz, dh = solar_geometry_device(julian, xtime, gmt, cp.asarray(np.float32(lat)),
                                       cp.asarray(np.float32(lon)))
    for host, dev in ((ds, dd), (cz, dz), (hr, dh)):
        assert np.array_equal(host.view(np.uint32), cp.asnumpy(dev).view(np.uint32))
    assert np.array_equal(mu0, cp.asnumpy(dz).astype(np.float64))
