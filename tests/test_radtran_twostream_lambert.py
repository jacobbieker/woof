"""Two-stream Lambert surface: libRadtran twostr's condition by default, A*F with twostream_lambert flux."""

from __future__ import annotations

import shutil

import numpy as np
import pytest

from woof.radtran import solver
from woof.radtran.options import Options

pytestmark = pytest.mark.skipif(not any(shutil.which(c) for c in ("clang++", "g++", "c++")),
                                reason="needs a host C++ compiler")


def _surface_ratio(flags, *, albedo=0.2, tau=1e-6, ssa=0.5, g=0.0, umu0=0.6):
    pmom = np.array([[[1.0, g, g * g]]])
    f, _ = solver.solve(nstr=2, flags=flags, dtau=np.full((1, 1), tau), ssa=np.full((1, 1), ssa), pmom=pmom,
                        umu0=umu0, fbeam=1.0, albedo=albedo, outlev=[1], backend="host")
    edir, edn, eup = f[0, 0, :3]
    return eup / (edir + edn), f[0, 0]


def test_default_is_libradtran_twostr():
    r, _ = _surface_ratio(solver.TWOSTREAM | solver.DELTAM)
    assert r == pytest.approx(2 * 0.2 / np.sqrt(3), rel=1e-12)


@pytest.mark.parametrize("albedo", [0.05, 0.2, 0.7, 1.0])
def test_flux_reflects_the_albedo(albedo):
    r, _ = _surface_ratio(solver.TWOSTREAM | solver.DELTAM | solver.LAMBERT_FLUX, albedo=albedo)
    assert r == pytest.approx(albedo, rel=1e-12)


@pytest.mark.parametrize("tau", [0.3, 5.0, 40.0])
@pytest.mark.parametrize("albedo", [0.0, 0.3, 1.0])
def test_flux_conserves_energy_in_a_conservative_column(tau, albedo):
    # ssa = 1 - dither: absorbed = mu0 F - eup(toa) - (1 - A)(edir + edn)(sfc) ~ 0 (RT_DITHER limit ~1e-6)
    pmom = np.array([[[1.0, 0.8, 0.64]]])
    f, _ = solver.solve(nstr=2, flags=solver.TWOSTREAM | solver.DELTAM | solver.LAMBERT_FLUX,
                        dtau=np.full((1, 1), tau), ssa=np.ones((1, 1)), pmom=pmom, umu0=0.6, fbeam=1.0,
                        albedo=albedo, outlev=[0, 1], backend="host")
    top, sfc = f[0, 0], f[0, 1]
    down = sfc[0] + sfc[1]
    assert sfc[2] == pytest.approx(albedo * down, rel=1e-10, abs=1e-12)
    residual = 0.6 - top[2] - (down - sfc[2])
    assert abs(residual) / 0.6 < 1e-6


def test_flux_is_a_twostr_only_woof_option():
    o = Options.from_uvspec("rte_solver twostr\ntwostream_lambert flux\nalbedo 0.2\n")
    assert o.twostream_lambert == "flux"
    with pytest.raises(ValueError, match="twostr only"):
        Options(rte_solver="disort", twostream_lambert="flux").validate()
    with pytest.raises(ValueError, match="twostream_lambert must be"):
        Options(rte_solver="twostr", twostream_lambert="x").validate()
    with pytest.raises(ValueError, match="woof only"):
        o.to_uvspec(data_path="/d")


def test_flux_flag_leaves_n_stream_alone():
    f0, _ = solver.solve(nstr=4, flags=solver.DELTAM, dtau=np.full((1, 1), 0.5), ssa=np.full((1, 1), 0.9),
                         pmom=np.array([[[1.0, 0.5, 0.25, 0.125, 0.0625]]]), umu0=0.6, fbeam=1.0, albedo=0.3,
                         outlev=[0, 1], backend="host")
    f1, _ = solver.solve(nstr=4, flags=solver.DELTAM | solver.LAMBERT_FLUX, dtau=np.full((1, 1), 0.5),
                         ssa=np.full((1, 1), 0.9), pmom=np.array([[[1.0, 0.5, 0.25, 0.125, 0.0625]]]), umu0=0.6,
                         fbeam=1.0, albedo=0.3, outlev=[0, 1], backend="host")
    assert np.array_equal(f0.view(np.uint64), f1.view(np.uint64))
