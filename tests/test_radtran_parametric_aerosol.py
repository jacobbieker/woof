"""woof.radtran's opt-in parametric aerosol (Angstrom law + Henyey-Greenstein).

The torch twin gates against these words: parametric_optics, the optics
_layer_optics adds, and compute()'s irradiances.  None is the default path.
"""

from __future__ import annotations

import numpy as np
import pytest

from woof.radtran import driver
from woof.radtran.options import Options


def _bits(a):
    return np.ascontiguousarray(np.asarray(a, dtype=np.float64)).view(np.uint64)


def test_angstrom_law_and_broadcast():
    pa = driver.ParametricAerosol(tau550=0.2, angstrom=1.3, ssa=0.9, g=0.65).broadcast((2, 3))
    for lam in (340.0, 550.0, 1020.0):
        tau, w, g = driver.parametric_optics(pa, lam)
        assert tau.shape == (2, 3)
        np.testing.assert_allclose(tau, 0.2 * (lam / 550.0) ** -1.3, rtol=1e-15)
        assert np.all(w == 0.9) and np.all(g == 0.65)
    assert np.all(driver.parametric_optics(pa, 550.0)[0] == 0.2)


@pytest.mark.parametrize("field,value", [("tau550", -0.1), ("tau550", np.nan), ("ssa", 1.5), ("g", 1.0), ("g", -0.9999),
                                         ("angstrom", np.inf)])
def test_refusals_by_name(field, value):
    kw = dict(tau550=0.1, angstrom=1.0, ssa=0.9, g=0.6)
    kw[field] = value
    with pytest.raises(ValueError, match=f"parametric aerosol {field}"):
        driver.ParametricAerosol(**kw).broadcast((1, 2))


def _case():
    from woof.radtran import atmosphere, data
    try:
        data.data_dir()
    except data.LibradtranDataMissing as exc:
        pytest.skip(str(exc))
    from woof.radtran.reptran import open_reptran
    rep = open_reptran(str(data.reptran_file("coarse")))
    z = np.linspace(20.0, 0.0, 9)[None, :].repeat(3, axis=0)
    p = 1013.25 * np.exp(-z / 7.6)
    t = 288.0 - 6.5 * np.minimum(z, 11.0)
    col = atmosphere.model_columns(z, p, t, h2o_vmr=np.full(z.shape, 0.005), co2_vmr=4e-4)
    L = col.z.shape[1] - 1                     # model_columns splices in the atmosphere above
    pa = driver.ParametricAerosol(tau550=np.linspace(0.0, 0.08, 3 * L).reshape(3, L), angstrom=1.2,
                                  ssa=0.92, g=0.68)
    return rep, col, pa.broadcast((3, L))


def test_layer_optics_adds_the_parametric_words():
    rep, col, pa = _case()
    opts = Options(wavelength=(440.0, 440.0), umu=(0.7,), phi=(0.0,)).validate()
    iw = int(rep.band(rep.band_containing(440.0)).iwvl[0])
    ang = np.full((3, 1, 1), 0.3)
    plain = driver._layer_optics(opts, col, rep, iw, None, opts.streams, ang)
    with_a = driver._layer_optics(opts, col, rep, iw, None, opts.streams, ang, parametric=pa)
    tau, w, g = driver.parametric_optics(pa, float(rep.wvl[iw]))
    assert np.array_equal(_bits(with_a[0]), _bits(plain[0] + tau))
    kind, ts, pg = with_a[4][-1]
    assert kind == "hg" and len(with_a[4]) == len(plain[4]) + 1
    assert np.array_equal(_bits(ts), _bits(tau * w)) and np.array_equal(_bits(pg), _bits(g))
    np.testing.assert_allclose(with_a[1] * with_a[0], plain[1] * plain[0] + tau * w, rtol=1e-13)


def test_compute_zero_tau_is_no_aerosol_and_haze_dims_the_direct_beam():
    rep, col, pa = _case()
    opts = Options(wavelength=(550.0, 550.0), rte_solver="twostr", sza=30.0, albedo=0.1,
                   zout=("sur", "toa"))
    base = driver.compute(opts, col, backend="host")
    zero = driver.compute(opts, col, backend="host", parametric=driver.ParametricAerosol(tau550=0.0))
    hazy = driver.compute(opts, col, backend="host", parametric=pa)
    for name in driver.FLUX_NAMES:
        np.testing.assert_allclose(getattr(zero, name), getattr(base, name), rtol=1e-13, atol=1e-300)
    assert np.all(hazy.edir[0] <= base.edir[0])
    assert np.any(hazy.edir[2, 0] < base.edir[2, 0])


def test_compute_night_column_subsets_the_aerosol_with_the_day_columns():
    rep, col, pa = _case()
    opts = Options(wavelength=(550.0, 550.0), rte_solver="disort", albedo=0.1, umu=(-0.6, 0.6), phi=(0.0, 90.0),
                   zout=("sur", "toa"))
    every = driver.compute(opts, col, backend="host", parametric=pa, umu0=np.array([0.8, 0.7, 0.5]))
    night = driver.compute(opts, col, backend="host", parametric=pa, umu0=np.array([0.8, -0.1, 0.5]))
    for name in driver.FLUX_NAMES + ("uu",):
        words = getattr(night, name)
        assert np.array_equal(_bits(words[[0, 2]]), _bits(getattr(every, name)[[0, 2]])), name
        assert np.all(words[1] == 0.0), name
    assert np.any(night.uu[2] != 0.0)
