"""WRF's legacy radiation re-phases cold condensate for a scheme without ice.

Dudhia's SWRAD (module_ra_sw.F:181-202) and RRTMLWRAD
(module_ra_rrtm.F:1941-1968) read cloud below 273.15 K as ice and rain as
snow where the scheme has no F_QI and warm_rain is false (WSM3, Eta
Ferrier).  RRTMLWRAD then overwrites the ice column with QI3D, the zero
dummy moisture slot, so WRF's longwave sees no cold cloud: exact mode keeps
that, correct mode (FQ19, ``rrtm_lw_cold_cloud_ice``) keeps the ice.  woof
had radiated the cold cloud as liquid in both (docs/dev/WRFDA-4DVAR-PLAN.md
"4D.6.J0gap").
"""

from __future__ import annotations

import sys

import numpy as np
import pytest

from test_rrtm_lw_cloud_fraction_flags import (
    _SUPERCOOLED_LEVELS, _WARM_LEVEL, _atmosphere_and_state)
from woof.core import rrtm_lw
from woof.core.rrtmg_legacy import legacy_cold_rephase, rephase_cold_condensate

F = np.float32
WSM3 = 3


@pytest.mark.parametrize(("mp", "expected"), [
    (3, True), (95, True), (0, False), (1, False), (6, False), (8, False), (50, False)])
def test_which_schemes_rephase(mp, expected):
    assert legacy_cold_rephase(mp) is expected


@pytest.mark.parametrize("ice_from_cloud", [True, False])
@pytest.mark.parametrize("f_qs", [True, False])
def test_rephase_columns(monkeypatch, ice_from_cloud, f_qs):
    monkeypatch.setitem(sys.modules, "cupy", np)
    t = np.array([280.0, 273.15, 270.0], F)    # 273.15 is not below 273.15 (REAL)
    qc, qr = np.array([1, 2, 3], F), np.array([4, 5, 6], F)
    qi, qs = np.zeros(3, F), np.array([7, 8, 9], F)
    c, r, i, s = rephase_cold_condensate(t, qc, qr, qi, qs, f_qs=f_qs,
                                         ice_from_cloud=ice_from_cloud)
    np.testing.assert_array_equal(c, [1, 2, 0])
    np.testing.assert_array_equal(r, [4, 5, 0])
    np.testing.assert_array_equal(i, [0, 0, 3] if ice_from_cloud else [0, 0, 0])
    np.testing.assert_array_equal(s, [7, 8, 9] if f_qs else [7, 8, 6])
    np.testing.assert_array_equal(qc, [1, 2, 3])   # inputs untouched


@pytest.mark.parametrize("correct", [True, False])
def test_rrtm_adapter_rephases_wsm3_cold_cloud(monkeypatch, correct):
    """The adapter's solver inputs under WSM3: cold cloud leaves qc; it is
    ice in correct mode and nothing in exact mode (WRF's QI3D overwrite)."""
    monkeypatch.setitem(sys.modules, "cupy", np)
    atmosphere, fields, state, cfg = _atmosphere_and_state(mp_physics=1)
    cfg.mp_physics, cfg.ra_lw_physics = WSM3, 1
    cfg.rrtm_lw_cold_cloud_ice = correct
    captured = {}   # rrtmlwrad_columns takes bottom-up (ncol, nz) columns
    real = rrtm_lw.rrtmlwrad_columns

    def spy(**kwargs):
        captured.update({k: np.asarray(v).copy() for k, v in kwargs.items()
                         if k in ("qc", "qi", "t3d")})
        return real(**kwargs)

    monkeypatch.setattr(rrtm_lw, "rrtmlwrad_columns", spy)
    ny, nx = fields["tsk"].shape
    adapter = rrtm_lw.RRTMLongwaveRadiation(
        __import__("datetime").datetime(2011, 4, 27, 18),
        np.full((ny, nx), 39.0, F), np.full((ny, nx), -87.0, F),
        p_top=state.p_top, icloud=1)
    adapter.longwave(atmosphere=atmosphere, fields=fields, state=state, cfg=cfg)
    qc = captured["qc"].reshape(ny * nx, -1)
    qi = captured["qi"].reshape(ny * nx, -1)
    for level in _SUPERCOOLED_LEVELS:
        assert (qc[:, level] == 0).all()
        assert (qi[:, level] == (F(2.0e-4) if correct else 0)).all()
    assert (qc[:, _WARM_LEVEL] == F(3.0e-4)).all()
