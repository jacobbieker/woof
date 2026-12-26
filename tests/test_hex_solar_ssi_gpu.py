"""solar_ssi_opt on hex's generic column seam (legacy RRTMG and RRTMG-K).

The seam runs WRF's own ``PhysicsDriver`` on the cell columns, so the day's
band factor (woof.spacewx.solar_spectrum) reaches the seam's shortwave the
way it reaches a WRF domain's.  At every radiation call the seam's result is
bit for bit the one a WRF-route adapter computes on the same atmosphere when
it carries the factor the same series gives at that time; the factor is not
all ones, and it changes the shortwave heating.
"""
from __future__ import annotations

from datetime import timedelta

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

import mpas_column_physics_cases as cases  # noqa: E402
from test_hex_rrtmgk_gpu import NCOL, START, _build, _cap, _run, _spy  # noqa: E402
from test_spacewx_solar_ssi import REF, _ssi_file  # noqa: E402
from woof.spacewx import solar_spectrum as ss  # noqa: E402

pytestmark = pytest.mark.gpu

#: The series' 200-263 nm band (RRTMG band 28) 30 % above the cycle mean on
#: every day, so the factor is the same at every call.
UV = 1.3


def _fresh(label, cfg):
    lat, lon = _cap(NCOL)
    args = (START, lat.reshape(1, -1), lon.reshape(1, -1))
    if label == "k":
        from woof.core.rrtmgk import RRTMGKRadiation
        return RRTMGKRadiation(*args, o3input=cfg.o3input, icloud=cfg.icloud,
                               column_chunk=None, p_top=cases.P_TOP)
    from woof.core.rrtmg_legacy import RRTMGLegacyRadiation
    return RRTMGLegacyRadiation(*args, p_top=cases.P_TOP, o3input=cfg.o3input)


def _physics(label):
    name = "radiation.wrf-rrtmg-k" if label == "k" else "radiation.rrtmg-legacy"
    return dict(cases.selections()[name])


@pytest.mark.parametrize("label", ["legacy", "k"])
def test_the_seam_takes_the_band_factor_bit_for_bit(monkeypatch, tmp_path, label):
    path = _ssi_file(tmp_path / "ssi.nc", first=(START - timedelta(days=1)).replace(hour=0),
                     uv=(UV, UV, UV))
    want = tuple(float(v) for v in ss.band_factor(np.where(np.arange(14) == 12, REF * UV, REF)))
    assert want[12] > 1.29 and max(abs(v - 1.0) for i, v in enumerate(want) if i != 12) < 0.01

    seam = _build(dict(_physics(label), solar_ssi_opt=1, solar_ssi_source=str(path)))
    driver, cfg = seam._driver, seam._cfg
    assert (cfg.solar_ssi_opt, cfg.solar_ssi_source) == (1, str(path))
    assert driver.solar_spectrum is not None
    target = driver.radiation_callable
    assert ss.SpectralVariability.shortwave_targets(target) == (target,)
    fresh = _fresh(label, cfg)
    assert type(fresh) is type(target)
    # The WRF route's driver with the same solar_ssi_opt: its own
    # SpectralVariability from the same configuration and series (every day
    # alike, so one factor for every call).
    route = ss.SpectralVariability.for_run(cfg, START, fresh)
    factor = tuple(float(v) for v in route.factor(0.0))
    np.testing.assert_allclose(factor, want, rtol=1e-6)     # the file holds float32 SSI

    def reference(**kwargs):
        assert target.sw_band_factor == factor
        route.apply(fresh, 0.0)
        assert fresh.sw_band_factor == factor
        return fresh(**kwargs)

    calls = _spy(monkeypatch, seam, also=reference)
    _run(seam, steps=2)
    assert calls, "the seam never radiated"
    for step, (got, ref) in enumerate(calls):
        assert set(got) == set(ref)
        for name in got:
            np.testing.assert_array_equal(got[name], ref[name], f"{label} call {step} {name}")

    base = _build(_physics(label))
    assert base._driver.solar_spectrum is None
    with monkeypatch.context() as patch:
        base_calls = _spy(patch, base)
        _run(base, steps=1)
    assert base_calls
    off, on = base_calls[0][0], calls[0][0]
    assert getattr(base._driver.radiation_callable, "sw_band_factor", None) is None
    np.testing.assert_array_equal(off["rthratenlw"], on["rthratenlw"])
    assert not np.array_equal(off["rthratensw"], on["rthratensw"])


def _build_at(physics, start, run_seconds):
    """The generic seam on cap cells, started at ``start`` for ``run_seconds``."""
    from test_hex_rrtmgk_gpu import DT, NZ, suite
    plan = suite.column_physics_plan(physics, n_levels=NZ, dt=DT, radiation_seconds=120.0,
                                     surface_pbl_seconds=DT)
    lat, lon = _cap(NCOL)
    return suite.run_mpas_column_physics(
        physics=physics, n_levels=NZ, n_columns=NCOL, dt=DT, radiation_seconds=120.0,
        surface_pbl_seconds=DT, start_time=start, latitude_deg=lat, longitude_deg=lon,
        terrain_height_m=np.zeros(NCOL, np.float32),
        z_interface_nominal_m=np.linspace(0.0, cases.ZTOP, NZ + 1),
        p_top_pa=cases.P_TOP, dx_m=3000.0, cell_area_m2=np.full(NCOL, 9.0e6),
        surface=cases.surface(plan, NCOL), statics=cases.statics(plan, NCOL),
        run_seconds=run_seconds)


def test_an_nrlssi2_run_across_new_year_reads_both_years(monkeypatch, tmp_path):
    """The seam's RunConfig carries the forecast's length, so ``nrlssi2`` fetches
    every year the run reads at construction: a run across Dec 31 no longer
    stops at the first radiation call of the new year, and a missing new year
    is refused before the first step."""
    from datetime import datetime
    start = datetime(START.year, 12, 31, 6)      # within half a day of Dec 31 noon only
    december = _ssi_file(tmp_path / "dec.nc", first=datetime(START.year, 12, 29))
    january = _ssi_file(tmp_path / "jan.nc", first=datetime(START.year + 1, 1, 1))
    asked = []

    def fetch(years, **_):
        asked.append(list(years))
        return [december, january][:len(list(years))]

    monkeypatch.setattr(ss, "fetch_nrlssi2", fetch)
    physics = dict(_physics("legacy"), solar_ssi_opt=1, solar_ssi_source="nrlssi2")
    seam = _build_at(physics, start, 2 * 86400.0)
    assert seam._cfg.run_seconds == 2 * 86400.0
    assert asked == [[START.year, START.year + 1]]
    seam._driver.solar_spectrum.factor(2 * 86400.0)      # the new year's days are there

    # Without the length the seam sees the start's year only (the old limit).
    asked.clear()
    assert _build_at(physics, start, 0.0)._cfg.run_seconds == 0.0
    assert asked == [[START.year]]

    # A series that stops at Dec 31 is refused at construction, not mid-run.
    monkeypatch.setattr(ss, "fetch_nrlssi2", lambda years, **_: [december])
    with pytest.raises(ss.SolarForcingError):
        _build_at(physics, start, 2 * 86400.0)
