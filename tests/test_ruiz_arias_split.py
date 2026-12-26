"""WRF's Ruiz-Arias direct/diffuse split for a shortwave with no direct beam.

WRF 4.8.1's radiation driver fills SWDDIR/SWDDIF/SWDDNI for Dudhia, GSFC and
the other schemes outside RRTMG/FLG/CAM/Goddard right after the shortwave
call (module_radiation_driver.F:2882-2914).  woof evaluates it in one place,
woof.core.ruiz_arias, for BEP+BEM and for the driver: on every radiation
call of Dudhia/GSFC (history publishes SWDDIR/SWDDIF/SWDDNI, as WRF writes
them), and on an urban run only for the opt-in consumers: swint_opt = 1,
tslist solar_diagnostics = 1 and [output] solar_sites.

* the split against WRF 4.8.1's own statements, cut unchanged and compiled
  with WRF's GNU flags (tools/ruiz_arias_wrf481_oracle);
* BEP+BEM's split is the expression it was before (byte for byte);
* the configuration door, the driver's opt-in rule, and the two output
  consumers' reads;
* a Dudhia run publishes the split in history, an urban run keeps its own
  split and history set, and one with swint_opt = 1 runs the fit on the
  split.
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import requires_gpu

ORACLE = (Path(__file__).resolve().parent / "data" / "oracles"
          / "ruiz_arias_wrf481")

#: Largest distance from WRF's gfortran/glibc build, in float32 spacings of
#: the flux the field is a fraction of (SWDOWN; SWDOWN/max(COSZEN, 1e-4) for
#: SWDDNI), over the oracle's sunlit columns.  The statements and their order
#: are WRF's; the transcendentals are the backend's (CUDA, Metal, NumPy)
#: rather than glibc's expf/powf/asinf, and 1 - kd cancels as kd nears 1, so
#: a few spacings of SWDOWN is the measured seam.  The expression is
#: BEP+BEM's own, which this change keeps word for word; night columns are
#: exact zeros.
MAX_SPACINGS = 8


def _spacings(got, want, scale):
    scale = np.maximum(np.abs(scale), np.float32(1e-30)).astype(np.float32)
    return np.abs(got.astype(np.float64) - want) / np.spacing(scale)


def test_oracle_receipt_names_wrf_481_and_its_bytes():
    sources = (ORACLE / "SOURCES.sha256").read_text()
    assert ("5e92bef51e06fb40c6f7191ec93c898b7a5144dc8df2d465b610651d6f6bde1d"
            "  phys/module_radiation_driver.F") in sources
    toolchain = (ORACLE / "TOOLCHAIN.txt").read_text()
    assert "release: 4.8.1" in toolchain and "-O2" in toolchain


def test_oracle_reaches_night_the_day_edge_and_bright_skies():
    data = np.load(ORACLE / "ruiz_arias.npz")
    cosz, swdown = data["coszen"], data["swdown"]
    toa = data["solcon"][:, None] * cosz
    day = cosz > np.float32(1.0e-3)
    assert (~day).sum() > 100 and day.sum() > 5000
    assert (cosz == np.float32(1.0e-3)).any()           # edge stays night
    assert (day & (swdown > toa)).any()                 # kt > 1
    assert (day & (swdown == 0)).any()
    assert (day & (cosz < np.float32(1.0e-4) * 20)).any()
    # Night columns: WRF's zeroed fields.
    for name in ("swddir", "swddni", "swddif"):
        assert not data[name][~day].any()


@requires_gpu
def test_split_matches_wrf_481():
    cp = pytest.importorskip("cupy")
    from woof.core.ruiz_arias import ruiz_arias_split
    data = np.load(ORACLE / "ruiz_arias.npz")
    worst = 0.0
    for g, solcon in enumerate(data["solcon"]):
        shape = (16, data["coszen"].shape[1] // 16)
        plane = lambda name: cp.asarray(data[name][g].reshape(shape))
        out = {name: cp.full(shape, np.float32(-7.0)) for name in
               ("swddir", "swddif", "swddni")}
        ruiz_arias_split(plane("swdown"), plane("coszen"), plane("ht"),
                         solcon=float(solcon), **out)
        day = data["coszen"][g] > np.float32(1.0e-3)
        for name, value in out.items():
            got = cp.asnumpy(value).reshape(-1)
            want = data[name][g]
            assert not got[~day].any(), name
            scale = data["swdown"][g]
            if name == "swddni":
                scale = scale / np.maximum(data["coszen"][g], np.float32(1e-4))
            worst = max(worst, float(_spacings(got[day], want[day],
                                               scale[day]).max()))
    assert worst <= MAX_SPACINGS, worst


def _old_urban_split(cp, swdown, cosz, ht, solcon):
    """UrbanCoupler.split_shortwave's expression before it moved."""
    f4 = cp.float32
    day = cosz > f4(1.0e-3)
    c = cp.where(day, cosz, f4(1.0))
    ioh = f4(solcon) * c
    kt = swdown / cp.maximum(ioh, f4(1.0e-3))
    airmass = cp.exp(-cp.asarray(ht, dtype=f4) / f4(8434.5)) / (
        c + f4(0.50572) * cp.power(
            cp.arcsin(c) * f4(57.295779513082323) + f4(6.07995),
            f4(-1.6364)))
    kt = kt / (f4(0.1) + f4(1.031) * cp.exp(
        f4(-1.4) / (f4(0.9) + f4(9.4) / cp.maximum(airmass, f4(1.0e-3)))))
    kd = f4(0.952) - f4(1.041) * cp.exp(-cp.exp(f4(2.300) - f4(4.702) * kt))
    return (cp.where(day, (f4(1.0) - kd) * swdown, f4(0.0)),
            cp.where(day, kd * swdown, f4(0.0)))


@requires_gpu
def test_bep_split_is_unchanged_word_for_word():
    cp = pytest.importorskip("cupy")
    from woof.core.urban_driver import UrbanCoupler
    data = np.load(ORACLE / "ruiz_arias.npz")
    shape = (32, data["coszen"].shape[1] // 32)
    cosz = cp.asarray(data["coszen"][1].reshape(shape))
    swdown = cp.asarray(data["swdown"][1].reshape(shape))
    ht = cp.asarray(data["ht"][1].reshape(shape))
    solcon = float(data["solcon"][1])
    coupler = object.__new__(UrbanCoupler)
    coupler.state = SimpleNamespace(
        solar=SimpleNamespace(coszen=cosz, solcon=solcon))
    fields = {"swdown": swdown, "swddir": cp.zeros(shape, cp.float32),
              "swddif": cp.zeros(shape, cp.float32)}
    coupler.split_shortwave(fields, ht=ht)
    direct, diffuse = _old_urban_split(cp, swdown, cosz, ht, solcon)
    for got, want in ((fields["swddir"], direct), (fields["swddif"], diffuse)):
        np.testing.assert_array_equal(cp.asnumpy(got).view(np.uint32),
                                      cp.asnumpy(want).view(np.uint32))


def _cfg(**extra):
    from tilestream import harness
    from woof.config import validate_run_config
    base = dict(moist=True, mp_physics=1, ra_lw_physics=1, ra_sw_physics=1,
                dt=3.0, radt_minutes=0.1)
    base.update(extra)
    return validate_run_config(harness.make_config(8, 8, 12, **base))


@pytest.mark.parametrize("ra_sw", [1, 2])
def test_swint_opt_1_admits_the_split_schemes(ra_sw):
    cfg = _cfg(ra_sw_physics=ra_sw, swint_opt=1)
    assert cfg.swint_opt == 1


@pytest.mark.parametrize("ra_sw", [3, 99])
def test_swint_opt_1_still_refuses_schemes_without_a_direct_beam(ra_sw):
    from woof.config import ConfigurationRefused, validate_radiation_driver_options
    cfg = SimpleNamespace(**{**vars(_cfg()), "swint_opt": 1,
                             "ra_sw_physics": ra_sw})
    with pytest.raises(ConfigurationRefused, match="Ruiz-Arias"):
        validate_radiation_driver_options(cfg)


def _driver(ra_sw, fields=("swddir",)):
    from woof.core.physics import PhysicsDriver
    driver = SimpleNamespace(ra_sw_physics=ra_sw,
                             fields={name: None for name in fields})
    driver._ruiz_arias_consumer = (
        lambda state, cfg: PhysicsDriver._ruiz_arias_consumer(driver, state, cfg))
    return driver


def _wanted(driver, state, **cfg):
    from woof.core.physics import PhysicsDriver
    base = dict(swint_opt=0, tslist="", max_ts_locs=0, solar_diagnostics=0,
                ra_physics=0, ra_lw_physics=1,
                ra_sw_physics=driver.ra_sw_physics, sf_urban_physics=0)
    base.update(cfg)
    return PhysicsDriver._ruiz_arias_wanted(driver, state,
                                            SimpleNamespace(**base))


def test_the_split_runs_for_history_or_a_consumer_on_a_split_scheme():
    from woof.core import interval_diagnostics
    from woof.core.solar_sites_diag import DIAGNOSTIC_NAME
    bare = SimpleNamespace()
    # Default runs: history publishes the split of a split scheme.
    for ra_sw in (1, 2):
        assert _wanted(_driver(ra_sw), bare)
    assert not _wanted(_driver(4), bare)
    # An urban run keeps the coupler's own split: only a consumer runs it.
    for ra_sw in (1, 2):
        for urban in (1, 2, 3):
            assert not _wanted(_driver(ra_sw), bare, sf_urban_physics=urban)
            assert _wanted(_driver(ra_sw), bare, sf_urban_physics=urban,
                           swint_opt=1)
            assert _wanted(_driver(ra_sw), bare, sf_urban_physics=urban,
                           tslist="ts", max_ts_locs=2, solar_diagnostics=1)
            assert not _wanted(_driver(ra_sw), bare, sf_urban_physics=urban,
                               tslist="ts", max_ts_locs=2)
            sited = SimpleNamespace()
            interval_diagnostics.attach(sited, SimpleNamespace(name=DIAGNOSTIC_NAME))
            assert _wanted(_driver(ra_sw), sited, sf_urban_physics=urban)
    # RRTMG hands over its own beam; GFDL/CAM are not split here.
    for ra_sw in (0, 3, 4, 99):
        assert not _wanted(_driver(ra_sw), bare, swint_opt=1)
    assert not _wanted(_driver(1, fields=()), bare, swint_opt=1)


def test_solar_sites_reads_the_split_for_a_split_scheme():
    from woof.core.solar_sites_diag import surface_sources
    plane = lambda v: np.full((3, 4), v, np.float32)
    fields = {"swdown": plane(500), "swddni": plane(600), "swddif": plane(90)}
    physics = SimpleNamespace(fields=fields, radiation_active=True, swint=None,
                              surface_dni=None, surface_dif=None,
                              ra_sw_physics=1, microphysics=None)
    out = surface_sources(SimpleNamespace(physics=physics))
    assert out["DNI"] is fields["swddni"] and out["DHI"] is fields["swddif"]
    physics.ra_sw_physics = 3
    out = surface_sources(SimpleNamespace(physics=physics))
    assert out["DNI"] is None and out["DHI"] is None


def _run(swint_opt, steps=4):
    from tilestream import harness
    cfg = _cfg(swint_opt=swint_opt)
    geo = harness.neutral_geography(cfg, latitude_deg=35.0,
                                    longitude_deg=-97.5)
    state, driver = harness.make_physics_state(
        cfg, geography=geo, start_time=datetime(2023, 6, 21, 18, 0, 0))
    harness.run_steps(state, cfg, steps)
    return state, driver, cfg


@requires_gpu
def test_a_dudhia_run_publishes_the_split_in_history():
    cp = pytest.importorskip("cupy")
    from woof.io.history_layout import physics_history_fields
    from woof.core.physics_inventory import solar_split_history_expected
    state, driver, cfg = _run(0)
    assert driver._swdd_from_split and driver._swdd_from_scheme
    assert solar_split_history_expected(cfg)
    history = physics_history_fields(driver)
    for name in ("swddir", "swddif", "swddni"):
        assert history[name.upper()] is driver.fields[name]
    f = {k: cp.asnumpy(driver.fields[k]) for k in ("swdown", "swddir", "swddif")}
    assert (f["swddir"] > 0).any() and (f["swddif"] > 0).any()
    np.testing.assert_allclose(f["swddir"] + f["swddif"], f["swdown"],
                               rtol=1e-6)


def test_an_urban_dudhia_run_keeps_its_history_set():
    from woof.core.physics_inventory import solar_split_history_expected
    from woof.core.ruiz_arias import split_history_default
    for urban in (1, 2, 3):
        cfg = SimpleNamespace(**{**vars(_cfg()), "sf_urban_physics": urban})
        assert not split_history_default(cfg)
        assert not solar_split_history_expected(cfg)


@requires_gpu
def test_a_dudhia_swint_run_fits_the_split():
    cp = pytest.importorskip("cupy")
    state, driver, cfg = _run(1)
    assert driver._swdd_from_split
    f = {k: cp.asnumpy(v) for k, v in driver.fields.items()
         if k in ("swdown", "swddir", "swddif", "swddni", "swddir_ref",
                  "swdown_ref", "coszen_ref")}
    assert (f["swddir"] > 0).any() and (f["swddif"] > 0).any()
    # swint's per-step fluxes: SWDDIF is SWDOWN minus SWDDIR.
    day = f["swddir"] > 0
    np.testing.assert_array_equal(f["swddif"][day],
                                  (f["swdown"] - f["swddir"])[day])
    # The fit's stored reference is the last radiation call's split SWDDIR:
    # a direct beam inside that call's SWDOWN.
    assert (f["swddir_ref"] > 0).any()
    assert (f["swddir_ref"] <= f["swdown_ref"]).all()


def test_clwrf_sunshine_reads_the_split_only_for_a_consumer():
    """SUNSHINE keeps the zero SWDDNI it read before Dudhia/GSFC history
    published the split; an opt-in consumer feeds it the split, as before."""
    from woof.core.climate_diagnostics import _history_only_split
    bare = SimpleNamespace()
    for ra_sw in (1, 2):
        cfg = SimpleNamespace(**{**vars(_cfg()), "ra_sw_physics": ra_sw})
        assert _history_only_split(_driver(ra_sw), bare, cfg)
        cfg.swint_opt = 1
        assert not _history_only_split(_driver(ra_sw), bare, cfg)
        cfg.swint_opt, cfg.sf_urban_physics = 0, 2
        assert not _history_only_split(_driver(ra_sw), bare, cfg)
    cfg = SimpleNamespace(**{**vars(_cfg()), "ra_lw_physics": 4, "ra_sw_physics": 4})
    assert not _history_only_split(_driver(4), bare, cfg)
    assert not _history_only_split(SimpleNamespace(ra_sw_physics=1), bare, _cfg())
