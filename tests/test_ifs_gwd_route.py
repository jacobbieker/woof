"""ifs_gwd = 1 on the WRF route (woof.core.ifs_gwd_route): the IFS gravity-wave drag beside the PBL scheme.

Host: the key's refusals, the statics it adds to the preparation (and only with it on), the reference levels
from the hybrid coordinate, the checkpoint refusal, and the grid-level subgrid-orography builder.
Device: the forecast's own driver on built columns (tests/fast_form_columns.py): with the drag on, the PBL
slot's momentum rates move where the subgrid orography stands, stay finite, and the non-orographic scheme
runs once in an hour of steps; with it off nothing is attached.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from conftest import requires_gpu


def _cfg(**kw):
    from woof.config import RunConfig
    return replace(RunConfig(nx=8, ny=8, nz=30, dx=9000.0, dy=9000.0, ztop=20000.0, dt=45.0, run_seconds=3600.0),
                   **kw)


def test_the_key_refuses_by_name():
    from woof.config import ConfigurationRefused, validate_ifs_gwd_config
    validate_ifs_gwd_config(_cfg(ifs_gwd=0))
    validate_ifs_gwd_config(_cfg(ifs_gwd=1))
    with pytest.raises(ConfigurationRefused, match="0 \\(off\\) or 1"):
        validate_ifs_gwd_config(_cfg(ifs_gwd=2))
    with pytest.raises(ConfigurationRefused, match="twice"):
        validate_ifs_gwd_config(_cfg(ifs_gwd=1, gwd_opt=1))


def test_the_statics_join_the_preparation_only_with_the_key():
    from woof.static.orographic import IFS_SSO_FIELDS, child_static_options, required_static_fields_for, \
        static_build_kwargs
    assert not set(IFS_SSO_FIELDS) & set(required_static_fields_for(_cfg()))
    assert static_build_kwargs(_cfg()) == {}
    on = _cfg(ifs_gwd=1)
    assert set(IFS_SSO_FIELDS) <= set(required_static_fields_for(on))
    assert static_build_kwargs(on) == {"cfg": on} and child_static_options(on) == {"cfg": on}


def test_the_selection_builds_them_from_the_terrain_not_the_table():
    from woof.static.build import GeogSelection
    from woof.static.orographic import with_terrain_drag_statics
    import inspect
    fields = {name: p.default for name, p in inspect.signature(GeogSelection).parameters.items()}
    assert fields.get("ifs_sso") is False
    from woof.static import orographic
    import dataclasses
    sel = dataclasses.make_dataclass("S", [("ifs_sso", bool, False), ("gwdo_480", bool, False)])()
    out = orographic.with_terrain_drag_statics(sel, _cfg(ifs_gwd=1))
    assert out.ifs_sso is True


def test_reference_levels_are_the_hybrid_coordinate_top_down():
    from types import SimpleNamespace
    from woof.core.ifs_gwd_route import reference_levels
    znw = np.linspace(1.0, 0.0, 6)
    state = SimpleNamespace(c3f=znw, c4f=np.zeros(6), p_top=5000.0)
    vah, vbh = reference_levels(state, 5)
    assert np.allclose(vbh, znw[::-1]) and np.allclose(vah + vbh * 101325.0, (znw * 96325.0 + 5000.0)[::-1])


def test_no_checkpoint_with_the_drag():
    from woof.io.restart import _refuse_ifs_gwd_checkpoint
    _refuse_ifs_gwd_checkpoint(_cfg(), "written")
    with pytest.raises(ValueError, match="held"):
        _refuse_ifs_gwd_checkpoint(_cfg(ifs_gwd=1), "written")


class _LatLonGrid:
    """A regular latitude-longitude 'projection' for the builder: mass point (i, j) at x = i + 1, y = j + 1."""
    def __init__(self, lat0, lon0, d, ny, nx):
        self.lat0, self.lon0, self.d, self.ny, self.nx, self.dx = lat0, lon0, d, ny, nx, d * 111195.0

    def latlon_mass(self):
        j, i = np.mgrid[0:self.ny, 0:self.nx]
        return self.lat0 + j * self.d, self.lon0 + i * self.d

    def latlon_to_ij(self, lat, lon):
        return (np.asarray(lon) - self.lon0) / self.d + 1.0, (np.asarray(lat) - self.lat0) / self.d + 1.0


def test_grid_builder_over_the_alps_and_the_po_valley():
    import os
    from pathlib import Path
    from woof.static import ifs_sso
    geog = Path(os.environ.get("WOOF_GEOG", Path.home() / ".local/share/woof/WPS_GEOG"))
    if not (geog / ifs_sso.TOPO_DATASET / "index").is_file():
        pytest.skip("WPS_GEOG 30\" terrain not staged")
    grid = _LatLonGrid(45.0, 7.0, 0.1, 12, 16)          # 45.0-46.1 N, 7.0-8.5 E
    f = ifs_sso.build_ifs_sso_fields(grid, geog)
    assert all(a.shape == (12, 16) and np.all(np.isfinite(a)) for a in f.values())
    assert f["IFS_HSTD"][-3:, :4].mean() > 200.0         # the high Alps, north-west
    assert f["IFS_HSTD"][:3, -4:].mean() < f["IFS_HSTD"][-3:, :4].mean()
    assert np.all((f["IFS_GAMMA"] >= 0) & (f["IFS_GAMMA"] <= 1))


@requires_gpu
@pytest.mark.gpu
def test_the_drag_moves_the_pbl_momentum_rates_on_the_forecast_driver(monkeypatch):
    import cupy as cp
    import test_suite_physics_fast_columns_gpu as harness
    from fast_form_columns import NX, NY
    from woof.core import ifs_gwd
    rng = np.random.default_rng(4)
    statics = {"HGT_M": np.float32(rng.uniform(0, 1500, (NY, NX))),
               "IFS_HSTD": np.where(np.arange(NX)[None, :] % 2 == 0, 400.0, 0.0) * np.ones((NY, NX)),
               "IFS_GAMMA": rng.uniform(0.1, 1.0, (NY, NX)), "IFS_THETA": rng.uniform(-1.5, 1.5, (NY, NX)),
               "IFS_SIG": rng.uniform(0.005, 0.05, (NY, NX))}
    calls = {"wms": 0}
    real = ifs_gwd.gwdrag_wms

    def counted(*a, **k):
        calls["wms"] += 1
        return real(*a, **k)
    monkeypatch.setattr(ifs_gwd, "gwdrag_wms", counted)
    monkeypatch.setattr(harness, "_relief", lambda cfg: {"terrain_drag_static": statics} if cfg.ifs_gwd else {})
    options = {"bl_pbl_physics": 1, "sf_sfclay_physics": 1, "sf_surface_physics": 2}
    off = harness.run(options)
    on = harness.run({**options, "ifs_gwd": 1})
    assert calls["wms"] == 1                              # three 18 s steps inside its hour
    ru_on, ru_off = on["rate ru"], off["rate ru"]
    assert np.all(np.isfinite(ru_on)) and np.all(np.isfinite(on["rate rv"]))
    assert not np.array_equal(ru_on, ru_off)
    for name in off:
        if name.startswith("rate") or name in ("ust", "hfx", "pblh"):
            continue
        assert np.array_equal(on[name], off[name]), name     # the drag touches momentum only


def test_ifs_spp_refuses_by_name():
    from woof.config import ConfigurationRefused, validate_ifs_gwd_config
    validate_ifs_gwd_config(_cfg(ifs_gwd=1, ifs_spp="HSDT", ifs_spp_seed=7))
    with pytest.raises(ConfigurationRefused, match="ifs_gwd = 1"):
        validate_ifs_gwd_config(_cfg(ifs_spp="HSDT"))
    with pytest.raises(ConfigurationRefused, match="no IFS SPP parameter"):
        validate_ifs_gwd_config(_cfg(ifs_gwd=1, ifs_spp="NOPE"))
    with pytest.raises(ConfigurationRefused, match="no WOOF scheme takes"):
        validate_ifs_gwd_config(_cfg(ifs_gwd=1, ifs_spp="ENTRORG"))
    with pytest.raises(ConfigurationRefused, match="64-bit"):
        validate_ifs_gwd_config(_cfg(ifs_gwd=1, ifs_spp="HSDT", ifs_spp_seed=-1))


@requires_gpu
@pytest.mark.gpu
def test_ifs_spp_pattern_starts_stationary_and_repeats_by_seed():
    import cupy as cp
    from woof.ensemble import ifs_spp
    def draws(seed, n=3):
        p = ifs_spp.IfsSppPattern("HSDT", (64, 64), dx=50e3, dy=50e3, dt=600.0, seed=seed)
        return [cp.asnumpy(p.advance()) for _ in range(n)]
    a, b, c = draws(1), draws(1), draws(2)
    assert all(np.array_equal(x, y) for x, y in zip(a, b)) and not np.array_equal(a[0], c[0])
    # a stationary first draw: the ensemble of seeds has about unit variance at once, not WRF's zero start
    var = np.mean([draws(s, 1)[0].var() + draws(s, 1)[0].mean() ** 2 for s in range(12)])
    assert 0.4 < var < 2.0, var
    # 72 h decorrelation: consecutive 10 min draws nearly equal
    assert np.corrcoef(a[0].ravel(), a[1].ravel())[0, 1] > 0.99


@requires_gpu
@pytest.mark.gpu
def test_hsdt_perturbs_the_drag_on_the_forecast_driver(monkeypatch):
    import test_suite_physics_fast_columns_gpu as harness
    from fast_form_columns import NX, NY
    rng = np.random.default_rng(4)
    statics = {"HGT_M": np.float32(rng.uniform(0, 1500, (NY, NX))),
               "IFS_HSTD": np.full((NY, NX), 300.0), "IFS_GAMMA": rng.uniform(0.1, 1.0, (NY, NX)),
               "IFS_THETA": rng.uniform(-1.5, 1.5, (NY, NX)), "IFS_SIG": rng.uniform(0.005, 0.05, (NY, NX))}
    monkeypatch.setattr(harness, "_relief", lambda cfg: {"terrain_drag_static": statics})
    options = {"bl_pbl_physics": 1, "sf_surface_physics": 2, "sf_sfclay_physics": 1, "ifs_gwd": 1}
    plain = harness.run(options)
    one = harness.run({**options, "ifs_spp": "HSDT", "ifs_spp_seed": 3})
    again = harness.run({**options, "ifs_spp": "HSDT", "ifs_spp_seed": 3})
    other = harness.run({**options, "ifs_spp": "HSDT", "ifs_spp_seed": 4})
    assert np.array_equal(one["rate ru"], again["rate ru"])
    assert not np.array_equal(one["rate ru"], plain["rate ru"]) and not np.array_equal(one["rate ru"], other["rate ru"])
    assert np.all(np.isfinite(one["rate ru"]))
