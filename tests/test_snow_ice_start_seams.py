"""The HRRR-hierarchy and met_em routes hand the observed-snow / sea-ice seam its domain context.

Before (2026-12-17), ``hrrr_hierarchy_direct._surface_state`` and ``metem_forecast.metgrid_soil`` passed
``preprocess_land_surface_soil`` no ``land_state``, so SNODAS (default on, ``WOOF_SNOW_ANALYSIS=off`` opts
out) and the observed sea-ice start never ran there.
"""

import inspect
from datetime import datetime
from types import SimpleNamespace


def test_the_hierarchy_surface_state_passes_the_land_state_through(monkeypatch):
    from woof import hrrr_hierarchy_direct as join

    seen = {}
    monkeypatch.setattr(join, "preprocess_land_surface_soil", lambda fields, **kw: seen.update(kw) or "soil")
    context = SimpleNamespace(valid_time=datetime(2026, 1, 1))
    restored = SimpleNamespace(surface=None, met=SimpleNamespace(fields={}))
    out = join._surface_state(restored, {"SCT_DOM": 0, "TMN": 0}, sf_surface_physics=2,
                              land_state=context, observed_sea_ice=True)
    assert out == "soil" and seen["land_state"] is context and seen["observed_sea_ice"] is True


def test_the_hierarchy_call_sites_build_the_context_and_the_met_em_door_takes_one():
    from woof import hrrr_hierarchy_direct as join
    from woof import metem_forecast

    source = inspect.getsource(join)
    assert source.count("land_state=land_state_context(") + source.count("land_state=(land_state_context(") == 2
    assert source.count("observed_sea_ice=default_on_for(") == 2
    assert "land_state" in inspect.signature(metem_forecast.metgrid_soil).parameters
    assert "land_state=land_state_context(grid, parse_met_em_name(files[index])[1])" in inspect.getsource(metem_forecast)
