"""``physics_cell_dx``: which configurations take it, and what is refused (host only)."""
from __future__ import annotations

import dataclasses
import re

import pytest

from woof import config
from woof.core import mpas_column_suite as suite
from woof.core import physics_cell_dx as cell

import mpas_column_physics_cases as cases


def _physics(**extra):
    return dict(cases.selections(("drag",))["drag.gwdo"], **{"physics_cell_dx": True, **extra})


def _cfg(**changes):
    return dataclasses.replace(suite.column_physics_plan(_physics()).config, **changes)


def test_the_switch_is_off_by_default_and_absent_from_the_identity():
    field = config.RunConfig.__dataclass_fields__["physics_cell_dx"]
    assert field.default is False and field.kw_only
    from woof.checkpoint_identity import CAMPAIGN_IMPLICIT_RUN_KEYS
    assert CAMPAIGN_IMPLICIT_RUN_KEYS["physics_cell_dx"] is False


@pytest.mark.parametrize("gwd_opt", [1, 3])
def test_both_drags_are_admitted(gwd_opt):
    assert suite.column_physics_plan(_physics(gwd_opt=gwd_opt)).config.physics_cell_dx is True


@pytest.mark.parametrize("option", ["revised-mm5", "classic-mm5", "mynn", "pleim-xiu"])
def test_the_surface_layers_with_a_gust_are_admitted(option):
    physics = dict(cases.selections(("surface_layer",))[f"surface_layer.{option}"], physics_cell_dx=True)
    assert suite.column_physics_plan(physics).config.physics_cell_dx is True


def test_a_run_where_nothing_reads_it_is_refused():
    physics = dict(cases.selections(("surface_layer",))["surface_layer.gfs"], physics_cell_dx=True)
    with pytest.raises(ValueError, match="no selected scheme reads it"):
        suite.column_physics_plan(physics)


def test_a_value_that_is_not_a_bool_is_refused():
    assert "true or false" in cell.cell_dx_refusal(_cfg(physics_cell_dx=1))


def test_exact_mode_takes_it(monkeypatch):
    # MPAS v8.4.2 hands both drags each cell's own spacing, so the switch is the reference's reading there.
    from woof import correct_mode
    cfg = _cfg()
    monkeypatch.setattr(correct_mode, "STRICT", True)
    assert cell.cell_dx_refusal(cfg) is None


def test_the_scalar_is_returned_untouched_when_off():
    cfg = _cfg(physics_cell_dx=False)
    assert cell.physics_dx(cfg, None, (1, 4)) is cfg.dx


def test_the_perturbed_mynn_surface_unit_takes_a_column_spacing():
    from woof.core.spp_kernel_sources import specialized_source
    source = specialized_source("mynn_surface", defines=(("PHYSICS_CELL_DX", 1),))
    for arm in ("dx_column, int itimestep", "real dx, int itimestep"):
        assert "pattern_spp_pbl)" in source.split(arm, 1)[1][:160], arm


def test_the_open_water_pass_on_sea_ice_reads_the_column_spacing():
    import inspect

    from woof.hex import arwen_seaice
    assert "cfg.dx" not in inspect.getsource(arwen_seaice)


def test_the_3d_tke_step_beside_mynn_is_refused():
    assert "pbl3d_opt" in cell.cell_dx_refusal(_cfg(pbl3d_opt=1))


def test_the_switch_without_a_column_spacing_is_refused():
    with pytest.raises(ValueError, match="physics_cell_dx = true needs one spacing per column"):
        cell.physics_dx(_cfg(), None, (1, 4))


@pytest.mark.parametrize("switch,scheme", [
    ("physics_cell_dx", {"gwd_opt": 1}), ("cumulus_cell_dx", {"cu_physics": 1})])
def test_a_lat_lon_domain_refuses_both_switches(switch, scheme):
    from datetime import datetime

    from woof.experiment import build_experiment
    document = {
        "experiment": {"name": "lat-lon", "start_time": datetime(2020, 1, 1), "run_seconds": 60.,
                       "restart_interval_s": 0.},
        "shared": {"nz": 8, "ztop": 10000., "moist": True, "num_soil_layers": 5,
                   "bl_pbl_physics": 1, "sf_sfclay_physics": 1, "sf_surface_physics": 1, **scheme, switch: True},
        "domain": [{"grid_id": 1, "parent_id": 0, "nx": 24, "ny": 24, "i_parent_start": 1, "j_parent_start": 1,
                    "parent_grid_ratio": 1, "parent_time_step_ratio": 1, "dx": 1000., "time_step": 6,
                    "history_interval_s": 60.}],
    }
    with pytest.raises(ValueError, match=f"{switch} = true is for hex meshes"):
        build_experiment(document, source="cell dx test")
