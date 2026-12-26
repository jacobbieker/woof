"""``cumulus_cell_dx``: which configurations take it, and what is refused (host only)."""
from __future__ import annotations

import dataclasses
import re
from pathlib import Path

import pytest

from woof import config
from woof.core import cumulus_cell_dx as cell
from woof.core import mpas_column_suite as suite

import mpas_column_physics_cases as cases

ROOT = Path(__file__).resolve().parents[1]


def physics(cu, **extra):
    rows = [row for name, row in cases.selections(("cumulus",)).items()
            if row.get("cu_physics") == cu]
    needed = cell.DX_READ_ONLY_WITH.get(cu)
    return dict(rows[0], cumulus_cell_dx=True,
                **({needed[0]: needed[1]} if needed else {}), **extra)


def test_the_switch_is_off_by_default_and_absent_from_the_identity():
    field = config.RunConfig.__dataclass_fields__["cumulus_cell_dx"]
    assert field.default is False and field.kw_only
    from woof.checkpoint_identity import CAMPAIGN_IMPLICIT_RUN_KEYS
    assert CAMPAIGN_IMPLICIT_RUN_KEYS["cumulus_cell_dx"] is False


@pytest.mark.parametrize("cu", sorted(cell.CELL_DX_CU_SCHEMES))
def test_every_served_scheme_is_admitted(cu):
    assert suite.column_physics_plan(physics(cu)).config.cumulus_cell_dx is True


@pytest.mark.parametrize("cu,why", [
    (0, "no cumulus scheme runs"), (2, "reads no grid spacing"),
    (6, "reads no grid spacing"), (93, "reads no grid spacing"),
    (94, "reads no grid spacing"), (95, "reads no grid spacing"),
    (3, "Grell-Freitas reads each cell's spacing without the switch"),
    (16, "New Tiedtke reads each cell's spacing without the switch"),
])
def test_an_unserved_scheme_is_refused_by_name(cu, why):
    with pytest.raises(ValueError, match=re.escape(why)):
        suite.column_physics_plan(physics(cu))


@pytest.mark.parametrize("cu", sorted(cell.DX_READ_ONLY_WITH))
def test_a_scheme_that_would_not_read_the_spacing_is_refused(cu):
    key, _, where = cell.DX_READ_ONLY_WITH[cu]
    with pytest.raises(ValueError, match=re.escape(where)):
        suite.column_physics_plan(dict(physics(cu), **{key: 0}))


def _cfg(**changes):
    return dataclasses.replace(
        suite.column_physics_plan(physics(1)).config, **changes)


def test_deng_shallow_convection_beside_it_is_refused():
    assert "Deng" in cell.cell_dx_refusal(_cfg(shcu_physics=5))


def test_a_value_that_is_not_a_bool_is_refused():
    assert "true or false" in cell.cell_dx_refusal(_cfg(cumulus_cell_dx=1))


def test_exact_mode_refuses_it(monkeypatch):
    from woof import correct_mode
    cfg = _cfg()
    monkeypatch.setattr(correct_mode, "STRICT", True)
    assert "exact mode" in cell.cell_dx_refusal(cfg)


@pytest.mark.parametrize("mode", ["exact", None])
def test_the_hex_suite_refuses_it_in_an_exact_run(mode):
    """Hex exact runs set no correction key, so only the run's own mode tells."""
    from datetime import datetime, timezone

    from woof.hex.cuda_suite_physics_v841 import SealedSuiteConstructorV841

    def seal(mode):
        values = {"n_levels": 40, "n_columns": 4, "dt": 60.0, "radiation_seconds": 600.0, "surface_pbl_seconds": 60.0,
                  "start_time": datetime(2026, 1, 1, tzinfo=timezone.utc), "cumulus_scheme": None, "gf_ishallow": 0,
                  "wsm6_hail_opt": 0, "physics": {"cumulus_cell_dx": True}, "cumulus_seconds": None}
        return SealedSuiteConstructorV841._from_generic_mapping(values | ({"physics_mode": mode} if mode else {}))

    with pytest.raises(ValueError, match="refused in exact mode"):
        seal(mode)
    # Correct mode gets past it, to the plan's own verdict on this selection.
    with pytest.raises(Exception) as caught:
        seal("correct")
    assert "refused in exact mode" not in str(caught.value) and "cumulus_cell_dx" in str(caught.value)


def test_no_scheme_reads_the_nominal_dx_past_the_switch():
    """A cumulus adapter's ``cfg.dx`` read must go through ``scheme_dx``."""
    for name in ("kf", "column_cumulus", "sas", "g3", "cam5_runtime"):
        source = (ROOT / f"woof/core/{name}.py").read_text()
        assert "scheme_dx(" in source, name
        assert not re.search(r"dx=(float\()?cfg\.dx", source), name


def test_the_scalar_is_returned_untouched_when_off():
    cfg = _cfg(cumulus_cell_dx=False)
    assert cell.scheme_dx(cfg, None, (1, 4)) is cfg.dx
    value, defines = cell.dx_argument(12000.0, 4)
    assert value == 12000.0 and defines == ()


def test_the_switch_without_a_column_spacing_is_refused():
    with pytest.raises(ValueError, match="only the hex column route"):
        cell.scheme_dx(_cfg(), None, (1, 4))


def test_a_lat_lon_domain_refuses_it():
    from datetime import datetime

    from woof.experiment import build_experiment
    document = {
        "experiment": {"name": "lat-lon", "start_time": datetime(2020, 1, 1), "run_seconds": 60.,
                       "restart_interval_s": 0.},
        "shared": {"nz": 8, "ztop": 10000., "moist": True, "num_soil_layers": 5, "bl_pbl_physics": 1,
                   "sf_sfclay_physics": 1, "sf_surface_physics": 1, "cu_physics": 1, "cumulus_cell_dx": True},
        "domain": [{"grid_id": 1, "parent_id": 0, "nx": 24, "ny": 24, "i_parent_start": 1, "j_parent_start": 1,
                    "parent_grid_ratio": 1, "parent_time_step_ratio": 1, "dx": 1000., "time_step": 6,
                    "history_interval_s": 60.}],
    }
    with pytest.raises(ValueError, match="cumulus_cell_dx = true is for hex meshes"):
        build_experiment(document, source="cell dx test")
