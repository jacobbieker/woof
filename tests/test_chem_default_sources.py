"""Role defaults of the chem sources (woof.chem_table.default_sources).

CPU only, no network: the EDGAR inventory joins an ``anthro_pm`` run that
names no anthropogenic inventory; naming any inventory keeps it out.
"""
from __future__ import annotations

import dataclasses
import json
import shutil

import pytest

from woof import chem_table
from woof.chem_table import ChemTableError, default_sources
from woof.config import RunConfig


def _cfg(**overrides) -> RunConfig:
    values = dict(nx=12, ny=10, nz=6, dx=3000.0, dy=3000.0, ztop=12000.0,
                  dt=18.0, run_seconds=60.0)
    values.update(overrides)
    return RunConfig(**values)


def test_edgar_is_the_anthropogenic_default_for_anthro_pm():
    assert default_sources(["anthro_pm"], ()) == ("edgar-v81",)
    assert default_sources(["gocart_primary", "anthro_pm"], ("rave-3km",)) == (
        "rave-3km", "edgar-v81")


@pytest.mark.parametrize("stated", [("synthetic-anthro",), ("edgar-v81",)])
def test_a_named_inventory_keeps_the_default_out(stated):
    assert default_sources(["anthro_pm"], stated) == stated


def test_sets_without_a_default_take_nothing():
    # gocart_primary's BC/OC rows read an inventory only when one is named.
    assert default_sources(["gocart_primary"], ()) == ()
    assert default_sources(["tracer_test"], ()) == ()


def test_the_rule_is_idempotent():
    once = default_sources(["anthro_pm", "smoke"], ())
    assert default_sources(["anthro_pm", "smoke"], once) == once


def test_runconfig_resolves_the_default_once():
    cfg = _cfg(chem_sets="gocart_primary,anthro_pm")
    assert cfg.chem_sources == "edgar-v81"
    assert dataclasses.replace(cfg, dt=12.0).chem_sources == "edgar-v81"
    assert _cfg(chem_sets="anthro_pm",
                chem_sources="synthetic-anthro").chem_sources == "synthetic-anthro"
    assert _cfg().chem_sources == ""


def test_every_default_row_has_a_role_and_one_default_per_role_and_set():
    cat = chem_table.catalog()
    seen = {}
    for name, row in cat.sources.items():
        for set_name in row.default_for_sets:
            assert row.role is not None and set_name in cat.sets
            assert seen.setdefault((row.role, set_name), name) == name
    assert cat.sources["edgar-v81"].role == "anthropogenic_inventory"
    assert cat.sources["synthetic-anthro"].role == "anthropogenic_inventory"


def _copy(tmp_path):
    root = tmp_path / "chem"
    shutil.copytree(chem_table.CHEM_DATA_ROOT, root)
    return root


def _edit(root, name, **changes):
    path = root / "sources" / f"{name}.json"
    document = json.loads(path.read_text())
    for key, value in changes.items():
        if value is None:
            document.pop(key, None)
        else:
            document[key] = value
    path.write_text(json.dumps(document))


def test_a_default_without_a_role_is_refused(tmp_path):
    root = _copy(tmp_path)
    _edit(root, "edgar-v81", role=None)
    with pytest.raises(ChemTableError, match="needs a role"):
        chem_table._build_catalog(root)


def test_two_defaults_for_one_role_and_set_are_refused(tmp_path):
    root = _copy(tmp_path)
    _edit(root, "synthetic-anthro", default_for_sets=["anthro_pm"])
    with pytest.raises(ChemTableError, match="one default per role and set"):
        chem_table._build_catalog(root)


def test_a_default_for_an_unknown_set_is_refused(tmp_path):
    root = _copy(tmp_path)
    _edit(root, "edgar-v81", default_for_sets=["no_such_set"])
    with pytest.raises(ChemTableError, match="no_such_set"):
        chem_table._build_catalog(root)
