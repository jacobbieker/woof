"""The hex chemistry config's cmaq block: rows, units, defaults and refusals by name."""
import hashlib
import json

import pytest

from woof.hex import chem_cmaq_hex, chem_micm_hex, chem_wrf
from woof.hex.chem_transport import configure, history_metadata, history_units, load_config


@pytest.fixture(autouse=True)
def _no_other_modes_units(monkeypatch):
    # Units of the modes that earlier tests configured in this process; a run carries one mode.
    monkeypatch.setattr(chem_wrf, "_UNITS", {})
    monkeypatch.setattr(chem_micm_hex, "_UNITS", {})


def config(tmp_path, **block):
    path = tmp_path / "chemistry.json"
    path.write_text(json.dumps({"schema": "gpuwm-hex.chemistry/v1", "cmaq": {"total_ozone": 300, **block}}))
    return path


def test_rows_are_the_mechanism_species(tmp_path):
    path = config(tmp_path)
    row = configure(path)
    assert len(row.appended_scalar_names) == 189 and row.appended_scalar_names[0] == "o3"
    assert history_units("no2") == "ppmv" and history_units("no2_column") == "mol m-2"
    meta = json.loads(history_metadata(path, hashlib.sha256(path.read_bytes()).hexdigest()))
    assert meta["mode"] == "cmaq" and {r["units"] for r in meta["rows"]} == {"ppmv", "ug kg-1"}


@pytest.mark.parametrize("block,match", [
    ({"mechanism": "cb05"}, "not carried"),
    ({"total_ozone": 3.0}, "not an ozone column"),
    ({"chemistry_interval": -1}, "nonnegative"),
    ({"land_use": "nlcd"}, "modis or usgs"),
    ({"initial": {"NOPE": 1.0}}, "NOPE"),
    ({"columns": ["NOPE"]}, "NOPE"),
    ({"keep_clock": 1}, "true or false"),
    ({"emissions": {}}, "not carried"),
])
def test_refusals_by_name(tmp_path, block, match):
    with pytest.raises(ValueError, match=match):
        load_config(config(tmp_path, **block))


def test_total_ozone_is_required(tmp_path):
    path = tmp_path / "chemistry.json"
    path.write_text(json.dumps({"schema": "gpuwm-hex.chemistry/v1", "cmaq": {}}))
    with pytest.raises(ValueError, match="total_ozone"):
        load_config(path)


def test_one_mode_per_config(tmp_path):
    path = tmp_path / "chemistry.json"
    path.write_text(json.dumps({"schema": "gpuwm-hex.chemistry/v1", "cmaq": {}, "micm": {}}))
    with pytest.raises(ValueError, match="'micm', 'cmaq'"):
        load_config(path)


def test_the_defaults_leave_the_mode_to_choose_the_fixes(tmp_path):
    path = config(tmp_path, keep_clock=False)
    _mech, _rows, settings = chem_cmaq_hex.load(path, json.loads(path.read_text()))
    assert [settings[k] for k in chem_cmaq_hex.FIXES] == [False, None, None, None]
