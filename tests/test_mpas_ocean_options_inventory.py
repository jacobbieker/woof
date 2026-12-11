"""The MPAS-Ocean option inventories (v8.4.2 and E3SM v3.2.0), their status column, the source-diff manifest
and the by-name refusal of the options v8.4.2 silently ignores (plan P0, decision D10).

THE BREAKAGES THESE PREVENT
---------------------------
1. An option with no status, or a G option nothing in the port reads: every option carries one of G/U/P/M/E/W, and
   every G option appears in woof/hex/mpas_ocean/*.py.
2. A lane inventory that drifts from its Registry: the counts and Registry SHA-256s are pinned.
3. A silent no-op: correct mode refuses CVMix tidal mixing and double diffusion by name; exact mode keeps the
   upstream no-op; the other options the port does not read are refused in both modes.
4. A source-diff manifest that mislabels a routine: the classifier and the routine splitter are unit-tested.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import re
import sys
from pathlib import Path

import pytest

from woof.hex.errors import ConfigurationRefusal
from woof.hex.mpas_ocean import cvmix_v842, pgrad_hmix_v842, split_step_v842

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "woof" / "hex" / "mpas_ocean" / "data"
sys.path.insert(0, str(ROOT / "tools"))
import mpas_ocean_option_status as status  # noqa: E402
import mpas_ocean_source_diff as source_diff  # noqa: E402


def _load(name: str) -> dict:
    return json.loads((DATA / name).read_text(encoding="utf-8"))


V842 = _load("registry-options.json")
E3SM = _load("registry-options-e3sm.json")


def test_inventory_counts_and_pins():
    assert V842["option_count"] == len(V842["options"]) == 248
    assert V842["pin"] == "f34984b2c89353cf31c235b08d3b4acd96b37bb3"
    assert V842["registry"]["sha256"].startswith("818ffa80")
    # the plan counted 388 by `config_` prefix; the Registry also declares configure_cvmix_kpp_minimum_OBL_under_sea_ice
    assert E3SM["option_count"] == len(E3SM["options"]) == 389
    assert E3SM["pin"] == "648b167b7f95267a159a9fdee25faf604c2bfc4f"
    assert E3SM["lane"] == "e3sm-v3.2.0"
    assert E3SM["registry"]["sha256"].startswith("3865d5dd")


def test_every_option_has_a_status():
    for inventory in (V842, E3SM):
        for option in inventory["options"]:
            assert option["status"] in status.STATUSES, option["name"]
    assert not [o for o in V842["options"] if o["status"] in ("E", "W")]


def test_status_columns_follow_the_tables():
    shared = {o["name"] for o in V842["options"]}
    for o in V842["options"]:
        assert (o["status"], o["note"]) == status.v842_status(o["name"])
    for o in E3SM["options"]:
        assert (o["status"], o["note"]) == status.e3sm_status(o["name"], shared)
        if o["name"] not in shared:
            assert o["status"] == "E"
    # a renamed option names an E3SM-only option
    only = {o["name"] for o in E3SM["options"]} - shared
    assert set(status.RENAMED) <= only


def test_every_gated_option_is_read_by_the_port():
    text = "\n".join(p.read_text(encoding="utf-8") for p in (ROOT / "woof/hex/mpas_ocean").glob("*.py"))
    unread = [o["name"] for o in V842["options"] if o["status"] == "G" and o["name"] not in text]
    assert not unread, unread


def test_refused_missing_options_are_refused():
    """The M options the notes call refused by name are refused."""
    refused = [o["name"] for o in V842["options"] if o["status"] == "M" and "refused by name" in o["note"]]
    assert "config_use_mom_del2_tensor" in refused and "config_use_tanh_visc" not in refused and "config_use_freq_filtered_thickness" not in refused
    for knob in refused:
        configs = {"config_time_integrator": "split_explicit", knob: True}
        if knob == "config_use_cvmix_tidal_mixing":
            continue
        with pytest.raises(ConfigurationRefusal, match=knob):
            if "tensor" in knob:
                pgrad_hmix_v842.refuse_hmix_tensor(knob == "config_use_mom_del2_tensor",
                                                   knob == "config_use_mom_del4_tensor")
            else:
                split_step_v842.check_config(configs, "r8", {})


@pytest.mark.parametrize("knob", sorted(cvmix_v842.NO_OP_OPTIONS))
def test_cvmix_no_ops_are_refused_in_correct_mode_only(knob):
    with pytest.raises(ConfigurationRefusal, match=knob):
        cvmix_v842.check_config({knob: True})  # correct mode is the default
    with pytest.raises(ConfigurationRefusal, match=knob):
        cvmix_v842.check_config({knob: True, "config_physics_mode": "correct"})
    cvmix_v842.check_config({knob: True, "config_physics_mode": "exact"})  # the upstream no-op
    cvmix_v842.check_config({knob: True, "woof_quirk_corrections": "none"})
    cvmix_v842.check_config({knob: False})


@pytest.mark.parametrize("knob,value", [("config_cvmix_prandtl_number", 2.0),
                                         ("config_cvmix_kpp_stop_OBL_search", 50.0)])
def test_unread_cvmix_parameters_are_refused(knob, value):
    with pytest.raises(ConfigurationRefusal, match=knob):
        cvmix_v842.check_config({"config_use_cvmix": True, knob: value})


def test_door_reads_the_status_column(capsys):
    from woof.hex.mpas_ocean import cli
    from woof.hex.mpas_model_door import _options, _status
    ns = argparse.Namespace(match="tidal", json=False, status=["M"], lane=None)
    assert _options(cli._ROW)(ns) == 0
    out = capsys.readouterr().out
    assert "[M]  config_use_cvmix_tidal_mixing" in out and "[G]" not in out
    ns = argparse.Namespace(match="tidal_forcing", json=True, status=["E"], lane="e3sm")
    assert _options(cli._ROW)(ns) == 0
    assert all(o["status"] == "E" for o in json.loads(capsys.readouterr().out))
    assert _status(cli._ROW)(argparse.Namespace()) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["status_counts"] == {k: [o["status"] for o in V842["options"]].count(k) for k in report["status_counts"]}
    assert report["lanes"]["e3sm"]["options"] == 389


def test_source_diff_manifest():
    m = _load("source-diff-v842-e3sm.json")
    assert m["v842"]["pin"] == V842["pin"] and m["e3sm"]["pin"] == E3SM["pin"]
    assert sum(m["file_counts"].values()) == len(m["files"])
    assert m["file_counts"]["identical"] > 0 and m["routine_counts"]["identical"] > 0
    for row in m["files"]:
        assert (row["status"] == "identical") == (row["v842_sha256"] == row["e3sm_sha256"])
    split = next(r for r in m["files"] if r["path"] == "mode_forward/mpas_ocn_time_integration_split.F")
    assert split["status"] == "different"


def test_classifier_and_routine_splitter():
    text = ("module m\ncontains\n   subroutine a(x)\n      x = 1 ! one\n   end subroutine a\n"
            "   real function f(y)\n      f = y\n   end function f\nend module m\n")
    assert list(source_diff.routines(text)) == ["a", "f"]
    assert source_diff.classify(text, text) == "identical"
    assert source_diff.classify(text, text.replace("! one", "! uno").replace("x = 1", "X  =  1")) == "comments_only"
    assert source_diff.classify(text, text.replace("x = 1", "x = 2")) == "different"
    assert source_diff.classify(text, None) == "only_v842" and source_diff.classify(None, text) == "only_e3sm"
    lit = 'subroutine a(x)\n call f("ABC")\nend subroutine a\n'
    assert source_diff.classify(lit, lit.replace("ABC", "abc")) == "different"
    assert source_diff.classify(lit, lit.replace("call f", "CALL  f")) == "comments_only"
    ra, rb = source_diff.routines(text), source_diff.routines(text.replace("f = y", "f = 2*y"))
    assert ra["a"] == rb["a"] and ra["f"] != rb["f"]
