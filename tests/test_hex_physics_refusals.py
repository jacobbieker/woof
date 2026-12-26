"""Hex R1 refuses, by name, every option it accepts but cannot honour.

Host only, deterministic (no GPU).  Each setting below passes the engine's
own validator once its companions are given (ifire=2 with sr_x/sr_y, MAV with
windfarm_ij, irrigation with irr_num_hours ...) and then nothing in hex reads
it, so the table's ``refused_settings`` block refuses it before that
validator, with the reason and the closest working alternative.  The options
that are admitted resolve to the same ``woof hex physics resolve`` output as
before (pinned by hash, recorded on the commit before this table row).
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json

import pytest

from generic_seam_marks import needs_generic_seam
from woof.hex import physics_suites as ps
from woof.hex.cli import main

# (overrides, knob, words of the reason, words of the alternative)
REFUSED = [
    ({"ifire": 1}, "ifire", "fire grid", "biomass_burn_opt"),
    ({"ifire": 2, "sr_x": 2, "sr_y": 2}, "ifire", "fire grid", "biomass_burn_opt"),
    ({"wind_farm_scheme": "fitch", "wind_farms": "farm.csv"}, "wind_farm_scheme",
     "--wind-farms", "--wind-farms"),
    ({"windturbines_spec": "ideal"}, "windturbines_spec", "no i/j", "windspec"),
    ({"windfarm_opt": 1}, "windfarm_opt", "namelist switch", "wind_farm_scheme=mav"),
    ({"sf_surf_irr_scheme": 2, "irr_num_hours": 4, "irr_ph": 1}, "irr_ph",
     "grid index", "irr_ph=0"),
    ({"sf_surf_irr_scheme": 2, "irr_num_hours": 4, "irr_ph": 2}, "irr_ph",
     "RANDOM_NUMBER", "irr_ph=0"),
    # options 1-3 run on R1 since woof.hex.arwen_lightning (tests/test_hex_arwen_lightning.py); 11 is refused
    ({"lightning_option": 11, "cu_physics": 3}, "lightning_option", "ktop_deep",
     "lightning_option=1, 2 or 3"),
]


@pytest.mark.parametrize("overrides,knob,reason,alternative", REFUSED,
                         ids=[f"{item[1]}-{i}" for i, item in enumerate(REFUSED)])
def test_each_silent_no_op_is_refused_by_name(overrides, knob, reason, alternative):
    with pytest.raises(ps.PhysicsSelectionRefusal) as caught:
        ps.resolve_physics("rrfs_v2_dev", overrides)
    mine = [item for item in caught.value.refusals if item.knob == knob]
    assert mine, [item.line() for item in caught.value.refusals]
    assert reason in mine[0].reason
    assert alternative in mine[0].follow_up
    # the table's reason, not the engine validator's incidental one
    assert "WOOF itself refuses" not in mine[0].reason


def test_off_values_are_not_refused():
    for overrides in ({"ifire": 0}, {"slope_rad": 0, "topo_shading": 0}, {"lightning_option": 0},
                      {"sf_surf_irr_scheme": 0}, {"irr_ph": 0},
                      {"windturbines_spec": "none"},
                      {"windfarm_opt": 0}, {"wind_farm_scheme": "off"},
                      {"wind_farm_scheme": "fitch_wrf", "wind_farms": "off"},
                      # placed on the mesh's columns since 6.7 (woof.hex.wind_farm)
                      {"wind_farm_scheme": "mav", "windfarm_ij": 2, "wind_farms": "f.txt"},
                      {"windturbines_spec": "windspec.txt"}):
        try:
            ps.resolve_physics(None, overrides)
        except ps.PhysicsSelectionRefusal as refusal:
            assert not any(item.knob in ps.load_table()["refused_settings"]["settings"]
                           for item in refusal.refusals), overrides


@needs_generic_seam
def test_cld_fraction_thompson_is_admitted_as_icloud_3():
    resolved = ps.resolve_physics(None, {"config_radt_cld_scheme": "cld_fraction_thompson"})
    assert resolved.seam == "engine"
    assert resolved.engine_physics["icloud"] == 3
    assert ps.resolve_physics(None, {"icloud": 3}).engine_physics == resolved.engine_physics
    # no stale text survives in the table
    assert "admits icloud 0 or 1" not in json.dumps(ps.load_table().get("options", {}), default=str)


def test_cld_fraction_thompson_stays_paired_off_mynn():
    with pytest.raises(ps.PhysicsSelectionRefusal) as caught:
        ps.resolve_physics(None, {"config_pbl_scheme": "bl_mynn",
                                  "config_radt_cld_scheme": "cld_fraction_thompson"})
    assert any(item.knob == "config_radt_cld_scheme" for item in caught.value.refusals)


def _resolve_output(args):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        assert main(["physics", "resolve", *args]) == 0
    return hashlib.sha256(out.getvalue().encode()).hexdigest()[:16]


#: sha256[:16] of ``woof hex physics resolve ARGS`` stdout recorded on origin/main
#: (2bd55d9a2), before refused_settings existed.
ADMITTED = [
    # 40b35ac79 (MYNN qsat_blend pole guards, then RP8, RP9 since the 1.1.7 sync) added it to the
    # default suite's corrections_applied; re-recorded from 214ec49ca59cf16d.  Nothing else moved.
    # Re-recorded from a9ad2bdd717af479: the 1.1.7 sync renumbered the fork's qsat_blend guard
    # RP8 -> RP9 (upstream took RP8 for the BouLac sign, active only at config_mynn_mixlength = 1;
    # driver_v842.py) and d79449e2f reworded the RP3 gap owner "p18-seaice" -> "hex sea-ice port
    # (seaice slot)".  Putting both back reproduces a9ad2bdd717af479 byte for byte.
    # Re-recorded from 48966f4a26b4c702: the default suite's corrections_applied gained WB1 (Thompson cloud
    # sedimentation, 1.2.10 sync, #1508) and OB1 (t_Efrw/t_Efsw index clamp, #1499), both on by default in
    # correct mode.  Removing those two lines reproduces the old digest.
    # Re-recorded from 7ebcd5b31998d4e5 at the 1.2.13 sync: the lists of corrections and gaps moved, nothing else
    # (WB8 took the place of FQ5 and FQ26, the qsat_blend guard is FQ35, and RP3's gap on sf_noah is closed).
    ([], "5e6c97d72011c0ca"),
    # Re-recorded from b2fa7a27c16f90d8: the GSL drag reads each cell's spacing by default, so "scale
    # awareness from one nominal dx per mesh" left the suite's differences.  Putting it back reproduces the old one.
    # Re-recorded from 5c5dd9a71d0018df at the 1.2.13 sync: its differences now name HRRR's RUC snow and
    # the monthly aerosol climatology.
    (["--physics-suite", "rrfs_v2_dev"], "793d4e7e35d0c051"),
    (["--physics", "ifire=0"], "761f1b8678879127"),
    # An add-on option, and a scheme the MPAS route has, keep the default suite, and resolve now says so (1.2.13 sync):
    # both print what a plain request prints.
    (["--physics", "slope_rad=0", "--physics", "topo_shading=0"], "5e6c97d72011c0ca"),
    (["--physics", "lightning_option=0"], "816e254d88bc4052"),
    (["--physics", "sf_surf_irr_scheme=0"], "de10baa119b675ce"),
    (["--physics", "windturbines_spec=none"], "06e6d38eb1693288"),
    (["--physics", "config_microp_scheme=mp_thompson"], "5e6c97d72011c0ca"),
    (["--physics", "wind_farm_scheme=off"], "ef15919734737cd9"),
]


#: Every override here reaches the engine's generic seam, which a CPU-only host
#: cannot plan (generic_seam_marks); the two suite-only rows run everywhere.
ADMITTED_PARAMS = [
    pytest.param(args, digest, id=" ".join(args) or "default",
                 marks=() if not args or args[0] == "--physics-suite" else needs_generic_seam)
    for args, digest in ADMITTED
]


@pytest.mark.parametrize("args,digest", ADMITTED_PARAMS)
def test_admitted_options_resolve_unchanged(args, digest):
    assert _resolve_output(args) == digest


def test_the_cli_refuses_a_named_setting(capsys):
    code = main(["physics", "resolve", "--physics", "ifire=1"])
    captured = capsys.readouterr()
    assert code != 0
    report = json.loads(captured.out)
    assert report["resolved"] is False
    assert [(item["option"], item["follow_up"]) for item in report["refusals"]] == [
        ("ifire", ps.load_table()["refused_settings"]["settings"]["ifire"]["follow_up"])]


def test_an_explicit_off_windfarm_opt_resolves():
    # CodeRabbit: windfarm_opt has no RunConfig field, so its off value must not
    # reach the engine path, which rejects unknown names.
    resolved = ps.resolve_physics(None, {"windfarm_opt": 0})
    assert resolved.seam in ("engine", "frozen")
    assert "windfarm_opt" not in resolved.settings
