"""The five correction names that changed their meaning (woof.hex.mpasphys.finding_names): skip lists and old records."""
import pytest

from woof.hex import correct_mode
from woof.hex.mpasphys import driver_v842 as v842
from woof.hex.mpasphys import finding_names as fn
from woof.hex.mpasphys.rrfs import driver_rrfs as rrfs

DECK = "&physics\n config_physics_suite='{}'\n/\n"


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    monkeypatch.setattr(fn, "_told", set())


def test_each_name_has_one_plain_line():
    assert fn.RENAMED == {"IN7": "FQ34", "RP9": "FQ35", "RP10": "FQ36", "RP11": "FQ37", "RP12": "FQ38"}
    assert fn.meaning_line("RP9") == "RP9 now means the sun's mean solar time; the fork's former RP9 is FQ35"


def test_the_door_says_it_once(capsys):
    correct_mode.validate("correct", ("RP9",))
    correct_mode.validate("correct", ("RP9",))
    assert capsys.readouterr().err.splitlines() == [fn.meaning_line("RP9")]
    correct_mode.validate("correct", ("FQ35",))
    assert capsys.readouterr().err == ""


@pytest.mark.parametrize("resolve,suite", [(v842.resolve_namelist, "convection_permitting"),
                                           (rrfs.resolve_namelist, "convection_permitting")])
def test_a_skip_leaves_out_what_the_name_means_now(resolve, suite, capsys):
    plain = resolve(DECK.format(suite), default_backend="hex-cuda", physics_mode="correct")
    skipped = resolve(DECK.format(suite), default_backend="hex-cuda", physics_mode="correct", correct_skip=("RP12",))
    assert set(plain.corrections) - set(skipped.corrections) == {"RP12"}
    assert fn.meaning_line("RP12") in capsys.readouterr().err


OLD = {"corrections": ["FQ3", "OB1", "RP1", "RP9"], "correct_skip": ["RP12"],
       "correct_mode": {"applied": ["FQ3", "OB1", "RP1", "RP9"], "skipped": ["RP12"],
                        "gaps": [{"finding": "RP11", "breakage": "x"}]}}


def test_a_record_of_an_older_fork_build_is_read_with_its_own_meaning():
    new = fn.in_new_names(OLD)
    assert new["corrections"] == ["FQ3", "FQ35", "OB1", "RP1"] and new["correct_skip"] == ["FQ38"]
    assert new["correct_mode"]["applied"] == ["FQ3", "FQ35", "OB1", "RP1"]
    assert new["correct_mode"]["gaps"][0]["finding"] == "FQ37"
    assert OLD["corrections"][-1] == "RP9"                       # the record itself is not changed


def test_a_record_of_this_build_or_of_upstream_keeps_its_names():
    assert fn.in_new_names(OLD, fn.NAMING) == OLD
    upstream = {"corrections": ["PB1", "RP9", "WB8"]}
    assert fn.in_new_names(upstream) == upstream


def test_a_record_that_does_not_say_who_wrote_it_is_refused_by_name():
    with pytest.raises(fn.OldFindingRecord, match="RP9 now means the sun's mean solar time"):
        fn.in_new_names({"corrections": ["RP1", "RP9"]})


def test_a_resume_with_other_corrections_says_so_and_exact_mode_refuses(capsys):
    from woof.hex.mpasphys.checkpoint_v842 import announce_corrections
    announce_corrections(["PB1", "RP1"], ["RP1", "PB1"], exact=False)
    announce_corrections([], [], exact=True)
    assert capsys.readouterr().out == ""
    announce_corrections(["FQ2", "RP1"], ["PB1", "RP1"], exact=False)
    said = capsys.readouterr().out
    assert "WARNING THIS RESUME CHANGES THE PHYSICS" in said and "on from here:  PB1" in said and "off from here: FQ2" in said
    with pytest.raises(ValueError, match="exact mode takes none.*FQ2"):
        announce_corrections(["FQ2"], [], exact=True)
