"""``--restart-other-build``: only the build-only identity entries are relaxed, and only when asked (CPU)."""
from __future__ import annotations

import argparse

import pytest

from woof.hex import other_build

HERE = {"engine_version": "2", "engine_manifest": {"woof/config.py": "b"}, "selection": {"drag": "ysu"},
        "arwen_source_manifest": {"woof/config.py": "b"}, "adapter_contract_sha256": "same"}
THERE = {**HERE, "engine_version": "1", "engine_manifest": {"woof/config.py": "a"},
         "arwen_source_manifest": {"woof/config.py": "a"}}


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    for name in (other_build.ENV, "GPUWM_WRF_EXACT", "WOOF_WRF_EXACT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(other_build, "_history", [])


def test_without_the_option_the_refusal_names_the_files_and_the_option():
    with pytest.raises(ValueError, match="woof/config.py.*--restart-other-build goes on"):
        other_build.admit(THERE, HERE, physics_mode="correct")
    assert other_build.history() == []


def test_with_the_option_it_goes_on_says_so_once_and_records_both_builds(monkeypatch, capsys):
    monkeypatch.setenv(other_build.ENV, "1")
    other_build.admit(THERE, HERE, physics_mode="correct")
    other_build.admit(THERE, HERE, physics_mode="correct")
    out = capsys.readouterr().out
    assert out.count("another woof build wrote this checkpoint") == 1 and "woof/config.py" in out
    record, = other_build.history()
    assert record["written_by"]["engine_version"] == "1" and record["resumed_by"]["engine_version"] == "2"
    assert record["files"] == ["woof/config.py"]


@pytest.mark.parametrize("mode,env", [("exact", None), ("correct", "GPUWM_WRF_EXACT")])
def test_exact_mode_refuses_even_with_the_option(mode, env, monkeypatch):
    monkeypatch.setenv(other_build.ENV, "1")
    if env:
        monkeypatch.setenv(env, "1")
    with pytest.raises(ValueError, match="Exact mode promises word equality"):
        other_build.admit(THERE, HERE, physics_mode=mode)


@pytest.mark.parametrize("change", [{"selection": {"drag": "gsl"}}, {"profile": "other"},
                                    {"adapter_contract_sha256": "other"}, {"constructor_identity_sha256": "x"}])
def test_anything_else_that_differs_is_refused_even_with_the_option(change, monkeypatch):
    monkeypatch.setenv(other_build.ENV, "1")
    with pytest.raises(ValueError, match=f"differs from this run in {next(iter(change))}.*does not cover"):
        other_build.admit({**THERE, **change}, HERE, physics_mode="correct", contract=lambda identity: "not it")


def test_an_adapter_contract_that_differs_only_in_engine_digests_is_build_only(monkeypatch):
    monkeypatch.setenv(other_build.ENV, "1")
    then = {**THERE, "adapter_contract_sha256": "old"}
    other_build.admit(then, HERE, physics_mode="correct", contract=lambda identity: "old")


def test_the_contract_digest_follows_only_the_engine_digests():
    from woof.hex import cuda_arwen_physics_v841 as arwen
    this = {"arwen_commit": arwen.ARWEN_BUILD_COMMIT, "arwen_source_manifest": dict(arwen.ARWEN_SOURCE_MANIFEST),
            "glacier_composed_tu_sha256": arwen.ARWEN_GLACIER_COMPOSED_TU_SHA256}
    assert arwen.adapter_contract_of(this) == arwen.CUDA_ARWEN_PHYSICS_V841_CONTRACT_SHA256
    assert arwen.adapter_contract_of({**this, "arwen_commit": "older"}) != arwen.CUDA_ARWEN_PHYSICS_V841_CONTRACT_SHA256


def test_the_flag_reaches_child_processes_through_the_environment():
    parser = argparse.ArgumentParser()
    parser.add_argument(other_build.OPTION, action=other_build.Allow)
    assert parser.parse_args([]).restart_other_build is False
    import os
    assert other_build.ENV not in os.environ
    assert parser.parse_args([other_build.OPTION]).restart_other_build is True
    assert os.environ[other_build.ENV] == "1"


def test_a_run_without_the_flag_inherits_nothing_from_an_earlier_one_or_the_shell(monkeypatch):
    import os
    monkeypatch.setenv(other_build.ENV, "1")
    other_build.remember([{"files": []}])
    other_build.select(False)
    assert other_build.ENV not in os.environ and other_build.history() == []
    with pytest.raises(ValueError, match="--restart-other-build goes on"):
        other_build.admit(THERE, HERE, physics_mode="correct")


def test_a_recorded_numerics_mode_must_match_and_an_absent_one_is_said(capsys):
    other_build.check_numerics("fast", "fast")
    with pytest.raises(ValueError, match="ran fast numerics and this run is strict"):
        other_build.check_numerics("fast", "strict")
    other_build.check_numerics(None, "strict")
    assert "does not record its own numerics mode" in capsys.readouterr().out


def test_a_checkpoint_from_the_other_column_backend_names_the_setting():
    text = other_build.other_backend({"orographic_drag_spacing": "one"}, run_is_suite=False)
    assert "written on the column suite backend" in text and "--physics physics_cell_dx=false, give that again" in text
    text = other_build.other_backend({}, run_is_suite=True)
    assert "written on the column batch backend" in text and "give the same settings" in text
    assert "give that again" not in text


def test_a_different_physics_profile_names_the_setting(monkeypatch):
    with pytest.raises(ValueError, match="give the same ones.*physics_cell_dx=false, give that"):
        other_build.admit({**THERE, "profile": "a", "orographic_drag_spacing": "one"},
                          {**HERE, "profile": "b", "orographic_drag_spacing": "one"}, physics_mode="correct")

