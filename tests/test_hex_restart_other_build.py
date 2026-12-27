"""``--restart-other-build``: only the build-only identity entries are relaxed, and only when asked (CPU)."""
from __future__ import annotations

import argparse
import dataclasses

import pytest

from woof.hex import older_settings, other_build
from woof.quirk_corrections import RESUME_KEPT_KEYS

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



def _start(route, land):
    """One small run's sealed mapping: ``route`` batch, five (a table suite) or generic; ``land`` as the driver hands it."""
    from datetime import datetime
    import numpy as np

    n, soil = 3, 9 if route == "five" else 4
    f = lambda value: np.full(n, value, np.float32)  # noqa: E731
    values = {
        "n_levels": 12, "n_columns": n, "dt": 60.0, "radiation_seconds": 1800.0, "surface_pbl_seconds": 60.0,
        "cumulus_seconds": 60.0, "cumulus_scheme": "gf", "microphysics_scheme": "wsm6",
        "start_time": datetime(2026, 10, 13, 12), "p_top_pa": 2500.0, "dx_m": 12000.0, "gf_ishallow": 1,
        "wsm6_hail_opt": 0, "latitude_deg": f(38), "longitude_deg": f(-100), "terrain_height_m": f(300),
        "landmask": f(1), "xland": f(1), "vegfra": f(40), "tsk": f(295), "tmn": f(287), "xice": f(0), "snow": f(0),
        "snow_depth": f(0), "ivgtyp": np.full(n, 10, np.int32), "isltyp": np.full(n, 6, np.int32),
        "soil_temperature": np.full((soil, n), 290, np.float32), "soil_moisture": np.full((soil, n), 0.25, np.float32),
        "dx_column_m": f(12000), "z_interface_nominal_m": np.linspace(0.0, 20000.0, 13),
        "physics_mode": "correct", "physics_correct_skip": ()}
    if route == "batch":
        values.update(xice_threshold=0.02, shdmax=f(60))
    else:
        noah = route == "generic"
        values.update(
            fractional_seaice=None if noah else 0, orographic_statistics=None, radiation_scheme="rrtmg_legacy",
            surface_layer_scheme="sfclay" if noah else "mynn", land_surface_scheme="noah" if noah else "ruc",
            pbl_scheme="ysu" if noah else "mynn", drag_scheme="none" if noah else "off")
    if route == "generic":
        values["physics"] = {"mp_physics": 6, "ra_lw_physics": 4, "ra_sw_physics": 4, "sf_sfclay_physics": 1,
                             "sf_surface_physics": 2, "bl_pbl_physics": 1}
    if land:
        values.update(shdmax=f(60), shdmin=f(10), snoalb=f(0.6), sfc_albbck=f(0.2), snowc=f(0), lai=f(1))
    return values


def _seal(route, values):
    from woof.hex import cuda_arwen_physics_v841 as arwen, cuda_suite_physics_v841 as suite
    return (arwen.SealedArwenConstructorV841 if route == "batch" else suite.SealedSuiteConstructorV841).from_mapping(values)


@pytest.mark.parametrize("route,written", [
    ("batch", "321d32a27b771b9cc66611cf26c7ee47cd51cb6007cfc231bac70d6feaee5d02"),
    ("five", "23ed353db191e4211ef96bdbd6eafe5fb5a2a6ec325cf8f120e79533e4fd359e"),
    ("generic", "e221ff64ab7b6698a396f7ad646a210727009a09364fe7320e3790f70b562764")])
def test_a_constructor_knows_the_digest_a_build_before_1_2_13_gave_the_same_run(route, written):
    """``written`` is that build's own digest of ``_start(route, land=False)``."""
    now = _seal(route, _start(route, land=True))
    older = now.before_1_2_13()
    # the generic route names each correction, and that build lacked the kept ones too
    before = dict((digest, keys) for keys, digest, _ in getattr(older, "identities_before", ()))
    assert now.identity_sha256 != written and written in {older.identity_sha256, *before}
    assert route != "generic" or before[written] == RESUME_KEPT_KEYS
    assert older.before_1_2_13() is None and not {"snoalb", "sfc_albbck", "lai"} & set(older._values)
    if route == "generic":
        assert now.physics["swint_opt"] == 1 and "swint_opt" not in older.physics
        assert not set(older_settings.later_keys()) & set(older.physics)
    else:
        assert older.arwen_kwargs()["settings_before_1_2_13"] and "settings_before_1_2_13" not in now.arwen_kwargs()


def test_a_named_swint_opt_stays_in_the_older_form():
    values = _start("generic", land=True)
    values["physics"]["swint_opt"] = 1
    assert _seal("generic", values).before_1_2_13().physics["swint_opt"] == 1


def test_an_exact_constructor_differs_from_the_older_one_in_the_land_fields_alone():
    values = {**_start("batch", land=True), "physics_mode": "exact"}
    older = _seal("batch", values).before_1_2_13()
    plain = {**_start("batch", land=False), "physics_mode": "exact"}
    assert older.identity_sha256 == _seal("batch", plain).identity_sha256
    assert "settings_before_1_2_13" not in older.arwen_kwargs()


def test_a_default_that_a_suite_writes_since_1_2_13_does_not_refuse_an_older_checkpoint():
    """THE BREAKAGE THIS PREVENTS: ishallow = 0, the engine's default, refused every older rrfs_v2_tempo_candidate checkpoint."""
    then, now = _start("generic", land=False), _start("generic", land=True)
    for values in (then, now):
        values.update(gf_ishallow=0, cumulus_scheme=None)
    now["physics"]["ishallow"] = 0
    now, plain = _seal("generic", now), then["physics"].copy()
    unsaid = older_settings.constructor_of(now, _payload("x", physics_correct=["WB4"], physics=plain),
                                           {"physics_correct": ["WB4", "GF1"]})
    said = older_settings.constructor_of(now, _payload("x", physics_correct=["WB4"], physics={**plain, "ishallow": 0}),
                                         {"physics_correct": ["WB4", "GF1"]})
    assert unsaid.identity_sha256 == _seal("generic", then).before_1_2_13().identity_sha256
    assert "ishallow" not in unsaid.physics and said.physics["ishallow"] == 0


def _payload(digest, **words):
    return {"identity": {"constructor_identity_sha256": digest}, "seam": {"identity": words}}


def test_the_checkpoints_own_words_choose_the_older_form():
    now = _seal("batch", _start("batch", land=True))
    older, live = now.before_1_2_13(), {"physics_correct": ["WB4", "GF1", "TK1"]}
    pick = older_settings.constructor_of
    assert pick(now, _payload(older.identity_sha256, physics_correct=["WB4"]), live).identity_sha256 == older.identity_sha256
    assert pick(now, _payload(now.identity_sha256, **live), live) is None                    # this build's own
    assert pick(older, _payload(older.identity_sha256, physics_correct=["WB4"]), live) is None  # a rollback after the resume
    exact = _seal("batch", {**_start("batch", land=True), "physics_mode": "exact"})
    assert pick(exact, _payload(exact.before_1_2_13().identity_sha256), {}).older
    assert pick(exact, _payload("another"), {}) is None


@pytest.mark.parametrize("fails", [False, True])
def test_a_resume_keeps_the_older_settings_only_when_it_succeeds(fails, capsys):
    from types import SimpleNamespace
    from woof.config import RunConfig
    from woof.hex import cuda_arwen_physics_v841 as arwen
    own = _seal("batch", _start("batch", land=True))
    digest, words = own.before_1_2_13().identity_sha256, {"physics_correct": ["WB4"]}

    def seam(on):
        return SimpleNamespace(_identity={"physics_correct": ["WB4", "GF1"]} if on else words,
                               _cfg=RunConfig(nx=3, ny=1, nz=12, dx=12e3, dy=12e3, ztop=2e4, dt=60.0, run_seconds=0.0,
                                              cu_physics=3, cumulus_dry_mass_coupling=on))

    class Backend:
        _settings_of = arwen.PersistentTwoPhaseCudaPhysicsBackendV841._settings_of
        _say_older = arwen.PersistentTwoPhaseCudaPhysicsBackendV841._say_older
        _constructor, _seam, _correct_mode_receipt = own, seam(True), {"applied": ["WB4", "GF1"]}

    backend = Backend()
    older_settings.say.cache_clear()
    try:
        with backend._settings_of(_payload(digest, **words)):
            assert backend._constructor.identity_sha256 == digest
            if fails:
                raise ValueError("refused")
            backend._seam = seam(False)
    except ValueError:
        assert backend._constructor is own and capsys.readouterr().out == ""
        return
    said = capsys.readouterr().out
    assert backend._constructor.older and said.count("\n") == 1
    assert "land values it started with" in said and "cumulus_dry_mass_coupling off" in said
    assert backend._correct_mode_receipt["applied"] == ["WB4"]


def test_the_engine_seams_older_settings_are_the_corrections_of_before():
    from woof import correct_mode
    now = correct_mode.resolve("correct", ())
    before, settings = correct_mode.before_1_2_13(now)
    assert set(now.applied) - set(before.applied) == set(correct_mode.FINDINGS_OF_1_2_13)
    assert {key for key, on in now.settings.items() if on and not settings[key]} == set(correct_mode.KEYS_OF_1_2_13)
    assert set(before.receipt()["keys"]) == {key for key, on in settings.items() if on}


@pytest.mark.parametrize("named", [{}, {"swint_opt": 1, "solar_generation": "wrf_461"}])
def test_the_generic_seam_runs_the_older_settings_and_not_only_names_them(named, monkeypatch):
    """THE BREAKAGE THIS PREVENTS: each is on by default, so a selection without them resumed under this build's sun and
    corrections while the checkpoint's identity said they were off."""
    from woof.core import mpas_column_suite as engine
    from woof.correct_mode import KEYS_OF_1_2_13
    values = _start("generic", land=True)
    values["physics"].update(named)
    own, seen = _seal("generic", values), []

    class Stop(Exception):
        pass

    def stop(cfg, *_):
        seen.append(cfg)
        raise Stop
    kwargs = [own._generic_kwargs(), own.before_1_2_13()._generic_kwargs()]
    monkeypatch.setattr(engine, "_plan_from_config", stop)
    for words in kwargs:
        with pytest.raises(Stop):
            engine.run_mpas_column_physics(**words)
    now, older = seen
    assert all(getattr(now, key) for key in KEYS_OF_1_2_13) and not any(getattr(older, key) for key in KEYS_OF_1_2_13)
    assert (older.swint_opt, older.solar_generation) == tuple(named.values() or (0, "wrf_480"))
    now = dataclasses.replace(now, solar_generation="almanac")   # the default outside strict numerics
    said = " ".join(older_settings.kept(now, older, land=False))
    assert named or ("swint_opt = 0" in said and "solar_generation = wrf_480" in said)


def test_a_refusal_names_the_settings_and_the_convection_scheme(monkeypatch):
    monkeypatch.setenv(other_build.ENV, "1")
    settings = other_build.other_settings({"cumulus_scheme": None, "dt": 60.0}, {"cumulus_scheme": "gf", "dt": 60.0})
    with pytest.raises(ValueError, match="cumulus_scheme was None and is 'gf'.*config_convection_scheme"):
        other_build.admit({**THERE, "constructor_identity_sha256": "x"}, HERE, physics_mode="correct", settings=settings)
    assert other_build.other_settings({"physics": {"a": 1}}, {"physics": {"a": 1}}) == ""


# --- the fast path of the run that wrote the checkpoint (woof.hex.restart_fast_path) ---

def _checkpoint(folder, words=None, *, form=()):
    import pickle
    from woof.hex import checkpoint_io, restart_fast_path
    folder.mkdir()
    path, payload = folder / "checkpoint.pkl", {"schema": "s", **dict.fromkeys(form, 1), "step": 3, "state": b"x" * 99}
    if words is None:   # an older release: no switches in the file
        path.write_bytes(pickle.dumps(payload, protocol=5))
        return path
    with pytest.MonkeyPatch.context() as patch:
        for name in restart_fast_path.WORDS:
            patch.delenv(name, raising=False)
        for name, value in words.items():
            patch.setenv(name, value)
        checkpoint_io.write_checkpoint(path, payload)
    return path


def _resumed(path, suite="arwen_mpas_column", **env):
    from woof.hex import restart_fast_path, turbo_controls
    changed = restart_fast_path.follow(path, suite, env)
    turbo_controls.apply_fast_default(suite, env)
    return changed, env


def test_a_checkpoint_without_the_fast_path_goes_on_without_it_and_says_so(tmp_path, capsys):
    from woof.hex.turbo_controls import FAST_DEFAULT
    fast = dict(FAST_DEFAULT)
    for name, path in (("older", _checkpoint(tmp_path / "older")),
                       ("held off", _checkpoint(tmp_path / "off", {"WOOF_HEX_FAST_DEFAULT": "0"}))):
        changed, env = _resumed(path)
        said = capsys.readouterr().err
        assert changed and not set(fast) & set(env), name
        assert "without the 32-bit fast path" in said and "--fast on" in said, name


def test_a_checkpoint_of_todays_default_takes_todays_default_without_a_word(tmp_path, capsys):
    from woof.hex.turbo_controls import FAST_DEFAULT
    here = _checkpoint(tmp_path / "here", {**dict(FAST_DEFAULT), "WOOF_HEX_FAST_GFS_FOLD": "0"})
    for path in (here, _checkpoint(tmp_path / "upstream", form=("any_count",))):
        changed, env = _resumed(path)
        assert not changed and dict(FAST_DEFAULT).items() <= env.items()
    assert _resumed(here)[1]["WOOF_HEX_FAST_GFS_FOLD"] == "0", "a part switched off by name stays off"
    assert capsys.readouterr().err == ""


def test_an_older_gfs_v17_checkpoint_keeps_that_suites_earlier_fast_path(tmp_path):
    changed, env = _resumed(_checkpoint(tmp_path / "gfs"), "gfs_v17")
    assert changed and env["GPUWM_FWD_SPEED"] == "1" and env["WOOF_BINARY32"] == "0"
    # 0 would turn the engine's repairs on, which that run did not have; nor does a process the door starts add the word
    from woof.hex.turbo_controls import apply_fwd_speed_engine_words
    assert apply_fwd_speed_engine_words(env) == () and "WOOF_FAST_DEFAULTS" not in env


@pytest.mark.parametrize("held", [{"WOOF_HEX_FAST_DEFAULT": "0"}, {"GPUWM_FWD_SPEED": "0"}])
def test_the_engine_word_at_0_is_the_same_as_unset_in_a_run_without_the_fast_path(tmp_path, held, monkeypatch):
    """0 kept WOOF-ArWen's door repairs on (Thompson, MYNN, RUC), so the run had other physics than one without it."""
    from woof.core import thompson_closed
    from woof.hex import turbo_controls
    env = {**held, "WOOF_FAST_DEFAULTS": "0"}
    assert not turbo_controls.apply_fast_default("arwen_mpas_column", env) and env == held
    changed, env = _resumed(_checkpoint(tmp_path / "older"), WOOF_FAST_DEFAULTS="0")
    assert changed and "WOOF_FAST_DEFAULTS" not in env
    monkeypatch.delenv("WOOF_FAST_DEFAULTS", raising=False)
    assert not thompson_closed.door_fix_holds()


@pytest.mark.parametrize("env", [{"GPUWM_FWD_SPEED": "1"}, {"WOOF_HEX_FAST_DEFAULT": "0"}, {"GPUWM_NUMERICS": "strict"}])
def test_what_the_user_sets_for_the_resumed_run_wins(tmp_path, env, capsys):
    from woof.hex import restart_fast_path
    path = _checkpoint(tmp_path / "older")
    assert _resumed(path, **env) == (False, env)
    assert restart_fast_path.follow(path, None, {}, asked="on") is False
    assert capsys.readouterr().err == ""


def test_the_command_record_beside_a_checkpoint_says_its_switches(tmp_path):
    import json
    path = _checkpoint(tmp_path / "run")
    (path.parent / "forecast-request.json").write_text(json.dumps({"environment": {"GPUWM_FWD_SPEED": "1",
                                                                                   "WOOF_BINARY32": "0"}}))
    changed, env = _resumed(path)
    assert changed and env["GPUWM_FWD_SPEED"] == "1" and env["WOOF_BINARY32"] == "0"


@pytest.mark.parametrize("names,digest,goes_on", [
    (("engine-1", "engine-2"), "c", True), (("engine-1", "engine-2"), "x", False),
    (("mynn-ruc-gsl", "engine-2"), "c", False), (("engine-1", "column-2"), "c", False)])
def test_a_profile_whose_description_alone_changed_goes_on(names, digest, goes_on, monkeypatch):
    monkeypatch.setenv(other_build.ENV, "1")
    then = {**THERE, "profile": names[0], "constructor_identity_sha256": "c"}
    now = {**HERE, "profile": names[1], "constructor_identity_sha256": digest}
    if goes_on:
        other_build.admit(then, now, physics_mode="correct")
        with pytest.raises(ValueError, match="Exact mode promises word equality"):
            other_build.admit(then, now, physics_mode="exact")
        now = {**then, "profile": names[1]}     # the same build: another suite, not another wording
    with pytest.raises(ValueError, match="differs from this run in .*profile"):
        other_build.admit(then, now, physics_mode="correct")


def test_a_refusal_over_rucs_snow_names_the_word_that_brings_the_old_one():
    said = other_build.other_settings({"physics": {}}, {"physics": {"ruc_snow": "wrf_45"}})
    assert "WOOF_HEX_RUC_SNOW=ruclsm" in said
    slots = other_build.other_settings({"cumulus_scheme": None, "gf_ishallow": 0},
                                       {"physics": {"ruc_snow": "wrf_45", "cu_physics": 0, "km_opt": 1}})
    assert "WOOF_HEX_RUC_SNOW=ruclsm" in slots and "differ" not in slots and "convection" not in slots


def test_a_repair_without_a_setting_is_named(monkeypatch, capsys):
    """THE BREAKAGE THIS PREVENTS: an older forecast went on with a repaired microphysics and the note said it kept its settings."""
    from types import SimpleNamespace as Cfg
    from woof import physics_repairs
    from woof.core import kernels, preflight
    import woof.kernel_prewarm as prewarm
    monkeypatch.setattr(prewarm, "single_domain_experiment", lambda cfg: cfg)
    monkeypatch.setattr(preflight, "physics_kernel_modules", lambda cfg: cfg.units)
    monkeypatch.setattr(physics_repairs, "repairs_on", lambda: True)
    assert {name for name, _ in physics_repairs._NAMES if not any(unit.startswith(name) for unit in kernels._REPAIRED_UNITS)} == set()
    line = physics_repairs.changed_line(Cfg(units={"wsm6", "noah", "ysu", "lbc_state"}))
    assert "1.2.13's Noah land surface, WSM6 microphysics:" in line
    assert physics_repairs.changed_line(Cfg(units={"ysu", "lbc_state"})) == ""
    older_settings.say.cache_clear()
    older_settings.say((), line)
    assert "goes on with 1.2.13's Noah" in capsys.readouterr().out
    monkeypatch.setattr(physics_repairs, "repairs_on", lambda: False)
    assert physics_repairs.changed_line(Cfg(units={"wsm6"})) == ""
    monkeypatch.setattr(physics_repairs, "exact_words", lambda: True)      # an exact run's edges changed
    assert "water vapour alone" in physics_repairs.changed_line(Cfg(units={"wsm6"}, specified=True, nested=False))
    assert physics_repairs.changed_line(Cfg(units={"wsm6"}, specified=False, nested=False)) == ""


def test_a_region_from_an_older_checkpoint_keeps_how_its_scalars_moved(tmp_path, capsys):
    """THE BREAKAGE THIS PREVENTS: the outer rings took 1.2.13's limited step from the first step on, without a word."""
    from woof.hex import restart_fast_path as path_of
    older, here = _checkpoint(tmp_path / "older"), _checkpoint(tmp_path / "here", {})
    env = {}
    assert path_of.follow_region(older, True, env) == dict.fromkeys(path_of.REGION_WORDS, "0") == env
    assert "WOOF_HEX_MPAS_LT1=0" in capsys.readouterr().err
    for path, regional in ((older, False), (here, True), (_checkpoint(tmp_path / "upstream", form=("any_count",)), True)):
        assert path_of.follow_region(path, regional, {}) == {}
    # the continued run's own checkpoint says it, and what the user sets wins
    second = tmp_path / "second"
    with pytest.MonkeyPatch.context() as patch:
        for name, value in env.items():
            patch.setenv(name, value)
        from woof.hex import checkpoint_io
        second.mkdir()
        checkpoint_io.write_checkpoint(second / "c.pkl", {"step": 4})
    assert path_of.follow_region(second / "c.pkl", True, {}) == env
    assert path_of.follow_region(older, True, {"WOOF_HEX_MPAS_LT1": "1"}) == {"WOOF_HEX_SCALAR_SUBSTEP": "0"}
    capsys.readouterr()
    path_of.say_edges(older, ["lbc_qi", "lbc_qs"], [])
    assert "qi, qs enter as zero" in capsys.readouterr().err
    path_of.say_edges(second / "c.pkl", ["lbc_qi"], [])
    path_of.say_edges(older, [], [])
    assert capsys.readouterr().err == ""


def test_an_older_gfs_v17_checkpoint_keeps_its_suites_settings_and_names_what_has_none(tmp_path, capsys):
    """THE BREAKAGE THIS PREVENTS: its radiation changed at the first step after the resume, without a word."""
    from woof.hex import checkpoint_io, restart_fast_path as path_of
    names = path_of.SUITE_WORDS["gfs_v17"]
    older, here = _checkpoint(tmp_path / "older"), _checkpoint(tmp_path / "here", {})
    env = {}
    assert path_of.follow_suite(older, "gfs_v17", env) == dict.fromkeys(names, "0") == env
    said = capsys.readouterr().err
    assert all(f"{name}=0" in said for name in names) and "These have none and are 1.2.13's: the land's" in said
    # another suite, today's checkpoint and a new forecast are left alone
    for path, suite in ((older, "arwen_mpas_column"), (here, "gfs_v17"), (None, "gfs_v17"), (older, None)):
        left = {}
        assert path_of.follow_suite(path, suite, left) == {} == left
    assert capsys.readouterr().err == ""
    # the continued run's own checkpoint says it, and what the user sets wins
    second = tmp_path / "second"
    with pytest.MonkeyPatch.context() as patch:
        for name, value in env.items():
            patch.setenv(name, value)
        second.mkdir()
        checkpoint_io.write_checkpoint(second / "c.pkl", {"step": 4})
    assert path_of.follow_suite(second / "c.pkl", "gfs_v17", {}) == env
    said = capsys.readouterr().err
    assert "keeps the gfs_v17 settings" in said and "These have none" not in said
    assert names[0] not in path_of.follow_suite(older, "gfs_v17", {names[0]: "8"})
