"""WRF v4.8 TEMPO at the WRF namelist door: mp_physics = 88 with tempo_aerosolaware / tempo_hailaware.

Breakages these prevent:
* a stock WRF 4.8 namelist that picks TEMPO being refused ("no ratified woof mapping"), or running a TEMPO
  generation WRF does not compile (woof's default v3.2.5) instead of WRF 4.8.1's tempo_v3.0.5;
* WRF's defaults (both switches 0) being replaced by woof's aerosol- and hail-aware TEMPO;
* the switches being refused by name, or accepted (and recorded) under a scheme that never reads them;
* mp_physics = 88 counted as a substitution: it is the scheme, generation and switches wrf.exe runs.
"""
import pytest

from woof.config import RunConfig, validate_run_config
from woof.experiment import load_experiment
from woof.namelist_import import import_namelists

from test_namelist_import import INPUT_TEXT, _pair
from woof import wrf_exact as _wrf_exact

# A strict-numerics process resolves the import to exact mode, which refuses a switch off by name.
_STRICT = pytest.mark.skipif(_wrf_exact.ENABLED, reason="exact mode refuses tempo switches off (tested below)")


def _import(tmp_path, extra="", mp="88, 88"):
    inp = INPUT_TEXT.replace("mp_physics = 10, 10", f"mp_physics = {mp}").replace(
        "&physics\n", "&physics\n" + extra)
    text, report = import_namelists(*_pair(tmp_path, inp=inp))
    out = tmp_path / "tempo.toml"
    out.write_text(text, encoding="utf-8")
    return text, report, load_experiment(out).root.run


@_STRICT
def test_mp88_maps_to_tempo_v305_with_wrf_defaults(tmp_path):
    text, report, cfg = _import(tmp_path)
    assert cfg.mp_physics == 900 and cfg.tempo_version == "v3.0.5"
    assert cfg.tempo_aerosolaware is False and cfg.tempo_hailaware is False
    assert cfg.tempo_surface_emission_before is True
    assert not any(item.key == "mp_physics" for item in report.substitutions)


@pytest.mark.parametrize("aero,hail", [pytest.param(1, 0, marks=_STRICT), pytest.param(0, 1, marks=_STRICT), (1, 1)])
def test_mp88_switches_follow_the_namelist(tmp_path, aero, hail):
    _, _, cfg = _import(tmp_path, f" tempo_aerosolaware = {aero},\n tempo_hailaware = {hail},\n")
    assert (cfg.tempo_aerosolaware, cfg.tempo_hailaware) == (bool(aero), bool(hail))


def test_switch_out_of_range_is_refused(tmp_path):
    with pytest.raises(ValueError, match="tempo_hailaware"):
        _import(tmp_path, " tempo_hailaware = 2,\n")


def test_switches_drop_under_another_scheme(tmp_path):
    text, report, cfg = _import(tmp_path, " tempo_aerosolaware = 1,\n", mp="10, 10")
    assert cfg.mp_physics == 10 and "tempo_aerosolaware" not in text
    assert any(row.key == "tempo_aerosolaware" for row in report.dropped)


def test_runconfig_defaults_unchanged_and_switches_need_tempo():
    tiny = dict(nx=8, ny=8, nz=10, dx=3000.0, dy=3000.0, ztop=20000.0, dt=18.0, run_seconds=0.0, moist=True)
    cfg = RunConfig(**tiny, mp_physics=900)
    assert cfg.tempo_aerosolaware is True and cfg.tempo_hailaware is True and cfg.tempo_version == "v3.2.5"
    validate_run_config(RunConfig(**tiny, mp_physics=900, tempo_aerosolaware=False, tempo_hailaware=False))
    with pytest.raises(ValueError, match="tempo_hailaware"):
        validate_run_config(RunConfig(**tiny, mp_physics=28, tempo_hailaware=False))


def test_exact_mode_refuses_the_switches_wrf_runs_through_undefined_behaviour(monkeypatch):
    from woof import correct_mode
    from woof.config import refuse_wrf48_exact, ConfigurationRefused
    tiny = dict(nx=8, ny=8, nz=10, dx=3000.0, dy=3000.0, ztop=20000.0, dt=18.0, run_seconds=0.0, moist=True)
    off = RunConfig(**tiny, mp_physics=900, tempo_version="v3.0.5", tempo_aerosolaware=False,
                    tempo_hailaware=True)
    on = RunConfig(**tiny, mp_physics=900, tempo_version="v3.0.5")
    monkeypatch.setenv(correct_mode.EXACT_RUN_ENV, "1")
    with pytest.raises(ConfigurationRefused, match="undefined behaviour"):
        refuse_wrf48_exact(off)
    refuse_wrf48_exact(on)
    monkeypatch.setenv(correct_mode.EXACT_RUN_ENV, "0")
    refuse_wrf48_exact(off)
