"""``woof go`` on the hex model: ``[model] engine = "hex"`` (woof.go_hex).

Host-only: the engine switch, the stage map and the regional command a go TOML
makes (a dry-run plan golden), and the refusals that name what hex cannot run
yet.  The end-to-end run is tests/test_go_hex_smoke.py (a declared must-run gate).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from woof import cli
from woof import go_hex
from woof.config import MODEL_ENGINES, model_engine

REPO = Path(__file__).resolve().parents[1]

HEX_TOML = """\
[model]
engine = "hex"

[experiment]
name = "hexgo"
start_time = 2025-05-30T12:00:00
run_seconds = 7200.0

[projection]
map_proj = "lambert"
ref_lat = 39.5
ref_lon = -98.5
truelat1 = 30.0
truelat2 = 60.0
stand_lon = -98.5

[[domain]]
nx = 40
ny = 30
dx = 12000.0
history_interval_s = 1800.0
{domain_extra}
{shared}
[fetch]
source = "gfs"
cycle = "2025-05-30T12"
{tail}"""


def _write(tmp_path: Path, *, domain_extra: str = "", shared: str = "", tail: str = "",
           text: str | None = None) -> Path:
    path = tmp_path / "hexgo.toml"
    path.write_text(text if text is not None else
                    HEX_TOML.format(domain_extra=domain_extra, shared=shared, tail=tail))
    return path


def _args(*argv: str):
    return cli.build_parser().parse_args(["go", *argv])


# ---------------------------------------------------------------------------
# the engine key
# ---------------------------------------------------------------------------
def test_model_engine_defaults_to_wrf_and_reads_hex():
    assert MODEL_ENGINES == ("wrf", "hex")
    assert model_engine(None) == "wrf"
    assert model_engine({}) == "wrf"
    assert model_engine({"engine": "wrf"}) == "wrf"
    assert model_engine({"engine": "hex"}) == "hex"


@pytest.mark.parametrize("table,words", [
    ({"engine": "mpas"}, "must be one of"),
    ({"engine": 1}, "must be a string"),
    ({"engin": "hex"}, "has no key 'engin'"),
    ("hex", "must be a table"),
])
def test_model_engine_refuses_a_typo_by_name(table, words):
    with pytest.raises(ValueError, match=words):
        model_engine(table)


def test_every_shipped_config_stays_on_the_wrf_engine():
    """The default engine is WRF: no shipped TOML reaches the hex route."""

    configs = sorted((REPO / "configs").rglob("*.toml"))
    assert configs
    routed = [str(path) for path in configs if go_hex.configured_engine(path) != "wrf"]
    assert routed == []


def test_an_unreadable_config_is_left_to_the_wrf_path(tmp_path):
    broken = tmp_path / "broken.toml"
    broken.write_text("[experiment\n")
    assert go_hex.configured_engine(broken) == "wrf"
    assert go_hex.configured_engine(tmp_path) == "wrf"
    assert go_hex.configured_engine(None) == "wrf"
    assert go_hex.configured_engine(tmp_path / "missing.toml") == "wrf"


def test_a_wrf_experiment_loads_the_same_with_model_engine_wrf(tmp_path):
    """``[model] engine = "wrf"`` is the default spelled out: the WRF loader builds the same experiment."""

    from woof.experiment import load_experiment

    source = (REPO / "configs" / "conus3km.toml").read_text()
    plain = tmp_path / "plain.toml"
    plain.write_text(source)
    named = tmp_path / "named.toml"
    named.write_text('[model]\nengine = "wrf"\n\n' + source)
    assert repr(load_experiment(named)) == repr(load_experiment(plain))
    hexed = tmp_path / "hexed.toml"
    hexed.write_text('[model]\nengine = "hex"\n\n' + source)
    with pytest.raises(ValueError, match="woof go CONFIG"):
        load_experiment(hexed)


def test_go_main_dispatches_hex_and_only_hex(tmp_path, monkeypatch):
    from woof import go_cli

    seen = []
    monkeypatch.setattr(go_hex, "launch", lambda args, observer=None: seen.append(args.config) or 0)
    config = _write(tmp_path)
    assert go_cli.go_main(_args(str(config))) == 0
    assert seen == [config]
    with pytest.raises(go_cli.GoRefusal, match="must be one of"):
        go_cli.go_main(_args(str(_write(tmp_path, text=HEX_TOML.replace('"hex"', '"mpas"', 1)
                                        .format(domain_extra="", shared="", tail="")))))


# ---------------------------------------------------------------------------
# the stage map and the plan
# ---------------------------------------------------------------------------
def test_stage_map_covers_every_regional_stage_once():
    from woof.hex.regional_door import STAGES

    mapped = [stage for stages in go_hex.STAGE_MAP.values() for stage in stages]
    assert tuple(go_hex.STAGE_MAP) == ("fetch", "prepare", "forecast", "render")
    assert sorted(mapped) == sorted(STAGES)


def test_dry_run_plan_golden(tmp_path):
    config = _write(tmp_path)
    value = go_hex.plan(_args(str(config), "--dry-run"))
    work = tmp_path / "hexgo-go"
    assert value["engine"] == "hex"
    assert value["stages"] == {"fetch": ["intermediate"], "prepare": ["mesh", "init", "lbc"],
                               "forecast": ["forecast"], "render": ["products"]}
    assert value["regional_argv"] == [
        "regional", "--shape", str(work / "go-region.json"), "--cycle", "2025-05-30T12",
        "--source", "gfs", "--hours", "2", "--history-every-minutes", "30",
        "--fine-dx-m", "12000.0", "--background-km", "96.0", "--work-dir", str(work)]
    assert value["command"].startswith("woof hex regional --shape ")
    assert json.loads(json.dumps(value)) == value


def test_the_region_is_the_domain_outline(tmp_path):
    polygon = go_hex.region_polygon({"map_proj": "lambert", "ref_lat": 39.5, "ref_lon": -98.5,
                                     "truelat1": 30.0, "truelat2": 60.0, "stand_lon": -98.5},
                                    40, 30, 12000.0)
    assert polygon["kind"] == "polygon"
    lats = [vertex[0] for vertex in polygon["vertices_deg"]]
    lons = [vertex[1] for vertex in polygon["vertices_deg"]]
    # 30 x 12 km north-south (about 3.2 degrees), 40 x 12 km east-west at 39.5 N (about 5.6 degrees).
    assert 3.0 < max(lats) - min(lats) < 3.5
    assert 5.3 < max(lons) - min(lons) < 6.0
    assert abs((max(lats) + min(lats)) / 2 - 39.5) < 0.2
    assert abs((max(lons) + min(lons)) / 2 + 98.5) < 1e-6
    from woof.hex import mesh_shape
    assert mesh_shape.shape_from_document(polygon)["kind"] == "polygon"


@pytest.mark.parametrize("dx,background", [(12000.0, 96.0), (3000.0, 96.0), (937.5, 120.0),
                                           (15000.0, 120.0), (50000.0, 100.0)])
def test_background_ladder_holds_the_spacing(dx, background):
    assert go_hex.background_km(dx) == background


def test_physics_selectors_go_to_hex_resolve(tmp_path):
    config = _write(tmp_path, domain_extra="cu_physics = 0", shared="[shared]\nmp_physics = 8\n")
    argv = go_hex.plan(_args(str(config)))["regional_argv"]
    assert "--forecast-arg=--physics=cu_physics=0" in argv
    assert "--forecast-arg=--physics=mp_physics=8" in argv


def test_severe_diagnostics_ride_to_the_mpas_suite_route_as_a_namelist(tmp_path, monkeypatch):
    """WRF's lightning, HAILCAST, AFWA and nwp_diagnostics keys become the route's &diagnostics (severe-weather
    worker, 2026-11-14): a --physics-namelist holding only that group, so the region keeps its default MPAS suite."""
    # haildt = 60 here and 60.0 in [shared] are one setting (compared by value, CodeRabbit on #466).
    config = _write(tmp_path, domain_extra="lightning_option = 1\nhailcast_opt = 1\nhaildt = 60",
                    shared="[shared]\nafwa_severe_opt = 1\nnwp_diagnostics = 1\nhaildt = 60.0\n")
    value = go_hex.plan(_args(str(config)))
    namelist = Path(value["work_dir"]) / "go-diagnostics.namelist"
    assert f"--forecast-arg=--physics-namelist={namelist}" in value["regional_argv"]
    assert not any(item.startswith("--forecast-arg=--physics=") for item in value["regional_argv"])
    text = value["diagnostics_namelist"]
    for line in ("config_lightning_option = 1", "config_hailcast_opt = .true.", "config_afwa_severe_opt = .true.",
                 "config_nwp_diagnostics = .true.", "config_haildt = 60"):
        assert line in text, text
    from woof.hex.config import parse_fortran_namelist
    from woof.hex.mpasdiag import hailcast_diag_v842, lightning_diag_v842
    groups = parse_fortran_namelist(text)
    assert set(groups) == {"diagnostics"}
    assert float(groups["diagnostics"]["config_haildt"]) == 60.0
    assert hailcast_diag_v842.resolve(groups) is not None
    # The default plan is unchanged: no key, no flag.
    (tmp_path / "plain").mkdir()
    plain = go_hex.plan(_args(str(_write(tmp_path / "plain"))))
    assert "diagnostics_namelist" not in plain
    assert not any("physics-namelist" in item for item in plain["regional_argv"])
    # launch writes the namelist beside the region outline.
    from woof.hex import cli as hex_cli
    monkeypatch.setattr(hex_cli, "main", lambda argv: 0)
    assert go_hex.launch(_args(str(config))) == 0
    assert namelist.read_text() == text


@pytest.mark.parametrize("edit, words", [
    (dict(domain_extra="lightning_option = 1", shared="[shared]\nmp_physics = 8\n"),
     "MPAS v8.4.2 suite route only"),
    (dict(shared="[shared]\nhailcast_opt = 2\n"), "hailcast_opt = 2: a switch"),
    (dict(domain_extra="lightning_option = 1", shared="[shared]\nlightning_option = 2\n"),
     "lightning_option differs"),
])
def test_severe_diagnostics_the_route_cannot_take_are_refused_by_name(tmp_path, edit, words):
    with pytest.raises(go_hex.HexGoRefusal, match=words):
        go_hex.plan(_args(str(_write(tmp_path, **edit))))


def test_go_flags_the_route_reads(tmp_path):
    config = _write(tmp_path, tail="forecast_start_hour = 0\n")
    out = tmp_path / "elsewhere"
    value = go_hex.plan(_args(str(config), "--outdir", str(out), "--products", "none",
                              "--cycle", "2025-05-31T00", "--card", "16gb"))
    argv = value["regional_argv"]
    assert argv[argv.index("--work-dir") + 1] == str(out)
    assert argv[argv.index("--cycle") + 1] == "2025-05-31T00"
    assert "--no-products" in argv and value["stages"]["render"] == []
    assert argv[argv.index("--card") + 1] == "16gb"
    prepared = go_hex.plan(_args(str(config), "--prepare-only"))
    assert prepared["stages"]["forecast"] == [] and prepared["stages"]["render"] == []
    assert prepared["regional_argv"][-4:] == ["--skip", "forecast", "--skip", "products"]


def test_output_format_table_rides_to_the_forecast_door(tmp_path):
    config = _write(tmp_path, tail='\n[output]\nformats = "netcdf"\n')
    argv = go_hex.plan(_args(str(config)))["regional_argv"]
    assert argv[-2:] == ["--output-config", str(config)]


# ---------------------------------------------------------------------------
# refusals
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("edit,words", [
    (dict(tail="\n[[domain]]\ngrid_id = 2\nparent_id = 1\nnx = 10\nny = 10\ndx = 4000.0\n"
               "history_interval_s = 3600.0\n"), "nests are N/A on the mesh"),
    (dict(shared="[shared]\nchem_opt = 300\n"), "P4"),
    (dict(shared='[shared]\nchem_sets = ["gocart_simple"]\n'), "6.2"),
    (dict(shared="[shared]\neta_levels = [1.0, 0.5, 0.0]\n"), "vertical_spec"),
    (dict(domain_extra="time_step = 60"), "use_adaptive_time_step = true runs WRF's adaptive step"),
    (dict(domain_extra="partial_nest = 1"), "5.6"),
    (dict(shared="[shared]\nspp_pbl = 2\n"), "WRF's spp_pbl is 0 or 1"),
    (dict(shared="[shared]\nkm_opt = 4\n"), r"\[shared\] km_opt: it has no hex mapping"),
    (dict(tail="\n[ensemble]\nmembers = 3\n"), "3.3"),
    (dict(tail="\n[nudging]\ngrid = true\n"), r"\[nudging\]: .*grid"),
    (dict(tail="\n[wrf_hydro]\nenabled = true\n"), r"unknown \[wrf_hydro\] key"),
    (dict(tail="\n[simulated_radar]\nenabled = true\n"), "2.7"),
    (dict(tail="\n[tiles]\nmode = \"auto\"\n"), "N/A on the mesh"),
    (dict(tail='\n[output]\nfields = ["T2"]\n'), r"\[output\] fields"),
    (dict(domain_extra="parent_grid_ratio = 3"), "one root domain"),
])
def test_unreadable_keys_and_tables_are_refused_with_their_matrix_item(tmp_path, edit, words):
    with pytest.raises(go_hex.HexGoRefusal, match=words):
        go_hex.plan(_args(str(_write(tmp_path, **edit))))


def test_every_refusal_is_named_at_once(tmp_path):
    config = _write(tmp_path, domain_extra="time_step = 60", shared="[shared]\nnz = 50\nchem_opt = 300\n")
    with pytest.raises(go_hex.HexGoRefusal) as error:
        go_hex.plan(_args(str(config)))
    text = str(error.value)
    for key in ("[domain] time_step", "[shared] nz", "[shared] chem_opt"):
        assert key in text


@pytest.mark.parametrize("argv,words", [
    (("--restart", "x"), "3.2"),
    (("--members", "3"), "3.3"),
    (("--storm-nests", "2"), "A.9"),
    (("--hydro", "on"), "NextGen hydro has no hex coupling"),
    (("--grib2",), "2.8"),
    (("--products", "maps"), "other than 'none'"),
    (("--tiles", "auto"), "A.17"),
])
def test_go_flags_without_a_hex_route_are_refused_by_name(tmp_path, argv, words):
    config = _write(tmp_path)
    with pytest.raises(go_hex.HexGoRefusal, match=words):
        go_hex.plan(_args(str(config), *argv))


def test_woof_ensemble_and_the_run_plan_stream_are_refused(tmp_path):
    config = _write(tmp_path)
    args = cli.build_parser().parse_args(["ensemble", str(config)])
    with pytest.raises(go_hex.HexGoRefusal, match="3.3"):
        go_hex.plan(args)
    with pytest.raises(go_hex.HexGoRefusal, match="run-plan event stream"):
        go_hex.launch(_args(str(config)), observer=lambda *a, **k: None)


@pytest.mark.parametrize("edit,words", [
    (("run_seconds = 7200.0", "run_seconds = 5400.0"), "whole hours"),
    (("history_interval_s = 1800.0", "history_interval_s = 90.5"), "whole minutes"),
    (('map_proj = "lambert"', 'map_proj = "lat-lon"'), "woof hex global"),
    (("start_time = 2025-05-30T12:00:00", "start_time = 2025-05-30T15:00:00"), "forecast_start_hour"),
])
def test_run_shape_refusals(tmp_path, edit, words):
    text = HEX_TOML.format(domain_extra="", shared="", tail="").replace(*edit)
    with pytest.raises(go_hex.HexGoRefusal, match=words):
        go_hex.plan(_args(str(_write(tmp_path, text=text))))


# ---------------------------------------------------------------------------
# review fixes (#316)
# ---------------------------------------------------------------------------
def test_an_unknown_projection_key_is_refused(tmp_path):
    text = HEX_TOML.format(domain_extra="", shared="", tail="").replace(
        'stand_lon = -98.5', 'stand_lon = -98.5\npole_lat = 90.0')
    with pytest.raises(go_hex.HexGoRefusal, match=r"\[projection\] pole_lat"):
        go_hex.plan(_args(str(_write(tmp_path, text=text))))


@pytest.mark.parametrize("start", ['"2025-05-30T12:00:00"', "2025-05-30T12:00:00Z", "2025-05-30"])
def test_start_time_must_be_an_offset_free_datetime(tmp_path, start):
    text = HEX_TOML.format(domain_extra="", shared="", tail="").replace(
        "start_time = 2025-05-30T12:00:00", f"start_time = {start}")
    with pytest.raises(go_hex.HexGoRefusal, match="offset-free"):
        go_hex.plan(_args(str(_write(tmp_path, text=text))))


@pytest.mark.parametrize("lead", ["true", "-1", "1.5"])
def test_forecast_start_hour_is_checked_under_cycle_too(tmp_path, lead):
    config = _write(tmp_path, tail=f"forecast_start_hour = {lead}\n")
    with pytest.raises(go_hex.HexGoRefusal, match="nonnegative integer"):
        go_hex.plan(_args(str(config), "--cycle", "2025-05-31T00"))


def test_frame_deletion_is_refused_while_products_run(tmp_path):
    config = _write(tmp_path, tail='\n[output]\nformats = "netcdf,icechunk"\nicechunk_delete_after_commit = true\n')
    with pytest.raises(go_hex.HexGoRefusal, match="--products none"):
        go_hex.plan(_args(str(config)))
    assert "--no-products" in go_hex.plan(_args(str(config), "--products", "none"))["regional_argv"]
    plain = _write(tmp_path)
    with pytest.raises(go_hex.HexGoRefusal, match="--products none"):
        go_hex.plan(_args(str(plain), "--icechunk-delete-after-commit"))


# ---------------------------------------------------------------------------
# [static.highres] terrain (the regional door's --terrain-source)
# ---------------------------------------------------------------------------
def _static_table(**keys) -> str:
    body = {"enabled": "true", "cache_root": '"/tmp/hexgo-cache"', **keys}
    return "\n[static.highres]\n" + "".join(f"{key} = {value}\n" for key, value in body.items())


def test_the_default_plan_has_no_terrain_hook(tmp_path):
    value = go_hex.plan(_args(str(_write(tmp_path))))
    assert "terrain" not in value
    assert not any(part.startswith("--terrain") for part in value["regional_argv"])


@pytest.mark.parametrize("name,expect", [("glo30", "glo30"), ("copernicus-dem-glo30", "glo30"),
                                         ("gem15-dtm", "gem15-dtm"), ("gem15-dsm", "gem15-dsm")])
def test_static_highres_terrain_source_rides_to_the_regional_door(tmp_path, name, expect):
    config = _write(tmp_path, tail=_static_table(terrain_source=f'"{name}"'))
    value = go_hex.plan(_args(str(config)))
    argv = value["regional_argv"]
    assert argv[argv.index("--terrain-source") + 1] == expect
    assert argv[argv.index("--terrain-cache-root") + 1] == "/tmp/hexgo-cache"
    assert value["terrain"] == {"source": expect, "cache_root": "/tmp/hexgo-cache"}
    base = go_hex.plan(_args(str(_write(tmp_path))))["regional_argv"]
    assert [p for p in argv if p not in ("--terrain-source", expect, "--terrain-cache-root", "/tmp/hexgo-cache")] == base


def test_a_disabled_block_or_one_scoped_below_the_spacing_adds_nothing(tmp_path):
    for keys in ({"terrain_source": '"glo30"', "enabled": "false"},
                 {"terrain_source": '"glo30"', "max_dx_m": "1000.0"}):
        config = _write(tmp_path, tail=_static_table(**keys))
        assert "terrain" not in go_hex.plan(_args(str(config)))


@pytest.mark.parametrize("keys,words", [
    ({}, "name it"),
    ({"terrain_source": '"auto"'}, r"hex has no 'auto'|no hex fetcher"),
    ({"terrain_source": '"usgs-3dep-13as"'}, "no hex fetcher"),
    ({"terrain_source": '"srtm-gl1"'}, "no hex fetcher"),
    ({"terrain_source": '"glo30"', "fields": '"all"'}, "terrain only"),
    ({"terrain_source": '"glo30"', "landcover_source": '"annual-nlcd"'}, "terrain only"),
    ({"terrain_source": '"glo30"', "on_refuse": '"skip"'}, "on_refuse"),
    ({"terrain_source": '"nope"'}, "terrain_source"),
])
def test_static_highres_combinations_hex_cannot_run_are_refused_by_name(tmp_path, keys, words):
    with pytest.raises(go_hex.HexGoRefusal, match=words):
        go_hex.plan(_args(str(_write(tmp_path, tail=_static_table(**keys)))))


def test_static_keys_other_than_highres_are_refused(tmp_path):
    config = _write(tmp_path, tail='\n[static]\ngeog_root = "/tmp/geog"\n')
    with pytest.raises(go_hex.HexGoRefusal, match=r"\[static\] geog_root"):
        go_hex.plan(_args(str(config)))


# ---------------------------------------------------------------------------
# WRF observation nudging (matrix 5.2): the [[domain]] / [shared] obs_* keys
# ---------------------------------------------------------------------------
def test_observation_nudging_keys_ride_to_the_forecast_door(tmp_path):
    from woof.hex.obs_nudging import load_config

    config = _write(tmp_path, domain_extra="mp_physics = 8\nobs_nudge_opt = 1\nobs_rinxy = 50.0\nobs_coef_wind = 6.0e-4\n"
                                           "obs_nudge_wind = 1\nobs_twindo = 0.5\nfdda_end = 60.0",
                    shared="[shared]\nmax_obs = 300\n")
    value = go_hex.plan(_args(str(config)))
    table = tmp_path / "hexgo-go" / go_hex.OBS_NUDGING_CONFIG
    assert f"--forecast-arg=--obs-nudging={table}" in value["regional_argv"]
    written = tmp_path / "written.toml"
    written.write_text(value["obs_nudging"])
    cfg = load_config(written)
    assert (cfg.obs_nudge_opt, cfg.obs_rinxy, cfg.max_obs, cfg.fdda_end) == (1, 50.0, 300, 60.0)
    assert cfg.obs_inputfile == str(tmp_path / "OBS_DOMAIN101")


def test_observation_nudging_without_physics_keys_runs_on_the_mpas_suite(tmp_path):
    """No physics key takes the hex default MPAS suite, which carries observation nudging too."""
    config = _write(tmp_path, domain_extra="obs_nudge_opt = 1\nobs_rinxy = 50.0\nobs_coef_wind = 6.0e-4\n"
                                           "obs_nudge_wind = 1\nobs_twindo = 0.5\nfdda_end = 60.0",
                    shared="[shared]\nmax_obs = 300\n")
    value = go_hex.plan(_args(str(config)))
    assert not value["physics"]
    table = tmp_path / "hexgo-go" / go_hex.OBS_NUDGING_CONFIG
    assert f"--forecast-arg=--obs-nudging={table}" in value["regional_argv"]


def test_observation_nudging_unknown_key_is_refused_at_the_plan(tmp_path):
    config = _write(tmp_path, domain_extra="mp_physics = 8\nobs_nudge_opt = 1\nobs_coef_tempp = 1.0e-4")
    with pytest.raises(go_hex.HexGoRefusal, match="HEX_OBS_NUDGING_KEYS"):
        go_hex.plan(_args(str(config)))


def test_observation_nudging_off_adds_nothing(tmp_path):
    config = _write(tmp_path, domain_extra="obs_nudge_opt = 0\nobs_rinxy = 50.0")
    value = go_hex.plan(_args(str(config)))
    assert "obs_nudging" not in value
    assert not any("obs-nudging" in part for part in value["regional_argv"])


# ---------------------------------------------------------------------------
# the forecast door's opt-ins: nudging, WRF-Hydro, adaptive step, w_damping, inflow perturbation, SPP
# ---------------------------------------------------------------------------
def _door_flags(argv):
    """The --forecast-arg values of a regional command, parsed by the forecast door's own parser."""
    import argparse

    from woof.hex.forecast_door import add_forecast_arguments
    flags = [item.split("=", 1)[1] for item in argv if item.startswith("--forecast-arg=")]
    parser = argparse.ArgumentParser()
    add_forecast_arguments(parser)
    return flags, parser.parse_known_args(flags)[0]


def test_dynamics_opt_ins_ride_to_the_forecast_door(tmp_path):
    config = _write(tmp_path, domain_extra="w_damping = 1\nw_crit_cfl = 1.5\ninflow_perturbation = true",
                    shared="[shared]\ninflow_perturbation_seed = 3\ninflow_perturbation_faces = \"inflow\"\n"
                           "use_adaptive_time_step = true\ntarget_cfl = 1.0\nmax_step_increase_pct = 4\n"
                           "starting_time_step = 60\nmax_time_step = 100\nmax_time_step_den = 3\n"
                           "min_time_step = -1\nstep_to_output_time = true\n")
    value = go_hex.plan(_args(str(config)))
    flags, door = _door_flags(value["regional_argv"])
    assert flags == ["--w-damping", "--w-crit-cfl=1.5", "--inflow-perturbation", "--inflow-perturbation-seed=3",
                     "--inflow-perturbation-faces=inflow", "--adaptive-timestep=on", "--adaptive-target-cfl=1.0",
                     "--adaptive-max-increase-pct=4", "--adaptive-starting-dt=60", "--adaptive-max-dt=100/3"]
    assert door.w_damping and door.w_crit_cfl == 1.5
    assert door.inflow_perturbation and door.inflow_perturbation_seed == 3
    assert door.adaptive_timestep == "on" and door.adaptive_max_dt == "100/3"
    from woof.hex import adaptive_dt
    assert adaptive_dt.forwarded_arguments(door)[:2] == ["--adaptive-timestep", "on"]
    assert adaptive_dt.quantise(door.adaptive_starting_dt) == 60
    # The default run's command is unchanged (test_dry_run_plan_golden) and off-valued keys add nothing.
    (tmp_path / "off").mkdir()
    off = go_hex.plan(_args(str(_write(tmp_path / "off", domain_extra="w_damping = 0\ninflow_perturbation = false",
                                       shared="[shared]\nuse_adaptive_time_step = false\ntarget_cfl = 1.2\n"
                                              "spp_pbl = 0\n"))))
    assert not any(item.startswith("--forecast-arg") for item in off["regional_argv"])


@pytest.mark.parametrize("edit, words", [
    # the forecast door's own words (woof.hex.forecast_door, woof.hex.adaptive_dt)
    (dict(domain_extra="w_crit_cfl = 1.5"), "--w-crit-cfl is read only with --w-damping"),
    (dict(domain_extra="w_damping = 1\nw_crit_cfl = -1.0"), "--w-crit-cfl -1.0 must be finite and positive"),
    (dict(domain_extra="inflow_perturbation = true\ninflow_perturbation_faces = \"sideways\""),
     "--inflow-perturbation-faces 'sideways' must be inflow or outflow"),
    (dict(domain_extra="inflow_perturbation_seed = 4"), "--inflow-perturbation-seed is read only with"),
    (dict(domain_extra="use_adaptive_time_step = true\nobs_nudge_opt = 1"),
     "--adaptive-timestep with --obs-nudging"),
    (dict(domain_extra="use_adaptive_time_step = true", tail="\n[nudging]\nmode = \"grid\"\nguv = 3e-4\n"
                                                           "gfdda_interval_m = 60.0\n"),
     "--adaptive-timestep with --nudging"),
    (dict(domain_extra="use_adaptive_time_step = true", tail='\n[wrf_hydro]\nnamelist = "hydro.namelist"\n'),
     "--adaptive-timestep with --wrf-hydro"),
    # go's own reading of WRF's keys
    (dict(domain_extra="w_damping = 2"), "WRF's w_damping is 0 or 1"),
    (dict(domain_extra="target_cfl = 0.9"), "read only with use_adaptive_time_step = true"),
    (dict(domain_extra="use_adaptive_time_step = true\nstep_to_output_time = false"), "always lands"),
    (dict(domain_extra="use_adaptive_time_step = true\nstarting_time_step = 0"), "a step is a positive"),
    (dict(domain_extra="w_damping = 1", shared="[shared]\nw_damping = 0\n"), "w_damping is 0 in"),
])
def test_dynamics_opt_ins_are_refused_in_the_doors_words(tmp_path, edit, words):
    with pytest.raises(go_hex.HexGoRefusal, match=re.escape(words)):
        go_hex.plan(_args(str(_write(tmp_path, **edit))))


def test_spp_pbl_rides_to_the_mpas_suite_route_as_its_spp_group(tmp_path, monkeypatch):
    config = _write(tmp_path, shared="[shared]\nspp_pbl = 1\n")
    value = go_hex.plan(_args(str(config)))
    namelist = Path(value["work_dir"]) / "go-diagnostics.namelist"
    assert f"--forecast-arg=--physics-namelist={namelist}" in value["regional_argv"]
    from woof.hex.config import parse_fortran_namelist
    from woof.hex.mpasphys import spp_v842
    groups = parse_fortran_namelist(value["diagnostics_namelist"])
    assert set(groups) == {"spp"}
    assert spp_v842.resolve(groups) == spp_v842.SppOptions(("pbl",))
    # &spp alone names no physics: the region keeps its default MPAS suite.
    from woof.hex import physics_default
    from woof.hex import cli as hex_cli
    monkeypatch.setattr(hex_cli, "main", lambda argv: 0)
    assert go_hex.launch(_args(str(config))) == 0
    assert not physics_default.names_physics([f"--physics-namelist={namelist}"])
    # With the severe-weather diagnostics, one namelist carries both groups.
    (tmp_path / "both").mkdir()
    both = go_hex.plan(_args(str(_write(tmp_path / "both", domain_extra="spp_pbl = 1\nlightning_option = 1"))))
    assert set(parse_fortran_namelist(both["diagnostics_namelist"])) == {"diagnostics", "spp"}


def test_spp_with_physics_selectors_takes_the_column_route(tmp_path):
    config = _write(tmp_path, shared="[shared]\nbl_pbl_physics = 5\nsf_sfclay_physics = 5\nspp_pbl = 1\n")
    argv = go_hex.plan(_args(str(config)))["regional_argv"]
    assert "--forecast-arg=--physics=spp_pbl=1" in argv
    assert not any("physics-namelist" in item for item in argv)


def test_spp_the_mpas_suite_route_cannot_take_is_refused_in_its_words(tmp_path):
    with pytest.raises(go_hex.HexGoRefusal, match="carry no SPP consumer"):
        go_hex.plan(_args(str(_write(tmp_path, shared="[shared]\nspp_conv = 1\n"))))


NUDGING = '\n[nudging]\nmode = "grid"\nguv = 3e-4\ngt = 3e-4\ngq = 1e-5\ngfdda_interval_m = 60.0\n'


def test_nudging_table_rides_to_the_forecast_door(tmp_path, monkeypatch):
    from woof.hex import fdda_nudging as nudging
    config = _write(tmp_path, tail=NUDGING)
    value = go_hex.plan(_args(str(config)))
    table = Path(value["work_dir"]) / "go-nudging.toml"
    assert f"--forecast-arg=--nudging={table}" in value["regional_argv"]
    assert not any("nudging-analysis" in item for item in value["regional_argv"])
    from woof.hex import cli as hex_cli
    monkeypatch.setattr(hex_cli, "main", lambda argv: 0)
    assert go_hex.launch(_args(str(config))) == 0
    controls = nudging.load_config(table)
    assert (controls.mode, controls.convention, controls.guv, controls.gq, controls.gfdda_interval_m) == (
        "grid", "wrf", 3e-4, 1e-5, 60.0)
    # go's --nudging switch, as on the WRF engine: off drops the table, spectral switches its mode.
    assert "nudging" not in go_hex.plan(_args(str(config), "--nudging", "off"))
    spectral = go_hex.plan(_args(str(config), "--nudging", "spectral"))
    (tmp_path / "s.toml").write_text(spectral["nudging"])
    assert nudging.load_config(tmp_path / "s.toml").mode == "spectral"
    # [spectral_nudging] is the legacy alias; a disabled table is off.
    (tmp_path / "alias").mkdir()
    alias = go_hex.plan(_args(str(_write(tmp_path / "alias", tail=NUDGING.replace("[nudging]",
                                                                                 "[spectral_nudging]")))))
    assert "nudging" in alias
    (tmp_path / "disabled").mkdir()
    disabled = go_hex.plan(_args(str(_write(tmp_path / "disabled", tail=NUDGING + "enabled = false\n"))))
    assert "nudging" not in disabled


@pytest.mark.parametrize("tail, argv, words", [
    ('\n[nudging]\nmode = "grid"\nguv = 3e-4\n', (), "HEX_NUDGING_INTERVAL"),
    ("", ("--nudging", "grid"), "HEX_NUDGING_INTERVAL"),
    ('\n[nudging]\nmode = "spectral"\nguv = 3e-4\ngfdda_interval_m = 60.0\nconvention = "regional"\n', (),
     "HEX_NUDGING_CONVENTION"),
    (NUDGING + "grid_sfdda = 1\nsgfdda_interval_m = 60.0\nrinblw = 250.0\n", (), "HEX_NUDGING_SFDDA"),
    (NUDGING + NUDGING.replace("[nudging]", "[spectral_nudging]"), (), "legacy alias"),
])
def test_nudging_is_refused_in_the_hex_nudging_words(tmp_path, tail, argv, words):
    with pytest.raises(go_hex.HexGoRefusal, match=words):
        go_hex.plan(_args(str(_write(tmp_path, tail=tail)), *argv))


def test_wrf_hydro_table_and_flags_ride_to_the_forecast_door(tmp_path):
    config = _write(tmp_path, tail='\n[wrf_hydro]\nnamelist = "hydro.namelist"\ngpu_exchange = false\n')
    value = go_hex.plan(_args(str(config)))
    flags, door = _door_flags(value["regional_argv"])
    assert flags == [f"--wrf-hydro={tmp_path / 'hydro.namelist'}",
                     f"--wrf-hydro-output={tmp_path / 'hexgo-go' / 'wrf_hydro_output'}",
                     "--no-wrf-hydro-gpu-exchange"]
    assert door.wrf_hydro == str(tmp_path / "hydro.namelist") and door.wrf_hydro_gpu_exchange is False
    # The command line wins over the table, as on the WRF engine.
    other = tmp_path / "other.namelist"
    flags, door = _door_flags(go_hex.plan(_args(str(config), "--wrf-hydro", str(other), "--wrf-hydro-version",
                                                "wrf_471"))["regional_argv"])
    assert door.wrf_hydro == str(other) and door.wrf_hydro_version == "wrf_471"
    (tmp_path / "bare").mkdir()
    with pytest.raises(go_hex.HexGoRefusal, match="--wrf-hydro-version without --wrf-hydro"):
        go_hex.plan(_args(str(_write(tmp_path / "bare")), "--wrf-hydro-version", "wrf_471"))
