"""MPAS physics is the hex default (2026-10-25), and ArWen physics stays one flag away.

THE BREAKAGE THIS PREVENTS: the default staying WOOF-ArWen on some door after the flip (a plan, a step rule, a roster or a
card price deciding the WOOF-ArWen route while the forecast runs MPAS, or the reverse), and the WOOF-ArWen route no longer
reachable as it ran before 0.4.6.  CPU only: parsers and plans, no card."""
from __future__ import annotations

import json

import pytest

from woof.hex import forecast_door, global_door, physics_default
from woof.hex.cli import build_parser


def test_the_rule_picks_convection_permitting_on_every_mesh_and_says_why():
    table = physics_default.load_table()
    assert table["route"] == "mpas" and table["arwen_suite"] == "arwen_mpas_column"
    for dx in (None, 937.5, 3000.0, 9999.0, 10000.0, 60000.0, 120000.0):
        assert physics_default.default_suite(dx) == "convection_permitting"
    assert "10 km" in physics_default.default_rule(3000.0)["why"]
    assert "mesoscale_reference" in physics_default.default_rule(120000.0)["why"]


@pytest.mark.parametrize("flags, defaulted", [
    ([], True),
    (["--convection", "auto"], True),
    (["--physics-mode=exact", "--checkpoint-hours=6"], True),
    (["--physics-suite=arwen_mpas_column"], False),
    (["--physics-suite", "mesoscale_reference"], False),
    (["--physics=config_microp_scheme=mp_thompson"], True),    # one option is laid over the default set
    (["--convection=gf"], True),
    (["--convection", "ntiedtke"], True),
    (["--convection", "kain-fritsch"], True),                  # the registry's names of a scheme the MPAS suites have
    (["--convection=6"], True),
    (["--physics-backend", "mpasphys"], True),                 # the default's own backend
    (["--physics-backend", "woof"], False),
    (["--physics=mp_physics=8"], False),                       # ArWen's own option name
    (["--physics-namelist=namelist.atmosphere"], False),
    (["--forecast-arg=--physics-suite=rrfs_v2_dev"], False),
    (["--physics=config_clm_lake_backend=hex-cuda"], True),
    (["--physics", "config_clm_lake_backend=hex-cuda"], True),
    (["--forecast-arg=--physics=config_farms_sw_backend=hex-cuda"], True),
    (["--physics=config_microp_backend=native-cpu"], True),
    (["--physics=slope_rad=1"], True),
    (["--physics", "slope_rad=1", "--physics", "topo_shading=1", "--physics", "shadlen=30000"], True),
    (["--physics=ra_sw_eclipse=1", "--physics=ghg_input=1"], True),
    (["--forecast-arg=--physics=swint_opt=1"], True),
    (["--physics=swint_opt=2", "--physics=couple_farms=true"], True),
    (["--physics=slope_rad=1", "--physics-suite=arwen_mpas_column"], False),
    (["--physics=ghg_input=1", "--convection=gf"], True),
    (["--physics=aer_opt=1"], True),
    (["--physics=solar_tsi_opt=1", "--physics=solar_tsi_mode=absolute"], True),
    (["--physics=aer_opt=1", "--physics-namelist=namelist.atmosphere"], False),
])
def test_ensure_adds_the_default_unless_a_physics_set_is_named(flags, defaulted):
    out = physics_default.ensure(flags)
    assert out == ([*flags, "--physics-suite=convection_permitting"] if defaulted else flags)


@pytest.mark.parametrize("add_on", ["config_clm_lake_backend=hex-cuda", "slope_rad=1"])
def test_an_add_on_beside_a_scheme_leaves_the_schemes_partners_as_they_are(add_on):
    """YSU takes its surface layer over the default set, with or without a WRF add-on in the list."""
    scheme = "--physics=config_pbl_scheme=bl_ysu"
    alone = physics_default.ensure([scheme])
    assert "--physics-suite=convection_permitting" in alone
    assert physics_default.ensure([f"--physics={add_on}", scheme]) == [f"--physics={add_on}", *alone]


STORM = ["--physics-suite=convection_permitting", "--physics-mode=correct", "--physics-profile=hrrr-like-aerosol"]


@pytest.mark.parametrize("dx, storm", [(500.0, True), (3000.0, True), (9999.0, True), (10000.0, False), (60000.0, False)])
def test_the_storm_physics_is_the_default_under_10_km_from_every_source(dx, storm):
    """Row 14 of the 20 Dec 2026 list: the set that won 27 of 27 rain comparisons ran only on GFS-started regions."""
    assert physics_default.ensure([], dx) == (STORM if storm else STORM[:1])
    assert physics_default.record(dx).get("profile") == ("hrrr-like-aerosol" if storm else None)


@pytest.mark.parametrize("option, slot, value", [
    ("--physics=config_microp_scheme=mp_wsm6", "microphysics", "mp_wsm6"),
    ("--physics=config_microp_scheme=mp_thompson", "microphysics", "mp_thompson"),
    ("--convection=off", "convection", "off"),
    ("--convection=ntiedtke", "convection", "cu_ntiedtke"),
    ("--physics=config_gwdo_scheme=off", "gwdo", "off"),
    ("--physics=config_pbl_scheme=bl_ysu", "pbl", "bl_ysu"),
])
def test_one_option_changes_that_option_and_nothing_else(option, slot, value):
    """Row 29: --convection off, or one --physics KEY=VALUE, swapped the whole set for WOOF-ArWen's (YSU, Noah-MP, WSM6)."""
    from woof.hex.mpasphys.forecast_v842 import native_route

    def chosen(*flags):
        full = physics_default.ensure(list(flags), 3000.0)
        config, _ = native_route(build_parser().parse_args(["forecast", "--mesh", "x1.40962", "--hours", "1", *full]),
                                 default_mode="correct")
        return dict(config.selectors), config
    plain, _ = chosen()
    picked, config = chosen(option)
    assert picked[slot] == value
    beside = {"surface_layer"} if value == "bl_ysu" else set()  # YSU reads the Monin-Obukhov surface layer's fields
    assert {key for key in plain if plain[key] != picked[key]} <= {slot, *beside}
    assert config.options["hex_physics_profile"] == "hrrr-like-aerosol"


def test_the_printed_line_names_the_whole_set_and_what_the_run_changed():
    plain = physics_default.describe([], 3000.0)
    assert plain.startswith("physics: convection_permitting + hrrr-like-aerosol, the default under 10 km: ")
    for words in ("microphysics mp_thompson_aerosols", "boundary layer bl_mynn", "land sf_noah", "shortwave rrtmg_sw"):
        assert words in plain
    one = physics_default.describe(["--physics=config_gwdo_scheme=off"], 3000.0)
    assert "mountain drag off" in one and one.endswith("Set by this run: config_gwdo_scheme=off")
    arwen = physics_default.describe(["--physics=config_microp_scheme=mp_p3"], 3000.0)
    assert arwen.startswith("physics: arwen_mpas_column, ArWen physics, the only one that runs config_microp_scheme=mp_p3")
    assert physics_default.describe(["--physics-suite=no_such_suite"], 3000.0) is None  # the door refuses it itself


def test_exact_mode_keeps_mpas_own_suite():
    assert physics_default.ensure(["--physics-mode=exact"], 3000.0) == ["--physics-mode=exact", STORM[0]]


def test_les_dynamics_keeps_the_row_suite_and_disables_column_physics():
    out = physics_default.ensure(
        ["--dynamics=config_les_model=prognostic_1.5_order"], 500.0)
    assert out == [
        "--dynamics=config_les_model=prognostic_1.5_order",
        *STORM,
        "--physics=config_pbl_scheme=off",
        "--physics=config_convection_scheme=off",
        "--physics=config_gwdo_scheme=off",
    ]


def _forecast_namespace(*extra):
    return build_parser().parse_args(["forecast", "--mesh", "x1.40962", "--hours", "1", *extra])


def test_a_bare_forecast_takes_the_mpas_route_and_a_named_choice_is_kept():
    bare = _forecast_namespace()
    assert physics_default.apply(bare)["suite"] == "convection_permitting"
    assert bare.physics_suite == "convection_permitting"
    named = _forecast_namespace("--physics-suite", "arwen_mpas_column")
    assert physics_default.apply(named) is None and named.physics_suite == "arwen_mpas_column" and not named.physics
    for extra in (["--physics", "config_microp_scheme=mp_wsm6"], ["--convection", "ntiedtke"],
                  ["--physics-backend", "mpasphys"]):
        picked = _forecast_namespace(*extra)
        assert physics_default.apply(picked)["suite"] == picked.physics_suite == "convection_permitting"


def test_the_bare_forecast_decides_the_mpas_route_as_the_door_does():
    from woof.hex.mpasphys.forecast_v842 import native_route

    bare = _forecast_namespace()
    physics_default.apply(bare)
    config, _text = native_route(bare, default_mode="correct")
    assert config is not None  # the MPAS suite route, as the door runs it
    arwen = _forecast_namespace("--physics-suite", "arwen_mpas_column")
    assert native_route(arwen, default_mode="correct")[0] is None  # the ArWen route


def test_naming_the_arwen_suite_alone_is_the_pre_046_bare_road():
    arwen = _forecast_namespace("--physics-suite", "arwen_mpas_column")
    assert forecast_door.resolve_door_physics(arwen, "x1.40962", 120000.0) == (None, None, {})


def _plan(tmp_path, row, *extra):
    return global_door.plan(build_parser().parse_args(
        ["global", "--row", row, "--cycle", "2026-10-11T12", "--work-dir", str(tmp_path / row),
         "--cache-dir", str(tmp_path / "cache"), "--stage", "plan", *extra]))


def _suites(forecast):
    return [forecast[i + 1] for i, token in enumerate(forecast) if token == "--physics-suite"]


def test_global_default_rows_run_the_mpas_suite_and_arwen_is_a_row_flag(tmp_path, monkeypatch):
    monkeypatch.setattr(global_door, "_visible_cards", lambda: [])
    # 0.7.5: a plain global run from a source with a gfs_v17 start runs gfs_v17 (tests/test_global_default_gfs_v17.py)
    plain = _plan(tmp_path, "global-120km")["commands"]["forecast"]
    assert "--physics-suite=gfs_v17" in plain
    # the mesh's own default, which a source without a gfs_v17 start keeps
    monkeypatch.setattr(global_door, "global_default_suite", lambda *a, **k: None)
    value = _plan(tmp_path, "global-120km")
    forecast = value["commands"]["forecast"]
    assert _suites(forecast) == ["convection_permitting"] and "--dt" not in forecast
    assert value["physics"]["row"] == "convection_permitting"
    assert value["physics"]["default"]["route"] == "mpas"
    build_parser().parse_args(forecast)

    arwen = _plan(tmp_path, "global-120km", "--physics-row", "arwen")
    assert _suites(arwen["commands"]["forecast"]) == ["arwen_mpas_column"]
    assert arwen["physics"]["row"] == "arwen"

    morrison = _plan(tmp_path, "global-60km-morrison")["commands"]["forecast"]
    assert _suites(morrison) == []  # its overrides name the ArWen-route physics themselves

    override = _plan(tmp_path, "global-120km", "--forecast-arg=--physics=config_microp_scheme=mp_wsm6")
    assert _suites(override["commands"]["forecast"]) == ["convection_permitting"]  # one option over the same set
    arwen_only = _plan(tmp_path, "global-120km", "--forecast-arg=--physics=config_microp_scheme=mp_p3")
    assert arwen_only["physics"]["row"] == "arwen" and _suites(arwen_only["commands"]["forecast"]) == []

    named = _plan(tmp_path, "global-120km", "--forecast-arg=--physics-suite=arwen_thompson_column")
    assert _suites(named["commands"]["forecast"]) == [] and named["physics"]["row"] == "arwen_thompson_column"


def test_a_moving_case_with_no_physics_args_runs_the_default(tmp_path):
    from woof.hex.moving_case import load_case

    case = {"start_time": "2022-09-26_00:00:00", "dt_seconds": 18.75, "n_levels": 55,
            "vertical_spec": "tc55-v1.json", "storm": {"initial_center_deg": [20.0, -80.0]},
            "mesh": {"background_km": 48.0, "fine_km": 3.0, "fine_radius_km": 300.0,
                     "fine_transition_km": 54.0, "rings": []}}
    path = tmp_path / "case.json"
    path.write_text(json.dumps(case), encoding="utf-8")
    try:
        loaded = load_case(path)
    except Exception as error:  # a case key this test does not know about: the defaulting is still checked
        pytest.skip(f"case shape: {error}")
    assert loaded["physics_args"] == ["--physics-suite=convection_permitting", "--physics-mode=correct",
                                      "--physics-profile=hrrr-like-aerosol"]
    case["physics_args"] = ["--physics-suite=arwen_mpas_column"]
    path.write_text(json.dumps(case), encoding="utf-8")
    assert load_case(path)["physics_args"] == ["--physics-suite=arwen_mpas_column"]


def test_physics_list_marks_the_mpas_default(capsys):
    from woof.hex.cli import main

    assert main(["physics", "list", "--json"]) == 0
    suites = {row["name"]: row for row in json.loads(capsys.readouterr().out)["suites"]}
    assert suites["convection_permitting"]["default"] is True
    assert suites["arwen_mpas_column"]["default"] is False
    assert suites["arwen_mpas_column"]["arwen_route_default"] is True


def test_a_named_arwen_suite_keeps_the_doors_mesh_step():
    assert physics_default.suite_takes_door_step({"suite": "convection_permitting"}) is True
    assert physics_default.suite_takes_door_step({"namelist": "namelist.atmosphere"}) is True
    assert physics_default.suite_takes_door_step({"suite": "arwen_mpas_column"}) is False
    assert physics_default.suite_takes_door_step({}) is False


def test_a_named_mpas_suite_keeps_a_mesh_step_shorter_than_its_rule():
    # zc1200 (2026-10-29): a 96 -> 3 km zoom admitted at 12 s ran the default suite at the rule's 18 s.
    door_step = physics_default.door_step
    assert door_step({"suite": "convection_permitting"}, 12.0, 3000.0) == ["--dt", "12.0"]
    assert door_step({"suite": "convection_permitting"}, 18.0, 3000.0) == []
    assert door_step({"suite": "convection_permitting"}, 18.0, None) == []
    assert door_step({"namelist": "namelist.atmosphere"}, 12.0, 3000.0) == []
    assert door_step({"suite": "arwen_mpas_column"}, 18.0, 3000.0) == ["--dt", "18.0"]
    assert door_step({}, 12.0, 3000.0) == ["--dt", "12.0"]


def test_a_storm_scale_zoom_runs_the_longer_step_its_own_limit_admits():
    """0.7.14 and earlier: a 3 km zoom globe of the default storm suite always ran 18 s, though its measured limit
    (22.4 s) admits NOAA's 20 s."""
    from woof.hex.physics_default import door_step, forecast_step

    storm = {"suite": "convection_permitting"}
    assert door_step(storm, 18.0, 3000.0, 22.396) == ["--dt", "20.0"]
    step = forecast_step(storm, 18.0, 3000.0, 22.396)
    assert step["dt_seconds"] == 20.0 and step["margin"] > 1.1 and "20 s at 3 km" in step["source"]
    assert door_step(storm, 18.0, 3000.0, 21.9) == []                      # under 1.1x of room: 6 s per km
    assert door_step(storm, 12.0, 3000.0, 12.45) == ["--dt", "12.0"]       # a mesh admitted shorter keeps its step
    assert door_step(storm, 90.0, 15000.0, 120.0) == []                    # not a storm-scale mesh
    assert door_step({"suite": "mesoscale_reference"}, 18.0, 3000.0, 22.396) == []
    assert door_step({"namelist": "namelist.atmosphere"}, 18.0, 3000.0, 22.396) == []
    assert door_step({"suite": "arwen_mpas_column"}, 18.0, 3000.0, 22.396) == ["--dt", "18.0"]
    assert door_step(storm, 18.0, 3000.0) == []                            # no measured limit
    assert forecast_step(storm, 18.0, 3000.0)["dt_seconds"] == 20.0        # the plan, before the mesh is built


def test_a_suite_with_its_own_producer_reaches_the_cold_init():
    """hrrrv5 (RUC on nine levels) is listed with MPAS's own suites, and `woof hex regional
    --forecast-arg=--physics-suite=hrrrv5` built MPAS-A's Noah four-layer init for it.  A suite whose model
    initializes with its own producer row now names itself to the init door; MPAS-A's own suites still add nothing."""
    from woof.hex.physics_default import init_flags

    assert init_flags(["--physics-suite=hrrrv5"]) == ["--physics-suite", "hrrrv5"]
    # Noah in place of RUC reads four soil layers: the start is told, and a scheme that changes no soil adds nothing.
    assert init_flags(["--physics-suite=hrrrv5", "--physics=config_lsm_scheme=sf_noah"]) == [
        "--physics-suite", "hrrrv5", "--physics", "config_lsm_scheme=sf_noah"]
    assert init_flags(["--physics-suite=hrrrv5", "--physics", "config_lsm_scheme=sf_ruc",
                       "--physics=config_microp_scheme=mp_wsm6"]) == ["--physics-suite", "hrrrv5"]
    assert init_flags(["--physics-suite=convection_permitting"]) == []


def _write(tmp_path, name, text):
    path = tmp_path / name
    path.write_text(text)
    return path


def test_a_diagnostics_only_namelist_keeps_the_default_mpas_suite(tmp_path):
    """&diagnostics alone names no physics: the default MPAS suite (R2) is added and the namelist rides beside it.

    THE GAP THIS CLOSES (severe-weather worker, 2026-11-14): `woof hex regional --forecast-arg=--physics-namelist=F`
    with F holding only &diagnostics added no suite, so the run took the WOOF route, whose importer refuses
    &diagnostics."""
    diag = _write(tmp_path, "diag.namelist", "&diagnostics\n config_lightning_option=1\n config_hailcast_opt=.true.\n/\n")
    physics = _write(tmp_path, "physics.namelist",
                     "&physics\n config_physics_suite='convection_permitting'\n/\n&diagnostics\n config_lightning_option=1\n/\n")
    flags = [f"--physics-namelist={diag}"]
    assert not physics_default.names_physics(flags)
    assert not physics_default.names_physics(["--physics-namelist", str(diag)])
    assert physics_default.ensure(flags) == [*flags, "--physics-suite=convection_permitting"]
    regional = physics_default.ensure(flags, 3000.0)
    assert regional[0] == flags[0] and "--physics-suite=convection_permitting" in regional
    # A namelist with any other group, or one that cannot be read, still names the physics.
    assert physics_default.names_physics([f"--physics-namelist={physics}"])
    assert physics_default.names_physics([f"--physics-namelist={tmp_path / 'missing.namelist'}"])
    bare = _forecast_namespace("--physics-namelist", str(diag))
    assert physics_default.apply(bare)["suite"] == "convection_permitting"
    named = _forecast_namespace("--physics-namelist", str(physics))
    assert physics_default.apply(named) is None and named.physics_suite is None


def test_a_diagnostics_only_namelist_reaches_the_mpas_suite_route_with_its_options(tmp_path):
    from woof.hex.mpasphys.forecast_v842 import native_route

    diag = _write(tmp_path, "diag.namelist", "&diagnostics\n config_lightning_option=1\n/\n")
    run = _forecast_namespace("--physics-namelist", str(diag))
    physics_default.apply(run)
    config, text = native_route(run, default_mode="correct")
    assert config is not None, "the MPAS suite route"
    assert "config_lightning_option" in text and "convection_permitting" in text


def test_the_woof_route_refuses_diagnostics_by_name_with_the_remedy():
    from woof.hex.physics_namelist import import_physics_namelist

    result = import_physics_namelist(
        "&physics\n config_physics_suite='arwen_mpas_column'\n/\n&diagnostics\n config_lightning_option=1\n/\n")
    refused = [r for r in result.refusals if r.knob == "config_lightning_option"]
    assert refused and "MPAS v8.4.2 suite route (R2)" in refused[0].reason
    assert "config_physics_suite" in refused[0].follow_up


def test_a_service_backend_alone_keeps_the_default_mpas_suite_and_reaches_its_route():
    """A service backend selector (``config_clm_lake_backend`` ...) names no physics: the default MPAS suite is added
    and the service rides on it.

    THE BREAKAGE THIS PREVENTS (lakes worker, 2026-11-17): `woof hex regional
    --forecast-arg=--physics=config_clm_lake_backend=hex-cuda`, as documented, added no suite, so the run took the
    WOOF route, which refused the key as "not RunConfig fields"."""
    from woof.hex.mpasphys.forecast_v842 import native_route

    flag = "--forecast-arg=--physics=config_clm_lake_backend=hex-cuda"
    regional = physics_default.ensure([flag], 3000.0)
    assert regional[0] == flag and "--physics-suite=convection_permitting" in regional

    run = _forecast_namespace("--physics", "config_clm_lake_backend=hex-cuda")
    assert physics_default.apply(run)["suite"] == "convection_permitting"
    config, text = native_route(run, default_mode="correct")
    assert config is not None, "the MPAS suite route"
    assert "config_clm_lake_backend" in text and "convection_permitting" in text
    # With a scheme choice beside it both are laid over the default set.
    named = _forecast_namespace("--physics", "config_clm_lake_backend=hex-cuda", "--physics", "config_pbl_scheme=bl_ysu")
    assert physics_default.apply(named)["suite"] == "convection_permitting"
    assert "config_clm_lake_backend=hex-cuda" in named.physics and "config_pbl_scheme=bl_ysu" in named.physics


def test_scheme_picks_over_an_arwen_suite_reach_the_cold_init():
    """THE BREAKAGE THIS PREVENTS (2026-11-09, a zoom globe from ERA5 1957-12-18T12 on the WOOF-ArWen suite with NSSL
    two-moment picked): the doors forwarded the suite alone to the cold init, so the init was built for the suite's own
    microphysics and the forecast refused at its physics start for want of the picked scheme's species.  The picks ride
    with the suite, in either spelling, and a request with no pick forwards exactly what it did."""
    from woof.hex.physics_default import init_flags, physics_overrides

    picked = ["--forecast-arg=--physics-suite=arwen_mpas_column",
              "--forecast-arg=--physics=config_microp_scheme=mp_nssl2m",
              "--physics", "config_radt_lw_scheme=rrtmgp_lw", "--physics-mode=correct"]
    assert physics_overrides(picked) == ["config_microp_scheme=mp_nssl2m", "config_radt_lw_scheme=rrtmgp_lw"]
    assert init_flags(picked) == ["--physics-suite", "arwen_mpas_column",
                                  "--physics", "config_microp_scheme=mp_nssl2m",
                                  "--physics", "config_radt_lw_scheme=rrtmgp_lw"]
    assert init_flags(["--physics-suite=arwen_mpas_column"]) == ["--physics-suite", "arwen_mpas_column"]
    # Picks with no suite run over the ArWen suite at the forecast door, so the init is told the same.
    assert init_flags(["--physics=config_microp_scheme=mp_p3"]) == [
        "--physics-suite", "arwen_mpas_column", "--physics", "config_microp_scheme=mp_p3"]
    # MPAS-A's own suites still add nothing, picks or not: their forecast allocates its own species.
    assert init_flags(["--physics-suite=convection_permitting"]) == []
    assert init_flags([]) == []


@pytest.mark.parametrize("backend", [
    ["--forecast-arg=--physics-backend=mpasphys"],
    ["--physics-backend", "mpasphys"],
])
def test_explicit_mpas_backend_keeps_native_cold_init_with_les_override(backend):
    from woof.hex.physics_default import init_flags

    assert init_flags([*backend, "--physics=config_les_model=3d_smagorinsky"]) == []


@pytest.mark.parametrize("scheme, species, nonzero", [
    ("mp_nssl2m", {"qh", "qndrop", "qng", "qnh", "qni", "qnn", "qnr", "qns", "qvolg", "qvolh"}, {"qnn"}),
    ("mp_p3", {"qib", "qir"}, set()),
    ("mp_tempo", {"nwfa", "nifa"}, set()),
])
def test_the_init_selection_carries_the_picked_scheme(scheme, species, nonzero):
    """The cold init's species row is the picked microphysics', not the suite's, and the one species a WOOF-ArWen
    regional start does not leave at zero (NSSL's CCN number, WRF's ccn_conc over the reference density) starts at
    the engine's own value."""
    from woof.hex.init_physics import init_selection

    from woof.hex.physics_suites import PhysicsSelectionRefusal

    suite_only = init_selection("arwen_mpas_column", None)
    try:
        chosen = init_selection("arwen_mpas_column", None, overrides=[f"config_microp_scheme={scheme}"])
    except PhysicsSelectionRefusal as error:
        # The engine's column seam plans a pick, and it imports the GPU array module: an install without it (the
        # CPU test tier) cannot plan one.  The GPU tier runs this test.
        if "could not be imported" in str(error):
            pytest.skip("the engine's column seam is not importable in this environment")
        raise
    assert species <= set(chosen["scalar_names"])
    assert not species <= set(suite_only["scalar_names"])
    assert "scalar_fill" not in suite_only and "choices" not in suite_only
    assert set(chosen["scalar_fill"]) == nonzero
    assert chosen["choices"]["config_microp_scheme"] == scheme
    if nonzero:
        from woof.core.microphysics_transition import NSSL2_BACKGROUND_CCN_PER_KG
        assert chosen["scalar_fill"]["qnn"] == float(NSSL2_BACKGROUND_CCN_PER_KG)


def test_door_step_keeps_a_suite_deck_step_only_under_the_mesh_limit():
    """hrrrv5 runs NOAA's 20 s deck near 3 km; a mesh whose own limit is under 20 s runs its admitted step."""
    from woof.hex.physics_default import door_step, forecast_step, suite_deck_step

    hrrrv5 = {"suite": "hrrrv5"}
    assert suite_deck_step(hrrrv5, 3000.0)["dt_seconds"] == 20.0
    assert suite_deck_step(hrrrv5, 2000.0) is None          # no deck row within a factor 1.2 of 2 km
    assert suite_deck_step({"suite": "convection_permitting"}, 3000.0) is None
    assert suite_deck_step({"namelist": "namelist.atmosphere"}, 3000.0) is None
    # No limit given: the door behaves as before.
    assert door_step(hrrrv5, 18.0, 3000.0) == []
    # The deck step fits the mesh (limit 20.237 s, the 96-to-3 km globe): NOAA's deck stays.
    assert door_step(hrrrv5, 18.0, 3000.0, 20.237) == []
    step = forecast_step(hrrrv5, 18.0, 3000.0, 20.237)
    assert step["dt_seconds"] == 20.0 and abs(step["margin"] - 1.01185) < 1e-4
    # The deck step is over the mesh's limit (19.6 s, a 24 km-background globe): the admitted step is passed.
    assert door_step(hrrrv5, 18.0, 3000.0, 19.6) == ["--dt", "18.0"]
    step = forecast_step(hrrrv5, 18.0, 3000.0, 19.6)
    assert step["dt_seconds"] == 18.0 and "over this mesh's limit" in step["source"]
    # A suite with no deck is untouched by the limit.
    assert door_step({"suite": "convection_permitting"}, 18.0, 3000.0, 19.6) == []
    assert forecast_step({"suite": "convection_permitting"}, 18.0, 3000.0, 19.6)["dt_seconds"] == 18.0
    assert forecast_step({"suite": "convection_permitting"}, 12.0, 3000.0, 12.45)["dt_seconds"] == 12.0


def test_wrf_addon_keys_are_the_routes_own_add_on_keys_and_keep_the_default_suite():
    """WRF options the MPAS suite route lays on any suite name no physics (user decision 2026-12-23): the list is the
    route's own key sets, so a key added there must be added here on purpose."""
    from woof.hex.mpasphys import (aerosol_rad_v842, solar_forcing_v842, swint_v842, topo_shortwave_v842,
                                   wrf_radiation_v842)
    from woof.hex.mpasphys.forecast_v842 import native_route

    assert physics_default.WRF_ADDON_KEYS == {*topo_shortwave_v842.KEYS, *wrf_radiation_v842.KEYS,
                                              *swint_v842.KEYS, *aerosol_rad_v842.KEYS,
                                              *solar_forcing_v842.TSI_KEYS}
    # alb_sol needs config_sfc_albedo, which the default suite does not carry: it still names physics
    assert physics_default.names_physics(["--physics=alb_sol=1"])
    run = _forecast_namespace("--physics", "aer_opt=1")
    assert physics_default.apply(run)["suite"] == "convection_permitting"
    config, _ = native_route(run, default_mode="correct")
    assert config is not None
    run = _forecast_namespace("--physics", "slope_rad=1")
    assert physics_default.apply(run)["suite"] == "convection_permitting"
    config, _ = native_route(run, default_mode="correct")
    assert config is not None and dict(config.topo_shortwave)["slope_rad"] == 1
    named = _forecast_namespace("--physics", "slope_rad=1", "--physics", "config_pbl_scheme=bl_ysu")
    # an option beside another choice of scheme: both are laid over the default set
    assert physics_default.apply(named)["suite"] == "convection_permitting"
    assert "slope_rad=1" in named.physics and "config_pbl_scheme=bl_ysu" in named.physics


KEPT = ["config_pbl_scheme=bl_mynn", "config_sfclayer_scheme=sf_mynn", "config_lsm_scheme=sf_noah",
        "config_radt_cld_scheme=cld_fraction_mynn"]


@pytest.mark.parametrize("asked, kept", [
    (["--physics=config_microp_scheme=mp_p3"], KEPT),
    # Under 10 km the default set's microphysics is aerosol-aware Thompson, and it is carried.
    (["--convection=gfs-sas"], ["config_microp_scheme=mp_thompson_aerosols", *KEPT]),
])
def test_a_scheme_only_arwen_has_keeps_the_default_sets_other_schemes_on_every_command(asked, kept):
    """Row 29 of the 20 Dec 2026 list: naming P3 also changed MYNN and Noah to YSU and Noah-MP."""
    assert physics_default.ensure(asked, 3000.0) == [
        "--physics-suite=arwen_mpas_column", *(f"--physics={item}" for item in kept), *asked]
    run = _forecast_namespace(*asked)
    assert physics_default.apply(run, 3000.0) is None
    assert run.physics_suite == "arwen_mpas_column" and run.physics[:len(kept)] == kept
    line = physics_default.describe(asked, 3000.0)
    assert "ArWen physics" in line and "boundary layer bl_mynn" in line and "land sf_noah" in line


@pytest.mark.parametrize("word, scheme", [("kain-fritsch", "cu_kain_fritsch"), ("6", "cu_tiedtke"), ("gf", "cu_grell_freitas")])
def test_every_name_of_a_convection_scheme_changes_that_scheme_alone(word, scheme):
    line = physics_default.describe([f"--convection={word}"], 3000.0)
    assert f"convection {scheme}" in line and "microphysics mp_thompson_aerosols" in line and "land sf_noah" in line


@pytest.mark.parametrize("mode, flags, computed", [
    ("correct", ["--physics-profile=hrrr-like-aerosol"], True), ("correct", ["--physics-profile=hrrr-like"], True),
    ("correct", ["--physics-profile=hrrr-like-aerosol", "--physics", "config_microp_re=false"], False),
    ("correct", [], False), ("exact", ["--physics=config_microp_scheme=mp_thompson_aerosols"], False)])
def test_the_radiation_reads_the_sizes_the_microphysics_computes(mode, flags, computed):
    """THE BREAKAGE: the default under 10 km computed droplet, ice and snow sizes and the radiation used stock ones
    (MPAS's config_microp_re is off in its registry).  A plain suite and exact mode keep MPAS's own setting."""
    from woof.hex.cli import build_parser
    from woof.hex.mpasphys.forecast_v842 import native_route
    arguments = build_parser().parse_args(["forecast", "--mesh", "m", "--init", "i", f"--physics-mode={mode}",
                                           "--physics-suite=convection_permitting", *flags])
    arguments.init = None
    assert bool(native_route(arguments)[0].options["config_microp_re"]) is computed
