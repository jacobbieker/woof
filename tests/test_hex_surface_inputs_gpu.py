"""CLM lake on the hex generic seam IS WRF's lake kernel on the same inputs.

The hex forecast seals the lake's per-cell inputs (woof.hex.surface_inputs)
into the suite constructor, which hands them to the engine's generic column
seam as initialize_physics keywords.  This test builds the seam through that
sealed constructor, steps it, and replays every lake call through WRF's own
lake column kernel (woof.core.lake: lakeini, then the lake step) on a WRF-shaped
(2, 4) grid holding the same cells: the initial lake state and every step's
lake state and surface outputs agree bit for bit.
"""

from __future__ import annotations

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

import mpas_column_physics_cases as cases  # noqa: E402
from conftest import requires_water_blend_bridge  # noqa: E402
from woof.core import mpas_column_suite as suite  # noqa: E402

NZ, NCOL, DT = cases.NZ, cases.NCOL, cases.DT
GRID = (2, 4)
LAKES = np.array([1, 0, 0, 1, 0, 1, 0, 0], dtype=bool)
DEPTH = np.array([12.5, 10.0, 10.0, 3.25, 10.0, 41.0, 10.0, 10.0], np.float32)


def _physics():
    return dict(suite.MPAS_DEFAULT_PHYSICS, sf_lake_physics=1)


def _mapping(physics, surface_inputs):
    plan = suite.column_physics_plan(
        physics, n_levels=NZ, dt=DT, radiation_seconds=120.0,
        surface_pbl_seconds=DT)
    surface = cases.surface(plan)
    surface["landmask"][LAKES] = 0.0
    surface["xland"][LAKES] = 2.0
    surface["ivgtyp"][LAKES] = 17
    surface["isltyp"][LAKES] = 14
    surface["tsk"][LAKES] = 284.0
    rng = np.random.default_rng(2)
    values = {
        "n_levels": NZ, "n_columns": NCOL, "dt": DT,
        "radiation_seconds": 120.0, "surface_pbl_seconds": DT,
        "cumulus_seconds": None, "cumulus_scheme": None,
        "microphysics_scheme": "wsm6", "start_time": cases.START,
        "p_top_pa": cases.P_TOP, "dx_m": 12000.0, "gf_ishallow": 0,
        "wsm6_hail_opt": 0, "fractional_seaice": None,
        "orographic_statistics": None, "xice_threshold": 0.5,
        "radiation_scheme": "rrtmg_legacy", "surface_layer_scheme": "mm5_revised",
        "land_surface_scheme": "noahmp", "pbl_scheme": "ysu", "drag_scheme": "off",
        "latitude_deg": np.full(NCOL, 44.0, np.float32),
        "longitude_deg": np.full(NCOL, -84.0, np.float32),
        "terrain_height_m": rng.uniform(170.0, 200.0, NCOL).astype(np.float32),
        "z_interface_nominal_m": np.linspace(0.0, cases.ZTOP, NZ + 1),
        "dx_column_m": np.full(NCOL, 12000.0, np.float32),
        "physics": physics,
        **{name: np.asarray(value) for name, value in surface.items()},
    }
    if surface_inputs is not None:
        values["surface_inputs"] = surface_inputs
    return values


def _inputs():
    return {"lakemask": LAKES.astype(np.float32), "lake_mask_flag": 1,
            "lake_depth": DEPTH.copy(), "lake_depth_flag": 1}


def _seal(values):
    from woof.hex.cuda_suite_physics_v841 import SealedSuiteConstructorV841

    return SealedSuiteConstructorV841.from_mapping(values)


def test_the_sealed_constructor_refuses_a_lake_run_without_its_inputs():
    with pytest.raises(ValueError, match="missing .*lakemask"):
        _seal(_mapping(_physics(), None))
    without = _seal(_mapping(dict(suite.MPAS_DEFAULT_PHYSICS), None))
    assert "surface_inputs" not in without.receipt()
    with pytest.raises(ValueError, match="extra .*lake_depth"):
        _seal(_mapping(dict(suite.MPAS_DEFAULT_PHYSICS), _inputs()))
    sealed = _seal(_mapping(_physics(), _inputs()))
    assert sealed.receipt()["surface_inputs"] == [
        "lake_depth", "lake_depth_flag", "lake_mask_flag", "lakemask"]
    other = _inputs()
    other["lake_depth"][0] = 13.0
    assert _seal(_mapping(_physics(), other)).identity_sha256 != sealed.identity_sha256


def _host(value):
    return cp.asnumpy(cp.asarray(value)).copy()


@requires_water_blend_bridge
def test_hex_lake_columns_are_wrf_lake_kernel_columns():
    from woof.core.lake import initialize_lake
    from woof.core.lake_schema import LAKE_OUTPUT_LAYOUT

    sealed = _seal(_mapping(_physics(), _inputs()))
    kwargs = sealed.arwen_kwargs()
    np.testing.assert_array_equal(kwargs["surface"]["lake_depth"], DEPTH)
    seam = suite.run_mpas_column_physics(**kwargs)
    driver = seam._driver
    lake = driver.lake
    assert lake is not None and lake.column_count == int(LAKES.sum())
    fields = driver.fields
    initial = {name: _host(fields[name]) for name in ("lake_columns", "lake_static")}

    calls = []
    step = lake.step

    def capture(fields, atmosphere, *, dt, precipitation):
        before = {name: _host(fields[name]) for name, _ in LAKE_OUTPUT_LAYOUT}
        forcing = {name: _host(fields[name]) for name in ("glw", "emiss", "swdown")}
        forcing["albedo_in"] = _host(fields["albedo"])
        atm = {name: _host(atmosphere[name][:2]) for name in
               ("temperature", "p_interface", "dz", "qv", "u", "v")}
        rain = _host(precipitation)
        step(fields, atmosphere, dt=dt, precipitation=precipitation)
        after = {name: _host(fields[name]) for name, _ in LAKE_OUTPUT_LAYOUT}
        after["lake_columns"] = _host(fields["lake_columns"])
        calls.append((dt, before, forcing, atm, rain, after))

    lake.step = capture
    frames = cases.run(cp, seam, 4)
    assert not cases._finite(frames)
    assert calls, "the lake was never called"

    # WRF: lakeini on a (2, 4) grid of the same cells, from the same inputs.
    def grid(values):
        values = np.asarray(values)
        return cp.asarray(values.reshape(values.shape[:-2] + GRID)
                          if values.ndim >= 2 and values.shape[-2] == 1
                          else values.reshape(values.shape[:-1] + GRID))

    host = kwargs["surface"]
    wrf = {"tsk": grid(host["tsk"]), "isltyp": grid(host["isltyp"]),
           "snow": grid(host["snow"]), "xice": grid(host["xice"]),
           "lakemask": grid(host["lakemask"])}
    replay = initialize_lake(
        wrf, latitude=grid(kwargs["latitude_deg"]),
        lake_depth=grid(host["lake_depth"]), lake_depth_flag=1,
        use_lakedepth=1, lakedepth_default=50.0, iswater=17, xice_threshold=0.5)
    for name, value in initial.items():
        np.testing.assert_array_equal(
            _host(wrf[name]).view(np.uint32),
            value.reshape(value.shape[:-2] + GRID).view(np.uint32), err_msg=name)

    for index, (dt, before, forcing, atm, rain, after) in enumerate(calls):
        for name, value in before.items():
            wrf[name] = grid(value)
        wrf["glw"], wrf["emiss"], wrf["swdown"] = (
            grid(forcing["glw"]), grid(forcing["emiss"]), grid(forcing["swdown"]))
        wrf["albedo"] = grid(forcing["albedo_in"])
        replay.step(wrf, {name: grid(value) for name, value in atm.items()},
                    dt=dt, precipitation=grid(rain))
        for name, value in after.items():
            np.testing.assert_array_equal(
                _host(wrf[name]).view(np.uint32),
                value.reshape(value.shape[:-2] + GRID).view(np.uint32),
                err_msg=f"lake call {index}: {name}")


def _lake_seam():
    return suite.run_mpas_column_physics(
        **_seal(_mapping(_physics(), _inputs())).arwen_kwargs())


@requires_water_blend_bridge
def test_the_lake_seam_restarts_bit_identically():
    from woof.core.lake_schema import LAKE_OUTPUT_LAYOUT

    names = ("lake_columns", *(name for name, _ in LAKE_OUTPUT_LAYOUT))
    reference_seam = _lake_seam()
    reference = []
    fields, species = cases.profile(cp, reference_seam.plan)
    theta = fields["theta"].copy()
    for _ in range(4):
        reference_seam.run_phase1(
            dt=DT, u=fields["u"], v=fields["v"], theta=theta,
            pressure=fields["pressure"],
            pressure_interface=fields["pressure_interface"],
            z_interface=fields["z_interface"], w=fields["w"],
            rho_dry=fields["rho_dry"], species=species)
        reference_seam.run_phase2(
            theta=theta, pressure=fields["pressure"],
            z_interface=fields["z_interface"], w=fields["w"],
            rho_dry=fields["rho_dry"], species=species)
        reference.append({
            "theta": _host(theta),
            "species": {name: _host(value) for name, value in species.items()},
            **{name: _host(reference_seam._driver.fields[name]) for name in names}})
    first = _lake_seam()
    cases.run(cp, first, 2)
    payload = first.export_state()
    assert any("lake_columns" in key for key in payload["arrays"])
    second = _lake_seam()
    second.restore_state(payload)
    fields, _ = cases.profile(cp, second.plan)
    theta = cp.asarray(reference[1]["theta"])
    species = {name: cp.asarray(reference[1]["species"][name])
               for name in second.plan.species}
    for step in (2, 3):
        second.run_phase1(
            dt=DT, u=fields["u"], v=fields["v"], theta=theta,
            pressure=fields["pressure"],
            pressure_interface=fields["pressure_interface"],
            z_interface=fields["z_interface"], w=fields["w"],
            rho_dry=fields["rho_dry"], species=species)
        second.run_phase2(
            theta=theta, pressure=fields["pressure"],
            z_interface=fields["z_interface"], w=fields["w"],
            rho_dry=fields["rho_dry"], species=species)
        np.testing.assert_array_equal(_host(theta).view(np.uint32),
                                      reference[step]["theta"].view(np.uint32))
        for name in names:
            np.testing.assert_array_equal(
                _host(second._driver.fields[name]).view(np.uint32),
                reference[step][name].view(np.uint32), err_msg=f"step {step} {name}")


URBAN = np.array([1, 1, 0, 1, 0, 0, 1, 0], dtype=bool)
FRC = np.array([0.81, 0.405, 0.0, 0.9, 0.0, 0.0, 0.27, 0.0], np.float32)


def _urban_mapping():
    physics = dict(suite.MPAS_DEFAULT_PHYSICS, sf_urban_physics=1)
    values = _mapping(physics, {"frc_urb2d": FRC.copy()})
    for name in ("landmask", "xland", "isltyp", "tsk"):
        values[name] = np.asarray(cases.surface(suite.column_physics_plan(
            physics))[name]).copy()
    values["ivgtyp"] = np.where(URBAN, 13, 10).astype(np.int32)
    return values


def test_the_urban_seam_refuses_without_its_fraction_and_carries_it():
    values = _urban_mapping()
    sealed = _seal(values)
    assert sealed.receipt()["surface_inputs"] == ["frc_urb2d"]
    values.pop("surface_inputs")
    with pytest.raises(ValueError, match="missing .*frc_urb2d"):
        _seal(values)


def test_hex_urban_columns_are_wrf_urban_twin_columns():
    """Every SLUCM call on the hex seam equals WRF's urban model replayed on a
    twin built by the same urban_param_init/urban_var_init from the same
    staged FRC_URB2D (tools/hex_urban_twin.py, run in-process here)."""
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "tools" / "hex_urban_twin.py"
    spec = importlib.util.spec_from_file_location("hex_urban_twin", path)
    twin = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(twin)
    summary: dict = {}
    restore = twin._install(summary)
    try:
        seam = suite.run_mpas_column_physics(**_seal(_urban_mapping()).arwen_kwargs())
        frc = _host(seam._driver.urban.fields["frc_urb2d"]).reshape(-1)
        # urban_var_init keeps the staged fraction on the urban cells.
        np.testing.assert_array_equal(frc[URBAN], FRC[URBAN])
        frames = cases.run(cp, seam, 4)
    finally:
        restore()
    assert not cases._finite(frames)
    assert summary["calls_after_lsm"] >= 1
    assert not any(summary["initial_words_differing"].values()), summary
    assert not any(summary["step_words_differing"].values()), {
        key: value for key, value in summary["step_words_differing"].items() if value}


def test_the_urban_seam_restarts_bit_identically():
    def make():
        return suite.run_mpas_column_physics(**_seal(_urban_mapping()).arwen_kwargs())

    def step(seam, theta, species, fields):
        seam.run_phase1(
            dt=DT, u=fields["u"], v=fields["v"], theta=theta,
            pressure=fields["pressure"],
            pressure_interface=fields["pressure_interface"],
            z_interface=fields["z_interface"], w=fields["w"],
            rho_dry=fields["rho_dry"], species=species)
        seam.run_phase2(
            theta=theta, pressure=fields["pressure"],
            z_interface=fields["z_interface"], w=fields["w"],
            rho_dry=fields["rho_dry"], species=species)

    reference_seam = make()
    names = tuple(reference_seam._driver.urban.names)
    fields, species = cases.profile(cp, reference_seam.plan)
    theta = fields["theta"].copy()
    reference = []
    for _ in range(4):
        step(reference_seam, theta, species, fields)
        reference.append({
            "theta": _host(theta),
            "species": {name: _host(value) for name, value in species.items()},
            **{name: _host(reference_seam._driver.fields[name]) for name in names}})
    first = make()
    cases.run(cp, first, 2)
    payload = first.export_state()
    second = make()
    second.restore_state(payload)
    fields, _ = cases.profile(cp, second.plan)
    theta = cp.asarray(reference[1]["theta"])
    species = {name: cp.asarray(reference[1]["species"][name])
               for name in second.plan.species}
    for index in (2, 3):
        step(second, theta, species, fields)
        np.testing.assert_array_equal(_host(theta).view(np.uint32),
                                      reference[index]["theta"].view(np.uint32))
        for name in names:
            a, b = _host(second._driver.fields[name]), reference[index][name]
            np.testing.assert_array_equal(a, b, err_msg=f"step {index} {name}")


#: use_wudapt_lcz = 1: the init's ivgtyp (ISURBAN 13 on the urban cells) and
#: the sidecar's LU_INDEX, which types the urban cells by Local Climate Zone;
#: the last urban cell held no LCZ pixel and keeps ISURBAN (UTYPE 5).
LCZ_INDEX = np.array([51, 56, 10, 58, 10, 10, 13, 10], np.int32)
LCZ_UTYPE = np.array([1, 6, 0, 8, 0, 0, 5, 0], np.int32)


def _lcz_mapping(option):
    physics = dict(suite.MPAS_DEFAULT_PHYSICS, sf_urban_physics=option,
                   use_wudapt_lcz=1)
    inputs = {"ivgtyp": LCZ_INDEX.copy()}
    if option == 1:
        inputs["frc_urb2d"] = FRC.copy()
    values = _mapping(physics, inputs)
    for name in ("landmask", "xland", "isltyp", "tsk"):
        values[name] = np.asarray(cases.surface(suite.column_physics_plan(
            physics))[name]).copy()
    values["ivgtyp"] = np.where(URBAN, 13, 10).astype(np.int32)
    return values


def test_the_lcz_seam_refuses_without_its_classes_and_carries_them():
    values = _lcz_mapping(1)
    assert _seal(values).receipt()["surface_inputs"] == ["frc_urb2d", "ivgtyp"]
    values["surface_inputs"].pop("ivgtyp")
    with pytest.raises(ValueError, match="missing .*ivgtyp"):
        _seal(values)
    values = _lcz_mapping(2)
    assert _seal(values).receipt()["surface_inputs"] == ["ivgtyp"]
    values["surface_inputs"]["frc_urb2d"] = FRC.copy()
    with pytest.raises(ValueError, match="extra .*frc_urb2d"):
        _seal(values)


@pytest.mark.parametrize("option", [1, 2])
def test_hex_lcz_columns_are_wrf_urban_twin_columns(option):
    """With use_wudapt_lcz = 1 the seam's land use is the sidecar's LU_INDEX:
    urban_var_init types each urban cell by its LCZ class (URBPARM_LCZ.TBL),
    and every urban call equals WRF's urban model replayed on a twin built
    from the same fields (tools/hex_urban_twin.py, in-process)."""
    import importlib.util
    from pathlib import Path

    from woof.core.urban_tables import load_urban_params

    path = Path(__file__).resolve().parents[1] / "tools" / "hex_urban_twin.py"
    spec = importlib.util.spec_from_file_location("hex_urban_twin", path)
    twin = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(twin)
    summary: dict = {}
    restore = twin._install(summary)
    try:
        seam = suite.run_mpas_column_physics(**_seal(_lcz_mapping(option)).arwen_kwargs())
        fields = seam._driver.urban.fields
        np.testing.assert_array_equal(
            _host(fields["utype_urb2d"]).reshape(-1), LCZ_UTYPE)
        frc = _host(fields["frc_urb2d"]).reshape(-1)
        if option == 1:
            # SLUCM keeps the staged LCZ-table fraction on the urban cells.
            np.testing.assert_array_equal(frc[URBAN], FRC[URBAN])
        else:
            table = load_urban_params(option, 1).FRC_URB_TBL
            np.testing.assert_array_equal(
                frc[URBAN], np.asarray(table, np.float32)[LCZ_UTYPE[URBAN] - 1])
        frames = cases.run(cp, seam, 4)
    finally:
        restore()
    assert not cases._finite(frames)
    assert summary["calls_after_lsm"] >= 1
    assert not any(summary["initial_words_differing"].values()), summary
    assert not any(summary["step_words_differing"].values()), {
        key: value for key, value in summary["step_words_differing"].items() if value}


def test_the_lcz_seam_restarts_bit_identically():
    def make():
        return suite.run_mpas_column_physics(**_seal(_lcz_mapping(1)).arwen_kwargs())

    def step(seam, theta, species, fields):
        seam.run_phase1(
            dt=DT, u=fields["u"], v=fields["v"], theta=theta,
            pressure=fields["pressure"],
            pressure_interface=fields["pressure_interface"],
            z_interface=fields["z_interface"], w=fields["w"],
            rho_dry=fields["rho_dry"], species=species)
        seam.run_phase2(
            theta=theta, pressure=fields["pressure"],
            z_interface=fields["z_interface"], w=fields["w"],
            rho_dry=fields["rho_dry"], species=species)

    reference_seam = make()
    names = tuple(reference_seam._driver.urban.names)
    fields, species = cases.profile(cp, reference_seam.plan)
    theta = fields["theta"].copy()
    reference = []
    for _ in range(4):
        step(reference_seam, theta, species, fields)
        reference.append({
            "theta": _host(theta),
            "species": {name: _host(value) for name, value in species.items()},
            **{name: _host(reference_seam._driver.fields[name]) for name in names}})
    first = make()
    cases.run(cp, first, 2)
    payload = first.export_state()
    second = make()
    second.restore_state(payload)
    fields, _ = cases.profile(cp, second.plan)
    theta = cp.asarray(reference[1]["theta"])
    species = {name: cp.asarray(reference[1]["species"][name])
               for name in second.plan.species}
    for index in (2, 3):
        step(second, theta, species, fields)
        np.testing.assert_array_equal(_host(theta).view(np.uint32),
                                      reference[index]["theta"].view(np.uint32))
        for name in names:
            a, b = _host(second._driver.fields[name]), reference[index][name]
            np.testing.assert_array_equal(a, b, err_msg=f"step {index} {name}")


def _mosaic_mapping(landusef=True):
    physics = dict(suite.MPAS_DEFAULT_PHYSICS, sf_surface_physics=2,
                   sf_surface_mosaic=1)
    stack = np.zeros((21, NCOL), np.float32)
    # Mixed cells: grass with cropland and shrubs, two of them part urban.
    stack[9] = [0.6, 0.5, 1.0, 0.4, 0.7, 0.3, 0.8, 0.5]
    stack[11] = [0.3, 0.2, 0.0, 0.4, 0.3, 0.5, 0.0, 0.25]
    stack[6] = 1.0 - stack[9] - stack[11]
    stack[12, 1], stack[6, 1] = 0.2, stack[6, 1] - 0.2
    values = _mapping(physics, {"landusef": stack} if landusef else None)
    values["land_surface_scheme"] = "noah"
    return values


def test_the_mosaic_seam_refuses_without_landusef():
    with pytest.raises(ValueError, match="missing .*landusef"):
        _seal(_mosaic_mapping(landusef=False))


def _twin_module(name):
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "tools" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_hex_mosaic_tiles_are_wrf_mosaic_twin_tiles():
    summary: dict = {}
    restore = _twin_module("hex_mosaic_twin")._install(summary)
    try:
        seam = suite.run_mpas_column_physics(**_seal(_mosaic_mapping()).arwen_kwargs())
        assert seam._driver.noah_mosaic is not None
        frames = cases.run(cp, seam, 4)
    finally:
        restore()
    assert not cases._finite(frames)
    assert summary["calls"] >= 1 and summary["tile_arrays"] > 0
    assert not any(summary["initial_words_differing"].values()), summary
    assert not any(summary["step_words_differing"].values()), {
        key: value for key, value in summary["step_words_differing"].items() if value}


def test_the_mosaic_seam_restarts_bit_identically():
    def make():
        return suite.run_mpas_column_physics(**_seal(_mosaic_mapping()).arwen_kwargs())

    def step(seam, theta, species, fields):
        seam.run_phase1(
            dt=DT, u=fields["u"], v=fields["v"], theta=theta,
            pressure=fields["pressure"],
            pressure_interface=fields["pressure_interface"],
            z_interface=fields["z_interface"], w=fields["w"],
            rho_dry=fields["rho_dry"], species=species)
        seam.run_phase2(
            theta=theta, pressure=fields["pressure"],
            z_interface=fields["z_interface"], w=fields["w"],
            rho_dry=fields["rho_dry"], species=species)

    reference_seam = make()
    names = tuple(key for key in reference_seam._driver.fields if key.endswith("_mosaic"))
    assert names
    fields, species = cases.profile(cp, reference_seam.plan)
    theta = fields["theta"].copy()
    reference = []
    for _ in range(4):
        step(reference_seam, theta, species, fields)
        reference.append({
            "theta": _host(theta),
            "species": {name: _host(value) for name, value in species.items()},
            **{name: _host(reference_seam._driver.fields[name]) for name in names}})
    first = make()
    cases.run(cp, first, 2)
    payload = first.export_state()
    second = make()
    second.restore_state(payload)
    fields, _ = cases.profile(cp, second.plan)
    theta = cp.asarray(reference[1]["theta"])
    species = {name: cp.asarray(reference[1]["species"][name])
               for name in second.plan.species}
    for index in (2, 3):
        step(second, theta, species, fields)
        np.testing.assert_array_equal(_host(theta).view(np.uint32),
                                      reference[index]["theta"].view(np.uint32))
        for name in names:
            np.testing.assert_array_equal(
                _host(second._driver.fields[name]), reference[index][name],
                err_msg=f"step {index} {name}")


def test_the_mosaic_seam_reads_the_drivers_resolved_landmask():
    """An omitted landmask is initialize_physics' default (land); the tile
    door reads the driver's resolved mask, so the seam builds either way."""
    kwargs = _seal(_mosaic_mapping()).arwen_kwargs()
    kwargs["surface"] = {key: value for key, value in kwargs["surface"].items()
                         if key != "landmask"}
    seam = suite.run_mpas_column_physics(**kwargs)
    assert seam._driver.noah_mosaic is not None


IRRIGATED = np.float32([60.0, 0.0, 25.0, 100.0, 0.0, 12.5, 80.0, 0.0])


def _irrigation_mapping(scheme, *, inputs=True):
    # The seam's start is 2026-10-03 18:00 (julian day 276): a window from
    # 18 UTC on days 200..300 irrigates on every one of the test's steps.
    physics = dict(suite.MPAS_DEFAULT_PHYSICS, sf_surf_irr_scheme=scheme,
                   irr_daily_amount=8.0, irr_start_hour=18, irr_num_hours=4,
                   irr_start_julianday=200, irr_end_julianday=300, irr_freq=1,
                   irr_ph=0)
    return _mapping(physics, {"irrigation": IRRIGATED.copy(),
                              "irr_ph_field": np.zeros(NCOL, np.int32)}
                    if inputs else None)


def test_the_irrigation_seam_refuses_without_its_percentage():
    with pytest.raises(ValueError, match="missing .*irrigation"):
        _seal(_irrigation_mapping(2, inputs=False))


@pytest.mark.parametrize("scheme", [2, 3], ids=["drip", "sprinkler"])
def test_hex_irrigation_columns_are_wrf_irrigation_twin_columns(scheme):
    summary: dict = {}
    restore = _twin_module("hex_irrigation_twin")._install(summary)
    try:
        seam = suite.run_mpas_column_physics(
            **_seal(_irrigation_mapping(scheme)).arwen_kwargs())
        np.testing.assert_array_equal(
            _host(seam._driver.fields["irrigation"]).reshape(-1), IRRIGATED)
        frames = cases.run(cp, seam, 4)
    finally:
        restore()
    assert not cases._finite(frames)
    assert summary["calls"] >= 1 and summary["calls_adding_water"] >= 1, summary
    assert not any(summary["step_words_differing"].values()), summary


def _ruc_mosaic_mapping(inputs=True):
    physics = dict(suite.MPAS_DEFAULT_PHYSICS, sf_surface_physics=3,
                   num_soil_layers=9, mosaic_lu=1, mosaic_soil=1)
    landusef = np.zeros((21, NCOL), np.float32)
    landusef[9] = [0.6, 0.5, 1.0, 0.4, 0.7, 0.3, 0.8, 0.5]
    landusef[11] = 1.0 - landusef[9]
    soilctop = np.zeros((16, NCOL), np.float32)
    soilctop[5] = [0.5, 1.0, 0.25, 0.75, 0.5, 0.0, 1.0, 0.6]
    soilctop[2] = 1.0 - soilctop[5]
    values = _mapping(physics, {"landusef": landusef, "soilctop": soilctop}
                      if inputs else None)
    values["land_surface_scheme"] = "ruc"
    return values


def test_the_ruc_mosaic_seam_refuses_without_its_fractions():
    with pytest.raises(ValueError, match="missing .*landusef"):
        _seal(_ruc_mosaic_mapping(inputs=False))


def test_hex_ruc_mosaic_columns_are_wrf_ruc_twin_columns():
    summary: dict = {}
    restore = _twin_module("hex_ruc_twin")._install(summary)
    try:
        seam = suite.run_mpas_column_physics(**_seal(_ruc_mosaic_mapping()).arwen_kwargs())
        frames = cases.run(cp, seam, 4)
    finally:
        restore()
    assert not cases._finite(frames)
    assert summary["calls"] >= 1 and summary["mosaic_lu"] == summary["mosaic_soil"] == 1
    assert not any(summary["step_words_differing"].values()), {
        key: value for key, value in summary["step_words_differing"].items() if value}


MAVAIL = np.float32([0.15, 0.3, 0.25, 0.1, 0.5, 0.3, 0.02, 1.0])


def _slab_mapping(inputs=True):
    physics = dict(suite.MPAS_DEFAULT_PHYSICS, sf_surface_physics=1,
                   num_soil_layers=5)
    thc = np.float32([0.03, 0.04, 0.03, 0.05, 0.04, 0.03, 0.04, 0.05])
    values = _mapping(physics, {"thermal_inertia": thc, "mavail": MAVAIL} if inputs else None)
    values["land_surface_scheme"] = "slab"
    return values


def _px_mapping(inputs=True):
    physics = dict(suite.MPAS_DEFAULT_PHYSICS, sf_surface_physics=7,
                   sf_sfclay_physics=7, bl_pbl_physics=7, num_soil_layers=2)
    landusef = np.zeros((21, NCOL), np.float32)
    landusef[9] = [0.6, 0.5, 1.0, 0.4, 0.7, 0.3, 0.8, 0.5]
    landusef[11] = 1.0 - landusef[9]
    soilcbot = np.zeros((16, NCOL), np.float32)
    soilcbot[5] = [0.5, 1.0, 0.25, 0.75, 0.5, 0.0, 1.0, 0.6]
    soilcbot[2] = 1.0 - soilcbot[5]
    values = _mapping(physics, {"landusef": landusef, "soilcbot": soilcbot,
                                "mavail": MAVAIL} if inputs else None)
    values["land_surface_scheme"] = "pleim_xiu"
    values["surface_layer_scheme"] = "pleim_xiu"
    values["pbl_scheme"] = "acm2"
    return values


@pytest.mark.parametrize("scheme,mapping,missing", [
    ("slab", _slab_mapping, "thermal_inertia"), ("px", _px_mapping, "landusef")])
def test_hex_land_columns_are_the_wrf_ports_on_the_same_inputs(scheme, mapping, missing):
    with pytest.raises(ValueError, match=f"missing .*{missing}"):
        _seal(mapping(inputs=False))
    summary: dict = {}
    restore = _twin_module("hex_land_twin")._install(scheme, summary)
    try:
        seam = suite.run_mpas_column_physics(**_seal(mapping()).arwen_kwargs())
        frames = cases.run(cp, seam, 4)
    finally:
        restore()
    assert not cases._finite(frames)
    assert summary["calls"] >= 1
    assert not any(summary["step_words_differing"].values()), {
        key: value for key, value in summary["step_words_differing"].items() if value}


def test_hex_topo_wind_1_columns_are_wrf_topo_wind_coefficients():
    """topo_wind = 1 on the hex generic seam: the seam's CTOPO/CTOPO2 are
    woof.core.terrain_drag.topo_wind_coefficients (WRF start_em's kernel) on the
    same terrain, land mask and VAR_SSO, bit for bit, with the terrain
    laplacian taken over the mesh's cellsOnCell, not the columns' index order;
    without the neighbours the seam refuses."""
    from woof.core.terrain_drag import topo_wind_coefficients

    physics = dict(suite.MPAS_DEFAULT_PHYSICS, topo_wind=1)
    values = _mapping(physics, None)
    rng = np.random.default_rng(5)
    var_sso = rng.uniform(50.0, 90000.0, NCOL).astype(np.float32)
    values["orographic_statistics"] = {"VAR_SSO": var_sso}
    with pytest.raises(ValueError, match="cell_neighbours"):
        _seal(values)
    # A shuffled neighbour table, so index order and cellsOnCell disagree.
    order = rng.permutation(NCOL)
    cells = np.full((NCOL, 6), -1, np.int32)
    counts = np.zeros(NCOL, np.int32)
    for slot, shift in enumerate((1, -1, 2, -2)):
        cells[order, slot] = order[(np.arange(NCOL) + shift) % NCOL]
    counts[:] = 4
    counts[order[0]] = 3
    values["cell_neighbours"] = (cells, counts)
    kwargs = _seal(values).arwen_kwargs()
    seam = suite.run_mpas_column_physics(**kwargs)
    drag = seam._driver.terrain_drag
    assert drag is not None and drag.topo_wind == 1
    assert 0.0 <= seam.topo_wind_zeroed_land_fraction <= 1.0
    ht = np.asarray(values["terrain_height_m"], np.float32).reshape(1, NCOL)
    xland = np.asarray(values["xland"], np.float32).reshape(1, NCOL)
    want = topo_wind_coefficients(
        cp.asarray(ht), cp.asarray(xland), topo_wind=1,
        var_sso=cp.asarray(var_sso.reshape(1, NCOL)),
        cells_on_cell=cells, n_edges_on_cell=counts)
    index_order = topo_wind_coefficients(
        cp.asarray(ht), cp.asarray(xland), topo_wind=1,
        var_sso=cp.asarray(var_sso.reshape(1, NCOL)))
    assert not np.array_equal(_host(want[2]), _host(index_order[2]))
    for got, ref in zip((drag.ctopo, drag.ctopo2), want[:2]):
        np.testing.assert_array_equal(
            _host(got).reshape(-1).view(np.uint32),
            _host(ref).reshape(-1).view(np.uint32))
    assert np.any(_host(drag.ctopo) != 1.0)


def test_hex_lake_initial_state_is_wrf_lakeini_from_the_same_source(monkeypatch, tmp_path):
    """lake_state_source on hex R1: the seam binds the source's lake state
    through the same initialize_surface the WRF route runs, and the CLM
    columns are WRF lakeini's from that initial state, bit for bit.  One lake
    cell carries forcing ice, so the source row's ice authority (water dropped,
    source ice kept at the forcing's concentration) is covered too."""
    from types import SimpleNamespace
    from woof.core.lake import initialize_lake
    from woof.ingest import lake_state

    monkeypatch.setenv("WOOF_LAKE_RECEIPT_DIR", str(tmp_path))
    targets = int(LAKES.sum())
    icy = 1  # the second lake cell: forcing ice below xice_threshold
    ramp = np.arange(targets, dtype=np.float64)
    source = {
        "water_temperature": 279.25 + 1.25 * ramp,
        "bottom_temperature": 277.5 - 0.25 * ramp,
        "mixed_layer_depth": 8.0 + 2.5 * ramp,
        "temperature_shape_factor": 0.6 + 0.05 * ramp,
        "ice_thickness": np.where(ramp == icy, 0.25, 0.0),
        "ice_fraction": np.where(ramp == icy, 1.0, 0.0),
        "ice_temperature": np.where(ramp == icy, 270.5, 273.16),
    }
    asked = []

    def fake(name, valid_time, lat, lon, *, forcing_ice=None, **kwargs):
        asked.append((name, len(lat), None if forcing_ice is None
                      else np.asarray(forcing_ice).copy()))
        values = {k: v.copy() for k, v in source.items()}
        counts = lake_state.apply_ice_authority(values, forcing_ice)
        return values, dict(schema="gpuwm.lake-init.v1", status="bound", source=name,
                            ice_authority=dict(rule="forcing", **counts))

    monkeypatch.setattr(lake_state, "load_state", fake)
    physics = dict(_physics(), lake_state_source="era5")
    mapping = _mapping(physics, _inputs())
    forcing_ice = np.zeros(targets, np.float32)
    forcing_ice[icy] = 0.3
    xice = np.asarray(mapping["xice"], np.float32).reshape(-1).copy()
    xice[LAKES] = forcing_ice
    mapping["xice"] = xice.reshape(np.shape(mapping["xice"]))
    sealed = _seal(mapping)
    kwargs = sealed.arwen_kwargs()
    seam = suite.run_mpas_column_physics(**kwargs)
    driver = seam._driver
    assert [entry[:2] for entry in asked] == [("era5", targets)]
    np.testing.assert_array_equal(asked[0][2], forcing_ice)
    receipt = driver.lake_initialization_receipt
    assert receipt["temperature_bound_cells"] == targets - 1
    assert receipt["ice_authority"] == dict(rule="forcing", forcing_ice_cells=1,
                                            source_ice_kept_cells=1)
    tsk = _host(driver.fields["tsk"]).reshape(-1)[LAKES]
    open_water = np.arange(targets) != icy
    np.testing.assert_array_equal(
        tsk[open_water], source["water_temperature"][open_water].astype(np.float32))
    assert tsk[icy] == np.float32(270.5)

    def grid(values):
        return cp.asarray(np.asarray(values).reshape(GRID))

    # WRF: the WRF route's own initialize_surface on a (2, 4) grid of the
    # same cells, with the lake model on as the hex run has it, then lakeini
    # from the initial state it returns.
    host = kwargs["surface"]
    wrf = {"tsk": grid(np.asarray(host["tsk"], np.float32)),
           "sst": grid(np.asarray(host["tsk"], np.float32)),
           "isltyp": grid(host["isltyp"]), "snow": grid(host["snow"]),
           "xice": grid(np.asarray(host["xice"], np.float32)),
           "xicem": grid(np.asarray(host["xice"], np.float32)),
           "xland": grid(np.asarray(host["xland"], np.float32)),
           "lakemask": grid(host["lakemask"])}
    initial_state, *_ = lake_state.initialize_surface(
        wrf, SimpleNamespace(lake_state_source="era5", sf_lake_physics=1),
        valid_time=kwargs["start_time"],
        latitude=grid(kwargs["latitude_deg"]), longitude=grid(kwargs["longitude_deg"]))
    np.testing.assert_array_equal(asked[1][2], forcing_ice)
    initialize_lake(
        wrf, latitude=grid(kwargs["latitude_deg"]),
        lake_depth=grid(host["lake_depth"]), lake_depth_flag=1,
        use_lakedepth=1, lakedepth_default=50.0, iswater=17, xice_threshold=0.5,
        initial_state=initial_state)
    # WRF 4.8.1 lakeini (module_sf_lake.F:5040-5047) zeroes XICE only where
    # it hands the cell to the lake columns (xice > xice_threshold): the
    # icy cell's 0.3 stays in XICE, as do the open cells' zeros.
    expected_xice = np.zeros(targets, np.float32)
    expected_xice[icy] = np.float32(0.3)
    np.testing.assert_array_equal(
        _host(driver.fields["xice"]).reshape(-1)[LAKES], expected_xice)
    for name in ("tsk", "xice"):
        np.testing.assert_array_equal(
            _host(wrf[name]).reshape(-1)[LAKES].view(np.uint32),
            _host(driver.fields[name]).reshape(-1)[LAKES].view(np.uint32), err_msg=name)
    for name in ("lake_columns", "lake_static"):
        value = _host(driver.fields[name])
        np.testing.assert_array_equal(
            _host(wrf[name]).view(np.uint32),
            value.reshape(value.shape[:-2] + GRID).view(np.uint32), err_msg=name)


def test_hex_explicit_lake_source_without_a_lake_mask_is_refused():
    """Without sf_lake_physics = 1 the column route stages no lake mask, so an
    explicit lake_state_source would be accepted and never read."""
    physics = dict(suite.MPAS_DEFAULT_PHYSICS, lake_state_source="era5")
    kwargs = _seal(_mapping(physics, None)).arwen_kwargs()
    with pytest.raises(ValueError, match="accepted and never read"):
        suite.run_mpas_column_physics(**kwargs)
