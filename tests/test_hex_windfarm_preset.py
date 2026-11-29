"""The hex wind-farm rows (``woof hex regional --row windfarm-1km`` / ``windfarm-3km``).

* The rows: a variable-resolution cut centred on the point, the hub-resolving
  wind-energy column (woof.energy.vertical) as a specified vertical, and the
  WRF standard's physics (Thompson, MYNN over the MYNN surface layer, Noah-MP,
  RTE-RRTMGP every 10 min, no cumulus) with fitch_wrf turbines.
* The door: a row's own forecast flags go first and the caller's after; a row
  that requires a ``--physics`` key the caller did not name is refused before
  anything is built; a row without the keys plans exactly as before.
* The physics (GPU, and Metal under WOOF_BACKEND=mlx): the row's selection on
  the row's own 70-level column turns a turbine column's rotor and raises its
  TKE, and leaves every other column without power.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
import pytest

from tests.conftest import requires_gpu

ROWS = ("windfarm-1km", "windfarm-3km")
FARM = "/abs/farm/turbines.csv"


def _row(name):
    from woof.hex.regional_door import load_row

    row, data_dir = load_row(name)
    return row, data_dir


def _plan(tmp_path, *extra):
    from woof.hex.cli import build_parser
    from woof.hex.regional_door import plan

    args = build_parser().parse_args(
        ["regional", "--point", "40.10,-104.80", "--cycle", "2015-04-15T00",
         "--work-dir", str(tmp_path / "work"), *extra])
    return plan(args)


# ---------------------------------------------------------------------------
# the rows and their vertical


@pytest.mark.parametrize("name,levels,dx", [("windfarm-1km", 70, 1000.0),
                                             ("windfarm-3km", 49, 3000.0)])
def test_the_rows_hold_a_hub_resolving_column(name, levels, dx):
    from woof.hex.vertical_spec import load_vertical_spec

    row, data_dir = _row(name)
    assert row["fine_dx_m"] == dx and row["init_source"] == "era5"
    assert row["hours"] == 24 and row["history_every_minutes"] == 15
    spec = load_vertical_spec(data_dir / row["vertical_spec"])
    zw = np.asarray(spec.specified_interfaces_m)
    assert spec.n_vert_levels == levels and zw.size == levels + 1
    # The column's design statement: ten whole layers below 250 m, a 12 m
    # lowest layer, the hub (110 m) inside the rotor ladder, top below 20 km.
    assert (zw[1:] <= 250.0).sum() == 10
    assert 11.0 < zw[1] < 13.0 and spec.ztop_m < 20000.0
    assert spec.rayleigh_damping_start_m < spec.ztop_m


def test_the_specified_interfaces_are_the_wind_energy_column():
    """The rows' interfaces are woof.energy.vertical's WRF compute_eta columns
    (to 0.1 m), the ones the WRF standard runs."""
    from woof.energy.vertical import wind_energy_column
    from woof.hex.vertical_spec import load_vertical_spec

    try:
        columns = {70: wind_energy_column(), 49: wind_energy_column(nz=49),
                   80: wind_energy_column(nz=80, dzbot_m=10.0, dzstretch_s=1.08)}
    except FileNotFoundError as error:     # the compute_eta native bridge is not built here
        pytest.skip(str(error).splitlines()[0])
    data = Path(__file__).resolve().parents[1] / "woof" / "hex" / "data" / "countries"
    for levels, column in columns.items():
        spec = load_vertical_spec(data / f"windfarm-l{levels}-v1.json")
        want = np.round(np.asarray(column.full_level_m, dtype=np.float64), 1)
        assert np.array_equal(np.asarray(spec.specified_interfaces_m), want)


# ---------------------------------------------------------------------------
# the door


def test_the_row_flags_go_first_and_the_callers_after(tmp_path):
    row, _ = _row("windfarm-1km")
    value = _plan(tmp_path, "--row", "windfarm-1km",
                  f"--forecast-arg=--physics=wind_farms={FARM}")
    assert value["forecast_args"] == [*row["forecast_args"], f"--physics=wind_farms={FARM}"]
    assert value["grading"] == {"cull_pad_scale": 8.0}
    assert value["mesh_generator_argv"] == ["--geometry", "1"]
    assert value["background_km"] == 128.0 and value["fine_dx_m"] == 1000.0
    assert value["history_every_minutes"] == 15
    assert value["paths"]["vertical_spec"].endswith("windfarm-l70-v1.json")
    # A caller's word wins over the row's grading.
    value = _plan(tmp_path, "--row", "windfarm-1km", "--cull-pad-scale", "4",
                  f"--forecast-arg=--physics=wind_farms={FARM}")
    assert value["grading"] == {"cull_pad_scale": 4.0}


@pytest.mark.parametrize("name", ROWS)
def test_a_row_without_its_turbine_table_is_refused_before_anything_runs(tmp_path, name):
    from woof.hex.regional_door import RegionalRefusal

    with pytest.raises(RegionalRefusal, match="wind_farms") as caught:
        _plan(tmp_path, "--row", name)
    assert "Nothing was built or downloaded" in str(caught.value)
    assert not (tmp_path / "work").exists()


def test_a_row_without_the_keys_plans_as_before(tmp_path):
    from woof.hex.physics_default import ensure
    from woof.hex.regional_door import _physics_default_flags, _row_forecast_args, _row_grading

    row, _ = _row("point-937m")
    for key in ("forecast_args", "requires_physics", "grading", "geometry"):
        assert key not in row
    from types import SimpleNamespace
    args = SimpleNamespace(forecast_arg=["--physics-suite=rrfs_v2_dev"], transition_factor=None,
                           ring_factor=None, cull_pad_scale=None, geometry=None)
    _row_grading(args, row)
    assert (args.transition_factor, args.ring_factor, args.cull_pad_scale, args.geometry) == (None,) * 4
    assert _row_forecast_args(row, args) == []
    context = {"source": "hrrr", "cold": True}
    assert _physics_default_flags(args, **context, row=row) == _physics_default_flags(args, **context) == ensure(
        ["--physics-suite=rrfs_v2_dev"], context={"geometry": "limited-area", "source": "hrrr", "start": "cold"})


@pytest.mark.parametrize("name", ROWS)
def test_the_row_physics_is_the_wrf_standard_on_the_generic_seam(name):
    from woof.hex.physics_default import physics_overrides
    from woof.hex.physics_suites import PhysicsSelectionRefusal, parse_override, resolve_physics

    row, _ = _row(name)
    flags = row["forecast_args"]
    suite = [item.split("=", 1)[1] for item in flags if item.startswith("--physics-suite=")]
    overrides = dict(parse_override(item) for item in
                     physics_overrides([*flags, f"--physics=wind_farms={FARM}"]))
    try:
        resolved = resolve_physics(suite[0], overrides)
    except PhysicsSelectionRefusal as error:
        if "could not be imported" not in str(error):
            raise
        pytest.skip("the engine's generic column seam is not importable on this backend")
    assert resolved.seam == "engine"
    engine = dict(resolved.engine_physics)
    assert {key: engine[key] for key in ("mp_physics", "bl_pbl_physics", "sf_sfclay_physics",
                                         "sf_surface_physics", "ra_lw_physics", "ra_sw_physics",
                                         "ra_rrtmg_variant", "gwd_opt")} == {
        "mp_physics": 8, "bl_pbl_physics": 5, "sf_sfclay_physics": 5, "sf_surface_physics": 4,
        "ra_lw_physics": 4, "ra_sw_physics": 4, "ra_rrtmg_variant": "rte-rrtmgp", "gwd_opt": 0}
    assert dict(resolved.selectors)["config_convection_scheme"] == "off"
    assert engine["wind_farm_scheme"] == "fitch_wrf" and engine["wind_farms"] == FARM
    assert float(engine["windfarm_tke_factor"]) == 0.25
    assert f"--radiation-seconds={600 if name == 'windfarm-1km' else 540}" in flags


# ---------------------------------------------------------------------------
# the physics on the row's column (CUDA; Metal under WOOF_BACKEND=mlx)


def _column_seam(tmp_path, *, farm: bool, zw):
    from tests import mpas_column_physics_cases as cases
    from woof.core import mpas_column_suite as suite
    from woof.hex.physics_default import physics_overrides
    from woof.hex.physics_suites import parse_override, resolve_physics

    row, _ = _row("windfarm-1km")
    flags = row["forecast_args"]
    suite_name = [item.split("=", 1)[1] for item in flags if item.startswith("--physics-suite=")][0]
    ncol, dx = 9, 1000.0
    lat0, lon0 = 40.10, -104.80
    lat = np.array([lat0 + (j * dx * math.sqrt(3) / 2) / 111195.0 for j in range(3) for _ in range(3)])
    lon = np.array([lon0 + ((i + 0.5 * (j % 2)) * dx) / (111195.0 * math.cos(math.radians(lat0)))
                    for j in range(3) for i in range(3)])
    extra = []
    if farm:
        path = tmp_path / "turbines.csv"
        with open(path, "w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["name", "lat", "lon", "hub_height_m", "rotor_diameter_m", "turbine_type"])
            writer.writerow(["S0101", f"{lat[4]:.6f}", f"{lon[4]:.6f}", 110, 137, "GE137/3400"])
        extra = [f"--physics=wind_farms={path}"]
    else:
        flags = [item for item in flags if "wind_farm" not in item and "windfarm" not in item]
    overrides = dict(parse_override(item) for item in physics_overrides([*flags, *extra]))
    physics = dict(resolve_physics(suite_name, overrides).engine_physics)
    nz = zw.size - 1
    plan = suite.column_physics_plan(physics, n_levels=nz, dt=6.0, radiation_seconds=600.0,
                                     surface_pbl_seconds=6.0)
    area = np.full(ncol, dx * dx * math.sqrt(3) / 2)
    seam = suite.run_mpas_column_physics(
        physics=physics, n_levels=nz, n_columns=ncol, dt=6.0, radiation_seconds=600.0,
        surface_pbl_seconds=6.0, start_time=cases.START, latitude_deg=lat, longitude_deg=lon,
        terrain_height_m=np.zeros(ncol, np.float32), z_interface_nominal_m=zw,
        p_top_pa=5500.0, dx_m=dx, cell_area_m2=area,
        surface=cases.surface(plan, ncol), statics=cases.statics(plan, ncol))
    return seam


def _profile(xp, seam, zw):
    ncol, nz = seam._ncol, zw.size - 1
    zm = 0.5 * (zw[:-1] + zw[1:])
    p_i = 101325.0 * np.exp(-zw / 8000.0)
    p_m = 101325.0 * np.exp(-zm / 8000.0)
    theta = 290.0 + 4.0e-3 * zm
    rho = p_m / (287.0 * theta * (p_m / 1.0e5) ** (287.0 / 1004.0))
    # A neutral 10 m/s-at-hub westerly: inside GE137/3400's operating range.
    speed = 10.0 * np.log(np.maximum(zm, 1.0) / 0.1) / math.log(110.0 / 0.1)

    def cols(values):
        return xp.asarray(np.ascontiguousarray(np.repeat(np.asarray(values)[:, None], ncol, 1), dtype=np.float32))

    fields = {"u": cols(speed), "v": cols(np.zeros(nz)), "theta": cols(theta), "pressure": cols(p_m),
              "pressure_interface": cols(p_i), "z_interface": cols(zw), "w": cols(np.zeros(nz + 1)),
              "rho_dry": cols(rho)}
    species = {name: cols(np.zeros(nz)) for name in seam.plan.species}
    species["qv"] = cols(0.006 * np.exp(-zm / 2500.0))
    for name, value in (("nwfa", 3.0e8), ("nifa", 1.0e6)):
        if name in species:
            species[name] = cols(value * np.exp(-zm / 4000.0))
    return fields, species


@requires_gpu
@pytest.mark.gpu
def test_the_row_physics_turns_the_turbine_on_its_own_column(tmp_path):
    import cupy as cp

    row, data_dir = _row("windfarm-1km")
    zw = np.asarray(json.loads((data_dir / row["vertical_spec"]).read_text())["specified_interfaces_m"])
    results = {}
    for farm in (False, True):
        seam = _column_seam(tmp_path, farm=farm, zw=zw)
        fields, species = _profile(cp, seam, zw)
        qke0 = cp.asnumpy(seam._driver.fields["qke"]).copy() if "qke" in seam._driver.fields else None
        out = seam.run_phase1(dt=6.0, **{k: fields[k] for k in ("u", "v", "theta", "pressure",
                                                                  "pressure_interface", "z_interface",
                                                                  "w", "rho_dry")}, species=species)
        results[farm] = (cp.asnumpy(out.du).reshape(zw.size - 1, -1),
                         cp.asnumpy(seam._driver.fields["qke"]).reshape(zw.size - 1, -1), qke0,
                         None if "power" not in seam._driver.fields
                         else cp.asnumpy(seam._driver.fields["power"]).reshape(-1))
    du_off, qke_off, _, power_off = results[False]
    du_on, qke_on, _, power = results[True]
    assert power_off is None
    # One GE137/3400 in column 4: power there (between cut-in and 3.4 MW) and nowhere else.
    assert 0.0 < power[4] <= 3.4e6 * 1.001 and np.count_nonzero(power) == 1
    # The rotor (41.5 m to 178.5 m) decelerates its own column's flow and raises its TKE; the others are untouched.
    rotor = np.flatnonzero((zw[1:] > 41.5) & (zw[:-1] < 178.5))
    assert (du_on[rotor, 4] < du_off[rotor, 4]).all()
    assert (qke_on[rotor, 4] > qke_off[rotor, 4]).all()
    others = [c for c in range(du_on.shape[1]) if c != 4]
    assert np.array_equal(du_on[:, others], du_off[:, others])
    assert np.array_equal(qke_on[:, others], qke_off[:, others])
