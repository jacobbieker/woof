"""Hex's solar output: ``--physics solar_sites`` / ``solar_history`` and the
``solarfarm-*`` rows (woof.hex.solar_sites; CPU).

* The keys: hex owns them (recorded, never handed to the engine); they need
  the engine's generic seam, which ``swint_opt`` reaches by itself; a
  missing file, a bad switch and the other seams are refused by name, and
  so are the launch modes that never attach the window.
* The window: on a ``(1, ncol)`` driver whose columns hold the same words
  as a WRF ``(ny, nx)`` grid, the hex sidecar is the WRF route's sidecar
  (same schema, same words), and an aborted step leaves no sample.
* The rows: variable-resolution cuts with the WRF-Solar physics,
  ``swint_opt = 1`` and the solar history, refused without their sites.

The device legs (swint word for word against the WRF-route carrier and
the twins, the device gather against the host) are in
tests/test_hex_solar_gpu.py.
"""
from __future__ import annotations

import csv
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROWS = ("solarfarm-1km", "solarfarm-3km")
#: A synthetic plant: no real site.  The centre is an arbitrary point in
#: NSRDB's CONUS coverage (the high desert of New Mexico).
CENTRE = (35.00, -106.00)


def _sites(tmp_path, points, name="sites.csv"):
    path = tmp_path / name
    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["name", "lat", "lon", "dc_kw", "ac_kw", "mount"])
        for n, (lat, lon) in enumerate(points):
            writer.writerow([f"block{n:02d}", f"{lat:.5f}", f"{lon:.5f}",
                             2500.0, 2000.0, "single_axis" if n % 2 else "fixed"])
    return path


def _resolve(suite, overrides):
    from woof.hex.physics_suites import PhysicsSelectionRefusal, resolve_physics

    try:
        return resolve_physics(suite, overrides)
    except PhysicsSelectionRefusal as error:
        if "could not be imported" in str(error):
            pytest.skip("the engine's generic column seam is not importable on this backend")
        raise


def _row_overrides(name, *extra):
    from woof.hex.physics_default import physics_overrides
    from woof.hex.physics_suites import parse_override
    from woof.hex.regional_door import load_row

    row, _ = load_row(name)
    flags = row["forecast_args"]
    suite = [item.split("=", 1)[1] for item in flags if item.startswith("--physics-suite=")][0]
    return suite, dict(parse_override(item) for item in physics_overrides([*flags, *extra]))


# ---------------------------------------------------------------------------
# the keys


def test_the_keys_are_recorded_and_never_handed_to_the_engine(tmp_path):
    sites = _sites(tmp_path, [CENTRE])
    suite, overrides = _row_overrides("solarfarm-1km", f"--physics=solar_sites={sites}")
    resolved = _resolve(suite, overrides)
    assert resolved.seam == "engine"
    assert resolved.overrides["solar_sites"] == str(sites)
    assert resolved.overrides["solar_history"] == 1
    engine = dict(resolved.engine_physics)
    assert "solar_sites" not in engine and "solar_history" not in engine
    assert engine["swint_opt"] == 1 and engine["ra_sw_physics"] == 4
    assert engine["ra_rrtmg_variant"] == "rte-rrtmgp"
    from woof.hex.solar_sites import requested
    assert requested(resolved.overrides) == {"solar_sites": str(sites), "solar_history": 1}


def test_swint_alone_moves_the_selection_onto_the_generic_seam():
    suite, overrides = _row_overrides("solarfarm-3km")
    overrides.pop("solar_history")
    resolved = _resolve(suite, overrides)
    assert resolved.seam == "engine" and dict(resolved.engine_physics)["swint_opt"] == 1
    overrides.pop("swint_opt")
    without = _resolve(suite, overrides)
    # Off is the selection as before: no swint key reaches the engine.
    assert "swint_opt" not in dict(without.engine_physics or {})


def test_the_keys_off_change_nothing():
    suite, overrides = _row_overrides("solarfarm-3km")
    for key in ("solar_history", "swint_opt"):
        overrides.pop(key)
    plain = _resolve(suite, overrides)
    off = _resolve(suite, {**overrides, "solar_sites": "off", "solar_history": "0"})
    assert off.engine_physics == plain.engine_physics and off.seam == plain.seam
    assert off.backend_row == plain.backend_row
    from woof.hex.solar_sites import requested
    assert requested(off.overrides) == {}


def test_the_frozen_seam_is_refused_by_name(tmp_path):
    from woof.hex.physics_suites import PhysicsSelectionRefusal, resolve_physics

    sites = _sites(tmp_path, [CENTRE])
    with pytest.raises(PhysicsSelectionRefusal) as caught:
        resolve_physics("arwen_mpas_column", {"solar_sites": str(sites)})
    text = str(caught.value)
    assert "solar_sites" in text and "frozen seam" in text and "swint_opt=1" in text


@pytest.mark.parametrize("key,value,words", [
    ("solar_sites", "/nonexistent/sites.csv", "not a file"),
    ("solar_sites", "", "PV-system CSV"),
    ("solar_history", "2", r"0 \(off\) or 1"),
])
def test_bad_values_are_refused(key, value, words):
    from woof.hex.physics_suites import PhysicsSelectionRefusal

    suite, overrides = _row_overrides("solarfarm-3km")
    overrides[key] = value
    with pytest.raises(PhysicsSelectionRefusal, match=words):
        _resolve(suite, overrides)


def test_unwired_launch_modes_and_an_mpas_namelist_are_refused():
    from woof.hex.solar_sites import mpas_route_refusal, refuse_unwired

    refuse_unwired({}, "a same-host rank run")
    with pytest.raises(NotImplementedError, match="solar_sites.*same-host"):
        refuse_unwired({"solar": {"solar_sites": "/x.csv"}}, "a same-host rank run")
    assert mpas_route_refusal(["config_pbl_scheme"]) is None
    # In a namelist nothing would read them; on --physics that route takes them (tests/test_hex_solar_sites_v842.py).
    assert "solar_history" in mpas_route_refusal(["solar_history"])


def test_the_history_names_are_published_names():
    from woof.hex.history_selection import FRAME_NAMES, HISTORY_PRESETS
    from woof.hex.solar_sites import SOLAR_HISTORY_SOURCES

    assert set(SOLAR_HISTORY_SOURCES) <= set(FRAME_NAMES)
    # The energy preset is unchanged: its receipts do not move.
    assert not {"swddir", "swdownc"} & set(HISTORY_PRESETS["energy"])


# ---------------------------------------------------------------------------
# the window against the WRF route


NY, NX = 3, 4


def _driver_fields(rng, shape):
    f32 = np.float32
    fields = {name: rng.uniform(lo, hi, size=shape).astype(f32) for name, lo, hi in (
        ("swdown", 0.0, 900.0), ("swddni", 0.0, 950.0), ("swddif", 10.0, 300.0),
        ("t2", 270.0, 305.0), ("u10", -8.0, 8.0), ("v10", -8.0, 8.0), ("albedo", 0.1, 0.3))}
    fields["swdnbc"] = (fields["swdown"] * f32(1.1)).astype(f32)
    return fields


def _wrf_state(fields, snownc, shape):
    """A WRF-like state whose physics carries ``fields`` on ``shape``."""
    physics = SimpleNamespace(
        fields={k: v.reshape(shape) for k, v in fields.items()},
        radiation_active=True, swint=object(),
        microphysics=SimpleNamespace(snownc=snownc.reshape(shape)),
        surface_dni=np.zeros(shape, np.float32), surface_dif=np.zeros(shape, np.float32))
    return SimpleNamespace(physics=physics)


def _placement(lat, lon):
    from woof.windfarm.cells import CellPlacement

    n = lat.size
    return CellPlacement(latitude_deg=lat, longitude_deg=lon, area_m2=np.full(n, 9.0e6),
                         interior=np.ones(n, bool), nominal_dx_m=3000.0)


def test_the_hex_sidecar_is_the_wrf_routes_word_for_word(tmp_path):
    import netCDF4

    from woof.core.solar_sites_diag import SolarSitesDiagnostic, write_solar_sidecar
    from woof.hex.solar_sites import HexSolarSites
    from woof.io.history_selection import parse_solar_sites

    # A 3 x 4 grid of 3 km cells round the synthetic centre, as hex columns
    # (row-major) and as a WRF (ny, nx) grid.
    jj, ii = np.meshgrid(np.arange(NY), np.arange(NX), indexing="ij")
    lat = CENTRE[0] + 0.027 * jj.reshape(-1)
    lon = CENTRE[1] + 0.033 * ii.reshape(-1)
    picks = [5, 2, 11]
    path = _sites(tmp_path, [(lat[c] + 0.001, lon[c] - 0.001) for c in picks])
    request = parse_solar_sites({"solar_sites": str(path)}, source="test")
    hexed = HexSolarSites(request, _placement(lat, lon))
    assert [row[4] for row in hexed.rows] == picks and all(row[3] == 0 for row in hexed.rows)
    wrf_rows = [(r[0], r[1], r[2], c // NX, c % NX, r[5], r[6], r[7])
                for r, c in zip(hexed.rows, picks)]
    wrf = SolarSitesDiagnostic(request, wrf_rows, grid_id=1)

    rng = np.random.default_rng(7)
    snownc = np.zeros(NY * NX, np.float32)
    seam = SimpleNamespace(_ncol=NY * NX, _dt=18.0, phase2_observers=())
    for step in range(6):
        fields = _driver_fields(rng, NY * NX)
        snownc = (snownc + rng.uniform(0.0, 0.2, NY * NX)).astype(np.float32)
        seam._driver = _wrf_state(fields, snownc, (1, NY * NX)).physics
        hexed.observe(seam)
        if step == 3:
            hexed.discard()     # the backend rolled this step back
            continue
        hexed.commit()
        wrf.on_step(_wrf_state(fields, snownc, (NY, NX)), 18.0)
    assert hexed.diagnostic.window_steps == wrf.window_steps == 5

    valid = "2026-06-21_19:00:00"
    out_hex = hexed.close(valid_time=valid, output_dir=tmp_path / "hex")
    from datetime import datetime
    out_wrf = write_solar_sidecar(wrf, valid_time=datetime(2026, 6, 21, 19), output_dir=tmp_path / "wrf",
                                  grid_id=1)
    assert out_hex.name == out_wrf.name == f"solar_d01_{valid}.nc"
    assert hexed.files == {valid: str(out_hex)}
    assert hexed.diagnostic.window_steps == 0
    with netCDF4.Dataset(out_hex) as a, netCDF4.Dataset(out_wrf) as b:
        assert set(a.variables) == set(b.variables)
        assert {"GHI", "DNI", "DHI", "PAC", "ENERGY_AC"} <= set(a.variables)
        for name in a.variables:
            if name in ("grid_j", "grid_i"):
                continue
            x, y = np.asarray(a[name][:]), np.asarray(b[name][:])
            assert x.dtype == y.dtype and np.array_equal(x, y), name
        assert list(a["grid_i"][:]) == picks and not np.any(a["grid_j"][:])
        assert a.ncattrs() == b.ncattrs()
        assert a.swint_opt == 1
    # The window restarted; an empty one writes nothing.
    assert hexed.close(valid_time="2026-06-21_19:15:00", output_dir=tmp_path / "hex") is None


def test_a_site_off_the_mesh_or_in_its_boundary_is_refused(tmp_path):
    from woof.hex.solar_sites import HexSolarSites
    from woof.io.history_selection import parse_solar_sites
    from woof.windfarm.cells import CellPlacement, CellPlacementRefused

    lat = CENTRE[0] + 0.027 * np.arange(4)
    lon = np.full(4, CENTRE[1])
    far = parse_solar_sites({"solar_sites": str(_sites(tmp_path, [(40.0, -100.0)], "far.csv"))},
                            source="test")
    with pytest.raises(CellPlacementRefused, match="solar sites outside this mesh"):
        HexSolarSites(far, _placement(lat, lon))
    edge = parse_solar_sites({"solar_sites": str(_sites(tmp_path, [(lat[3], lon[3])], "edge.csv"))},
                             source="test")
    placement = CellPlacement(latitude_deg=lat, longitude_deg=lon, area_m2=np.full(4, 9.0e6),
                              interior=np.array([True, True, True, False]))
    with pytest.raises(CellPlacementRefused, match="boundary columns"):
        HexSolarSites(edge, placement)


# ---------------------------------------------------------------------------
# the rows


def _plan(tmp_path, *extra):
    from woof.hex.cli import build_parser
    from woof.hex.regional_door import plan

    args = build_parser().parse_args(
        ["regional", "--point", f"{CENTRE[0]:.2f},{CENTRE[1]:.2f}", "--cycle", "2015-06-21T00",
         "--work-dir", str(tmp_path / "work"), *extra])
    return plan(args)


@pytest.mark.parametrize("name,dx,radiation,vertical", [
    ("solarfarm-1km", 1000.0, 300, "windfarm-l70-v1.json"),
    ("solarfarm-3km", 3000.0, 540, "windfarm-l49-v1.json")])
def test_the_rows_are_variable_resolution_cuts_with_the_solar_physics(tmp_path, name, dx, radiation,
                                                                       vertical):
    from woof.hex.regional_door import load_row

    row, _ = load_row(name)
    assert row["fine_dx_m"] == dx and row["geometry"] == 1 and row["background_km"] > 20 * dx / 1000.0
    assert row["history_every_minutes"] == 15 and row["hours"] == 24
    assert row["vertical_spec"].endswith(vertical)
    assert set(row["requires_physics"]) == {"solar_sites"}
    flags = row["forecast_args"]
    assert f"--radiation-seconds={radiation}" in flags
    assert {"--physics=swint_opt=1", "--physics=solar_history=1",
            "--physics=config_radt_sw_scheme=rrtmgp_sw"} <= set(flags)
    assert not any("wind" in item for item in flags)
    sites = _sites(tmp_path, [CENTRE])
    value = _plan(tmp_path, "--row", name, f"--forecast-arg=--physics=solar_sites={sites}")
    assert value["forecast_args"] == [*flags, f"--physics=solar_sites={sites}"]
    assert value["mesh_generator_argv"] == ["--geometry", "1"]


@pytest.mark.parametrize("name", ROWS)
def test_a_row_without_its_sites_is_refused_before_anything_runs(tmp_path, name):
    from woof.hex.regional_door import RegionalRefusal

    with pytest.raises(RegionalRefusal, match="solar_sites") as caught:
        _plan(tmp_path, "--row", name)
    assert "Nothing was built or downloaded" in str(caught.value)
    assert not (tmp_path / "work").exists()
