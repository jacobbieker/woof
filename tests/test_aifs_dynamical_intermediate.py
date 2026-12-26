"""AIFS from the dynamical.org archives onto WPS intermediates (no network).

The pinned values come from a 3x3 slice of the real archive (AIFS Single run
2026-12-20 00Z, lead 6 h, 51.5-52 N, 1.5-1 W; CC BY 4.0, ECMWF AIFS Single data
processed by dynamical.org); the end-to-end test reads a synthetic store with
the archive's layout.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

xr = pytest.importorskip("xarray")

from woof.hex import aifs_dynamical_intermediate as door
from woof.hex.met_intermediate_door import GlobalIntermediateRefusal
from woof.hex.wps_intermediate import WpsIntermediateReader

SLICE = Path(__file__).parent / "data" / "aifs_dynamical_slice.npz"


def _slice():
    z = np.load(SLICE)
    pick = lambda p: {k[len(p):]: z[k].astype(np.float64) for k in z if k.startswith(p)}
    return pick("flat_"), pick("deep_"), pick("inv_"), [int(v) for v in z["levels"]]


def _records():
    flat, deep, inv, levels = _slice()
    keep, dropped = door.usable_levels(deep, levels)
    index = [levels.index(v) for v in keep]
    records = door.lead_records(flat, {k: v[index] for k, v in deep.items()}, keep, inv)
    return keep, dropped, {(r["field"], r["level"]): r["values"] for r in records}, records


def test_levels_drop_the_one_without_humidity():
    keep, dropped, _, records = _records()
    assert keep == [1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100, 50]
    assert dropped == {10: "q not published"}
    assert len(records) == 13 * 5 + 14


@pytest.mark.parametrize("field,level,want", [
    ("GHT", 85000.0, 1222.58935546875), ("TT", 85000.0, 273.54339599609375),
    ("SPECHUMD", 85000.0, 0.00408935546875), ("UU", 85000.0, -0.7144737243652344),
    ("VV", 85000.0, -12.184867858886719), ("TT", 200100.0, 278.00714111328125),
    ("RH", 200100.0, 94.60970306396484), ("UU", 200100.0, 1.4582786560058594),
    ("PSFC", 200100.0, 97703.53125), ("PMSL", 201300.0, 98806.09375),
    ("SKINTEMP", 200100.0, 277.621826171875), ("LANDSEA", 200100.0, 1.0),
    ("SOILHGT", 200100.0, 90.81103515625), ("SNOW", 200100.0, 0.0),
    ("ST000007", 200100.0, 278.6075744628906), ("SM000007", 200100.0, 0.412109375),
    ("ST007028", 200100.0, 280.169189453125), ("SM007028", 200100.0, 0.392578125),
])
def test_pinned_records(field, level, want):
    _, _, fields, _ = _records()
    assert float(fields[(field, level)][1, 1]) == pytest.approx(want, rel=1e-6)


def test_water_soil_moisture_is_filled_with_the_land_mean():
    flat, deep, inv, levels = _slice()
    inv = dict(inv, land=np.array([[1.0, 1.0, 0.0]] * 3))
    flat["sm1"] = flat["sm1"].copy()
    flat["sm1"][:, 2] = np.nan
    land_mean = float(flat["sm1"][:, :2].mean())
    keep, _ = door.usable_levels(deep, levels)
    index = [levels.index(v) for v in keep]
    records = door.lead_records(flat, {k: v[index] for k, v in deep.items()}, keep, inv)
    sm = next(r for r in records if r["field"] == "SM000007")["values"]
    assert np.isfinite(sm).all() and sm[0, 2] == pytest.approx(land_mean, rel=1e-6)


def test_relative_humidity_is_saturated_at_the_dew_point():
    t = np.array([280.0, 300.0])
    assert door.relative_humidity(t, t) == pytest.approx([100.0, 100.0])
    assert (door.relative_humidity(t, t - 10.0) < 100.0).all()


def _store(members: int | None = None):
    """A synthetic archive with the real layout, broadcast from analytic fields."""

    lat = np.linspace(90.0, -90.0, 721)
    lon = np.arange(-180.0, 180.0, 0.25)
    inits = np.array(["2026-12-20T00:00", "2026-12-20T06:00"], dtype="datetime64[ns]")
    leads = np.array([0, 6, 12], dtype="timedelta64[h]").astype("timedelta64[ns]")
    base = (np.cos(np.radians(lat))[:, None] * np.ones_like(lon)[None, :])

    def var(scale, offset, units, levels=None, missing=None):
        field = offset + scale * base
        if levels is not None:
            field = field[..., None] + np.asarray(levels, dtype=float)[None, None, :] * 0.0
            if missing is not None:  # before the broadcast: afterwards it would copy every member
                field[..., levels.index(missing)] = np.nan
        shape = (len(inits), len(leads)) + ((members,) if members else ()) + field.shape
        view = np.broadcast_to(field, shape)
        dims = ["init_time", "lead_time"] + (["ensemble_member"] if members else []) + \
            ["latitude", "longitude"] + (["pressure_level"] if levels is not None else [])
        return xr.DataArray(view, dims=dims, attrs={"units": units})

    coords = {"init_time": inits, "lead_time": leads, "latitude": lat, "longitude": lon}
    if members:
        coords["ensemble_member"] = np.arange(members)
    celsius = "degree_Celsius"
    surface = xr.Dataset({
        "temperature_2m": var(30.0, -10.0, celsius), "dew_point_temperature_2m": var(25.0, -15.0, celsius),
        "wind_u_10m": var(3.0, 1.0, "m s-1"), "wind_v_10m": var(2.0, -1.0, "m s-1"),
        "pressure_surface": var(3000.0, 98000.0, "Pa"),
        "pressure_reduced_to_mean_sea_level": var(1000.0, 100000.0, "Pa"),
        "skin_temperature_surface": var(30.0, -9.0, celsius),
        "soil_temperature_layer_1": var(30.0, -8.0, celsius), "soil_temperature_layer_2": var(30.0, -7.0, celsius),
        "volumetric_soil_moisture_layer_1": var(0.1, 0.2, "1"), "volumetric_soil_moisture_layer_2": var(0.1, 0.25, "1"),
        "geopotential_height_surface": var(100.0, 5.0, "m"), "land_sea_mask_surface": var(0.0, 1.0, "1"),
    }, coords=coords, attrs={"dataset_id": "synthetic", "dataset_version": "0"})
    levels = [10, 50, 500, 1000]
    plev = {**coords, "pressure_level": np.array(levels)}
    pressure = xr.Dataset({
        "temperature": var(20.0, -40.0, celsius, levels), "geopotential_height": var(50.0, 5000.0, "m", levels),
        "specific_humidity": var(0.001, 0.001, "1", levels, missing=10), "wind_u": var(5.0, 10.0, "m s-1", levels),
        "wind_v": var(5.0, -3.0, "m s-1", levels),
    }, coords=plev)
    return surface, pressure, {"store": "synthetic", "snapshot_id": "test"}


def _request(tmp_path, **kw):
    arc = door.ARCHIVES[kw.pop("source", "aifs-dynamical")]
    base = dict(archive=arc, cycle=datetime(2026, 12, 20, 0), leads=(0, 6), interval_hours=6,
                out_dir=tmp_path / "met", bounds=(50.0, -2.0, 52.0, 0.0))
    return door.AifsRequest(**{**base, **kw})


def test_series_written_validated_and_attributed(tmp_path):
    receipt = door.build_aifs_intermediates(_request(tmp_path), log=lambda _m: None, opener=lambda _a: _store())
    assert [Path(f["path"]).name for f in receipt["files"]] == ["MET:2026-12-20_00", "MET:2026-12-20_06"]
    assert "CC BY 4.0" in receipt["attribution"] and "dynamical.org" in receipt["attribution"]
    assert receipt["licence"]["name"] == "CC BY 4.0"
    assert receipt["levels"]["isobaric_hpa"] == [1000, 500, 50]
    assert receipt["levels"]["not_written"] == {"10": "q not published"}
    assert receipt["init_switches"]["--nfgsoillevels"] == 2 and receipt["init_switches"]["--use-spechumd"] == "yes"
    assert "SNOW" in receipt["fills"]
    with WpsIntermediateReader(receipt["files"][1]["path"]) as reader:
        seen = {(i.field, i.level): i for i in reader}
    tt = seen[("TT", 200100.0)]
    assert (tt.nx, tt.ny) == (receipt["files"][0]["grid"]["nx"], receipt["files"][0]["grid"]["ny"])
    assert tt.valid_time.startswith("2026-12-20_06:00:00")
    expect = 273.15 - 10.0 + 30.0 * np.cos(np.radians(51.0))
    assert float(tt.values[:, :].mean()) == pytest.approx(expect, abs=1.0)


def test_global_when_no_box(tmp_path):
    receipt = door.build_aifs_intermediates(_request(tmp_path, bounds=None, leads=(0,)),
                                            log=lambda _m: None, opener=lambda _a: _store())
    assert receipt["box"] == "global" and receipt["files"][0]["grid"]["nx"] == 1440
    assert receipt["files"][0]["grid"]["ny"] == 721


def test_ensemble_member_required_and_read(tmp_path):
    with pytest.raises(GlobalIntermediateRefusal, match="needs --member"):
        door.build_aifs_intermediates(_request(tmp_path, source="aifs-ens-dynamical"),
                                      log=lambda _m: None, opener=lambda _a: _store(51))
    receipt = door.build_aifs_intermediates(
        _request(tmp_path, source="aifs-ens-dynamical", member=3, leads=(0,)),
        log=lambda _m: None, opener=lambda _a: _store(51))
    assert receipt["member"] == 3 and "AIFS ENS" in receipt["attribution"]


@pytest.mark.parametrize("change,match", [
    ({"leads": (0, 3)}, "not a published AIFS step"),
    ({"cycle": datetime(2026, 12, 20, 3)}, "not an AIFS run"),
    ({"cycle": datetime(2026, 12, 25, 0)}, "has no 2026-12-25T00Z run"),
    ({"member": 1}, "is deterministic"),
])
def test_refusals(tmp_path, change, match):
    with pytest.raises(GlobalIntermediateRefusal, match=match):
        door.build_aifs_intermediates(_request(tmp_path, **change), log=lambda _m: None,
                                      opener=lambda _a: _store())


def test_wrong_units_are_refused(tmp_path):
    surface, pressure, facts = _store()
    surface["temperature_2m"].attrs["units"] = "K"
    with pytest.raises(GlobalIntermediateRefusal, match="degree_Celsius"):
        door.build_aifs_intermediates(_request(tmp_path), log=lambda _m: None,
                                      opener=lambda _a: (surface, pressure, facts))


def test_source_is_registered_with_the_intermediate_command():
    from woof.hex.hrrr_intermediate import INTERMEDIATE_SOURCES

    assert {"aifs-dynamical", "aifs-ens-dynamical"} <= set(INTERMEDIATE_SOURCES)
    args = SimpleNamespace(source="aifs-dynamical", cycle="2026-12-20T00", hours="0-6",
                           interval_hours=None, out_dir="x", point=None, member=None)
    request = door.request_from_arguments(args)
    assert request.leads == (0, 6) and request.bounds is None
