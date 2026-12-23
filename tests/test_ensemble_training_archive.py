"""The calibration's training archive, on generated frames and generated reports."""
import json
import math

import netCDF4
import numpy as np
import pytest

from tests.test_obs_wis2 import Arr, _flags, _times
from woof.ensemble import calibration, training

SHAPE = (6, 7)
LAT, LON = np.meshgrid(40.0 + 0.1 * np.arange(SHAPE[0]), -96.0 + 0.1 * np.arange(SHAPE[1]), indexing="ij")
VALID = "2024-01-01_12:00:00"


def _tree(root, fields, valid=VALID):
    from woof.io.classic_product import ClassicProduct
    path = root / "d01" / "ensemble" / "products" / "ensemble_frame.nc"
    path.parent.mkdir(parents=True)
    with ClassicProduct(path) as writer:
        writer.createDimension("south_north", SHAPE[0])
        writer.createDimension("west_east", SHAPE[1])
        writer.setncattr("ensemble_members", 4)
        writer.setncattr("valid_time", valid)
        writer.createVariable("XLAT", "float32", ("south_north", "west_east"))[:] = LAT.astype(np.float32)
        writer.createVariable("XLONG", "float32", ("south_north", "west_east"))[:] = LON.astype(np.float32)
        for field, (mean, spread) in fields.items():
            for kind, array in (("mean", mean), ("spread", spread)):
                variable = writer.createVariable(f"{field}_{kind}", "float32", ("south_north", "west_east"))
                variable.units = training.UNITS[field]
                variable[:] = np.asarray(array, np.float32)
    (root / "d01" / "ensemble-manifest.json").write_text(json.dumps({"frames": [{
        "status": "complete", "products": [str(path.relative_to(root))]}]}))
    return path


def _store(stations):
    """``stations``: (id, time, lat, lon, elevation, t, speed, direction)."""
    n = len(stations)
    column = lambda i: [row[i] for row in stations]  # noqa: E731
    return {"land/reports": {
        "station_id": Arr(column(0)), "time": _times(column(1)), "first_arrival_time": _times(column(1)),
        "latitude": Arr(column(2)), "longitude": Arr(column(3)), "station_elevation": Arr(column(4)),
        "quality_flag": _flags([0] * n), "2m_temperature": Arr(column(5)),
        "2m_dewpoint_temperature": Arr(np.asarray(column(5)) - 3.0), "2m_relative_humidity": Arr(np.full(n, np.nan)),
        "10m_wind_speed": Arr(column(6)), "10m_wind_direction": Arr(column(7)),
        "surface_pressure": Arr(np.full(n, 97000.0)), "mean_sea_level_pressure": Arr(np.full(n, 101000.0))}}


def _grid_file(path, height, angle):
    with netCDF4.Dataset(path, "w") as dataset:
        dataset.createDimension("Time", 1)
        dataset.createDimension("south_north", SHAPE[0])
        dataset.createDimension("west_east", SHAPE[1])
        for name, array in (("XLAT", LAT), ("XLONG", LON), ("HGT", np.full(SHAPE, height)),
                            ("COSALPHA", np.full(SHAPE, math.cos(angle))),
                            ("SINALPHA", np.full(SHAPE, math.sin(angle)))):
            dataset.createVariable(name, "f4", ("Time", "south_north", "west_east"))[0] = array


def _plane(base):
    return base + np.arange(np.prod(SHAPE)).reshape(SHAPE) * 0.1, np.full(SHAPE, 1.5)


TIME = "2024-01-01T12:00:00"
STATIONS = [
    ("s1", "2024-01-01T11:55:00", 40.21, -95.69, 300.0, 275.0, 5.0, 270.0),  # point (2, 3)
    ("s1", "2024-01-01T12:09:00", 40.21, -95.69, 300.0, 299.0, 9.0, 270.0),  # farther in time
    ("s2", TIME, 40.5, -95.4, 900.0, 280.0, 2.0, 180.0),                     # point (5, 6), too high
    ("s3", "2024-01-01T12:30:00", 40.0, -96.0, 300.0, 281.0, 2.0, 180.0),    # outside the tolerance
    ("far", TIME, 40.57, -95.31, 300.0, 282.0, 2.0, 180.0),                  # in the box, off the grid
]


def test_pairs_are_the_nearest_point_and_time_and_accumulate_once(tmp_path):
    fields = {"temperature2": _plane(270.0), "wind10": _plane(3.0), "u10": _plane(1.0), "v10": _plane(-1.0)}
    _tree(tmp_path / "run", fields)
    grid = tmp_path / "grid.nc"
    angle = math.radians(30.0)
    _grid_file(grid, 310.0, angle)
    receipt = training.build_archive([tmp_path / "run"], tmp_path / "archive", store=_store(STATIONS),
                                     grid_files={"d01": grid})
    assert receipt["fields"] == {name: {"added": 1, "pairs": 1} for name in fields}
    assert receipt["report_counts"]["height_difference"] == 1 and receipt["report_counts"]["outside_domain"] == 1
    point = (2, 3)
    with np.load(tmp_path / "archive" / "temperature2.npz", allow_pickle=False) as data:
        assert data["station"].tolist() == ["s1"] and data["members"].tolist() == [4]
        assert data["observation"].tolist() == [275.0]
        assert data["mean"][0] == pytest.approx(float(np.float32(fields["temperature2"][0][point])))
        assert data["spread"].tolist() == [1.5]
    # a 5 m/s wind from the west, on axes turned 30 degrees
    with np.load(tmp_path / "archive" / "u10.npz") as u, np.load(tmp_path / "archive" / "v10.npz") as v:
        assert u["observation"][0] == pytest.approx(5.0 * math.cos(angle), abs=1e-6)
        assert v["observation"][0] == pytest.approx(-5.0 * math.sin(angle), abs=1e-6)
    again = training.build_archive([tmp_path / "run"], tmp_path / "archive", store=_store(STATIONS),
                                   grid_files={"d01": grid})
    assert again["fields"]["temperature2"] == {"added": 0, "pairs": 1}


def test_without_a_grid_file_there_is_no_height_screen_and_no_components(tmp_path):
    _tree(tmp_path / "run", {"wind10": _plane(3.0), "u10": _plane(1.0)})
    receipt = training.build_archive([tmp_path / "run"], tmp_path / "archive", store=_store(STATIONS))
    assert receipt["fields"] == {"wind10": {"added": 2, "pairs": 2}}
    assert "d01 u10" in receipt["skipped"] and not (tmp_path / "archive" / "u10.npz").exists()


def test_the_archive_is_what_fit_reads_and_recovers_a_known_bias(tmp_path, monkeypatch, capsys):
    """Observations are the forecast mean + 1.5 K + unit noise; the fit finds a - (1 - b)*280 = 1.5."""
    rng = np.random.default_rng(5)
    for n in range(40):
        mean = rng.normal(280.0, 4.0, SHAPE).astype(np.float32)
        _tree(tmp_path / f"run{n}", {"temperature2": (mean, np.full(SHAPE, 1.0))})
        # each run is matched with its own reports
        reports = [(f"p{j}-{i}", TIME, float(LAT[j, i]), float(LON[j, i]), 0.0,
                    float(mean[j, i]) + 1.5 + float(rng.standard_normal()), 1.0, 90.0)
                   for j in range(SHAPE[0]) for i in range(SHAPE[1])]
        training.build_archive([tmp_path / f"run{n}"], tmp_path / "archive", store=_store(reports))
    out = tmp_path / "parameters.json"
    assert calibration._main(["fit", "--field", f"temperature2={tmp_path / 'archive' / 'temperature2.npz'}",
                              "--out", str(out)]) == 0
    fit = json.loads(out.read_text())["fields"]["temperature2"]
    assert fit["a"] + (fit["b"] - 1.0) * 280.0 == pytest.approx(1.5, abs=0.15)
    assert fit["c"] + fit["d"] == pytest.approx(1.0, rel=0.2)


def test_date_line_box_and_refusals(tmp_path):
    lat, lon = np.meshgrid([10.0, 10.1], [179.9, -180.0, -179.9], indexing="ij")
    south, north, west, east = training.station_box(lat, lon)
    assert 0.2 < east - west < 0.5 and 179.7 < west % 360.0 < 179.9
    with pytest.raises(ValueError, match="no station observation"):
        training.build_archive([tmp_path], tmp_path / "a", fields=("rain_total",), store={})
    with pytest.raises(ValueError, match="ensemble-manifest"):
        training.build_archive([tmp_path], tmp_path / "a", store={})
    _tree(tmp_path / "run", {"wind10": _plane(1.0)})
    grid = tmp_path / "grid.nc"
    with netCDF4.Dataset(grid, "w") as dataset:
        dataset.createDimension("x", 1)
    with pytest.raises(ValueError, match="has no XLAT"):
        training.build_archive([tmp_path / "run"], tmp_path / "a", store=_store(STATIONS), grid_files={"d01": grid})


@pytest.mark.parametrize("latitude, spacing", [(40.0, 2.0), (78.0, 0.3)])
def test_the_box_holds_every_station_the_matching_accepts(latitude, spacing):
    """A station just inside the matching distance of an edge point: a coarse grid, and a high latitude."""
    from woof.obs.wis2 import in_box
    lat, lon = np.meshgrid(latitude + spacing * np.arange(4), 10.0 + spacing * np.arange(5), indexing="ij")
    reach = 0.7 * spacing
    west = (float(lat[-1, 0]), 10.0 - reach / np.cos(np.radians(lat[-1, 0])))
    south = (latitude - reach, float(lon[0, 2]))
    station_lat, station_lon = [west[0], south[0]], [west[1], south[1]]
    assert (training.nearest_points(lat, lon, station_lat, station_lon) >= 0).all()
    assert in_box(station_lat, station_lon, training.station_box(lat, lon)).all()


def test_each_field_takes_the_nearest_report_that_has_it(tmp_path):
    nan = float("nan")
    _tree(tmp_path / "run", {"temperature2": _plane(270.0), "wind10": _plane(3.0)})
    stations = [("s1", "2024-01-01T11:59:00", 40.21, -95.69, 300.0, nan, 5.0, 270.0),
                ("s1", "2024-01-01T12:06:00", 40.21, -95.69, 300.0, 275.0, 8.0, 270.0)]
    receipt = training.build_archive([tmp_path / "run"], tmp_path / "archive", store=_store(stations))
    with np.load(tmp_path / "archive" / "temperature2.npz") as t, np.load(tmp_path / "archive" / "wind10.npz") as w:
        assert t["observation"].tolist() == [275.0] and w["observation"].tolist() == [5.0]
    assert receipt["report_counts"]["temperature2_from_a_farther_report"] == 1


def test_a_different_height_screen_is_refused_by_name_and_nothing_is_written(tmp_path):
    _tree(tmp_path / "run", {"temperature2": _plane(270.0)})
    grid = tmp_path / "grid.nc"
    _grid_file(grid, 310.0, 0.0)
    out = tmp_path / "archive"
    training.build_archive([tmp_path / "run"], out, store=_store(STATIONS))
    before = (out / "temperature2.npz").read_bytes()
    with pytest.raises(ValueError, match=r"temperature2.npz holds 2 d01 pairs added with no height screen"):
        training.build_archive([tmp_path / "run"], out, store=_store(STATIONS), grid_files={"d01": grid})
    assert (out / "temperature2.npz").read_bytes() == before
    screened = tmp_path / "screened"
    training.build_archive([tmp_path / "run"], screened, store=_store(STATIONS), grid_files={"d01": grid})
    for arguments in ({}, {"grid_files": {"d01": grid}, "max_height_difference": 700.0}):
        with pytest.raises(ValueError, match="a 100 m height screen"):
            training.build_archive([tmp_path / "run"], screened, store=_store(STATIONS), **arguments)
    path = screened / "temperature2.npz"
    with np.load(path) as data:
        np.savez(path, **{name: data[name] for name in data.files if name != "height_limit"})
    with pytest.raises(ValueError, match="before the height screen of each pair was recorded"):
        training.build_archive([tmp_path / "run"], screened, store=_store(STATIONS), grid_files={"d01": grid})


def test_a_long_period_read_in_windows_gives_the_pairs_of_one_read(tmp_path):
    stations = []
    for day in range(1, 6):
        _tree(tmp_path / f"run{day}", {"temperature2": _plane(270.0 + day)}, valid=f"2024-01-0{day}_00:00:00")
        # reports either side of midnight, so a window edge cuts between a frame's candidates
        stations += [("s1", f"2024-01-0{day}T00:04:00", 40.21, -95.69, 300.0, 270.0 + day, 1.0, 90.0),
                     ("s2", f"2024-01-0{day}T00:02:00", 40.0, -96.0, 300.0, 260.0 + day, 1.0, 90.0)]
    roots = [tmp_path / f"run{day}" for day in (3, 1, 5, 2, 4)]
    pairs = {}
    for name, hours, reads in (("one", 1000.0, 1), ("windows", 24.0, 3)):
        receipt = training.build_archive(roots, tmp_path / name, store=_store(stations), window_hours=hours)
        assert receipt["reads"] == reads
        with np.load(tmp_path / name / "temperature2.npz") as data:
            pairs[name] = sorted(zip(data["valid_time"].tolist(), data["station"].tolist(),
                                     data["observation"].tolist(), data["mean"].tolist()))
    assert len(pairs["one"]) == 10 and pairs["one"] == pairs["windows"]
