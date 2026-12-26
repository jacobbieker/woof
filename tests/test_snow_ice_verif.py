"""Snow and ice verification harness: decoders and scores (no network)."""
import numpy as np
import pytest

from woof.obs import snow_ice_verif as S


def test_present_weather_classes():
    cases = {0: S.NONE, 45: S.NONE, 100: S.NONE, 61: S.RAIN, 63: S.RAIN, 71: S.SNOW, 73: S.SNOW, 85: S.SNOW,
             67: S.MIXED, 66: S.MIXED, 79: S.MIXED, 161: S.RAIN, 171: S.SNOW, 164: S.MIXED,
             21: S.UNKNOWN, 95: S.UNKNOWN, 508: S.UNKNOWN, 509: S.UNKNOWN, 130: S.NONE, 120: S.NONE}
    for code, cls in cases.items():
        assert S.present_weather_class(code) == cls, code
    assert S.present_weather_class(np.nan) == S.UNKNOWN


def test_mrms_flag_classes():
    got = S.mrms_flag_class(np.array([-3, 0, 1, 3, 4, 6, 7, 10, 91, 96, 42]))
    assert got.tolist() == [S.UNKNOWN, S.NONE, S.RAIN, S.SNOW, S.RAIN, S.RAIN, S.RAIN, S.RAIN, S.RAIN, S.RAIN, S.UNKNOWN]


def test_continuous_scores():
    out = S.continuous_scores([0.0, 1.0, 2.0, np.nan], [1.0, 1.0, 0.0, 5.0])
    assert out["n"] == 3
    assert out["bias"] == pytest.approx(-1.0 / 3.0)
    assert out["rmse"] == pytest.approx(np.sqrt(5.0 / 3.0))
    assert out["mae"] == pytest.approx(1.0)
    assert S.continuous_scores([np.nan], [1.0]) == {"n": 0}


def test_contingency_and_skill():
    obs = np.array([S.SNOW] * 6 + [S.RAIN] * 6 + [S.NONE] * 8)
    perfect = S.categorical_scores(S.contingency(obs, obs))
    assert perfect["hss"] == pytest.approx(1.0)
    assert perfect["per_class"]["snow"]["ets"] == pytest.approx(1.0)
    fc = obs.copy()
    fc[:2] = S.RAIN  # two snow reports forecast as rain
    out = S.categorical_scores(S.contingency(obs, fc))
    snow = out["per_class"]["snow"]
    assert (snow["a"], snow["b"], snow["c"], snow["d"]) == (4, 0, 2, 14)
    assert snow["pod"] == pytest.approx(4 / 6) and snow["far"] == pytest.approx(0.0)
    # HSS = 2(ad - bc) / ((a+c)(c+d) + (a+b)(b+d))
    assert snow["hss"] == pytest.approx(2 * 56 / (6 * 16 + 4 * 14))
    chance = 4 * 6 / 20
    assert snow["ets"] == pytest.approx((4 - chance) / (6 - chance))
    # unknown pairs are dropped
    assert S.contingency([S.UNKNOWN, S.SNOW], [S.SNOW, S.SNOW]).sum() == 1
    assert S.categorical_scores(np.zeros((4, 4)))["n"] == 0


def test_iiee():
    obs = np.array([[1.0, 0.5, 0.0], [0.0, 0.2, np.nan]])
    fc = np.array([[1.0, 0.0, 0.3], [0.0, 0.1, 1.0]])
    out = S.iiee(obs, fc, cell_km2=100.0)
    assert out["cells"] == 5
    assert out["overestimate_km2"] == 100.0 and out["underestimate_km2"] == 200.0
    assert out["iiee_km2"] == 300.0 and out["extent_error_km2"] == -100.0


def test_mrms_grid_sampling():
    lat = np.array([40.0, 39.99, 39.98])
    lon = np.array([-100.0, -99.99])
    grid = np.arange(6, dtype=np.int8).reshape(3, 2) % 4
    got = S.mrms_at_points(grid, lat, lon, [39.99, 39.98, 50.0], [-99.99, -100.0, -100.0])
    assert got.tolist() == [grid[1, 1], grid[2, 0], S.UNKNOWN]


def test_snodas_sampling():
    head = {"Benchmark x-axis coordinate": "-100.0", "Benchmark y-axis coordinate": "40.0",
            "X-axis resolution": "0.5", "Y-axis resolution": "0.5"}
    values = np.arange(16, dtype=float).reshape(4, 4)
    got = S.snodas_at_points(values, head, [40.0, 39.0, 10.0], [-100.0, -99.0, -100.0])
    assert got[0] == 0.0 and got[1] == values[2, 2] and np.isnan(got[2])


def test_nearest_sample_and_read_field(tmp_path):
    netCDF4 = pytest.importorskip("netCDF4")
    path = tmp_path / "f.nc"
    with netCDF4.Dataset(path, "w") as d:
        d.createDimension("Time", 1)
        d.createDimension("y", 2)
        d.createDimension("x", 2)
        for name, val in (("XLAT", [[40.0, 40.0], [41.0, 41.0]]), ("XLONG", [[-100.0, -99.0], [-100.0, -99.0]])):
            d.createVariable(name, "f4", ("Time", "y", "x"))[0] = val
        d.createVariable("SNOWH", "f4", ("Time", "y", "x"))[0] = [[0.1, 0.2], [0.3, 0.4]]
    lat, lon, vals = S.read_field(path, "SNOWH")
    got = S.nearest_sample(lat, lon, vals, [40.9, 40.0, 60.0], [-99.1, -100.0, -100.0])
    assert got[0] == pytest.approx(0.4) and got[1] == pytest.approx(0.1) and np.isnan(got[2])
    with pytest.raises(S.SnowIceError):
        S.read_field(path, "NOPE")


def test_osisaf_cell_area_scale_factor():
    a = S.osisaf_cell_area_km2(np.array([70.0, 90.0, 50.0]))
    assert abs(a[0] - 100.0) < 1e-9 and 105 < a[1] < 107 and 82 < a[2] < 84
    obs = np.array([[1.0, 0.0]])
    out = S.iiee(obs, np.array([[0.0, 0.0]]), cell_km2=np.array([[90.0, 110.0]]))
    assert out["underestimate_km2"] == 90.0 and out["obs_extent_km2"] == 90.0
