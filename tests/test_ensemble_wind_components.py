"""10 m wind components in the raw and calibrated ensemble products (opt-in)."""
from datetime import datetime
import json
from types import SimpleNamespace

import netCDF4
import numpy as np
import pytest

from woof.ensemble import calibration
from woof.ensemble.batch_products import (COMPONENT_THRESHOLDS, DEFAULT_THRESHOLDS, PRODUCT_THRESHOLDS,
                                          default_product_requests)
from woof.ensemble.request import EnsembleRequest


def test_components_are_made_only_when_asked():
    for experimental in (False, True):
        requests, unavailable = default_product_requests(PRODUCT_THRESHOLDS, experimental=experimental)
        assert not set(COMPONENT_THRESHOLDS) & ({r.field for r in requests} | set(unavailable))
    plain = default_product_requests(PRODUCT_THRESHOLDS)[0]
    named = default_product_requests(PRODUCT_THRESHOLDS, thresholds={"u10": [], "v10": [-5.0, 5.0]})[0]
    assert named[:len(plain)] == plain and [r.field for r in named[len(plain):]] == ["u10", "v10"]
    u, v = named[len(plain):]
    assert (u.thresholds, u.paintball, u.spaghetti, u.postage_stamp) == ((), False, False, False)
    assert (v.thresholds, v.paintball, v.spaghetti, v.postage_stamp) == ((-5.0, 5.0), True, True, False)
    assert set(DEFAULT_THRESHOLDS) == {r.field for r in plain}


def test_calibrating_a_component_asks_for_its_raw_product():
    plain = EnsembleRequest.from_mapping({"members": 4})
    default = EnsembleRequest.from_mapping({"members": 4, "calibration": {}})
    assert plain.thresholds == {} and default.thresholds == {}
    asked = EnsembleRequest.from_mapping({"members": 4, "calibration": {"fields": ["u10", "v10"]},
                                          "thresholds": {"v10": [5.0]}})
    assert asked.thresholds == {"u10": [], "v10": [5.0]}
    assert EnsembleRequest.from_mapping(asked.receipt()).receipt() == asked.receipt()


SHAPE = (9, 11)


def _raw_frame(root, members):
    """A product frame holding u10 and v10 mean and spread, as write_product_frame lays them out."""
    from woof.io.classic_product import ClassicProduct
    path = root / "d01" / "ensemble" / "products" / "ensemble_2024-01-01_01-00-00.nc"
    path.parent.mkdir(parents=True)
    lon, lat = np.meshgrid(np.linspace(-97.6, -97.4, SHAPE[1]), np.linspace(35, 35.2, SHAPE[0]))
    with ClassicProduct(path) as writer:
        writer.createDimension("south_north", SHAPE[0])
        writer.createDimension("west_east", SHAPE[1])
        writer.setncattr("ensemble_members", len(members["u10"]))
        writer.setncattr("valid_time", "2024-01-01_01:00:00")
        writer.createVariable("XLAT", "float32", ("south_north", "west_east"))[:] = lat.astype(np.float32)
        writer.createVariable("XLONG", "float32", ("south_north", "west_east"))[:] = lon.astype(np.float32)
        for field, values in members.items():
            for kind, array in (("mean", values.mean(0)), ("spread", values.std(0, ddof=1))):
                variable = writer.createVariable(f"{field}_{kind}", "float32", ("south_north", "west_east"))
                variable.units = "m s-1"
                variable[:] = array.astype(np.float32)
    (root / "d01" / "ensemble-manifest.json").write_text(json.dumps({"frames": [{
        "valid_time": "2024-01-01_01:00:00", "status": "complete", "products": [str(path.relative_to(root))]}]}))
    return path


def test_signed_components_are_calibrated_with_an_untruncated_normal(tmp_path):
    rng = np.random.default_rng(3)
    members = {name: rng.normal(-4.0, 2.0, (5,) + SHAPE).astype(np.float32) for name in ("u10", "v10")}
    raw = _raw_frame(tmp_path, members)
    row = {"a": 0.5, "b": 0.9, "c": 0.3, "d": 1.4}
    options = calibration.validate({"fields": ["u10", "v10"], "neighbourhood_fields": [],
                                    "parameters": {"u10": row, "v10": row}, "quantiles": [0.1, 0.9]})
    target = tmp_path / "calibrated.nc"
    receipt = calibration.calibrate_frame(raw, target, options)
    assert receipt["fields"]["u10"]["method"] == "ngr-normal"
    from scipy.stats import norm
    with netCDF4.Dataset(raw) as src, netCDF4.Dataset(target) as out:
        for name in ("u10", "v10"):
            location = 0.5 + 0.9 * src[f"{name}_mean"][:].astype(np.float64)
            scale = np.sqrt(0.3 + 1.4 * src[f"{name}_spread"][:].astype(np.float64) ** 2)
            np.testing.assert_allclose(out[f"{name}_calibrated_mean"][:], location, rtol=1e-6)
            np.testing.assert_allclose(out[f"{name}_calibrated_quantile"][0], norm.ppf(0.1, location, scale), rtol=1e-6)
            assert out[f"{name}_calibrated_mean"][:].max() < 0  # not truncated at zero
    # no signed wind scale: nothing to draw
    assert calibration.write_map_view(raw, target, tmp_path / "view.nc", method="gaussian") == []


@pytest.mark.parametrize("seed", [1, 2])
def test_fit_on_synthetic_components_recovers_the_truth_and_is_reliable(seed):
    """Truth: each component is N(a + b*mean, c + d*s**2). The CRPS fit finds a, b, c, d, lowers the CRPS of a
    biased, under-dispersed ensemble and gives a flat probability integral transform."""
    rng = np.random.default_rng(seed)
    n = 20000
    for truth in ({"a": 1.0, "b": 0.8, "c": 0.5, "d": 2.0}, {"a": -0.7, "b": 1.1, "c": 1.0, "d": 1.2}):
        mean, spread = rng.normal(0.0, 5.0, n), rng.uniform(0.3, 2.5, n)
        sigma = np.sqrt(truth["c"] + truth["d"] * spread ** 2)
        observation = truth["a"] + truth["b"] * mean + sigma * rng.standard_normal(n)
        fit = calibration.fit_ngr(mean, spread, observation)
        assert fit["a"] == pytest.approx(truth["a"], abs=0.1) and fit["b"] == pytest.approx(truth["b"], abs=0.02)
        assert fit["c"] == pytest.approx(truth["c"], abs=0.25) and fit["d"] == pytest.approx(truth["d"], rel=0.12)
        assert fit["crps"] < 0.95 * fit["crps_unfitted"]
        location, scale = calibration.predictive(mean, spread, fit, truncated=False)
        from scipy.stats import norm
        histogram = np.histogram(norm.cdf(observation, location, scale), bins=10, range=(0, 1))[0] / n
        np.testing.assert_allclose(histogram, 0.1, atol=0.012)


def test_quantiles_reach_the_renderer_as_percentile_planes(tmp_path):
    from tests.test_ensemble_calibration import _members, write_raw_frame
    raw = write_raw_frame(tmp_path, _members(4))
    target = tmp_path / "calibrated.nc"
    calibration.calibrate_frame(raw, target, calibration.validate({"neighbourhood_fields": []}))
    view = tmp_path / "view.nc"
    calibration.write_map_view(raw, target, view, method="gaussian")
    with netCDF4.Dataset(view) as data, netCDF4.Dataset(target) as out:
        assert data["temperature2_percentiles"][:].tolist() == [10.0, 50.0, 90.0]
        np.testing.assert_array_equal(data["temperature2_percentile"][:], out["temperature2_calibrated_quantile"][:])


@pytest.mark.parametrize("asked", [False, True])
def test_collector_reduces_the_components_on_the_card(tmp_path, asked):
    cp = pytest.importorskip("cupy")
    try:
        cp.cuda.runtime.getDeviceCount()
    except Exception:
        pytest.skip("needs a CUDA device")
    from woof import rustwx
    from woof.ensemble.batch_product_output import HeadlineDiagnosticCollector
    renderer = rustwx.find_ensemble_product_renderer(None)
    if renderer is None:
        pytest.skip("rw_ensbatch is not built")
    rng = np.random.default_rng(7)
    values = {name: rng.normal(0.0, 6.0, (3,) + SHAPE).astype(np.float32) for name in ("U10", "V10")}
    values["T2"] = rng.normal(290.0, 2.0, (3,) + SHAPE).astype(np.float32)
    lon, lat = np.meshgrid(np.linspace(-97.6, -97.4, SHAPE[1]), np.linspace(35, 35.2, SHAPE[0]))
    start = datetime(2024, 1, 1)
    collector = HeadlineDiagnosticCollector(tmp_path, members=3, renderer=renderer, start_time=start,
                                            thresholds={"u10": [], "v10": []} if asked else None,
                                            render_products=())
    for member in range(3):
        fields = {name: cp.asarray(value[member]) for name, value in values.items()}
        collector.submit(state=None, streamed=SimpleNamespace(history_fields=lambda f=fields: dict(f)),
                         metadata={"XLAT": lat, "XLONG": lon}, refl_field=None, valid_time=start,
                         grid_id=1, episode=0, member_id=member)
    collector.finish_run()
    (path,) = (tmp_path / "d01" / "ensemble" / "products").glob("*.nc")
    with netCDF4.Dataset(path) as data:
        data.set_auto_mask(False)
        np.testing.assert_allclose(data["temperature2_mean"][:], values["T2"].astype(np.float64).mean(0), rtol=1e-6)
        assert ("u10_mean" in data.variables, "v10_mean" in data.variables) == (asked, asked)
        if asked:
            for name, key in (("u10", "U10"), ("v10", "V10")):
                np.testing.assert_allclose(data[f"{name}_mean"][:], values[key].astype(np.float64).mean(0),
                                           rtol=1e-6, atol=1e-6)
                np.testing.assert_allclose(data[f"{name}_spread"][:], values[key].astype(np.float64).std(0, ddof=1),
                                           rtol=1e-6)
                assert f"{name}_probability" not in data.variables
