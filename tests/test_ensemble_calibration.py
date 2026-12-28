"""Opt-in calibrated ensemble products ([ensemble.calibration]), without CUDA (one CUDA cross-check)."""
from contextlib import nullcontext
from dataclasses import MISSING, fields
from datetime import datetime
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from woof.config import RunConfig
from woof.ensemble import calibration
from woof.ensemble.admission import EnsembleMemoryModel, MemoryComponent
from woof.ensemble.packing import CardBudget
from woof.ensemble.production import PreparedEnsembleSession
from woof.ensemble.request import EnsembleRequest
from woof.ensemble.runtime_context import current_capture

netCDF4 = pytest.importorskip("netCDF4")
pytest.importorskip("scipy")

COPIES = "engine mechanics test: members write their diagnostics from the member index"
SHAPE = (9, 11)
VALID = "2024-01-01_01:00:00"
RAIN_THRESHOLDS = (1.0, 5.0)


def _members(n, seed=3):
    rng = np.random.default_rng(seed)
    t2 = rng.normal(290.0, 1.5, size=(n,) + SHAPE).astype(np.float32)
    wind = np.abs(rng.normal(4.0, 2.0, size=(n,) + SHAPE)).astype(np.float32)
    rain = np.where(rng.random((n,) + SHAPE) < 0.15, rng.gamma(1.0, 4.0, (n,) + SHAPE), 0.0).astype(np.float32)
    return {"temperature2": t2, "wind10": wind, "rain_total": rain}


def write_raw_frame(root, members, *, nan_cell=None, weights=None):
    """A raw product frame in the engine's layout (batch_products.write_product_frame)."""
    from woof.io.classic_product import ClassicProduct
    n = next(iter(members.values())).shape[0]
    directory = root / "d01" / "ensemble" / "products"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "ensemble_2024-01-01_01-00-00.nc"
    lon, lat = np.meshgrid(np.linspace(-97.6, -97.4, SHAPE[1]), np.linspace(35, 35.2, SHAPE[0]))
    with ClassicProduct(path) as writer:
        writer.createDimension("south_north", SHAPE[0])
        writer.createDimension("west_east", SHAPE[1])
        writer.setncattr("ensemble_members", n)
        writer.setncattr("valid_time", VALID)
        writer.setncattr("spread_ddof", 1)
        from woof.ensemble.member_weights import weight_receipt
        writer.setncattr("ensemble_weighting", json.dumps(weight_receipt(range(n), weights), sort_keys=True))
        writer.createVariable("XLAT", "float32", ("south_north", "west_east"))[:] = lat.astype(np.float32)
        writer.createVariable("XLONG", "float32", ("south_north", "west_east"))[:] = lon.astype(np.float32)
        thresholds = {"temperature2": (290.0, 292.0), "wind10": (5.0, 10.0), "rain_total": RAIN_THRESHOLDS}
        for field, values in members.items():
            values = values.copy()
            if nan_cell is not None:
                values[0][nan_cell] = np.nan
            complete = np.isfinite(values).all(axis=0)
            mean = np.where(complete, values.astype(np.float64).mean(axis=0), np.nan).astype(np.float32)
            spread = np.where(complete, values.astype(np.float64).std(axis=0, ddof=1), np.nan).astype(np.float32)
            for kind, array in (("mean", mean), ("spread", spread)):
                v = writer.createVariable(f"{field}_{kind}", "float32", ("south_north", "west_east"))
                v.units = "K"
                v[:] = array
            writer.createVariable(f"{field}_finite_count", "uint32", ("south_north", "west_east"))[:] = \
                np.isfinite(values).sum(axis=0).astype(np.uint32)
            dim = f"{field}_threshold"
            writer.createDimension(dim, len(thresholds[field]))
            v = writer.createVariable(f"{field}_thresholds", "float32", (dim,))
            v.units = "mm" if field == "rain_total" else "K"
            v[:] = np.asarray(thresholds[field], np.float32)
            hit = np.stack([np.isfinite(values) & (values >= t) for t in thresholds[field]])
            v = writer.createVariable(f"{field}_probability", "float32", (dim, "south_north", "west_east"))
            v.comparison = "ge"
            v[:] = np.where(complete, hit.mean(axis=1), np.nan).astype(np.float32)
            words = (n + 63) // 64
            writer.createDimension(f"{field}_member_word", words)
            bits = np.zeros((len(thresholds[field]), words) + SHAPE, np.uint64)
            for m in range(n):
                bits[:, m // 64] |= hit[:, m].astype(np.uint64) << np.uint64(m % 64)
            writer.createVariable(f"{field}_paintball", "uint64",
                                  (dim, f"{field}_member_word", "south_north", "west_east"))[:] = bits
    manifest = root / "d01" / "ensemble-manifest.json"
    manifest.write_text(json.dumps({"frames": [{"valid_time": VALID, "status": "complete",
        "products": [str(path.relative_to(root))], "maps": []}]}), encoding="utf-8")
    return path


# --- the option ---------------------------------------------------------------

def test_defaults_are_recorded_only_when_requested():
    plain = EnsembleRequest.from_mapping({"members": 4})
    assert plain.calibration is None and "calibration" not in plain.receipt()
    chosen = EnsembleRequest.from_mapping({"members": 4, "calibration": {}})
    assert chosen.calibration == {"fields": ["temperature2", "dewpoint2", "wind10"], "inflation": "finite-ensemble",
        "parameters": {}, "quantiles": [0.1, 0.5, 0.9],
        "neighbourhood_fields": ["qpf_1h", "qpf_3h", "qpf_6h", "rain_total"],
        "neighbourhood_km": 40.0, "neighbourhood": "nmep"}
    again = EnsembleRequest.from_mapping(chosen.receipt())
    assert again.receipt() == chosen.receipt()


@pytest.mark.parametrize("table, words", [
    ({"bogus": 1}, "unknown keys"),
    ({"inflation": 0}, "positive"),
    ({"parameters": {"temperature2": {"c": 0, "d": 0}}}, "zero predictive variance"),
    ({"parameters": {"refl": {"a": 1}}}, "does not list"),
    ({"quantiles": [0.0]}, "strictly between"),
    ({"quantiles": []}, "at least one"),
    ({"neighbourhood": "max"}, "one of"),
    ({"fields": ["rain_total"]}, "not both"),
])
def test_refusals_name_the_key(table, words):
    with pytest.raises(ValueError, match=words):
        calibration.validate(table)


# --- distributions --------------------------------------------------------------

def _integrated_crps(cdf, y, lo, hi):
    from scipy.integrate import quad
    below = quad(lambda x: cdf(x) ** 2, lo, y, epsabs=1e-13, limit=200)[0] if y > lo else 0.0
    return below + quad(lambda x: (1.0 - cdf(x)) ** 2, max(y, lo), hi, epsabs=1e-13, limit=200)[0]


def test_closed_form_crps_matches_integration():
    from scipy.stats import norm, truncnorm
    for mu, sigma, y in ((1.0, 2.0, 0.3), (-0.5, 0.7, 1.4)):
        numeric = _integrated_crps(lambda x: norm.cdf(x, mu, sigma), y, mu - 12 * sigma, mu + 12 * sigma)
        assert calibration.crps_normal(mu, sigma, y) == pytest.approx(numeric, rel=1e-5)
        dist = truncnorm((0 - mu) / sigma, np.inf, loc=mu, scale=sigma)
        numeric = _integrated_crps(dist.cdf, max(y, 0.0), 0.0, mu + 14 * sigma)
        assert calibration.crps_truncated_normal(mu, sigma, max(y, 0.0)) == pytest.approx(numeric, rel=1e-4)


def test_truncated_moments_quantiles_and_exceedance():
    from scipy.stats import truncnorm
    mu, sigma = np.array([1.0, -1.0]), np.array([2.0, 1.5])
    dist = truncnorm(-mu / sigma, np.inf, loc=mu, scale=sigma)
    mean, sd = calibration.predictive_mean_sd(mu, sigma, truncated=True)
    np.testing.assert_allclose(mean, dist.mean(), rtol=1e-10)
    np.testing.assert_allclose(sd, dist.std(), rtol=1e-10)
    np.testing.assert_allclose(calibration.quantile(mu, sigma, 0.3, truncated=True), dist.ppf(0.3), rtol=1e-10)
    np.testing.assert_allclose(calibration.exceedance(mu, sigma, 2.0, "ge", truncated=True), dist.sf(2.0), rtol=1e-10)
    # a zero scale is a point mass
    point = calibration.exceedance(np.array([3.0]), np.array([0.0]), 3.0, "ge", truncated=False)
    assert point.tolist() == [1.0]


def test_truncated_far_tail_stays_finite():
    # locations far below zero: Phi(location/scale) underflows or 1 - Phi rounds to 0
    from scipy.stats import truncnorm
    for mu, sigma in ((-10.0, 1.0), (-40.0, 1.0)):
        dist = truncnorm(-mu / sigma, np.inf, loc=mu, scale=sigma)
        mean, sd = calibration.predictive_mean_sd(np.array([mu]), np.array([sigma]), truncated=True)
        np.testing.assert_allclose(mean, dist.mean(), rtol=1e-6)
        np.testing.assert_allclose(sd, dist.std(), rtol=1e-4)
        for level in (0.1, 0.5, 0.9):
            value = calibration.quantile(np.array([mu]), np.array([sigma]), level, truncated=True)
            np.testing.assert_allclose(value, dist.ppf(level), rtol=1e-6)
        threshold = float(dist.ppf(0.5))
        np.testing.assert_allclose(calibration.exceedance(np.array([mu]), np.array([sigma]), threshold, "ge",
                                                          truncated=True), 0.5, rtol=1e-6)
    mu, sigma, y = -10.0, 1.0, 0.05
    dist = truncnorm(-mu / sigma, np.inf, loc=mu, scale=sigma)
    numeric = _integrated_crps(dist.cdf, y, 0.0, 2.0)
    assert calibration.crps_truncated_normal(mu, sigma, y) == pytest.approx(numeric, rel=1e-4)
    assert np.isfinite(calibration.crps_truncated_normal(-40.0, 1.0, 0.01))


def test_effective_members_ignore_the_mass_scale():
    for scale in (1.0, 1e200, 1e-200):
        assert calibration.effective_members(2, [1.0 * scale, 2.0 * scale]) == pytest.approx(1.8)


def test_lifecycle_and_moved_domains_resolve_their_grid_spacing():
    spacing = {"d01": 3000.0, "d02": 1000.0}
    assert calibration._spacing(spacing, "d02") == 1000.0
    assert calibration._spacing(spacing, "d02-episode-001") == 1000.0
    assert calibration._spacing(spacing, "d02-grid-abc") == 1000.0
    assert calibration._spacing(spacing, "d03") is None


def test_fit_recovers_known_parameters():
    rng = np.random.default_rng(11)
    mean = rng.normal(0, 3, 4000)
    spread = rng.uniform(0.5, 2.0, 4000)
    obs = 0.5 + 0.9 * mean + rng.normal(0, 1, 4000) * np.sqrt(0.25 + 1.5 * spread ** 2)
    fit = calibration.fit_ngr(mean, spread, obs)
    assert fit["a"] == pytest.approx(0.5, abs=0.1) and fit["b"] == pytest.approx(0.9, abs=0.03)
    assert fit["d"] == pytest.approx(1.5, rel=0.15) and fit["crps"] < fit["crps_unfitted"]


# --- frames -------------------------------------------------------------------------

def test_frame_is_calibrated_beside_unchanged_raw_products(tmp_path):
    members = _members(4)
    raw = write_raw_frame(tmp_path, members, nan_cell=(2, 3))
    before = raw.read_bytes()
    options = calibration.validate({"parameters": {"temperature2": {"a": 0.1, "b": 1.0, "c": 0.04, "d": 2.0}}})
    receipt = calibration.calibrate_run(tmp_path, {"domain_manifests": [
        {"domain": "d01", "manifest": "d01/ensemble-manifest.json"}]}, options, grid_spacing_m={"d01": 3000.0})
    assert raw.read_bytes() == before
    assert receipt["domains"] == [{"domain": "d01", "manifest": "d01/ensemble/calibrated/calibration-manifest.json",
                                   "frames": 1, "skipped_frames": 0}]
    record = json.loads((tmp_path / receipt["domains"][0]["manifest"]).read_text())
    frame = record["frames"][0]
    assert frame["fields"]["temperature2"]["parameter_origin"] == "config parameters"
    assert frame["fields"]["wind10"]["parameters"]["d"] == pytest.approx(1.25)
    assert frame["fields"]["wind10"]["method"] == "ngr-truncated-normal"
    assert frame["fields"]["rain_total"]["radius_cells"] == pytest.approx(40000 / 3000)
    assert frame["skipped"]["dewpoint2"] == "no mean/spread product in this frame"
    assert set(frame["skipped"]) == {"dewpoint2", "qpf_1h", "qpf_3h", "qpf_6h"}
    with netCDF4.Dataset(tmp_path / frame["target"]) as out, netCDF4.Dataset(raw) as src:
        out.set_auto_mask(False)
        src.set_auto_mask(False)
        mean = src["temperature2_mean"][:].astype(np.float64)
        spread = src["temperature2_spread"][:].astype(np.float64)
        scale = np.sqrt(0.04 + 2.0 * spread ** 2)
        from scipy.stats import norm
        expected = norm.sf(292.0, 0.1 + mean, scale).astype(np.float32)
        np.testing.assert_allclose(out["temperature2_calibrated_probability"][1], expected, atol=2e-7)
        np.testing.assert_allclose(out["temperature2_calibrated_spread"][:], scale.astype(np.float32), rtol=1e-6)
        assert math.isnan(out["temperature2_calibrated_mean"][2, 3])
        assert math.isnan(out["rain_total_calibrated_nmep"][0, 2, 3])
        # NMEP brute force from the member values
        values = members["rain_total"].copy()
        values[0][2, 3] = np.nan
        r = 40000 / 3000
        brute = np.empty((2,) + SHAPE, np.float32)
        for t, threshold in enumerate(RAIN_THRESHOLDS):
            for y in range(SHAPE[0]):
                for x in range(SHAPE[1]):
                    count = 0
                    for m in range(4):
                        count += any(np.isfinite(values[m, yy, xx]) and values[m, yy, xx] >= threshold
                                     for yy in range(SHAPE[0]) for xx in range(SHAPE[1])
                                     if (yy - y) ** 2 + (xx - x) ** 2 <= r * r)
                    brute[t, y, x] = np.float32(count / 4)
        brute[:, 2, 3] = np.nan
        np.testing.assert_array_equal(out["rain_total_calibrated_nmep"][:], brute)


def test_nep_and_small_radius():
    p = np.zeros((1, 5, 5))
    p[0, 2, 2] = 1.0
    p[0, 0, 0] = np.nan
    out = calibration.nep(p, 1.0)
    assert out[0, 2, 2] == pytest.approx(0.2) and out[0, 1, 2] == pytest.approx(0.2)
    assert math.isnan(out[0, 0, 0]) and out[0, 0, 1] == 0.0


def test_weighted_nmep_uses_the_roster_masses():
    bits = np.zeros((1, 3, 3, 3), bool)
    bits[0, 1, 1, 1] = True
    out = calibration.nmep(bits, np.ones((3, 3), bool), 1.0, weights=[1.0, 2.0, 1.0])
    assert out[0, 1, 1] == np.float32(0.5) and out[0, 0, 0] == 0.0


def test_cli_apply_on_a_product_tree(tmp_path, capsys):
    write_raw_frame(tmp_path, _members(3))
    assert calibration._main(["apply", str(tmp_path), "--grid-spacing-m", "3000"]) == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["domains"][0]["frames"] == 1
    assert (tmp_path / "d01/ensemble/calibrated/ensemble_2024-01-01_01-00-00_calibrated.nc").is_file()


def test_cli_fit_writes_a_parameters_file_the_option_reads(tmp_path):
    rng = np.random.default_rng(2)
    mean, spread = rng.normal(290, 2, 500), rng.uniform(0.2, 1.0, 500)
    np.savez(tmp_path / "t2.npz", mean=mean, spread=spread, observation=mean + rng.normal(0, 1.0, 500))
    assert calibration._main(["fit", "--field", f"temperature2={tmp_path / 't2.npz'}",
                              "--out", str(tmp_path / "p.json")]) == 0
    options = calibration.validate({"parameters_file": str(tmp_path / "p.json")})
    fields, sha = calibration.read_parameters_file(options["parameters_file"])
    assert set(fields) == {"temperature2"} and len(sha) == 64
    row, origin = calibration.field_parameters(options, "temperature2", 4.0, fields)
    assert origin == "parameters_file" and row == fields["temperature2"]


# --- the session ---------------------------------------------------------------------

class FrameCollector:
    def __init__(self, root):
        self.root = root

    def submit(self, **row):
        raise AssertionError("unused")

    def finish_run(self):
        write_raw_frame(self.root, _members(4))
        return {"domain_manifests": [{"domain": "d01", "manifest": "d01/ensemble-manifest.json"}]}

    def require_complete(self):
        return {}


def _run(tmp_path, request):
    run = tmp_path / "run"
    collector = FrameCollector(run)

    def runner(member_inputs, **kwargs):
        current_capture()
        return {"status": "PASS"}
    plain = {f.name: f.default for f in fields(RunConfig) if f.default is not MISSING}
    cfg = SimpleNamespace(**{**plain, "dt": 3, "use_adaptive_time_step": True, "mp_physics": 16, "sf_surface_physics": 2, "dx": 3000.0, "dy": 3000.0,
                             "nx": 8, "ny": 8, "nz": 4})
    exp = SimpleNamespace(run_seconds=3600, start_time=datetime(2024, 1, 1), root=SimpleNamespace(run=cfg, parent_id=0),
                          domains=(SimpleNamespace(grid_id=1, run=cfg),))
    session = PreparedEnsembleSession(request, output_directory=run, collector=collector,
        cards=(CardBudget(0, 1000),),
        memory_model=EnsembleMemoryModel((MemoryComponent("ordinary", "ordinary", fixed_bytes=100),)),
        device_scope=lambda _: nullcontext(), identical_members=COPIES)
    manifest = session.run_prepared(runner, SimpleNamespace(experiment=exp, boundary_interval_seconds=3600))
    return manifest, run


def test_default_session_writes_no_calibration(tmp_path):
    manifest, run = _run(tmp_path, {"members": 4})
    assert "ensemble_calibration" not in manifest and "calibration" not in manifest["request"]
    assert not (run / "d01" / "ensemble" / "calibrated").exists()


def test_opted_in_session_records_the_calibration(tmp_path):
    manifest, run = _run(tmp_path, {"members": 4, "calibration": {"neighbourhood_km": 9.0}})
    receipt = manifest["ensemble_calibration"]
    assert receipt["options"]["neighbourhood_km"] == 9.0 and receipt["domains"][0]["frames"] == 1
    record = json.loads((run / receipt["domains"][0]["manifest"]).read_text())
    assert record["frames"][0]["fields"]["rain_total"]["radius_cells"] == pytest.approx(3.0)
    assert json.loads((run / "ensemble-run.json").read_text())["ensemble_calibration"] == receipt


# --- the engine's GPU NMEP ------------------------------------------------------------

def test_host_nmep_equals_the_engine_gpu_nmep():
    cp = pytest.importorskip("cupy")
    try:
        cp.cuda.runtime.getDeviceCount()
    except Exception:
        pytest.skip("needs a CUDA device")
    from woof.ensemble.batch_products import FieldProducts, reduce_neighbourhood
    values = _members(5, seed=8)["rain_total"]
    values[2, 4, 4] = np.nan
    request = FieldProducts("rain_total", "mm", RAIN_THRESHOLDS, nmep_km=(9.0, 15.0), grid_spacing_m=3000.0)
    gpu = cp.asnumpy(reduce_neighbourhood(cp.asarray(values), request, cp)["rain_total:nmep"])
    hit = np.stack([np.isfinite(values) & (values >= t) for t in RAIN_THRESHOLDS])
    complete = np.isfinite(values).all(axis=0)
    for r, km in enumerate(request.nmep_km):
        host = calibration.nmep(hit, complete, km * 1000.0 / 3000.0)
        np.testing.assert_array_equal(host, gpu[r])


def test_maps_are_opt_in_and_drawn_from_the_calibrated_planes(tmp_path, monkeypatch):
    from woof import rustwx
    calls = []

    def renderer(_exe, view, *, out_dir, domain, fields, products, source_label):
        with netCDF4.Dataset(view) as d:
            d.set_auto_mask(False)
            calls.append((sorted(fields), products, source_label, {n: np.array(d[n][:]) for n in d.variables},
                          d.getncattr("ensemble_contract")))
        return [Path(out_dir) / f"{len(calls)}.png"], ""

    monkeypatch.setattr(rustwx, "run_ensemble_product_renderer", renderer)
    monkeypatch.setattr(rustwx, "ensemble_percentile_unavailable", lambda renderer=None: None)
    write_raw_frame(tmp_path, _members(4), nan_cell=(2, 3))
    run = {"domain_manifests": [{"domain": "d01", "manifest": "d01/ensemble-manifest.json"}]}
    assert "maps" not in calibration.validate({})
    calibration.calibrate_run(tmp_path, run, calibration.validate({}), grid_spacing_m={"d01": 3000.0})
    assert not calls
    calibration.calibrate_run(tmp_path, run, calibration.validate({"maps": True}), grid_spacing_m={"d01": 3000.0})
    (fields, products, label, planes, contract), quantile_call, (near, nmep_products, near_label, nmep_planes, _) = calls
    assert quantile_call[:3] == (fields, ("percentile",), label)
    assert fields == ["temperature2", "wind10"] and products == ("mean", "spread", "prob")
    assert near == ["rain_total"] and nmep_products == ("nmep",) and "NMEP within 40 km" in near_label
    assert "calibrated" in label and contract == "gpuwm-resident-ensemble-products.v1"
    out = tmp_path / "d01/ensemble/calibrated"
    with netCDF4.Dataset(out / "ensemble_2024-01-01_01-00-00_calibrated.nc") as cal:
        cal.set_auto_mask(False)
        np.testing.assert_array_equal(planes["temperature2_mean"], cal["temperature2_calibrated_mean"][:])
        np.testing.assert_array_equal(planes["wind10_probability"], cal["wind10_calibrated_probability"][:])
        np.testing.assert_array_equal(nmep_planes["rain_total_nmep"][0], cal["rain_total_calibrated_nmep"][:])
    assert planes["temperature2_finite_count"][2, 3] == 0
    assert not list(out.glob("*.view.nc"))


def test_calibrated_maps_render(tmp_path):
    """The real renderer reads the view (skips where rw_ensbatch is not built)."""
    from woof import rustwx
    if rustwx.find_ensemble_product_renderer() is None:
        pytest.skip("rw_ensbatch is not built")
    write_raw_frame(tmp_path, _members(4), nan_cell=(2, 3))
    for method in ("nmep", "nep"):
        receipt = calibration.calibrate_run(tmp_path, {"domain_manifests": [
            {"domain": "d01", "manifest": "d01/ensemble-manifest.json"}]},
            calibration.validate({"maps": True, "neighbourhood": method}), grid_spacing_m={"d01": 3000.0})
        record = json.loads((tmp_path / receipt["domains"][0]["manifest"]).read_text())
        maps = record["frames"][0]["maps"]
        assert maps and all((tmp_path / item).is_file() for item in maps)
        for field in ("temperature2", "wind10", "rain_total"):
            assert any(field in item for item in maps), (method, field)
        if rustwx.ensemble_percentile_unavailable(None) is None:
            assert any("ens_pct10_temperature2" in item for item in maps), method


def test_hourly_amounts_are_left_out_of_an_off_hour_view(tmp_path, monkeypatch):
    raw = write_raw_frame(tmp_path, _members(4))
    calibration.calibrate_run(tmp_path, {"domain_manifests": [
        {"domain": "d01", "manifest": "d01/ensemble-manifest.json"}]}, calibration.validate({}),
        grid_spacing_m={"d01": 3000.0})
    cal = tmp_path / "d01/ensemble/calibrated" / f"{raw.stem}_calibrated.nc"
    monkeypatch.setattr(calibration, "HOURLY_MAP_FIELDS", frozenset(["rain_total"]))
    view = tmp_path / "view.nc"
    assert calibration.write_map_view(raw, cal, view, method="nmep") == ["rain_total"]
    off = tmp_path / "off.nc"
    off.write_bytes(raw.read_bytes().replace(VALID.encode(), VALID.replace(":00:00", ":15:00").encode()))
    assert calibration.write_map_view(off, cal, tmp_path / "off-view.nc", method="nmep") == []
