"""Observation-only analysis rows (HealDA v2): one lead-0 frame, opt-in by source name.

No optional runtime, model, download or device is used: Earth2Studio and torch are
stand-ins, numpy and xarray are real.
"""
from datetime import datetime
import json
from pathlib import Path
import os
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import xarray as xr

from woof import earth2_run, earth2_runner


def _row():
    return earth2_run.resolve_model("healda-v2")


@pytest.fixture
def fake_runtime(monkeypatch):
    """Stand-in earth2studio.data / .models.da and torch; returns the call log."""
    calls = {}
    modules = {name: ModuleType(name) for name in
               ("earth2studio", "earth2studio.data", "earth2studio.models", "earth2studio.models.da",
                "earth2studio.models.auto", "torch")}
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    torch = modules["torch"]
    torch.device = lambda value: value
    torch.cuda = SimpleNamespace(synchronize=lambda: None)

    class Source:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    for name in ("NNJAObsConv", "NNJAObsSatwnd", "NNJAObsSat"):
        setattr(modules["earth2studio.data"], name, type(name, (Source,), {}))
    rows = {"value": [3, 2, 1, 4, 0]}

    def fetch_dataframes(requests, time):
        calls["requests"] = requests
        calls["time"] = time
        return [list(range(n)) for n in rows["value"][:len(requests)]]

    modules["earth2studio.data"].fetch_dataframes = fetch_dataframes
    channels = _row()[1]["channels"]

    class Model:
        sensor_indices = {"atms": [1]}
        _streams = ("prepbufr", "gpsro", "satwnd", "atms", "amsua")

        @classmethod
        def load_default_package(cls):
            return "default"

        @classmethod
        def load_model(cls, package, **kwargs):
            calls["package"] = package
            return cls()

        def to(self, device):
            calls["device"] = device
            return self

        def input_coords(self):
            return ("conv", "gpsro", "satwnd", "atms", "amsua")

        def __call__(self, *frames):
            calls["frames"] = frames
            lat, lon = np.linspace(90, -90, 5), np.linspace(0, 360, 8, endpoint=False)
            values = np.arange(len(channels) * 40, dtype=np.float32).reshape(1, len(channels), 5, 8)
            return xr.DataArray(values, dims=["time", "variable", "lat", "lon"],
                                coords={"time": calls["time"], "variable": channels, "lat": lat, "lon": lon})

    modules["earth2studio.models.da"].HealDAv2 = Model
    written = {}

    class Frames:
        def __init__(self, output, members, seed, workers, seeds=None, attributes=None, *rest):
            written.update(output=output, members=members)

        def add_array(self, x):
            written["template"] = x

        def write(self, x):
            written["array"] = x

        def close(self):
            return [{"path": "frame.nc", "member": 0, "lead_hours": 0}]

    monkeypatch.setattr(earth2_runner, "ParallelFrames", Frames)

    def kernels(device, request):
        calls["kernels_device"] = device
        return {"kernels": "upstream" if device == "cuda" else "torch", "patched": []}

    monkeypatch.setattr(earth2_runner, "_healda_kernels", kernels)
    calls["written"], calls["rows"] = written, rows
    return calls


def _request(tmp_path, **changes):
    model_id, row = _row()
    request = {"kind": "assimilation", "model_class": row["earth2studio_class"],
               "init": "2026-01-15T00:00:00", "output": str(tmp_path / "a.nc"), "members": [0],
               "seed": 0, "area": None, "observations": row["observations"], "loader_kwargs": {}}
    request.update(changes)
    return request


def _assimilate(request):
    stages = []
    result = earth2_runner.assimilate(request, 2, 0.0, None,
                                      lambda name, *_: stages.append(name))
    return result, stages


def test_an_analysis_keeps_its_compiled_kernels_beside_the_weights(fake_runtime, monkeypatch, tmp_path):
    cache = earth2_runner._COMPILE_CACHE
    monkeypatch.setattr(sys.modules["earth2studio.models.auto"], "Package", lambda root, **_: root, raising=False)
    monkeypatch.setattr(earth2_runner, "_GIVEN_COMPILE_CACHE", {})
    monkeypatch.setattr(cache, "cache_key", lambda torch, **parts: parts)
    order = []
    monkeypatch.setattr(earth2_runner, "_healda_kernels",
                        lambda *_: order.append(os.environ[cache.INDUCTOR]) or {"kernels": "upstream", "patched": []})
    for name in (cache.INDUCTOR, cache.TRITON):
        monkeypatch.setenv(name, "torch-default")
    result, _ = _assimilate(_request(tmp_path, weight_cache=str(tmp_path / "weights"), package_root="p@rev"))
    record = result["kernels"]["compile_cache"]
    assert record["location"] == "weight cache" and result["kernels"]["kernels"] == "upstream"
    # Set before the kernels, and so before the model is imported
    assert order == [record["directories"][cache.INDUCTOR]]
    assert order[0].startswith(str(tmp_path / "weights" / "compiled"))


def test_analysis_is_member_zero_lead_zero_with_observation_inventory(fake_runtime, tmp_path):
    result, stages = _assimilate(_request(tmp_path))
    x = fake_runtime["written"]["array"]
    assert list(x.dims) == ["ensemble", "time", "lead_time", "variable", "lat", "lon"]
    assert x.coords["lead_time"].values.tolist() == [np.timedelta64(0, "h")]
    assert x.coords["ensemble"].values.tolist() == [0]
    assert result["observations"]["counts"] == {"prepbufr": 3, "gpsro": 2, "satwnd": 1, "atms": 4, "amsua": 0}
    assert result["observations"]["window_hours"] == [-45, 3]
    assert stages == ["model_load", "observations", "analysis", "staging_tail"]
    conv, gpsro, winds, *sats = [source for source, _ in fake_runtime["requests"]]
    assert conv is gpsro and type(conv).__name__ == "NNJAObsConv"
    assert conv.kwargs["exclude_message_types"] == ("SATWND",) and conv.kwargs["layout"] == "wide"
    assert [h.total_seconds() / 3600 for h in conv.kwargs["time_tolerance"]] == [-45, 3]
    assert len(sats) == 2 and sats[0].kwargs["sensor_indices"] == {"atms": [1]}


def test_conventional_only_drops_radiance_streams(fake_runtime, tmp_path):
    request = _request(tmp_path)
    request["observations"] = dict(request["observations"], satellite=False)
    result, _ = _assimilate(request)
    assert len(fake_runtime["requests"]) == 3 and len(fake_runtime["frames"]) == 3
    assert result["observations"]["satellite"] is False


def test_area_crops_the_written_frame(fake_runtime, tmp_path):
    _assimilate(_request(tmp_path, area=[0.0, 40.0, 50.0, 100.0]))
    x = fake_runtime["written"]["array"]
    assert x.coords["lat"].values.tolist() == [45.0, 0.0]
    assert x.coords["lon"].values.tolist() == [45.0, 90.0]


def test_a_denied_stream_is_not_fetched(fake_runtime, monkeypatch, tmp_path):
    ensemble = earth2_runner._load_obs_module("e2s_da_ensemble")
    # The stand-in tables are lists; what a deny does to a table is tested in test_earth2_da_ensemble.py
    monkeypatch.setattr(ensemble, "deny", lambda frame, *_: (frame, 0))
    monkeypatch.setattr(earth2_runner, "_load_obs_module", lambda name: ensemble)
    result, _ = _assimilate(_request(tmp_path, ensemble={"deny": ["satwnd", "stream:gpsro"]}))
    assert [schema for _, schema in fake_runtime["requests"]] == ["conv", "atms", "amsua"]
    assert fake_runtime["frames"] == (list(range(3)), None, None, list(range(2)), list(range(1)))
    assert result["observations"]["counts"] == {"prepbufr": 3, "gpsro": None, "satwnd": None, "atms": 2, "amsua": 1}
    assert result["ensemble"]["members"][0]["deny"] == {"satwnd": "not loaded", "gpsro": "not loaded"}
    fake_runtime["rows"]["value"] = [0, 0, 0]
    with pytest.raises(ValueError, match="outside the denied gpsro, satwnd"):
        _assimilate(_request(tmp_path, ensemble={"deny": ["satwnd", "stream:gpsro"]}))


def test_an_analysis_from_no_observations_is_refused(fake_runtime, tmp_path):
    fake_runtime["rows"]["value"] = [0, 0, 0, 0, 0]
    with pytest.raises(ValueError, match="no observations"):
        _assimilate(_request(tmp_path))
    assert "array" not in fake_runtime["written"]


@pytest.mark.parametrize("hours,start", [(6, 0), (0, 6), (-6, 0)])
def test_analysis_row_refuses_forecast_leads(monkeypatch, tmp_path, hours, start):
    monkeypatch.setattr(earth2_run, "earth2_python", lambda: pytest.fail("refusal probed the runtime"))
    with pytest.raises(ValueError, match="analysis"):
        earth2_run.run_model(model="healda-v2", cycle=datetime(2026, 1, 15), hours=hours, area=None,
                             out=tmp_path, forecast_start_hour=start, prepare_only=True)


def test_forecast_rows_still_refuse_zero_hours(tmp_path):
    with pytest.raises(ValueError, match="clock"):
        earth2_run.run_model(model="fcn3", cycle=datetime(2026, 1, 15), hours=0, area=None,
                             out=tmp_path, prepare_only=True)


def test_analysis_request_carries_the_observation_contract(monkeypatch, tmp_path):
    monkeypatch.setenv("GPUWM_NO_LOCAL_GPU", "1")
    monkeypatch.setenv("WOOF_EARTH2_CACHE", str(tmp_path / "weights"))
    from woof import hf_fetch
    monkeypatch.setattr(hf_fetch, "fetch", lambda *_: {"package_root": str(tmp_path / "package")})
    monkeypatch.setattr(earth2_run, "_donor", lambda **kwargs: {"parallelism": "1 thread"})
    seen = {}

    def python(extras=()):
        seen["python_extras"] = extras
        return sys.executable

    monkeypatch.setattr(earth2_run, "earth2_python", python)

    def run(command, **kwargs):
        seen.update(json.loads(Path(command[-1]).read_text()))
        kwargs["stdout"].write(json.dumps({"schema": "gpuwm-earth2-loader-preparation-v2", "stages": [],
                                          "model_constructed": False, "gpu_used": False}) + "\n")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(earth2_run.subprocess, "run", run)
    earth2_run.run_model(model="earth2-healda-v2", cycle=datetime(2026, 1, 15), hours=0, area=None,
                         out=tmp_path, prepare_only=True)
    _, row = _row()
    assert seen["kind"] == "assimilation" and seen["steps"] == 0
    assert seen["observations"] == dict(row["observations"], time_of_day_out_of_training=False)
    assert seen["model_class"] == "HealDAv2" and seen["ic_class"] == "NNJAObsConv"
    assert seen["python_extras"] == (row["earth2studio_extra"],)


def test_an_unknown_kernel_choice_is_refused_before_the_runtime_starts(monkeypatch, tmp_path):
    monkeypatch.setenv("GPUWM_NO_LOCAL_GPU", "1")
    monkeypatch.setenv("WOOF_EARTH2_CACHE", str(tmp_path / "weights"))
    monkeypatch.setenv("WOOF_HEALDA_KERNELS", "triton")
    from woof import hf_fetch
    monkeypatch.setattr(hf_fetch, "fetch", lambda *_: {"package_root": str(tmp_path / "package")})
    monkeypatch.setattr(earth2_run, "_donor", lambda **kwargs: {"parallelism": "1 thread"})
    monkeypatch.setattr(earth2_run, "earth2_python", lambda extras=(): sys.executable)
    monkeypatch.setattr(earth2_run.subprocess, "run", lambda *a, **k: pytest.fail("runtime started"))
    with pytest.raises(ValueError, match="WOOF_HEALDA_KERNELS='triton'"):
        earth2_run.run_model(model="earth2-healda-v2", cycle=datetime(2026, 1, 15), hours=0, area=None,
                             out=tmp_path, prepare_only=True)


def test_an_analysis_without_torch_forms_is_refused_off_cuda(fake_runtime, tmp_path):
    with pytest.raises(RuntimeError, match="runs only on CUDA"):
        earth2_runner.assimilate(_request(tmp_path, model_class="OtherDA"), 2, 0.0, None,
                                 lambda *_: None, "mps")


def test_runner_cpu_stage_constructs_no_analysis_model(monkeypatch, tmp_path, capsys):
    import importlib.metadata
    monkeypatch.setenv("GPUWM_NO_LOCAL_GPU", "1")
    monkeypatch.setattr(importlib.metadata, "version", lambda _: "1.0.0")
    monkeypatch.setitem(sys.modules, "earth2studio", None)
    monkeypatch.setattr(earth2_runner, "build_constructed",
                        lambda *_: pytest.fail("an analysis row has no constructed-model cache"))
    path = tmp_path / "request.json"
    path.write_text(json.dumps({"pinned_version": "1.0.0", "kind": "assimilation", "model_class": "HealDAv2",
                                "init": "2026-01-15T00:00:00", "weight_cache": str(tmp_path / "w"),
                                "data_cache": str(tmp_path / "d")}))
    assert earth2_runner.main(["runner", "--prepare-loader-inputs", str(path)]) == 0
    assert json.loads(capsys.readouterr().out)["model_constructed"] is False


def test_hex_analysis_row_has_no_spinup_and_only_lead_zero(tmp_path):
    from woof.hex import init_sources
    row = next(r for r in json.loads(init_sources.GENERATED_TABLE_PATH.read_text())["sources"]
               if r["id"] == "earth2-healda-v2")
    generation = row["generation"]
    assert generation["analysis"] is True and generation["spinup_hours"] == 0
    _, model = _row()
    assert generation["channels"] == model["channels"]
    assert generation["weights_revision"] == model["weights"]["revision"]
    assert row["license"]["weights"]["name"] == model["weights"]["licence"]
    with pytest.raises(Exception, match="no lead 6 h"):
        init_sources.generate(row, init_sources.Cycle.parse("2026-01-15T00"), 6, None, tmp_path)
    # member 0 is the deterministic analysis; analysis-ensemble members come from woof fetch --da-obs-*
    assert row["members"] == {"control": {"number": 0, "tag": "m{member:04d}"}, "perturbed": {"first": 1, "last": 999, "tag": "m{member:04d}"}}
    assert init_sources.template_context(init_sources.Cycle.parse("2026-01-15T00"), row, None, 0)["member"] == 0


@pytest.mark.parametrize("spinup", [6, False, None])
def test_hex_analysis_row_with_spinup_is_refused(spinup):
    import copy
    from woof.hex import init_sources
    row = copy.deepcopy(next(r for r in json.loads(init_sources.GENERATED_TABLE_PATH.read_text())["sources"]
                             if r["id"] == "earth2-healda-v2"))
    init_sources.validate_row(row)
    row["generation"]["spinup_hours"] = spinup
    with pytest.raises(Exception, match="spinup_hours 0"):
        init_sources.validate_row(row)


def test_analysis_extra_without_a_recipe_for_this_driver_is_refused_before_building(monkeypatch, tmp_path):
    from woof import earth2_env
    monkeypatch.delenv(earth2_env.PYTHON_ENV, raising=False)
    monkeypatch.setenv(earth2_env.ROOT_ENV, str(tmp_path / "env"))
    monkeypatch.setenv(earth2_env.RECIPE_ENV, "cu12")
    monkeypatch.setattr(earth2_env, "find_python", lambda *a, **k: (None, ["none"]))
    monkeypatch.setattr(earth2_env, "provision_supported", lambda: True)
    monkeypatch.setattr(earth2_env, "ensure", lambda *a, **k: pytest.fail("built an environment"))
    with pytest.raises(ValueError, match="no cu12 recipe"):
        earth2_env.earth2_python("earth2 analysis", ("da-healda-v2",), exact=True, provision=True)


def test_the_analysis_runs_on_cuda_with_the_upstream_kernels(fake_runtime, tmp_path):
    result, _ = _assimilate(_request(tmp_path))
    assert fake_runtime["device"] == "cuda" and fake_runtime["kernels_device"] == "cuda"
    assert result["device"] == "cuda" and result["kernels"]["kernels"] == "upstream"


def test_the_analysis_runs_on_metal_with_the_torch_kernels(fake_runtime, tmp_path):
    synced = []
    sys.modules["torch"].mps = SimpleNamespace(synchronize=lambda: synced.append(1))
    stages = []
    result = earth2_runner.assimilate(_request(tmp_path), 2, 0.0, None,
                                      lambda name, *_: stages.append(name), "mps")
    assert fake_runtime["device"] == "mps" and fake_runtime["kernels_device"] == "mps"
    assert result["device"] == "mps" and result["kernels"]["kernels"] == "torch"
    assert len(synced) == 2


def test_the_kernels_go_in_before_earth2studio_imports_healda(fake_runtime, monkeypatch, tmp_path):
    # earth2studio.models.da imports healda once; off CUDA healda needs the install's Triton stub
    # first, so the model module must not be imported before _healda_kernels runs.
    da = sys.modules["earth2studio.models.da"]
    monkeypatch.delitem(sys.modules, "earth2studio.models.da")
    order = []

    def kernels(device, request):
        order.append("earth2studio.models.da" in sys.modules)
        sys.modules["earth2studio.models.da"] = da
        return {"kernels": "torch", "patched": []}

    monkeypatch.setattr(earth2_runner, "_healda_kernels", kernels)
    sys.modules["torch"].mps = SimpleNamespace(synchronize=lambda: None)
    earth2_runner.assimilate(_request(tmp_path), 2, 0.0, None, lambda *_: None, "mps")
    assert order == [False]


@pytest.mark.parametrize("cuda,mps,expected", [(True, True, "cuda"), (False, True, "mps"),
                                               (False, False, None)])
def test_an_analysis_takes_the_cuda_card_then_metal(cuda, mps, expected):
    torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: cuda),
                            backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: mps)))
    if expected is None:
        with pytest.raises(RuntimeError, match="neither a CUDA device nor Metal"):
            earth2_runner.analysis_device(torch, {})
    else:
        assert earth2_runner.analysis_device(torch, {}) == expected


def test_the_metal_receipt_records_the_driver_allocation_not_a_cuda_peak():
    torch = SimpleNamespace(mps=SimpleNamespace(driver_allocated_memory=lambda: 3 * 2**30))
    memory = earth2_runner._assimilation_memory(torch, "mps", None)
    assert memory["mps_driver_gib"] == 3.0 and memory["peak_gpu_gib"] is None


def test_healda_inflate_scales_members_about_the_unwritten_control(fake_runtime, tmp_path, monkeypatch):
    model = sys.modules["earth2studio.models.da"].HealDAv2
    plain, count = model.__call__, []

    def call(self, *frames):
        count.append(1)
        return plain(self, *frames) + float(len(count))  # call k adds k
    model.__call__ = call
    ensemble = SimpleNamespace(apply_member=lambda frames, names, spec, member, *_: (frames, {"member": member}))
    spec = {"members": [2, 1], "inflate": 3.0, "member_plan": None}
    monkeypatch.setattr(earth2_runner, "_analysis_ensemble", lambda request: (spec, ensemble))
    written = []
    monkeypatch.setattr(earth2_runner, "ParallelFrames", lambda *args: SimpleNamespace(
        add_array=lambda x: None, write=written.append, close=lambda: []))
    result, _ = _assimilate(_request(tmp_path, members=[2, 1]))
    assert len(count) == 3 and len(written) == 2  # the control (member 0) ran first, unwritten
    base = plain(model(), *())
    control = base.values + 1.0
    for got, k in zip(written, (2, 3)):
        assert np.array_equal(got.values[0, :, 0], control + 3.0 * (base.values + k - control))
    assert [int(x.coords["ensemble"].values[0]) for x in written] == [0, 1]
    assert [m["member"] for m in result["ensemble"]["members"]] == [2, 1]
