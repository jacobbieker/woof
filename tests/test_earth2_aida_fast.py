"""woof.earth2_aida_fast: AIDA's fast CPU stages give the words of weathermesh-5c's own.

They need torch, and most need weathermesh-5c, which live in the Earth2Studio interpreter, not in
woof's envs: run them there (``$WOOF_EARTH2_PYTHON -m pytest tests/test_earth2_aida_fast.py``).
"""
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from woof import earth2_aida_fast as fast  # noqa: E402

DEVICES = ["cpu", pytest.param("cuda", marks=[pytest.mark.gpu, pytest.mark.skipif(not torch.cuda.is_available(),
                                                                            reason="no CUDA")])]


def _same(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("by", [1000.0, 21.7, 0.0033, 5412.93])
def test_divide_rounds_as_numpy_does(device, by):
    x = np.random.default_rng(0).normal(0, 300, 1 << 18).astype(np.float32)
    assert _same(fast.divide(torch.from_numpy(x).to(device), by).cpu().numpy(), x / np.float32(by))


def test_the_surface_cache_keeps_nan_and_signed_zero_apart():
    calls = []

    def plain(v, *, scale=1, offset=0, digits=1):
        calls.append(v)
        return str(v), scale, offset, digits

    value = fast.cached_surface_value(plain)
    assert value(1.5, digits=2) == value(1.5, digits=2) == ("1.5", 1, 0, 2) and len(calls) == 1
    assert value(1.5, digits=1) == ("1.5", 1, 0, 1)
    assert value(0.0)[0] == "0.0" and value(-0.0)[0] == "-0.0"
    assert value(float("nan"))[0] == "nan"


def test_install_refuses_any_device_but_cuda_by_name():
    for device in ("cpu", "mps"):
        with pytest.raises(RuntimeError, match=f"WOOF_AIDA_HOST=fast.*only on CUDA, not on {device}"):
            fast.install(device)


def _profiles():
    rng = np.random.default_rng(1)
    ident, elev = [], []
    for profile in range(40):
        n = int(rng.integers(1, 90))
        ident += [profile] * n
        elev += list(rng.uniform(-200, 45_000, n))
    # Leading profiles interleaved, so that grouping must not rely on contiguous reports
    order = np.concatenate([rng.permutation(120), np.arange(120, len(ident))])
    ident, elev = np.asarray(ident)[order], np.asarray(elev)[order]
    n = len(ident)
    fields = dict(profile_id=ident, elev=elev, gps_refractivity=300 * np.exp(-elev / 7000) * rng.uniform(.9, 1.1, n),
                  gps=0.02 * np.exp(-elev / 7000) * rng.uniform(.9, 1.1, n), lat=rng.uniform(-90, 90, n),
                  lon=rng.uniform(0, 360, n), confidence=np.where(ident % 7 == 0, 0.0, 100.0))
    fields["gps"][rng.integers(0, n, 30)] = np.nan
    times = np.datetime64("2026-01-01T00:20", "ns") + (ident % 3) * np.timedelta64(1, "h")
    hours = np.datetime64("2026-01-01T01", "ns") + (ident % 3) * np.timedelta64(1, "h")
    return fields, times, hours


@pytest.mark.parametrize("confidence", [True, False])
def test_radio_occultation_profiles_match_the_runtime(confidence):
    observations = pytest.importorskip("weathermesh5c.observations")
    fields, times, hours = _profiles()
    if not confidence:
        del fields["confidence"]
    plain, mine = observations._gpsro(fields, times, hours), fast.pack_gpsro(fields, times, hours)
    assert len(plain) == 3 and [hour for hour, _ in plain] == [hour for hour, _ in mine]
    assert all(_same(a, b) for (_, a), (_, b) in zip(plain, mine))


def test_no_occultation_profiles_give_no_hours():
    pytest.importorskip("weathermesh5c.observations")
    fields, times, hours = _profiles()
    none = np.zeros(len(times), bool)
    assert fast.pack_gpsro({k: v[none] for k, v in fields.items()}, times[none], hours[none]) == []


@pytest.mark.parametrize("device", DEVICES)
def test_the_background_matches_the_runtime(device):
    wm = pytest.importorskip("weathermesh5c.inference")
    p = pytest.importorskip("weathermesh5c.background.prepare")
    rng, columns, norms = np.random.default_rng(2), {}, p._norms()
    shape = p.GRID_SHAPE

    def field(mean, std):
        # Wide enough to reach the clamp
        return (float(mean) + float(std) * 6 * rng.standard_normal(shape, dtype=np.float32)).astype(np.float32)

    pressure, surface = {}, {}
    for name, parameter in wm.PRESSURE_INPUTS.items():
        for level in wm.OPEN_LEVELS:
            i = norms["levels"].index(level)
            x = field(norms[parameter]["mean"][i], norms[parameter]["std"][i])
            columns[f"{name}{level}"] = pressure.setdefault(parameter, {})[level] = (
                np.abs(x) if parameter == "133_q" else x)
    for name, parameter in wm.SURFACE_INPUTS.items():
        x = (rng.random(shape, dtype=np.float32) if parameter == "lsm" else
             field(280, 5) if parameter == "skt" else field(norms[parameter]["mean"], norms[parameter]["std"]))
        columns[name] = surface[parameter] = x
    lat, lon = np.arange(-89.5, 90), np.arange(0.5, 360)
    ocean = (285 + 5 * rng.standard_normal((180, 360), dtype=np.float32)).astype(np.float32)
    ocean[60:90, 40:80] = np.nan
    plain = p.build_background(p.OpenIFSFields(pressure, surface), oisst=wm.Inference.prepare_sst(ocean, lat, lon))
    runtime = SimpleNamespace(device=torch.device(device), prepare_sst=wm.Inference.prepare_sst)
    with ThreadPoolExecutor(1) as pool:
        mine = fast.prepare_background(runtime, columns, ocean, lat, lon, pool)
    assert _same(mine.cpu().numpy(), np.asarray(plain))


@pytest.mark.parametrize("pressure", [True, False])
@pytest.mark.parametrize("device", DEVICES)
def test_the_decoded_fields_match_the_runtime(device, pressure, monkeypatch):
    """The arithmetic after the decoder network, on random decoder output."""
    from contextlib import nullcontext
    wm = pytest.importorskip("weathermesh5c.inference")
    ensemble = pytest.importorskip("weathermesh5c.ensemble")
    output = pytest.importorskip("weathermesh5c.output")
    rng, count = np.random.default_rng(3), len(output.SURFACE_FIELDS)
    n = count + 25 * len(output.PRESSURE_FIELDS)
    transform = SimpleNamespace(global_means=rng.normal(0, 300, n).astype(np.float32),
                                global_standard_deviations=rng.uniform(.01, 900, n).astype(np.float32))
    raw = torch.from_numpy(rng.normal(0, 2, (2, 1, 40, 80, n)).astype(np.float16)).to(device)
    raw[0, 0, :5] = -0.0

    def decoder(model, state, *, include_pressure):
        both = raw[int(state.flatten()[0])]
        return output.DecodedProducts(surface=both[..., -count:],
                                      pressure=both[..., :-count] if include_pressure else None)

    for module in (wm, ensemble):
        monkeypatch.setattr(module, "decode_products_for_transfer", decoder)
    runtime = SimpleNamespace(device=torch.device(device), _model=None, _transform=transform, _autocast=nullcontext)
    latent = torch.arange(2.0)[:, None]
    plain = wm.Inference.decode(runtime, latent, pressure=pressure)
    mine = fast.decode(runtime, latent, pressure=pressure).cpu().numpy()
    assert plain.shape[:2] == (2, (n if pressure else count) + 2)
    # torch's CPU square root is not correctly rounded, CUDA's is: the two wind speeds, last, only compare there
    words = plain.shape[1] - (2 if device == "cpu" else 0)
    assert _same(plain[:, :words], mine[:, :words])
    assert np.allclose(plain, mine, rtol=3e-7, atol=0)


def test_reports_packed_on_threads_match_the_wrapper():
    wrapper = pytest.importorskip("earth2studio.models.da.aida")
    wm = pytest.importorskip("weathermesh5c.inference")
    import pandas as pd
    rng, frames = np.random.default_rng(4), []
    sources = ("adpupa", "windborne", "satwnd", "adpsfc", "atms", "mtiasi")
    for source in sources[:4]:
        n = 600
        frame = pd.DataFrame({name: rng.uniform(1, 80, n) for name in wrapper._schema(source) if name != "variable"})
        frame["time"] = np.datetime64("2026-01-01T00", "ns") + rng.integers(0, 6 * 3600, n) * np.timedelta64(1, "s")
        for name, values in (("station", "72469"), ("class", "ADPSFC"), ("subset", 1.0)):
            if name in frame:
                frame[name] = values
        for name, low, high in (("t", 220, 300), ("q", 1e-5, 1e-2), ("pres", 1e4, 1e5)):
            if f"observation_{name}" in frame:
                frame[f"observation_{name}"] = rng.uniform(low, high, n)
        # Repeated reports, which the runtime drops within their hour
        frames.append(pd.concat([frame, frame.iloc[::3]], ignore_index=True))
    frames += [None, frames[0].iloc[:0]]
    runtime = SimpleNamespace(observation_sources=sources, pack_raw_observations=wm.Inference.pack_raw_observations)
    plain = [wrapper._pack(runtime, source, frame) for source, frame in zip(sources, frames)]
    with ThreadPoolExecutor(7) as outer, ThreadPoolExecutor(4) as pool:
        mine = fast.pack_frames(runtime, sources, frames, outer, pool)
    assert [len(hours) > 1 for hours in plain] == [True] * 4 + [False] * 2
    for a, b in zip(plain, mine, strict=True):
        assert [hour for hour, _ in a] == [hour for hour, _ in b]
        assert all(_same(x, y) for (_, x), (_, y) in zip(a, b))
