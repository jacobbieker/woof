"""woof.rtm.crtm_allsky: cloudy CRTM radiances from the CloudCoeff tables (opt-in).

The cloud-building, column-gathering and mode tests always run.  The operator tests
need a library with the all-sky shim and ``CloudCoeff.bin``
(``python -m woof.rtm.crtm_build --install`` then ``--add-cloudcoeff``); without them
they skip.  The oracle tests also need ``WOOF_CRTM_ALLSKY_ORACLE``, the executable
``tools/crtm_allsky_oracle/build.sh`` builds: CRTM's own calls with no woof code
between them, which exact mode must match word for word.  The device test gathers
the columns on CUDA or Metal and must give the host's words.
"""
from __future__ import annotations

import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from test_rtm_crtm import _geometry, _wrf_state  # noqa: E402

from woof.rtm import crtm_allsky  # noqa: E402
from woof.rtm.crtm_allsky import (AllSkyRefused, correct_near_zero_overcast, near_zero_overcast_columns,  # noqa: E402
                                  resolve_mode)
from woof.rtm.profiles import (CLOUD_TYPES, GRAVITY, Clouds, clouds_from_hex_state,  # noqa: E402
                               clouds_from_mixing_ratios, clouds_from_wrf_state, profiles_from_hex_state,
                               profiles_from_wrf_state, take_columns)

WHEN = datetime(2024, 6, 1, 12)
SENSOR = "abi_g16"


def _cloudy_state(n=3, nz=40):
    state, _ = _wrf_state(n, nz)
    qc = np.zeros((n, nz))
    qi = np.zeros((n, nz))
    qc[:, 5:10] = 2.0e-4
    qi[:, 25:30] = 5.0e-5
    return dict(state, QCLOUD=qc, QICE=qi)


def _clouds(state, prof, *, radius=None, fraction=None):
    clouds = clouds_from_wrf_state(state, prof)
    radius_um = clouds.effective_radius_um if radius is None else np.where(clouds.water_content_kgm2 > 0, radius, 0.0)
    cf = clouds.cloud_fraction if fraction is None else np.full_like(clouds.cloud_fraction, fraction)
    return Clouds(types=clouds.types, water_content_kgm2=clouds.water_content_kgm2,
                  effective_radius_um=radius_um, cloud_fraction=cf)


def test_water_path_is_mixing_ratio_times_layer_mass_top_first():
    state = _cloudy_state()
    prof = profiles_from_wrf_state(state)
    clouds = clouds_from_wrf_state(state, prof)
    assert clouds.types == ("water", "ice") and clouds.layers == prof.layers
    mass = np.diff(prof.level_pressure_hpa, axis=1) * 100.0 / GRAVITY
    np.testing.assert_array_equal(clouds.water_content_kgm2[:, 0], state["QCLOUD"][:, ::-1] * mass)
    np.testing.assert_array_equal(clouds.effective_radius_um[:, 1], 30.0)
    np.testing.assert_array_equal(clouds.cloud_fraction, 1.0)


def test_wrf_radii_and_cloud_fraction_are_read_in_metres_bottom_first():
    state = _cloudy_state()
    n, nz = state["P"].shape
    re = np.linspace(5e-6, 20e-6, nz)[None, :].repeat(n, 0)
    cf = np.linspace(0.0, 1.0, nz)[None, :].repeat(n, 0)
    prof = profiles_from_wrf_state(state)
    clouds = clouds_from_wrf_state(dict(state, RE_CLOUD=re, CLDFRA=cf), prof)
    np.testing.assert_allclose(clouds.effective_radius_um[:, 0], re[:, ::-1] * 1e6)
    np.testing.assert_array_equal(clouds.cloud_fraction, cf[:, ::-1])


def test_hex_state_clouds_and_refusals():
    n, nz = 2, 12
    p = np.linspace(95000.0, 20000.0, nz)[None, :].repeat(n, 0)
    state = dict(theta=np.full((n, nz), 300.0), pressure=p, qv=np.full((n, nz), 1e-3),
                 surface_pressure=np.full(n, 100000.0), skintemp=np.full(n, 290.0), u10=np.ones(n),
                 v10=np.ones(n), xland=np.array([1.0, 2.0]), xice=np.zeros(n), snowc=np.zeros(n), ter=np.zeros(n),
                 qs=np.full((n, nz), 1e-4), cldfrac=np.full((n, nz), 0.5))
    prof = profiles_from_hex_state(state)
    clouds = clouds_from_hex_state(state, prof)
    assert clouds.types == ("snow",)
    np.testing.assert_array_equal(clouds.effective_radius_um, 600.0)
    np.testing.assert_array_equal(clouds.cloud_fraction, 0.5)
    with pytest.raises(KeyError, match="none of"):
        clouds_from_hex_state({k: v for k, v in state.items() if k != "qs"}, prof)
    with pytest.raises(ValueError, match="no mixing ratio"):
        clouds_from_mixing_ratios(prof, {"snow": state["qs"]}, effective_radius_um={"ice": 20.0})
    with pytest.raises(ValueError, match="cloud type"):
        Clouds(types=("smoke",), water_content_kgm2=np.zeros((n, 1, nz)), effective_radius_um=np.zeros((n, 1, nz)),
               cloud_fraction=np.zeros((n, nz)))
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        Clouds(types=("ice",), water_content_kgm2=np.zeros((n, 1, nz)), effective_radius_um=np.zeros((n, 1, nz)),
               cloud_fraction=np.full((n, nz), 1.5))


def test_take_columns_on_the_host():
    state = _cloudy_state()
    got = take_columns(state, [2, 0])
    np.testing.assert_array_equal(got["QCLOUD"], state["QCLOUD"][[2, 0]])
    assert got["P_TOP"] == state["P_TOP"]


def test_cs1_finds_profiles_crtm_runs_overcast_at_near_zero_fraction():
    state = _cloudy_state()
    prof = profiles_from_wrf_state(state)
    for fraction, overcast in ((0.0, False), (1e-13, False), (1e-9, True), (1e-6, True), (2e-6, False), (1.0, False)):
        clouds = _clouds(state, prof, fraction=fraction)
        assert (near_zero_overcast_columns(clouds).size == prof.count) is overcast, fraction
    clouds = _clouds(state, prof, fraction=1e-9)
    fixed, columns = correct_near_zero_overcast(clouds)
    assert columns.tolist() == [0, 1, 2]
    assert not fixed.water_content_kgm2.any() and not fixed.cloud_fraction.any()
    # one layer above 1e-6 makes the profile fractional, and CS1 leaves it alone
    cf = clouds.cloud_fraction.copy()
    cf[:, -8] = 0.3
    mixed = Clouds(types=clouds.types, water_content_kgm2=clouds.water_content_kgm2,
                   effective_radius_um=clouds.effective_radius_um, cloud_fraction=cf)
    assert near_zero_overcast_columns(mixed).size == 0


def test_mode_resolution(monkeypatch):
    monkeypatch.delenv("WOOF_PHYSICS_EXACT", raising=False)
    assert resolve_mode() == ("correct", ("CS1", "CS2"))
    assert resolve_mode(skip=("CS1",)) == ("correct", ("CS2",))
    assert resolve_mode("exact") == ("exact", ())
    monkeypatch.setenv("WOOF_PHYSICS_EXACT", "1")
    assert resolve_mode() == ("exact", ())
    with pytest.raises(AllSkyRefused, match="unknown"):
        resolve_mode(skip=("CS9",))
    with pytest.raises(AllSkyRefused, match="mode"):
        resolve_mode("fast")


def test_cloudcoeff_install_checks_the_pin_and_carries_across_a_reinstall(tmp_path, monkeypatch):
    from woof.rtm import crtm_build
    with pytest.raises(crtm_build.CrtmBuildError, match="not the pinned"):
        crtm_build.write_cloudcoeff(b"not the table", tmp_path / "a")
    assert not (tmp_path / "a" / crtm_build.CLOUDCOEFF_NAME).exists()
    data = b"stand-in table"
    monkeypatch.setattr(crtm_build, "CLOUDCOEFF_SHA256", __import__("hashlib").sha256(data).hexdigest())
    receipt = crtm_build.write_cloudcoeff(data, tmp_path / "a")
    assert receipt["member"].endswith("CloudCoeff/Little_Endian/CloudCoeff.bin")
    assert crtm_build.cloudcoeff_installed(tmp_path / "a")
    assert crtm_build.carry_cloudcoeff(tmp_path / "a", tmp_path / "b")
    assert crtm_build.cloudcoeff_installed(tmp_path / "b")
    (tmp_path / "b" / crtm_build.CLOUDCOEFF_NAME).write_bytes(b"changed")
    assert not crtm_build.cloudcoeff_installed(tmp_path / "b")
    assert "CloudCoeff.bin" not in crtm_build.wanted_coefficients()


def _allsky_ready() -> bool:
    from woof.rtm.crtm import _coefficient_path, is_available
    if not is_available([SENSOR]):
        return False
    try:
        return (_coefficient_path(None) / crtm_allsky.CLOUDCOEFF_FILE).is_file()
    except Exception:
        return False


needs_allsky = pytest.mark.skipif(not _allsky_ready(), reason="needs CRTM with CloudCoeff.bin "
                                  "(python -m woof.rtm.crtm_build --install; --add-cloudcoeff)")
ORACLE = os.environ.get("WOOF_CRTM_ALLSKY_ORACLE")
needs_oracle = pytest.mark.skipif(not (ORACLE and Path(ORACLE).is_file()),
                                  reason="needs WOOF_CRTM_ALLSKY_ORACLE (tools/crtm_allsky_oracle/build.sh)")


@pytest.fixture(scope="module")
def operator():
    from woof.rtm.crtm_allsky import AllSkyOperator
    with AllSkyOperator([SENSOR]) as op:
        yield op


@needs_allsky
def test_clear_sky_words_are_the_clear_operators(operator):
    """Loading the CloudCoeff table changes no clear-sky word."""
    state = _cloudy_state()
    prof = profiles_from_wrf_state(state)
    got = operator.simulate(SENSOR, prof, _geometry(prof.count), WHEN, jacobian=True)
    script = (
        "import sys, numpy as np; sys.path.insert(0, %r)\n"
        "from test_rtm_crtm_allsky import _cloudy_state, _geometry, WHEN, SENSOR\n"
        "from woof.rtm.crtm import ClearSkyOperator\n"
        "from woof.rtm.profiles import profiles_from_wrf_state\n"
        "prof = profiles_from_wrf_state(_cloudy_state())\n"
        "with ClearSkyOperator([SENSOR]) as op:\n"
        "    s = op.simulate(SENSOR, prof, _geometry(prof.count), WHEN, jacobian=True)\n"
        "np.savez(sys.argv[1], bt=s.brightness_temperature, kt=s.k_temperature, kq=s.k_water_vapour, ks=s.k_skin_temperature)\n"
    ) % str(Path(__file__).parent)
    out = Path(os.environ.get("TMPDIR", "/tmp")) / f"clear-{os.getpid()}.npz"
    run = subprocess.run([sys.executable, "-c", script, str(out)], capture_output=True, text=True, timeout=600)
    assert run.returncode == 0, run.stderr[-3000:]
    ref = np.load(out)
    out.unlink()
    for name, value in (("bt", got.brightness_temperature), ("kt", got.k_temperature),
                        ("kq", got.k_water_vapour), ("ks", got.k_skin_temperature)):
        np.testing.assert_array_equal(value.view(np.uint64), ref[name].view(np.uint64), err_msg=name)


@needs_allsky
def test_cloud_cools_the_window_and_k_matches_finite_differences(operator):
    state = _cloudy_state()
    prof = profiles_from_wrf_state(state)
    clouds = _clouds(state, prof, radius=10.0)
    geo = _geometry(prof.count)
    sim = operator.simulate_allsky(SENSOR, prof, clouds, geo, WHEN, channels=[13], jacobian=True)
    assert sim.mode == "correct" and sim.corrections == ("CS1", "CS2")
    assert np.all(sim.brightness_temperature < sim.clear_brightness_temperature - 5.0)
    np.testing.assert_array_equal(sim.total_cloud_cover, 1.0)
    # dBT/d(water path) in one cloudy layer against a forward difference
    layer = int(np.flatnonzero(clouds.water_content_kgm2[0, 0])[0])
    step = 1e-3 * clouds.water_content_kgm2[:, 0, layer]
    water = clouds.water_content_kgm2.copy()
    water[:, 0, layer] += step
    bumped = Clouds(types=clouds.types, water_content_kgm2=water, effective_radius_um=clouds.effective_radius_um,
                    cloud_fraction=clouds.cloud_fraction)
    after = operator.simulate_allsky(SENSOR, prof, bumped, geo, WHEN, channels=[13]).brightness_temperature[:, 0]
    fd = (after - sim.brightness_temperature[:, 0]) / step
    np.testing.assert_allclose(sim.k_water_content[:, 0, 0, layer], fd, rtol=0.02)


@needs_allsky
def test_cs1_and_cs2_change_only_what_they_name(operator):
    state = _cloudy_state()
    prof = profiles_from_wrf_state(state)
    geo = _geometry(prof.count)
    tiny = _clouds(state, prof, radius=10.0, fraction=1e-9)
    exact = operator.simulate_allsky(SENSOR, prof, tiny, geo, WHEN, channels=[13], mode="exact")
    fixed = operator.simulate_allsky(SENSOR, prof, tiny, geo, WHEN, channels=[13])
    clear = operator.simulate(SENSOR, prof, geo, WHEN, channels=[13]).brightness_temperature
    # CRTM runs a 1e-9 cloud fraction overcast (and, not fractional, reports that as Tb_Clear too);
    # corrected, it is clear sky
    assert np.all(exact.brightness_temperature < clear - 5.0)
    np.testing.assert_array_equal(exact.clear_brightness_temperature, exact.brightness_temperature)
    np.testing.assert_array_equal(fixed.brightness_temperature, clear)
    assert fixed.corrected_columns["CS1"] == prof.count and exact.corrected_columns == {}
    big = _clouds(state, prof, radius=150.0)
    k_exact = operator.simulate_allsky(SENSOR, prof, big, geo, WHEN, channels=[13], jacobian=True, mode="exact")
    k_fixed = operator.simulate_allsky(SENSOR, prof, big, geo, WHEN, channels=[13], jacobian=True)
    assert np.abs(k_exact.k_effective_radius).max() > 1e-3
    assert not k_fixed.k_effective_radius.any()
    np.testing.assert_array_equal(k_fixed.brightness_temperature, k_exact.brightness_temperature)
    np.testing.assert_array_equal(k_fixed.k_water_content, k_exact.k_water_content)
    bumped = _clouds(state, prof, radius=151.5)
    after = operator.simulate_allsky(SENSOR, prof, bumped, geo, WHEN, channels=[13], mode="exact")
    np.testing.assert_array_equal(after.brightness_temperature, k_exact.brightness_temperature)


@needs_allsky
def test_refusals(operator):
    state = _cloudy_state()
    prof = profiles_from_wrf_state(state)
    clouds = _clouds(state, prof)
    with pytest.raises(AllSkyRefused, match="overlap"):
        operator.simulate_allsky(SENSOR, prof, clouds, _geometry(prof.count), WHEN, overlap="sideways")
    with pytest.raises(Exception, match="differ"):
        operator.simulate_allsky(SENSOR, prof.subset([0, 1]), clouds, _geometry(2), WHEN)


def _oracle(prof, clouds, geo, *, overlap, jacobian, tmp):
    from woof.rtm.crtm import _GEOMETRY, _coefficient_path
    n, nlay, ncloud = prof.count, prof.layers, len(clouds.types)
    g = np.empty((n, 8))
    for k, name in enumerate(_GEOMETRY):
        g[:, k] = geo[name]
    g[:, 6] = np.mod(g[:, 6], 360.0)
    g[:, 7] = prof.surface_altitude_m
    header = np.array([n, nlay, ncloud, crtm_allsky.OVERLAPS[overlap], int(jacobian), WHEN.year, WHEN.month, WHEN.day,
                       *[CLOUD_TYPES[t] for t in clouds.types]], "<i4")
    arrays = [prof.level_pressure_hpa, prof.pressure_hpa, prof.temperature_k, prof.water_vapour_gkg, prof.ozone_ppmv,
              prof.surface_array(), g, clouds.water_content_kgm2, clouds.effective_radius_um, clouds.cloud_fraction]
    (tmp / "in.bin").write_bytes(header.tobytes() + b"".join(np.ascontiguousarray(a, "<f8").tobytes() for a in arrays))
    coeff = _coefficient_path(None)
    run = subprocess.run([ORACLE, SENSOR, str(coeff), crtm_allsky.CLOUDCOEFF_FILE, str(tmp / "in.bin"),
                          str(tmp / "out.bin")], capture_output=True, text=True, timeout=600)
    assert run.returncode == 0, run.stdout[-2000:] + run.stderr[-2000:]
    raw = (tmp / "out.bin").read_bytes()
    status, nchan = np.frombuffer(raw[:8], "<i4")
    assert status == 0
    values = np.frombuffer(raw[8:], "<f8")
    shapes = [("bt", (n, nchan)), ("bt_clear", (n, nchan)), ("tcc", (n, nchan))]
    if jacobian:
        shapes += [("kt", (n, nchan, nlay)), ("kq", (n, nchan, nlay)), ("ko", (n, nchan, nlay)), ("ks", (n, nchan)),
                   ("kw", (n, nchan, ncloud, nlay)), ("kr", (n, nchan, ncloud, nlay)), ("kf", (n, nchan, nlay))]
    out, at = {}, 0
    for name, shape in shapes:
        size = int(np.prod(shape))
        out[name] = values[at:at + size].reshape(shape)
        at += size
    assert at == values.size
    return out


def _oracle_cases():
    state = _cloudy_state()
    prof = profiles_from_wrf_state(state)
    rng = np.random.default_rng(20261225)
    base = _clouds(state, prof)
    fraction = np.clip(rng.uniform(-0.2, 1.0, base.cloud_fraction.shape), 0.0, 1.0)
    radius = base.effective_radius_um * rng.uniform(0.5, 6.0, base.effective_radius_um.shape)
    return prof, {
        "overcast": base,
        "fractional": Clouds(types=base.types, water_content_kgm2=base.water_content_kgm2,
                             effective_radius_um=radius, cloud_fraction=fraction),
        "near_zero_fraction": _clouds(state, prof, radius=10.0, fraction=1e-9),
        "beyond_table": _clouds(state, prof, radius=150.0),
    }


@needs_allsky
@needs_oracle
@pytest.mark.parametrize("overlap", ["default", "maximum_random"])
@pytest.mark.parametrize("jacobian", [False, True])
def test_exact_mode_is_word_exact_with_the_crtm_oracle(operator, tmp_path, overlap, jacobian):
    prof, cases = _oracle_cases()
    geo = _geometry(prof.count)
    names = {"bt": "brightness_temperature", "bt_clear": "clear_brightness_temperature", "tcc": "total_cloud_cover",
             "kt": "k_temperature", "kq": "k_water_vapour", "ko": "k_ozone", "ks": "k_skin_temperature",
             "kw": "k_water_content", "kr": "k_effective_radius", "kf": "k_cloud_fraction"}
    for label, clouds in cases.items():
        ref = _oracle(prof, clouds, geo, overlap=overlap, jacobian=jacobian, tmp=tmp_path)
        sim = operator.simulate_allsky(SENSOR, prof, clouds, geo, WHEN, jacobian=jacobian, overlap=overlap,
                                       mode="exact")
        for key, value in ref.items():
            got = getattr(sim, names[key])
            assert got.shape == value.shape, (label, key)
            differ = int(np.count_nonzero(got.view(np.uint64) != value.view(np.uint64)))
            assert differ == 0, f"{label} {key}: {differ} of {value.size} words differ from the CRTM oracle"


def _device_backend():
    from woof import backend
    requested = backend.requested()
    if requested == "mlx":
        return requested
    if requested == "cuda":
        try:
            import cupy
            cupy.cuda.runtime.getDeviceCount()
            return requested
        except Exception:
            return None
    return None


@pytest.mark.gpu
def test_columns_gathered_on_the_gpu_give_the_host_words(request):
    backend = _device_backend()
    if backend is None:
        pytest.skip("needs a GPU backend (CUDA or Metal)")
    from woof.backend import array_module
    xp = array_module()
    n, nz = 64, 40
    rng = np.random.default_rng(7)
    host, _ = _wrf_state(3, nz)
    state = {k: (np.repeat(v, 22, axis=0)[:n] if np.ndim(v) else v) for k, v in host.items()}
    state["QCLOUD"] = rng.uniform(0.0, 3e-4, (n, nz)) * (rng.uniform(size=(n, nz)) > 0.6)
    state["QICE"] = rng.uniform(0.0, 1e-4, (n, nz)) * (rng.uniform(size=(n, nz)) > 0.7)
    state["CLDFRA"] = rng.uniform(0.0, 1.0, (n, nz))
    state["RE_CLOUD"] = rng.uniform(4e-6, 20e-6, (n, nz))
    device = {k: (xp.asarray(v) if np.ndim(v) else v) for k, v in state.items()}
    cells = rng.permutation(n)[:17]
    on_device = take_columns(device, cells)
    on_host = take_columns(state, cells)
    for name in state:
        np.testing.assert_array_equal(np.asarray(on_device[name]).reshape(-1).view(np.uint8),
                                      np.asarray(on_host[name]).reshape(-1).view(np.uint8), err_msg=name)
    prof_d = profiles_from_wrf_state(on_device)
    prof_h = profiles_from_wrf_state(on_host)
    clouds_d = clouds_from_wrf_state(on_device, prof_d)
    clouds_h = clouds_from_wrf_state(on_host, prof_h)
    for name in ("water_content_kgm2", "effective_radius_um", "cloud_fraction"):
        np.testing.assert_array_equal(getattr(clouds_d, name).view(np.uint64), getattr(clouds_h, name).view(np.uint64))
    if not _allsky_ready():
        pytest.skip("columns match; the CRTM half needs CRTM with CloudCoeff.bin")
    op = request.getfixturevalue("operator")
    geo = _geometry(len(cells))
    got = op.simulate_allsky(SENSOR, prof_d, clouds_d, geo, WHEN, jacobian=True)
    ref = op.simulate_allsky(SENSOR, prof_h, clouds_h, geo, WHEN, jacobian=True)
    for name in ("brightness_temperature", "k_temperature", "k_water_content", "k_effective_radius"):
        np.testing.assert_array_equal(getattr(got, name).view(np.uint64), getattr(ref, name).view(np.uint64))
