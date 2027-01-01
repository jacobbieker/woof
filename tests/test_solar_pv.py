"""woof.solarfarm.pv / system: E1 exactness against pvlib 0.13.1.

The fixtures (tests/data/solar_pv/pvlib-0.13.1-<system>-<machine>.npz) are
written by tools/solar_pv/pvlib_reference.py with pvlib 0.13.1 itself, one per
platform; this test does not need pvlib.  On a platform with a fixture
(darwin-arm64, linux-x86_64) every output must be the same float64 word
(max ULP 0; NaN equals NaN).

On x86-64 the words also depend on the CPU: where it has AVX512_SKX, NumPy
evaluates float64 sin/cos/arccos/exp/log with its SVML loops instead of
libm.  The linux-x86_64 fixture was written on a CPU without AVX-512; a
hosted runner with it gave up to 115,200 ULP in apparent_elevation and a
few ULP elsewhere (CI, 2026-12-30).  Such a CPU checks the linux-x86_64
fixture with the closeness check below instead.

Why per platform: the words of sin/cos/arccos/exp/... are the platform's
(libm or NumPy SIMD loops).  Measured, woof on linux-x86_64 against the
darwin-arm64 pvlib fixture: 5017 of 70388 values differ, by up to ~7e9 ULP
(1.3e-6 relative) in aoi near 0 deg (arccos near 1 amplifies a 1-ULP cosine
difference) and by sign crossings of values within 1e-15 of zero.  On a
platform without a fixture the test falls back to the darwin-arm64 fixture
with a closeness check (rtol 1e-5, atol 1e-5), which is not the E1 claim.
CPU only.
"""
from __future__ import annotations

import json
import platform
from pathlib import Path

import numpy as np
import pytest

from woof.solarfarm import pv
from woof.solarfarm.system import (DEFAULTS, PVSystem, read_sites, simulate,
                                   system_from_dict)

FIXTURE_DIR = Path(__file__).resolve().parent / "data" / "solar_pv"
PLATFORM_KEY = f"{platform.system()}-{platform.machine()}".lower()
FIXTURE = FIXTURE_DIR / f"pvlib-0.13.1-{PLATFORM_KEY}.npz"


def _numpy_svml_loops() -> bool:
    """True where NumPy dispatches its AVX512_SKX (SVML) float64 loops."""
    try:
        from numpy._core._multiarray_umath import __cpu_features__
    except ImportError:
        return False
    return bool(__cpu_features__.get("AVX512_SKX"))


EXACT = FIXTURE.exists() and not (PLATFORM_KEY == "linux-x86_64" and _numpy_svml_loops())
if not FIXTURE.exists():
    FIXTURE = FIXTURE_DIR / "pvlib-0.13.1-darwin-arm64.npz"


def _load():
    data = np.load(FIXTURE)
    meta = json.loads(str(data["manifest"]))
    return data, meta


DATA, META = _load()
CASES = META["cases"]


def _value(case, item):
    kind = item["kind"]
    if kind == "array":
        return DATA[item["key"]]
    if kind == "times":
        return DATA[item["key"]].astype("datetime64[ns]")
    if kind == "tuple":
        return tuple(item["value"])
    return item["value"]


def _ulps(a, b):
    """Max ULP distance between two float64 arrays (NaN == NaN, -0 == +0;
    inf when one side is NaN and the other is not)."""
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    na, nb = np.isnan(a), np.isnan(b)
    if (na != nb).any():
        return float("inf")
    keep = ~na
    if not keep.any():
        return 0

    def ordered(x):
        bits = x[keep].view(np.int64)
        mag = bits & np.int64(0x7FFFFFFFFFFFFFFF)
        return np.where(bits < 0, -mag, mag).tolist()

    return max(abs(p - q) for p, q in zip(ordered(a), ordered(b)))


def _compare(case, got, outputs):
    if isinstance(got, tuple):
        got = {str(i): v for i, v in enumerate(got)}
    if not isinstance(got, dict):
        got = {"out": got}
    worst = 0
    for key in outputs:
        ref = DATA[f"out/{case}/{key}"]
        mine = np.asarray(got[key])
        assert mine.shape == ref.shape or mine.size == ref.size, (
            case, key, mine.shape, ref.shape)
        if ref.dtype == bool:
            assert np.array_equal(mine.astype(bool).ravel(), ref.ravel()), (case, key)
            continue
        if not EXACT:
            np.testing.assert_allclose(mine.astype(np.float64).ravel(),
                                       ref.ravel(), rtol=1e-5, atol=1e-5,
                                       err_msg=f"{case}/{key}")
            continue
        u = _ulps(mine, ref)
        worst = max(worst, u)
        assert u == 0, f"{case}/{key}: max ULP {u}"
    return worst


FUNC_CASES = sorted(c for c, s in CASES.items() if s["func"] != "simulate")
SIM_CASES = sorted(c for c, s in CASES.items() if s["func"] == "simulate")


@pytest.mark.parametrize("case", FUNC_CASES)
def test_function_words_equal_pvlib(case):
    spec = CASES[case]
    args = [_value(case, it) for it in spec["args"]]
    kwargs = {k: _value(case, it) for k, it in spec["kwargs"].items()}
    got = getattr(pv, spec["func"])(*args, **kwargs)
    _compare(case, got, spec["outputs"])


@pytest.mark.parametrize("case", SIM_CASES)
def test_simulate_words_equal_pvlib_composition(case):
    spec = CASES[case]
    sysd = dict(spec["system"])
    if isinstance(sysd.get("max_angle"), list):
        sysd["max_angle"] = tuple(sysd["max_angle"])
    system = system_from_dict(sysd)
    a = {it["name"]: _value(case, it) for it in spec["args"]}
    kw = {k: _value(case, it) for k, it in spec["kwargs"].items()}
    out = simulate(system, a["times"], a["ghi"], a.get("dni"), a.get("dhi"),
                   a["temp_air"], a["wind_speed"], **kw)
    _compare(case, out, spec["outputs"])
    if EXACT:
        assert out["snow_state"] == spec["snow_state"]
    methods = out["methods"]
    assert ("erbs" in methods["decomposition"]) == ("dni" not in a)
    for key in ("solar_position", "transposition", "iam", "cell_temperature",
                "dc", "inverter", "losses", "bifacial", "snow", "albedo"):
        assert isinstance(methods[key], str) and methods[key]


def test_fixture_covers_every_transcribed_function():
    funcs = {s["func"] for s in CASES.values()}
    wanted = {
        "ephemeris", "extra_radiation", "relative_airmass", "clearsky_index",
        "erbs", "aoi_projection", "aoi", "beam_component",
        "get_ground_diffuse", "isotropic", "haydavies", "perez",
        "poa_components", "get_total_irradiance", "iam_physical",
        "iam_ashrae", "iam_martin_ruiz", "iam_martin_ruiz_diffuse",
        "sapm_module", "sapm_cell", "sapm_cell_from_module", "faiman",
        "pvsyst_cell", "pvwatts_dc", "pvwatts_losses", "inverter_pvwatts",
        "calcparams_desoto", "calcparams_cec", "singlediode", "singleaxis",
        "calc_surface_orientation", "calc_axis_tilt", "calc_cross_axis_tilt",
        "masking_angle", "masking_angle_passias", "sky_diffuse_passias",
        "projected_solar_zenith_angle", "shaded_fraction1d",
        "vf_ground_sky_2d", "vf_ground_sky_2d_integ", "vf_row_sky_2d",
        "vf_row_sky_2d_integ", "vf_row_ground_2d", "vf_row_ground_2d_integ",
        "infinite_sheds_irradiance_poa", "infinite_sheds_irradiance",
        "fully_covered_nrel", "coverage_nrel", "dc_loss_nrel",
        "loss_townsend", "simulate",
    }
    assert wanted <= funcs, sorted(wanted - funcs)
    assert META["pvlib"] == "0.13.1"
    if EXACT:
        assert META["platform"] == PLATFORM_KEY


def test_platform_fixtures_share_the_cases():
    keys = []
    for path in sorted(FIXTURE_DIR.glob("pvlib-0.13.1-*.npz")):
        with np.load(path) as d:
            keys.append(sorted(json.loads(str(d["manifest"]))["cases"]))
    assert len(keys) >= 2 and all(k == keys[0] for k in keys)


def test_temperature_and_cec_rows_match_the_fixture():
    sapm = pv.TEMPERATURE_MODEL_PARAMETERS["sapm"]
    for name, prm in sapm.items():
        spec = CASES[f"sapm_cell_{name}"]
        got = {it["name"]: it.get("value") for it in spec["args"]}
        assert (got["a"], got["b"], got["deltaT"]) == (
            prm["a"], prm["b"], prm["deltaT"])
    for name, row in pv.CEC_MODULES.items():
        spec = CASES[f"calcparams_cec_{name}"]
        got = {it["name"]: it.get("value") for it in spec["args"]}
        for k in ("alpha_sc", "a_ref", "I_L_ref", "I_o_ref", "R_sh_ref",
                  "R_s", "Adjust"):
            assert got[k] == row[k], (name, k)


# ----------------------------------------------------------- PVSystem ---
def test_defaults_follow_utility_practice():
    t = PVSystem("t", 35.0, -110.0, 1300.0)
    assert t.mount == "single_axis" and t.backtrack is True
    assert (t.gcr, t.max_angle, t.axis_tilt) == (0.35, 60.0, 0.0)
    assert t.ac_kw == 1300.0 / 1.3
    assert t.pitch_m == 2.0 / 0.35
    assert t.transposition == "perez" and t.iam == "physical"
    assert t.racking == "open_rack_glass_polymer" and t.dc_model == "pvwatts"
    assert t.system_losses_percent == pv.pvwatts_losses(shading=0)
    f = PVSystem("f", -12.0, 130.0, 100.0, mount="fixed")
    assert (f.tilt, f.azimuth) == (20.0, 0.0)
    f = PVSystem("f", 52.0, 0.0, 100.0, mount="fixed")
    assert (f.tilt, f.azimuth) == (30.0, 180.0)
    assert DEFAULTS["schema"] == "woof.solarfarm.pv_systems.v1"


@pytest.mark.parametrize("kw", [
    dict(lat=91.0), dict(dc_kw=0.0), dict(gcr=1.0), dict(max_angle=95.0),
    dict(max_angle=(10.0, 50.0)), dict(bifaciality=1.2), dict(albedo=-0.1),
    dict(transposition="klucher"), dict(iam="sapm"), dict(tilt=20.0),
    dict(gamma_pdc=0.01), dict(snow="townsend"), dict(snow_num_strings=0),
    dict(pitch_m=10.0, collector_width_m=2.0),
])
def test_pvsystem_refuses_bad_values(kw):
    base = dict(id="x", lat=10.0, lon=10.0, dc_kw=100.0)
    base.update(kw)
    with pytest.raises(ValueError):
        PVSystem(**base)


def test_read_sites(tmp_path):
    p = tmp_path / "sites.csv"
    p.write_text("name,lat,lon,dc_kw,mount,tilt,max_angle,min_angle,backtrack,"
                 "bifaciality\n"
                 "a,35.1,-110.2,1300,,,55,-45,no,0.7\n"
                 "b,-20,140,500,fixed,22,,,,\n")
    a, b = read_sites(p)
    assert a.id == "a" and a.max_angle == (-45.0, 55.0)
    assert a.backtrack is False and a.bifaciality == 0.7
    assert b.mount == "fixed" and b.tilt == 22.0 and b.azimuth == 0.0


@pytest.mark.parametrize("text, msg", [
    ("name,lat,lon,dc_kw,colour\na,1,2,3,red\n", "unknown column"),
    ("name,lat,lon\na,1,2\n", "missing required"),
    ("name,lat,lon,dc_kw\na,1,2,3\na,1,2,3\n", "duplicate name"),
    ("name,lat,lon,dc_kw\na,100,2,3\n", ":2:"),
    ("name,lat,lon,dc_kw\na,1,2,\n", "dc_kw is required"),
    ("name,lat,lon,dc_kw\n", "no sites"),
])
def test_read_sites_refuses(tmp_path, text, msg):
    p = tmp_path / "s.csv"
    p.write_text(text)
    with pytest.raises(ValueError, match=msg):
        read_sites(p)


def test_snow_state_chains_across_windows():
    t = np.arange(np.datetime64("2026-01-05T00:30", "ns"),
                  np.datetime64("2026-01-07T00:30", "ns"),
                  np.timedelta64(1, "h"))
    n = t.size
    s = PVSystem("s", 60.0, 10.0, 1000.0, mount="fixed", snow="nrel")
    sf = np.zeros(n)
    sf[2] = 5.0
    ghi = np.full(n, 300.0)
    one = simulate(s, t, ghi, None, None, -5.0, 2.0, snowfall=sf)
    assert one["snow_state"] is not None
    assert one["methods"]["decomposition"].startswith("erbs")
    two = simulate(s, t, ghi, None, None, -5.0, 2.0, snowfall=np.zeros(n),
                   snow_state=one["snow_state"])
    assert two["snow_coverage"][0] == one["snow_state"]


# -- zero-light domain guard ------------------------------------------------

_ZL_ZEN = np.array([89.0, 89.3, 89.6, 89.9, 89.99])
_GUARDED = ("poa_global", "poa_direct", "poa_sky_diffuse",
            "poa_ground_diffuse", "poa_back", "effective_irradiance", "dc_w",
            "ac_w", "clipping_w")


def _zl_run(system, ghi, dni, dhi, temp_air=20.0):
    n = _ZL_ZEN.size
    t = np.full(n, np.datetime64("2026-06-21T03:00", "ns"))
    sp = {"apparent_zenith": _ZL_ZEN, "zenith": _ZL_ZEN,
          "azimuth": np.full(n, 300.0)}
    return simulate(system, t, ghi, dni, dhi, temp_air, 2.0,
                    solar_position=sp)


def test_pvlib_perez_is_nan_at_zero_light_sun_up():
    """The transcription keeps pvlib 0.13.1's Perez: it divides by DHI, so
    GHI = DHI = 0 with the sun at 89-90 deg gives NaN POA (pvlib itself
    returns NaN there; Hay-Davies and isotropic give 0)."""
    n = _ZL_ZEN.size
    z = np.zeros(n)
    am = pv.relative_airmass(_ZL_ZEN)
    kw = dict(dni_extra=np.full(n, 1321.0), airmass=am, albedo=0.25)
    perez = pv.get_total_irradiance(0.0, 90.0, _ZL_ZEN, np.full(n, 300.0),
                                    z, z, z, model="perez", **kw)
    assert np.isnan(perez["poa_global"]).all()
    for model in ("haydavies", "isotropic"):
        r = pv.get_total_irradiance(0.0, 90.0, _ZL_ZEN, np.full(n, 300.0),
                                    z, z, z, model=model, **kw)
        assert (r["poa_global"] == 0).all()


@pytest.mark.parametrize("kw", [
    {}, {"mount": "fixed"}, {"bifaciality": 0.7}, {"dc_model": "cec"},
    {"transposition": "haydavies"}, {"transposition": "isotropic"},
    {"row_shading": True}, {"iam": "martin_ruiz"},
], ids=lambda kw: ",".join(f"{k}={v}" for k, v in kw.items()) or "default")
def test_zero_light_guard_gives_exact_zero_power(kw):
    """GHI = DHI = DNI = 0 at zenith 89-90 deg: POA, DC and AC are exactly
    0 (the zero-light domain guard), not NaN."""
    s = PVSystem("zl", 39.7, -104.3, 1000.0, **kw)
    z = np.zeros(_ZL_ZEN.size)
    out = _zl_run(s, z, z, z)
    for key in _GUARDED:
        assert (out[key] == 0).all(), (key, out[key])
    assert np.isfinite(out["cell_temperature"]).all()
    # Erbs path (dni/dhi from ghi = 0) is zero light too.
    out = _zl_run(s, z, None, None)
    for key in _GUARDED:
        assert (out[key] == 0).all(), (key, out[key])


def test_zero_light_guard_leaves_other_nans():
    s = PVSystem("zl", 39.7, -104.3, 1000.0)
    n = _ZL_ZEN.size
    z = np.zeros(n)
    nan = np.full(n, np.nan)
    # NaN GHI is not zero light.
    assert np.isnan(_zl_run(s, nan, z, z)["ac_w"]).all()
    # GHI 0 with a NaN DHI or DNI is not zero light.
    assert np.isnan(_zl_run(s, z, z, nan)["poa_global"]).all()
    assert np.isnan(_zl_run(s, z, nan, z)["poa_global"]).all()
    # Zero light with a NaN air temperature: the POA is 0 but the power,
    # which needs the cell temperature, stays NaN.
    out = _zl_run(s, z, z, z, temp_air=np.nan)
    assert (out["poa_global"] == 0).all()
    assert np.isnan(out["dc_w"]).all()
    # Lit samples are not zero light: GHI > 0 with DHI = 0 is the beam
    # alone, and the POA is positive.
    g = np.full(n, 5.0)
    assert (_zl_run(s, g, np.full(n, 300.0), z)["poa_global"] > 0).all()
