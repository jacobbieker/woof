"""Write the pvlib 0.13.1 reference fixture for woof.solarfarm.pv (E1).

Run with an interpreter that has pvlib 0.13.1 (NOT the woof pixi env; pvlib
is not a woof dependency):

    /path/to/pvlib-venv/bin/python tools/solar_pv/pvlib_reference.py \
        [--out tests/data/solar_pv/pvlib-0.13.1-<system>-<machine>.npz]

Run it once per platform (the default name carries the platform, e.g.
darwin-arm64, linux-x86_64): the fixture's words come from that platform's
libm/NumPy loops.

It evaluates every transcribed pvlib function over a deterministic input
grid (sun below the horizon, aoi > 90, zero/negative irradiance, NaN,
extreme gcr and tilts, cross-axis slopes, ...) and composes the pvlib
functions in woof.solarfarm.system.simulate's order for a set of synthetic
systems (no real site).  tests/test_solar_pv.py replays the woof calls
recorded in the manifest and requires the same float64 words.

The fixture is an .npz: ``in/<sha256 prefix>`` input arrays (shared between
cases) and ``out/<case>/<key>`` arrays plus a JSON ``manifest`` (woof function, argument spec, scalar arguments,
platform and library versions).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pvlib
import scipy
from pvlib import (atmosphere, iam, inverter, irradiance, pvsystem, shading,
                   snow, solarposition, temperature, tracking)
from pvlib.bifacial import infinite_sheds
from pvlib.bifacial import utils as bfu

ROOT = Path(__file__).resolve().parents[2]
#: One fixture per platform: the transcendental ufuncs' last bit is the
#: platform's (libm / NumPy SIMD loops), so words are exact per platform.
PLATFORM_KEY = f"{platform.system()}-{platform.machine()}".lower()
DEFAULT_OUT = (ROOT / "tests" / "data" / "solar_pv"
               / f"pvlib-0.13.1-{PLATFORM_KEY}.npz")

ARRAYS: dict[str, np.ndarray] = {}
MANIFEST: dict[str, dict] = {}


def _arr(x):
    if isinstance(x, (pd.Series, pd.Index)):
        x = x.to_numpy()
    a = np.asarray(x)
    if a.dtype == object:
        a = a.astype(np.float64)
    return a


def record(case, func, args, outputs, *, kwargs=None):
    """``args``/``kwargs``: name -> value.  Arrays (and datetime64 arrays)
    go to the npz, Python scalars/tuples/None to the manifest."""
    spec = {"func": func, "args": [], "kwargs": {}, "outputs": []}
    for target, items in (("args", list(args.items())),
                          ("kwargs", list((kwargs or {}).items()))):
        for name, value in items:
            if isinstance(value, np.ndarray):
                if np.issubdtype(value.dtype, np.datetime64):
                    stored = value.astype("datetime64[ns]").astype(np.int64)
                    kind = "times"
                else:
                    stored = value
                    kind = "array"
                # inputs are stored once per content (cases share grids)
                digest = hashlib.sha256(
                    stored.dtype.str.encode() + stored.tobytes()).hexdigest()
                key = f"in/{digest[:16]}"
                ARRAYS[key] = stored
                item = {"name": name, "kind": kind, "key": key}
            elif isinstance(value, tuple):
                item = {"name": name, "kind": "tuple", "value": list(value)}
            else:
                item = {"name": name, "kind": "scalar", "value": value}
            if target == "args":
                spec["args"].append(item)
            else:
                spec["kwargs"][name] = item
    if isinstance(outputs, pd.DataFrame):
        outputs = {c: outputs[c] for c in outputs.columns}
    if isinstance(outputs, tuple):
        outputs = {str(i): v for i, v in enumerate(outputs)}
    if not isinstance(outputs, dict):
        outputs = {"out": outputs}
    for key, value in outputs.items():
        ARRAYS[f"out/{case}/{key}"] = _arr(value)
        spec["outputs"].append(key)
    MANIFEST[case] = spec


RNG = np.random.default_rng(20261129)


def grid(*axes):
    mesh = np.meshgrid(*axes, indexing="ij")
    return [m.ravel().astype(np.float64) for m in mesh]


def dti(t):
    return pd.DatetimeIndex(t.astype("datetime64[ns]"))


# ------------------------------------------------------------------ cases ---
def solar_position_cases():
    base = np.datetime64("2019-12-31T00:00:00", "ns")
    span = np.int64(7 * 366 * 86400 * 10**9)
    offs = np.sort(RNG.integers(0, span, 200))
    times = base + offs.astype("timedelta64[ns]")
    edge = np.array(["2020-02-29T12:00:00", "2020-12-31T23:59:59.999999",
                     "2024-01-01T00:00:00", "2026-06-21T11:58:30.25",
                     "2023-03-20T21:24:00"], dtype="datetime64[ns]")
    times = np.concatenate([times, edge])
    n = times.size
    pressure = RNG.uniform(50000.0, 105000.0, n)
    temp = RNG.uniform(-40.0, 45.0, n)
    for i, (lat, lon) in enumerate([(51.5, -0.1), (-33.9, 151.2), (0.0, 0.0),
                                    (89.9, 179.99), (-89.5, -179.9),
                                    (35.0, -106.6), (69.6, 18.9)]):
        out = solarposition.ephemeris(dti(times), lat, lon,
                                      pressure=pressure, temperature=temp)
        record(f"ephemeris_{i}", "ephemeris",
               {"times": times, "latitude": lat, "longitude": lon},
               {c: out[c] for c in out.columns},
               kwargs={"pressure": pressure, "temperature": temp})
    out = solarposition.ephemeris(dti(times[:50]), 40.0, -105.0)
    record("ephemeris_defaults", "ephemeris",
           {"times": times[:50], "latitude": 40.0, "longitude": -105.0},
           {c: out[c] for c in out.columns})
    out = irradiance.get_extra_radiation(dti(times))
    record("extra_radiation_times", "extra_radiation", {"datetime_or_doy": times},
           out)
    doy = np.concatenate([np.arange(1, 367, dtype=np.float64),
                          RNG.uniform(1, 366, 50), [0.0, 400.0, np.nan]])
    record("extra_radiation_doy", "extra_radiation", {"datetime_or_doy": doy},
           irradiance.get_extra_radiation(doy))
    record("extra_radiation_scalar", "extra_radiation",
           {"datetime_or_doy": 172}, irradiance.get_extra_radiation(172))
    zen = np.concatenate([np.linspace(-10, 100, 441), [89.999, 90.0, 90.001,
                                                        np.nan, 0.0]])
    record("relative_airmass", "relative_airmass", {"zenith": zen},
           atmosphere.get_relative_airmass(zen))
    ghi, clear = grid(np.array([-5, 0, 0.5, 10, 300, 999, 1400, np.nan, np.inf]),
                      np.array([-1, 0, 1e-9, 50, 800, 1100, np.nan, np.inf]))
    record("clearsky_index", "clearsky_index", {"ghi": ghi, "ghi_clear": clear},
           irradiance.clearsky_index(ghi, clear))
    record("clearsky_index_max", "clearsky_index",
           {"ghi": ghi, "ghi_clear": clear, "max_clearsky_index": 1.5},
           irradiance.clearsky_index(ghi, clear, 1.5))
    # erbs: ghi x zenith over one set of datetimes
    t = times[:120]
    g = np.concatenate([[-10.0, 0.0, np.nan], RNG.uniform(0, 1300, 117)])
    z = np.concatenate([[30.0, 86.9, 87.0], RNG.uniform(-5, 100, 117)])
    out = irradiance.erbs(g, z, dti(t))
    record("erbs", "erbs", {"ghi": g, "zenith": z, "datetime_or_doy": t}, out)
    d = RNG.uniform(1, 366, 117)
    out = irradiance.erbs(g, z, np.concatenate([[1.0, 180.0, 365.0], d]))
    record("erbs_doy", "erbs", {"ghi": g, "zenith": z,
                                "datetime_or_doy": np.concatenate(
                                    [[1.0, 180.0, 365.0], d])}, out)


def sky_inputs(n):
    tilt = np.concatenate([[0.0, 90.0, 180.0, 45.0, 30.0, np.nan],
                           RNG.uniform(0, 180, n - 6)])
    az = np.concatenate([[180.0, 0.0, 90.0, 270.0, 359.9, 180.0],
                         RNG.uniform(0, 360, n - 6)])
    zen = np.concatenate([[0.0, 89.9, 90.0, 95.0, 120.0, 30.0],
                          RNG.uniform(-2, 110, n - 6)])
    sazi = RNG.uniform(0, 360, n)
    dni = np.concatenate([[0.0, 900.0, -5.0, np.nan, 1000.0, 700.0],
                          RNG.uniform(0, 1050, n - 6)])
    dhi = np.concatenate([[0.0, 0.0, 100.0, 50.0, -3.0, np.nan],
                          RNG.uniform(0, 500, n - 6)])
    ghi = dhi + dni * np.cos(np.radians(np.clip(zen, 0, 90)))
    dni_extra = RNG.uniform(1320, 1415, n)
    return tilt, az, zen, sazi, dni, dhi, ghi, dni_extra


def transposition_cases():
    n = 400
    tilt, az, zen, sazi, dni, dhi, ghi, dni_extra = sky_inputs(n)
    am = atmosphere.get_relative_airmass(zen)
    alb = np.concatenate([[0.0, 1.0, np.nan], RNG.uniform(0.05, 0.9, n - 3)])
    a4 = {"surface_tilt": tilt, "surface_azimuth": az, "solar_zenith": zen,
          "solar_azimuth": sazi}
    record("aoi_projection", "aoi_projection", a4, irradiance.aoi_projection(
        tilt, az, zen, sazi))
    record("aoi", "aoi", a4, irradiance.aoi(tilt, az, zen, sazi))
    record("aoi_scalar_surface", "aoi",
           {"surface_tilt": 25.0, "surface_azimuth": 180.0,
            "solar_zenith": zen, "solar_azimuth": sazi},
           irradiance.aoi(25.0, 180.0, zen, sazi))
    record("beam_component", "beam_component", {**a4, "dni": dni},
           irradiance.beam_component(tilt, az, zen, sazi, dni))
    record("get_ground_diffuse", "get_ground_diffuse",
           {"surface_tilt": tilt, "ghi": ghi, "albedo": alb},
           irradiance.get_ground_diffuse(tilt, ghi, alb))
    record("get_ground_diffuse_default", "get_ground_diffuse",
           {"surface_tilt": tilt, "ghi": ghi},
           irradiance.get_ground_diffuse(tilt, ghi))
    record("isotropic", "isotropic", {"surface_tilt": tilt, "dhi": dhi},
           irradiance.isotropic(tilt, dhi))
    hd = {"surface_tilt": tilt, "surface_azimuth": az, "dhi": dhi, "dni": dni,
          "dni_extra": dni_extra, "solar_zenith": zen, "solar_azimuth": sazi}
    record("haydavies", "haydavies", hd,
           irradiance.haydavies(tilt, az, dhi, dni, dni_extra, zen, sazi))
    record("haydavies_components", "haydavies", hd,
           irradiance.haydavies(tilt, az, dhi, dni, dni_extra, zen, sazi,
                                return_components=True),
           kwargs={"return_components": True})
    pz = {**hd, "airmass": am}
    record("perez", "perez", pz, irradiance.perez(
        tilt, az, dhi, dni, dni_extra, zen, sazi, am))
    record("perez_components", "perez", pz, irradiance.perez(
        tilt, az, dhi, dni, dni_extra, zen, sazi, am, return_components=True),
        kwargs={"return_components": True})
    aoi_ = irradiance.aoi(tilt, az, zen, sazi)
    sky = irradiance.isotropic(tilt, dhi)
    gnd = irradiance.get_ground_diffuse(tilt, ghi, alb)
    record("poa_components", "poa_components",
           {"aoi": aoi_, "dni": dni, "poa_sky_diffuse": sky,
            "poa_ground_diffuse": gnd},
           irradiance.poa_components(aoi_, dni, sky, gnd))
    for model in ("isotropic", "haydavies", "perez"):
        out = irradiance.get_total_irradiance(
            tilt, az, zen, sazi, dni, ghi, dhi, dni_extra=dni_extra,
            albedo=alb, model=model)
        record(f"get_total_irradiance_{model}", "get_total_irradiance",
               {**a4, "dni": dni, "ghi": ghi, "dhi": dhi},
               out, kwargs={"dni_extra": dni_extra, "albedo": alb,
                            "model": model})
    out = irradiance.get_total_irradiance(
        tilt, az, zen, sazi, dni, ghi, dhi, dni_extra=dni_extra, airmass=am,
        model="perez")
    record("get_total_irradiance_perez_am", "get_total_irradiance",
           {**a4, "dni": dni, "ghi": ghi, "dhi": dhi}, out,
           kwargs={"dni_extra": dni_extra, "airmass": am, "model": "perez"})


def iam_cases():
    a = np.concatenate([np.linspace(-100, 100, 401), [89.999, 90.0, 90.0001,
                                                       np.nan, 180.0, -90.0]])
    record("iam_physical", "iam_physical", {"aoi": a}, iam.physical(a))
    record("iam_physical_ar", "iam_physical", {"aoi": a},
           iam.physical(a, n=1.5, K=4.5, L=0.003, n_ar=1.29),
           kwargs={"n": 1.5, "K": 4.5, "L": 0.003, "n_ar": 1.29})
    record("iam_physical_n1", "iam_physical", {"aoi": a},
           iam.physical(a, n=1.0), kwargs={"n": 1.0})
    record("iam_ashrae", "iam_ashrae", {"aoi": a}, iam.ashrae(a))
    record("iam_ashrae_b", "iam_ashrae", {"aoi": a}, iam.ashrae(a, b=0.1),
           kwargs={"b": 0.1})
    record("iam_martin_ruiz", "iam_martin_ruiz", {"aoi": a}, iam.martin_ruiz(a))
    record("iam_martin_ruiz_ar", "iam_martin_ruiz", {"aoi": a},
           iam.martin_ruiz(a, a_r=0.3), kwargs={"a_r": 0.3})
    t = np.concatenate([np.linspace(0, 180, 181), [1e-7, 179.9999999, np.nan]])
    record("iam_martin_ruiz_diffuse", "iam_martin_ruiz_diffuse",
           {"surface_tilt": t}, iam.martin_ruiz_diffuse(t))
    record("iam_martin_ruiz_diffuse_c2", "iam_martin_ruiz_diffuse",
           {"surface_tilt": t}, iam.martin_ruiz_diffuse(t, a_r=0.2, c2=-0.05),
           kwargs={"a_r": 0.2, "c2": -0.05})


def temperature_cases():
    poa, ta, ws = grid(np.array([-5.0, 0.0, 150.0, 800.0, 1250.0, np.nan]),
                       np.array([-35.0, 0.0, 25.0, 48.0]),
                       np.array([0.0, 1.0, 4.5, 20.0, np.nan]))
    for name, p in temperature.TEMPERATURE_MODEL_PARAMETERS["sapm"].items():
        record(f"sapm_cell_{name}", "sapm_cell",
               {"poa_global": poa, "temp_air": ta, "wind_speed": ws,
                "a": p["a"], "b": p["b"], "deltaT": p["deltaT"]},
               temperature.sapm_cell(poa, ta, ws, p["a"], p["b"], p["deltaT"]))
    p = temperature.TEMPERATURE_MODEL_PARAMETERS["sapm"]["open_rack_glass_glass"]
    mod = temperature.sapm_module(poa, ta, ws, p["a"], p["b"])
    record("sapm_module", "sapm_module",
           {"poa_global": poa, "temp_air": ta, "wind_speed": ws,
            "a": p["a"], "b": p["b"]}, mod)
    record("sapm_cell_from_module", "sapm_cell_from_module",
           {"module_temperature": mod, "poa_global": poa, "deltaT": 3},
           temperature.sapm_cell_from_module(mod, poa, 3))
    record("faiman", "faiman", {"poa_global": poa, "temp_air": ta,
                                "wind_speed": ws},
           temperature.faiman(poa, ta, ws))
    record("faiman_u", "faiman", {"poa_global": poa, "temp_air": ta,
                                  "wind_speed": ws, "u0": 20.0, "u1": 5.0},
           temperature.faiman(poa, ta, ws, 20.0, 5.0))
    record("pvsyst_cell", "pvsyst_cell", {"poa_global": poa, "temp_air": ta,
                                          "wind_speed": ws},
           temperature.pvsyst_cell(poa, ta, ws))
    record("pvsyst_cell_uv", "pvsyst_cell",
           {"poa_global": poa, "temp_air": ta, "wind_speed": ws, "u_c": 25.0,
            "u_v": 1.2, "module_efficiency": 0.2, "alpha_absorption": 0.85},
           temperature.pvsyst_cell(poa, ta, ws, 25.0, 1.2, 0.2, 0.85))


def dc_ac_cases():
    eff, tc = grid(np.array([-10.0, 0.0, 1.0, 200.0, 1000.0, 1400.0, np.nan]),
                   np.array([-30.0, 25.0, 70.0, np.nan]))
    record("pvwatts_dc", "pvwatts_dc", {"effective_irradiance": eff,
                                        "temp_cell": tc, "pdc0": 5.0e6,
                                        "gamma_pdc": -0.0037},
           pvsystem.pvwatts_dc(eff, tc, 5.0e6, -0.0037))
    record("pvwatts_dc_tref", "pvwatts_dc", {"effective_irradiance": eff,
                                             "temp_cell": tc, "pdc0": 330.0,
                                             "gamma_pdc": -0.005,
                                             "temp_ref": 20.0},
           pvsystem.pvwatts_dc(eff, tc, 330.0, -0.005, 20.0))
    record("pvwatts_losses", "pvwatts_losses", {}, pvsystem.pvwatts_losses())
    record("pvwatts_losses_noshade", "pvwatts_losses", {},
           pvsystem.pvwatts_losses(shading=0), kwargs={"shading": 0})
    kw = {"soiling": 5.5, "shading": 0, "snow": 2.25, "mismatch": 1,
          "wiring": 1.5, "connections": 0.25, "lid": 0.0,
          "nameplate_rating": 0.5, "age": 3.3, "availability": 0}
    record("pvwatts_losses_custom", "pvwatts_losses", {},
           pvsystem.pvwatts_losses(**kw), kwargs=kw)
    pdc = np.concatenate([[-100.0, 0.0, 1e-9, np.nan, 5.0e6, 6.0e6, 1.0e7],
                          RNG.uniform(0, 8.0e6, 200)])
    record("inverter_pvwatts", "inverter_pvwatts",
           {"pdc": pdc, "pdc0": 5.0e6 / 0.96},
           inverter.pvwatts(pdc, 5.0e6 / 0.96))
    record("inverter_pvwatts_eta", "inverter_pvwatts",
           {"pdc": pdc, "pdc0": 4.0e6, "eta_inv_nom": 0.985,
            "eta_inv_ref": 0.98}, inverter.pvwatts(pdc, 4.0e6, 0.985, 0.98))
    m = pvsystem.retrieve_sam("CECMod")
    eff, tc = grid(np.array([0.0, 0.5, 20.0, 150.0, 600.0, 1000.0, 1350.0]),
                   np.array([-20.0, 10.0, 25.0, 45.0, 75.0]))
    names = ["Canadian_Solar_Inc__CS6K_275M", "Canadian_Solar_Inc__CS6U_330M"]
    rows = {}
    for name in names:
        r = m[name]
        prm = {k: float(r[k]) for k in ("alpha_sc", "a_ref", "I_L_ref",
                                        "I_o_ref", "R_sh_ref", "R_s",
                                        "Adjust")}
        rows[name] = {**prm, "I_mp_ref": float(r["I_mp_ref"]),
                      "V_mp_ref": float(r["V_mp_ref"]),
                      "gamma_r": float(r["gamma_r"])}
        cp = pvsystem.calcparams_cec(eff, tc, **prm)
        record(f"calcparams_cec_{name}", "calcparams_cec",
               {"effective_irradiance": eff, "temp_cell": tc, **prm}, cp)
        sd = pvsystem.singlediode(*cp, method="lambertw")
        record(f"singlediode_{name}", "singlediode",
               {"photocurrent": cp[0], "saturation_current": cp[1],
                "resistance_series": float(cp[2]) if np.ndim(cp[2]) == 0
                else np.asarray(cp[2]),
                "resistance_shunt": cp[3], "nNsVth": cp[4]}, sd)
    cp = pvsystem.calcparams_desoto(eff, tc, 0.004, 1.6, 9.3, 2e-10, 800.0,
                                    0.3)
    record("calcparams_desoto", "calcparams_desoto",
           {"effective_irradiance": eff, "temp_cell": tc, "alpha_sc": 0.004,
            "a_ref": 1.6, "I_L_ref": 9.3, "I_o_ref": 2e-10, "R_sh_ref": 800.0,
            "R_s": 0.3}, cp)
    cp1 = pvsystem.calcparams_cec(800.0, 45.0, **{
        k: float(m[names[0]][k]) for k in ("alpha_sc", "a_ref", "I_L_ref",
                                           "I_o_ref", "R_sh_ref", "R_s",
                                           "Adjust")})
    sd1 = pvsystem.singlediode(*cp1)
    record("singlediode_scalar", "singlediode",
           dict(zip(("photocurrent", "saturation_current",
                     "resistance_series", "resistance_shunt", "nNsVth"),
                    [float(v) for v in cp1])), sd1)
    return rows


def tracking_cases():
    n = 300
    app_zen = np.concatenate([[0.0, 45.0, 89.9, 90.0, 90.5, 120.0],
                              RNG.uniform(0, 100, n - 6)])
    sazi = np.concatenate([[180.0, 90.0, 270.0, 0.0, 120.0, 240.0],
                           RNG.uniform(0, 360, n - 6)])
    configs = [
        dict(),
        dict(axis_tilt=0, axis_azimuth=180, max_angle=60, backtrack=True,
             gcr=0.35, cross_axis_tilt=0),
        dict(axis_tilt=0, axis_azimuth=180, max_angle=60, backtrack=False,
             gcr=0.35),
        dict(axis_tilt=10, axis_azimuth=170, max_angle=(-45, 55),
             backtrack=True, gcr=0.5, cross_axis_tilt=-8.0),
        dict(axis_tilt=-5, axis_azimuth=0, max_angle=90, backtrack=True,
             gcr=0.95, cross_axis_tilt=12.0),
        dict(axis_tilt=0, axis_azimuth=90, max_angle=50, backtrack=True,
             gcr=0.05),
    ]
    for i, cfg in enumerate(configs):
        out = tracking.singleaxis(app_zen, sazi, **cfg)
        record(f"singleaxis_{i}", "singleaxis",
               {"apparent_zenith": app_zen, "solar_azimuth": sazi}, out,
               kwargs=dict(cfg))
    theta = np.concatenate([np.linspace(-180, 180, 181), [0.0, 90.0, -90.0,
                                                          np.nan]])
    for i, (at, aa) in enumerate([(0, 0), (20, 180), (-10, 95.5)]):
        record(f"calc_surface_orientation_{i}", "calc_surface_orientation",
               {"tracker_theta": theta, "axis_tilt": at, "axis_azimuth": aa},
               tracking.calc_surface_orientation(theta, at, aa))
    sa, st, aa = grid(np.array([0.0, 90.0, 180.0, 225.0]),
                      np.array([0.0, 5.0, 15.0, 30.0]),
                      np.array([0.0, 180.0, 170.0]))
    record("calc_axis_tilt", "calc_axis_tilt",
           {"slope_azimuth": sa, "slope_tilt": st, "axis_azimuth": aa},
           tracking.calc_axis_tilt(sa, st, aa))
    for i, (sa_, st_, aa_) in enumerate([(180.0, 10.0, 180.0),
                                         (90.0, 7.5, 180.0),
                                         (225.0, 15.0, 170.0),
                                         (0.0, 0.0, 180.0),
                                         (135.0, 25.0, 0.0)]):
        at_ = float(tracking.calc_axis_tilt(sa_, st_, aa_))
        record(f"calc_cross_axis_tilt_{i}", "calc_cross_axis_tilt",
               {"slope_azimuth": sa_, "slope_tilt": st_, "axis_azimuth": aa_,
                "axis_tilt": at_},
               tracking.calc_cross_axis_tilt(sa_, st_, aa_, at_))


def shading_cases():
    tilt, gcr = grid(np.array([0.0, 1e-3, 10.0, 25.0, 45.0, 60.0, 89.0, 90.0,
                               120.0, np.nan]),
                     np.array([0.01, 0.2, 0.35, 0.5, 0.99]))
    for h in (0.0, 0.5):
        record(f"masking_angle_{h}", "masking_angle",
               {"surface_tilt": tilt, "gcr": gcr, "slant_height": h},
               shading.masking_angle(tilt, gcr, h))
    for g in (0.01, 0.35, 0.99):
        out = shading.masking_angle_passias(tilt[::5], g)
        record(f"masking_angle_passias_{g}", "masking_angle_passias",
               {"surface_tilt": tilt[::5], "gcr": g}, out)
        record(f"sky_diffuse_passias_{g}", "sky_diffuse_passias",
               {"masking_angle": _arr(out)}, shading.sky_diffuse_passias(out))
    n = 300
    zen = np.concatenate([[0.0, 89.9, 90.0, 100.0], RNG.uniform(0, 100, n - 4)])
    azi = RNG.uniform(0, 360, n)
    for i, (at, aa) in enumerate([(0.0, 180.0), (12.0, 165.0), (-30.0, 0.0)]):
        record(f"projected_solar_zenith_angle_{i}",
               "projected_solar_zenith_angle",
               {"solar_zenith": zen, "solar_azimuth": azi, "axis_tilt": at,
                "axis_azimuth": aa},
               shading.projected_solar_zenith_angle(zen, azi, at, aa))
    rot = RNG.uniform(-60, 60, n)
    cases = [
        dict(axis_azimuth=180.0, shaded_row_rotation=rot, collector_width=2.0,
             pitch=2.0 / 0.35),
        dict(axis_azimuth=90.0, shaded_row_rotation=25.0, collector_width=4.0,
             pitch=10.0, axis_tilt=5.0, surface_to_axis_offset=0.1,
             cross_axis_slope=-6.0),
        dict(axis_azimuth=180.0, shaded_row_rotation=rot, collector_width=1.0,
             pitch=1.05, cross_axis_slope=10.0, shading_row_rotation=rot + 3),
    ]
    for i, c in enumerate(cases):
        kw = {k: v for k, v in c.items()
              if k not in ("axis_azimuth", "shaded_row_rotation")}
        out = shading.shaded_fraction1d(zen, azi, c["axis_azimuth"],
                                        c["shaded_row_rotation"], **kw)
        record(f"shaded_fraction1d_{i}", "shaded_fraction1d",
               {"solar_zenith": zen, "solar_azimuth": azi,
                "axis_azimuth": c["axis_azimuth"],
                "shaded_row_rotation": c["shaded_row_rotation"]},
               out, kwargs=kw)


def bifacial_cases():
    rot = np.array([-60.0, -20.0, 0.0, 15.0, 45.0, 90.0])
    x = np.linspace(0, 1, 11)
    record("vf_ground_sky_2d", "vf_ground_sky_2d",
           {"rotation": rot, "gcr": 0.4, "x": x, "pitch": 5.0,
            "height": 1.5, "max_rows": 10},
           bfu.vf_ground_sky_2d(rot, 0.4, x, 5.0, 1.5, 10))
    record("vf_ground_sky_2d_integ", "vf_ground_sky_2d_integ",
           {"surface_tilt": rot, "gcr": 0.4, "height": 1.5, "pitch": 5.0},
           bfu.vf_ground_sky_2d_integ(rot, 0.4, 1.5, 5.0))
    record("vf_ground_sky_2d_integ_vec", "vf_ground_sky_2d_integ",
           {"surface_tilt": rot, "gcr": 0.7, "height": 3.0, "pitch": 2.0,
            "max_rows": 30, "npoints": 51, "vectorize": True},
           bfu.vf_ground_sky_2d_integ(rot, 0.7, 3.0, 2.0, 30, 51, True))
    tilt = np.array([0.0, 10.0, 30.0, 60.0, 90.0, 150.0, 179.0])
    for f in ("vf_row_sky_2d", "vf_row_ground_2d"):
        record(f, f, {"surface_tilt": tilt, "gcr": 0.4, "x": 0.3},
               getattr(bfu, f)(tilt, 0.4, 0.3))
    for f in ("vf_row_sky_2d_integ", "vf_row_ground_2d_integ"):
        record(f, f, {"surface_tilt": tilt, "gcr": 0.4, "x0": 0.0, "x1": 1.0},
               getattr(bfu, f)(tilt, 0.4, 0.0, 1.0))
        record(f + "_short", f, {"surface_tilt": tilt, "gcr": 0.6,
                                 "x0": 0.5, "x1": 0.5000001},
               getattr(bfu, f)(tilt, 0.6, 0.5, 0.5000001))
    n = 120
    tilt_, az, zen, sazi, dni, dhi, ghi, dni_extra = sky_inputs(n)
    tilt_ = np.where(np.isnan(tilt_), 20.0, np.clip(tilt_, 0, 90))
    dni = np.where(np.isfinite(dni), np.abs(dni), 0.0)
    dhi = np.where(np.isfinite(dhi), np.abs(dhi), 0.0)
    ghi = dhi + dni * np.cos(np.radians(np.clip(zen, 0, 90)))
    for i, (model, gcr, height, pitch, alb) in enumerate([
            ("isotropic", 0.35, 1.5, 2.0 / 0.35, 0.25),
            ("haydavies", 0.5, 2.5, 4.0, 0.6),
            ("haydavies", 0.1, 0.5, 20.0, 0.2)]):
        kw = {"model": model, "dni_extra": dni_extra}
        if i == 2:
            kw.update(iam_front=0.95, iam_back=0.9, bifaciality=0.7,
                      shade_factor=-0.05, transmission_factor=0.01)
        out = infinite_sheds.get_irradiance(
            tilt_, az, zen, sazi, gcr, height, pitch, ghi, dhi, dni, alb, **kw)
        record(f"infinite_sheds_{i}", "infinite_sheds_irradiance",
               {"surface_tilt": tilt_, "surface_azimuth": az,
                "solar_zenith": zen, "solar_azimuth": sazi, "gcr": gcr,
                "height": height, "pitch": pitch, "ghi": ghi, "dhi": dhi,
                "dni": dni, "albedo": alb}, out, kwargs=kw)
    out = infinite_sheds.get_irradiance_poa(
        tilt_, az, zen, sazi, 0.4, 1.5, 5.0, ghi, dhi, dni, 0.3,
        model="haydavies", dni_extra=dni_extra, iam=0.97)
    record("infinite_sheds_poa", "infinite_sheds_irradiance_poa",
           {"surface_tilt": tilt_, "surface_azimuth": az, "solar_zenith": zen,
            "solar_azimuth": sazi, "gcr": 0.4, "height": 1.5, "pitch": 5.0,
            "ghi": ghi, "dhi": dhi, "dni": dni, "albedo": 0.3}, out,
           kwargs={"model": "haydavies", "dni_extra": dni_extra, "iam": 0.97})


def snow_cases():
    t_reg = np.arange(np.datetime64("2025-01-10T00:00", "ns"),
                      np.datetime64("2025-01-14T00:00", "ns"),
                      np.timedelta64(1, "h"))
    n = t_reg.size
    snowfall = np.where(RNG.uniform(0, 1, n) < 0.2, RNG.uniform(0, 4, n), 0.0)
    snowfall[0] = 2.0
    poa = np.clip(600 * np.sin(np.linspace(0, 8 * np.pi, n)), 0, None)
    ta = RNG.uniform(-15, 8, n)
    depth = np.clip(np.cumsum(snowfall) - np.arange(n) * 0.1, 0, None)
    idx = dti(t_reg)
    s = lambda v: pd.Series(v, index=idx)  # noqa: E731
    out = snow.fully_covered_nrel(s(snowfall))
    record("fully_covered_nrel", "fully_covered_nrel",
           {"snowfall": snowfall, "times": t_reg}, out)
    out = snow.fully_covered_nrel(s(snowfall), s(depth))
    record("fully_covered_nrel_depth", "fully_covered_nrel",
           {"snowfall": snowfall, "times": t_reg, "snow_depth": depth}, out)
    tilt_arr = RNG.uniform(0, 60, n)
    for i, (tilt, init, use_depth) in enumerate([(30.0, 0, False),
                                                 (10.0, 0.7, False),
                                                 (tilt_arr, 0.3, True),
                                                 (60.0, 1.0, True)]):
        out = snow.coverage_nrel(s(snowfall), s(poa), s(ta), tilt,
                                 snow_depth=s(depth) if use_depth else None,
                                 initial_coverage=init)
        kwargs = {"initial_coverage": init}
        if use_depth:
            kwargs["snow_depth"] = depth
        record(f"coverage_nrel_{i}", "coverage_nrel",
               {"snowfall": snowfall, "poa_irradiance": poa, "temp_air": ta,
                "surface_tilt": tilt, "times": t_reg}, out, kwargs=kwargs)
        record(f"dc_loss_nrel_{i}", "dc_loss_nrel",
               {"snow_coverage": _arr(out), "num_strings": 3},
               snow.dc_loss_nrel(_arr(out), 3))
    # irregular times: first-step rate 0, deltas from the index
    offs = np.cumsum(RNG.integers(600, 7200, 40)) * 10**9
    t_irr = np.datetime64("2025-02-01T00:00", "ns") + offs.astype(
        "timedelta64[ns]")
    sf = np.where(RNG.uniform(0, 1, 40) < 0.3, RNG.uniform(0, 5, 40), 0.0)
    p = RNG.uniform(0, 900, 40)
    ta2 = RNG.uniform(-10, 5, 40)
    i2 = dti(t_irr)
    out = snow.coverage_nrel(pd.Series(sf, index=i2), pd.Series(p, index=i2),
                             pd.Series(ta2, index=i2), 25.0,
                             initial_coverage=0.5)
    record("coverage_nrel_irregular", "coverage_nrel",
           {"snowfall": sf, "poa_irradiance": p, "temp_air": ta2,
            "surface_tilt": 25.0, "times": t_irr}, out,
           kwargs={"initial_coverage": 0.5})
    months = 12
    st_ = np.array([30.0, 25.0, 10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 5.0, 15.0,
                    40.0])
    ev = np.array([4, 3, 1, 0, 0, 0, 0, 0, 0, 1, 2, 5])
    rh = RNG.uniform(50, 95, months)
    tam = np.linspace(-8, 20, months)
    poam = RNG.uniform(40000, 220000, months)
    for i, (tilt, sh, leh) in enumerate([(25.0, 2.0, 0.5), (45.0, 4.0, 1.2),
                                         (5.0, 1.0, 0.05)]):
        record(f"loss_townsend_{i}", "loss_townsend",
               {"snow_total": st_, "snow_events": ev.astype(np.float64),
                "surface_tilt": tilt, "relative_humidity": rh,
                "temp_air": tam, "poa_global": poam, "slant_height": sh,
                "lower_edge_height": leh},
               snow.loss_townsend(st_, ev.astype(np.float64), tilt, rh, tam,
                                  poam, sh, leh))


# ------------------------------------------------------------ composition ---
SAPM = temperature.TEMPERATURE_MODEL_PARAMETERS["sapm"]


def pvlib_chain(sysd, cec_rows, times, ghi, dni, dhi, temp_air, wind_speed,
                pressure, albedo, snowfall, snow_state):
    """pvlib functions composed in woof.solarfarm.system.simulate's order."""
    n = times.size
    idx = dti(times)
    p = 101325.0 if pressure is None else pressure
    sp = solarposition.ephemeris(idx, sysd["lat"], sysd["lon"], pressure=p,
                                 temperature=temp_air)
    app_zen = sp["apparent_zenith"].to_numpy()
    zen = sp["zenith"].to_numpy()
    azi = sp["azimuth"].to_numpy()
    dni_extra = irradiance.get_extra_radiation(idx).to_numpy()
    if dni is None or dhi is None:
        e = irradiance.erbs(ghi, zen, idx)
        dni, dhi = e["dni"].to_numpy(), e["dhi"].to_numpy()
    airmass = atmosphere.get_relative_airmass(app_zen)
    if sysd["mount"] == "fixed":
        surface_tilt = np.full(n, float(sysd["tilt"]))
        surface_azimuth = np.full(n, float(sysd["azimuth"]))
        rotation = surface_tilt
        row_axis_azimuth = (sysd["azimuth"] - 90.0) % 360.0
        row_axis_tilt = 0.0
    else:
        tr = tracking.singleaxis(app_zen, azi, axis_tilt=sysd["axis_tilt"],
                                 axis_azimuth=sysd["axis_azimuth"],
                                 max_angle=sysd["max_angle"],
                                 backtrack=sysd["backtrack"], gcr=sysd["gcr"],
                                 cross_axis_tilt=sysd["cross_axis_tilt"])
        surface_tilt = pd.Series(tr["surface_tilt"]).fillna(
            sysd["axis_tilt"]).to_numpy()
        surface_azimuth = pd.Series(tr["surface_azimuth"]).fillna(
            sysd["axis_azimuth"]).to_numpy()
        rotation = pd.Series(tr["tracker_theta"]).fillna(0.0).to_numpy()
        row_axis_azimuth = sysd["axis_azimuth"]
        row_axis_tilt = sysd["axis_tilt"]
    if sysd["albedo"] is not None:
        alb = sysd["albedo"]
    elif albedo is not None:
        alb = albedo
    else:
        alb = 0.25
    model = sysd["transposition"]
    poa = irradiance.get_total_irradiance(
        surface_tilt, surface_azimuth, app_zen, azi, dni, ghi, dhi,
        dni_extra=dni_extra, airmass=airmass, albedo=alb, model=model)
    # woof's zero-light domain guard (woof.solarfarm.system docstring):
    # GHI exactly 0 with finite DNI/DHI -> plane-of-array irradiance 0
    # (pvlib's Perez gives NaN there: it divides by DHI).
    dark = (np.asarray(ghi, dtype=np.float64) == 0) & np.isfinite(dni) \
        & np.isfinite(dhi)
    poa = {k: np.where(dark, 0.0, np.asarray(v)) for k, v in poa.items()}
    aoi = irradiance.aoi(surface_tilt, surface_azimuth, app_zen, azi)
    if model == "isotropic":
        sky_iso = poa["poa_sky_diffuse"]
    elif model == "haydavies":
        sky_iso = irradiance.haydavies(surface_tilt, surface_azimuth, dhi, dni,
                                       dni_extra, app_zen, azi,
                                       return_components=True)["isotropic"]
    else:
        sky_iso = irradiance.perez(surface_tilt, surface_azimuth, dhi, dni,
                                   dni_extra, app_zen, azi, airmass,
                                   return_components=True)["isotropic"]
    sky_iso = np.where(dark, 0.0, np.asarray(sky_iso))
    if sysd["row_shading"]:
        sf = shading.shaded_fraction1d(
            app_zen, azi, row_axis_azimuth, rotation,
            collector_width=sysd["collector_width_m"], pitch=sysd["pitch_m"],
            axis_tilt=row_axis_tilt, cross_axis_slope=sysd["cross_axis_tilt"])
        sf = np.where(app_zen < 90, sf, 0.0)
        sky_loss = shading.sky_diffuse_passias(
            shading.masking_angle_passias(surface_tilt, sysd["gcr"]))
        direct = poa["poa_direct"] * (1 - sf)
        sky = poa["poa_sky_diffuse"] - sky_iso * sky_loss
    else:
        sf = np.zeros(n)
        direct = poa["poa_direct"]
        sky = poa["poa_sky_diffuse"]
    ground = poa["poa_ground_diffuse"]
    if sysd["iam"] == "physical":
        iam_b = iam.physical(aoi)
        iam_s = iam_g = 1.0
    elif sysd["iam"] == "ashrae":
        iam_b = iam.ashrae(aoi)
        iam_s = iam_g = 1.0
    elif sysd["iam"] == "martin_ruiz":
        iam_b = iam.martin_ruiz(aoi)
        iam_s, iam_g = iam.martin_ruiz_diffuse(surface_tilt)
    else:
        iam_b = iam_s = iam_g = 1.0
    front = direct * iam_b + sky * iam_s + ground * iam_g
    cover = np.zeros(n)
    state = snow_state
    if sysd["snow"] == "nrel":
        s = lambda v: pd.Series(v, index=idx)  # noqa: E731
        cover = snow.coverage_nrel(
            s(snowfall), s(poa["poa_global"]), s(temp_air), surface_tilt,
            initial_coverage=0 if snow_state is None else snow_state
        ).to_numpy()
        loss = snow.dc_loss_nrel(cover, sysd["snow_num_strings"])
        front = front * (1 - loss)
        state = float(cover[-1])
    if sysd["bifaciality"] > 0:
        bmodel = "isotropic" if model == "isotropic" else "haydavies"
        sh = infinite_sheds.get_irradiance(
            surface_tilt, surface_azimuth, app_zen, azi, sysd["gcr"],
            sysd["height_m"], sysd["pitch_m"], ghi, dhi, dni, alb,
            model=bmodel, dni_extra=dni_extra,
            bifaciality=sysd["bifaciality"], shade_factor=-0.02,
            transmission_factor=0.0)
        poa_back = np.where(dark, 0.0, np.asarray(sh["poa_back"]))
        effects = (1 + -0.02) * (1 + 0.0)
        effective = front + poa_back * sysd["bifaciality"] * effects
    else:
        poa_back = np.zeros(n)
        effective = front
    tm = sysd["temperature_model"]
    if tm == "sapm":
        prm = SAPM[sysd["racking"]]
        temp_cell = temperature.sapm_cell(poa["poa_global"], temp_air,
                                          wind_speed, prm["a"], prm["b"],
                                          prm["deltaT"])
    elif tm == "faiman":
        temp_cell = temperature.faiman(poa["poa_global"], temp_air, wind_speed)
    else:
        temp_cell = temperature.pvsyst_cell(poa["poa_global"], temp_air,
                                            wind_speed)
    pdc0 = sysd["dc_kw"] * 1000.0
    if sysd["dc_model"] == "pvwatts":
        dc = pvsystem.pvwatts_dc(effective, temp_cell, pdc0, sysd["gamma_pdc"])
    else:
        mod = cec_rows[sysd["cec_module"]]
        cp = pvsystem.calcparams_cec(
            effective, temp_cell, mod["alpha_sc"], mod["a_ref"],
            mod["I_L_ref"], mod["I_o_ref"], mod["R_sh_ref"], mod["R_s"],
            mod["Adjust"])
        p_mp = pvsystem.singlediode(*cp, method="lambertw")["p_mp"].to_numpy()
        dc = p_mp * (pdc0 / (mod["I_mp_ref"] * mod["V_mp_ref"]))
    if sysd["losses_percent"] is not None:
        losses = sysd["losses_percent"]
    elif sysd["row_shading"]:
        losses = pvsystem.pvwatts_losses(shading=0)
    else:
        losses = pvsystem.pvwatts_losses()
    dc = dc * ((100 - losses) / 100.)
    eta = sysd["eta_inv_nom"]
    pdc0_inv = sysd["ac_kw"] * 1000.0 / eta
    ac = inverter.pvwatts(dc, pdc0_inv, eta_inv_nom=eta)
    # clipping = max(eta(pdc) * pdc - pac0, 0): inverter.pvwatts before its
    # min/max (pvlib 0.13.1 inverter.py lines 395-408, recomputed here).
    pac0 = eta * pdc0_inv
    zeta = dc / pdc0_inv
    e = np.zeros_like(dc, dtype=float)
    e = eta / 0.9637 * (-0.0162 * zeta - np.divide(
        0.0059, zeta, out=e, where=~np.equal(dc, 0)) + 0.9858)
    clipping = np.maximum(e * dc - pac0, 0)
    return {
        "solar_zenith": app_zen, "solar_azimuth": azi,
        "surface_tilt": surface_tilt, "surface_azimuth": surface_azimuth,
        "aoi": aoi, "poa_global": poa["poa_global"],
        "poa_direct": poa["poa_direct"],
        "poa_sky_diffuse": poa["poa_sky_diffuse"],
        "poa_ground_diffuse": poa["poa_ground_diffuse"],
        "poa_back": poa_back, "shaded_fraction": sf, "snow_coverage": cover,
        "effective_irradiance": effective, "cell_temperature": temp_cell,
        "dc_w": dc, "ac_w": ac, "clipping_w": clipping,
    }, state


def full_system(**kw):
    base = dict(
        ac_kw=None, mount="single_axis", tilt=None, azimuth=None,
        axis_tilt=0.0, axis_azimuth=180.0, max_angle=60.0, backtrack=True,
        gcr=0.35, cross_axis_tilt=0.0, height_m=1.5, collector_width_m=2.0,
        bifaciality=0.0, albedo=None, transposition="perez", iam="physical",
        temperature_model="sapm", racking="open_rack_glass_polymer",
        gamma_pdc=-0.0037, losses_percent=None, eta_inv_nom=0.96,
        dc_model="pvwatts", cec_module="Canadian_Solar_Inc__CS6U_330M",
        snow="none", snow_num_strings=1, row_shading=True)
    base.update(kw)
    if base["mount"] == "fixed":
        for k in ("axis_tilt", "axis_azimuth", "max_angle", "backtrack"):
            base[k] = None
    if base["ac_kw"] is None:
        base["ac_kw"] = base["dc_kw"] / 1.3
    base["pitch_m"] = base["collector_width_m"] / base["gcr"]
    return base


SYSTEMS = [
    full_system(id="tracker-default", lat=34.5, lon=-112.25, dc_kw=130000.0),
    full_system(id="fixed-default", lat=48.2, lon=11.6, dc_kw=20000.0,
                mount="fixed", tilt=30.0, azimuth=180.0, gcr=0.4),
    full_system(id="fixed-south", lat=-30.1, lon=145.0, dc_kw=5000.0,
                mount="fixed", tilt=25.0, azimuth=0.0, gcr=0.45,
                transposition="haydavies", iam="ashrae",
                temperature_model="faiman", row_shading=False),
    full_system(id="tracker-slope-bifacial", lat=40.0, lon=-105.0,
                dc_kw=50000.0, axis_tilt=4.0, axis_azimuth=175.0,
                max_angle=(-50.0, 55.0), gcr=0.4, cross_axis_tilt=-6.5,
                bifaciality=0.7, albedo=0.3, iam="martin_ruiz",
                temperature_model="pvsyst", losses_percent=10.0,
                eta_inv_nom=0.985),
    full_system(id="tracker-nobacktrack-cec-snow", lat=62.0, lon=25.0,
                dc_kw=10000.0, backtrack=False, gcr=0.3,
                transposition="isotropic", iam="none", dc_model="cec",
                cec_module="Canadian_Solar_Inc__CS6K_275M", snow="nrel",
                snow_num_strings=3, bifaciality=0.65, racking="open_rack_glass_glass"),
    full_system(id="fixed-steep-snow", lat=58.0, lon=-120.0, dc_kw=2000.0,
                ac_kw=1800.0, mount="fixed", tilt=60.0, azimuth=165.0,
                gcr=0.6, cross_axis_tilt=8.0, snow="nrel",
                transposition="perez", dc_model="cec"),
]


def weather(lat, lon, start, n, step_min, *, missing_split=False):
    times = np.datetime64(start, "ns") + (
        np.arange(n) * step_min * 60 * 10**9 + step_min * 30 * 10**9
    ).astype("timedelta64[ns]")
    sp = solarposition.ephemeris(dti(times), lat, lon)
    cz = np.cos(np.radians(sp["apparent_zenith"].to_numpy()))
    cz = np.clip(cz, 0, None)
    cloud = np.clip(RNG.normal(0.75, 0.3, n), 0.05, 1.05)
    ghi = 1100.0 * cz ** 1.2 * cloud
    kd = np.clip(1.0 - cloud * 0.85, 0.1, 1.0)
    dhi = ghi * kd
    dni = np.where(cz > 0.02, (ghi - dhi) / np.maximum(cz, 0.02), 0.0)
    ghi[3] = np.nan if n > 10 else ghi[3]
    temp = 8.0 + 10.0 * cz + RNG.normal(0, 1.5, n)
    wind = np.abs(RNG.normal(3.0, 2.0, n))
    pressure = RNG.uniform(85000, 102000, n)
    albedo = RNG.uniform(0.15, 0.85, n)
    snowfall = np.where(RNG.uniform(0, 1, n) < 0.08, RNG.uniform(0, 3, n), 0.0)
    if missing_split:
        dni = dhi = None
    return times, ghi, dni, dhi, temp, wind, pressure, albedo, snowfall


def simulate_cases(cec_rows):
    starts = {"tracker-default": "2026-06-20T00:00",
              "fixed-default": "2026-03-19T00:00",
              "fixed-south": "2026-12-20T00:00",
              "tracker-slope-bifacial": "2026-09-22T00:00",
              "tracker-nobacktrack-cec-snow": "2026-02-10T00:00",
              "fixed-steep-snow": "2026-01-15T00:00"}
    for k, sysd in enumerate(SYSTEMS):
        for variant in ("full", "erbs"):
            missing = variant == "erbs"
            (times, ghi, dni, dhi, temp, wind, pressure, albedo,
             snowfall) = weather(sysd["lat"], sysd["lon"], starts[sysd["id"]],
                                 96, 30, missing_split=missing)
            use_p = k % 2 == 0
            snow_state = 0.4 if sysd["snow"] == "nrel" and missing else None
            out, state = pvlib_chain(
                sysd, cec_rows, times, ghi, dni, dhi, temp, wind,
                pressure if use_p else None, albedo, snowfall, snow_state)
            case = f"simulate_{sysd['id']}_{variant}"
            args = {"times": times, "ghi": ghi, "temp_air": temp,
                    "wind_speed": wind}
            if not missing:
                args.update(dni=dni, dhi=dhi)
            kwargs = {"albedo": albedo}
            if use_p:
                kwargs["pressure"] = pressure
            if sysd["snow"] == "nrel":
                kwargs["snowfall"] = snowfall
                if snow_state is not None:
                    kwargs["snow_state"] = snow_state
            record(case, "simulate", args, out, kwargs=kwargs)
            MANIFEST[case]["system"] = {
                k2: (list(v) if isinstance(v, tuple) else v)
                for k2, v in sysd.items()}
            MANIFEST[case]["snow_state"] = state


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args(argv)
    if pvlib.__version__ != "0.13.1":
        sys.exit(f"pvlib 0.13.1 required, found {pvlib.__version__}")
    solar_position_cases()
    transposition_cases()
    iam_cases()
    temperature_cases()
    cec_rows = dc_ac_cases()
    tracking_cases()
    shading_cases()
    bifacial_cases()
    snow_cases()
    simulate_cases(cec_rows)
    meta = {
        "generator": "tools/solar_pv/pvlib_reference.py",
        "pvlib": pvlib.__version__, "numpy": np.__version__,
        "scipy": scipy.__version__, "pandas": pd.__version__,
        "python": platform.python_version(),
        "platform": PLATFORM_KEY,
        "cases": MANIFEST,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, manifest=np.array(json.dumps(meta)),
                        **ARRAYS)
    nvals = sum(v.size for k, v in ARRAYS.items() if k.startswith("out/"))
    print(f"wrote {args.out}: {len(MANIFEST)} cases, {nvals} output values, "
          f"{args.out.stat().st_size} bytes")


if __name__ == "__main__":
    main()
