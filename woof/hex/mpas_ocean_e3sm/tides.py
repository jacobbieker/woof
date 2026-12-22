"""E3SM v3.2.0 MPAS-Ocean: tides and the topographic wave drag on the GPU
(all off by default).

* The tidal potential (``config_use_tidal_potential_forcing``,
  ``mpas_ocn_vel_tidal_potential.F``): the equilibrium tide of up to eight
  constituents, ``tidalPotentialEta``, at each momentum tendency. RK4 adds
  its gradient to the tendency; the split steps take it, with the scalar
  self-attraction and loading (``config_self_attraction_and_loading_beta``),
  out of the barotropic mode's SSH. The full self-attraction and loading is
  not carried.
* The tidal boundary (``config_use_tidal_forcing``,
  ``mpas_ocn_tidal_forcing.F``): ``tidalInputMask`` cells relax to a
  'monochromatic' or 'linear' level by a 'thickness_source', or are set to it
  ('direct', which E3SM has in split_explicit and RK4 only).
* The topographic wave drag (``config_use_topographic_wave_drag``,
  ``mpas_ocn_vel_forcing_topographic_wave_drag.F``): 'JSL', 'ZAE' or 'LGF', on
  the bottom level.

:func:`init` runs once with the integrator's init, :func:`wave_drag_init`
once after the starting state's diagnostics (it reads
``layerThickEdgeMean``), :func:`pre_step` before each step, after
:func:`.land_ice.pre_step`. The clock is the caller's: through step n
``diagnostics/daysSinceStartOfSim`` holds the days from the run's start to the
step's start, as ``ocn_timestep`` leaves it after each step. Left at zero, the
potential's ramp never rises (the tide stays at zero, or in RK4 at what the
ramp reaches within one step) and the boundary's level stands still.

The start-up angles (:func:`_orbit`) are correctly rounded, so the same on
every host; a libm can be one unit in the last place away, so E3SM's own words
at another reference time than the oracle's can differ by that.

Corrections (correct mode; the first value is E3SM's, in exact mode):

* ``woof_e3sm_tidal_reference_day`` ('e3sm' | 'calendar'): E3SM adds one to a
  day of the year that starts at 1 already, so the Moon and the Sun are a day
  ahead (M2's phase 24.4 degrees, 50 minutes);
* ``woof_e3sm_tidal_ssh`` ('e3sm' | 'once'): the split-implicit step puts the
  SSH less the tide in the place of the SSH itself, so its second iteration
  takes the tide out one and a half times and its water column and continuity
  equation have it too; 'once' keeps the SSH and adds the tide's gradient to
  the barotropic forcing. With a 'direct' boundary beside the potential in
  split_explicit, 'once' sets the boundary's level before the tide is taken
  out, and once (E3SM: after, and once a level);
* ``woof_e3sm_tidal_source_tracers`` ('e3sm' | 'carry'): the water of the
  thickness source comes and goes with its layer's tracers; E3SM's has none
  (0 C, no salt);
* ``woof_e3sm_wave_drag_depth`` ('e3sm' | 'column'): the cut-off depth and
  'ZAE' take the column's thickness, not the top level's ("only works for
  single layer case", E3SM's own note).
"""
from __future__ import annotations

from decimal import Decimal, localcontext
from functools import lru_cache
from importlib.resources import files
from pathlib import Path

import numpy as np

from woof import quirk_corrections
from woof.hex.errors import ConfigurationRefusal
from woof.hex.mpas_ice import rkind
from woof.hex.mpas_ocean.tend_v842 import launch_options

from . import constants, land_ice

#: E3SM's two calendars, and v8.4.2's name for the second
CALENDARS = ("gregorian", "noleap", "gregorian_noleap")
DAY_KEY, SSH_KEY = "woof_e3sm_tidal_reference_day", "woof_e3sm_tidal_ssh"
TRACER_KEY, DEPTH_KEY = "woof_e3sm_tidal_source_tracers", "woof_e3sm_wave_drag_depth"
_CORRECTED = {DAY_KEY: "calendar", SSH_KEY: "once", TRACER_KEY: "carry", DEPTH_KEY: "column"}
_POTENTIAL, _BOUNDARY = "config_use_tidal_potential_forcing", "config_use_tidal_forcing"
_DRAG = "config_use_topographic_wave_drag"
_BLOCK = 128
SCHEMES = {"JSL": 0, "ZAE": 1, "LGF": 2}
MODELS = {"off": 0, "monochromatic": 1, "linear": 2}
#: name: (amplitude (m), frequency (s^-1), Love number factor, species)
CONSTITUENTS = {
    "M2": (0.242334, 1.405189e-4, 0.693, 2), "S2": (0.112743, 1.454441e-4, 0.693, 2),
    "N2": (0.046397, 1.378797e-4, 0.693, 2), "K2": (0.030684, 1.458423e-4, 0.693, 2),
    "K1": (0.141565, 0.7292117e-4, 0.736, 1), "O1": (0.100661, 0.6759774e-4, 0.695, 1),
    "Q1": (0.019273, 0.6495854e-4, 0.695, 1), "P1": (0.046848, 0.7252295e-4, 0.706, 1),
}
_CONSTITUENT = "tidalPotentialConstituent"
_FIELDS = {
    _POTENTIAL: (("forcing", "tidalPotentialEta"), ("forcing", "tidalPotentialLatitudeFunction"),
                 ("forcing", "sshSubcycleCurWithTides"), ("forcing", "sshSubcycleNewWithTides"),
                 ("forcing", "forcingTimeIncrement"), ("diagnostics", "daysSinceStartOfSim"),
                 *(("forcing", _CONSTITUENT + x) for x in ("Amplitude", "Frequency", "LoveNumbers", "NodalAmplitude",
                                                           "Astronomical", "NodalPhase", "Type"))),
    _BOUNDARY: (("forcing", "tidalInputMask"), ("forcing", "tidalBCValue"), ("forcing", "tidalLayerThicknessTendency"),
                ("forcing", "sshSubcycleCurWithTides"), ("forcing", "sshSubcycleNewWithTides"),
                ("diagnostics", "daysSinceStartOfSim")),
}
_DRAG_INPUTS = {"JSL": ("bathy_stddev", "topo_buoyancy_N1B"), "ZAE": ("bed_slope_edges",),
                "LGF": ("topo_buoyancy_N1B", "topo_buoyancy_N1V", "lonGradEdge", "latGradEdge")}
_DRAG_WORK = ("topographicWaveDrag", "normalCoeffTWD", "tangentialCoeffTWD", "temp_twd")


def _text(configs: dict, knob: str) -> str:
    return str(configs[knob]).strip()


def potential_on(configs: dict) -> bool:
    return bool(configs.get(_POTENTIAL, False))


def boundary_on(configs: dict) -> bool:
    return bool(configs.get(_BOUNDARY, False))


def source_on(configs: dict) -> bool:
    return boundary_on(configs) and _text(configs, "config_tidal_forcing_type") == "thickness_source"


def direct_on(configs: dict) -> bool:
    return boundary_on(configs) and _text(configs, "config_tidal_forcing_type") == "direct"


def drag_on(configs: dict) -> bool:
    return bool(configs.get(_DRAG, False)) and not configs.get("config_disable_vel_topographic_wave_drag", False)


def corrected(configs: dict, key: str) -> bool:
    """Whether one of the module's corrections is on."""
    value = str(quirk_corrections.option(configs, key)).strip()
    if value not in ("e3sm", _CORRECTED[key]):
        raise ConfigurationRefusal(knob=key, value=value, reason="not an option",
                                   declaration=f"{key} = 'e3sm' | {_CORRECTED[key]!r}")
    return value != "e3sm"


def _one_of(configs: dict, knob: str, values) -> None:
    if _text(configs, knob) not in values:
        raise ConfigurationRefusal(knob=knob, value=configs[knob], reason="not an option of E3SM's",
                                   declaration=f"{knob} = " + " | ".join(repr(v) for v in values))


def check_config(configs: dict) -> None:
    for key in _CORRECTED:
        corrected(configs, key)
    if boundary_on(configs):
        _one_of(configs, "config_tidal_forcing_type", ("thickness_source", "direct"))
        _one_of(configs, "config_tidal_forcing_model", tuple(MODELS))
        integrator = str(configs.get("config_time_integrator", "split_explicit_ab2")).strip()
        if direct_on(configs) and integrator in ("split_explicit_ab2", "split_implicit"):
            raise ConfigurationRefusal(
                knob="config_tidal_forcing_type", value="direct",
                reason=f"E3SM's {integrator!r} step has no direct tidal boundary: it ignores this",
                declaration="config_tidal_forcing_type = 'thickness_source', or config_time_integrator = "
                "'split_explicit' | 'RK4'")
        if source_on(configs) and float(configs["config_use_tidal_forcing_tau"]) == 0.0:
            raise ConfigurationRefusal(knob="config_use_tidal_forcing_tau", value=0.0, reason="E3SM divides by it",
                                       declaration="a non-zero relaxation time (s)")
    if configs.get(_DRAG, False):
        _one_of(configs, "config_topographic_wave_drag_scheme", tuple(SCHEMES))
    trig = {_POTENTIAL: potential_on(configs),
            _BOUNDARY: boundary_on(configs) and _text(configs, "config_tidal_forcing_model") == "monochromatic",
            _DRAG: drag_on(configs) and _text(configs, "config_topographic_wave_drag_scheme") == "LGF"}
    if any(trig.values()) and not rkind.trig64() and not quirk_corrections.all_on(configs):
        raise ConfigurationRefusal(
            knob=next(k for k, needs in trig.items() if needs), value=True,
            reason=rkind.trig_refusal("the tides and 'LGF' call glibc's double sin and cos"),
            declaration="config_physics_mode = 'correct', or the opt-in")


def check_pools(*, pools: dict, configs: dict) -> None:
    """Refuse, before the step writes anything, an option without its fields or its init."""
    wanted = {knob: names for knob, names in _FIELDS.items() if configs.get(knob, False)}
    if drag_on(configs):
        names = _DRAG_INPUTS[_text(configs, "config_topographic_wave_drag_scheme")]
        wanted[_DRAG] = tuple(("diagnostics", name) for name in names)
    for knob, names in wanted.items():
        missing = [f"{pool}/{name}" for pool, name in names if (pools.get(pool) or {}).get(name) is None]
        if missing:
            raise ConfigurationRefusal(knob=knob, value=True, reason="the pools lack " + ", ".join(missing),
                                       declaration="the option's fields in the pools")


def check_ready(*, pools: dict, configs: dict) -> None:
    """The step's check: the fields, and that the inits have run."""
    check_pools(pools=pools, configs=configs)
    ran = pools.get("_tides", {})
    if potential_on(configs) and "constituents" not in ran:
        raise TypeError("split_step: the tidal potential needs split_init first (ocn_vel_tidal_potential_init)")
    if drag_on(configs) and "wave_drag" not in ran:
        raise TypeError("split_step: the topographic wave drag needs tides.wave_drag_init after the starting state's "
                        "diagnostics (ocn_vel_forcing_topographic_wave_drag_init)")


def module_source() -> str:
    """``tides.cu`` after exp (Arm optimized-routines, MIT), CORE-MATH's tanh
    (MIT) and the cos/sin of :func:`.split_step.module_source`."""
    import woof.core.kernels as kernels
    root = Path(kernels.__file__).parent
    parts = [(root / name).read_text(encoding="utf-8") for name in ("glibc_flt64.cuh", "cr_tanh_flt64.cuh")]
    parts.append(rkind.r8_trig_prelude() if rkind.trig64() else (root / "f64cr.cuh").read_text(encoding="utf-8"))
    parts.append(files("woof.hex.mpas_ocean_e3sm").joinpath("tides.cu").read_text(encoding="utf-8"))
    return "\n".join(parts)


@lru_cache(maxsize=None)
def _module_on(device: int, options: tuple[str, ...], trig64: bool):
    import cupy as cp
    from woof.nvrtc_ptx_cache import compile_using_nvrtc

    image, _ = compile_using_nvrtc(module_source(), options, None,
                                   f"ocn_tides_e3sm{'_trig64' if trig64 else ''}.cu")
    with cp.cuda.Device(device):
        module = cp.cuda.function.Module()
        module.load(image.encode() if isinstance(image, str) else image)
    return module


def _launch(name: str, n: int, args: tuple) -> None:
    import cupy as cp
    if n > 0:
        _module_on(cp.cuda.Device().id, launch_options(), rkind.trig64()).get_function(name)(
            ((n + _BLOCK - 1) // _BLOCK,), (_BLOCK,), args)


# ---- ocn_vel_tidal_potential_init's scalars: the elementary functions
# correctly rounded in decimal arithmetic, the same words on every host

def _series(term: Decimal, ratio) -> Decimal:
    total, k = term, 1
    while abs(term) > Decimal(10) ** -48:
        term = term * ratio(k)
        total, k = total + term, k + 1
    return total


def _atan(x: Decimal) -> Decimal:
    halvings = 0
    while abs(x) > Decimal("0.05"):
        x, halvings = x / (1 + (1 + x * x).sqrt()), halvings + 1
    total, power, k = x, x, 1
    while abs(power) > Decimal(10) ** -48:
        power = -power * x * x
        total, k = total + power / (2 * k + 1), k + 1
    return total * 2 ** halvings


def _elementary(name: str, x: float) -> float:
    """Fortran's sin, cos, tan, asin, acos or atan of ``x``, correctly rounded."""
    with localcontext() as context:
        context.prec = 60
        d, pi = Decimal(x), 4 * _atan(Decimal(1))
        if name in ("sin", "cos", "tan"):
            r = d - (d / (2 * pi)).to_integral_value() * 2 * pi
            sin = _series(r, lambda k: -r * r / ((2 * k) * (2 * k + 1)))
            cos = _series(Decimal(1), lambda k: -r * r / ((2 * k - 1) * (2 * k)))
            return float({"sin": sin, "cos": cos}[name] if name != "tan" else sin / cos)
        if name == "atan":
            return float(_atan(d))
        side = (1 - d * d).sqrt()
        return float(2 * _atan(d / (1 + side)) if name == "asin" else 2 * _atan(((1 - d) / (1 + d)).sqrt()))


def _adjust_angle(x: float) -> float:
    x = x - float(int(x / 360.0)) * 360.0
    return x + 360.0 if x < 0.0 else x


def reference_day(configs: dict) -> tuple[int, int, int]:
    """Year, day of the year (from 1) and hour of ``config_tidal_potential_reference_time``."""
    text, calendar = (_text(configs, k) for k in ("config_tidal_potential_reference_time", "config_calendar_type"))
    if calendar not in CALENDARS:
        raise ConfigurationRefusal(knob="config_calendar_type", value=calendar,
                                   reason="E3SM stops: not a calendar", declaration="'gregorian' | 'noleap'")
    try:
        year, month, day, hour = int(text[:4]), int(text[5:7]), int(text[8:10]), int(text[11:13] or 0)
        leap = calendar == "gregorian" and year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)
        months = (31, 29 if leap else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)
        if not (1 <= month <= 12 and 1 <= day <= months[month - 1] and 0 <= hour <= 24):
            raise ValueError(f"no such date in the {calendar!r} calendar")
        return year, sum(months[:month - 1]) + day, hour
    except ValueError as error:
        raise ConfigurationRefusal(knob="config_tidal_potential_reference_time", value=text, reason=str(error),
                                   declaration="'YYYY-MM-DD_HH:MM:SS'") from None


def _orbit(year: int, day_of_year: int, hour: int) -> dict[str, float]:
    """``orbit``: the Moon's and the Sun's mean longitudes and the nodal angles (degrees)."""
    def f(name, x):
        return _elementary(name, x)

    pi = constants.OCEAN["pi"]
    d2r, r2d = pi / 180.0, 180.0 / pi
    yr, hr = float(year) - 1900.0, float(hour)
    day = float(day_of_year) + float(int((float(year) - 1901.0) / 4.0)) - 1.0
    node = _adjust_angle(259.1560564 - 19.328185764 * yr - .0529539336 * day - .0022064139 * hr) * d2r
    p = _adjust_angle(334.3837214 + 40.66246584 * yr + .111404016 * day + .004641834 * hr)
    incl = f("acos", .9136949 - .0356926 * f("cos", node))
    # (the literal has no kind: binary32)
    nu = f("asin", float(np.float32(.0897056)) * f("sin", node) / f("sin", incl))
    xi = node - 2.0 * f("atan", .64412 * f("tan", node / 2.0)) - nu
    h = _adjust_angle(280.1895014 - 0.238724988 * yr + 0.9856473288 * day + 0.0410686387 * hr)
    s = _adjust_angle(277.0256206 + 129.38482032 * yr + 13.176396768 * day + 0.549016532 * hr)
    nup = f("atan", f("sin", nu) / (f("cos", nu) + 0.334766 / f("sin", 2.0 * incl)))
    si = f("sin", incl)
    nup2 = f("atan", f("sin", 2.0 * nu) / (f("cos", 2.0 * nu) + 0.0726184 / (si * si))) / 2.0
    return {"s": s, "p": p, "h": h, "I": _adjust_angle(incl * r2d), "nu": nu * r2d, "xi": xi * r2d,
            "nup": nup * r2d, "nup2": nup2 * r2d}


def constituent_factors(configs: dict) -> dict[str, np.ndarray]:
    """``tidal_constituent_factors`` for the constituents that are on, in
    E3SM's order: the values of the ``tidalPotentialConstituent*`` fields."""
    names = [name for name in CONSTITUENTS if configs[f"config_use_tidal_potential_forcing_{name}"]]
    year, day, hour = reference_day(configs)
    o = _orbit(year, day + (0 if corrected(configs, DAY_KEY) else 1), hour)
    d2r = constants.OCEAN["pi"] / 180.0
    s, p, h, xi, nu = (o[k] for k in ("s", "p", "h", "xi", "nu"))
    t = _adjust_angle(180.0 + float(hour) * (360.0 / 24.0))
    incl = o["I"] * d2r

    def f(name, x):
        return _elementary(name, x)

    def lunar_semidiurnal():
        c = f("cos", 0.5 * o["I"] * d2r)
        return (c * c) * (c * c) / 0.91544

    def lunar_diurnal():
        c = f("cos", 0.5 * o["I"] * d2r)
        return f("sin", incl) * (c * c) / 0.37988

    def k2():
        si = f("sin", incl)
        return 0.001 + float(np.sqrt(19.0444 * ((si * si) * (si * si)) + 2.7702 * (si * si)
                                     * f("cos", 2.0 * nu * d2r) + 0.0981))

    def k1():
        si = f("sin", 2.0 * o["I"] * d2r)
        return float(np.sqrt(0.8965 * (si * si) + 0.6001 * si * f("cos", nu * d2r) + 0.1006))

    nodal = {"M2": lunar_semidiurnal, "S2": lambda: 1.0, "N2": lunar_semidiurnal, "K2": k2, "K1": k1,
             "O1": lunar_diurnal, "Q1": lunar_diurnal, "P1": lambda: 1.0}
    phase = {"M2": 2.0 * (t - s + h) + 2.0 * (xi - nu), "S2": 2.0 * t,
             "N2": 2.0 * (t + h) - 3.0 * s + p + 2.0 * (xi - nu), "K2": 2.0 * (t + h) - 2.0 * o["nup2"],
             "K1": t + h - 90.0 - o["nup"], "O1": t - 2.0 * s + h + 90.0 + 2.0 * xi - nu,
             "Q1": t - 3.0 * s + h + p + 90.0 + 2.0 * xi - nu, "P1": t - h + 90.0}
    table = [CONSTITUENTS[name] for name in names]
    return {"Amplitude": np.array([row[0] for row in table]), "Frequency": np.array([row[1] for row in table]),
            "LoveNumbers": np.array([row[2] for row in table]),
            "NodalAmplitude": np.array([nodal[name]() for name in names]), "Astronomical": np.zeros(len(names)),
            "NodalPhase": np.array([_adjust_angle(phase[name]) * d2r for name in names]),
            "Type": np.array([row[3] for row in table], np.int32)}


def init(*, pools: dict, configs: dict) -> None:
    """``ocn_vel_tidal_potential_init``: once, with the integrator's init."""
    check_pools(pools=pools, configs=configs)
    if not potential_on(configs):
        return
    import cupy as cp
    m, f = pools["mesh"], pools["forcing"]
    factors = constituent_factors(configs)
    count = len(factors["Type"])
    for name, values in factors.items():
        f[_CONSTITUENT + name][:count] = cp.asarray(values)
    n = int(m["nCells"])
    f["tidalPotentialEta"][:n] = 0
    _launch("ocn_tidal_latitude_e3sm", n, (f["tidalPotentialLatitudeFunction"], m["latCell"], np.int32(n),
                                           np.int32(m["latCell"].shape[0])))
    pools.setdefault("_tides", {})["constituents"] = count
    f["_tidalConstituents"] = count


def wave_drag_init(*, pools: dict, configs: dict) -> None:
    """``ocn_vel_forcing_topographic_wave_drag_init``: once, after the
    starting state's :func:`.diagnostics.diagnostic_solve`. E3SM allocates the
    drag's work fields with the tidal potential only; without it they are made here."""
    if not drag_on(configs):
        return
    import cupy as cp
    check_pools(pools=pools, configs=configs)
    m, d, i32, real = pools["mesh"], pools["diagnostics"], np.int32, np.float64
    for name in _DRAG_WORK:
        if d.get(name) is None:
            d[name] = cp.zeros(int(m["nEdges"]) + 1)
    n, unread = int(m["nEdges"]), m["angleEdge"]
    inputs = [d[name] if d.get(name) is not None else unread for name in (
        "bathy_stddev", "topo_buoyancy_N1B", "topo_buoyancy_N1V", "bed_slope_edges", "lonGradEdge", "latGradEdge")]
    _launch("ocn_wave_drag_init_e3sm", n, (
        d["topographicWaveDrag"], d["normalCoeffTWD"], d["tangentialCoeffTWD"], d["layerThicknessEdgeMean"], *inputs,
        m["angleEdge"], m["minLevelEdgeBot"], m["maxLevelEdgeTop"], i32(n), i32(m["nVertLevels"]),
        i32(SCHEMES[_text(configs, "config_topographic_wave_drag_scheme")]), i32(corrected(configs, DEPTH_KEY)),
        *(real(configs[f"config_topographic_wave_drag_{x}"]) for x in ("coeff", "cutoff_depth", "cutoff_width"))))
    pools.setdefault("_tides", {})["wave_drag"] = True


def pre_step(*, mesh: dict, state: dict, diagnostics: dict, forcing: dict, configs: dict) -> None:
    """``ocn_tidal_forcing_build_array`` from time level 1."""
    if not boundary_on(configs):
        return
    check_pools(pools={"forcing": forcing, "diagnostics": diagnostics}, configs={_BOUNDARY: True})
    m, f, i32 = mesh, forcing, np.int32
    model = _text(configs, "config_tidal_forcing_model")
    names = {"monochromatic": ("amp", "period", "phaseLag", "baseline"), "linear": ("min", "baseline", "rate")}
    params = land_ice.words(*(configs[f"config_tidal_forcing_{model}_{x}"] for x in names.get(model, ())), 0.0)
    n = int(m["nCellsArray"][1])
    _launch("ocn_tidal_build_e3sm", n, (
        f["tidalLayerThicknessTendency"], f["tidalBCValue"], f["tidalInputMask"], state["layerThickness"],
        state["ssh"], m["minLevelCell"], m["maxLevelCell"], diagnostics["daysSinceStartOfSim"], params, i32(n),
        i32(m["nVertLevels"]), i32(MODELS[model]), i32(source_on(configs)),
        np.float64(configs["config_use_tidal_forcing_tau"])))


def _beta(configs: dict) -> np.float64:
    return np.float64(configs["config_self_attraction_and_loading_beta"])


def vel_potential_tend(*, mesh: dict, ssh, diagnostics: dict, forcing: dict, tend, configs: dict) -> None:
    """``ocn_compute_tidal_potential_forcing`` and, in RK4, ``ocn_vel_tidal_potential_tend``."""
    if not potential_on(configs):
        return
    m, f, i32, real = mesh, forcing, np.int32, np.float64
    nc, count = int(m["nCells"]), f["_tidalConstituents"]
    _launch("ocn_tidal_eta_e3sm", nc, (
        f["tidalPotentialEta"], f["tidalPotentialLatitudeFunction"], m["lonCell"],
        *(f[_CONSTITUENT + x] for x in ("Amplitude", "Frequency", "LoveNumbers", "NodalAmplitude", "Astronomical",
                                        "NodalPhase", "Type")),
        diagnostics["daysSinceStartOfSim"], f["forcingTimeIncrement"], i32(count), i32(nc),
        i32(m["lonCell"].shape[0]), real(configs["config_tidal_potential_ramp"])))
    if _text(configs, "config_time_integrator") != "RK4":
        return
    n, gravity = int(m["nEdgesArray"][0]), constants.framework_constants(configs)["gravity"]
    _launch("ocn_tidal_potential_tend_e3sm", n, (
        tend, f["tidalPotentialEta"], ssh, diagnostics["surfacePressure"], m["edgeMask"], m["cellsOnEdge"],
        m["dcEdge"], m["maxLevelEdgeTop"], i32(n), i32(m["nVertLevels"]), real(gravity), _beta(configs),
        real(1.0 / constants.OCEAN["rho_sw"] / gravity)))


def wave_drag_tend(*, mesh: dict, normal_velocity, diagnostics: dict, tend, configs: dict) -> None:
    """``ocn_vel_forcing_topographic_wave_drag_tend``."""
    if not drag_on(configs):
        return
    d, n = diagnostics, int(mesh["nEdgesArray"][0])
    _launch("ocn_wave_drag_tend_e3sm", n, (
        tend, d["temp_twd"], d["topographicWaveDrag"], normal_velocity, d["tangentialVelocity"], d["normalCoeffTWD"],
        d["tangentialCoeffTWD"], mesh["maxLevelEdgeTop"], np.int32(n), np.int32(mesh["nVertLevels"]),
        np.int32(_text(configs, "config_topographic_wave_drag_scheme") == "LGF")))


def thickness_tend(*, mesh: dict, forcing: dict, tend, configs: dict) -> None:
    """``ocn_tidal_forcing_layer_thickness``."""
    if not source_on(configs):  # ('direct': a zero tendency)
        return
    m, n = mesh, int(mesh["nCellsArray"][1])
    _launch("ocn_tidal_thickness_tend_e3sm", n, (tend, forcing["tidalLayerThicknessTendency"], m["minLevelCell"],
                                                 m["maxLevelCell"], np.int32(n), np.int32(m["nVertLevels"])))


def tracer_tend(*, mesh: dict, forcing: dict, tracers, tend, configs: dict) -> None:
    """Correction ``woof_e3sm_tidal_source_tracers``."""
    if not source_on(configs) or not corrected(configs, TRACER_KEY) \
            or configs.get("config_disable_thick_all_tend", False):
        return
    m, n, i32 = mesh, int(mesh["nCellsArray"][1]), np.int32
    _launch("ocn_tidal_tracer_tend_e3sm", n, (tend, forcing["tidalLayerThicknessTendency"], tracers, m["minLevelCell"],
                                              m["maxLevelCell"], i32(n), i32(m["nVertLevels"]), i32(tracers.shape[2])))


def subcycle_ssh(ssh, level: str, *, mesh: dict, forcing: dict, configs: dict):
    """The SSH whose gradient drives a barotropic subcycle: ``ssh`` itself, or
    ``sshSubcycle{level}WithTides`` (``level`` 'Cur' or 'New')."""
    direct, potential = direct_on(configs), potential_on(configs)
    if not (direct or potential):
        return ssh
    m, f, nc = mesh, forcing, np.int32(mesh["nCells"])
    out = f[f"sshSubcycle{level}WithTides"]

    def boundary(now):
        _launch("ocn_tidal_direct_ssh_e3sm", int(nc), (out, now, f["tidalInputMask"], f["tidalBCValue"],
                                                       m["minLevelCell"], m["maxLevelCell"], nc, np.int32(now is out)))
        return out

    def tide(now):
        _launch("ocn_tidal_ssh_e3sm", int(nc), (out, now, f["tidalPotentialEta"], nc, _beta(configs)))
        return out

    if direct and potential and corrected(configs, SSH_KEY):
        return tide(boundary(ssh))
    if potential:
        ssh = tide(ssh)
    return boundary(ssh) if direct else ssh


def si_shifts(configs: dict) -> bool:
    """Whether the split-implicit step takes :func:`si_shift`, E3SM's form."""
    return potential_on(configs) and not corrected(configs, SSH_KEY)


def si_shift(*, sub_cur, sub_new, mesh: dict, forcing: dict, configs: dict):
    """The split-implicit step's own form, E3SM's: the subcycle's SSH less the
    tide in the place of the SSH, the solver's in ``sshSubcycleCurWithTides``
    from here on (returned)."""
    if not si_shifts(configs):
        return sub_new
    nc = int(mesh["nCells"])
    out = subcycle_ssh(sub_cur, "Cur", mesh=mesh, forcing=forcing, configs=configs)
    sub_cur[:nc] = out[:nc]
    return out


def si_forcing(btr_forcing, *, ssh, mesh: dict, forcing: dict, configs: dict, gravity):
    """``woof_e3sm_tidal_ssh`` = 'once' in the split-implicit step: the
    barotropic forcing with the tide's gradient, else ``btr_forcing`` itself."""
    if not potential_on(configs) or not corrected(configs, SSH_KEY):
        return btr_forcing
    import cupy as cp
    m, n = mesh, int(mesh["nEdges"])
    out = cp.zeros_like(btr_forcing)
    subcycle_ssh(ssh, "Cur", mesh=mesh, forcing=forcing, configs=configs)  # (the diagnostic)
    _launch("ocn_tidal_btr_forcing_e3sm", n, (
        out, btr_forcing, forcing["tidalPotentialEta"], ssh, m["edgeMask"], m["cellsOnEdge"], m["dcEdge"],
        np.int32(n), np.int32(m["nVertLevels"]), gravity, _beta(configs)))
    return out


def direct_thickness(*, mesh: dict, vertical_mesh: dict, forcing: dict, layer_thickness, configs: dict) -> None:
    """The 'direct' boundary's thickness at the end of the step (split_explicit
    and RK4), on every cell: E3SM's split_explicit takes the cell count its
    last subcycle left behind."""
    if not direct_on(configs):
        return
    m, f, n = mesh, forcing, int(mesh["nCells"])
    _launch("ocn_tidal_direct_thickness_e3sm", n, (
        layer_thickness, vertical_mesh["restingThickness"], f["tidalInputMask"], f["tidalBCValue"], m["bottomDepth"],
        m["minLevelCell"], m["maxLevelCell"], np.int32(n), np.int32(m["nVertLevels"])))
