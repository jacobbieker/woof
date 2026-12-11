"""Cases for the MPAS-Ocean ``ocn_tend_tracer`` oracle's tracer packages and
variable short wave.

The driver is :mod:`woof.verify.mpas_ocean_tend_tracer_oracle`'s
(``tools/mpas_ocean_oracle/run_tend_tracer.F90``, ``mpas_ocn_tendency.F``
compiled verbatim with gfortran -O0 -ffp-contract=off at RKIND 4 and 8),
now linked against the real tracer packages: the surface restoring
(``ocn_tracer_surface_restoring_compute``, with the active tracers' monthly
salinity restoring), the interior restoring, the exponential decay, the
ideal-age and TTD forcing, verbatim, and ohlmann00's
``ocn_tracer_short_wave_absorption_variable_tend`` (the module's routines cut
verbatim, less its monthly-forcing readers). Its field table extends
:data:`~woof.verify.mpas_ocean_tend_tracer_oracle.FIELDS` with the debug
tracers (``nTracersDebug`` of them, their tendency and surface fluxes),
swForcing's ``chlorophyllData``, ``zenithAngle`` and ``clearSkyRadiation``,
and the packages' forcing subpools (``tracersSurfaceRestoringFields``, ...,
``tracersTTDFields``) for both groups; the cases are drawn as that module's,
then these fields from a second seed, so the mesh, state and forcing of a
case follow the same recipe. The fixture is apart
(``tests/data/oracles/mpas_ocean_tend_tracer_forcing``), so the earlier
fixture's streams stay as they are.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from woof.verify import mpas_ocean_stream as _stream
from woof.verify import mpas_ocean_tend_oracle as _tend
from woof.verify import mpas_ocean_tend_tracer_oracle as _base
from woof.verify.mpas_ocean_tend_oracle import PRECISIONS
from woof.verify.measure_common import measure_report

FIXTURE_DIR = (Path(__file__).resolve().parents[2] / "tests" / "data" / "oracles" / "mpas_ocean_tend_tracer_forcing")
CASES_PER_PRECISION = True
REAL = _stream.REAL
GROUPS = (("activeTracers", "T"), ("debugTracers", "TD"))
SW_FIELDS = ("chlorophyllData", "zenithAngle", "clearSkyRadiation")
#: the tracer packages' forcing subpools: (subpool, field suffix, shape after the tracer dimension)
PACKAGE_FIELDS = (
    ("tracersSurfaceRestoringFields", "PistonVelocity", ("C1",)),
    ("tracersSurfaceRestoringFields", "SurfaceRestoringValue", ("C1",)),
    ("tracersInteriorRestoringFields", "InteriorRestoringRate", ("L", "C1")),
    ("tracersInteriorRestoringFields", "InteriorRestoringValue", ("L", "C1")),
    ("tracersExponentialDecayFields", "ExponentialDecayRate", ()),
    ("tracersIdealAgeFields", "IdealAgeMask", ("C1",)),
    ("tracersTTDFields", "TTDMask", ("C1",)),
)
SUBPOOLS = tuple(dict.fromkeys(pool for pool, _, _ in PACKAGE_FIELDS))
DEBUG_FIELDS = (
    ("tracers", "debugTracers", REAL, ("TD", "L", "C1")),
    ("tracersTend", "debugTracersTend", REAL, ("TD", "L", "C1")),
    ("tracersSurfaceFlux", "debugTracersSurfaceFlux", REAL, ("TD", "C1")),
    ("tracersSurfaceFlux", "debugTracersSurfaceFluxRunoff", REAL, ("TD", "C1")),
    ("tracersSurfaceFlux", "debugTracersSurfaceFluxRemoved", REAL, ("TD", "C1")),
)
FIELDS = (_base.FIELDS + DEBUG_FIELDS + tuple(("swForcing", name, REAL, ("C1",)) for name in SW_FIELDS)
          + tuple((pool, group + suffix, REAL, (dim, *rest)) for group, dim in GROUPS
                  for pool, suffix, rest in PACKAGE_FIELDS))
SWITCHES = ("surface_bulk_forcing", "surface_restoring", "interior_restoring", "exponential_decay",
            "idealAge_forcing", "ttd_forcing")
#: every case's: the debug group's switches (read when the group is iterated),
#: the monthly salinity restoring's (read under any group's surface restoring)
CONFIG = {
    "oracle_active_tracers_only": False, "config_use_debugTracers": False,
    **{f"config_use_debugTracers_{s}": False for s in SWITCHES},
    "config_use_surface_salinity_monthly_restoring": False,
    "config_salinity_restoring_constant_piston_velocity": 1.585e-5,
}
_BULK = {"config_use_activeTracers_surface_bulk_forcing": True}
_DEBUG_ALL = {"config_use_debugTracers": True, **{f"config_use_debugTracers_{s}": True for s in SWITCHES[1:]}}
#: (name, seed, nCells, nVertLevels, config overrides)
CASES = (
    # ohlmann00: clear and cloudy columns (the cloud ratio either side of 0.1,
    # clamped at 0 and 1), the buoyancy depth's level found mid-column, with the budgets
    ("ohlmann00_budgets", 20261301, 44, 18,
     {**_BULK, "config_sw_absorption_type": "ohlmann00", "config_surface_buoyancy_depth": -15.0,
      "config_compute_active_tracer_budgets": True, "config_use_tracer_del2": True, "config_tracer_del2": 50.0}),
    # ohlmann00 under KPP, nCellsArray's extents apart (the short wave runs over the third)
    ("ohlmann00_kpp_halos", 20261302, 40, 14,
     {**_BULK, "config_sw_absorption_type": "ohlmann00", "config_surface_buoyancy_depth": 300.0,
      "config_use_cvmix_kpp": True, "config_eos_type": "jm", "_halos": True}),
    # the active tracers' restoring: surface (salinity at its monthly constant
    # piston velocity) and interior, with the bulk forcing and Jerlov
    ("active_restoring_monthly_salinity", 20261303, 36, 12,
     {**_BULK, "config_sw_absorption_type": "jerlov", "config_use_activeTracers_surface_restoring": True,
      "config_use_surface_salinity_monthly_restoring": True,
      "config_salinity_restoring_constant_piston_velocity": 4.0e-5,
      "config_use_activeTracers_interior_restoring": True}),
    ("active_restoring_piston", 20261304, 32, 10,
     {"config_use_activeTracers_surface_restoring": True, "config_use_activeTracers_interior_restoring": True,
      "config_compute_active_tracer_budgets": True}),
    # the active tracers' decay, ideal age and TTD (the tracers masked and reset in place)
    ("active_decay_age_ttd", 20261305, 32, 10,
     {"config_use_activeTracers_exponential_decay": True, "config_use_activeTracers_idealAge_forcing": True,
      "config_use_activeTracers_ttd_forcing": True}),
    # the debug tracers with every package, after the active tracers' bulk forcing and short wave
    ("debug_all_packages", 20261306, 40, 16,
     {**_BULK, **_DEBUG_ALL, "config_sw_absorption_type": "ohlmann00", "config_use_tracer_del2": True,
      "config_tracer_del2": 80.0, "config_compute_active_tracer_budgets": True}),
    # the debug tracers' restoring and decay with KPP's non-local flux on their own surface flux
    ("debug_kpp_nonlocal", 20261307, 36, 12,
     {**_BULK, "config_use_debugTracers": True, "config_use_debugTracers_surface_restoring": True,
      "config_use_debugTracers_exponential_decay": True, "config_sw_absorption_type": "jerlov",
      "config_use_cvmix_kpp": True, "config_compute_active_tracer_budgets": True, "_halos": True}),
    # the debug tracers' ideal age and TTD alone (no surface flux of their own)
    ("debug_age_ttd", 20261308, 28, 9,
     {"config_use_debugTracers": True, "config_use_debugTracers_idealAge_forcing": True,
      "config_use_debugTracers_ttd_forcing": True}),
    # the debug tracers in the pool, their group off: left as they are
    ("debug_off", 20261309, 24, 8, {**_BULK, "config_use_debugTracers": False}),
    # active tracers only (activeTracersOnlyIn): the debug group is skipped
    ("debug_active_only", 20261310, 24, 8, {**_DEBUG_ALL, "oracle_active_tracers_only": True}),
)
N_DEBUG = 3


def make_case(name: str, seed: int, n_cells: int, n_levels: int, overrides: dict, precision: str = "r4") -> dict:
    """:func:`~woof.verify.mpas_ocean_tend_tracer_oracle.make_case`'s case, then
    the debug tracers, swForcing and the packages' fields from ``seed + 1``."""
    case = _base.make_case(name, seed, n_cells, n_levels, {**CONFIG, **overrides}, precision)
    rs = np.random.RandomState(seed + 1)
    real = PRECISIONS[precision]
    nc, nl = n_cells, n_levels
    case["dims"]["nTracersDebug"] = N_DEBUG
    pools = case["pools"]

    def uniform(lo, hi, shp):
        return lo + (hi - lo) * rs.random_sample(shp)

    def put(pool, field, value):
        pools.setdefault(pool, {})[field] = np.asarray(value).astype(real)

    shape = {"T": 2, "TD": N_DEBUG}
    put("tracers", "debugTracers", uniform(0.0, 1.0, (nc + 1, nl, N_DEBUG)))
    put("tracersTend", "debugTracersTend", uniform(-1.0e-5, 1.0e-5, (nc + 1, nl, N_DEBUG)))
    for suffix in ("SurfaceFlux", "SurfaceFluxRunoff", "SurfaceFluxRemoved"):
        put("tracersSurfaceFlux", "debugTracers" + suffix, uniform(-1.0e-6, 1.0e-6, (nc + 1, N_DEBUG)))
    put("swForcing", "chlorophyllData", uniform(0.01, 3.0, nc + 1))
    put("swForcing", "zenithAngle", uniform(0.0, 1.4, nc + 1))
    # the cloud ratio, 1 - shortWaveHeatFlux/clearSkyRadiation, either side of
    # 0.1 and clamped (a zero clear sky gives a ratio below zero)
    clear = uniform(20.0, 600.0, nc + 1)
    clear[rs.random_sample(nc + 1) < 0.1] = 0.0
    put("swForcing", "clearSkyRadiation", clear)
    for group, dim in GROUPS:
        nt = shape[dim]
        active = group == "activeTracers"
        put("tracersSurfaceRestoringFields", group + "PistonVelocity", uniform(0.0, 5.0e-5, (nc + 1, nt)))
        value = uniform(0.0, 1.0, (nc + 1, nt))
        if active:
            value[:, 0] = uniform(-1.0, 28.0, nc + 1)
            # the monthly restoring's clipped climatology-less-SSS difference
            value[:, 1] = uniform(-2.0, 2.0, nc + 1)
        put("tracersSurfaceRestoringFields", group + "SurfaceRestoringValue", value)
        put("tracersInteriorRestoringFields", group + "InteriorRestoringRate", uniform(0.0, 2.0e-6, (nc + 1, nl, nt)))
        interior = uniform(0.0, 1.0, (nc + 1, nl, nt))
        if active:
            interior[:, :, 0] = uniform(0.0, 28.0, (nc + 1, nl))
            interior[:, :, 1] = uniform(33.0, 37.0, (nc + 1, nl))
        put("tracersInteriorRestoringFields", group + "InteriorRestoringValue", interior)
        # rates in s^-1 of every size, so v8.4.2's exp(-rate) is far from 1 for some
        put("tracersExponentialDecayFields", group + "ExponentialDecayRate",
            np.array([1.0e-9, 0.75, 2.5][:nt]) * uniform(0.5, 1.5, nt))
        put("tracersIdealAgeFields", group + "IdealAgeMask", (rs.random_sample((nc + 1, nt)) < 0.6).astype(float))
        put("tracersTTDFields", group + "TTDMask", (rs.random_sample((nc + 1, nt)) < 0.5).astype(float))
    return case


def cases(precision: str = "r4") -> list[dict]:
    return [make_case(*row, precision=precision) for row in CASES]


def input_bytes(case: dict) -> bytes:
    return _stream.input_bytes(FIELDS, case)


def input_digest(case: dict) -> str:
    return hashlib.sha256(input_bytes(case)).hexdigest()


def read_outputs(raw: bytes, case: dict) -> dict[str, np.ndarray]:
    return _stream.read_outputs(FIELDS, raw, case)


word_mismatches = _stream.word_mismatches


def load_fixture(precision: str) -> dict[str, dict[str, np.ndarray]]:
    return _tend.load_fixture(precision, FIXTURE_DIR)


def exact_configs(case: dict) -> dict:
    """The case's configs with exact mode as the fallback (the oracle is v8.4.2's words);
    a mode or correction key the case sets itself wins. Not part of the input bytes."""
    return {"config_physics_mode": "exact", **case["config"]}


def run_gpu(case: dict) -> dict[str, np.ndarray]:
    """Run woof.hex.mpas_ocean.tend_tracer_v842 on ``case`` as run_tend_tracer.F90 drives the Fortran."""
    import cupy as cp
    from woof.hex.mpas_ocean import tend_tracer_v842 as tt

    dev = _stream.on_device(FIELDS, case)
    forcing = dict(dev["forcing"])
    for pool in SUBPOOLS:
        forcing.update(dev[pool])
    tt.tend_tracer(dt=case["dt"], mesh=dev["mesh"], state=dev["state"], tracers=dev["tracers"],
                   tracers_tend=dev["tracersTend"], tracers_surface_flux=dev["tracersSurfaceFlux"],
                   diagnostics=dev["diagnostics"], forcing=forcing, configs=exact_configs(case),
                   tracers_level1=dev["tracers"], sw_forcing=dev["swForcing"],
                   active_only=bool(case["config"]["oracle_active_tracers_only"]))
    return {f"{pool}/{name}": cp.asnumpy(dev[pool][name]) for pool, name, kind, _ in FIELDS
            if kind in (_stream.REAL, _stream.INT) and dev[pool][name] is not None}


def measure(precision: str, reference: dict | None = None) -> dict[str, dict[str, int]]:
    reference = load_fixture(precision) if reference is None else reference
    return measure_report(cases(precision), run_gpu, word_mismatches, reference)
