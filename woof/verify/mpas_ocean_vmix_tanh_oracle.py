"""Cases for the MPAS-Ocean implicit vertical mixing oracle's tanh coefficients
and debug tracers.

The driver is :mod:`woof.verify.mpas_ocean_vmix_oracle`'s
(``tools/mpas_ocean_oracle/run_vmix.F90``: ``mpas_ocn_vmix.F`` and its
coefficient modules, ``mpas_ocn_vmix_coefs_tanh.F`` among them, compiled
verbatim with gfortran -O0 -ffp-contract=off at RKIND 4 and 8; ``tanh`` is the
oracle host's glibc). Its field table extends
:data:`~woof.verify.mpas_ocean_vmix_oracle.FIELDS` with the debug tracers
(``nTracersDebug`` of them) and their surface flux
(``debugTracersSurfaceFlux``, KPP's non-local term under
``config_cvmix_kpp_nonlocal_with_implicit_mix``); the cases are drawn as that
module's, then these fields from a second seed. The fixture is apart
(``tests/data/oracles/mpas_ocean_vmix_tanh``), so the earlier fixture's
streams stay as they are.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from woof.verify import mpas_ocean_stream as _stream
from woof.verify import mpas_ocean_tend_oracle as _tend
from woof.verify import mpas_ocean_vmix_oracle as _base
from woof.verify.mpas_ocean_tend_oracle import PRECISIONS
from woof.verify.measure_common import measure_report

FIXTURE_DIR = (Path(__file__).resolve().parents[2] / "tests" / "data" / "oracles" / "mpas_ocean_vmix_tanh")
CASES_PER_PRECISION = True
REAL = _stream.REAL
DEBUG_FIELDS = (
    ("tracers", "debugTracers", REAL, ("TD", "L", "C1")),
    ("tracersSurfaceFlux", "debugTracersSurfaceFlux", REAL, ("TD", "C1")),
)
FIELDS = _base.FIELDS + DEBUG_FIELDS
#: the Registry's tanh profile (config_max/min_visc_tanh, ..._diff_tanh,
#: config_zMid_tanh, config_zWidth_tanh)
TANH_CONFIG = {
    "config_max_visc_tanh": 2.5e-1, "config_min_visc_tanh": 1.0e-4, "config_max_diff_tanh": 2.5e-2,
    "config_min_diff_tanh": 1.0e-5, "config_zMid_tanh": -100.0, "config_zWidth_tanh": 100.0,
}
_TANH = {"config_use_tanh_visc": True, "config_use_tanh_diff": True}
#: (name, seed, nCells, nVertLevels, config overrides); ``_debug`` puts the debug tracers in the pool
CASES = (
    ("tanh", 20261321, 40, 20, {**_TANH}),
    ("tanh_const_rich_budgets", 20261322, 44, 24,
     {**_TANH, "config_use_const_visc": True, "config_use_const_diff": True, "config_use_rich_visc": True,
      "config_use_rich_diff": True, "config_compute_active_tracer_budgets": True}),
    # a narrow, shallow profile: tanh saturated down the whole column (the minimum)
    ("tanh_visc_only_narrow", 20261323, 36, 16,
     {"config_use_tanh_visc": True, "config_zMid_tanh": -40.0, "config_zWidth_tanh": 15.0,
      "config_max_visc_tanh": 1.0e-1, "config_min_visc_tanh": 1.0e-5}),
    ("tanh_diff_only_redi_debug", 20261324, 36, 12,
     {"config_use_tanh_diff": True, "config_use_standardGM": True, "config_Redi_kappa": 400.0,
      "config_compute_active_tracer_budgets": True, "_debug": True}),
    # the debug tracers mixed with the active ones
    ("const_debug", 20261325, 32, 10,
     {"config_use_const_visc": True, "config_use_const_diff": True, "_debug": True}),
    # KPP's non-local flux in the implicit solve, each group on its own surface flux
    ("tanh_nonlocal_implicit_debug", 20261326, 32, 10,
     {**_TANH, "config_cvmix_kpp_nonlocal_with_implicit_mix": True, "_debug": True}),
    ("tanh_debug_tracers_disabled", 20261327, 24, 8, {**_TANH, "config_disable_tr_vmix": True, "_debug": True}),
)
N_DEBUG = 3


def make_case(name: str, seed: int, n_cells: int, n_levels: int, overrides: dict, precision: str = "r4") -> dict:
    """:func:`~woof.verify.mpas_ocean_vmix_oracle.make_case`'s case with the tanh
    profile's configs, then the debug tracers (absent without ``_debug``) from ``seed + 1``."""
    case = _base.make_case(name, seed, n_cells, n_levels, {**TANH_CONFIG, **overrides}, precision)
    rs = np.random.RandomState(seed + 1)
    real = PRECISIONS[precision]
    nc, nl = n_cells, n_levels
    case["dims"]["nTracersDebug"] = N_DEBUG
    debug = bool(overrides.get("_debug"))
    pools = case["pools"]
    tracers = rs.random_sample((nc + 1, nl, N_DEBUG))
    flux = (rs.random_sample((nc + 1, N_DEBUG)) - 0.5) * 2.0e-5
    pools["tracers"]["debugTracers"] = tracers.astype(real) if debug else None
    pools.setdefault("tracersSurfaceFlux", {})["debugTracersSurfaceFlux"] = flux.astype(real)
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
    return {"config_physics_mode": "exact", **_stream.run_configs(case)}


def run_gpu(case: dict) -> dict[str, np.ndarray]:
    """Run woof.hex.mpas_ocean.vmix_v842 on ``case`` as run_vmix.F90 drives the Fortran."""
    import cupy as cp
    from woof.hex.mpas_ocean import vmix_v842 as vm

    dev = _stream.on_device(FIELDS, case)
    vm.vmix_implicit(dt=case["dt"], mesh=dev["mesh"], state=dev["state"], tracers=dev["tracers"],
                     diagnostics=dev["diagnostics"], configs=exact_configs(case),
                     tracers_surface_flux=dev["tracersSurfaceFlux"])
    return {f"{pool}/{name}": cp.asnumpy(dev[pool][name]) for pool, name, kind, _ in FIELDS
            if kind in (_stream.REAL, _stream.INT) and dev[pool][name] is not None}


def measure(precision: str, reference: dict | None = None) -> dict[str, dict[str, int]]:
    reference = load_fixture(precision) if reference is None else reference
    return measure_report(cases(precision), run_gpu, word_mismatches, reference)
