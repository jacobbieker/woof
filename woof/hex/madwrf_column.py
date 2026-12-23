"""WRF-Solar's MAD-WRF on the hex column route (``--physics madwrf_opt=...``).

The column route hands WOOF's physics driver one column per cell, so MAD-WRF
runs there with the WRF route's own code (woof.core.madwrf,
woof.core.madwrf_runtime, woof.core.madwrf_contract):

* ``madwrf_opt = 1`` is WRF's "advect/diffuse hydrometeors" (Registry.EM_COMMON
  :2677): MAD-WRF's passive microphysics ``mp_physics = 96``, whose scheme CASE
  is empty.  WRF adds nothing else for it; check_a_mundo requires
  ``mp_physics = 96`` and ``use_mp_re = 0`` (share/module_check_a_mundo.F
  :375-378), and the engine's validate_madwrf says so by name.
* ``madwrf_opt = 2`` adds the three hydrometeor tracers ``tr_qc``, ``tr_qi`` and
  ``tr_qs`` (Registry.EM_COMMON:3072).  The engine's allocator puts them in the
  run's species row, so hex transports them as it transports every species
  and the physics driver mixes them after the PBL under ``tracer_pblmix = 1``
  (WRF's default).  They start equal to the starting qc, qi and qs, which is
  real.exe's ``Init_madwrf_tracers`` (module_initialize_real.F:4868-4873): on
  the init the door augments with the run's species
  (:func:`initialize_init_tracers`), or, for a block whose init carries no
  tracers, on the forecast's first scalar block (:func:`initialize_tracers`).
  The column seam calls the WRF route's
  ``Cloud_tracer_nudge`` before each step's microphysics
  (woof.core.mpas_column_suite, the same call dycore.py makes).

Refused by name (:func:`refusals`): ``madwrf_cldinit = 1`` (real.exe's cloud
initialization on the init's columns, which the column route's physics never
sees: its engine state is built on placeholder columns), and ``madwrf_opt = 2``
on a limited-area mesh (the column seam would nudge the specified rings that
WRF's kernel skips, and WRF's boundary treatment of the undriven tracers is not
ported), or off CUDA (the nudge is the WRF route's NVRTC kernel).
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from woof.core.madwrf_contract import TRACER_PAIRS


def _setting(physics: Mapping[str, Any] | None, name: str) -> int:
    return int((physics or {}).get(name, 0) or 0)


def refusals(physics: Mapping[str, Any] | None, *, limited_area: bool,
             device: str | None = None) -> list[tuple[str, Any, str, str]]:
    """``(knob, value, reason, follow_up)`` for each MAD-WRF request this run cannot honour."""

    found: list[tuple[str, Any, str, str]] = []
    if _setting(physics, "madwrf_cldinit"):
        found.append((
            "madwrf_cldinit", 1,
            "WRF's MAD-WRF cloud initialization (module_madwrf.F Init_madwrf_clouds) is a real.exe step on the "
            "initial columns, reading metgrid's CLDMASK/BRTEMP/CLDTOPZ/CLDBASEZ where present; the column route's "
            "engine physics is built on placeholder columns before the first step, so it would run on no real "
            "column and be recorded and never applied",
            "madwrf_cldinit=0, or a WRF domain for the cloud initialization"))
    if _setting(physics, "madwrf_opt") == 2:
        if limited_area:
            found.append((
                "madwrf_opt", 2,
                "on a limited-area mesh the column seam would nudge qc, qi and qs in the specified rings, which "
                "WRF's Cloud_tracer_nudge skips (its spec_zone), and WRF's boundary treatment of the undriven "
                "tr_qc/tr_qi/tr_qs is not ported to the mesh",
                "a global mesh for madwrf_opt=2, or madwrf_opt=1 / mp_physics=96 on this one"))
        if device is not None and device != "cuda":
            found.append((
                "madwrf_opt", 2,
                f"the nudge is the WRF route's CUDA kernel (kernels/madwrf.cu, compiled by NVRTC with no flush to "
                f"zero), and this run's device is {device}",
                "a CUDA card for madwrf_opt=2"))
    return found


def initialize_tracers(state: Any, scalar_names: Sequence[str],
                       physics: Mapping[str, Any] | None,
                       source_names: Sequence[str] = ()) -> dict[str, Any]:
    """Set ``tr_qc/tr_qi/tr_qs`` to the starting qc/qi/qs (real.exe's Init_madwrf_tracers), in place.

    ``state.scalars`` is the host ``(species, level, cell)`` FP32 block in ``scalar_names`` order.  A tracer the
    init itself carried (``source_names``) is kept, as the WRF route keeps a wrfinput's own tracers.  Returns the
    receipt entry, empty when madwrf_opt is not 2.
    """

    if _setting(physics, "madwrf_opt") != 2:
        return {}
    names = tuple(scalar_names)
    missing = [name for pair in TRACER_PAIRS for name in pair if name not in names]
    if missing:
        raise ValueError(f"madwrf_opt=2 needs {missing} in the species row {list(names)}")
    block = state.scalars
    if not isinstance(block, np.ndarray) or block.dtype != np.float32 or block.shape[0] != len(names):
        raise TypeError("the initial scalar block must be a host FP32 (species, level, cell) array in row order")
    copied, kept = [], []
    for water, tracer in TRACER_PAIRS:
        if tracer in source_names:
            kept.append(tracer)
            if not block[names.index(tracer)].any() and block[names.index(water)].any():
                import warnings
                warnings.warn(
                    f"madwrf_opt=2: the init carries {tracer} at zero everywhere while {water} is not; the nudge "
                    f"will relax {water} toward zero for madwrf_dt_nudge minutes.  An init augmented by a run "
                    "without madwrf_opt=2 holds such tracers; re-augment it with madwrf_opt=2", RuntimeWarning,
                    stacklevel=2)
            continue
        block[names.index(tracer)] = block[names.index(water)]
        copied.append(tracer)
    return {"madwrf_tracers": {"set_from_waters": copied, "kept_from_init": kept,
                               "rule": "Init_madwrf_tracers (module_initialize_real.F:4868-4873)"}}


def initialize_init_tracers(path: Any, created: Sequence[str]) -> dict[str, Any]:
    """Real.exe's Init_madwrf_tracers on an init the door has just augmented, in place.

    ``created`` is the augmentation's ``species_created``: a tracer it created holds the allocation zero and is
    set equal to its water here (module_initialize_real.F:4868-4873); one the init already carried is kept.
    """

    from netCDF4 import Dataset

    from .netcdf_lock import NETCDF

    copied = []
    with NETCDF, Dataset(path, "a") as dataset:
        for water, tracer in TRACER_PAIRS:
            if tracer not in created:
                continue
            if water not in dataset.variables or tracer not in dataset.variables:
                raise ValueError(f"madwrf_opt=2: {path} must carry {water} and {tracer} to start the tracer")
            source, target = dataset.variables[water], dataset.variables[tracer]
            if source.shape != target.shape:
                raise ValueError(f"madwrf_opt=2: {water} {source.shape} and {tracer} {target.shape} differ in shape")
            target[...] = source[...]
            copied.append(tracer)
    return {"set_from_waters": copied, "kept_from_init": [t for _, t in TRACER_PAIRS if t not in copied],
            "rule": "Init_madwrf_tracers (module_initialize_real.F:4868-4873)"}
