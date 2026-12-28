"""CMAQ's gas chemistry: rate constants and the Euler backward iterative solver, one grid point per thread.

A mechanism is a generated kernel header plus a table (tools/chem_cmaq/transcribe_ebi.py); solver and driver
(kernels/ebi.cu) are shared.  Source: US EPA CMAQ, branch MPAS_CMAQ, CCTM/src/gas/ebi_* and MECHS (MIT licence,
licenses/LICENSE-CMAQ-MIT.txt).  Binary64, every operation rounded on its own, word for word gfortran -O0's.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MECHANISMS = ("cracmm2",)
#: ICL/fixed/const/CONST.EXT, REAL(4).
MWAIR, MWWAT, STDATMPA = np.float32(28.9628), np.float32(18.0153), np.float32(101325.0)
#: hrdata's DELTAT, min: the longest solver step.
MAX_STEP_MIN = 2.5
#: Points a launch works on; the workspace takes 8 bytes per state value and point (16 KB in CRACMM2).
BATCH = 32768


@dataclass(frozen=True)
class Mechanism:
    """One gas mechanism's table.  ``species``: solver order; ``particle``: carried in ug m-3, not ppm."""
    folder: str
    name: str
    species: tuple
    molar_mass: tuple
    particle: tuple
    reactions: int
    photolysis: tuple
    surface: tuple

    @property
    def state(self):
        """Values of workspace per point."""
        return 5 * len(self.species) + 2 * self.reactions


@lru_cache(maxsize=None)
def mechanism(folder="cracmm2"):
    if folder not in MECHANISMS:
        raise ValueError(f"CMAQ mechanism {folder!r} is not carried; choose from {', '.join(MECHANISMS)}")
    raw = json.loads((HERE / "data" / f"{folder}.json").read_text())
    return Mechanism(folder, **{k: tuple(v) if isinstance(v, list) else v for k, v in raw.items()})


def kernel_source(folder="cracmm2"):
    kernels = HERE.parent / "core" / "kernels"
    return "\n".join(p.read_text() for p in (
        kernels / "glibc_flt64.cuh", HERE / "kernels" / "ebi_support.cuh",
        HERE / "kernels" / f"mech_{folder}.cuh", HERE / "kernels" / "ebi.cu"))


@lru_cache(maxsize=None)
def _kernel(folder):
    import cupy as cp
    return cp.RawModule(code=kernel_source(folder), options=("--std=c++17", "--fmad=false")).get_function("cmaq_gas")


def solver_steps(seconds):
    """(number of solver steps, their length in minutes) for one chemistry step of whole seconds (hrdriver.F)."""
    if seconds != int(seconds) or seconds <= 0:
        raise ValueError("CMAQ's chemistry step is a positive whole number of seconds")
    seconds = int(seconds)
    minutes, longest = seconds / 60.0, int(MAX_STEP_MIN * 60.0 + 0.1)
    n = 2 if longest >= seconds else -(-seconds // longest)
    return n, (0.5 * minutes if longest >= seconds else minutes / n)


def conversions(mech):
    """REAL(4) factors ug m-3 -> ppm (over density) and back, hrinit.F, for every species."""
    mass = np.asarray(mech.molar_mass, np.float32).astype(np.float64)
    forward = (np.float64(np.float32(1.0e-3) * MWAIR) / mass).astype(np.float32)
    return forward, (np.float64(np.float32(1.0e3) / MWAIR) * mass).astype(np.float32)


def step(mech, rows, *, temperature, pressure, qv, density, water, ice, photolysis, surface, seconds,
         keep_clock=True, batch=BATCH):
    """Advance ``rows`` (one float32 (nz, ncol) array per species, solver order) by ``seconds``, in place.

    ``water`` and ``ice``: open sea plus surf zone and sea-ice fractions per column.  ``photolysis`` (min-1) and
    ``surface`` (min-1): (rates, nz, ncol) in the mechanism's order.  ``keep_clock=False`` is the source's
    handling of a failed substep (kernels/ebi.cu, cmaq_solve).  Returns the iterations per point."""
    import cupy as cp
    shape = temperature.shape
    points, columns = int(np.prod(shape)), shape[-1]
    if len(rows) != len(mech.species):
        raise ValueError(f"{mech.name} has {len(mech.species)} species, got {len(rows)} rows")
    for label, a, want in (("pressure", pressure, shape), ("qv", qv, shape), ("density", density, shape),
                           ("water", water, (columns,)), ("ice", ice, (columns,)),
                           ("photolysis", photolysis, (len(mech.photolysis), *shape)),
                           ("surface", surface, (len(mech.surface), *shape)),
                           ("temperature", temperature, shape),
                           *(("species " + n, r, shape) for n, r in zip(mech.species, rows))):
        if a.shape != want or a.dtype != np.float32 or not a.flags.c_contiguous:
            raise ValueError(f"{label} must be a contiguous float32 array of shape {want}")
    n_steps, minutes = solver_steps(seconds)
    forward, reverse = conversions(mech)
    table = cp.asarray(np.array([r.data.ptr for r in rows], dtype=np.uint64))
    particle = cp.asarray(np.asarray(mech.particle, np.int32))
    forward, reverse = cp.asarray(forward), cp.asarray(reverse)
    batch = min(int(batch), points)
    state = cp.empty(batch * mech.state, cp.float64)
    iterations = cp.zeros(shape, cp.int32)
    kernel = _kernel(mech.folder)
    vapour = np.float32(np.float32(np.float32(1.0e6) * MWAIR) / MWWAT)
    pa_to_atm = np.float64(np.float32(1.0) / STDATMPA)
    for first in range(0, points, batch):
        count = min(batch, points - first)
        kernel((-(-count // 64),), (64,), (
            table, particle, forward, reverse, temperature, pressure, qv, density, water, ice, photolysis, surface,
            vapour, pa_to_atm, np.int32(n_steps), np.float64(minutes), np.int32(bool(keep_clock)),
            np.int64(points), np.int32(columns), np.int64(first), np.int32(count), np.int32(batch), state, iterations))
    failed = int((iterations < 0).sum())
    if failed:
        raise RuntimeError(f"CMAQ's gas solver did not converge at {failed} of {points} points (hrsolver.F stops here)")
    return iterations
