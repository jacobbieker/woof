"""Reading backgrounds and analysis increments, writing the analysis and its ``increment.nc``.

* :func:`read_background` reads the MPAS fields :func:`.varchange.add_increment` needs from an
  MPAS restart/mpasout/init file, promoted to float64 as MPAS-JEDI promotes them.
* :func:`read_analysis_increment` reads an analysis increment in MPAS-JEDI's file form (the
  ``control`` stream: ``temperature``, ``spechum``, ``uReconstructZonal`` ...), keyed by JEDI
  variable name.
* :func:`write_analysis` writes the analysis as a copy of the background file with only the
  fields that changed rewritten, in the background's precision; a zero increment leaves every
  byte of the file as it was.
* :func:`write_bundle_increment` writes analysis minus background in the MPAS IAU form an
  analysis bundle carries (``woof.hex.analysis_bundle.write_increment``, ``u_amb``, ``rho_amb``,
  ``theta_amb``, ``qv_amb`` ...).
"""
from __future__ import annotations

import shutil
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from . import varchange as vc
from .geometry import HexVarGeometry

#: JEDI variable -> MPAS io name (MPAS-JEDI's geovars.yaml / keptvars.yaml)
MPAS_IO_NAMES = {
    vc.T: "temperature", vc.SH: "spechum", vc.UZ: "uReconstructZonal", vc.UM: "uReconstructMeridional",
    vc.PS: "surface_pressure", vc.PSI: "stream_function", vc.CHI: "velocity_potential", vc.RH: "relhum",
    vc.P: "pressure", vc.QV: "qv", vc.TH: "theta", vc.RHO: "dry_air_density",
}
#: the MPAS fields a background must carry for add_increment
BACKGROUND_FIELDS = ("theta", "rho", "qv", "u", "pressure_p", "pressure_base", "surface_pressure",
                     "uReconstructZonal", "uReconstructMeridional")


class IncrementIORefusal(ValueError):
    """A file that does not carry what the variational update needs."""


def _first_record(variable: Any) -> np.ndarray:
    variable.set_auto_mask(False)
    key = tuple(0 if d == "Time" else slice(None) for d in variable.dimensions)
    return np.asarray(variable[key])


def read_fields(path: str | Path, names: Iterable[str], *, optional: Iterable[str] = ()) -> dict[str, np.ndarray]:
    """The first record of each named variable, float64, in file layout without Time."""

    from netCDF4 import Dataset

    out: dict[str, np.ndarray] = {}
    with Dataset(path) as ds:
        for name in names:
            if name not in ds.variables:
                raise IncrementIORefusal(f"{Path(path).name} has no {name}")
            out[name] = _first_record(ds.variables[name]).astype(np.float64)
        for name in optional:
            if name in ds.variables:
                out[name] = _first_record(ds.variables[name]).astype(np.float64)
    return out


def read_background(path: str | Path, *, pressure_base: str | Path | None = None) -> dict[str, np.ndarray]:
    """The MPAS fields of a background, float64.  ``pressure_base`` names another file to take
    it from when ``path`` lacks it (an MPAS restart keeps it in the invariant stream)."""

    names = [n for n in BACKGROUND_FIELDS if n != "pressure_base" or pressure_base is None]
    out = read_fields(path, names, optional=vc.HYDROMETEORS)
    if pressure_base is not None:
        out.update(read_fields(pressure_base, ["pressure_base"]))
    return out


def read_analysis_increment(path: str | Path, variables: Iterable[str] = vc.ANALYSIS_VARIABLES) -> dict[str, np.ndarray]:
    """An increment written by MPAS-JEDI (or :func:`write_analysis_increment`), by JEDI name.

    A variable the file lacks is left out (the update treats it as zero); a file with none of
    ``variables`` is refused."""

    variables = list(variables)
    unknown = [v for v in variables if v not in MPAS_IO_NAMES]
    if unknown:
        raise IncrementIORefusal(f"no MPAS io name is known for {unknown}")
    raw = read_fields(path, [], optional=[MPAS_IO_NAMES[v] for v in variables])
    if not raw:
        raise IncrementIORefusal(f"{Path(path).name} carries none of {[MPAS_IO_NAMES[v] for v in variables]}")
    return {v: raw[MPAS_IO_NAMES[v]] for v in variables if MPAS_IO_NAMES[v] in raw}


def write_analysis_increment(path: str | Path, dx: Mapping[str, np.ndarray], *, n_edges: int | None = None) -> None:
    """An analysis increment in MPAS-JEDI's file form (float64, Time x nCells x nVertLevels)."""

    from netCDF4 import Dataset

    shapes = [np.asarray(v).shape for v in dx.values()]
    n_cells = shapes[0][0]
    n_levels = next((s[1] for s in shapes if len(s) == 2), None)
    with Dataset(path, "w", format="NETCDF3_64BIT_OFFSET") as ds:
        ds.createDimension("Time", None)
        ds.createDimension("nCells", n_cells)
        if n_edges is not None:
            ds.createDimension("nEdges", n_edges)
        if n_levels is not None:
            ds.createDimension("nVertLevels", n_levels)
        for name, value in dx.items():
            value = np.asarray(value, dtype=np.float64)
            dims = ("Time", "nCells") if value.ndim == 1 else ("Time", "nCells", "nVertLevels")
            var = ds.createVariable(MPAS_IO_NAMES[name], "f8", dims)
            var[0] = value


def write_analysis(background: str | Path, analysis: Mapping[str, np.ndarray], out: str | Path) -> list[str]:
    """Copy ``background`` to ``out`` and rewrite the variables of ``analysis`` whose values, in the
    file's own type, differ from the background's.  Returns the names rewritten; with none the
    file is a byte copy of the background."""

    from netCDF4 import Dataset

    out = Path(out)
    changed: dict[str, np.ndarray] = {}
    with Dataset(background) as ds:
        for name, value in analysis.items():
            if name not in ds.variables:
                raise IncrementIORefusal(f"{Path(background).name} has no {name} to update")
            variable = ds.variables[name]
            old = _first_record(variable)
            new = np.asarray(value).astype(variable.dtype)
            if new.shape != old.shape:
                raise IncrementIORefusal(f"{name} is {new.shape}, the background's is {old.shape}")
            if not np.all(np.isfinite(new)):
                raise IncrementIORefusal(f"the analysis {name} carries non-finite values")
            if new.tobytes() != old.tobytes():
                changed[name] = new
    partial = out.with_name(out.name + ".partial")
    shutil.copyfile(background, partial)
    if changed:
        with Dataset(partial, "r+") as ds:
            for name, new in changed.items():
                variable = ds.variables[name]
                key = tuple(0 if d == "Time" else slice(None) for d in variable.dimensions)
                variable.set_auto_mask(False)
                variable[key] = new
    partial.replace(out)
    return sorted(changed)


def write_bundle_increment(analysis: str | Path, background: str | Path, out: str | Path, *,
                           precision: str = "f8") -> dict[str, Any]:
    """analysis minus background as the MPAS IAU ``increment.nc`` of an analysis bundle."""

    from woof.hex.analysis_bundle import write_increment

    return write_increment(analysis, background, out, precision=precision, fields="mpas")


def update_files(geom: HexVarGeometry, background: str | Path, increment: str | Path, analysis_out: str | Path, *,
                 increment_out: str | Path | None = None, mode: str = "correct",
                 pressure_base: str | Path | None = None) -> dict[str, Any]:
    """Background file + MPAS-JEDI-form increment file -> analysis file (+ bundle increment.nc)."""

    if Path(analysis_out).resolve() == Path(background).resolve():
        raise IncrementIORefusal("the analysis would overwrite its background; write it to another path")
    bg = read_background(background, pressure_base=pressure_base)
    dx = read_analysis_increment(increment)
    fields = vc.add_increment(geom, bg, dx, mode=mode)
    written = write_analysis(background, fields, analysis_out)
    receipt: dict[str, Any] = {"analysis": str(analysis_out), "rewritten": written, "mode": mode}
    if increment_out is not None:
        receipt["increment"] = write_bundle_increment(analysis_out, background, increment_out)
    return receipt
