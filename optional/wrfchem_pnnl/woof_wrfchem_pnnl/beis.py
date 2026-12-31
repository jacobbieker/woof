# WOOF-OPTIN: wrfchem_pnnl
"""WRF-Chem's BEIS 3.1.4 biogenic emissions (``bio_emiss_opt = 2``), WRF v4.8.1, on device.

``launch_beis`` runs chem/module_bioemi_beis314.F's ``bio_emissions_beis314`` (when ``compute``) and
add_biogenics' BEIS314 case for the RADM2 rows, one thread per column (``beis.cu``), graded word for word
against the gfortran -O0 oracle (oracle/beis, tests/test_wrfchem_pnnl_beis_parity.py).  The file's ``getpar``
is SMOKE code under MCNC's 2001 copyright notice ("see file COPYRIGHT for conditions of use"; that file is not
in WRF), so the port is kept here rather than in the default build.

The reference emissions are the user's ``wrfbiochemi_d<nn>`` (WRF-Chem's i06 stream: ``SEBIO_*``,
``NOAG_GROW``, ``NOAG_NONGROW``, ``NONONAG``, ``SLAI``), made from BELD land cover outside WRF-Chem; WOOF
neither ships nor fetches it.  The chem driver's glue is woof/core/chem_beis.py.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ._compile import raw_module

KERNEL = Path(__file__).resolve().parent / "beis.cu"
_DEPS = ("glibc_flt32.cuh", "glibc_trig_flt32.cuh")
_MODULES: dict = {}
#: add_biogenics' BEIS314 rows for RADM2 (chem/module_emissions_anthropogenics.F :388-428), the kernel's slot
#: order; ol2 takes ebio_ete (the "RADM only" line).
ROWS = ("iso", "oli", "xyl", "hc3", "olt", "ket", "ald", "hcho", "eth", "ora2", "co", "no", "ol2")
#: The reference emissions read, in the kernel's sebio plane order.
SEBIO = ("SEBIO_ISO", "SEBIO_OLI", "SEBIO_XYL", "SEBIO_HC3", "SEBIO_OLT", "SEBIO_KET", "SEBIO_ALD",
         "SEBIO_HCHO", "SEBIO_ETH", "SEBIO_ORA2", "SEBIO_CO", "SEBIO_ETE")
NOAG = ("NOAG_GROW", "NOAG_NONGROW", "NONONAG")
INPUTS = SEBIO + NOAG + ("SLAI",)
#: calc_zenithb's pi = 3.1415926535590 and dr = pi/180. in binary32.
DR = np.float32(np.float32(3.1415926535590) / np.float32(180.0))


class BeisInputError(ValueError):
    """The BEIS input file is missing, incomplete or for another grid."""


def gmtp(curr_secs: float, gmt: float) -> np.float32:
    """bio_emissions_beis314's hour: ``gmtp = curr_secs/3600._8`` (stored REAL), then
    ``gmtp = mod(gmt+gmtp, 24.)`` in binary32."""
    g = np.float32(np.float64(curr_secs) / 3600.0)
    return np.float32(np.fmod(np.float32(np.float32(gmt) + g), np.float32(24.0)))


def refuse_day(julday: int) -> str | None:
    """growseason stops WRF (wrf_error_fatal 'INVALID JULIAN DAY') for a day outside 1..366.  WRF hands it
    chem_driver's 0-based ijulian, so WRF-Chem with bio_emiss_opt = 2 stops on 1 January."""
    if 1 <= int(julday) <= 366:
        return None
    return (f"bio_emiss_opt = 2 on day {int(julday)} (chem_driver's 0-based ijulian): WRF-Chem 4.8.1's "
            "growseason stops the run there (wrf_error_fatal 'growseason: INVALID JULIAN DAY'; it is 1 "
            "January), so BEIS has no WRF result for it")


def read_input(path, ny: int, nx: int) -> dict:
    """``sebio`` (12, ny, nx), ``noag`` (3, ny, nx) and ``slai`` (ny, nx), float32 host arrays."""
    from netCDF4 import Dataset
    from woof.io.netcdf_serialization import NETCDF4_IO_LOCK

    path = Path(path)
    if not path.is_file():
        raise BeisInputError(f"bio_emiss_opt = 2: BEIS input {path} does not exist")
    fields = {}
    with NETCDF4_IO_LOCK, Dataset(path) as ds:
        for name in INPUTS:
            if name not in ds.variables:
                raise BeisInputError(f"{path} has no {name}")
            values = np.asarray(ds.variables[name][:], dtype=np.float32)
            if values.ndim == 3:
                if values.shape[0] != 1:
                    raise BeisInputError(f"{path}: {name} has {values.shape[0]} times; WRF reads one")
                values = values[0]
            if values.shape != (ny, nx):
                raise BeisInputError(f"{path}: {name} is {values.shape}, the run's grid needs {(ny, nx)}: "
                                     "the file was made for another domain")
            if not np.all(np.isfinite(values)):
                raise BeisInputError(f"{path}: {name} holds non-finite values")
            fields[name] = values
    return {"sebio": np.ascontiguousarray(np.stack([fields[n] for n in SEBIO])),
            "noag": np.ascontiguousarray(np.stack([fields[n] for n in NOAG])),
            "slai": np.ascontiguousarray(fields["SLAI"])}


def _source() -> str:
    kernels = Path(__import__("woof.core.kernels", fromlist=["x"]).__file__).parent
    return ("\n".join((kernels / dep).read_text(encoding="utf-8") for dep in _DEPS) + "\n"
            + KERNEL.read_text(encoding="utf-8"))


def _module():
    if "m" not in _MODULES:
        _MODULES["m"] = raw_module(_source(), ("-std=c++17", "--fmad=false"))
    return _MODULES["m"]


def launch_beis(rows, ebio, *, inputs, t1, p1, gsw, xlat, xlong, rho1, dz1, julday, gmtp_hours, dtstep,
                compute: bool):
    """One chem step of BEIS, in place.  rows: the chem rows of :data:`ROWS` (float32 (nz, ny, nx); level 0
    only is touched).  ebio: float32 (len(ROWS), ny, nx) mol km-2 hr-1, rewritten when ``compute``.
    inputs: device arrays of :func:`read_input`.  The planes are float32 (ny, nx), level 0 where 3-D."""
    import cupy as cp

    if len(rows) != len(ROWS):
        raise ValueError(f"BEIS needs the {len(ROWS)} rows {ROWS}")
    nz, ny, nx = rows[0].shape
    for i, a in enumerate(rows):
        if a.dtype != cp.float32 or a.shape != (nz, ny, nx) or not a.flags.c_contiguous:
            raise ValueError(f"row {ROWS[i]} must be C-contiguous float32 ({nz}, {ny}, {nx})")
    if ebio.dtype != cp.float32 or ebio.shape != (len(ROWS), ny, nx) or not ebio.flags.c_contiguous:
        raise ValueError(f"ebio must be C-contiguous float32 ({len(ROWS)}, {ny}, {nx})")
    planes = {"t1": t1, "p1": p1, "gsw": gsw, "xlat": xlat, "xlong": xlong, "rho1": rho1, "dz1": dz1}
    for name, a in planes.items():
        if a.dtype != cp.float32 or a.shape != (ny, nx) or not a.flags.c_contiguous:
            raise ValueError(f"{name} must be C-contiguous float32 ({ny}, {nx})")
    if compute:
        why = refuse_day(julday)
        if why:
            raise ValueError(why)
    ptrs = cp.asarray(np.array([a.data.ptr for a in rows], dtype=np.uint64))
    ncol = ny * nx
    threads = 128
    _module().get_function("beis_column")(
        ((ncol + threads - 1) // threads,), (threads,),
        (ptrs, ebio, t1, p1, gsw, xlat, xlong, inputs["slai"], inputs["sebio"], inputs["noag"], rho1, dz1,
         np.int32(bool(compute)), np.int32(int(julday)), np.float32(gmtp_hours), DR, np.float32(dtstep),
         np.int64(ncol)))
