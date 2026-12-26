"""GOCART background oxidants from WRF-Chem's own input file (opt-in).

WRF-Chem's GOCART sulfur reads three prescribed oxidants, ``backg_oh``,
``backg_h2o2`` and ``backg_no3`` (volume mixing ratios, Registry/
registry.chem:688-690, ``i08r``).  WRF-Chem's own route to them:

1. prep_chem_sources (``use_gocart_bg = 1``) takes ONE month of the
   monthly mean OH/H2O2/NO3 it is pointed at (``gocart_bg/gmi_2006<MM>.nc``,
   src/gocart_background.f90), puts it on the WRF mass grid horizontally
   and writes ``<prefix>-gocartBG.bin`` (src/wrf_fim_utils.f90), which the
   user links as ``wrf_gocart_backg``.  Its records, Fortran unformatted
   on the staggered extent ``ide x jde``: DMS, EROD(3), ``lev(55)``,
   H2O2(55), OH(55), NO3(55).  There is no time interpolation between
   months anywhere on this route: the month is prep_chem_sources' date's.
2. convert_emiss.exe reads it (chem/convert_emiss.F:378-460) and carries
   the three fields onto the WRF levels (:497-602): linear in
   ``log10(p)``, with the source levels at ``lev * 1023 hPa`` and the
   target an idealised base-state pressure ``znu*(p_surf - p_top) + p_top``
   with ``p_surf = p00*exp(-t00/a + sqrt((t00/a)**2 - 2 g ht/(a r_d)))``,
   ``t00 = 290`` and ``a = 50`` hard-wired.  It writes
   ``wrfchemi_gocart_bg_d<nn>``.
3. real.exe reads that file once into wrfinput (main/real_em.F:542-546,
   :572-576, med_read_wrf_chem_gocart_bg) and wrf.exe carries the fields
   unchanged (restart included); nothing re-reads or interpolates them in
   time.

This module reads either file from the source's user directory
(``<chem source cache>/wrf-gocart-bg/``, as CAMS-REG-ANT's files are
found): ``wrfchemi_gocart_bg_d01`` (step 2's output, copied as is when its
levels are the run's) or ``wrf_gocart_backg`` / ``*-gocartBG.bin`` (step 1's
output, carried onto the run's levels by step 2's arithmetic, float32 and
glibc 2.39's log10f/expf/powf word for word).  It fills the three rows on
the start frame only.  The data are the user's: WOOF neither ships nor
fetches them.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

__all__ = ["SOURCE", "GocartBgError", "find_file", "read_prep_chem", "dms_field",
           "convert_emiss_levels", "read_wrfchemi", "oxidant_fields",
           "fill_initial", "serves", "file_digest"]

#: The source row's name (woof/data/chem/sources/wrf-gocart-bg.json).
SOURCE = "wrf-gocart-bg"
#: The source row's ``format``.
FORMAT = "wrf_gocart_bg"
#: convert_emiss.F:87, the GOCART level count it reads.
IKLEV = 55
#: The file's species and the row field names they fill.
FIELDS = ("OH", "H2O2", "NO3")
#: convert_emiss.F:509-510 (t00, a) and share/module_model_constants.F
#: (g, r_d), all REAL(4).
_T00 = np.float32(290.0)
_A = np.float32(50.0)
_G = np.float32(9.81)
_R_D = np.float32(287.0)
_HPA_SURFACE = np.float32(1023.0)
_TO_HPA = np.float32(0.01)
_PREP_NAMES = ("wrf_gocart_backg",)
_PREP_GLOB = "*-gocartBG.bin"
_WRF_NAME = "wrfchemi_gocart_bg_d01"


class GocartBgError(ValueError):
    """The GOCART background file cannot fill the oxidant rows as asked."""


def serves(source_row) -> bool:
    """Whether a source row is this reader's (a user file, not a data store)."""
    return getattr(source_row, "format", None) == FORMAT


def find_file(directory: Path | None = None) -> Path:
    """The one GOCART background file in the source's user directory."""
    if directory is None:
        from woof.chem_emission_frames import source_cache_dir
        directory = source_cache_dir(SOURCE)
    directory = Path(directory)
    found = [directory / name for name in (*_PREP_NAMES, _WRF_NAME)
             if (directory / name).is_file()]
    found += sorted(p for p in directory.glob(_PREP_GLOB) if p.is_file())
    if not found:
        raise GocartBgError(
            f"chem source {SOURCE!r} is enabled and {directory} holds no "
            f"GOCART background file: put prep_chem_sources' "
            f"<prefix>-gocartBG.bin (or the {_WRF_NAME} convert_emiss.exe "
            "wrote from it) there; WOOF does not ship or download these data")
    if len(found) > 1:
        raise GocartBgError(
            f"{directory} holds {len(found)} GOCART background files "
            f"{[p.name for p in found]}; which one the run means cannot be "
            "told, so keep exactly one")
    return found[0]


def file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _records(blob: bytes) -> tuple[list[bytes], str]:
    """Fortran sequential records with 4-byte markers, either byte order."""
    for order in (">", "<"):
        out, at = [], 0
        try:
            while at < len(blob):
                head = int(np.frombuffer(blob, f"{order}i4", 1, at)[0])
                end = at + 4 + head
                if head < 0 or end + 4 > len(blob):
                    raise ValueError
                tail = int(np.frombuffer(blob, f"{order}i4", 1, end)[0])
                if tail != head:
                    raise ValueError
                out.append(blob[at + 4:end])
                at = end + 4
        except ValueError:
            continue
        if out:
            return out, order
    raise GocartBgError("the GOCART background file is not a Fortran "
                        "unformatted sequential file with 4-byte record "
                        "markers (prep_chem_sources' -gocartBG.bin)")


def read_prep_chem(path: Path, nx: int, ny: int) -> dict:
    """prep_chem_sources' ``-gocartBG.bin`` for a grid of ``nx x ny`` mass
    points: ``lev`` (55,) and OH/H2O2/NO3 as ``(55, ny + 1, nx + 1)``
    float32, on WRF's staggered extent as convert_emiss reads them."""
    records, order = _records(Path(path).read_bytes())
    plane = (nx + 1) * (ny + 1)
    sizes = [plane, 3 * plane, IKLEV, IKLEV * plane, IKLEV * plane,
             IKLEV * plane]
    got = [len(r) // 4 for r in records]
    if len(records) != 6 or got != sizes:
        raise GocartBgError(
            f"{path}: records of {got} words, but a {nx} x {ny} domain "
            f"needs {sizes} (DMS, EROD, lev, H2O2, OH, NO3 on the "
            f"staggered {nx + 1} x {ny + 1} extent, {IKLEV} levels, as "
            "convert_emiss.F reads them): the file was made for another "
            "domain or level count")
    kind = f"{order}f4"
    lev = np.frombuffer(records[2], kind).astype(np.float32)
    shape = (IKLEV, ny + 1, nx + 1)
    fields = {name: np.frombuffer(records[3 + i], kind).astype(
        np.float32).reshape(shape) for i, name in enumerate(("H2O2", "OH", "NO3"))}
    for name, values in (("lev", lev), *fields.items()):
        if not np.all(np.isfinite(values)):
            raise GocartBgError(f"{path}: {name} holds non-finite values")
    if not np.all(lev > 0):
        raise GocartBgError(f"{path}: lev must be positive sigma values; "
                            "log10 of the rest is undefined")
    return {"lev": lev, "byte_order": "big" if order == ">" else "little",
            **fields}


def _surface_pressure(ht, p00):
    """convert_emiss.F:516 ``p00*EXP(-t00/a + ((t00/a)**2 -
    2.*g*ht/a/r_d)**0.5)`` in REAL(4), glibc's expf and powf."""
    from woof.core.noahmp_libm import expf_array, powf
    ratio = np.float32(_T00 / _A)
    ht = np.asarray(ht, np.float32)
    inner = (ratio * ratio) - (((np.float32(2.0) * _G) * ht) / _A) / _R_D
    flat = inner.reshape(-1)
    root = np.empty_like(flat)
    for index, value in enumerate(flat):
        root[index] = powf(value, np.float32(0.5))
    exponent = (-ratio) + root.reshape(inner.shape)
    return np.float32(p00) * expf_array(exponent)


def convert_emiss_levels(native: dict, ht, znu, p_top, *, p00=100000.0):
    """OH/H2O2/NO3 on the run's half levels, as convert_emiss.F:497-602.

    ``native`` is :func:`read_prep_chem`'s; ``ht`` the (ny, nx) terrain,
    ``znu`` the (nz,) half-level eta, ``p_top`` WRF's p_top_requested and
    ``p00`` its base_pres (both Pa).  Returns ``({name: (nz, ny, nx)},
    pb)``.  WRF picks the bracket ``kbot = max(1, kg-1)``,
    ``ktop = max(min(kg, 54), 2)`` from the lowest of GOCART levels 1..54
    at or above the target; a target above level 54 matches none, and WRF
    then reuses whatever bracket the previous point left (undefined at the
    first), so it is refused here rather than guessed.
    """
    from woof.core.noahmp_libm import log10f_array
    ht = np.asarray(ht, np.float32)
    znu = np.asarray(znu, np.float32)
    ny, nx = ht.shape
    p_top = np.float32(p_top)
    p_surf = _surface_pressure(ht, p00)
    pb = (znu[:, None, None] * (p_surf - p_top)[None]) + p_top
    lev = native["lev"]
    p_g = log10f_array(lev * _HPA_SURFACE)
    target = log10f_array(_TO_HPA * pb)
    above = p_g[None, None, None, :IKLEV - 1] <= target[..., None]
    if not bool(np.all(above.any(axis=-1))):
        k, j, i = np.argwhere(~above.any(axis=-1))[0]
        raise GocartBgError(
            f"level {k + 1} of column ({i + 1}, {j + 1}) is above GOCART "
            f"level {IKLEV - 1} (pb {float(pb[k, j, i]):.1f} Pa): "
            "convert_emiss.F has no bracket there and reuses a stale one")
    kg = np.argmax(above, axis=-1) + 1            # Fortran's kg, 1-based
    kbot = np.maximum(1, kg - 1) - 1
    ktop = np.maximum(np.minimum(kg, IKLEV - 1), 2) - 1
    jj, ii = np.meshgrid(np.arange(ny), np.arange(nx), indexing="ij")
    out = {}
    for name in FIELDS:
        column = native[name][:, :ny, :nx]       # mass points of ids:ide
        low = column[kbot, jj[None], ii[None]]
        high = column[ktop, jj[None], ii[None]]
        fac = (high - low) / (p_g[ktop] - p_g[kbot])
        values = low + fac * (target - p_g[kbot])
        if not np.all(np.isfinite(values)):
            raise GocartBgError(f"{name} is not finite on the model levels "
                                "(two equal GOCART levels bracket a target)")
        out[name] = values.astype(np.float32)
    return out, pb.astype(np.float32)


def read_wrfchemi(path: Path, nz: int, ny: int, nx: int) -> dict:
    """``BACKG_OH/H2O2/NO3`` from ``wrfchemi_gocart_bg_d<nn>`` (already on
    the WRF levels; real.exe copies them as they are)."""
    from netCDF4 import Dataset
    from woof.io.netcdf_serialization import NETCDF4_IO_LOCK
    out = {}
    with NETCDF4_IO_LOCK, Dataset(path) as ds:
        for name in FIELDS:
            key = f"BACKG_{name}"
            if key not in ds.variables:
                raise GocartBgError(f"{path} has no {key}")
            values = np.asarray(ds.variables[key][:], dtype=np.float32)
            if values.ndim == 4:
                if values.shape[0] != 1:
                    raise GocartBgError(
                        f"{path}: {key} has {values.shape[0]} times; "
                        "convert_emiss writes one")
                values = values[0]
            if values.shape != (nz, ny, nx):
                raise GocartBgError(
                    f"{path}: {key} is {values.shape}, the run's grid is "
                    f"{(nz, ny, nx)}: the file was made for another domain "
                    "or levels; use prep_chem_sources' -gocartBG.bin instead, "
                    "which WOOF carries onto the run's levels")
            if not np.all(np.isfinite(values)):
                raise GocartBgError(f"{path}: {key} holds non-finite values")
            out[name] = values
    return out


def dms_field(path: Path, ny: int, nx: int) -> np.ndarray:
    """The seawater DMS concentration ``DMS_0`` (nmol/L), ``(ny, nx)`` float32:
    record 1 of prep_chem_sources' file on the mass points, as
    convert_emiss.F:395-408 copies it (``grid%dms_0(ips:ipe,jps:jpe)``), or
    ``DMS_0`` of ``wrfchemi_gocart_bg_d<nn>``, which real.exe copies."""
    path = Path(path)
    with path.open("rb") as stream:
        magic = stream.read(4)
    if magic[:3] == b"CDF" or magic == b"\x89HDF":
        from netCDF4 import Dataset
        from woof.io.netcdf_serialization import NETCDF4_IO_LOCK
        with NETCDF4_IO_LOCK, Dataset(path) as ds:
            if "DMS_0" not in ds.variables:
                raise GocartBgError(f"{path} has no DMS_0")
            values = np.asarray(ds.variables["DMS_0"][:], dtype=np.float32)
        if values.ndim == 3 and values.shape[0] == 1:
            values = values[0]
        if values.shape != (ny, nx):
            raise GocartBgError(f"{path}: DMS_0 is {values.shape}, the run's "
                                f"grid is {(ny, nx)}")
    else:
        records, order = _records(path.read_bytes())
        plane = (nx + 1) * (ny + 1)
        if not records or len(records[0]) // 4 != plane:
            raise GocartBgError(
                f"{path}: record 1 (DMS) is not the staggered {nx + 1} x "
                f"{ny + 1} extent of this domain")
        values = np.frombuffer(records[0], f"{order}f4").astype(
            np.float32).reshape(ny + 1, nx + 1)[:ny, :nx]
    if not np.all(np.isfinite(values)):
        raise GocartBgError(f"{path}: DMS holds non-finite values")
    return np.ascontiguousarray(values)


def oxidant_fields(path: Path, *, ht, znu, p_top, nz, p00=100000.0):
    """``({OH, H2O2, NO3: (nz, ny, nx) float32}, receipt)`` from either file."""
    path = Path(path)
    ny, nx = np.asarray(ht).shape
    with path.open("rb") as stream:
        magic = stream.read(4)
    receipt = {"source": SOURCE, "file": str(path),
               "sha256": file_digest(path), "time_interpolation": "none"}
    if magic[:3] == b"CDF" or magic == b"\x89HDF":
        fields = read_wrfchemi(path, nz, ny, nx)
        receipt["operator"] = "wrfchemi_gocart_bg copied (real.exe)"
    else:
        native = read_prep_chem(path, nx, ny)
        if np.asarray(znu).shape != (nz,):
            raise GocartBgError(f"znu has {np.asarray(znu).shape}, not ({nz},)")
        fields, _pb = convert_emiss_levels(native, ht, znu, p_top, p00=p00)
        receipt["operator"] = "convert_emiss.F log10(p) interpolation"
        receipt["byte_order"] = native["byte_order"]
    return fields, receipt


def fill_initial(state, cfg, *, source_row, rows, cache_dir=None):
    """Write the rows' fields into ``state`` from the user's file.

    ``rows`` are the active rows whose first enabled initial-frame source is
    this one; each names its file species in its boundary entry's
    ``fields``.  Returns the receipt.
    """
    path = find_file(cache_dir)
    def host(a):
        return np.asarray(a.get() if hasattr(a, "get") else a)

    nz = int(host(state.znu).shape[0])
    fields, receipt = oxidant_fields(
        path, ht=host(state.ht).astype(np.float32),
        znu=host(state.znu).astype(np.float32),
        p_top=np.float32(host(state.p_top)), nz=nz)
    from woof.chem_boundary_remap import _entry
    for row in rows:
        entry = _entry(row, source_row.name)
        if len(entry["fields"]) != 1 or entry["fields"][0] not in fields:
            raise GocartBgError(f"row {row.name!r} names {entry['fields']}; "
                                f"the file carries {list(FIELDS)}")
        destination = getattr(state, row.state_attr)
        xp = (__import__("cupy")
              if type(destination).__module__.split(".")[0] == "cupy" else np)
        destination[...] = xp.asarray(fields[entry["fields"][0]],
                                      dtype=np.float32)
    receipt["rows"] = [row.name for row in rows]
    return receipt
