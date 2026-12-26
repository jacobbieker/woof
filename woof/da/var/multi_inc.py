"""WRFDA's multi-resolution incremental 3D/4D-Var (``multi_inc``, MRI-4DVar) (EXPERIMENTAL).

WRFDA 4.8.1 (and 4.7.1, identical here) splits one outer loop in three
stages (``var/mri4dvar/README.MRI-4DVar``, ``run_mri3d4dvar.csh_pbs``;
Liu et al. 2020, QJRMS):

1. ``multi_inc = 1``, at the model's (high) resolution: the nonlinear run
   over the window and every slot's innovations, written per slot as
   ``gts_omb.NNN.<type>`` (:func:`write_iv`, ``da_write_iv_for_multi_inc``);
   ``da_solve`` returns after ``da_get_innov_vector`` (``da_solve.inc:933-937``)
   and reads no ``be.dat`` (``da_solve.inc:495``).
2. ``multi_inc = 2``, at low resolution: the first guesses thinned
   (:func:`thin`, ``da_thin``) and boundaries remade from them (:func:`bdy`,
   ``da_bdy``); WRFDA computes the innovations against the low-resolution
   run, then replaces them with stage 1's (:func:`read_iv`,
   ``da_read_iv_for_multi_inc``, ``da_get_innov_vector.inc:181-189``).  The
   minimisation (B, TL and AD) is at the low resolution; ``max_ext_its``
   is reset to 1 (``da_solve.inc:659-664``).
3. The low-resolution increment, interpolated bilinearly to the high
   resolution and added to the high-resolution first guess (:func:`bilin`,
   ``da_bilin``): ``an_hires = fg_hires + S (an_lores - fg_lores)``.

The innovation files are WRFDA's formatted ones byte for byte for the types
woof reads (``E22.13`` values: 13 significant digits, so stage 2's
innovations are stage 1's rounded there, as WRFDA's are).  ``sens`` and
``imp`` are written as WRFDA's ``missing_r`` (-888888, what most hold
there; 0 for GPS PW; woof carries neither and nothing reads them back into
the minimisation).  :func:`read_iv` finds a report by its
station id, latitude and longitude (``da_search_obs.inc``, ``MIN_ERR =
1e-6``, the first record that matches); a report not found keeps its
low-resolution innovation (WRFDA's ``found_flag`` is always ``.true.``:
the not-found branch is commented out).  WRFDA compares the report's whole
id with the file's five characters, so a report whose id is longer (every
aircraft report, the tutorial's ``G-2  IR`` AMVs, SATEM) is never found and
keeps the low-resolution O-B; woof's default compares the first five
characters of both (``match="id5"``), and ``match="wrfda"`` (or
``GPUWM_WRF_EXACT=1``) is WRFDA's.  :func:`bilin`'s ``missing`` likewise.

WRFDA has no working lightning file: ``da_write_iv_for_multi_inc.inc:904-917``
heads it ``radar`` and writes the integer QC flag with an ``E`` edit
descriptor (a run-time error in gfortran), while the reader stops unless
the head is ``lightning``.  :func:`write_iv` writes what
``da_search_obs.inc:743-768`` reads (head ``lightning``, ``2I8,2E22.13``,
``3(E22.13,I8,3E22.13)`` per level), in exact mode too: there is nothing to
replay.  A lightning record has no id, so reports pair by position alone.

The tools are file to file (netCDF), as WRFDA's are; each is the Fortran
program's arithmetic in binary64 (the ``-fdefault-real-8`` build) with its
stores rounded to the file's type.  Run them as
``python -m woof.da.var.multi_inc thin|bdy|bilin ...``.

Derived from WRFDA 4.8.1 (``var/da/da_obs_io/da_write_iv_for_multi_inc.inc``,
``da_read_iv_for_multi_inc.inc``, ``da_search_obs.inc``,
``var/da/da_main/da_solve.inc``, ``var/mri4dvar/da_thin.f90``, ``da_bdy.f90``,
``da_bilin.f90``), public domain; see ``licenses/LICENSE-WRF-public-domain.txt``.
"""

from __future__ import annotations

import copy
import math
import re
import shutil
import sys
from pathlib import Path

import numpy as np

__all__ = ["OMB_TYPES", "write_iv", "read_iv", "omb_paths", "drop_stale", "refuse_unread_lightning", "thin", "bilin", "bdy", "BILIN_VARS",
           "stage2_time_step", "thinned_shape"]

#: The types :func:`write_iv` writes and :func:`read_iv` reads, with each
#: record's layout in da_write_iv_for_multi_inc: ``multi`` (a level count
#: in the header line), the per-level coordinates before the fields, the
#: fields (each ``inv, qc, error, sens, imp``).
OMB_TYPES = {
    "synop": (False, ("h",), ("u", "v", "t", "p", "q")),
    "metar": (False, ("h",), ("u", "v", "t", "p", "q")),
    "ships": (False, ("h",), ("u", "v", "t", "p", "q")),
    "sonde_sfc": (False, ("h",), ("u", "v", "t", "p", "q")),
    "sound": (True, ("h", "p"), ("u", "v", "t", "q")),
    "buoy": (False, ("h",), ("u", "v", "t", "p", "q")),
    "geoamv": (True, ("p",), ("u", "v")),
    "gpspw": (False, (), ("tpw",)),
    "airep": (True, ("h", "p"), ("u", "v", "t", "q")),
    "polaramv": (True, ("p",), ("u", "v")),
    "pilot": (True, ("p",), ("u", "v")),
    "satem": (True, ("p",), ("thickness",)),
    "qscat": (False, ("h",), ("u", "v")),
    "profiler": (True, ("p",), ("u", "v")),
    "gpsref": (True, ("h",), ("ref",)),
    "lightning": (True, (), ("w", "div", "qv")),
}
#: Types whose record line has no station id (da_search_obs matches the position alone).
_NO_ID = ("lightning",)
#: da_search_obs's position tolerance (degrees).
MIN_ERR = 1.0e-6
#: WRFDA's ``missing_r``: ``sens`` and ``imp``, which nothing sets before the files are written.
MISSING_R = -888888.0


# --------------------------------------------------------------------------- Fortran formatted I/O
def _e22_13(x: float) -> str:
    """gfortran's ``E22.13`` of a binary64 value (correctly rounded, as glibc's printf)."""
    x = float(x)
    if math.isnan(x):
        return "NaN".rjust(22)
    if math.isinf(x):
        return ("-Infinity" if x < 0 else "Infinity").rjust(22)
    sign = "-" if math.copysign(1.0, x) < 0 else ""
    a = abs(x)
    if a == 0.0:
        mant, exp = "0" * 13, 0
    else:
        m, e = f"{a:.12e}".split("e")
        mant, exp = m.replace(".", ""), int(e) + 1
    ex = f"E{exp:+03d}" if abs(exp) <= 99 else f"{exp:+04d}"
    return f"{sign}0.{mant}{ex}".rjust(22)


_SENS_IMP = _e22_13(MISSING_R)
_ZERO = _e22_13(0.0)
_EXP3 = re.compile(r"^([+-]?\d*\.?\d*)([+-]\d+)$")


def _read_e(s: str) -> float:
    """A Fortran ``E`` field read (``E`` optional before a three-digit exponent)."""
    t = s.strip()
    if not t:
        return 0.0
    t = t.replace("D", "E").replace("d", "e")
    try:
        return float(t)
    except ValueError:
        m = _EXP3.match(t)
        if m is None:
            raise ValueError(f"not a Fortran real: {s!r}") from None
        return float(f"{m.group(1)}e{m.group(2)}")




def _field_text(inv, qc, error, sens_imp: str) -> str:
    return f"{_e22_13(inv)}{int(qc):8d}{_e22_13(error)}{sens_imp}{sens_imp}"


def _parse_fields(line: str, ncoord: int, nfield: int) -> tuple[list, list]:
    """A data line: ``ncoord`` E22.13 then ``nfield`` ``(E22.13, i8, 3E22.13)`` groups."""
    col, coords, fields = 0, [], []
    for _ in range(ncoord):
        coords.append(_read_e(line[col:col + 22]))
        col += 22
    for _ in range(nfield):
        inv = _read_e(line[col:col + 22])
        qc = line[col + 22:col + 30].strip()
        err = _read_e(line[col + 30:col + 52])
        fields.append((inv, int(qc) if qc else 0, err))
        col += 30 + 66
    return coords, fields


def _slots(iv) -> list:
    """Per type, the report ranges of each slot (``plocal``; one slot without it)."""
    if iv.plocal is not None:
        return [(n, {k: (int(p[n]), int(p[n + 1])) for k, p in iv.plocal.items()})
                for n in range(len(next(iter(iv.plocal.values()))) - 1)]
    return [(0, {k: (0, t.nlocal) for k, t in iv.types.items()})]


def omb_paths(directory, iv) -> list:
    """The files :func:`write_iv` writes for ``iv`` (and :func:`read_iv` needs)."""
    out = []
    for n, ranges in _slots(iv):
        for name in OMB_TYPES:
            r0, r1 = ranges.get(name, (0, 0))
            if r1 > r0:
                out.append(Path(directory) / f"gts_omb.{n + 1:03d}.{name}")
    return out


def _check_types(iv) -> None:
    other = sorted(k for k, t in iv.types.items() if k not in OMB_TYPES and t.nlocal > 0 and k != "pseudo")
    if other:
        raise NotImplementedError(f"multi_inc: no innovation file for {other} (da_write_iv_for_multi_inc's "
                                  f"types woof reads are {sorted(OMB_TYPES)})")


def write_iv(iv, directory) -> list:
    """``da_write_iv_for_multi_inc`` for every slot: ``directory/gts_omb.NNN.<type>``.

    ``iv`` is :func:`~woof.da.var.innov_wrfda.innovations`' (one slot, file
    ``001``) or :func:`~woof.da.var.fgat.innovations_fgat`'s (``plocal``,
    slot ``n`` is file ``n``).  A type with no report in a slot writes no
    file.  The report number is the report's index in ``iv`` (1-based, over
    all slots), the id its first five characters.  ``pseudo`` is not written
    (WRFDA writes none).  Returns the paths written.
    """
    _check_types(iv)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    written = []
    for n, ranges in _slots(iv):
        for name, (multi, cnames, fnames) in OMB_TYPES.items():
            t = iv.types.get(name)
            r0, r1 = ranges.get(name, (0, 0))
            if t is None or r1 <= r0:
                continue
            off = t.offsets
            si = _ZERO if name == "gpspw" else _SENS_IMP
            lines = [f"{name:>20s}{r1 - r0:8d}"]
            for r in range(r0, r1):
                sid = str(t.info["id"][r])[:5].ljust(5)
                lat, lon = float(t.info["lat"][r]), float(t.info["lon"][r])
                nlev = int(t.info["levels"][r])
                if name in _NO_ID:
                    sid = ""
                if multi:
                    lines.append(f"{r + 1:8d}{nlev:8d}{sid}{_e22_13(lat)}{_e22_13(lon)}")
                    levels = range(int(off[r]), int(off[r + 1]))
                else:
                    lines.append(f"{r + 1:8d}{sid}{_e22_13(lat)}{_e22_13(lon)}")
                    levels = [int(off[r])]
                for lv in levels:
                    s = "".join(_e22_13(t.coords[c][lv]) for c in cnames)
                    s += "".join(_field_text(t.fields[f].inv[lv], t.fields[f].qc[lv], t.fields[f].error[lv],
                                             si) for f in fnames)
                    lines.append(s)
            path = directory / f"gts_omb.{n + 1:03d}.{name}"
            path.write_text("\n".join(lines) + "\n")
            written.append(path)
    return written


def drop_stale(directory, written) -> list:
    """Remove the innovation files in ``directory`` that this stage 1 did not write (an earlier run's types or
    slots), which stage 2 would read; only the names :func:`write_iv` uses.  Returns the paths removed."""
    keep = {Path(p).name for p in written}
    stale = [p for name in OMB_TYPES for p in sorted(Path(directory).glob(f"gts_omb.[0-9][0-9][0-9].{name}"))
             if p.name not in keep]
    for p in stale:
        p.unlink()
    return stale


def refuse_unread_lightning(directory) -> None:
    """Stage 2 without lightning on stage 1's files with it: the reports would be dropped in silence."""
    if any(Path(directory).glob("gts_omb.[0-9][0-9][0-9].lightning")):
        raise ValueError(f"multi_inc = 2: {directory} holds stage 1's lightning innovations; give stage 2 the "
                         "lightning files too")


def _records(path: Path, name: str, multi: bool) -> list:
    text = path.read_text().splitlines()
    if not text:
        raise ValueError(f"{path}: empty")
    head = text[0]
    marker, count = head[:20].strip(), head[20:28].strip()
    if marker != name:
        raise ValueError(f"{path}: Cannot find {name} marker. (da_read_iv_for_multi_inc)")
    num, pos, recs = int(count), 1, []
    for _ in range(num):
        line = text[pos]
        pos += 1
        if name in _NO_ID:
            nlev, sid, c = int(line[8:16]), "", 16
        elif multi:
            nlev, sid, c = int(line[8:16]), line[16:21], 21
        else:
            nlev, sid, c = 1, line[8:13], 13
        lat, lon = _read_e(line[c:c + 22]), _read_e(line[c + 22:c + 44])
        recs.append((sid, lat, lon, nlev, text[pos:pos + nlev]))
        pos += nlev
    return recs


def _exact() -> bool:
    import os

    return os.environ.get("GPUWM_WRF_EXACT", "") == "1"


def read_iv(iv, directory, *, found=None, match: str | None = None) -> object:
    """``da_read_iv_for_multi_inc``: ``iv`` with stage 1's innovations where WRFDA finds them.

    For each slot and each type with reports in it, ``gts_omb.NNN.<type>``
    must exist; a report takes a record whose id matches and whose latitude
    and longitude are within :data:`MIN_ERR`: the coordinates
    (``h``/``p``) and every field's ``inv``, ``qc`` and ``error`` are the
    record's.  A report without a record keeps ``iv``'s values (WRFDA's
    ``found_flag`` is never false).  ``match``: ``"id5"`` (the default) compares
    the report id's first five characters with the record's and pairs the
    ``k``-th report of a key (id, latitude, longitude) with its ``k``-th record
    (an aircraft's reports at one place share it); ``"wrfda"`` compares the
    report's whole id, as ``da_search_obs`` does, so an id longer than five
    characters never matches, and every report of a key takes its first
    record (the default under ``GPUWM_WRF_EXACT=1``).
    Returns a copy; ``found`` (a list), if given, receives ``(type, report,
    matched)`` per report.
    """
    if match is None:
        match = "wrfda" if _exact() else "id5"
    if match not in ("id5", "wrfda"):
        raise ValueError(f"match must be 'id5' or 'wrfda', not {match!r}")
    _check_types(iv)
    directory = Path(directory)
    out = copy.deepcopy(iv)
    for n, ranges in _slots(out):
        for name, (multi, cnames, fnames) in OMB_TYPES.items():
            t = out.types.get(name)
            r0, r1 = ranges.get(name, (0, 0))
            if t is None or r1 <= r0:
                continue
            path = directory / f"gts_omb.{n + 1:03d}.{name}"
            if not path.is_file():
                raise FileNotFoundError(f"multi_inc = 2: {path} is missing (stage 1 wrote no {name} file for slot "
                                        f"{n + 1}; WRFDA: Cannot open file)")
            recs = _records(path, name, multi)
            by_id: dict = {}
            for i, rec in enumerate(recs):
                by_id.setdefault(rec[0].strip(), []).append(i)
            taken: dict = {}
            off = t.offsets
            for r in range(r0, r1):
                rid = "" if name in _NO_ID else str(t.info["id"][r]).rstrip()
                if match == "id5":
                    rid = rid[:5].rstrip()
                lat, lon = float(t.info["lat"][r]), float(t.info["lon"][r])
                cands = tuple(i for i in by_id.get(rid, ()) if abs(lat - recs[i][1]) < MIN_ERR
                              and abs(lon - recs[i][2]) < MIN_ERR)
                if match == "wrfda":
                    hit = recs[cands[0]] if cands else None
                else:   # the k-th report with this key takes the k-th record with it
                    k = taken.get(cands, 0)
                    taken[cands] = k + 1
                    hit = recs[cands[k]] if k < len(cands) else None
                if found is not None:
                    found.append((name, r, hit is not None))
                if hit is None:
                    continue
                nlev = int(off[r + 1] - off[r])
                if hit[3] != nlev:
                    raise ValueError(f"{path}: report {rid!r} has {hit[3]} levels, stage 2's {nlev}")
                for k, line in enumerate(hit[4]):
                    lv = int(off[r]) + k
                    cs, fs = _parse_fields(line, len(cnames), len(fnames))
                    for c, v in zip(cnames, cs):
                        t.coords[c][lv] = v
                    for f, (inv, qc, err) in zip(fnames, fs):
                        t.fields[f].inv[lv], t.fields[f].qc[lv], t.fields[f].error[lv] = inv, qc, err
    return out


# --------------------------------------------------------------------------- da_thin
_THIN_ATTRS_DIM = ("WEST-EAST_GRID_DIMENSION", "SOUTH-NORTH_GRID_DIMENSION", "WEST-EAST_PATCH_END_UNSTAG",
                   "WEST-EAST_PATCH_END_STAG", "SOUTH-NORTH_PATCH_END_UNSTAG", "SOUTH-NORTH_PATCH_END_STAG")


def thinned_shape(we_stag: int, sn_stag: int, factor: int) -> tuple[int, int]:
    """The thinned grid's staggered ``(e_we, e_sn)``, refusing what ``da_thin`` refuses."""
    if factor < 1 or factor % 2 == 0:
        raise ValueError(f"decimation factor must be odd number (da_thin), not {factor}")
    if (we_stag - 1) % factor or (sn_stag - 1) % factor:
        raise ValueError(f"Failed to thinning. Grids need to match : ( n - 1 ) mod {factor} = 0 (da_thin): "
                         f"e_we = {we_stag}, e_sn = {sn_stag}")
    return (we_stag - 1) // factor + 1, (sn_stag - 1) // factor + 1


def _coordinates14(var) -> str | None:
    """da_thin's ``coordinates`` (a 14-character buffer: longer attributes are cut there)."""
    if "coordinates" not in var.ncattrs():
        return None
    return str(var.getncattr("coordinates"))[:14].split("\x00")[0].rstrip()


def thin(src, dst, factor: int = 3) -> Path:
    """``da_thin``: ``src`` (a WRF input or output file) decimated by ``factor`` into ``dst``.

    Mass points start at the ``(factor + 1) / 2``-th, staggered ones at the
    first, every ``factor``-th taken.  A variable is selected by its
    ``coordinates`` attribute (``XLONG XLAT``, ``XLONG_U XLAT_U``,
    ``XLONG_V XLAT_V``, cut at 14 characters as the tool's buffer cuts it;
    any other is refused); one without it is copied from its first indices
    (``XLAT``/``XLONG`` without it are thinned as mass points).  ``RDX`` and
    ``RDY`` are divided by ``factor``; the grid-dimension attributes are
    rewritten as integers and ``DX``, ``DY`` and ``DT`` multiplied by
    ``factor`` as binary64, as the tool does.  Only ``float``, ``int`` and
    the ``Times`` character variable are taken.
    """
    import netCDF4

    dst = Path(dst)
    with netCDF4.Dataset(src) as nin:
        nin.set_auto_maskandscale(False)
        dims = {k: len(v) for k, v in nin.dimensions.items()}
        thinned_shape(dims["west_east_stag"], dims["south_north_stag"], factor)
        off = (factor + 1) // 2 - 1   # 0-based
        with netCDF4.Dataset(dst, "w", format=nin.data_model) as nout:
            nout.set_auto_maskandscale(False)
            for k in nin.ncattrs():
                v = nin.getncattr(k)
                if k in _THIN_ATTRS_DIM:
                    nout.setncattr(k, np.int32(int((float(v) - 1.0) / factor + 1.0)))
                elif k in ("DX", "DY", "DT"):
                    nout.setncattr(k, np.float64(float(v) * factor))
                else:
                    nout.setncattr(k, v)
            for k, d in nin.dimensions.items():
                n = len(d)
                if k in ("south_north_stag", "west_east_stag"):
                    n = (n - 1) // factor + 1
                elif k in ("west_east", "south_north"):
                    n = n // factor
                nout.createDimension(k, None if k == "Time" else n)
            for k, v in nin.variables.items():
                if v.dtype not in (np.float32, np.int32) and not (k == "Times" and v.dtype == np.dtype("S1")):
                    raise ValueError(f"da_thin: {k} has type {v.dtype} (Unkown xtype)" if v.dtype != np.dtype("S1")
                                     else f"da_thin: Unkown character variable :{k}")
                o = nout.createVariable(k, v.dtype, v.dimensions)
                o.setncatts({a: v.getncattr(a) for a in v.ncattrs()})
            for k, v in nin.variables.items():
                a = v[:]
                shape = tuple(len(nin.dimensions[d]) if nin.dimensions[d].isunlimited() else len(nout.dimensions[d])
                              for d in v.dimensions)   # the record dimension is empty until written
                coords = _coordinates14(v)
                if coords is not None:
                    sx, sy = {"XLONG_V XLAT_V": (off, 0), "XLONG_U XLAT_U": (0, off), "XLONG XLAT": (off, off),
                              "XLONG XLAT XTI": (off, off)}.get(coords, (None, None))
                    if sx is None:
                        raise ValueError(f"da_thin: Unkown coordinates : {coords} ({k})")
                    sel = a[..., sy::factor, sx::factor]
                elif k in ("XLONG", "XLAT"):
                    sel = a[..., off::factor, off::factor]
                else:
                    sel = a
                sel = sel[tuple(slice(0, n) for n in shape)] if sel.ndim else sel
                if k in ("RDX", "RDY"):
                    sel = (np.asarray(sel, np.float64) / factor).astype(np.float32)
                if k == "Times" or v.dtype == np.dtype("S1"):
                    nout.variables[k][:] = sel
                else:
                    nout.variables[k][tuple(slice(0, n) for n in shape)] = sel
    return dst


# --------------------------------------------------------------------------- da_bilin
#: da_bilin's variables, in its order.
BILIN_VARS = ("U", "V", "T", "QVAPOR", "PH", "P", "MU", "U10", "V10", "T2", "Q2", "PSFC", "TH2", "QCLOUD", "QRAIN",
              "QICE", "QSNOW", "QGRAUP", "W")


def _bilin_block(old: np.ndarray, ns: int) -> np.ndarray:
    """da_bilin's ``bilin``: ``old`` (x, y) refined by ``ns``, each cell
    ``im . (old(2x2) . im^T)`` in binary64 (gfortran's matmul, no FMA)."""
    xi, yi = old.shape
    w = np.array([(i) / ns for i in range(ns + 1)], dtype=np.float64)   # im(:, 2) = real(i-1)/ns
    im = np.stack([1.0 - w, w], axis=1)                                   # (ns+1, 2)
    new = np.zeros(((xi - 1) * ns + 1, (yi - 1) * ns + 1), dtype=np.float64)
    a00, a10, a01, a11 = old[:-1, :-1], old[1:, :-1], old[:-1, 1:], old[1:, 1:]
    for c in range(ns + 1):
        # t = old(2x2) . im^T: t(a, c) = old(a, 1) im(c, 1) + old(a, 2) im(c, 2)
        t0 = a00 * im[c, 0] + a01 * im[c, 1]
        t1 = a10 * im[c, 0] + a11 * im[c, 1]
        for r in range(ns + 1):
            v = im[r, 0] * t0 + im[r, 1] * t1
            new[r:r + (xi - 1) * ns:ns, c:c + (yi - 1) * ns:ns] = v
    return new


def _bilin_field(inc: np.ndarray, name: str, ns: int) -> np.ndarray:
    """One level of da_bilin: the increment (Fortran (x, y)) padded, refined and cut to the fine grid."""
    nlon, nlat = inc.shape
    if name == "U":
        rlat, rlon = nlat * ns, (nlon - 1) * ns + 1
        nlat += 2
    else:
        rlon, rlat = nlon * ns, (nlat - 1) * ns + 1
        nlon += 2
        if name != "V":
            rlat = nlat * ns
            nlat += 2
    olon, olat = (nlon - 1) * ns + 1, (nlat - 1) * ns + 1
    elat = (olat - rlat) // 2
    slat = olat - rlat - elat + 1
    elon = (olon - rlon) // 2
    slon = olon - rlon - elon + 1
    iv = np.zeros((nlon, nlat), dtype=np.float64)
    if name == "U":
        iv[:, 1:nlat - 1] = inc
        iv[:, 0], iv[:, nlat - 1] = iv[:, 1], iv[:, nlat - 2]
    elif name == "V":
        iv[1:nlon - 1, :] = inc
        iv[0, :], iv[nlon - 1, :] = iv[1, :], iv[nlon - 2, :]
    else:
        iv[1:nlon - 1, 1:nlat - 1] = inc
        iv[0, :], iv[nlon - 1, :] = iv[1, :], iv[nlon - 2, :]
        iv[:, 0], iv[:, nlat - 1] = iv[:, 1], iv[:, nlat - 2]
    ov = _bilin_block(iv, ns)
    if name == "U":
        return ov[:, slat - 1:olat - elat]
    if name == "V":
        return ov[slon - 1:olon - elon, :]
    return ov[slon - 1:olon - elon, slat - 1:olat - elat]


def bilin(fg_lores, an_lores, fg_hires, out, ns: int = 3, *, missing: str | None = None) -> Path:
    """``da_bilin``: ``out = fg_hires + S (an_lores - fg_lores)`` for :data:`BILIN_VARS`.

    ``out`` starts as a copy of ``fg_hires``; each variable's low-resolution
    increment (binary64 differences of the files' words) is padded by one
    point each way it is mass-staggered (the edge values repeated),
    refined by bilinear weights ``(i-1)/ns`` and the fine grid's part added
    to ``out``'s words in binary64, then stored at the file's type.  The
    grids must match ``m = (n - 1) ns + 1`` (staggered points).

    ``missing``: a variable absent from the files.  ``"skip"`` (the default;
    ``"wrfda"`` under ``GPUWM_WRF_EXACT=1``) leaves it alone.  ``"wrfda"`` is the tool's own behaviour, whose
    ``nf90_inq_varid`` status is not checked: it regrids the previous
    variable again, adding its increment once more (on the WRFDA tutorial's
    first guess, without QICE, QSNOW and QGRAUP, QRAIN's is added four
    times).
    """
    import netCDF4

    if missing is None:
        missing = "wrfda" if _exact() else "skip"
    if missing not in ("skip", "wrfda"):
        raise ValueError(f"missing must be 'skip' or 'wrfda', not {missing!r}")
    out = Path(out)
    shutil.copyfile(fg_hires, out)
    with netCDF4.Dataset(fg_lores) as nfg, netCDF4.Dataset(an_lores) as nan, netCDF4.Dataset(out, "a") as nout:
        for nc in (nfg, nan, nout):
            nc.set_auto_maskandscale(False)
        size_out = len(nout.dimensions["west_east_stag"]) * len(nout.dimensions["south_north_stag"])
        size_re = (((len(nfg.dimensions["west_east_stag"]) - 1) * ns + 1)
                   * ((len(nfg.dimensions["south_north_stag"]) - 1) * ns + 1))
        if size_re != size_out:
            raise ValueError(f"Error : It needs to match m = (n-1)*{ns}+1 where n is coarse grid number in x or y, "
                             "m is fine grid number in x or y. (da_bilin)")
        prev = None
        for name in BILIN_VARS:
            have = [name in nc.variables for nc in (nout, nfg, nan)]
            if not all(have):
                if any(have):
                    raise ValueError(f"da_bilin: {name} is in some of the three files but not all")
                if missing == "skip" or prev is None:
                    continue
                name = prev
            prev = name
            dt = nout.variables[name].dtype
            var_out = np.asarray(nout.variables[name][:], dtype=np.float64)
            inc = np.asarray(nan.variables[name][:], dtype=np.float64) - np.asarray(nfg.variables[name][:],
                                                                                   dtype=np.float64)
            lead = inc.shape[:-2]
            for idx in np.ndindex(*lead):
                fine = _bilin_field(inc[idx].T, name, ns).T
                var_out[idx] = var_out[idx] + fine
            nout.variables[name][:] = var_out.astype(dt)
    return out


# --------------------------------------------------------------------------- da_bdy
def _datediff(d1: str, d2: str) -> int:
    import datetime as dt

    a = dt.datetime.strptime(d1[:19], "%Y-%m-%d_%H:%M:%S")
    b = dt.datetime.strptime(d2[:19], "%Y-%m-%d_%H:%M:%S")
    return int((b.date() - a.date()).days) * 86400 + (b.hour - a.hour) * 3600 + (b.minute - a.minute) * 60 + (
        b.second - a.second)


def _times(nc) -> str:
    return b"".join(nc.variables["Times"][0]).decode()


def bdy(fg, fg02, ref_bdy, out) -> Path:
    """``da_bdy``: a one-interval ``wrfbdy`` from two first guesses, on ``ref_bdy``'s layout.

    The dimensions are ``ref_bdy``'s with the grid's taken from ``fg``, one
    time record; the global attributes ``fg``'s.  ``U``, ``V``, ``T``,
    ``PH`` and ``QVAPOR`` are coupled, ``f (MU + MUB) / msf`` (``msf`` the
    ``MAPFAC_U``/``MAPFAC_V`` of ``fg`` for the winds, averaged ``MU`` and
    ``MUB`` to their points, 1 for the rest), at ``fg``'s time and at
    ``fg02``'s, whose total mass the tool forms with ``fg``'s ``MUB``; the
    value is ``fg``'s, the tendency the difference over the seconds between
    them.  ``MU``'s value is ``fg``'s perturbation, its tendency likewise.
    Every other table (``W``, the other moisture species, ...) and its
    tendency is zero.  ``Times`` and the ``this`` boundary time are
    ``fg``'s, the ``next`` one ``fg02``'s.
    """
    import netCDF4

    out = Path(out)
    with netCDF4.Dataset(fg) as nfg, netCDF4.Dataset(fg02) as nfg2, netCDF4.Dataset(ref_bdy) as nref:
        for nc in (nfg, nfg2, nref):
            nc.set_auto_maskandscale(False)
        t1, t2 = _times(nfg), _times(nfg2)
        bdyfrq = _datediff(t1, t2)
        if bdyfrq == 0:
            bdyfrq = 1
        dims = {}
        for k, d in nref.dimensions.items():
            dims[k] = len(nfg.dimensions[k]) if k in ("south_north", "west_east", "south_north_stag",
                                                       "west_east_stag", "bottom_top", "bottom_top_stag") else len(d)
        bw = dims["bdy_width"]
        wes, sns = dims["west_east_stag"], dims["south_north_stag"]

        def f64(nc, name):
            return np.asarray(nc.variables[name][0], dtype=np.float64).T   # Fortran (x, y[, z])

        mu1, mu2, mub1, mub2 = f64(nfg, "MU"), f64(nfg2, "MU"), f64(nfg, "MUB"), f64(nfg2, "MUB")
        with netCDF4.Dataset(out, "w", format=nref.data_model) as nout:
            nout.set_auto_maskandscale(False)
            for k in nfg.ncattrs():
                nout.setncattr(k, nfg.getncattr(k))
            for k, d in nref.dimensions.items():
                nout.createDimension(k, None if d.isunlimited() else dims[k])
            for k, v in nref.variables.items():
                o = nout.createVariable(k, v.dtype, v.dimensions)
                o.setncatts({a: v.getncattr(a) for a in v.ncattrs()})
            for k, v in nref.variables.items():
                side = k[k.rfind("_"):] if "_" in k else ""
                if side in ("_BTXS", "_BTXE", "_BTYS", "_BTYE"):
                    continue
                if v.ndim == 2:
                    if k == "Times":
                        nout.variables[k][0] = nfg.variables["Times"][0]
                    elif "bdytime" in k:
                        n = k.index("bdytime")
                        src = {"this": nfg, "next": nfg2}.get(k[n - 4:n])
                        if src is not None:
                            nout.variables[k][0] = src.variables["Times"][0]
                    continue
                if v.ndim not in (3, 4) or side not in ("_BXS", "_BXE", "_BYS", "_BYE"):
                    continue
                base = k[:k.rfind("_")]
                ten = base + {"_BXS": "_BTXS", "_BXE": "_BTXE", "_BYS": "_BTYS", "_BYE": "_BTYE"}[side]
                fdims = [dims[d] for d in v.dimensions[::-1]]   # Fortran order: (along, [z,] width, Time)
                d1 = fdims[0]
                stag = d1 in (wes, sns)   # the tool's test (dsizes(1) == west_east_stag .or. south_north_stag)
                x_side = side in ("_BXS", "_BXE")
                reverse = side in ("_BXE", "_BYE")

                def strip(a2):
                    """``a2`` (Fortran (x, y[, z])) on this side as (along, width[, z]): the tool's
                    start/count/map reads, width 1 the first read, then reversed east and north."""
                    if x_side:
                        s = np.swapaxes(a2[a2.shape[0] - bw:] if side == "_BXE" else a2[:bw], 0, 1)
                    else:
                        s = a2[:, a2.shape[1] - bw:] if side == "_BYE" else a2[:, :bw]
                    return s[:, ::-1] if reverse else s

                def mass(a):
                    """MU or MUB on this side into the table's (d1, width): from index 2 when staggered."""
                    s = strip(a)
                    m = np.zeros((d1, bw), dtype=np.float64)
                    if (d1 - 1 if stag else d1) != s.shape[0]:
                        raise ValueError(f"da_bdy: {k} has {d1} points along the boundary, the mass {s.shape[0]}")
                    m[1 if stag else 0:] = s
                    return m

                m1, m2, b1, b2 = mass(mu1), mass(mu2), mass(mub1), mass(mub2)
                if base in ("U", "V"):
                    for m in (m1, m2, b1, b2):
                        if stag:
                            m[0] = m[1]
                            m[1:d1 - 1] = (m[1:d1 - 1] + m[2:d1]) * 0.5
                        else:
                            m[:, 1:bw] = (m[:, 0:bw - 1] + m[:, 1:bw]) * 0.5
                    msf = strip(f64(nfg, "MAPFAC_U" if base == "U" else "MAPFAC_V"))
                elif base in ("T", "PH", "QVAPOR"):
                    msf = np.ones((d1, bw))
                elif base == "MU":
                    nout.variables[k][0] = m1.T
                    nout.variables[ten][0] = ((m2 - m1) / bdyfrq).T
                    continue
                else:
                    zero = np.zeros(tuple(fdims[:-1][::-1]), dtype=v.dtype)
                    nout.variables[k][0] = zero
                    nout.variables[ten][0] = zero
                    continue
                tot1 = m1 + b1
                tot2 = m2 + b1            # da_bdy: MU_fg02 = MU_fg02 + MUB_fg (fg's MUB)
                f1 = strip(f64(nfg, base))    # (along, width, z)
                f2 = strip(f64(nfg2, base))
                v1 = (f1 * tot1[:, :, None]) / msf[:, :, None]
                v2 = (f2 * tot2[:, :, None]) / msf[:, :, None]
                tend = (v2 - v1) / bdyfrq
                nout.variables[k][0] = np.transpose(v1, (1, 2, 0))     # file order (width, z, along)
                nout.variables[ten][0] = np.transpose(tend, (1, 2, 0))
    return out


def stage2_time_step(dx_lores_m: float, var4d_bin: int) -> int:
    """run_mri3d4dvar's stage-2 ``time_step``: ``6 dx`` (dx in km, integer), lowered
    until it divides ``var4d_bin``."""
    ts = int(dx_lores_m) // 1000 * 6
    while ts > 1 and var4d_bin % ts:
        ts -= 1
    return max(ts, 1)


# --------------------------------------------------------------------------- command line
def main(argv=None) -> int:
    import argparse

    p = argparse.ArgumentParser(prog="python -m woof.da.var.multi_inc",
                                description="WRFDA's MRI-4DVar file tools (da_thin, da_bdy, da_bilin)")
    sub = p.add_subparsers(dest="tool", required=True)
    t = sub.add_parser("thin", help="da_thin: decimate a WRF file by an odd factor")
    t.add_argument("-i", dest="src", required=True, type=Path)
    t.add_argument("-o", dest="dst", required=True, type=Path)
    t.add_argument("-thin", dest="factor", type=int, default=3)
    b = sub.add_parser("bdy", help="da_bdy: a one-interval wrfbdy from fg and fg02")
    b.add_argument("-fg", required=True, type=Path)
    b.add_argument("-fg02", required=True, type=Path)
    b.add_argument("-bdy", required=True, type=Path, help="reference wrfbdy (layout)")
    b.add_argument("-o", dest="out", required=True, type=Path)
    s = sub.add_parser("bilin", help="da_bilin: the low-resolution increment onto the high-resolution first guess")
    s.add_argument("-fg_lores", required=True, type=Path)
    s.add_argument("-an_lores", required=True, type=Path)
    s.add_argument("-fg_hires", required=True, type=Path)
    s.add_argument("-ns", type=int, default=3)
    s.add_argument("-o", dest="out", required=True, type=Path)
    s.add_argument("--missing", choices=("skip", "wrfda"), default=None,
                   help="a variable absent from the files: skip it (default) or da_bilin's re-add of the previous "
                        "one (wrfda; the default under GPUWM_WRF_EXACT=1)")
    a = p.parse_args(argv)
    try:
        if a.tool == "thin":
            print(thin(a.src, a.dst, a.factor))
        elif a.tool == "bdy":
            print(bdy(a.fg, a.fg02, a.bdy, a.out))
        else:
            print(bilin(a.fg_lores, a.an_lores, a.fg_hires, a.out, a.ns, missing=a.missing))
    except (ValueError, FileNotFoundError) as exc:
        print(f"multi_inc {a.tool}: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
