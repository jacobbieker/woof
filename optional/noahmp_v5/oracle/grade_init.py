# WOOF-OPTIN: noahmp-v5
"""Grade woof_noahmp_v5.host_init.default_state against gfortran, word for word (UCAR's Noah-MP terms).

    python grade_init.py ORACLE_DIR OUT_DIR [--ite N ...] [--fixtures DIR]

For each case (llanduse MODIFIED_IGBP_MODIS_NOAH and USGS; MPAS's default switches and one-switch rows), writes an
overlay (the dimensions, the 23 iopt_* switches, llanduse, sf_urban_physics = 0: what init_lsm_noahmp has set),
runs the oracle's ``default`` mode (NoahmpIOVarInitDefault, NoahmpReadTable; cwd ORACLE_DIR, which holds
NoahmpTable.TBL) and compares every member of the dump with default_state's: kind, lower bounds, shape and every
word's bits (NaN payloads and the sign of zero included).  A dump member default_state does not return must be
one the routines never touch: a scalar still at its static initial value.  Exit 1 on any difference.

The Fortran leaves two things undefined, reported (not compared): IRRI_TABLE (the table has no IRRI) and the
arrays NoahmpIOVarInitDefault allocates but never assigns.
"""
from __future__ import annotations

import argparse
import gzip
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import dump  # noqa: E402
from case import DEFAULT_OPTIONS  # noqa: E402
from woof_noahmp_v5 import host_init  # noqa: E402

LANDUSE = ("MODIFIED_IGBP_MODIS_NOAH", "USGS")
#: one-switch rows (iopt_soil 2 and 3 allocate soilcomp and soilcl1..4)
ROWS = {"default": {}, "soil-2": {"iopt_soil": 2}, "soil-3": {"iopt_soil": 3}, "dveg-2": {"iopt_dveg": 2},
        "runsub-1": {"iopt_runsub": 1}, "crop-1": {"iopt_crop": 1}}
#: undefined in the Fortran: the table leaves IRRI unset; these arrays are allocated and never assigned
UNDEFINED = ("irri_table",)


def overlay(its, ite, kts, kte, nsoil, nsnow, options, llanduse):
    M = dump.Member
    S = {}
    for k, v in (("its", its), ("ite", ite), ("kts", kts), ("kte", kte), ("nsoil", nsoil), ("nsnow", nsnow)):
        S[k] = M(k, 0, [], np.int32(v))
    for k, v in options.items():
        S[k] = M(k, 0, [], np.int32(v))
    S["llanduse"] = M("llanduse", 4, [], llanduse.ljust(256).encode())
    S["sf_urban_physics"] = M("sf_urban_physics", 0, [], np.int32(0))
    return S


def bits(v, kind):
    a = np.asarray(v)
    return a.view(np.uint64 if kind == 2 else np.uint32) if kind != 4 else a


def compare(fortran: dict, port: dict, skip=()):
    """Members whose words differ (name -> reason), and the words compared."""
    bad, words = {}, 0
    for name, m in port.items():
        if name in skip:
            continue
        f = fortran.get(name)
        if f is None:
            bad[name] = "not in the Fortran dump"
            continue
        if f.kind != m.kind:
            bad[name] = f"kind {f.kind} vs {m.kind}"
            continue
        if m.kind == 4:
            words += 1
            if bytes(f.value) != bytes(m.value):
                bad[name] = f"{bytes(f.value)[:40]!r} vs {bytes(m.value)[:40]!r}"
            continue
        fv, mv = np.asarray(f.value), np.asarray(m.value)
        if list(f.lb) != list(m.lb) or fv.shape != mv.shape or fv.dtype != mv.dtype:
            bad[name] = f"lb/shape/dtype {f.lb} {fv.shape} {fv.dtype} vs {m.lb} {mv.shape} {mv.dtype}"
            continue
        words += fv.size
        d = np.flatnonzero((bits(fv, f.kind) != bits(mv, m.kind)).ravel(order="F"))
        if d.size:
            bad[name] = f"{d.size} of {fv.size} words differ (first at {d[0]}: {fv.ravel(order='F')[d[0]]!r} " \
                        f"vs {mv.ravel(order='F')[d[0]]!r})"
    static = host_init.ops().STATIC
    for name, f in fortran.items():
        if name in port or name in skip:
            continue
        if name in static:
            init = static[name]
            if f.kind == 4:
                want = init[1].encode().ljust(len(f.value))
                ok = bytes(f.value) == want
            else:
                want = np.asarray(init[2] if init[0] == "real" else init[1], dtype=dump.DTYPE[f.kind])
                ok = bits(f.value, f.kind) == bits(want, f.kind)
            if not ok:
                bad[name] = f"untouched {f.value!r}, initialised {init!r}"
            continue
        if np.ndim(f.value) and f.kind != 4:
            bad[name] = "allocated in the Fortran, not returned"
        elif f.kind == 4:
            if bytes(f.value).strip(b"\0") != b"":
                bad[name] = f"untouched character {bytes(f.value)[:20]!r}"
        elif bits(f.value, f.kind).any():
            bad[name] = f"untouched scalar is {f.value!r}"
    return bad, words


def run_case(oracle_dir: Path, out: Path, name, *, ite, options, llanduse, kte=55, nsoil=4, nsnow=3):
    out.mkdir(parents=True, exist_ok=True)
    src, dst = out / "overlay.dump", out / "fortran.dump"
    dump.write(src, overlay(1, ite, 1, kte, nsoil, nsnow, options, llanduse))
    subprocess.run([str((oracle_dir / "nmp_oracle").resolve()), "default", str(src.resolve()), str(dst.resolve())],
                   cwd=oracle_dir, check=True, capture_output=True)
    fortran = dump.read(dst)
    never = [n for n, m in fortran.items() if np.ndim(m.value) and m.kind != 4]
    port = host_init.default_state(its=1, ite=ite, kts=1, kte=kte, nsoil=nsoil, nsnow=nsnow, options=options,
                                   llanduse=llanduse, undefined_locals={"irri": 0.0}, allocated_undefined="omit")
    never = sorted(set(never) - set(port))
    bad, words = compare(fortran, port, skip=UNDEFINED + tuple(never))
    return fortran, port, bad, words, never


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("oracle_dir", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--ite", type=int, nargs="+", default=[2562, 7])
    ap.add_argument("--fixtures", type=Path, help="write the oracle dumps of the small cases here (gzip)")
    a = ap.parse_args(argv)
    failed, total = [], 0
    for ite in a.ite:
        for lu in LANDUSE:
            for row, switch in ROWS.items():
                options = dict(DEFAULT_OPTIONS, **switch)
                name = f"{lu.split('_')[0].lower()}-{row}-ite{ite}"
                fortran, port, bad, words, never = run_case(a.oracle_dir, a.out / name, name, ite=ite,
                                                            options=options, llanduse=lu)
                total += words
                irri = fortran["irri_table"].value
                print(f"{name:28s} {len(port)} members, {words} words compared, {len(bad)} differ; "
                      f"undefined: irri_table={irri.view(np.uint32).tolist()} never assigned={never}", flush=True)
                for k, v in list(bad.items())[:20]:
                    print(f"    {k}: {v}")
                if bad:
                    failed.append(name)
                if a.fixtures and ite < 100 and row in ("default", "soil-3") and \
                        (row == "default" or lu.startswith("MOD")):
                    d = a.fixtures / name
                    d.mkdir(parents=True, exist_ok=True)
                    (d / "fortran.dump.gz").write_bytes(
                        gzip.compress((a.out / name / "fortran.dump").read_bytes(), mtime=0))
    print(f"{len(failed)} cases differ {failed}; {total} words compared")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
