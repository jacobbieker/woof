# WOOF-OPTIN: noahmp-v5
"""Build the Noah-MP v5.0 column oracle from an MPAS-Model v8.4.2 tree (UCAR's Noah-MP terms, ../LICENSE).

    python build.py MPAS_SOURCE BUILD_DIR [--fc gfortran]

physics_noahmp's utility/, src/ and drivers/mpas/ are compiled verbatim at the flags the native MPAS library is
built with (components/hex/tools/native_physics_reference/backend/build.py STRICT: -O3 -ffp-contract=off
-fno-tree-vectorize -fno-unsafe-math-optimizations), with MPAS's macros (-Dmpas -DSINGLE_PRECISION), beside two
framework stubs (stubs.F90).  The harness (oracle.F90, the generated nmp_oracle_io) is compiled without
-fconvert=big-endian so that its dumps are little-endian.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "tools"))
import gen_io  # noqa: E402

NOAHMP = "src/core_atmosphere/physics/physics_noahmp"
PIN = "f34984b2c89353cf31c235b08d3b4acd96b37bb3"
STRICT = ["-O3", "-ffree-line-length-none", "-fconvert=big-endian", "-ffree-form", "-ffp-contract=off",
          "-fno-tree-vectorize", "-fno-unsafe-math-optimizations", "-fPIC"]
MACROS = ["-Dmpas", "-DSINGLE_PRECISION"]
HARNESS = [f for f in STRICT if f != "-fconvert=big-endian"]
#: physics_noahmp units no MPAS entry reaches, compiled without -DWRF_HYDRO in a --wrf-hydro build: HRLDAS's namelist
#: reader names undeclared WRF_HYDRO variables (snow_assim, ...) and does not compile with it; MPAS reads its own
#: namelist (mpas_atmphys_lsm_noahmpinit.F noahmp_read_namelist) and never calls this one
UNREACHED = ("NoahmpReadNamelistMod.F90",)
MACROS_UNREACHED = MACROS
#: modules outside physics_noahmp that its WRF/HRLDAS-only code paths name (not reached on MPAS)
EXTERNAL = {"mpas_kind_types", "mpas_log", "netcdf", "module_comm_dm", "module_dm", "module_domain",
            "module_mpp_land"}


def mpas_objects(directory: Path) -> list[Path]:
    """The sources MPAS's own Makefile in ``directory`` compiles (its OBJS list)."""
    text = (directory / "Makefile").read_text().replace("\\\n", " ")
    m = re.search(r"^OBJS\s*=\s*(.*)$", text, re.M)
    return [directory / (o[:-2] + ".F90") for o in m.group(1).split() if o.endswith(".o")]


def sources(root: Path) -> list[Path]:
    base = root / NOAHMP
    files = mpas_objects(base / "utility") + mpas_objects(base / "src") + mpas_objects(base / "drivers/mpas")
    provides, needs = {}, {}
    for f in files:
        text = f.read_text(errors="replace")
        mods = [m.lower() for m in re.findall(r"^\s*module\s+(\w+)\s*$", text, re.I | re.M)]
        for m in mods:
            provides[m] = f
        needs[f] = {u.lower() for u in re.findall(r"^\s*use\s+(\w+)", text, re.I | re.M)}
    order, done = [], set()

    def visit(f, stack=()):
        if f in done:
            return
        if f in stack:
            raise RuntimeError(f"module cycle at {f}")
        for u in sorted(needs[f]):
            if u in provides and provides[u] != f:
                visit(provides[u], stack + (f,))
            elif u not in provides and u not in EXTERNAL and not u.startswith(("iso_", "ieee_")):
                raise RuntimeError(f"{f.name} uses {u}, which is neither in physics_noahmp nor stubbed")
        done.add(f)
        order.append(f)

    for f in files:
        visit(f)
    return order


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("mpas_source", type=Path)
    ap.add_argument("build", type=Path)
    ap.add_argument("--fc", default=shutil.which("gfortran") or "gfortran")
    ap.add_argument("--commit", default=PIN, help="the tree's commit, for the receipt (an RRFSx fork tree's)")
    ap.add_argument("--wrf-hydro", action="store_true",
                    help="compile physics_noahmp (and the harness's NoahmpIO dump) with -DWRF_HYDRO")
    a = ap.parse_args(argv)
    global MACROS, MACROS_UNREACHED
    MACROS_UNREACHED = MACROS
    if a.wrf_hydro:
        import fortran
        MACROS = [*MACROS, "-DWRF_HYDRO"]
        fortran.DEFINES = (*fortran.DEFINES, "-DWRF_HYDRO")
    build = a.build.resolve()
    obj = build / "objects"
    obj.mkdir(parents=True, exist_ok=True)
    (build / "nmp_oracle_io.F90").write_text(gen_io.generate(a.mpas_source))
    units = [(HERE / "stubs.F90", HARNESS)] + [(f, STRICT + (MACROS_UNREACHED if f.name in UNREACHED else MACROS))
                                               for f in sources(a.mpas_source)] + \
        [(build / "nmp_oracle_io.F90", HARNESS), (HERE / "oracle.F90", HARNESS)]
    objects = []
    for path, flags in units:
        out = obj / (path.stem + ".o")
        cmd = [a.fc, *flags, "-J", str(obj), "-I", str(obj), "-c", str(path), "-o", str(out)]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode:
            sys.stderr.write(r.stderr)
            raise SystemExit(f"compile failed: {path}")
        objects.append(str(out))
    exe = build / "nmp_oracle"
    subprocess.run([a.fc, *HARNESS, *objects, "-o", str(exe)], check=True)
    table = a.mpas_source / NOAHMP / "parameters/NoahmpTable.TBL"
    shutil.copyfile(table, build / "NoahmpTable.TBL")
    version = subprocess.run([a.fc, "--version"], capture_output=True, text=True).stdout.splitlines()[0]
    receipt = {"mpas_commit": a.commit, "fc": version, "flags": STRICT, "macros": MACROS,
               "sources": {str(p.relative_to(a.mpas_source)): hashlib.sha256(p.read_bytes()).hexdigest()
                           for p, _ in units if a.mpas_source in p.parents},
               "table_sha256": hashlib.sha256(table.read_bytes()).hexdigest()}
    (build / "oracle-receipt.json").write_text(json.dumps(receipt, indent=1) + "\n")
    print(exe)


if __name__ == "__main__":
    main()
