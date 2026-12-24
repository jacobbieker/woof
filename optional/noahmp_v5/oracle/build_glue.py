# WOOF-OPTIN: noahmp-v5
"""Build the Noah-MP glue oracle (glue_oracle.F90) beside the column oracle (UCAR's Noah-MP terms, ../LICENSE).

    python build_glue.py MPAS_SOURCE BUILD_DIR [--fc gfortran] [--commit SHA]

build.py compiles physics_noahmp first; this adds MPAS's own glue (mpas_atmphys_lsm_noahmpinit.F,
mpas_atmphys_driver_lsm_noahmp.F) and constants (mpas_constants.F, mpas_atmphys_constants.F) at the same native
flags and macros, the framework stand-ins (mpas_glue_stubs.F90: pools from a dump, configs from a text file) and the
program, and links ``BUILD_DIR/nmp_glue_oracle``.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build  # noqa: E402

MPAS_UNITS = ("src/framework/mpas_constants.F", "src/core_atmosphere/physics/mpas_atmphys_constants.F")
GLUE_UNITS = ("src/core_atmosphere/physics/mpas_atmphys_lsm_noahmpinit.F",
              "src/core_atmosphere/physics/mpas_atmphys_driver_lsm_noahmp.F")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("mpas_source", type=Path)
    ap.add_argument("build", type=Path)
    ap.add_argument("--fc", default=shutil.which("gfortran") or "gfortran")
    ap.add_argument("--commit", default=build.PIN, help="the tree's commit, for the receipt (an RRFSx fork tree's)")
    ap.add_argument("--wrf-hydro", action="store_true", help="physics_noahmp with -DWRF_HYDRO (build.py)")
    a = ap.parse_args(argv)
    build.main([str(a.mpas_source), str(a.build), "--fc", a.fc, "--commit", a.commit]
               + (["--wrf-hydro"] if a.wrf_hydro else []))
    obj = a.build.resolve() / "objects"
    macros = build.MACROS     # build.main's, with -DWRF_HYDRO when asked
    units = ([(a.mpas_source / u, build.STRICT + macros) for u in MPAS_UNITS]
             + [(HERE / "mpas_glue_stubs.F90", build.HARNESS)]
             + [(a.mpas_source / u, build.STRICT + macros) for u in GLUE_UNITS]
             + [(HERE / "glue_oracle.F90", build.HARNESS)])
    extra = []
    for path, flags in units:
        out = obj / (path.stem + ".o")
        r = subprocess.run([a.fc, *flags, "-J", str(obj), "-I", str(obj), "-c", str(path), "-o", str(out)],
                           capture_output=True, text=True)
        if r.returncode:
            sys.stderr.write(r.stderr)
            raise SystemExit(f"compile failed: {path}")
        extra.append(out)
    names = {p.name for p in extra}
    objects = [p for p in sorted(obj.glob("*.o")) if p.name != "oracle.o" and p.name not in names] + extra
    exe = a.build.resolve() / "nmp_glue_oracle"
    subprocess.run([a.fc, *build.HARNESS, *map(str, objects), "-o", str(exe)], check=True)
    print(exe)


if __name__ == "__main__":
    main()
