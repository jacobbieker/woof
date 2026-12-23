# WOOF-OPTIN: noahmp-v5
"""The option matrix: MPAS's defaults, then each config_noahmp_iopt_* value one at a time (UCAR's terms).

    python matrix.py ORACLE_DIR HARNESS INIT.nc OUT_DIR [--steps N]

MPAS refuses iopt_soil = 4, crop, irrigation and tile drainage (mpas_atmphys_lsm_noahmpinit.F), so they are not
in the matrix.  Each row is a case.py run (oracle and translated column, every NoahmpIO word, every step).
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

#: each switch's values in Noah-MP v5.0 (the src/ branches), MPAS's default first
VALUES = {"dveg": [4, 1, 2, 3, 5, 6, 7, 8, 9], "crs": [1, 2], "btr": [1, 2, 3], "runsrf": [3, 1, 2, 4, 5, 6, 7, 8],
          "runsub": [3, 1, 2, 4, 5, 6, 7, 8], "sfc": [1, 2], "frz": [1, 2], "inf": [1, 2], "rad": [3, 1, 2],
          "alb": [1, 2], "snf": [1, 2, 3, 4, 5], "tksno": [1, 2, 3, 4, 5], "tbot": [2, 1], "stc": [1, 2, 3],
          "gla": [1, 2], "rsf": [4, 1, 2, 3], "soil": [1, 2, 3], "infdv": [1, 2, 3]}


def rows():
    yield "default", ""
    for switch, values in VALUES.items():
        for value in values[1:]:
            yield f"{switch}={value}", f"{switch}={value}"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("oracle_dir")
    ap.add_argument("harness")
    ap.add_argument("init")
    ap.add_argument("out", type=Path)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--only", default="")
    a = ap.parse_args(argv)
    failed = []
    for name, options in rows():
        if a.only and name not in a.only.split(","):
            continue
        r = subprocess.run([sys.executable, str(HERE / "case.py"), a.oracle_dir, a.harness, a.init, str(a.out / name),
                            "--steps", str(a.steps), "--options", options], capture_output=True, text=True)
        last = (r.stdout.strip().splitlines() or ["(no output)"])[-1]
        print(f"{name:12s} exit {r.returncode}: {last[:150]}", flush=True)
        if r.returncode:
            failed.append(name)
            sys.stderr.write(r.stdout[-3000:] + r.stderr[-3000:])
    print(f"{len(failed)} rows failed: {failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
