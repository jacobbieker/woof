# WOOF-OPTIN: wrf-hydro
"""Write the restart oracle's two runs for one case (build_restart.sh).

    pixi run -e default python optional/wrf_hydro/oracle/gen_restart_inputs.py OUT_DIR CASE

``OUT_DIR/a`` is the coupled oracle's case (gen_coupled_inputs.write) with
``rst_dt = 2``: HYDRO_out writes HYDRO_RST.2020-01-01_00:02_DOMAIN1 after
cycle 2 and HYDRO_RST.2020-01-01_00:04_DOMAIN1 after cycle 4, cycles 1-4
from WRF's clock at 2020-01-01_00:00:00.  ``OUT_DIR/b`` is the same case
restarted from a's first file (``RESTART_FILE``, the case's ``rst_typ``,
``GW_RESTART`` and ``RSTRT_SWC``): cycles 3-4 from 2020-01-01_00:02:00,
writing its own HYDRO_RST at 00:04.  The test regenerates both with
:func:`write` and checks their hashes against the build's.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gen_coupled_inputs  # noqa: E402

#: case -> (gen_coupled_inputs variant, rst_typ, GW_RESTART, RSTRT_SWC)
CASES = {"grid-t0": ("", 0, 1, 0), "grid-t1": ("", 1, 0, 1), "reach-t0": ("reach", 0, 1, 0),
         "reach-t1": ("reach", 1, 1, 1), "gw2d-t0": ("gw2d", 0, 0, 0), "da-t0": ("da", 0, 0, 0),
         "udmp-t0": ("udmp", 0, 1, 0), "udmpnudge-t1": ("udmpnudge", 1, 1, 0),
         "udmpbias-t0": ("udmpbias", 0, 1, 0)}
#: the case a build runs, and the cycles and clock of its two runs
RESTART_AT, LAST = 2, 4
START = "2020-01-01_00:00:00"
RESTART_TIME = "2020-01-01_00:02:00"
RESTART_FILE = "HYDRO_RST.2020-01-01_00:02_DOMAIN1"


def _edit(text, **keys):
    out = []
    for line in text.splitlines():
        name = line.split("=", 1)[0].strip().lower()
        for key, value in keys.items():
            if name == key.lower():
                line = f"{line.split('=', 1)[0].rstrip()} = {value}"
        out.append(line)
    return "\n".join(out) + "\n"


def write(out_dir, case):
    variant, rst_typ, gw_restart, rstrt_swc = CASES[case]
    out = Path(out_dir)
    a, b = out / "a", out / "b"
    for d in (a, b):
        if d.exists():
            shutil.rmtree(d)
        gen_coupled_inputs.write(d, variant)
    nl = (a / "hydro.namelist").read_text()
    (a / "hydro.namelist").write_text(_edit(nl, rst_dt=2, GW_RESTART=gw_restart,
                                            RSTRT_SWC=rstrt_swc))
    (b / "hydro.namelist").write_text(_edit(nl, rst_dt=2, RESTART_FILE=f"'{RESTART_FILE}'",
                                            rst_typ=rst_typ, GW_RESTART=gw_restart,
                                            RSTRT_SWC=rstrt_swc))
    (a / "restart-run.txt").write_text(f"{START}\n1 {LAST}\n")
    (b / "restart-run.txt").write_text(f"{RESTART_TIME}\n{RESTART_AT + 1} {LAST}\n")


if __name__ == "__main__":
    write(sys.argv[1], sys.argv[2])
