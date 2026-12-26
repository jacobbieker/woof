# WOOF-OPTIN: noahmp-v5
"""Replay every captured Noah-MP call through MPAS's own glue and physics_noahmp (UCAR's Noah-MP terms, ../LICENSE).

    python replay.py GLUE_ORACLE CAPTURE_DIR [--table NoahmpTable.TBL] [--json OUT.json]

CAPTURE_DIR is what WOOF_NOAHMP_V5_CAPTURE wrote (woof_noahmp_v5.noahmp_v842._capture): for the init and each
land-surface step, the pools and NmpGlue's values before the call, NoahmpIO before each step, and NoahmpIO and the
pools after.  Each call is run again by nmp_glue_oracle (build_glue.py: MPAS's init_lsm_noahmp / driver_lsm_noahmp
compiled by gfortran at the native flags) on the captured inputs, and every word it leaves, in NoahmpIO and in every
pool field the glue binds, is compared with the port's.  The init is graded from the pools alone (the oracle runs
NoahmpIOVarInitDefault and NoahmpReadTable itself), so the host's NoahmpIO reproduction is graded with it.
Exit 1 on any differing word.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dump  # noqa: E402

TABLE = HERE.parent / "woof_noahmp_v5" / "data" / "NoahmpTable.TBL"
#: NoahmpIO members a column writes for itself as loop scratch (the oracle's last column's words)
SCRATCH = ("i", "j", "ice")


def settings_text(values: dict) -> str:
    lines = []
    dims = values.get("dims", {})
    for name in ("nCellsSolve", "nVertLevels", "nSoilLevels", "nSnowLevels", "nSoilComps"):
        lines.append(f"{name} i {int(dims.get(name, 0))}")
    for name, value in values.get("options", {}).items():
        lines.append(f"config_noahmp_{name} i {int(value)}")
    lines.append(f"config_do_restart l {'T' if values['config_do_restart'] else 'F'}")
    lines.append(f"config_urban_physics l {'T' if values['config_urban_physics'] else 'F'}")
    for name in ("config_microp_scheme", "config_convection_scheme"):
        lines.append(f"{name} c {str(values[name]).strip() or '-'}")
    for name in ("index_qv", "year", "month", "day", "itimestep"):
        lines.append(f"{name} i {int(values[name])}")
    for name in ("curr_julday", "xice_threshold", "dt"):
        lines.append(f"{name} r {np.float32(values[name]).item()!r}")
    return "\n".join(lines) + "\n"


def oracle_pools(pools: dict, values: dict) -> dict:
    """The captured pools as MPAS holds them: qv's plane back in a state/scalars array, mminlu at init."""
    out = {}
    for name, m in pools.items():
        parts = name.split("/")
        if len(parts) == 3:       # state/scalars/index_qv: scalars(index_qv,:,:), the only plane the glue reads
            plane = np.asarray(m.value)
            q = int(values["index_qv"])
            whole = np.zeros((q,) + plane.shape, dtype=plane.dtype, order="F")
            whole[q - 1] = plane
            out["state/scalars"] = dump.Member("state/scalars", m.kind, [1, 1, 1], whole)
        else:
            out[name] = m
    if "llanduse" in values:
        raw = values["llanduse"].encode()
        out["sfc_input/mminlu"] = dump.Member("sfc_input/mminlu", 4, [], raw, len(raw))
    return out


def ported_pools(pools: dict, values: dict) -> dict:
    out = {}
    for name, m in pools.items():
        if name == "state/scalars":
            q = int(values["index_qv"])
            out[f"state/scalars/index_qv"] = dump.Member(name, m.kind, [1, 1], np.asarray(m.value)[q - 1])
        elif name != "sfc_input/mminlu":
            out[name] = m
    return out


def replay(oracle: Path, capture: Path, table: Path = TABLE, keep: Path | None = None) -> dict:
    """Every captured call against the oracle; ``keep``: also write a test fixture there (the inputs and the
    oracle's words, gzipped: tests/test_noahmp_v5_glue.py)."""
    results = {}
    tags = sorted(p.name[:-len("-before.settings.json")] for p in capture.glob("*-before.settings.json"))
    with tempfile.TemporaryDirectory() as work:
        work = Path(work)
        shutil.copyfile(table, work / "NoahmpTable.TBL")
        for tag in tags:
            values = json.loads((capture / f"{tag}-before.settings.json").read_text())
            if tag.startswith("step"):
                init = json.loads((capture / "init000000-before.settings.json").read_text())
                values.setdefault("dims", init["dims"])
            (work / "settings.txt").write_text(settings_text(values))
            dump.write(work / "pools.dump", oracle_pools(dump.read(capture / f"{tag}-before.pools.dump"), values))
            if tag.startswith("init"):
                cmd = [str(oracle), "init", "settings.txt", "pools.dump", "io.out", "pools.out"]
            else:
                cmd = [str(oracle), "step", "settings.txt", "pools.dump", str(capture / f"{tag}-before.noahmpio.dump"),
                       "io.out", "pools.out"]
            r = subprocess.run(cmd, cwd=work, capture_output=True, text=True)
            if r.returncode:
                raise RuntimeError(f"{tag}: oracle failed ({r.returncode}): {r.stderr.strip()}")
            fortran_io = dump.read(work / "io.out")
            ported_io = dump.read(capture / f"{tag}-after.noahmpio.dump")
            io = dump.compare(fortran_io, ported_io, skip=SCRATCH, zero_sign=False)
            fortran_pools = ported_pools(dump.read(work / "pools.out"), values)
            mine = dump.read(capture / f"{tag}-after.pools.dump")
            pools = dump.compare(fortran_pools, mine, zero_sign=False)
            words = sum(int(np.size(m.value)) for n, m in fortran_io.items() if n not in SCRATCH and m.kind != 4)
            words += sum(int(np.size(m.value)) for m in fortran_pools.values())
            results[tag] = {"words": words, "noahmpio": io, "pools": pools}
            if keep is not None:
                import gzip
                keep.mkdir(parents=True, exist_ok=True)
                for src, name in ((capture / f"{tag}-before.pools.dump", f"{tag}-before.pools.dump.gz"),
                                  (work / "io.out", f"{tag}-fortran.noahmpio.dump.gz"),
                                  (work / "pools.out", f"{tag}-fortran.pools.dump.gz")):
                    (keep / name).write_bytes(gzip.compress(src.read_bytes(), mtime=0))
                shutil.copyfile(capture / f"{tag}-before.settings.json", keep / f"{tag}-before.settings.json")
    return results


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("oracle", type=Path)
    ap.add_argument("capture", type=Path)
    ap.add_argument("--table", type=Path, default=TABLE)
    ap.add_argument("--json", type=Path)
    ap.add_argument("--fixture", type=Path, help="also write the calls and the oracle's words here, as a test fixture")
    a = ap.parse_args(argv)
    results = replay(a.oracle.resolve(), a.capture.resolve(), a.table, keep=a.fixture)
    total = sum(r["words"] for r in results.values())
    bad = {t: r for t, r in results.items() if r["noahmpio"] or r["pools"]}
    for tag, r in results.items():
        status = "equal" if tag not in bad else f"DIFFER noahmpio {r['noahmpio']} pools {r['pools']}"
        print(f"{tag}: {r['words']} words, {status}")
    print(f"{len(results)} calls, {total} words, {len(bad)} calls differ")
    if a.json:
        a.json.write_text(json.dumps({"calls": len(results), "words": total, "differ": bad}, indent=1,
                                     default=str) + "\n")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
