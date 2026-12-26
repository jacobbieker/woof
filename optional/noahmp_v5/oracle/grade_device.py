# WOOF-OPTIN: noahmp-v5
"""Grade the device step (CUDA or Metal, WOOF_BACKEND) against a case's Fortran dumps (UCAR's Noah-MP terms).

    python grade_device.py CASE_DIR [CASE_DIR ...]

Each CASE_DIR holds case.py's in{n}.dump (the state before step n) and fortran{n}.dump (the oracle after it).
Every NoahmpIO word is compared but the step's per-column loop scratch (i, j, ice); +0/-0 words are counted
apart (dump.zero_signs).  Exit 1 on any other difference.
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import dump  # noqa: E402
from woof_noahmp_v5 import column  # noqa: E402


def main(argv):
    bad = 0
    for case in map(Path, argv[1:]):
        steps = sorted(int(p.name[2:].split(".")[0]) for p in case.glob("in*.dump*"))
        words = zeros = 0
        for n in steps:
            state = dump.read(case / f"in{n}.dump")
            out = column.step(state)
            stops = out.pop("__stops__")
            fortran = dump.read(case / f"fortran{n}.dump")
            result = dump.compare(fortran, out, skip=column.COLUMN_SCRATCH)
            z = dump.zero_signs(fortran, out)
            words += sum(getattr(m.value, "size", 1) for m in fortran.values() if m.kind != 4)
            zeros += sum(z.values())
            if result or stops.any():
                bad += 1
                print(f"{case.name} step {n}: {len(result)} members differ, stops {int((stops != 0).sum())}")
                for name, info in list(result.items())[:30]:
                    print(f"   {name}: {info}")
                break
        else:
            print(f"{case.name}: {len(steps)} steps identical, {words} words ({zeros} differ only in the sign of zero)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
