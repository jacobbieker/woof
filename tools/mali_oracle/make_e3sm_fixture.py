"""Run the built E3SM MALI oracles on every case and write their fixtures.

    pixi run -e default python tools/mali_oracle/make_e3sm_fixture.py BUILD_DIR [--out DIR]

BUILD_DIR holds build_e3sm.sh's binaries. Writes, for the transport and the ice-shelf melt, ``oracle-r4.npz``,
``oracle-r8.npz`` (``<case>/<field>``) and ``inputs.sha256`` into ``tests/data/oracles/mali_fct_e3sm`` and
``mali_melt_e3sm`` (or DIR/<that name>).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from woof.verify import mali_fct_oracle, mali_melt_oracle  # noqa: E402
from _run import run_oracle_case  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("build_dir", type=Path)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    for oracle, driver in ((mali_fct_oracle, "run_e3sm_fct"), (mali_melt_oracle, "run_e3sm_melt")):
        out = oracle.FIXTURE_DIR if args.out is None else args.out / oracle.FIXTURE_DIR.name
        out.mkdir(parents=True, exist_ok=True)
        digests = []
        for precision in ("r4", "r8"):
            named = {}
            for case in oracle.cases(precision):
                for field, value in run_oracle_case(oracle, args.build_dir / f"{driver}_{precision}", case).items():
                    named[f"{case['name']}/{field}"] = value
                digests.append(f"{oracle.input_digest(case)}  {case['name']}" + ("/r8" if precision == "r8" else ""))
            np.savez_compressed(out / f"oracle-{precision}.npz", **named)
        (out / "inputs.sha256").write_text("\n".join(digests) + "\n", encoding="utf-8")
        print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
