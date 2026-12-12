"""Run the built MPAS-Seaice weak-form oracle on every case and write the fixture.

    pixi run -e default python tools/mpas_seaice_oracle/make_weak_fixture.py BUILD_DIR [--out DIR]

BUILD_DIR holds ``run_velocity_weak_r4`` and ``run_velocity_weak_r8`` from
build.sh. Writes ``oracle-r4.npz`` and ``oracle-r8.npz``
(``<case>/<pool>/<field>``, the fields whose words the run changed) and
``inputs.sha256`` (every case's input-stream digest at each precision) into
``tests/data/oracles/mpas_seaice_weak`` by default.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from woof import correct_mode  # noqa: E402
# the oracles are v8.4.2's own words: the fixtures' case bytes are the exact
# mode's (as tests/conftest.py runs the parity modules), not correct mode's
correct_mode.PHYSICS_MODE_DEFAULT = correct_mode.PHYSICS_MODE_EXACT
from woof.verify import mpas_seaice_weak_oracle as wo  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("build_dir", type=Path)
    parser.add_argument("--out", type=Path, default=wo.FIXTURE_DIR)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    digests = []
    for precision in ("r4", "r8"):
        arrays: dict[str, np.ndarray] = {}
        for case in wo.cases(precision):
            with tempfile.TemporaryDirectory() as tmp:
                src, dst = Path(tmp) / "in.bin", Path(tmp) / "out.bin"
                src.write_bytes(wo.input_bytes(case))
                subprocess.run([str(args.build_dir / f"run_velocity_weak_{precision}"), str(src), str(dst)],
                               check=True)
                outputs = wo.read_outputs(dst.read_bytes(), case)
            for key, value in outputs.items():
                pool, name = key.split("/", 1)
                if wo.word_mismatches(value, np.asarray(case["pools"][pool][name])):
                    arrays[f"{case['name']}/{key}"] = value
            digests.append(f"{wo.input_digest(case)}  {case['name']}/{precision}")
        np.savez_compressed(args.out / f"oracle-{precision}.npz", **arrays)
    (args.out / "inputs.sha256").write_text("\n".join(digests) + "\n", encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
