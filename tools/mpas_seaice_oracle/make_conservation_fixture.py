"""Run the built MPAS-Seaice conservation-check oracle on every case and write the fixture.

    pixi run -e default python tools/mpas_seaice_oracle/make_conservation_fixture.py BUILD_DIR [--out DIR]

BUILD_DIR holds ``run_conservation_check_r8`` from build.sh. Writes ``oracle-r8.npz`` (``<case>``: the
driver's (steps, 31) words) and ``inputs.sha256`` (every case's rings and step streams) into
``tests/data/oracles/mpas_seaice_conservation`` by default.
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

from woof.verify import mpas_seaice_conservation_oracle as so  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("build_dir", type=Path)
    parser.add_argument("--out", type=Path, default=so.FIXTURE_DIR)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    arrays, digests = {}, []
    for case in so.cases():
        with tempfile.TemporaryDirectory() as tmp:
            inputs = []
            for k, step in enumerate(case["steps"]):
                path = Path(tmp) / f"in{k}.bin"
                path.write_bytes(so.input_bytes(step))
                inputs.append(str(path))
            dst = Path(tmp) / "out.bin"
            subprocess.run([str(args.build_dir / "run_conservation_check_r8"), str(dst), case["rings"], *inputs],
                           check=True, stdout=subprocess.DEVNULL)
            arrays[case["name"]] = so.read_outputs(dst.read_bytes(), case)
        digests.append(f"{so.input_digest(case)}  {case['name']}/r8")
    np.savez_compressed(args.out / "oracle-r8.npz", **arrays)
    (args.out / "inputs.sha256").write_text("\n".join(digests) + "\n", encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
