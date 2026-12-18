"""Run the built E3SM v3.2.0 ocean oracle on every case and write the fixture.

    pixi run -e default python tools/e3sm_ocean_oracle/make_fixture.py BUILD_DIR [--out DIR]

BUILD_DIR holds ``run_split_step_r8`` from build.sh.  The split-step cases
(:data:`woof.verify.e3sm_ocean_split_step_oracle.CASES`) keep every field the
step writes back; the mesh cases (``MESH_CASES``, the driver's ``mesh``
mode) keep the fields ``ocn_meshCreate`` writes.  Both go into
``tests/data/oracles/e3sm_ocean_split_step/oracle-r8.npz`` as
``<case>/<field>``, with each case's input digest in ``inputs.sha256``.
"""
from __future__ import annotations

import argparse
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from woof.verify import e3sm_ocean_split_step_oracle as oo


def run_case(binary: Path, case: dict, *mode: str) -> dict[str, np.ndarray]:
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = Path(tmp) / "in.bin", Path(tmp) / "out.bin"
        src.write_bytes(oo.input_bytes(case))
        subprocess.run([str(binary), str(src), str(dst), *mode], check=True)
        return oo.read_outputs(dst.read_bytes(), case)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("build_dir", type=Path)
    parser.add_argument("--out", type=Path, default=oo.FIXTURE_DIR)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    binary = args.build_dir / "run_split_step_r8"
    arrays: dict[str, np.ndarray] = {}
    digests = []
    for case in oo.cases("r8"):
        for field, value in run_case(binary, case).items():
            if field in case.get("keep", (field,)):
                arrays[f"{case['name']}/{field}"] = value
        digests.append(f"{oo.input_digest(case)}  {case['name']}/r8")
    for case in oo.mesh_cases("r8"):
        out = run_case(binary, case, "mesh")
        for field in oo.MESH_OUTPUTS:
            arrays[f"{case['name']}/{field}"] = out[field]
        digests.append(f"{oo.input_digest(case)}  {case['name']}/r8")
    np.savez_compressed(args.out / "oracle-r8.npz", **arrays)
    (args.out / "inputs.sha256").write_text("\n".join(digests) + "\n", encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
