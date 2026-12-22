"""Run the built E3SM v3.2.0 ocean oracle on every case and write the fixture.

    pixi run -e default python tools/e3sm_ocean_oracle/make_fixture.py BUILD_DIR [--out DIR]

BUILD_DIR holds ``run_split_step_r8`` from build.sh.  The split-step cases
(:data:`woof.verify.e3sm_ocean_split_step_oracle.CASES`) keep every field the
step writes back; the mesh cases (``MESH_CASES``, the driver's ``mesh``
mode) keep the fields ``ocn_meshCreate`` writes.  Both go into
``tests/data/oracles/e3sm_ocean_split_step/oracle-r8.npz`` (the W04 cases
into ``oracle-r8-w04.npz``, the W03 ones into ``oracle-r8-w03.npz``, the later ones as
:func:`fixture_file` names them, the halo ones into ``oracle-r8-halo.npz``) as ``<case>/<field>``, with each case's input
digest in ``inputs.sha256``.  A file whose words would not change is left as
it is.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from woof.verify import e3sm_ocean_split_step_oracle as oo


def run_case(binary: Path, case: dict, *mode: str) -> dict[str, np.ndarray]:
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = Path(tmp) / "in.bin", Path(tmp) / "out.bin"
        src.write_bytes(oo.input_bytes(case))
        env = dict(os.environ)
        if case["config"].get("config_n_stokes_drift_wavenumber_partitions", 6) < 6:
            subprocess.run([os.environ.get("CC", "cc"), "-shared", "-fPIC", "-O1", "-o", f"{tmp}/pad.so",
                            str(Path(__file__).with_name("pad_malloc.c"))], check=True)
            env["LD_PRELOAD"] = f"{tmp}/pad.so"
        subprocess.run([str(binary), str(src), str(dst), *mode], check=True, env=env)
        return oo.read_outputs(dst.read_bytes(), case)


def write(path: Path, arrays: dict[str, np.ndarray]) -> None:
    if path.exists():
        with np.load(path) as old:
            if sorted(old.files) == sorted(arrays) and all(
                    old[k].dtype == v.dtype and old[k].tobytes() == v.tobytes() for k, v in arrays.items()):
                print(f"{path.name}: unchanged")
                return
    np.savez_compressed(path, **arrays)
    print(f"{path.name}: written")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("build_dir", type=Path)
    parser.add_argument("--out", type=Path, default=oo.FIXTURE_DIR)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, dict[str, np.ndarray]] = {}
    digests = []
    for precision in oo.PRECISIONS:
        binary = args.build_dir / f"run_split_step_{precision}"
        for case in oo.cases(precision):
            arrays = outputs.setdefault(oo.fixture_file(case["name"], precision), {})
            for field, value in run_case(binary, case).items():
                if field in case.get("keep", (field,)):
                    arrays[f"{case['name']}/{field}"] = value
            digests.append(f"{oo.input_digest(case)}  {case['name']}/{precision}")
    binary = args.build_dir / "run_split_step_r8"
    for case in oo.mesh_cases("r8"):
        out = run_case(binary, case, "mesh")
        arrays = outputs.setdefault(oo.fixture_file(case["name"]), {})
        for field in oo.MESH_OUTPUTS:
            arrays[f"{case['name']}/{field}"] = out[field]
        digests.append(f"{oo.input_digest(case)}  {case['name']}/r8")
    for name in oo.HALO_CASES:
        case = oo.halo_case(name)
        for field, value in run_case(binary, case).items():
            if field in case["keep"]:
                outputs.setdefault(oo.HALO_FILE, {})[f"{case['name']}/{field}"] = value
        digests.append(f"{oo.input_digest(case)}  {case['name']}/r8")
    for name, arrays in outputs.items():
        write(args.out / name, arrays)
    (args.out / "inputs.sha256").write_text("\n".join(digests) + "\n", encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
