"""Run the oracles and write tests/data (from a WOOF checkout, WOOF on PYTHONPATH).

    python optional/ppr/oracle/make_fixture.py COLUMN_BUILD STEP_BUILD

COLUMN_BUILD is build.sh's; STEP_BUILD is WOOF's tools/e3sm_ocean_oracle/build.sh
run with PPR_ROOT set to the same PPR checkout.
"""
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "tests"))


def run(binary: Path, data: bytes) -> bytes:
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = Path(tmp) / "in.bin", Path(tmp) / "out.bin"
        src.write_bytes(data)
        subprocess.run([str(binary), str(src), str(dst)], check=True)
        return dst.read_bytes()


def main(column_build: str, step_build: str) -> None:
    import columns
    import steps
    from woof.verify import e3sm_ocean_split_step_oracle as oo

    out = HERE / "tests" / "data"
    out.mkdir(exist_ok=True)
    digests, arrays = [], {}
    for name, case in columns.cases().items():
        raw = run(Path(column_build) / "run_columns", columns.input_bytes(case))
        arrays[name] = np.frombuffer(raw).reshape(case["data"].shape)
        digests.append(f"{columns.input_digest(case)}  {name}")
    np.savez_compressed(out / "columns.npz", **arrays)
    arrays = {}
    for case in steps.cases():
        words = oo.read_outputs(run(Path(step_build) / "run_split_step_r8", oo.input_bytes(case)), case)
        arrays.update({f"{case['name']}/{field}": words[field] for field in steps.KEEP if field in words})
        digests.append(f"{oo.input_digest(case)}  {case['name']}")
    np.savez_compressed(out / "steps.npz", **arrays)
    (out / "inputs.sha256").write_text("\n".join(digests) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(*sys.argv[1:])
