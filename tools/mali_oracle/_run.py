"""The oracle-binary runner shared by the make_*_fixture.py scripts."""
from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import numpy as np


def run_oracle_case(oracle, binary: Path, case: dict) -> dict[str, np.ndarray]:
    """Feed ``case`` to the built oracle ``binary`` as ``oracle`` (a woof.verify mali oracle module) encodes it,
    and return the outputs it decodes."""
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = Path(tmp) / "in.bin", Path(tmp) / "out.bin"
        src.write_bytes(oracle.input_bytes(case))
        subprocess.run([str(binary), str(src), str(dst)], check=True)
        return oracle.read_outputs(dst.read_bytes(), case)
