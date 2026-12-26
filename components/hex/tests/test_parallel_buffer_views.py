# SPDX-License-Identifier: Apache-2.0
"""Parallel block reads must not share one memoryview's export between threads (free-threaded Python)."""
from __future__ import annotations

import os
import subprocess
import sys
import sysconfig

PROGRAM = """
import hashlib, pathlib, sys
from woof.hex.mpasphys import moving_v842 as moving
moving._read_workers = lambda blocks: 8
raw = bytes(range(256)) * 4096
path = pathlib.Path(sys.argv[1])
path.write_bytes(raw)
size = 4096
expected = [hashlib.sha256(raw[start:start + size]).hexdigest() for start in range(0, len(raw), size)]

def block(start, chunk):
    # Slice the block over and over, as the other blocks' threads do at the same time.
    for i in range(2000):
        chunk[i % 32:]
    return hashlib.sha256(chunk).hexdigest()

for _ in range(3):
    data, got = moving._read_parallel(path, len(raw), size, "m", block)
    assert got == expected and data.tobytes() == raw
"""


def test_parallel_block_reads_survive_concurrent_slicing(tmp_path):
    """Breakage: a sound carrier refused with "operation forbidden on released memoryview object".

    Run without the GIL where the interpreter can: an imported extension turns it back on, which hides the race.
    """
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
    if sysconfig.get_config_var("Py_GIL_DISABLED"):
        env["PYTHON_GIL"] = "0"
    done = subprocess.run([sys.executable, "-c", PROGRAM, str(tmp_path / "carrier")], env=env,
                          capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stderr[-2000:]
