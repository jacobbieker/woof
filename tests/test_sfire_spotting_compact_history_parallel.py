"""Firebrand compaction and landing history: the parallel routes give the serial words.

``compact_particles`` and ``landing_history`` run ``sfire_spotting_compact``
and ``sfire_spotting_history`` (one GPU thread each) as parallel kernels.
Every output array must equal the serial kernel's byte for byte.

THE BREAKAGES THESE PREVENT
---------------------------
1. Survivors reordered, or slots past them left unzeroed; live slots after a
   gap, no survivor, every slot live, a capacity that is not a whole chunk.
2. The three exits of the history kernel: nothing landed, everything landed
   inside the fire, and the full pass. The first two leave the mask and/or
   the risk field as they were.
3. NaN reaching the maximum (counts that all truncate to 0, or an infinite
   risk), negative and fractional landing counts, padded cells and rows wider
   than the fire grid.
4. A difference that exists in one numerics mode only: the conftest pins
   strict and forecasts run fast, so both modes run in child processes.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import requires_gpu

ROOT = Path(__file__).resolve().parents[1]


@requires_gpu
@pytest.mark.parametrize("numerics", ["fast", "strict"])
@pytest.mark.parametrize("check", ["compact", "history"])
def test_parallel_words_equal_the_serial_kernels(numerics, check):
    env = {**os.environ, "GPUWM_NUMERICS": numerics,
           "PYTHONPATH": os.pathsep.join((str(ROOT), os.environ.get("PYTHONPATH", "")))}
    child = subprocess.run([sys.executable, str(ROOT / "tests/_spotting_serial_words.py"), check, numerics],
                           env=env, cwd=ROOT, capture_output=True, text=True)
    assert child.returncode == 0 and "WORDS-EQUAL" in child.stdout, child.stderr[-3000:]
