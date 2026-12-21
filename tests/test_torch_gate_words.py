"""woof/hex's CUDA words that torch-hex gates against (components/hex/tests/torch_gate_words).

CPU: every fixture is there, small, and says which card, driver and woof commit made it.
CUDA: capture.py, in a child process with strict numerics, reproduces every word; a kernel
change that moves one must regenerate the fixture (capture.py --write) on purpose.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from conftest import requires_gpu

D = Path(__file__).resolve().parents[1] / "components/hex/tests/torch_gate_words"
NAMES = ("deng", "thompson_aero_sw", "moving_balance", "gsl_drag", "grid_nudging", "obs_nudging")


@pytest.mark.parametrize("name", NAMES)
def test_fixture_is_small_and_names_its_source(name):
    path = D / f"{name}.npz"
    assert path.stat().st_size < 600_000
    with np.load(path) as z:
        meta = json.loads(str(z["meta"]))
        assert any(k.startswith("in/") or "/in/" in k for k in z.files)
        assert any("out/" in k for k in z.files)
    for key in ("card", "driver", "nvrtc", "woof_commit", "woof_main"):
        assert meta[key], key
    assert meta["numerics"] == "strict" and meta["woof_dirty"] is False


@requires_gpu
@pytest.mark.parametrize("name", NAMES)
def test_words_are_the_captured_words(name):
    from woof import backend

    if backend.active() != "cuda":
        pytest.skip("the fixtures are CUDA words")
    done = subprocess.run((sys.executable, str(D / "capture.py"), name), capture_output=True, text=True)
    if done.returncode == 3:
        pytest.skip(done.stdout.strip())
    assert done.returncode == 0, done.stdout + done.stderr
