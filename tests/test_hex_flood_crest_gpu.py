"""woof.hex.flood.crest on a GPU (CUDA or Metal): EF5's words on the device, with all state resident.

* exact mode: every water-balance and routing word of every step of the six EF5 fixtures
  (tests/fixtures/flood/crest) on the device, kinematic and linear, under strict numerics and, in a child
  process, fast numerics;
* correct mode: the device words equal the host build's (the same kernels compiled as host C++ under
  WOOF_BACKEND=host, in a child process);
* a step reads nothing back from the device and uploads nothing.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import test_hex_flood_crest_parity as parity

pytestmark = pytest.mark.gpu
DEVICE_BACKENDS = ("cuda", "mlx")
HERE = Path(__file__).parent


def _device():
    pytest.importorskip("cupy")
    from woof import backend
    if backend.active() not in DEVICE_BACKENDS:
        pytest.skip(f"no GPU backend ({backend.active()})")


def _child_env(**extra):
    return dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, (str(HERE.parent), str(HERE),
                                                                      os.environ.get("PYTHONPATH")))), **extra)


@pytest.mark.parametrize("name", parity.CASES)
def test_device_exact_mode_is_ef5_word_for_word(name):
    _device()
    parity.assert_exact(name)


def test_device_exact_words_hold_under_fast_numerics():
    _device()
    env = _child_env(GPUWM_NUMERICS="fast", WOOF_HEX_NUMERICS="fast", GPUWM_WRF_EXACT="0")
    code = ("from woof import backend; backend.install(); from woof import numerics; "
            "assert numerics.mode() == 'fast'; import test_hex_flood_crest_parity as t; "
            "[t.assert_exact(c) for c in ('branch_kw', 'branch_lr')]; print('ok')")
    run = subprocess.run([sys.executable, "-c", code], cwd=HERE, env=env, capture_output=True, text=True,
                         timeout=900)
    assert run.returncode == 0 and run.stdout.strip().endswith("ok"), run.stderr[-4000:]


def _correct_words(name, steps):
    out = {}
    for s, wb, route in parity.run(parity.load(name), "correct", steps):
        out.update({f"{s}/wb/{k}": v for k, v in wb.items()})
        out.update({f"{s}/route/{k}": v for k, v in route.items()})
    return out


@pytest.mark.parametrize("name", ["branch_kw", "two_basins_lr"])
def test_device_correct_mode_is_the_host_build(name, tmp_path):
    _device()
    steps = 24
    host = tmp_path / "host.npz"
    code = ("from woof import backend; backend.install('host'); import numpy as np; "
            "import test_hex_flood_crest_gpu as t; "
            f"np.savez({str(host)!r}, **t._correct_words({name!r}, {steps}))")
    run = subprocess.run([sys.executable, "-c", code], cwd=HERE, env=_child_env(WOOF_BACKEND="host"),
                         capture_output=True, text=True, timeout=900)
    assert run.returncode == 0, run.stderr[-4000:]
    ref = dict(np.load(host))
    got = _correct_words(name, steps)
    assert sorted(ref) == sorted(got)
    for k in ref:
        assert parity.same_words(got[k], ref[k]), k


@pytest.mark.parametrize("name", ["branch_kw", "branch_lr"])
def test_a_step_stays_on_the_device(name):
    _device()
    import cupy as cp
    from _host_transfers import count_transfers
    z = parity.load(name)
    g, model = parity.build(z, "correct")
    forcing = [(cp.asarray(g.node_values(z["forcing"][s, 0])), cp.asarray(g.node_values(z["forcing"][s, 1])))
               for s in range(3)]
    model.step(*forcing[0])
    cp.cuda.Device().synchronize()
    with count_transfers() as counts:
        for p, e in forcing[1:]:
            q = model.step(p, e)
        cp.cuda.Device().synchronize()
    assert isinstance(q, cp.ndarray) and q.shape == (g.n,)
    assert not counts, dict(counts)
