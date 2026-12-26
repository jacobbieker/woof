"""woof.hex.flood.hand on a GPU (CUDA or Metal): EF5's and FIM's words on the device, with HAND resident.

* exact mode: HAND, the drainage node, every EF5 depth and every FIM stage and depth word of the three fixtures
  (tests/fixtures/flood/hand) on the device, under strict numerics and, in a child process, fast numerics;
* correct mode: the device words equal the host build's (the same kernels compiled as host C++ under
  WOOF_BACKEND=host, in a child process);
* the depth methods read nothing back from the device and upload nothing when given device arrays.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import test_hex_flood_hand_parity as parity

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
def test_device_exact_mode_is_upstream_word_for_word(name):
    _device()
    parity.assert_exact(name)


def test_device_exact_words_hold_under_fast_numerics():
    _device()
    env = _child_env(GPUWM_NUMERICS="fast", WOOF_HEX_NUMERICS="fast", GPUWM_WRF_EXACT="0")
    code = ("from woof import backend; backend.install(); from woof import numerics; "
            "assert numerics.mode() == 'fast'; import test_hex_flood_hand_parity as t; "
            "[t.assert_exact(c) for c in t.CASES]; print('ok')")
    run = subprocess.run([sys.executable, "-c", code], cwd=HERE, env=env, capture_output=True, text=True,
                         timeout=900)
    assert run.returncode == 0 and run.stdout.strip().endswith("ok"), run.stderr[-4000:]


def _correct_words(name):
    z = parity.load(name)
    h, depths = parity.power_law_depths(z, "correct")
    out = {f"hand/{k}": v for k, v in h.to_host().items()}
    out.update({f"ef5/{f}": d for f, d in enumerate(depths)})
    _, rated = parity.rating_depths(name, "correct")
    for f, (stage, matched, depth) in enumerate(rated):
        out.update({f"fim/{f}/stage": stage, f"fim/{f}/matched": matched, f"fim/{f}/depth": depth})
    return out


def test_device_correct_mode_is_the_host_build(tmp_path):
    _device()
    host = tmp_path / "host.npz"
    code = ("from woof import backend; backend.install('host'); import numpy as np; "
            "import test_hex_flood_hand_gpu as t, test_hex_flood_hand_parity as p; "
            f"np.savez({str(host)!r}, **{{f'{{c}}/{{k}}': v for c in p.CASES "
            "for k, v in t._correct_words(c).items()})")
    run = subprocess.run([sys.executable, "-c", code], cwd=HERE, env=_child_env(WOOF_BACKEND="host"),
                         capture_output=True, text=True, timeout=900)
    assert run.returncode == 0, run.stderr[-4000:]
    ref = dict(np.load(host))
    got = {f"{c}/{k}": v for c in parity.CASES for k, v in _correct_words(c).items()}
    assert sorted(ref) == sorted(got)
    for k in ref:
        assert parity.same_words(got[k], ref[k]), k


def test_depths_stay_on_the_device():
    _device()
    import cupy as cp
    from _host_transfers import count_transfers
    z, o = parity.load("two_basins"), parity.load_owp("two_basins")
    g, h = parity.build(z, "correct")
    q = cp.asarray(g.node_values(z["discharge"][1]))
    alpha, beta = cp.asarray(g.node_values(z["params"][..., parity.ALPHA])), 0.6
    qc = cp.asarray(o["discharge"][0])
    st, dt = cp.asarray(o["stage_table"]), cp.asarray(o["discharge_table"])
    cat = cp.asarray(o["catchment_index"])
    h.depth_power_law(q, alpha, beta)
    h.depth_rating_curve(qc, st, dt, cat)
    cp.cuda.Device().synchronize()
    with count_transfers() as counts:
        a = h.depth_power_law(q, alpha, beta)
        b = h.depth_rating_curve(qc, st, dt, cat)
        r = h.on_raster(b)
        cp.cuda.Device().synchronize()
    assert isinstance(a, cp.ndarray) and a.shape == (g.n,) and b.shape == (g.n,) and r.shape == g.shape
    assert not counts, dict(counts)
