"""RRTMG-K radiation (14/14) runs with the fast defaults on, on the WRF route and on hex columns.

Breakage this prevents: `woof go` with 14/14 stopped at its first shortwave call: the K engine was asked for the
legacy RRTMG fast module, which does not hold K's kernels.  The conftest forces strict numerics, where that module is
off, so each route runs in its own process.  K's longwave does take the fast module, and WRF's driver step forms the
shortwave tendency from the total less the longwave, so words may differ from those of ``GPUWM_RRTMG_FAST=0``; both
fields are held to it within 1e-4 of their peak.
"""
import os
import subprocess
import sys

import pytest

from conftest import requires_gpu

_HEAD = """
import os
import numpy as np
import woof  # WOOF_BACKEND's cupy
import cupy as cp
from woof import numerics
assert numerics.mode() == "fast", numerics.mode()

def host(x):
    return cp.asnumpy(x).copy()
"""

_WRF = """
from dataclasses import replace
from tilestream import harness
from test_rrtmgk_ozone_routing import _k_tree
from woof.core.rrtmgk import RRTMGKRadiation
from woof.core.radiation_composition import retained_ozone_adapter
cfg = replace(_k_tree().root.run, nx=12, ny=12, moist=True, mp_physics=10, radt=.2, dt=3., o3input=0)

def run():
    state, driver = harness.make_physics_state(cfg, 104)
    state.elapsed_seconds = 0.
    driver.compute(state, cfg)
    assert isinstance(retained_ozone_adapter(driver.radiation_callable), RRTMGKRadiation)
    return host(driver.rthratensw), host(driver.rthratenlw)
"""

_HEX = """
import test_hex_rrtmgk_gpu as K

def run():
    seam = K._build(K._physics())
    K._run(seam, steps=1)
    assert isinstance(seam._driver.radiation_callable, K.RRTMGKRadiation)
    return host(seam._driver.rthratensw), host(seam._driver.rthratenlw)
"""

_TAIL = """
default = run()
os.environ["GPUWM_RRTMG_FAST"] = "0"
ordinary = run()
for name, a, b in zip(("shortwave", "longwave"), default, ordinary):
    assert np.isfinite(a).all() and np.abs(a).max() > 0, name
    print(name, "peak", np.abs(a).max(), "largest difference", np.abs(a - b).max())
    assert np.abs(a - b).max() <= 1e-4 * np.abs(b).max(), name
print("ok")
"""


@requires_gpu
@pytest.mark.parametrize("route", ["wrf", "hex"])
def test_rrtmgk_radiates_with_the_fast_defaults_on(route):
    env = {k: v for k, v in os.environ.items() if k not in ("GPUWM_RRTMG_FAST", "WOOF_FWD_SPEED_ALL", "GPUWM_WRF_EXACT")}
    env.update(GPUWM_NUMERICS="fast", WOOF_FAST_DEFAULTS="1",
               PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
    code = _HEAD + {"wrf": _WRF, "hex": _HEX}[route] + _TAIL
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=2400)
    print(proc.stdout)
    assert proc.returncode == 0 and "ok" in proc.stdout, proc.stderr[-3000:]
