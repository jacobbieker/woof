"""WOOF_HEX_NUMERICS in the hex simplified physics and stochastic kernels.

These units build through CuPy ``RawModule`` with no numeric flag.  Strict
builds them without FMA contraction or flush-to-zero; fast, the default, is
the same ``RawModule`` call as before.  The device test runs one child
process per mode, each comparing the engine's modules word for word with
modules built here from the same sources.
"""

import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

from woof.hex import numerics


def test_fast_is_the_unchanged_rawmodule_call(monkeypatch):
    calls = []
    fake = types.ModuleType("cupy")
    fake.RawModule = lambda **kwargs: calls.append(kwargs) or "module"
    fake.cuda = types.SimpleNamespace(Device=lambda: types.SimpleNamespace(id=0))
    monkeypatch.setitem(sys.modules, "cupy", fake)
    monkeypatch.setattr(numerics, "_mode", "fast")
    from woof.hex import stochastic
    from woof.hex.ad.compiled import simplified_physics as SP
    monkeypatch.setattr(SP, "_MODULES", {})
    bound = numerics._bound
    assert stochastic._module.__wrapped__(0) == "module"
    assert SP.module("land") == "module"
    assert [sorted(c) for c in calls] == [["code", "options"], ["backend", "code", "options"]]
    assert calls[0]["options"] == ("--std=c++17",)
    assert calls[1] == {"code": SP.LAND_SOURCE, "options": ("--std=c++14",), "backend": "nvrtc"}
    # fast must not bind the engine: that would override GPUWM_NUMERICS
    assert numerics._bound == bound


def test_strict_from_the_environment_alone_names_the_engine():
    """A CuPy ufunc compiles before the first hex kernel and fixes the
    engine's mode, so strict is named when the hex modules are imported."""
    code = ("import os; from woof.hex import stochastic; from woof.hex.ad.compiled import simplified_physics;"
            "from woof import numerics; assert numerics.mode() == 'strict'")
    _run(code, "strict")


_CHILD = r"""
import hashlib, sys
from pathlib import Path
import numpy as np
import cupy as cp
from woof.hex import numerics, stochastic
from woof.hex.ad.compiled import simplified_model, simplified_physics as SP

strict = numerics.is_strict()
flags = ("--fmad=false",) if strict else ()

def reference(source, std="--std=c++14"):
    return cp.RawModule(code=source, options=(std, *flags), backend="nvrtc")

NZ, NC, DT = 30, 512, 60.0
rng = np.random.default_rng(7)
lev = lambda lo, hi: cp.asarray((lo + (hi - lo) * rng.random((NZ, NC))).astype(np.float32))
col = lambda lo, hi: cp.asarray((lo + (hi - lo) * rng.random(NC)).astype(np.float32))
z = cp.asarray(np.repeat((np.cumsum(40.0 * 1.1 ** np.arange(NZ)))[:, None], NC, 1).astype(np.float32))
dz = cp.asarray(np.repeat((40.0 * 1.1 ** np.arange(NZ))[:, None], NC, 1).astype(np.float32))
pres = 1.0e5 * cp.exp(-z / 8000.0)
exner = (pres / 1.0e5) ** cp.float32(0.2857)
theta = cp.float32(288.0) + cp.float32(3.5e-3) * z + lev(-0.5, 0.5)
rho = pres / (cp.float32(287.0) * theta * exner)
qv, qc, qi = lev(0.0, 9e-3), lev(0.0, 3e-4), lev(0.0, 6e-5)
dp = rho * cp.float32(9.80665) * dz
u, v = lev(-10.0, 20.0), lev(-10.0, 10.0)
tskin, keep = col(270.0, 300.0), cp.ones(NC, cp.float32)

def schemes():
    rad = SP.SimplifiedRadiationF32(NZ, NC, NC, DT)
    bl = SP.SimplifiedSurfaceBoundaryLayerF32(NZ, NC, NC, DT)
    land = SP.ForceRestoreLandF32(NC, NC, DT)
    th, sw, lw = rad.forward(theta, qv, qc, qi, qi, qi, rho, exner, dz, dp, tskin, col_cosz, keep)
    o = bl.forward(u, v, th, qv, rho, pres, exner, z, dz, tskin, smois, vegfra, land_mask, z0, keep)
    ts, t1 = land.forward(tskin, tsoil, tdeep, sw, lw, o["chv"], th[0].copy(), qv[0].copy(), rho[0].copy(),
                          pres[0].copy(), z[0].copy(), albedo, smois, vegfra, land_mask, keep)
    return [th, sw, lw, *(o[k] for k in sorted(o)), ts, t1]

col_cosz, smois, vegfra = col(-0.25, 0.95), col(0.08, 0.38), col(0.0, 1.0)
land_mask = (col(0.0, 1.0) > 0.3).astype(cp.float32)
z0, albedo, tsoil, tdeep = col(2e-4, 0.6), col(0.08, 0.28), col(270.0, 300.0), col(270.0, 300.0)

NE, ME = 1536, 7
eoc = cp.asarray(rng.integers(0, NE, (NC, ME)).astype(np.int32))
we = cp.asarray((rng.random((NC, ME)) - 0.5).astype(np.float32))
wn = cp.asarray((rng.random((NC, ME)) - 0.5).astype(np.float32))
ue = (10.0 * rng.standard_normal((NZ, NE))).astype(np.float32)
ue[0] = np.float32(1.0e-40)  # subnormal winds: a flushing build reconstructs zero
ue = cp.asarray(ue)

def wind(module):
    uc, vc = cp.empty((NZ, NC), cp.float32), cp.empty((NZ, NC), cp.float32)
    n = NZ * NC
    module.get_function("edge_to_cell_uv_f32")(((n + 255) // 256,), (256,), (
        np.int32(NZ), np.int32(NC), np.int32(NC), np.int32(NE), np.int32(ME), eoc, we, wn, ue, uc, vc))
    return [uc, vc]

def harmonics():
    lat = np.arcsin(rng_h.uniform(-1.0, 1.0, 3000))
    lon = rng_h.uniform(0.0, 2.0 * np.pi, 3000)
    h = stochastic.PointHarmonics(lat, lon, 24)
    coeffs = cp.asarray(rng_h.standard_normal((h.modes, 3)).astype(np.float32))
    out = cp.empty((3000, 3), cp.float32)
    h.synthesize(coeffs, out, 24, 3000, 3)
    return [h.basis, out]

words = lambda arrays: [cp.asnumpy(a).tobytes() for a in arrays]

rng_h = np.random.default_rng(11)
# the wind unit exactly as SimplifiedPhysicsRegionalModel builds it
if strict:
    winds = numerics.strict_module(simplified_model._WIND_SOURCE, module_key="test:wind", filename="wind.cu",
                                   options=("--std=c++14",))
else:
    winds = cp.RawModule(code=simplified_model._WIND_SOURCE, options=("--std=c++14",), backend="nvrtc")
engine = [words(schemes()), words(wind(winds)), words(harmonics())]

dev = int(cp.cuda.Device().id)
for name, source in (("radiation", SP.RADIATION_SOURCE), ("surface-bl", SP.SURFACE_BL_SOURCE),
                     ("land", SP.LAND_SOURCE)):
    SP._MODULES[(name, dev, "f32")] = reference(source)
stochastic._module.cache_clear()
direct = reference(Path(stochastic.__file__).with_name("stochastic.cu").read_text(), "--std=c++17")
stochastic._module = lambda device: direct
rng_h = np.random.default_rng(11)
want = [words(schemes()), words(wind(reference(simplified_model._WIND_SOURCE))), words(harmonics())]

assert engine[0] == want[0], "simplified physics"
assert engine[2] == want[2], "stochastic"
if strict:
    # RawModule cannot build without flush-to-zero, so the winds differ
    # from the reference exactly where the input is subnormal
    got = [np.frombuffer(w, np.float32).reshape(NZ, NC) for w in engine[1]]
    ref = [np.frombuffer(w, np.float32).reshape(NZ, NC) for w in want[1]]
    for g, r in zip(got, ref):
        assert g[1:].tobytes() == r[1:].tobytes(), "winds"
        assert np.count_nonzero(g[0]) > 0 and np.count_nonzero(r[0]) == 0, "subnormals"
else:
    assert engine[1] == want[1], "winds"
print(*(hashlib.sha256(b"".join(group)).hexdigest() for group in engine))
"""


def _run(code: str, mode: str) -> list:
    env = {k: v for k, v in os.environ.items()
           if k not in ("GPUWM_NUMERICS", "WOOF_HEX_NUMERICS", "GPUWM_WRF_EXACT", "WOOF_DETERMINISTIC")}
    if mode == "strict":
        env["WOOF_HEX_NUMERICS"] = "strict"
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, (str(Path(__file__).parents[1]), env.get("PYTHONPATH"))))
    done = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=900)
    assert done.returncode == 0, done.stderr[-4000:]
    return done.stdout.split()


def test_strict_and_fast_words_on_the_device():
    cp = pytest.importorskip("cupy")
    from woof import backend
    if backend.active() != "cuda" or not cp.cuda.runtime.getDeviceCount():
        pytest.skip("compares NVRTC builds: needs a CUDA card")
    fast, strict = _run(_CHILD, "fast"), _run(_CHILD, "strict")
    assert all(a != b for a, b in zip(fast, strict)), "strict did not change the build"
