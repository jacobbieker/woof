"""Morrison's dry reflectivity: one kernel, the words of the array arithmetic."""

from __future__ import annotations

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

import _numerics_child
from conftest import requires_gpu
from woof.core import refl as R

SHAPE = (23, 41, 49)      # not a whole number of thread blocks
NAMES = ("qv", "qr", "nr", "qs", "ns", "qg", "ng", "t", "p")
# The mass threshold and its neighbours, both zeros, subnormals, negatives, NaN, infinities, huge and tiny values.
LIMIT = np.float32(1.0e-9)
EDGES = np.array([0.0, -0.0, LIMIT, np.nextafter(LIMIT, np.float32(1)), np.nextafter(LIMIT, np.float32(0)),
                  1e-40, -1e-6, np.nan, np.inf, -np.inf, 1e-3, 5.0, 1e30, 1e-30, 3e38], np.float32)


def fields(edges: bool, seed: int = 11):
    """The nine inputs as float32 ``SHAPE`` arrays; ``edges`` replaces one value in twelve by an edge value."""
    rng = np.random.default_rng(seed)

    def log(low, high):
        return np.exp(rng.uniform(np.log(low), np.log(high), SHAPE))

    def mass():
        return np.where(rng.random(SHAPE) < 0.3, 0.0, log(1e-11, 1e-2))
    out = {"qv": log(1e-12, 2e-2), "t": rng.uniform(180, 320, SHAPE), "p": rng.uniform(1e3, 1.05e5, SHAPE)}
    for s in "rsg":
        out["q" + s], out["n" + s] = mass(), log(1e-2, 1e7)
    if edges:
        out = {k: np.where(rng.random(SHAPE) < 1 / 12, rng.choice(EDGES, SHAPE), v) for k, v in out.items()}
    with np.errstate(over="ignore"):
        return [np.ascontiguousarray(out[k], dtype=np.float32) for k in NAMES]


def both_routes(host, morr_rimed_ice):
    """``(launch_refl10cm_morrison_dry, array arithmetic)`` on CuPy arrays, as NumPy words."""
    rc = R.radar_init(morr_rimed_ice)
    f = dict(zip(NAMES, map(cp.asarray, host)))
    got, want = cp.empty(SHAPE, cp.float32), cp.empty(SHAPE, cp.float32)
    R.launch_refl10cm_morrison_dry(*(f[k] for k in NAMES), got, xam_r=rc.xam_r, xam_s=rc.xam_s, xam_g=rc.xam_g,
                                   gamma4=rc.xcrg[2], gamma7=rc.xcrg[3])
    R._refl10cm_morrison_dry_arrays(
        f["qv"], tuple((f["q" + s], f["n" + s]) for s in "rsg"), f["t"], f["p"], want,
        R._morrison_dry_species(rc.xam_r, rc.xam_s, rc.xam_g), float(rc.xcrg[2]), float(rc.xcrg[3]))
    return cp.asnumpy(got), cp.asnumpy(want)


@requires_gpu
@pytest.mark.parametrize("morr_rimed_ice", (0, 1))
@pytest.mark.parametrize("edges", (False, True))
def test_the_kernel_writes_the_words_of_the_array_arithmetic(edges, morr_rimed_ice):
    host = fields(edges)
    got, want = both_routes(host, morr_rimed_ice)
    nan = np.isnan(want)
    np.testing.assert_array_equal(np.isnan(got), nan)
    # Every word is equal but the payload of some NaNs, and those need an input no air has: infinite or NaN,
    # beyond 1e8, under 100 K or under 1 Pa.
    f = dict(zip(NAMES, host))
    same = ~nan | (np.all([np.abs(a) < 1e8 for a in host], axis=0) & (f["t"] > 100) & (f["p"] >= 1))
    from woof import backend, numerics
    if backend.active() == "mlx" and not numerics.is_strict():
        # Metal's fast numerics: 3 of 7,642,018 values differed, by at most 2 ulp.
        np.testing.assert_array_max_ulp(got[~nan], want[~nan], maxulp=2)
        assert (got[~nan] != want[~nan]).mean() < 1e-4
    else:
        np.testing.assert_array_equal(got.view(np.uint32)[same], want.view(np.uint32)[same])
    assert (nan & same).any() == edges
    assert (want > 0).any() and (want == -35).any() and nan.any() == edges


@requires_gpu
@pytest.mark.parametrize(*_numerics_child.MODES)
def test_the_words_hold_under_each_numerics(numerics, exact):
    """The battery runs strict whatever GPUWM_NUMERICS says; forecasts run fast by default.

    Since 1.2.12 a fast run off Metal takes a binary32 kernel of its own, held to 2e-3 dBZ by tests/test_binary32_default.py;
    WOOF_BINARY32=0 keeps the one judged here."""
    _numerics_child.run(__file__, ["test_the_kernel_writes_the_words_of_the_array_arithmetic"], numerics, exact,
                        env={"WOOF_BINARY32": "0"})


@requires_gpu
def test_cuda_and_metal_take_the_kernel():
    from woof import backend
    kernel = not getattr(cp, "__woof_facade__", False) or backend.active() == "mlx"
    assert R._one_kernel(cp.empty(SHAPE, cp.float32)) is kernel
    assert R._one_kernel(np.empty(SHAPE, np.float32)) is False
    out = cp.empty(SHAPE, cp.float32)
    assert R._one_kernel(out, (out, cp.empty(SHAPE, cp.float64))) is False
    assert R._one_kernel(out, (out, cp.empty(SHAPE[1:], cp.float32))) is False
