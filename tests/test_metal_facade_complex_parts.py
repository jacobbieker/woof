"""``.real`` / ``.imag`` of a complex array through the Metal facade are views.

CuPy (and NumPy) give the parts of a complex array as views over its storage,
so ``z.real[...] = a`` fills the real parts of ``z``.  The facade used to hand
back host copies, and such a write was silently lost: the gfs_v17 radiation
tangent-linear twin packs its (value, tangent) tables that way and read zeros
on Metal (NaN fluxes).  These pin the view semantics, read and write.
"""

import importlib.util

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(importlib.util.find_spec("mlx") is None,
                                reason="needs mlx (Apple silicon)")


@pytest.fixture
def cp():
    from woof import backend
    if backend.active() != "mlx":
        pytest.skip("runs under WOOF_BACKEND=mlx")
    import cupy
    return cupy


@pytest.mark.parametrize("dtype", [np.complex128, np.complex64])
def test_writes_through_real_and_imag_land_in_the_array(cp, dtype):
    a = np.arange(12, dtype=np.float64).reshape(3, 4) * 0.5 + 1
    z = cp.zeros((3, 4), dtype)
    z.real[...] = cp.asarray(a.astype(z.real.dtype))
    z.imag[...] = cp.asarray((-a).astype(z.real.dtype))
    want = (a - 1j * a).astype(dtype)
    np.testing.assert_array_equal(z.get(), want)


@pytest.mark.parametrize("dtype", [np.complex128, np.complex64])
def test_real_and_imag_read_the_parts_of_a_view(cp, dtype):
    h = (np.arange(20) + 1j * (100 + np.arange(20))).astype(dtype).reshape(4, 5)
    z = cp.asarray(h)
    for sl in (np.s_[:], np.s_[1:, ::2], np.s_[::-1, 3]):
        np.testing.assert_array_equal(z[sl].real.get(), h[sl].real)
        np.testing.assert_array_equal(z[sl].imag.get(), h[sl].imag)
    z[1:, ::2].imag[...] = 0
    h[1:, ::2].imag = 0
    np.testing.assert_array_equal(z.get(), h)


def test_real_of_a_real_array_is_itself_and_imag_is_zeros(cp):
    x = cp.asarray(np.array([1.0, 2.0]))
    assert x.real is x
    np.testing.assert_array_equal(x.imag.get(), [0.0, 0.0])
