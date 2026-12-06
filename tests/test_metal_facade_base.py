"""``ndarray.base`` on the Metal facade follows CuPy's (woof/backend/facade/_array.py).

THE BREAKAGE THIS PREVENTS: the facade's ``base`` was always None, so woof's regional adjoint
(``woof.ad.regional.recorder._root_array``, which climbs ``.base`` to the owning buffer) took a view such
as ``held[:, aw:ny-aw, aw:nx-aw]`` for its own root: a buffer the size of the view with the strides of
its parent.  The gradient view built over it ran past its end, and storm32's adjoint-test died in a
segmentation fault in the first backward step on Metal (FU-13).
"""

import gc
import importlib.util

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


def test_a_view_reaches_its_owner_and_an_owner_has_no_base(cp):
    a = cp.zeros((36, 32, 32), dtype=cp.float32)
    assert a.base is None
    v = a[:, 4:28, 4:28]
    assert v.base is a and v[:, 1:3].base is a
    assert a.reshape(36, 1024).base is a and a[None].base is a and a.T.base is a
    assert cp.exp(a).base is None


def test_an_array_over_memptr_has_no_base_as_in_cupy(cp):
    a = cp.zeros(64, dtype=cp.float32)
    assert cp.ndarray((10,), dtype=cp.float32, memptr=a.data + 40).base is None
    x = cp.ndarray((8,), dtype=cp.float64, memptr=cp.zeros(8).data)
    assert x.base is None and x[2:].base is not None and x[2:].base.size == 8


def test_a_view_that_outlives_its_owner_still_reaches_the_whole_buffer(cp):
    b = cp.zeros(8)[2:6]
    gc.collect()
    assert b.base is not None and b.base.size == 8 and b[1:3].base is b.base


def test_the_regional_recorder_finds_a_views_buffer(cp):
    from woof.ad.regional.recorder import _root_array
    a = cp.zeros((4, 10, 12), dtype=cp.float32)
    v = a[:, 2:8, 2:10]
    root = _root_array(v)
    assert root is a and int(v.data.ptr) - int(root.data.ptr) == (2 * 12 + 2) * 4


def test_set_shape_and_strides_rewrites_a_views_metadata(cp):
    v = cp.zeros((4, 6))[:, 1:4]
    v._set_shape_and_strides((3, 4), (8, 32), True, False)
    assert v.shape == (3, 4) and v.strides == (8, 32)
