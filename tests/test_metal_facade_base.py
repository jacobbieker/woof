"""``ndarray.base`` on the Metal facade (woof/backend/facade/_array.py): by buffer, as woof's regional adjoint needs.

THE BREAKAGE THIS PREVENTS: the facade's ``base`` was always None, so woof's regional adjoint
(``woof.ad.regional.recorder._root_array``, which climbs ``.base`` to the owning buffer) took a view such
as ``held[:, aw:ny-aw, aw:nx-aw]`` for its own root: a buffer the size of the view with the strides of
its parent.  The gradient view built over it ran past its end, and storm32's adjoint-test died in a
segmentation fault in the first backward step on Metal (FU-13).  Every array over one buffer must reach
the same root, whatever order the arrays were made or died in, and the root covers the whole buffer.
"""

import copy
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


def _whole(root, st_bytes):
    return root is not None and root.base is None and int(root.nbytes) == st_bytes


def test_a_view_reaches_its_owner_and_an_owner_has_no_base(cp):
    a = cp.zeros((36, 32, 32), dtype=cp.float32)
    assert a.base is None
    v = a[:, 4:28, 4:28]
    assert v.base is a and v[:, 1:3].base is a
    assert a.reshape(36, 1024).base is a and a[None].base is a and a.T.base is a
    assert cp.exp(a).base is None


def test_a_dead_owner_is_replaced_by_one_whole_buffer_root(cp):
    v = cp.zeros((4, 8), dtype=cp.float32)[:, 2:6]   # the owner dies here
    gc.collect()
    r = v.base
    assert _whole(r, 4 * 8 * 4) and r.dtype == cp.float32 and v[1:].base is r
    assert v.view(cp.uint32).base is r                 # a reinterpreting view: the root keeps the buffer's dtype


def test_arrays_over_memptr_parts_of_one_buffer_share_its_root(cp):
    from woof.ad.regional.recorder import _root_array
    arena = cp.zeros(64, dtype=cp.float32)
    x = cp.ndarray((4, 4), dtype=cp.float32, memptr=arena.data + 64)
    assert _root_array(x) is arena and _root_array(x[:, 1:]) is arena
    tmp_ptr = cp.zeros(64, dtype=cp.float32).data       # the arena's array dies: only the pointer is left
    y = cp.ndarray((4, 4), dtype=cp.float32, memptr=tmp_ptr + 64)
    z = cp.ndarray((8,), dtype=cp.float32, memptr=tmp_ptr + 16)
    gc.collect()
    assert _whole(y.base, 64 * 4) and _root_array(z) is _root_array(y) and _root_array(y[1:]) is y.base


def test_the_regional_recorder_finds_a_views_buffer(cp):
    from woof.ad.regional.recorder import _root_array
    a = cp.zeros((4, 10, 12), dtype=cp.float32)
    v = a[:, 2:8, 2:10]
    root = _root_array(v)
    assert root is a and int(v.data.ptr) - int(root.data.ptr) == (2 * 12 + 2) * 4


def test_a_deep_copy_has_its_own_root(cp):
    a = cp.zeros((4, 6), dtype=cp.float32)
    holder = {"a": a, "v": a[:, 1:4]}
    c = copy.deepcopy(holder)
    assert c["v"].base is not a and c["v"].base is not None and c["v"].base._st is c["v"]._st


def test_set_shape_and_strides_rewrites_a_views_metadata_inside_its_buffer(cp):
    v = cp.zeros((4, 6))[:, 1:4]
    v._set_shape_and_strides((3, 4), (8, 32), True, False)
    assert v.shape == (3, 4) and v.strides == (8, 32)
    with pytest.raises(ValueError):
        v._set_shape_and_strides((3, 4), (8,), True, False)
    with pytest.raises(ValueError):
        v._set_shape_and_strides((4, 6), (48, 8), True, False)    # past the end of the 24-element buffer


def test_pinned_memory_stages_a_device_array_through_the_host(cp):
    # cupy.cuda.PinnedMemory(size, flags): the regional adjoint's host checkpoints (woof.ad.regional.cases'
    # _PinnedSlab) stage the model state through one
    import numpy as np
    a = cp.arange(12, dtype=cp.float64).reshape(3, 4)
    pm = cp.cuda.PinnedMemory(a.nbytes, 0)
    host = np.frombuffer(pm, dtype=np.float64, count=a.size).reshape(a.shape)
    a.get(out=host)
    b = cp.empty_like(a)
    b.set(host)
    assert (b.get() == np.arange(12.0).reshape(3, 4)).all()
    # the bytes go through the C buffer protocol (an ndarray), not a Python-level __buffer__, which 3.11 ignores
    assert isinstance(pm, np.ndarray) and len(pm) == pm.size == a.nbytes and int(pm) == pm.ptr == host.ctypes.data
    staged = np.ndarray((3, 4), dtype=np.float64, buffer=cp.cuda.alloc_pinned_memory(a.nbytes))
    a.get(out=staged)
    assert (staged == host).all() and memoryview(pm).nbytes == a.nbytes


def test_an_array_over_a_dropped_pinned_block_stays_page_locked(cp):
    # NumPy collapses np.frombuffer(block)'s base past the block object, so a finaliser on that object freed
    # the block under the array: tilestream refused its own stores and halo arrays as pageable memory
    # (PageableHostMemoryError in the streamed radiation, ozone and firebrand routes).
    import numpy as np
    from tilestream.gather import is_pinned, pinned_copy
    staged = pinned_copy(np.arange(24, dtype=np.float32).reshape(2, 3, 4))
    typed = np.frombuffer(cp.cuda.alloc_pinned_memory(96), dtype=np.float32)
    view = staged[1]
    gc.collect()
    assert is_pinned(staged) and is_pinned(typed) and is_pinned(view)
    del staged
    gc.collect()
    assert is_pinned(view) and (view == np.arange(12, 24, dtype=np.float32).reshape(3, 4)).all()
    address = view.ctypes.data
    del view
    gc.collect()
    assert cp.cuda.runtime.pointerGetAttributes(address).type != cp.cuda.runtime.memoryTypeHost


def test_isposinf_and_isneginf(cp):
    import numpy as np
    values = [np.inf, -np.inf, np.nan, 0.0, -0.0, 1.5]
    for dtype in (np.float32, np.float64):
        a = cp.asarray(np.array(values, dtype=dtype))
        assert cp.asnumpy(cp.isposinf(a)).tolist() == [True, False, False, False, False, False]
        assert cp.asnumpy(cp.isneginf(a)).tolist() == [False, True, False, False, False, False]
    assert not cp.asnumpy(cp.isposinf(cp.arange(3))).any()


def test_a_pinned_host_buffer_is_page_locked(cp):
    # The streamed relocation asks for pinned=True; without cupy.cuda.pinned_memory it raised.
    from tilestream.gather import is_pinned
    from woof.io.restart import HostBuffer
    buffer = HostBuffer(64, pinned=True)
    view = buffer.view((4,), "float32", offset=16)
    assert buffer.pinned
    buffer.release()
    gc.collect()
    assert is_pinned(view)
