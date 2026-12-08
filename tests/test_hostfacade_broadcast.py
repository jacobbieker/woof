"""The host facade's ``broadcast_to`` at the input's own shape is a writable view, as CuPy's is.

Breakage this prevents: woof's physics driver builds its surface fields as
``ascontiguousarray(broadcast_to(asarray(x), shape))`` (``physics._as_2d``).
NumPy's same-shape broadcast view is read-only and ``ascontiguousarray`` hands
it back unchanged, so ``initialize_wrfinput_physics`` writing ``XLAND`` failed
with "assignment destination is read-only" on ``WOOF_BACKEND=host`` (the
4D-Var CLI's full-physics forecast, 4D.6.A4).
"""

import numpy as np

from woof.backend import hostfacade as hf


def test_same_shape_broadcast_is_a_writable_view_as_cupy_s():
    x = np.arange(12, dtype=np.float32).reshape(3, 4)
    d = hf.asarray(x)   # the upload: a copy
    a = hf.ascontiguousarray(hf.broadcast_to(d, (3, 4)))
    a[...] = 2.0
    assert hf.asnumpy(a).tolist() == [[2.0] * 4] * 3
    assert hf.asnumpy(d)[2, 3] == 2.0   # shares the device array's memory, as CuPy's view does
    assert x[2, 3] == 11.0   # the host input is not written, as an upload is not
    b = hf.ascontiguousarray(hf.broadcast_to(hf.asarray(np.float32(1.0)), (2, 2)))
    b[0, 0] = 5.0
    assert hf.asnumpy(b).tolist() == [[5.0, 1.0], [1.0, 1.0]]
    c = hf.asarray(x)
    assert hf.ascontiguousarray(c) is c   # a writable contiguous array is not copied
