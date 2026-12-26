"""The host facade's ElementwiseKernel on a non-contiguous output.

CuPy's output parameters are read-write: ``"if (x < 0.0f) x = 0.0f;"``
reads ``x`` before it writes it.  The host facade stages a non-contiguous
output (a strided view) through a contiguous buffer; that buffer was
``np.empty``, so the kernel read uninitialised memory and copied it back
into the view.  microphysics_zero_out runs exactly that kernel on each
field's boundary ring (``field[:, 0, :]`` and friends), so on the host
backend the moisture fields picked up garbage on the ring after step 1 and
the surface layer went non-finite at step 2 of a full-physics forecast
that CUDA runs cleanly.
"""
from tests.test_host_backend import _run, pytestmark  # noqa: F401  (the C++ compiler skip)


def test_noncontiguous_output_keeps_its_values(tmp_path):
    out = _run(tmp_path, r'''
floor = cp.ElementwiseKernel("", "float32 x", "if (x < 0.0f) x = 0.0f;", "floor_zero_t")
below = cp.ElementwiseKernel("float32 t", "float32 x", "if (x < t) x = 0.0f;", "zero_below_t")
host = (np.arange(4 * 6 * 7, dtype=np.float32).reshape(4, 6, 7) - 20.0) * 0.5
field = cp.asarray(host)
for ring in (field[:, 0, :], field[:, 5, :], field[:, :, 0], field[:, :, 6]):
    assert not ring.flags.c_contiguous
    floor(ring)
want = host.copy()
for ring in (want[:, 0, :], want[:, 5, :], want[:, :, 0], want[:, :, 6]):
    ring[ring < 0] = 0.0
out["floor"] = bool(np.array_equal(cp.asnumpy(field), want))
inner = field[:, 1:5, 1:6]
below(np.float32(30.0), inner)
want[:, 1:5, 1:6][want[:, 1:5, 1:6] < 30.0] = 0.0
out["below"] = bool(np.array_equal(cp.asnumpy(field), want))
''')
    assert out == {"floor": True, "below": True}, out
