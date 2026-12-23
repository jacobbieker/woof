"""A captured graph on the host backend runs its work at every launch, and not
at capture.  It once ran the work at capture and nothing afterwards, so a
captured step was taken once and the run then stood still without an error."""

import shutil

import pytest

from test_host_backend import _run

pytestmark = pytest.mark.skipif(
    not any(shutil.which(c) for c in ("clang++", "g++", "c++")),
    reason="the host backend needs a C++ compiler")

_SETUP = '''
import numpy as np
import cupy as cp
CODE = r"""
extern "C" __global__ void bump(float* x, const float* w, float by, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = x[i] * 1.0009765625f + by * w[i];
}
"""
bump = cp.RawModule(code=CODE).get_function("bump")
half = cp.ElementwiseKernel("T a, float32 s", "T b", "b = a * s", "halved")
add = cp.ElementwiseKernel("T a", "T b", "b += a", "added")
N = 300

def capture(body):
    stream = cp.cuda.Stream(non_blocking=True)
    with stream:
        stream.begin_capture()
        assert stream.is_capturing()
        try:
            body()
        finally:
            graph = stream.end_capture()
    assert not stream.is_capturing()
    return graph
'''


def test_every_launch_runs_the_captured_work(tmp_path):
    _run(tmp_path, _SETUP + '''
def fields():
    x = cp.asarray(np.linspace(0, 1, N, dtype=np.float32))
    return dict(x=x, y=cp.zeros(N, cp.float32), z=cp.ones((3, 100), cp.float32), k=cp.zeros(1, cp.int64),
                c=cp.zeros((4, 8), cp.complex64), s=cp.zeros((), cp.float32))

def step(f):
    x, y, z = f["x"], f["y"], f["z"]
    f["k"] += 1
    w = cp.zeros(N, cp.float32)                 # a temporary, filled again at each launch
    w[::2] = x[::2] * 2 + f["k"]                # new arrays, a view, an in-place write
    bump(((N + 127) // 128,), (128,), (x, w, np.float32(0.25), np.int32(N)))
    cp.add(x, y, out=y)
    cp.add(x, y, y)                             # the output by position, by name, and ufunc.at
    cp.clip(y, -50, 50, y)
    cp.add.at(y, cp.asarray([0, 0, 2]), 1.5)
    y[4:8].data.copy_from(x[8:12].data, 16)     # a raw copy
    add(half(x, 0.5), y)
    z.reshape(-1)[:] = cp.where(y > 1, y, x)
    z[1].fill(3)
    spectrum = cp.fft.fft2(x[:32].reshape(4, 8).astype(cp.complex64), axes=(-2, -1))
    f["c"][...] = cp.fft.ifft2(spectrum, axes=(-2, -1))
    f["s"][...] = cp.sqrt(cp.maximum(z, 0)).sum() + x.max()

direct, graphed = fields(), fields()
graph = capture(lambda: step(graphed))
for name, value in fields().items():
    assert np.array_equal(value.get(), graphed[name].get()), f"the capture itself changed {name}"
for n in range(5):
    step(direct)
    graph.launch()
    for name in direct:
        a, b = direct[name].get(), graphed[name].get()
        assert a.tobytes() == b.tobytes(), (n, name)
assert int(graphed["k"][0]) == 5
''')


def test_host_functions_events_and_values_at_capture(tmp_path):
    _run(tmp_path, _SETUP + '''
calls, x, by = [], cp.zeros(2, cp.float32), np.ones(2, np.float32)
event = cp.cuda.Event()
def body():
    x[...] = x + cp.asarray(by)
    cp.cuda.get_current_stream().launch_host_func(calls.append, "called")
    event.record()
graph = capture(body)
assert not calls and event.t is None
by[:] = 100                                     # a captured node holds the value it was given
graph.launch(); graph.launch()
assert calls == ["called", "called"] and event.t is not None
assert x.get().tolist() == [2, 2]
''')


def test_work_that_cannot_be_replayed_raises(tmp_path):
    _run(tmp_path, _SETUP + '''
x = cp.arange(4, dtype=cp.float32)
for body in (lambda: x.get(), lambda: float(x[0]), lambda: bool(x[0] > 1), lambda: cp.asnumpy(x), lambda: x.tolist(),
             lambda: np.asarray(x)):
    try:
        capture(body)
    except RuntimeError as error:
        assert "during a graph capture" in str(error)
    else:
        raise AssertionError("a read back during a capture did not raise")
y = x + 1                                       # an abandoned capture leaves nothing behind
assert y.get().tolist() == [1, 2, 3, 4]
mask = cp.zeros(4, bool)
graph = capture(lambda: x[mask].sum())
mask[:2] = True
try:
    graph.launch()
except RuntimeError as error:
    assert "depends on the data" in str(error)
else:
    raise AssertionError("a data-dependent shape was replayed")
''')
