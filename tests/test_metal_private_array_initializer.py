"""A long private array declared with an initializer keeps what loops store to it, on any GPU.

Apple's shader compiler (macOS 26.5, M3 Max) read ``logical cld_layer__[36] = {}`` in CAM's out-of-line
``cldovrlap_`` as all zeros after a loop had stored the column's binary64 cloud comparisons into it: a
column with ice cloud above liquid cloud found no clear layer between them, kept one maximum-overlap region
instead of two, and Metal's strict CAM shortwave put 40 to 65 W/m2 more light on the ground than CUDA's
(native WRF's) from the same cloud.  The translator follows each such declaration with
``__woof_forget(name);`` (an unknown byte of the array stored back unchanged), so the compiler holds no
initial value to read in place of the stores; the array's words do not change.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from conftest import requires_gpu

ROOT = Path(__file__).resolve().parents[1]

_UNIT = r'''
extern "C" __global__ void k(const double* x, int* out) {
    int initialized[36] = {};
    int short_one[32] = {};
    int uninitialized[40];
    const int constant[40] = {1};
    __shared__ int shared[64];
    double pair[2][20] = {};
    for (int i = 0; i < 36; ++i) initialized[i] = x[i] > 0.;
    for (int i = 0; i < 32; ++i) short_one[i] = x[i] > 0.;
    for (int i = 0; i < 40; ++i) uninitialized[i] = i;
    shared[threadIdx.x] = constant[threadIdx.x % 40];
    pair[1][3] = x[0];
    out[0] = initialized[5] + short_one[3] + uninitialized[7] + shared[1] + (int)pair[1][3];
}
'''


def test_the_translator_forgets_long_initialized_private_arrays_only():
    pytest.importorskip("clang.cindex", reason="the translator needs libclang (pip install libclang)")
    from woof.backend import translate
    msl = translate.translate(_UNIT, unit="private_array_initializer", retain_subnormals=True).msl
    assert "int initialized[36] = {}; __woof_forget(initialized);" in msl
    assert "__woof_forget(pair);" in msl              # 2 x 20 elements
    for name in ("short_one", "uninitialized", "constant", "shared"):
        assert f"__woof_forget({name})" not in msl, name
    prelude = (ROOT / "woof" / "backend" / "metal" / "prelude.h").read_text(encoding="utf-8")
    assert "__woof_w[__woof_opaque_index(0)] = __woof_w[__woof_opaque_index(0)]" in prelude


def _cldovrlap() -> str:
    """CAM's own cldovrlap_, out of line, as the CAM unit compiles it on Metal."""
    text = (ROOT / "woof" / "core" / "kernels" / "cam3_emissivity.cu").read_text(encoding="utf-8")
    head = "__device__ int cldovrlap_(CamState* state, integer *lchnk, integer *ncol, integer *pcols,\n     integer *pver"
    start = text.index(head, text.index(head) + 1)            # the definition, after the prototype
    body = text[start:text.index("\n}\n", start) + 3]
    return body.replace("__device__ int cldovrlap_", "__device__ __noinline__ int cldovrlap_", 1)


_HARNESS = r'''
#define CAM_LEVELS 36
typedef int integer; typedef int logical; typedef double doublereal;
#define TRUE_ 1
#define FALSE_ 0
struct CamState { unsigned long long scratch_offset; unsigned char* scratch; };
struct CamScratchFrame{CamState* state;unsigned long long saved;__device__ CamScratchFrame(CamState* s):state(s),saved(s->scratch_offset){} __device__ ~CamScratchFrame(){state->scratch_offset=saved;}};
%s
extern "C" __global__ void overlap(const double* cld, const double* pint, int* regions, double* pmxrgn, unsigned char* ws,
                                   int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    CamState* state = (CamState*)(ws + 64 * i);
    int lchnk = 1, ncol = 1, pcols = 1, pver = 36, pverp = 37;
    cldovrlap_(state, &lchnk, &ncol, &pcols, &pver, &pverp, (double*)pint + 37 * i, (double*)cld + 36 * i, regions + i,
               pmxrgn + 37 * i);
}
'''


@pytest.mark.gpu
@requires_gpu
def test_cam_overlap_regions_of_ice_above_liquid_cloud(monkeypatch):
    """tests/test_cam_resonant_layer_gpu.py's overcast column: ice at 250-450 hPa, liquid at 700-920 hPa; two
    maximum-overlap regions, the first ending at the top of the first clear layer below the ice (CUDA's words)."""
    import cupy as cp
    from woof import backend
    if backend.active() == "mlx":
        from woof.backend.metal import loader
        monkeypatch.setattr(loader, "f64_mode", lambda *_: "soft")    # strict numerics' binary64
        monkeypatch.setenv("WOOF_INLINE_NOINLINE", "0")                  # cldovrlap_ stays out of line
    pw = (5000. + np.linspace(0., 1., 37) ** 1.2 * 92500.)          # interfaces, top down as CAM holds them
    p = .5 * (pw[1:] + pw[:-1])
    cloud = np.where(((p > 70000.) & (p < 92000.)) | ((p > 25000.) & (p < 45000.)), .8, 0.)
    n = 64
    regions, pmxrgn = cp.zeros(n, cp.int32), cp.zeros(n * 37, cp.float64)
    cp.RawKernel(_HARNESS % _cldovrlap(), "overlap")(
        (1,), (n,), (cp.asarray(np.tile(cloud, n)), cp.asarray(np.tile(pw, n)), regions, pmxrgn,
                     cp.zeros(64 * n, cp.uint8), np.int32(n)))
    first_clear = int(np.nonzero((cloud[:-1] > 0) & (cloud[1:] == 0))[0][0]) + 1   # 0-based layer
    assert cp.asnumpy(regions).tolist() == [2] * n
    got = cp.asnumpy(pmxrgn).reshape(n, 37)
    assert np.array_equal(got[:, 0], np.full(n, pw[first_clear] * 10.))
    assert np.array_equal(got[:, 1], np.full(n, pw[36] * 10.))
