"""The one compile site of woof.cmaq's kernels: no contraction, binary32 subnormals kept (gfortran's words)."""
from __future__ import annotations

from functools import lru_cache

from woof.cuda_subnormals import MARKER

OPTIONS = ("--std=c++17", "--fmad=false", "--ftz=false")


@lru_cache(maxsize=None)
def module(name, text):
    import cupy as cp
    from woof.certify.kernel_manifest import record_module
    from woof.cuda_subnormals import install
    install()  # CuPy appends -ftz=true after a RawModule's own options
    source = MARKER + text
    built = cp.RawModule(code=source, options=OPTIONS)
    record_module("woof.cmaq:" + name, source=source, options=OPTIONS, module=built)
    return built
