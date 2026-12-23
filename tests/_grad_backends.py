"""The backends the WRFPLUS TL/AD tests (tests/test_grad_wrfplus_*) run on.

Each probe runs in a child process per backend: the host C++ build, a CUDA
card (not woof's facade), and Metal through MLX: ``mlx`` runs the binary32
cases, ``mlx64`` every case, the binary64 ones on Metal's software binary64
at the other backends' limits.
"""
import shutil

import pytest


def _has_cuda() -> bool:
    try:
        import cupy  # noqa: F401
        return bool(getattr(cupy, "__woof_facade__", False)) is False and \
            cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


def _has_metal() -> bool:
    try:
        import mlx.core as mx
        return bool(mx.metal.is_available())
    except Exception:
        return False


HAVE_CXX = any(shutil.which(c) for c in ("clang++", "g++", "c++"))
BACKENDS = [pytest.param("host", marks=pytest.mark.skipif(not HAVE_CXX, reason="no C++ compiler")),
            pytest.param("cuda", marks=pytest.mark.skipif(not _has_cuda(), reason="no CUDA card")),
            pytest.param("mlx", marks=pytest.mark.skipif(not _has_metal(), reason="no Metal")),
            pytest.param("mlx64", marks=pytest.mark.skipif(not _has_metal(), reason="no Metal"))]


def child_backend(backend: str) -> str:
    """The WOOF_BACKEND of ``backend``'s child process."""
    return "mlx" if backend == "mlx64" else backend
