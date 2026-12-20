"""Device choice and arithmetic of a torch-4dvar run (woof_rda.torch_model.precision).

CUDA and the CPU keep float64 and the float64 gate tolerance exactly as before; MPS (the Metal GPU, which has no
float64) carries float32 with its own tolerances, recorded in the receipt's precision line.
"""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from woof_rda.torch_model import precision as P  # noqa: E402


def test_auto_takes_cuda_then_mps_then_cpu(monkeypatch):
    mps = type("M", (), {"is_available": staticmethod(lambda: True)})
    no_mps = type("M", (), {"is_available": staticmethod(lambda: False)})
    for cuda, has_mps, want in ((True, True, "cuda"), (False, True, "mps"), (False, False, "cpu")):
        monkeypatch.setattr(torch.cuda, "is_available", lambda c=cuda: c)
        monkeypatch.setattr(torch.backends, "mps", mps if has_mps else no_mps, raising=False)
        assert P.resolve_device("auto") == want
    assert P.resolve_device("cpu") == "cpu" and P.resolve_device("cuda:1") == "cuda:1"


def test_cuda_and_cpu_keep_the_float64_arithmetic_and_tolerance():
    from woof_rda.torch_model.fourdvar import GRADIENT_CHECK_RTOL

    for dev in ("cuda", "cuda:0", "cpu", torch.device("cpu")):
        p = P.precision_for(dev)
        assert p is P.PRECISIONS["float64"] and p.taylor_rtol == GRADIENT_CHECK_RTOL and p.on_host
        assert p.torch_dtype() is torch.float64


def test_mps_is_float32_on_the_device_with_float32_tolerances():
    for dev in ("mps", "mps:0", torch.device("mps")):
        p = P.precision_for(dev)
        assert p.name == "float32" and not p.on_host and p.torch_dtype() is torch.float32
        assert p.taylor_rtol == 0.05 and p.dot_rtol == 1e-4
    d = P.precision_for("mps").describe("float32")
    assert d["operators"] == d["control_and_B"] == d["solver"] == "float32" and d["arithmetic"] == "on the device"
    assert d["taylor_rtol"] == 0.05 and d["adjoint_dot_rtol"] == 1e-4
