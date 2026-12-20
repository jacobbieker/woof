"""torch-4dvar in emulated float64 (``precision="ff64"``, ``--mps-precision ff64``; FU-S3b).

THE BREAKAGES THESE PREVENT:
  - an ff64 solve that is not the float64 solve: with the same float32 model and the same float32 increment map, the
    ff64 device path (B, operators, control and L-BFGS in double-float) takes the host float64 solver's iterates to
    1e-12 in J at every iteration (measured 2e-14); the float32 device path is 1e-7 away;
  - an ff64 run whose receipt gates are float32 ones: B's dot test is judged at 1e-12, the run is repeatable bit for
    bit, zero in gives zero out, J falls, and the precision line says which parts are double-float and which stay in
    the model's dtype; on the Metal GPU too;
  - ff64 leaking onto CUDA/CPU or becoming the MPS default: the CLI refuses --mps-precision ff64 off the Metal GPU,
    and without an override the CPU receipt is the host float64 one.
"""
from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from test_torch_device_4dvar import _run  # noqa: E402
from woof_rda.errors import RefusedInputError  # noqa: E402
from woof_rda.torch_model import fourdvar as F  # noqa: E402

MPS = getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available()


def _J(r):
    return np.array([h["J"] for h in r["solver"]["history"]])


def _check_ff64(r):
    p = r["precision"]
    assert p["model"] == "float32" and p["operators"] == p["control_and_B"] == p["solver"] == "ff64"
    assert "model_precision" in p["emulated_float64"] and "L-BFGS" in p["emulated_float64"]["double_float"]
    assert r["adjoint_dot_test"]["rtol"] == 1e-12 and r["adjoint_dot_test"]["passed"], r["adjoint_dot_test"]
    assert r["gradient_check"]["passed"], r["gradient_check"]
    assert r["zero_in_zero_out"]["passed"]
    assert r["repeat"]["J_equal"] and r["repeat"]["gradient_equal"]
    assert r["solver"]["J_final"] < r["solver"]["J_init"]
    assert r["solver"]["name"].startswith("run_device_4dvar_lbfgs") and r["solver"]["arithmetic"] == "ff64"


class _IncrementMap32(F.IncrementMap):
    """The host path's increment map in float32, as the device paths run it (the model's dtype)."""

    def __init__(self, *a, dtype=None, **k):
        super().__init__(*a, dtype=torch.float32, **k)


def test_ff64_takes_the_host_float64_iterates(tmp_path, monkeypatch):
    with monkeypatch.context() as m:
        m.setattr(F, "IncrementMap", _IncrementMap32)
        host = _run(tmp_path / "h", dtype=torch.float32, max_iters=6, gradient_check_directions=-1)
    assert host["solver"]["name"] == "run_global_4dvar_lbfgs"
    ff = _run(tmp_path / "f", dtype=torch.float32, precision="ff64", max_iters=6)
    f32 = _run(tmp_path / "s", dtype=torch.float32, precision="float32", max_iters=6, gradient_check_directions=-1)
    hj, fj, sj = _J(host), _J(ff), _J(f32)
    assert len(hj) == len(fj) >= 4
    np.testing.assert_allclose(fj, hj, rtol=1e-12)
    assert np.max(np.abs(sj[:len(hj)] - hj[:len(sj)]) / hj[:len(sj)]) > 1e-9      # float32 is not
    _check_ff64(ff)
    for fam, mm in host["solver"]["obs_final"].items():
        assert ff["solver"]["obs_final"][fam]["n_accepted"] == mm["n_accepted"]


def test_cli_refuses_ff64_off_the_metal_gpu(tmp_path):
    from woof_rda.torch_model.cli import main_4dvar

    with pytest.raises(RefusedInputError, match="mps-precision"):
        main_4dvar(["--model", "toy", "--start", "2023-03-31T09:00:00Z", "--obs", str(tmp_path), "--frames",
                    str(tmp_path), "--out-dir", str(tmp_path / "o"), "--device", "cpu", "--mps-precision", "ff64"])


@pytest.mark.skipif(not MPS, reason="needs the Metal GPU (torch MPS)")
def test_mps_ff64_on_the_metal_gpu(tmp_path):
    r = _run(tmp_path, device="mps", dtype=torch.float32, precision="ff64", max_iters=6)
    assert r["device"].startswith("mps")
    _check_ff64(r)


@pytest.mark.parametrize("dev", ["cpu", pytest.param("mps", marks=pytest.mark.skipif(not MPS, reason="needs MPS"))])
def test_soft_clip_percentiles_under_deterministic_algorithms(dev, monkeypatch):
    """The 99.9th percentile of the soft clip equals NumPy's, in float32 (also above torch.quantile's size limit) and
    in double-float, with torch's deterministic algorithms on (no kthvalue: it has no deterministic MPS kernel)."""
    from woof_rda.torch_model import device_solver as DS
    from woof_rda.torch_model.ff import FF

    a = np.abs(np.random.default_rng(3).normal(size=5003))
    a32 = a.astype(np.float32)
    prev = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        f = FF.from_float64(a, dev)
        assert DS._percentile_999_ff(f) == pytest.approx(float(np.percentile(f.numpy(), 99.9)), rel=1e-15)
        monkeypatch.setattr(DS, "QUANTILE_MAX", 100)
        got = DS._percentile_999(torch.as_tensor(a32).to(dev))
        assert got == pytest.approx(float(np.percentile(a32.astype(np.float64), 99.9)), rel=1e-6)
    finally:
        torch.use_deterministic_algorithms(prev)
