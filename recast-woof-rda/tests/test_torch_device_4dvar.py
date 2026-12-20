"""torch-4dvar with B, the operators, the control and the solver on the device (float32 on the Metal GPU).

THE BREAKAGES THESE PREVENT:
  - the device solve drifting from the host one: the device path run in float64 on the CPU takes the host solver's
    iterates (J at every iteration to rounding), so the torch L-BFGS is the same algorithm;
  - a float32 device solve that does not minimise or whose gradient is not the cost's: on the CPU and on the Metal GPU
    the gradient check passes at the float32 tolerance (0.05), J falls, and two first gradients are bitwise equal;
  - the CUDA/CPU float64 path changing: without an override the CPU receipt is the host one it always was.
"""
from __future__ import annotations

from dataclasses import replace

import pytest

torch = pytest.importorskip("torch")

from test_torch_4dvar import SMALL_B, T0, _frame, _schema, _static, _write_obs, toy_step  # noqa: E402
from woof_rda.torch_model import CallableModel, run_torch_4dvar  # noqa: E402
from woof_rda.torch_model.precision import PRECISIONS  # noqa: E402

MPS = getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available()


def _run(tmp_path, *, device="cpu", dtype=torch.float64, precision=None, **kw):
    sch = _schema()
    obs = tmp_path / "obs"
    obs.mkdir(parents=True, exist_ok=True)
    _write_obs(obs, sch)
    m = CallableModel(toy_step, sch, n_history=1, dtype=dtype, device=device, name="toy")
    f12, f6 = _frame(sch, -1.0), _frame(sch, -0.5)
    return run_torch_4dvar(m, static=_static(sch), history=[f6], background_from=[f12, f6], start=T0, window_hours=6,
                           obs_dir=obs, out_dir=tmp_path / "out", max_iters=kw.pop("max_iters", 4),
                           b_options=SMALL_B, log=lambda *a: None, precision=precision, write_outputs=False, **kw)


def test_device_path_in_float64_takes_the_host_solvers_iterates(tmp_path):
    host = _run(tmp_path / "h", gradient_check_directions=-1)
    dev = _run(tmp_path / "d", precision=replace(PRECISIONS["float64"], on_host=False), gradient_check_directions=-1)
    assert host["solver"]["name"] == "run_global_4dvar_lbfgs"
    assert dev["solver"]["name"].startswith("run_device_4dvar_lbfgs")
    hj = [h["J"] for h in host["solver"]["history"]]
    dj = [h["J"] for h in dev["solver"]["history"]]
    assert len(hj) == len(dj) >= 3
    assert dj == pytest.approx(hj, rel=1e-9)
    assert dev["first"]["J"] == pytest.approx(host["first"]["J"], rel=1e-12)
    for fam, m in host["solver"]["obs_final"].items():
        assert dev["solver"]["obs_final"][fam]["n_accepted"] == m["n_accepted"]


def _check_float32(r):
    assert r["precision"]["operators"] == r["precision"]["control_and_B"] == r["precision"]["solver"] == "float32"
    assert r["precision"]["arithmetic"] == "on the device"
    assert r["gradient_check"]["rtol"] == 0.05 and r["gradient_check"]["passed"], r["gradient_check"]
    assert r["zero_in_zero_out"]["passed"]
    assert r["repeat"]["J_equal"] and r["repeat"]["gradient_equal"]
    assert r["solver"]["J_final"] < r["solver"]["J_init"]
    assert r["solver"]["name"].startswith("run_device_4dvar_lbfgs")


def test_float32_device_path_on_the_cpu(tmp_path):
    _check_float32(_run(tmp_path, dtype=torch.float32, precision="float32"))


def test_cpu_without_override_keeps_the_host_float64_path(tmp_path):
    r = _run(tmp_path, gradient_check_directions=-1, max_iters=1)
    assert r["precision"] == {"model": "float64", "operators": "float64", "control_and_B": "float64"}
    assert r["solver"]["name"] == "run_global_4dvar_lbfgs"


@pytest.mark.skipif(not MPS, reason="needs the Metal GPU (torch MPS)")
def test_mps_runs_float32_on_the_metal_gpu(tmp_path):
    r = _run(tmp_path, device="mps", dtype=torch.float32)
    assert r["device"].startswith("mps")
    _check_float32(r)


def test_the_large_control_percentile_equals_numpys(monkeypatch):
    import numpy as np

    from woof_rda.torch_model import device_solver as DS

    a = np.abs(np.random.default_rng(3).normal(size=5003))
    want = float(np.percentile(a, 99.9))
    assert DS._percentile_999(torch.as_tensor(a)) == pytest.approx(want, rel=1e-12)
    monkeypatch.setattr(DS, "QUANTILE_MAX", 100)               # the kthvalue path
    assert DS._percentile_999(torch.as_tensor(a)) == pytest.approx(want, rel=1e-12)
