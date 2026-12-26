"""woof Metal (facade) arrays into a torch-4dvar run on MPS, zero-copy (woof_rda.torch_model.metal_bridge).

THE BREAKAGES THESE PREVENT:
  - a Metal background reaching the device solve through the host: each facade array becomes an MPS tensor that
    shares its buffer (a write through torch is read back through MLX), and a whole run from facade frames passes the
    MPS gates (Taylor centred ratio within 0.05, B's adjoint dot test within 1e-4) with the float32 precision line;
  - the way back through the host: an MPS tensor becomes a facade array by one device copy, values kept;
  - CUDA/CPU runs changing: frames without a facade array pass through untouched.
"""
from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from woof_rda.torch_model import metal_bridge as MB  # noqa: E402

MPS = getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available()


def _facade():
    if not MPS:
        pytest.skip("needs the Metal GPU (torch MPS)")
    from woof import backend

    if backend.requested() != "mlx":
        pytest.skip("needs woof's Metal facade (WOOF_BACKEND=mlx)")
    backend.install()
    import cupy

    if not getattr(type(cupy.zeros(1)), "__woof_facade__", False):
        pytest.skip("cupy is not the Metal facade here")
    return cupy


def test_frames_without_facade_arrays_pass_through():
    f = {"a": np.zeros(3), "b": torch.zeros(2)}
    assert not MB.has_facade(f, None, [f], None)
    g = MB.frame_to_device(f)
    assert g["a"] is f["a"] and g["b"] is f["b"]
    assert MB.frame_to_device(None) is None and MB.frames_to_device(None) is None


def test_facade_arrays_are_shared_with_mps_and_handed_back_by_a_device_copy():
    cupy = _facade()
    from woof.grad import bridge

    x = cupy.asarray(np.arange(12, dtype=np.float32).reshape(3, 4))
    assert MB.has_facade({"x": x}) and MB.has_facade(None, [{"x": x}])
    t = MB.frame_to_device({"x": x, "n": np.ones(2)})
    assert t["x"].device.type == "mps" and isinstance(t["n"], np.ndarray)
    assert bridge.shares_memory(x, t["x"])
    t["x"].add_(1.0)
    bridge.release(x)
    np.testing.assert_array_equal(x.get(), np.arange(12, dtype=np.float32).reshape(3, 4) + 1)
    back = MB.to_facade({"y": torch.full((2, 2), 3.5, device="mps")}, x)
    assert MB.is_facade(back["y"]) and np.all(back["y"].get() == 3.5)


def test_a_run_from_facade_frames_passes_the_mps_gates(tmp_path):
    cupy = _facade()
    from test_torch_4dvar import SMALL_B, T0, _frame, _schema, _static, _write_obs, toy_step
    from woof_rda.torch_model import CallableModel, run_torch_4dvar

    sch = _schema()
    obs = tmp_path / "obs"
    obs.mkdir()
    _write_obs(obs, sch)

    def fac(f):
        return {k: cupy.asarray(np.asarray(a, dtype=np.float32)) for k, a in f.items()}

    m = CallableModel(toy_step, sch, n_history=1, dtype=torch.float32, device="mps", name="toy")
    f12, f6 = fac(_frame(sch, -1.0)), fac(_frame(sch, -0.5))
    r = run_torch_4dvar(m, static=fac(_static(sch)), history=[f6], background_from=[f12, f6], start=T0,
                        window_hours=6, obs_dir=obs, out_dir=tmp_path / "out", max_iters=3, b_options=SMALL_B,
                        log=lambda *a: None)
    assert r["device"].startswith("mps")
    assert r["precision"]["operators"] == r["precision"]["solver"] == "float32"
    assert r["gradient_check"]["rtol"] == 0.05 and r["gradient_check"]["passed"], r["gradient_check"]
    assert r["adjoint_dot_test"]["rtol"] == 1e-4 and r["adjoint_dot_test"]["passed"], r["adjoint_dot_test"]
    assert r["solver"]["J_final"] < r["solver"]["J_init"]
