"""The control vector and the increment map on the device (float32 on the Metal GPU).

THE BREAKAGES THESE PREVENT:
  - the increment drifting with the arithmetic: ``IncrementMap`` in float32 gives the float64 increment to float32
    rounding, and without a dtype it is bitwise the float64 map it always was (CUDA/CPU unchanged);
  - a window that sends the control or its gradient through the host: with a device precision the window takes the
    increment as device tensors and returns the slots' operator fields, their cotangents' gradient and the cost's
    gradient as device tensors, equal to the host window's to float32 rounding;
  - the host window changing: without a precision it takes and returns NumPy float64, as before.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from test_torch_4dvar import _frame, _schema, _static, toy_step  # noqa: E402
from woof_rda.torch_model import CallableModel  # noqa: E402
from woof_rda.torch_model.background_error import B_KEYS, IncrementMap  # noqa: E402
from woof_rda.torch_model.fourdvar import TorchWindow  # noqa: E402
from woof_rda.torch_model.grid_obs import GridTables  # noqa: E402
from woof_rda.torch_model.precision import PRECISIONS  # noqa: E402

T0_S = 1680253200


def _window(precision=None, dtype=torch.float64):
    sch = _schema()
    m = CallableModel(toy_step, sch, n_history=1, dtype=dtype, name="toy")
    static = _static(sch)
    f12, f6 = _frame(sch, -1.0), _frame(sch, -0.5)
    m.bind(static=static, history=[f6])
    xb = m.step([m.prepare(f12), m.prepare(f6)][-1], T0_S, history=[m.prepare(f12)])
    tables = GridTables(sch)
    return TorchWindow(m, tables, xb, static, [m.prepare(f6)], T0_S, 6, 3600.0, precision=precision), tables


def _dx(tables, rng):
    nz, nc = tables.nz, tables.n_cells
    return {"u": rng.normal(size=(nz, nc)), "v": rng.normal(size=(nz, nc)), "T": 0.5 * rng.normal(size=(nz, nc)),
            "qv": 1e-4 * rng.normal(size=(nz, nc)), "p_sfc": 50.0 * rng.normal(size=nc)}


def test_increment_map_float32_and_the_unchanged_float64_default():
    w, tables = _window()
    dx = {k: torch.as_tensor(a) for k, a in _dx(tables, np.random.default_rng(0)).items()}
    m64 = IncrementMap(tables, w.schema, w.xb, w.static)
    m64b = IncrementMap(tables, w.schema, w.xb, w.static, dtype=torch.float64)
    m32 = IncrementMap(tables, w.schema, w.xb, w.static, dtype=torch.float32)
    a, b = m64(dx), m64b(dx)
    c = m32({k: t.float() for k, t in dx.items()})
    assert m64.dtype is torch.float64 and m64.c_T.dtype is torch.float64 and m32.c_T.dtype is torch.float32
    for k in a:
        assert torch.equal(a[k], b[k]) and a[k].dtype == torch.float64
        assert c[k].dtype == torch.float32
        err = (c[k].double() - a[k]).abs().max() / a[k].abs().max().clamp(min=1e-30)
        assert float(err) < 1e-4, (k, float(err))


def _grad(window, dx):
    steps = [0, 3, 6]
    slots = window.forward_slots(dx, window.n_steps, steps)
    phys = {s: window.slot_to_phys(slots[s]) for s in steps}
    cot = {s: window.phys_cot_to_slot({part: {k: 2.0 * a for k, a in d.items()} for part, d in phys[s].items()},
                                      slots[s]) for s in steps}
    return phys, window.adjoint_slots(cot)


def test_device_window_keeps_the_control_on_the_device_and_matches_the_host_window():
    host, tables = _window()
    dev, _ = _window(precision=PRECISIONS["float32"], dtype=torch.float32)
    assert host.precision is None and dev.precision is PRECISIONS["float32"]
    dx = _dx(tables, np.random.default_rng(1))
    ph, gh = _grad(host, dx)
    pd, gd = _grad(dev, {k: torch.as_tensor(a, dtype=torch.float32) for k, a in dx.items()})
    for k in B_KEYS:
        assert isinstance(gh[k], np.ndarray) and gh[k].dtype == np.float64
        assert torch.is_tensor(gd[k]) and gd[k].dtype == torch.float32
        err = np.abs(gd[k].double().numpy() - gh[k]).max() / max(np.abs(gh[k]).max(), 1e-30)
        assert err < 1e-4, (k, err)
    for s in ph:
        for part, d in ph[s].items():
            for k, a in d.items():
                assert torch.is_tensor(pd[s][part][k]) and pd[s][part][k].dtype == torch.float32
                assert np.allclose(pd[s][part][k].double().numpy(), np.asarray(a), rtol=1e-5, atol=1e-5 * np.abs(a).max())


def test_a_float64_device_window_equals_the_host_window_to_rounding():
    host, tables = _window()
    dev, _ = _window(precision=replace(PRECISIONS["float64"], on_host=False))
    dx = _dx(tables, np.random.default_rng(2))
    _, gh = _grad(host, dx)
    _, gd = _grad(dev, {k: torch.as_tensor(a) for k, a in dx.items()})
    for k in B_KEYS:
        np.testing.assert_allclose(gd[k].numpy(), gh[k], rtol=1e-12, atol=1e-12 * np.abs(gh[k]).max())


def test_det_index_reads_equal_torchs_gathers_forward_and_backward():
    """The MPS reads (``det_index``) give torch's ``index_select`` / ``gather`` values and gradients exactly."""
    from woof_rda.torch_model.det_index import take_level, take_rows

    rng = np.random.default_rng(4)
    x = torch.tensor(rng.normal(size=(7, 30)), requires_grad=True)
    perm = torch.as_tensor(rng.permutation(7))
    inv = torch.argsort(perm)
    k = torch.as_tensor(rng.integers(0, 7, size=30))
    g1, g2 = torch.as_tensor(rng.normal(size=(7, 30))), torch.as_tensor(rng.normal(size=30))
    a = take_rows(x, perm, inv)
    b = take_level(x, k)
    (ga,) = torch.autograd.grad((a * g1).sum() + (b * g2).sum(), x)
    a0 = x.index_select(0, perm)
    b0 = x.gather(0, k[None])[0]
    (gb,) = torch.autograd.grad((a0 * g1).sum() + (b0 * g2).sum(), x)
    assert torch.equal(a, a0) and torch.equal(b, b0) and torch.allclose(ga, gb, rtol=0, atol=1e-15)
