"""The 4D-Var window in the default (fast) mode (2026-12-18): a fast state
re-expressed in the window's strict storage.

Breakage this prevents:

- the window linearising about the wrong theta or pressure in fast mode:
  default storage holds ``theta - thb`` and the full pressure, while the
  window's kernels read WRF's ``t_2 = theta - 300`` and p'
  (:func:`woof.grad.wrfplus.model.strict_storage`);
- the slots' first guesses taking fast mode's ``theta - thb`` as WRF's ``T``
  or a missing p' (:func:`woof.da.var.nlmodel4d._slot_array`);
- exact mode's words moving: under ``GPUWM_WRF_EXACT=1`` both leave the
  state's arrays alone;
- the receipt's route not following ``WOOF_WRFPLUS_FUSED_PHYSICS``.
"""

from __future__ import annotations

import types

import numpy as np
import pytest

from woof import wrf_exact
from woof.da.var import nlmodel4d as nl
from woof.grad.wrfplus import _fused
from woof.grad.wrfplus import model as M


def _state(rng, nz=3, ny=4, nx=5):
    import cupy as cp

    thb = (300.0 + 4.0 * np.arange(nz)).astype(np.float32)
    pb = (9.0e4 - 1.0e4 * np.arange(nz)).astype(np.float32)
    thp = rng.standard_normal((nz, ny, nx)).astype(np.float32)
    p = (pb[:, None, None] + 100.0 * rng.standard_normal((nz, ny, nx))).astype(np.float32)
    return types.SimpleNamespace(thb=cp.asarray(thb), pb=cp.asarray(pb), thp=cp.asarray(thp),
                                 p=cp.asarray(p), p_perturbation=None)


def _out(s):
    import cupy as cp

    return {"thp": s.thp.astype(np.float64), "thp0": s.thp.astype(np.float64) + 1.0,
            "thb": cp.broadcast_to(s.thb[:, None, None], s.thp.shape).astype(np.float64),
            "p_pert": s.p.astype(np.float64), "p": s.p.astype(np.float64)}


def test_fast_state_in_strict_storage(monkeypatch):
    import cupy as cp

    monkeypatch.setattr(wrf_exact, "ENABLED", False)
    s = _state(np.random.default_rng(0))
    out = _out(s)
    M.strict_storage(out, s, np.float64)
    thb = cp.asnumpy(s.thb).astype(np.float64)[:, None, None]
    thp = cp.asnumpy(s.thp).astype(np.float64)
    np.testing.assert_array_equal(cp.asnumpy(out["thp"]), (thb + thp) - 300.0)
    np.testing.assert_array_equal(cp.asnumpy(out["thp0"]), (thb + (thp + 1.0)) - 300.0)
    assert (cp.asnumpy(out["thb"]) == 300.0).all()
    pb = cp.asnumpy(s.pb).astype(np.float64)[:, None, None]
    np.testing.assert_array_equal(cp.asnumpy(out["p_pert"]), cp.asnumpy(s.p).astype(np.float64) - pb)
    np.testing.assert_array_equal(cp.asnumpy(out["p"]), cp.asnumpy(s.p).astype(np.float64))   # full pressure kept


def test_fast_state_in_strict_storage_binary32(monkeypatch):
    import cupy as cp

    monkeypatch.setattr(wrf_exact, "ENABLED", False)
    s = _state(np.random.default_rng(1))
    out = {"thp": s.thp.copy(), "thb": cp.broadcast_to(s.thb[:, None, None], s.thp.shape).copy(), "p_pert": s.p.copy()}
    M.strict_storage(out, s, np.float32)
    thb = cp.asnumpy(s.thb)[:, None, None]
    assert out["thp"].dtype == np.float32
    np.testing.assert_array_equal(cp.asnumpy(out["thp"]), (thb + cp.asnumpy(s.thp)) - np.float32(300.0))
    np.testing.assert_array_equal(cp.asnumpy(out["p_pert"]), cp.asnumpy(s.p) - cp.asnumpy(s.pb)[:, None, None])


def test_exact_state_untouched(monkeypatch):
    import cupy as cp

    monkeypatch.setattr(wrf_exact, "ENABLED", True)
    s = _state(np.random.default_rng(1))
    out = _out(s)
    before = {k: cp.asnumpy(v).copy() for k, v in out.items()}
    M.strict_storage(out, s, np.float64)
    for k, v in before.items():
        assert np.array_equal(cp.asnumpy(out[k]), v), k


@pytest.mark.parametrize("exact", [False, True])
def test_slot_arrays(monkeypatch, exact):
    import cupy as cp

    monkeypatch.setattr(wrf_exact, "ENABLED", exact)
    s = _state(np.random.default_rng(2))
    t = cp.asnumpy(nl._slot_array(s, "thp"))
    p = cp.asnumpy(nl._slot_array(s, "p_pert"))
    thp, thb = cp.asnumpy(s.thp), cp.asnumpy(s.thb)[:, None, None]
    np.testing.assert_array_equal(t, thp if exact else (thb + thp) - np.float32(300.0))
    np.testing.assert_array_equal(p, cp.asnumpy(s.p) - cp.asnumpy(s.pb)[:, None, None])
    s.p_perturbation = s.p * 0 + 1
    assert (cp.asnumpy(nl._slot_array(s, "p_pert")) == 1).all()   # a carried p' wins


def test_route(monkeypatch):
    monkeypatch.setenv(_fused.ENV, "0")
    assert _fused.route() == "tape"
    monkeypatch.setenv(_fused.ENV, "1")
    import cupy as cp

    assert _fused.route() == ("fused" if _fused._real_cupy(cp) else "tape")
