"""pert_mynn's TKE statement stays inside qke when qke carries fewer levels
than qv (the MPAS tile: kte TKE levels against kme mass levels), and
``apply`` refuses a statement that would run past its field or pattern."""
from __future__ import annotations

import numpy as np
import pytest

from conftest import requires_gpu
from woof.core import wrfsolar_eps as eps

NZ, NCOL = 56, 200


class _P:
    def __init__(self, values):
        self.values = values

    def level_args(self, shape, k0=0):
        return dict(pert_off=0, planar=True, plane=int(np.prod(self.values.shape[1:])))


def _record(monkeypatch):
    seen = []

    def fake(x, pert, fac, *, n=None, x_off=0, **k):
        seen.append((x, x.size - x_off if n is None else int(n), x_off))
        return np.zeros(1, np.float32)
    monkeypatch.setattr(eps, "apply", fake)
    return seen


@pytest.mark.parametrize("hook", ["add", "remove"])
@pytest.mark.parametrize("nk", [NZ - 1, NZ])
def test_mynn_tke_statement_fits_qke(monkeypatch, hook, nk):
    seen = _record(monkeypatch)
    perts = {k: _P(np.zeros((1, 1, NCOL), np.float32)) for k in ("QCLOUD", "QVAPOR", "TH", "TKE")}
    f = lambda k: np.zeros((k, 1, NCOL), np.float32)
    kw = dict(th=f(NZ), qv=f(NZ), qc=f(NZ), qke=f(nk))
    if hook == "add":
        eps.mynn_add(perts, (1.0,) * 4, **kw)
    else:
        eps.mynn_remove(perts, (1.0,) * 4, None, **kw)
    x, n, off = seen[-1]
    assert x is kw["qke"]
    assert n == nk * NCOL and n + off <= x.size


@pytest.mark.gpu
@requires_gpu
def test_apply_refuses_an_overrun():
    import cupy as cp
    x = cp.ones((NZ - 1, 1, NCOL), cp.float32)
    pert = cp.zeros((1, 1, NCOL), cp.float32)
    with pytest.raises(ValueError, match="overruns its field"):
        eps.apply(x, pert, 1.0, op=eps._OP_MUL, n=NZ * NCOL, planar=True, plane=NCOL)
    with pytest.raises(ValueError, match="overruns its field"):
        eps.apply(x, pert, 1.0, op=eps._OP_MUL, n=(NZ - 1) * NCOL, x_off=NCOL,
                  planar=True, plane=NCOL)
    with pytest.raises(ValueError, match="overruns its pattern"):
        eps.apply(x, pert, 1.0, op=eps._OP_MUL, n=2 * NCOL, planar=False, plane=NCOL)


@pytest.mark.gpu
@requires_gpu
def test_mynn_round_trip_leaves_the_neighbour_alone():
    import cupy as cp
    buf = cp.full(NZ * NCOL, 7.0, cp.float32)
    qke = buf[:(NZ - 1) * NCOL].reshape(NZ - 1, 1, NCOL)
    guard = buf[(NZ - 1) * NCOL:]
    g = lambda: cp.ones((NZ, 1, NCOL), cp.float32)
    perts = {k: eps.Pattern(cp.full((1, 1, NCOL), 0.1, cp.float32))
             for k in ("QCLOUD", "QVAPOR", "TH", "TKE")}
    kw = dict(th=g(), qv=g(), qc=g(), qke=qke)
    saved = eps.mynn_add(perts, (1.0,) * 4, **kw)
    assert saved.size == qke.size
    eps.mynn_remove(perts, (1.0,) * 4, saved, **kw)
    assert bool((guard == 7.0).all())
