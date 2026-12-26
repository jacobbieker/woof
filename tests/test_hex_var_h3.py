"""woof.hex.var (H3) without opt-ins: OOPS DRPCG and GMRESR, the HexB interface (StdDev chain,
WOOF-RDA wrapper), hex 3D-Var and the ``woof hex var`` door.

SABER's BUMP readers (NICAS, vertical balance) and the MPAS-JEDI 4.0.1 parity gates that need
them are in tests/test_hex_var_h3_bump.py (the ``bump`` opt-in, CeCILL-C).
"""
from __future__ import annotations

import numpy as np
import pytest

from woof.da.var.minimise import gmresr, minimise_drpcg
from woof.hex.var import bmatrix as bm
from woof.hex.var import varchange as vc


def _rel(a, b) -> float:
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    scale = np.abs(b).max()
    return float(np.abs(a - b).max() / scale) if scale > 0 else float(np.abs(a).max())


def _spd(rng, n):
    a = rng.standard_normal((n, n))
    return a @ a.T + n * np.eye(n)


def test_drpcg_solves_the_increment_system():
    rng = np.random.default_rng(2)
    n = 24
    Bm, Hm = _spd(rng, n), rng.standard_normal((10, n))
    Rinv = np.diag(rng.uniform(0.5, 2.0, 10))
    A = Hm.T @ Rinv @ Hm
    rhs = rng.standard_normal(n)
    r = minimise_drpcg(lambda v: Bm @ v, lambda v: A @ v, rhs, np.zeros(n), 0.0, 5.0, maxiter=n + 5,
                       tolerance=1e-12)
    want = np.linalg.solve(np.linalg.inv(Bm) + A, rhs)
    assert _rel(r.dx, want) < 1e-9
    assert _rel(r.dxh, np.linalg.solve(Bm, r.dx)) < 1e-9
    assert all(b <= a + 1e-12 for a, b in zip(r.cost, r.cost[1:]))
    assert r.iterations < n + 5 and r.norm_reduction[-1] < 1e-12


def test_drpcg_carries_the_outer_loop_gradient():
    """A second outer loop (OOPS DRMinimizer): rhs includes -gradJb and the solution satisfies
    (B^-1 + H^T R^-1 H) dx = rhs; Jb at the start is the loop's costJ0Jb."""
    rng = np.random.default_rng(7)
    n = 12
    Bm, A = _spd(rng, n), _spd(rng, n) * 0.1
    grad_jb = rng.standard_normal(n)
    rhs = rng.standard_normal(n) - grad_jb
    r = minimise_drpcg(lambda v: Bm @ v, lambda v: A @ v, rhs, grad_jb, 3.0, 7.0, maxiter=n + 3, tolerance=1e-13)
    assert r.cost[0] == 10.0 and r.cost_jb[0] == 3.0
    assert _rel(r.dx, np.linalg.solve(np.linalg.inv(Bm) + A, rhs)) < 1e-9
    assert abs(r.cost_jb[-1] - (3.0 + grad_jb @ r.dx + 0.5 * r.dx @ r.dxh)) < 1e-9 * abs(r.cost_jb[-1])


def test_drpcg_zero_residual_is_a_zero_increment():
    r = minimise_drpcg(lambda v: v, lambda v: v, np.zeros(4), np.zeros(4), 0.0, 1.0, maxiter=5, tolerance=1e-10)
    assert r.iterations == 0 and not r.dx.any() and r.cost == [1.0]
    with pytest.raises(ValueError):
        minimise_drpcg(lambda v: v, lambda v: v, np.ones(4), np.zeros(4), 0.0, 1.0, maxiter=-1, tolerance=1e-10)


def test_gmresr():
    rng = np.random.default_rng(3)
    n = 15
    A = _spd(rng, n)
    b = rng.standard_normal(n)
    x, red = gmresr(lambda v: A @ v, b, maxiter=n, tolerance=1e-12)
    assert red < 1e-12 and _rel(x, np.linalg.solve(A, b)) < 1e-10
    _x3, red3 = gmresr(lambda v: A @ v, b, maxiter=3, tolerance=1e-12)
    assert 0 < red3 < 1
    assert np.array_equal(gmresr(lambda v: A @ v, np.zeros(n))[0], np.zeros(n))


class _ScaledC:
    def __init__(self, variables):
        self.variables = tuple(variables)

    def multiply(self, x):
        return {n: 2.0 * x[n] for n in self.variables}


class _Coupling:
    """A linear outer block that is not self-adjoint: T gains half of PS on every level."""

    def multiply(self, x):
        y = {n: v.copy() for n, v in x.items()}
        y[vc.T] = y[vc.T] + 0.5 * x[vc.PS][:, None]
        return y

    def multiply_ad(self, x):
        y = {n: v.copy() for n, v in x.items()}
        y[vc.PS] = y[vc.PS] + 0.5 * x[vc.T].sum(axis=1)
        return y


def test_nicasb_chain_and_inverse():
    rng = np.random.default_rng(5)
    variables = (vc.T, vc.PS)
    like = {vc.T: np.zeros((6, 3)), vc.PS: np.zeros(6)}
    sd = {vc.T: rng.uniform(1, 2, (6, 3)), vc.PS: rng.uniform(1, 2, 6)}
    B = bm.NicasB(_ScaledC(variables), [bm.StdDevBlock(sd)])
    assert isinstance(B, bm.HexB)
    x = {n: rng.standard_normal(like[n].shape) for n in variables}
    bx = B.multiply(x)
    for n in variables:
        assert _rel(bx[n], 2.0 * sd[n] * sd[n] * x[n]) < 1e-15
    pk = bm.Packer(like, variables)
    assert np.array_equal(pk.pack(pk.unpack(pk.pack(x))), pk.pack(x))
    # SABER's B^-1: GMRESR stops at a residual norm reduction of 1e-3 (or 10 iterations)
    inv = B.inverse_multiply(bx)
    resid = pk.pack(B.multiply(inv)) - pk.pack(bx)
    assert np.linalg.norm(resid) <= 1e-3 * np.linalg.norm(pk.pack(bx))
    # outer blocks innermost first: B = U2 U1 C U1^T U2^T is symmetric
    B2 = bm.NicasB(_ScaledC(variables), [bm.StdDevBlock(sd), _Coupling()])
    y = {n: rng.standard_normal(like[n].shape) for n in variables}
    lhs, rhs = pk.pack(B2.multiply(x)) @ pk.pack(y), pk.pack(x) @ pk.pack(B2.multiply(y))
    assert abs(lhs - rhs) <= 1e-13 * abs(lhs)


def test_rdab_refuses_without_the_fast_engine(tmp_path):
    try:
        import cupy  # noqa: F401
        from woof_rda.engines.fast.mpas_4dvar_dyn_gpu import MultiScaleMpasB  # noqa: F401
    except Exception:
        with pytest.raises(bm.BRefusal, match="WOOF-RDA"):
            bm.RdaB(tmp_path / "missing.nc")
    else:
        pytest.skip("WOOF-RDA's fast engine and CuPy are installed here (the RdaB GPU check covers them)")


def test_nicas_refuses_without_the_bump_opt_in(monkeypatch, tmp_path):
    monkeypatch.delenv("WOOF_ENABLE_BUMP", raising=False)
    with pytest.raises(bm.BRefusal, match="WOOF_ENABLE_BUMP"):
        bm.NicasB.from_files(tmp_path / "n.nc", tmp_path / "s.nc")


def test_var_door_is_registered_and_refuses(tmp_path):
    from woof.hex.cli import build_parser, main
    from woof.hex.var.door import VarConfigRefusal, run_config

    args = build_parser("var").parse_args(["var", str(tmp_path / "c.yaml"), "--out", str(tmp_path / "o")])
    assert args.handler.__name__ == "run_var"
    cfg = tmp_path / "c.yaml"
    cfg.write_text("geometry: nowhere.nc\n", encoding="utf-8")
    with pytest.raises(VarConfigRefusal, match="window"):
        run_config(cfg, tmp_path / "o")
    cfg.write_text("window: {begin: '2018-04-14T21:00:00Z', end: '2018-04-15T03:00:00Z'}\ngeometry: nowhere.nc\n",
                   encoding="utf-8")
    with pytest.raises(VarConfigRefusal, match="does not exist"):
        run_config(cfg, tmp_path / "o")
    assert main(["var", str(cfg), "--out", str(tmp_path / "o")]) == 2
    cfg.write_text("- just a list\n", encoding="utf-8")
    with pytest.raises(VarConfigRefusal, match="not a mapping"):
        run_config(cfg, tmp_path / "o")
    cfg.write_text("window: {begin: '2018-04-15T03:00:00Z', end: '2018-04-14T21:00:00Z'}\n", encoding="utf-8")
    with pytest.raises(VarConfigRefusal, match="after begin"):
        run_config(cfg, tmp_path / "o")
    cfg.write_text("mode: fastest\n", encoding="utf-8")
    with pytest.raises(VarConfigRefusal, match="mode"):
        run_config(cfg, tmp_path / "o")
    afile = tmp_path / "a-file"
    afile.write_text("x", encoding="utf-8")
    with pytest.raises(VarConfigRefusal, match="not an empty directory"):
        run_config(cfg, afile)
    assert main(["var", str(cfg), "--out", str(tmp_path / "o2"), "--bundle", str(afile)]) == 2
    assert not (tmp_path / "o2").exists()
