"""WRF-Solar EPS on the WRF route: every hook runs at its scheme's seat,
off runs none of them, and the Deng w factor follows the mode.

Two short forecasts cover the six switches: Deng (shcu_physics = 5, MYJ),
Noah, Thompson and FARMS (swint_opt = 2) in one; MYNN (both
bl_mynn_tkeadvect branches), Noah, Thompson, icloud = 3 and FARMS in the
other (Deng refuses MYNN-EDMF and icloud = 3).  The column words are
tests/test_wrfsolar_eps_wrf471_oracle.py and
tests/test_wrfsolar_eps_wrf481_oracle.py.
"""
from __future__ import annotations

import pytest

from conftest import requires_gpu
from woof.config import validate_run_config
from test_shcu_deng_integration import _cfg as _deng_cfg
from test_shcu_deng_driver_gpu import _build

HOOKS = ("farms_add", "farms_remove", "deng_add", "deng_remove", "thompson_add",
         "thompson_remove", "cld3_inputs", "mynn_add", "mynn_remove", "noah_add",
         "noah_remove")

_FACTORS = dict(
    pert_farms_albedo=1.0, pert_farms_aod=1.0, pert_farms_angexp=1.0, pert_farms_aerasy=1.0,
    pert_farms_qv=1.0, pert_farms_qc=1.0, pert_farms_qs=1.0,
    pert_deng_qv=1.0, pert_deng_qc=1.0, pert_deng_t=1.0, pert_deng_w=0.5,
    pert_thom_qv=1.0, pert_thom_qc=1.0, pert_thom_qi=1.0, pert_thom_qs=1.0, pert_thom_ni=1.0,
    pert_cld3_qv=1.0, pert_cld3_t=1.0,
    pert_mynn_qv=1.0, pert_mynn_qc=1.0, pert_mynn_t=1.0, pert_mynn_qke=1.0,
    pert_noah_qv=1.0, pert_noah_t=1.0, pert_noah_smois=1.0, pert_noah_tslb=1.0)


def _deng(**kw):
    base = dict(nx=16, ny=16, icloud=1, icloud_bl=0, swint_opt=2, multi_perturb=1, pert_farms=True,
                pert_deng=True, pert_thom=True, pert_noah=True, spdt=1.0, use_mp_re=0,
                **_FACTORS)
    base.update(kw)
    return _deng_cfg(**base)


def _mynn(**kw):
    base = dict(nx=16, ny=16, shcu_physics=0, bl_pbl_physics=5, sf_sfclay_physics=5,
                icloud=3, swint_opt=2, multi_perturb=1, pert_farms=True, pert_thom=True,
                pert_cld3=True, pert_mynn=True, pert_noah=True, spdt=1.0, use_mp_re=0,
                **_FACTORS)
    base.update(kw)
    return _deng_cfg(**base)


def _off(cfg_of, **kw):
    switches = dict(multi_perturb=0, pert_farms=False, pert_deng=False, pert_thom=False,
                    pert_cld3=False, pert_mynn=False, pert_noah=False)
    return cfg_of(**{**switches, **kw})


def _count(monkeypatch, *, forbid=False):
    from woof.core import wrfsolar_eps as eps
    calls = {}
    for name in HOOKS:
        real = getattr(eps, name)

        def wrapped(*a, _real=real, _name=name, **k):
            if forbid:
                raise AssertionError(f"{_name} ran with WRF-Solar EPS off")
            calls[_name] = calls.get(_name, 0) + 1
            return _real(*a, **k)
        monkeypatch.setattr(eps, name, wrapped)
    if forbid:
        monkeypatch.setattr(eps, "apply", lambda *a, **k: (_ for _ in ()).throw(
            AssertionError("a WRF-Solar EPS kernel launched with EPS off")))
    return calls


@pytest.mark.gpu
@requires_gpu
@pytest.mark.parametrize("cfg_of", [_deng, _mynn], ids=["deng", "mynn"])
def test_off_runs_no_eps_code(monkeypatch, cfg_of):
    """multi_perturb = 0: no provider, no hook, no EPS kernel launch, and the
    FARMS step keeps its fused path where it had one."""
    from tilestream import harness
    _count(monkeypatch, forbid=True)
    cfg = validate_run_config(_off(cfg_of))
    state, driver = _build(cfg)
    assert driver.multi_perturb is None
    harness.run_steps(state, cfg, 3)


@pytest.mark.gpu
@requires_gpu
@pytest.mark.parametrize("cfg_of, hooks", [
    (_deng, ("farms_add", "farms_remove", "deng_add", "deng_remove", "thompson_add",
             "thompson_remove", "noah_add", "noah_remove")),
    (_mynn, ("farms_add", "farms_remove", "thompson_add", "thompson_remove", "cld3_inputs",
             "mynn_add", "mynn_remove", "noah_add", "noah_remove")),
], ids=["deng", "mynn"])
def test_every_switched_hook_runs_at_its_seat(monkeypatch, cfg_of, hooks):
    import cupy as cp
    import numpy as np
    from tilestream import harness
    calls = _count(monkeypatch)
    cfg = validate_run_config(cfg_of())
    state, driver = _build(cfg)
    harness.run_steps(state, cfg, 3)
    for name in hooks:
        assert calls.get(name, 0) >= 1, (name, calls)
    for add, remove in (("farms_add", "farms_remove"), ("deng_add", "deng_remove"),
                        ("thompson_add", "thompson_remove"), ("mynn_add", "mynn_remove"),
                        ("noah_add", "noah_remove")):
        assert calls.get(add, 0) == calls.get(remove, 0), (add, calls)
    assert np.isfinite(cp.asnumpy(state.qv)).all()


@pytest.mark.gpu
@requires_gpu
def test_mynn_tkeadvect_reads_and_returns_qke_adv(monkeypatch):
    from woof.core import wrfsolar_eps as eps
    from tilestream import harness
    seen = []
    real = eps.mynn_add

    def spy(perts, fac, **k):
        seen.append(k["qke"])
        return real(perts, fac, **k)
    monkeypatch.setattr(eps, "mynn_add", spy)
    cfg = validate_run_config(_mynn(bl_mynn_tkeadvect=True, pert_cld3=False, icloud=1))
    state, driver = _build(cfg)
    harness.run_steps(state, cfg, 2)
    assert seen and all(q is driver.fields["qke_adv"] for q in seen)


@pytest.mark.gpu
@requires_gpu
@pytest.mark.parametrize("settings, fix", [
    ({}, True),                                   # correct mode, the default
    ({"eps_deng_w_factor": False}, False),        # the key off
])
def test_the_deng_w_factor_follows_the_mode(monkeypatch, settings, fix):
    """FQ16: WRF's Add scales w by pert_deng_t (module_shallowcu_driver.F:724)."""
    from woof.core import wrfsolar_eps as eps
    from tilestream import harness
    seen = []
    real = eps.deng_add

    def spy(*a, **k):
        seen.append(k["w_factor_fix"])
        return real(*a, **k)
    monkeypatch.setattr(eps, "deng_add", spy)
    cfg = validate_run_config(_deng(pert_farms=False, pert_noah=False, **settings))
    state, _ = _build(cfg)
    harness.run_steps(state, cfg, 1)
    assert seen and set(seen) == {fix}


def test_the_corrected_w_reads_pert_deng_w():
    """The corrected Add scales w by (1 + p*pert_deng_w); WRF's by
    (1 + p*pert_deng_t)."""
    cp = pytest.importorskip("cupy")
    import numpy as np
    from woof.core import wrfsolar_eps as eps
    nz, ny, nx = 3, 2, 4
    p = eps.Pattern(cp.full((1, ny, nx), 0.25, dtype=cp.float32))
    pats = {n: p for n in ("TH", "QVAPOR", "QCLOUD", "W")}
    fac = (0.0, 0.0, 2.0, 0.4)                    # qv, qc, t, w

    def w_after(fix):
        th = cp.ones((nz, ny, nx), cp.float32)
        qv = cp.full((nz, ny, nx), 0.01, cp.float32)
        qc = cp.zeros((nz, ny, nx), cp.float32)
        w = cp.ones((nz + 1, ny, nx), cp.float32)
        eps.deng_add(pats, fac, th=th, qv=qv, qc=qc, w=w, w_factor_fix=fix)
        return cp.asnumpy(w)
    f = np.float32
    # w levels kts+1..kte (1..nz-1 here) are perturbed; the bottom and top faces are not
    exact, fixed = w_after(False), w_after(True)
    assert np.all(exact[1:nz] == f(1) + f(0.25) * f(2.0))
    assert np.all(fixed[1:nz] == f(1) + f(0.25) * f(0.4))
    assert np.all(exact[[0, nz]] == 1) and np.all(fixed[[0, nz]] == 1)
