"""An analysis written into a checkpoint edits prognostics only (thp, qv, ...);
the stored EOS diagnostics (p, al, alt) still describe the background.  The
step re-diagnoses them from the prognostics at every RK stage's entry, before
any tendency reads them, so the stale copies never reach the integration: one
step from an edited state with p/al/alt left stale (here: deliberately
corrupted) is bit-equal to one step from the same state re-diagnosed first.
"""
import numpy as np
import pytest
from conftest import requires_gpu

pytestmark = pytest.mark.gpu

_BASE = dict(nx=8, ny=8, nz=6, dx=1000.0, dy=1000.0, ztop=6000.0,
             dt=0.05, run_seconds=0.0, time_step_sound=4)
PROGNOSTICS = ("u", "v", "w", "thp", "php", "mup", "qv")


def _state(cfg):
    from woof.core.grid import make_base_state, make_vertical_coord
    from woof.core.state import init_at_rest
    vc = make_vertical_coord(cfg.nz)
    base = make_base_state(vc, lambda z: np.full_like(np.asarray(z, float), 300.0),
                           p_surf=cfg.p_surf, ztop=cfg.ztop)
    return init_at_rest(cfg, vc, base)


def _edit(state):
    """The analysis: a warm, moist bump (what an increment writes)."""
    import cupy as cp
    nz, ny, nx = state.thp.shape
    k, j, i = np.meshgrid(np.arange(nz), np.arange(ny), np.arange(nx), indexing="ij")
    bump = np.exp(-((j - ny / 2) ** 2 + (i - nx / 2) ** 2) / 4.0 - (k - 2) ** 2 / 2.0)
    state.thp += cp.asarray(0.8 * bump, dtype=state.thp.dtype)
    state.qv += cp.asarray(2.0e-3 * bump, dtype=state.qv.dtype)


@requires_gpu
def test_a_step_rediagnoses_the_eos_from_edited_prognostics():
    import cupy as cp

    from woof.config import RunConfig
    from woof.core import dycore
    from woof.core.diagnostics import update_diagnostics

    cfg = RunConfig(**_BASE, moist=True)
    stale, fresh = _state(cfg), _state(cfg)
    assert stale.qv is not None  # moist: the EOS reads theta_m
    for state in (stale, fresh):
        _edit(state)
    update_diagnostics(fresh, cfg.hypsometric_opt)
    # the restored checkpoint's background diagnostics, made unmistakably wrong
    for name in ("p", "al", "alt"):
        getattr(stale, name)[...] *= stale.thp.dtype.type(1.25)
    assert not cp.array_equal(stale.p, fresh.p)

    dycore.step(stale, cfg)
    dycore.step(fresh, cfg)

    for name in PROGNOSTICS + ("p", "al", "alt"):
        a, b = getattr(stale, name, None), getattr(fresh, name, None)
        if a is None:
            continue
        np.testing.assert_array_equal(cp.asnumpy(a), cp.asnumpy(b), err_msg=name)
