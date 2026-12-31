"""The log-law share at a nest's lateral faces (nest_loglaw_fill = 1,
woof.core.nest_vertical.LogLawShare).

Host checks: the shares on a ladder pair (the child's layers inside the
parent's first layer, the flux kept, the log-law shape), the first-cell
profile ladder against an exact log profile for refinement ratios 2 to 5,
and the refusals.  GPU check: the device share writes the host's words.
"""
from __future__ import annotations

import numpy as np
import pytest

from conftest import requires_gpu
from woof.config import ConfigurationRefused, RunConfig, validate_run_config
from woof.core.nest_vertical import (LogLawShare, VerticalNestPlan,
                                     VerticalNestRefused,
                                     reference_column_heights)

P_TOP = 5000.0
#: A parent ladder with a ~50 m first layer, stretched upward.
PARENT_ETA = np.concatenate([[1.0, 0.994, 0.986, 0.975, 0.96, 0.94],
                             np.linspace(0.91, 0.0, 22)])


def _coord(eta):
    from woof.core.grid import finalize_vertical_coord, make_vertical_coord
    coord = make_vertical_coord(len(eta) - 1, eta_levels=np.asarray(eta))
    finalize_vertical_coord(coord, P_TOP)
    return coord


def _parent_ladder():
    """The parent's arrays with WRF's surface extrapolation weights
    (DomainState.init_base_state's cf1..cfn1)."""
    from woof.ingest.nest_init import _ladder_arrays
    coord = _coord(PARENT_ETA)
    out = _ladder_arrays(coord, with_cf=False)
    dn, dnw, fnp, fnm = coord.dn, coord.dnw, coord.fnp, coord.fnm
    cof1 = (2.0 * dn[1] + dn[2]) / (dn[1] + dn[2]) * dnw[0] / dn[1]
    cof2 = dn[1] / (dn[1] + dn[2]) * dnw[0] / dn[2]
    out["cf"] = tuple(np.float32(v) for v in (
        fnp[1] + cof1, fnm[1] - cof1 - cof2, cof2, 1.0 + fnp[-1], -fnp[-1]))
    return out


def _plan(ratio: int) -> VerticalNestPlan:
    """The parent ladder, and a child whose first ``ratio`` layers split
    the parent's first layer evenly in eta."""
    from woof.ingest.nest_init import _ladder_arrays
    child_eta = np.concatenate([np.linspace(1.0, PARENT_ETA[1], ratio + 1),
                                PARENT_ETA[2:]])
    return VerticalNestPlan.from_coefficients(
        parent=_parent_ladder(),
        child=_ladder_arrays(_coord(child_eta), with_cf=False),
        p_top=P_TOP, hypsometric_opt=2, base_temp=290.0)


def test_the_shares_keep_the_flux_and_take_the_log_law_shape():
    plan = _plan(4)
    share = LogLawShare.build(plan, 0.1)
    assert share.levels == 4
    w = share.weight.astype(np.float64)
    s = share.share.astype(np.float64)
    assert abs(np.sum(w * s) - 1.0) < 1e-6
    assert np.all(np.diff(s) > 0)               # faster away from the wall
    column = np.full((plan.nz_child, 3), 7.0, np.float32)
    before = float(np.sum(w * 7.0))
    share.apply(column)
    after = np.sum(w[:, None] * column[:4].astype(np.float64), axis=0)
    assert np.allclose(after, before, rtol=2e-6)
    assert np.all(column[4:] == np.float32(7.0))   # above the layer: untouched
    # The shape is each layer's mean of ln(1 + z/z0).
    z = reference_column_heights(plan.alt_w_n, plan.base)[:5]
    z0 = 0.1
    integral = (z0 + z) * np.log1p(z / z0) - z
    mean_log = np.diff(integral) / np.diff(z)
    assert np.allclose(column[:4, 0] / column[0, 0], mean_log / mean_log[0],
                       rtol=1e-5)


def _log_layer_means(z, z0, ustar=0.4):
    """Layer means of u = (u*/kappa) ln(1 + z/z0) between heights z."""
    z = np.asarray(z, np.float64)
    integral = (z0 + z) * np.log1p(z / z0) - z
    return ustar / 0.4 * np.diff(integral) / np.diff(z)


@pytest.mark.parametrize("z0", [0.03, 0.1, 1.0])
def test_the_first_cell_profile_ladder(z0):
    """A parent column holding an exact log profile's layer means: the
    vertical interpolation alone, and with the share, against the exact
    means of the child's layers inside the parent's first layer."""
    rows = []
    for ratio in (2, 3, 4, 5):
        plan = _plan(ratio)
        zp = reference_column_heights(plan.alt_w_c, plan.base)
        zc = reference_column_heights(plan.alt_w_n, plan.base)
        parent = _log_layer_means(zp, z0).astype(np.float32)[:, None]
        interp = plan.interp_cpu(parent)
        exact = _log_layer_means(zc, z0)[:ratio]
        shared = LogLawShare.build(plan, z0).apply(interp.copy())
        before = abs(interp[0, 0] / exact[0] - 1.0)
        after = abs(shared[0, 0] / exact[0] - 1.0)
        worst_before = np.max(np.abs(interp[:ratio, 0] / exact - 1.0))
        worst_after = np.max(np.abs(shared[:ratio, 0] / exact - 1.0))
        rows.append((ratio, before, after, worst_before, worst_after))
        assert after < before
        assert worst_after < worst_before
        assert after < 0.05
    for ratio, before, after, wb, wa in rows:
        print(f"z0 {z0:g} ratio {ratio}: first cell {before:.3%} -> "
              f"{after:.3%}, worst layer {wb:.3%} -> {wa:.3%}")


def test_a_child_without_finer_layers_is_refused():
    from woof.ingest.nest_init import _ladder_arrays
    same = _ladder_arrays(_coord(PARENT_ETA), with_cf=False)
    plan = VerticalNestPlan.from_coefficients(
        parent=_parent_ladder(), child=same,
        p_top=P_TOP, hypsometric_opt=2, base_temp=290.0)
    with pytest.raises(VerticalNestRefused, match="1 layer below"):
        LogLawShare.build(plan, 0.1)
    with pytest.raises(VerticalNestRefused, match="> 0 m"):
        LogLawShare.build(_plan(3), 0.0)


def _cfg(**overrides):
    values = dict(nx=20, ny=20, nz=27, dx=100.0, dy=100.0, ztop=15000.0,
                  dt=0.5, run_seconds=0.0, nested=True,
                  nest_loglaw_fill=1)
    values.update(overrides)
    return RunConfig(**values)


def test_the_configuration_door():
    validate_run_config(_cfg())
    validate_run_config(_cfg(nest_loglaw_z0=0.5))
    for overrides, match in (
            (dict(nest_loglaw_fill=2), "0 \\(off\\) or 1"),
            (dict(nest_loglaw_z0=0.0), "> 0 m"),
            (dict(nest_loglaw_fill=0, nest_loglaw_z0=0.5), "silently ignored"),
            (dict(nested=False), "not nested")):
        with pytest.raises(ConfigurationRefused, match=match):
            validate_run_config(_cfg(**overrides))


@requires_gpu
def test_the_device_share_writes_the_host_words():
    import cupy as cp

    plan = _plan(4)
    share = LogLawShare.build(plan, 0.1)
    rng = np.random.default_rng(2)
    host = rng.uniform(-2e5, 2e5, (plan.nz_child, 7, 9)).astype(np.float32)
    device = cp.asarray(host)
    share.apply(host)
    share.apply(device)
    assert np.array_equal(cp.asnumpy(device).view(np.uint32),
                          host.view(np.uint32))
