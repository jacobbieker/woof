"""The regional adjoint's handlers for rrtmgp_raise_top_interfaces, against the kernel itself.

Breakage this prevents: #1064 (FU-9) raised RRTMGP's top interfaces onto the pressure ladder with a kernel
launch instead of array operations, and the regional adjoint had no handler for the new kernel, so
`woof adjoint-test` stopped at it on every card.  The kernel keeps a column's own value where it is at or
above the ladder (v == ladder included) or NaN, and takes the ladder's otherwise: the tangent and the
adjoint pass the perturbation through exactly there and drop it elsewhere, and they are each other's
transpose.
"""
import numpy as np
import pytest

from conftest import requires_gpu


def _case(cp):
    from woof.core import rrtmgp
    ncol, nlev = 6, 12
    ladder = rrtmgp._top_ladder_device()
    nladder = int(ladder.size)
    n = min(rrtmgp.TOP_LADDER_INTERFACES, nlev)
    rung = cp.asnumpy(ladder)[nladder - n:]
    plev = np.tile(np.linspace(9.0e4, 1.0e3, nlev, dtype=np.float32), (ncol, 1))
    top = plev[:, nlev - n:]
    top[0] = rung                      # exactly on the ladder: kept
    top[1] = rung * np.float32(0.5)    # below it: raised
    top[2] = rung * np.float32(2.0)    # above it: kept
    top[3, 0] = np.nan                 # a NaN of the column: kept
    top[3, 1:] = rung[1:] * np.float32(0.25)
    plev = cp.asarray(plev)
    return plev, ladder, ncol, nlev, n, nladder


@pytest.mark.gpu
@requires_gpu
def test_the_tangent_is_the_kernels_switch_and_the_adjoint_its_transpose():
    import cupy as cp
    from woof.ad.regional.families.rrtmgp_rad import handlers as H
    from woof.ad.regional.recorder import DEFAULT_OUT_INDICES
    from woof.core.kernels import get_kernel
    assert DEFAULT_OUT_INDICES["rrtmgp_raise_top_interfaces"] == {0}
    plev, ladder, ncol, nlev, n, nladder = _case(cp)
    pre = [plev.copy(), ladder, np.int32(ncol), np.int32(nlev), np.int32(n), np.int32(nladder)]
    out = plev.copy()
    get_kernel("rrtmgp_cloud", "rrtmgp_raise_top_interfaces")(
        ((ncol * n + 255) // 256,), (256,), (out, ladder, np.int32(ncol), np.int32(nlev), np.int32(n),
                                            np.int32(nladder)))
    before, after = cp.asnumpy(pre[0]), cp.asnumpy(out)
    kept = (before == after) | (np.isnan(before) & np.isnan(after))
    raised = ~kept
    assert raised[1, nlev - n:].all() and kept[0].all() and kept[2].all() and kept[3, nlev - n]
    assert not raised[:, :nlev - n].any()

    rng = np.random.default_rng(7)
    t = rng.standard_normal((ncol, nlev))
    c = rng.standard_normal((ncol, nlev))
    j = cp.asnumpy(H.JVP_HANDLERS["rrtmgp_raise_top_interfaces"](None, pre, {0: cp.asarray(t)})[0])
    np.testing.assert_array_equal(j, np.where(kept, t, 0.0))    # 1 where kept (v == ladder, NaN), 0 where raised
    grads = {0: cp.zeros((ncol, nlev), dtype=cp.float64)}
    H.HANDLERS["rrtmgp_raise_top_interfaces"](None, pre, {0: cp.asarray(c)}, grads)
    g = cp.asnumpy(grads[0])
    np.testing.assert_array_equal(g, np.where(kept, c, 0.0))
    lhs, rhs = float(np.sum(j * c)), float(np.sum(t * g))
    assert abs(lhs - rhs) <= 1e-13 * max(1.0, abs(lhs))

    # the adjoint is the tangent's transpose, built independently of the expected mask: the dense Jacobian
    # from the JVP of each unit tangent against the one from the bwd of each unit cotangent
    m = ncol * nlev
    jac_t, jac_a = np.zeros((m, m)), np.zeros((m, m))
    for k in range(m):
        e = np.zeros(m)
        e[k] = 1.0
        e = cp.asarray(e.reshape(ncol, nlev))
        jac_t[:, k] = cp.asnumpy(H.JVP_HANDLERS["rrtmgp_raise_top_interfaces"](None, pre, {0: e})[0]).ravel()
        gk = {0: cp.zeros((ncol, nlev), dtype=cp.float64)}
        H.HANDLERS["rrtmgp_raise_top_interfaces"](None, pre, {0: e}, gk)
        jac_a[k, :] = cp.asnumpy(gk[0]).ravel()
    np.testing.assert_array_equal(jac_t, jac_a)

    # a non-finite cotangent/tangent where the ladder replaced the value has derivative 0: nothing leaks
    bad = np.where(raised, np.nan, c)
    bad[raised.nonzero()[0][0], raised.nonzero()[1][0]] = np.inf
    gb = {0: cp.zeros((ncol, nlev), dtype=cp.float64)}
    H.HANDLERS["rrtmgp_raise_top_interfaces"](None, pre, {0: cp.asarray(bad)}, gb)
    np.testing.assert_array_equal(cp.asnumpy(gb[0]), np.where(kept, c, 0.0))
    jb = cp.asnumpy(H.JVP_HANDLERS["rrtmgp_raise_top_interfaces"](None, pre, {0: cp.asarray(bad)})[0])
    np.testing.assert_array_equal(jb, np.where(kept, c, 0.0))


@pytest.mark.gpu
@requires_gpu
def test_the_tangent_of_no_perturbation_is_zero():
    import cupy as cp
    from woof.ad.regional.families.rrtmgp_rad import handlers as H
    plev, ladder, ncol, nlev, n, nladder = _case(cp)
    pre = [plev, ladder, np.int32(ncol), np.int32(nlev), np.int32(n), np.int32(nladder)]
    j = H.JVP_HANDLERS["rrtmgp_raise_top_interfaces"](None, pre, {})[0]
    assert j.shape == plev.shape and not bool(cp.any(j))
