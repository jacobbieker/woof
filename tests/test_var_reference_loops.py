"""The reference tier's vertical transforms, one array operation per level
or mode, give the words of the statement-by-statement loops they replaced
(WRFDA's order: each output word sums its terms in the same order).

The loops below are the old code, kept here as the witness.
"""

from __future__ import annotations

import numpy as np

from woof.da.var import reference as ref


def _vvtovp_loops(evec, val, vv, levels):
    nx, ny, mz = vv.shape
    vp = np.zeros((nx, ny, levels))
    for k in range(levels):
        acc = np.zeros((nx, ny))
        for m in range(mz):
            temp = evec[:, k, m] * val[:, m]
            acc = acc + temp[None, :] * vv[:, :, m]
        vp[:, :, k] = acc
    return vp


def _vvtovp_adj_loops(evec, val, vp, mz):
    nx, ny, levels = vp.shape
    vv = np.zeros((nx, ny, mz))
    for m in range(mz):
        acc = np.zeros((nx, ny))
        for k in range(levels):
            temp = evec[:, k, m] * val[:, m]
            acc = acc + temp[None, :] * vp[:, :, k]
        vv[:, :, m] = acc
    return vv


def _same(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    assert a.shape == b.shape
    assert np.array_equal(a.view(np.uint64), b.view(np.uint64))


def _words(rng, shape):
    x = rng.standard_normal(shape) * np.exp(rng.uniform(-30, 30, shape))
    x.flat[::17] = -0.0
    return x


def test_vvtovp_and_adjoint_match_the_loops():
    rng = np.random.default_rng(5)
    nx, ny, nk, mz = 7, 6, 9, 5
    evec, val = _words(rng, (ny, nk, mz)), _words(rng, (ny, mz))
    vv = _words(rng, (nx, ny, mz))
    for levels in (nk, nk - 2):
        _same(ref.vvtovp(evec, val, vv, levels), _vvtovp_loops(evec, val, vv, levels))
        vp = _words(rng, (nx, ny, levels))
        for m in (mz, mz - 2):
            _same(ref.vvtovp_adj(evec, val, vp, m), _vvtovp_adj_loops(evec, val, vp, m))


def _vptox_balance_loops(v1, v3, rt):
    v3 = v3.copy()
    nz = v1.shape[2]
    for k1 in range(nz):
        for k in range(nz):
            v3[:, :, k] = v3[:, :, k] + rt[None, :, k, k1] * v1[:, :, k1]
    return v3


def _vptox_balance_adj_loops(v1, t, rt):
    v1 = v1.copy()
    nz = t.shape[2]
    for k1 in range(nz):
        for k in range(nz):
            v1[:, :, k1] = v1[:, :, k1] + rt[None, :, k, k1] * t[:, :, k]
    return v1


def test_vptox_and_adjoint_match_the_loops():
    rng = np.random.default_rng(11)
    nx, ny, nz = 8, 7, 10
    reg = {"psi_t": _words(rng, (ny, nz, nz)), "psi_ps": _words(rng, (ny, nz)), "psi_chi": _words(rng, (ny, nz))}
    coefx, coefy = _words(rng, (nx, ny)), _words(rng, (nx, ny))
    qs = _words(rng, (nx, ny, nz))
    vp = {f"v{n}": _words(rng, (nx, ny, nz)) for n in range(1, 5)}
    vp["v5"] = _words(rng, (nx, ny, 1))
    out, xa = ref.vptox(vp, reg, 5, coefx, coefy, qs)
    _same(out["v3"], _vptox_balance_loops(vp["v1"], vp["v3"], reg["psi_t"]))
    _same(xa["t"], out["v3"])
    xa = {k: _words(rng, (nx, ny, nz)) for k in ("u", "v", "t", "q")}
    xa["psfc"] = _words(rng, (nx, ny))
    got = ref.vptox_adj(xa, reg, 5, coefx, coefy, qs)
    # the old adjoint up to the balance term, then the balance loops, then the rest
    nz_ = nz
    z = np.zeros((nx, ny, nz_))
    v1, v2 = ref.psichi_to_uv_adj(xa["u"], xa["v"], coefx, coefy, z.copy(), z.copy())
    v1 = v1 + reg["psi_ps"][None, :, :] * xa["psfc"][:, :, None]
    v1 = _vptox_balance_adj_loops(v1, xa["t"], reg["psi_t"])
    v1 = v1 + reg["psi_chi"][None, :, :] * v2
    _same(got["v1"], v1)


def test_llxy_hoisted_factors_give_the_same_words():
    """llxy with the true-latitude factors computed once and sin/cos from one
    series: the words of the per-call formula."""
    from woof.core import crmath as cm
    from woof.da.var.obs_wrfda import RAD_PER_DEG, LambertWRFDA

    south = LambertWRFDA(cen_lat=-30.5, cen_lon=21.0, stand_lon=21.0, truelat1=-25.0, truelat2=-35.0,
                         moad_cen_lat=-30.5, dx=9000.0, ide=97, jde=97)
    north = LambertWRFDA(cen_lat=40.0, cen_lon=-98.0, stand_lon=-98.0, truelat1=30.0, truelat2=60.0,
                         moad_cen_lat=40.0, dx=30000.0, ide=73, jde=60)
    rng = np.random.default_rng(3)
    cases = [(south, lat, lon) for lat, lon in zip(rng.uniform(-36, -25, 30), rng.uniform(14, 28, 30))]
    cases += [(north, lat, lon) for lat, lon in zip(rng.uniform(30, 50, 30), rng.uniform(-120, -75, 30))]
    for proj, lat, lon in cases:
        lat, lon = float(lat), float(lon)
        deltalon = lon - proj.stand_lon
        ctl1r = cm.cos(proj.truelat1 * RAD_PER_DEG)
        ratio = (cm.tan((90.0 * proj.hemi - lat) * RAD_PER_DEG / 2.0)
                 / cm.tan((90.0 * proj.hemi - proj.truelat1) * RAD_PER_DEG / 2.0))
        rm = proj.rebydx * ctl1r / proj.cone * cm.pow_(ratio, proj.cone)
        arg = proj.cone * (deltalon * RAD_PER_DEG)
        x = proj.polei + proj.hemi * rm * cm.sin(arg)
        y = proj.polej - rm * cm.cos(arg)
        if proj.hemi == -1.0:
            x, y = 2.0 - x, 2.0 - y
        assert proj.llxy(lat, lon) == (x + proj.knowni - 1.0, y + proj.knownj - 1.0)
    assert cm.sin_cos(0.0) == (cm.sin(0.0), cm.cos(0.0)) and str(cm.sin_cos(-0.0)[0]) == "-0.0"
