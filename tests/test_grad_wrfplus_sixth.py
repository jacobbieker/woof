"""Sixth-order horizontal diffusion TL/AD (diff_6th_opt 1 and 2,
woof.grad.wrfplus.sixth): the u, v, w and mass rows, WRF 4.8.1's form
(hybrid c1/c2, map factors, diff_6th_slopeopt's damping) and WRFPLUS's.

Breakage this prevents:
- a "wrf"-form row whose words depart from WRF 4.8.1's
  sixth_order_diffusion on a specified domain, or whose TL departs from
  that routine's finite differences;
- a "wrfplus"-form TL/AD that departs from WRFPLUS 4.8.1's
  G_/A_SIXTH_ORDER_DIFFUSION (identical in 4.7.1) on the interior range
  (tests/data/wrfplus/sixth.npz, tools/wrfplus_oracle sixth, built against
  WRFPLUS 4.8.1; the 4.7.1 build writes the same words);
- an adjoint that is not the transpose of its TL (dot-product test), or
  a TL that is not the derivative of the row (TL vs finite differences).

Each probe runs in a child process, as in test_grad_wrfplus_mkessler.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from _grad_backends import BACKENDS, child_backend

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests/data/wrfplus/sixth.npz"
# the window is binary64; Metal (binary32) stays refused there
NO_MLX = [b for b in BACKENDS if b.values[0] != "mlx"]

PRELUDE = '''
import json, numpy as np, woof
import cupy as cp
from woof.grad.wrfplus import sixth as S, _checks as K
out = {}
z = np.load(FIXTURE)
names = sorted({k.split("/")[0] for k in z.files if k.startswith("s6_")})
def dev(d):
    return {k: cp.asarray(v) for k, v in d.items()}
def load(name):
    d = json.loads(str(z[name + "/dims"]))
    tr = dev({k.split("/")[-1]: z[k] for k in z.files if k.startswith(name + "/traj/")})
    pe = dev({k.split("/")[-1]: z[k] for k in z.files if k.startswith(name + "/pert/")})
    return d, tr, pe
def geom(d, form):
    return S.SixthGeometry(d["nz"], d["ny"], d["nx"], d["stagger"], d["opt"],
                           d["factor"] * 0.015625 / (2.0 * d["dt"]), form=form,
                           slope=d["slope"] if form == "wrf" else 0, thresh=d["thresh"],
                           dx=d["dx"], dy=d["dy"])
def row(g, tr, pe, t0):
    st = {"tend": cp.asarray(t0.copy())}
    sd = {"tend": cp.zeros(t0.shape)}
    S.s6_tl(st, sd, tr, pe, g)
    return cp.asnumpy(st["tend"]), cp.asnumpy(sd["tend"])
def rel(a, b, m=None):
    if m is not None:
        a, b = a[m], b[m]
    return float(np.abs(a - b).max() / max(np.abs(b).max(), 1e-300))
'''


def _run(backend, body, tmp_path):
    env = dict(os.environ, WOOF_BACKEND=child_backend(backend), PYTHONPATH=str(ROOT),
               WOOF_HOST_CACHE=str(tmp_path / "hostcache"), WOOF_HOST_THREADS="4")
    script = (f"FIXTURE = {str(FIXTURE)!r}\n" + PRELUDE + body
              + "\nprint('RESULT ' + json.dumps(out))\n")
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True,
                          env=env, timeout=1800)
    assert done.returncode == 0, done.stderr[-4000:]
    line = [ln for ln in done.stdout.splitlines() if ln.startswith("RESULT ")][-1]
    return json.loads(line[len("RESULT "):])


@pytest.mark.parametrize("backend", NO_MLX)
def test_against_wrf_and_wrfplus(backend, tmp_path):
    """The "wrf" form: WRF 4.8.1's words (the held tendency's starting
    value kept off the range) and its finite differences; the "wrfplus"
    form: G_SIXTH_ORDER_DIFFUSION's base and tangent on the interior,
    A_SIXTH_ORDER_DIFFUSION's field and mut adjoints (seeded there), the
    tendency's adjoint unchanged.  The slope damping takes values strictly
    between 0 and 1 in the slope cases (so the fixture exercises it)."""
    out = _run(backend, '''
for name in names:
    d, tr, pe = load(name)
    t0, seed = z[name + "/tend0"], z[name + "/seed/tend"]
    g = geom(d, "wrf")
    nl, tl = row(g, tr, pe, t0)
    out[name + "/wrf_nl"] = rel(nl, z[name + "/wrf/nl_tend"])
    out[name + "/wrf_tl_fd"] = rel(tl, z[name + "/wrf/fd_tend"])
    if d["slope"]:
        ks, sj, si = S._ranges(g)
        sd = np.concatenate([cp.asnumpy(s).ravel() for s in S._slope(cp, g, tr, ks, sj, si, 0)])
        out[name + "/slope_partial"] = float(((sd > 0) & (sd < 1)).mean())
    g = geom(d, "wrfplus")
    ks, sj, si = S._ranges(g)
    m = np.zeros(t0.shape, bool)
    m[ks, sj, si] = True
    nl, tl = row(g, tr, pe, t0)
    out[name + "/plus_nl"] = rel(nl, z[name + "/wrfplus/tl_tend"], m)
    out[name + "/plus_tl"] = rel(tl, z[name + "/wrfplus/tl_d_tend"], m)
    adj = {"field": cp.zeros(t0.shape), "mut": cp.zeros(tr["mut"].shape)}
    st = {"tend": cp.asarray(seed.copy())}
    S.s6_ad(st, tr, adj, g)
    for k in ("field", "mut"):
        out[name + "/plus_ad_" + k] = rel(cp.asnumpy(adj[k]), z[name + "/wrfplus/ad_" + k])
    out[name + "/plus_adst"] = rel(cp.asnumpy(st["tend"]), z[name + "/wrfplus/adst_tend"])
''', tmp_path)
    assert len([k for k in out if k.endswith("/wrf_nl")]) == 8
    for key, v in out.items():
        if key.endswith("slope_partial"):
            assert v > 0.05, (key, v)
        elif key.endswith("wrf_tl_fd"):
            assert v < 1e-8, (key, v)
        else:
            assert v < 1e-13, (key, v)


@pytest.mark.parametrize("backend", NO_MLX)
def test_dot_product_and_tl(backend, tmp_path):
    """<TL dx, dy> == <dx, AD dy> to 1e-13, and the TL converges on the
    row's own finite differences, for both forms of every case."""
    out = _run(backend, '''
for name in names:
    d, tr, pe = load(name)
    t0 = z[name + "/tend0"]
    rng = np.random.default_rng(7)
    for form in ("wrf", "wrfplus"):
        g = geom(d, form)
        def model(x):
            st = {"tend": cp.zeros(t0.shape)}
            S.s6_tl(st, None, dict(tr, field=x[0], mut=x[1]), None, g)
            return [st["tend"]]
        def tl(dx):
            sd = {"tend": cp.zeros(t0.shape)}
            S.s6_tl({"tend": cp.zeros(t0.shape)}, sd, tr, {"field": dx[0], "mut": dx[1]}, g,
                    nl=False)
            return [sd["tend"]]
        def ad(dy):
            adj = {"field": cp.zeros(t0.shape), "mut": cp.zeros(tr["mut"].shape)}
            S.s6_ad({"tend": dy[0]}, tr, adj, g)
            return [adj["field"], adj["mut"]]
        dy = [cp.asarray(rng.standard_normal(t0.shape))]
        out[f"{name}/{form}/dot"] = K.dot_product(tl, ad, [pe["field"], pe["mut"]], dy)
        conv = K.tl_convergence(model, tl, [tr["field"], tr["mut"]],
                                [pe["field"], pe["mut"]], [1e-4, 1e-6])
        out[f"{name}/{form}/fd"] = abs(conv[-1][1] - 1.0)
''', tmp_path)
    assert len(out) == 8 * 2 * 2
    for key, v in out.items():
        assert v < (1e-13 if key.endswith("dot") else 1e-6), (key, v)
