"""Surface drag TL/AD (P3a, woof.grad.wrfplus.sfcdrag): WRF's SURFACE_DRAG
(bl_pbl_physics = 0, sf_sfclay_physics > 0 without a PBL), the drag
tendencies ``rublten``, ``rvblten`` on the lowest 1000 m above the terrain,
from the lowest level's wind, the heights and the land mask, with the
coastal ``cd`` (a staggered neighbour of the other kind), the land and
water coefficients and the 0.003 cap.

Breakage this prevents:
- an adjoint that is not the transpose of its TL (dot-product test);
- an adjoint that overwrites instead of adding into its inputs, or that
  leaves the adjoint of the tendencies (which the primal overwrites)
  in place;
- a TL that is not the derivative of the base state (TL vs finite
  differences; the cases keep the coefficient's branches off their edges);
- a base-only (no tape) path whose words differ from the TL path's NL;
- a TL/AD/NL that departs from WRFPLUS 4.7.1's G_/A_SURFACE_DRAG or from
  WRF 4.7.1's nonlinear surface_drag and its finite differences
  (tests/data/wrfplus/sfcdrag.npz, made by tools/wrfplus_oracle).

Each probe runs in a child process, as in test_grad_wrfplus_pdadv.
"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests/data/wrfplus/sfcdrag.npz"


def _has_cuda() -> bool:
    try:
        import cupy  # noqa: F401
        return bool(getattr(cupy, "__woof_facade__", False)) is False and \
            cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


def _has_metal() -> bool:
    try:
        import mlx.core as mx
        return bool(mx.metal.is_available())
    except Exception:
        return False


HAVE_CXX = any(shutil.which(c) for c in ("clang++", "g++", "c++"))
BACKENDS = [pytest.param("host", marks=pytest.mark.skipif(not HAVE_CXX, reason="no C++ compiler")),
            pytest.param("cuda", marks=pytest.mark.skipif(not _has_cuda(), reason="no CUDA card")),
            pytest.param("mlx", marks=pytest.mark.skipif(not _has_metal(), reason="no Metal"))]
NO_MLX = [b for b in BACKENDS if b.values[0] != "mlx"]

# The west/south edge's land mask (``edge_xland``: 0 off the domain, land
# 1 and water 2 at the edge), and a small domain.
CONFIGS = [dict(), dict(edge_xland=1.0), dict(edge_xland=2.0),
           dict(nz=4, ny=3, nx=5, edge_xland=1.0), dict(nz=1, ny=2, nx=2),
           dict(nz=12, ny=5, nx=4, edge_xland=2.0)]

STRICT_ENV = {"GPUWM_WRF_EXACT": "1", "WOOF_WRF_EXACT_DIAGNOSTICS": "1",
              "WOOF_WRF_EXACT_ADVECTION": "1", "GPUWM_WRF_EXACT_DIFFUSION": "1",
              "GPUWM_WRF_EXACT_BIGSTEP": "1"}


def _run(backend, body, tmp_path, extra_env=None, default_build=False):
    env = dict(os.environ, WOOF_BACKEND=backend, PYTHONPATH=str(ROOT),
               WOOF_HOST_CACHE=str(tmp_path / "hostcache"), WOOF_HOST_THREADS="4")
    if default_build:   # the default build even under a strict session
        env = {k: v for k, v in env.items()
               if not k.startswith(("GPUWM_WRF_EXACT", "WOOF_WRF_EXACT"))}
    env.update(extra_env or {})
    prelude = (
        "import json, numpy as np, woof\nimport cupy as cp\n"
        "from woof.grad.wrfplus import sfcdrag as M, cases as C, _checks as K\n"
        "from woof.grad.wrfplus._mode import base_only\n"
        "out = {}\n"
        "# state names, active names, in/out names (the state the routine reads\n"
        "# and writes: its TL pert_state starts from the perturbation, its AD's\n"
        "# total input adjoint is adj + the leftover adj_state), shapes, geometry,\n"
        "# trajectory, perturbation, tl, ad\n"
        "ST, AC, INOUT = M.SD_STATE, M.SD_ACTIVE, ()\n"
        "SH, GEOM, TRAJ, PERT = M.sd_shapes, C.sd_geometry, C.sd_trajectory, C.sd_perturbation\n"
        "TLF, ADF = M.sd_tl, M.sd_ad\n"
        "def case(over, seed, dt):\n"
        "    over = dict(over)\n"
        "    extra = {k[1:]: over.pop(k) for k in list(over) if k.startswith('_')}\n"
        "    g = GEOM(**over)\n"
        "    tr = TRAJ(g, seed, dt, **extra)\n"
        "    return g, dev(tr), dev(PERT(g, seed + 1000, dt, traj=tr))\n"
        "def dev(d):\n"
        "    return {k: cp.asarray(v) for k, v in d.items()}\n"
        "def host(a):\n"
        "    return cp.asnumpy(a).astype(np.float64)\n"
        "def mask(g, n):\n"
        "    # every column\n"
        "    return np.ones(SH(g)[n], bool)\n"

        "def start(g, tr, pe=None):\n"
        "    # the state the routine overwrites on its columns (and leaves elsewhere)\n"
        "    sh = SH(g)\n"
        "    z = lambda n: cp.zeros(sh[n], tr[AC[0]].dtype)\n"
        "    st = {n: tr[n].copy() if n in tr else z(n) for n in ST}\n"
        "    sd = {n: pe[n].copy() if pe is not None and n in INOUT else z(n) for n in ST}\n"
        "    return st, sd\n"
        "def run_tl(g, tr, pe, nl):\n"
        "    st, sd = start(g, tr, pe)\n"
        "    TLF(st, sd, tr, pe, g, nl=nl)\n"
        "    return st, sd\n"
        "def run_nl(g, tr):\n"
        "    st, _ = start(g, tr)\n"
        "    with base_only():\n"
        "        TLF(st, st, tr, tr, g, nl=True)\n"
        "    return st\n"
        "def run_ad(g, tr, seed, adj=None):\n"
        "    sa = {n: (seed[n].copy() if n in seed else cp.zeros_like(tr[n])) for n in ST}\n"
        "    if adj is None:\n"
        "        adj = {n: cp.zeros_like(tr[n]) for n in AC}\n"
        "    ADF(sa, tr, adj, g)\n"
        "    return sa, adj\n"
        "def total(sa, adj, n):\n"
        "    return adj[n] + sa[n] if n in INOUT else adj[n]\n"
        "def seeds(g, s, dt):\n"
        "    rng = np.random.default_rng(s)\n"
        "    return {n: cp.asarray(rng.standard_normal(SH(g)[n]).astype(dt)) for n in ST}\n")
    script = prelude + body + "\nprint('RESULT ' + json.dumps(out))\n"
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True,
                          env=env, timeout=1800)
    assert done.returncode == 0, done.stderr[-4000:]
    line = [ln for ln in done.stdout.splitlines() if ln.startswith("RESULT ")][-1]
    return json.loads(line[len("RESULT "):])


@pytest.mark.parametrize("backend", BACKENDS)
def test_dot_product(backend, tmp_path):
    """<TL dx, dy> == <dx, AD dy>: 1e-12 in binary64; 1e-5 in binary32.
    The TL's output is pert_state, the AD's the input adjoints."""
    dtypes = ["float32"] if backend == "mlx" else ["float64", "float32"]
    out = _run(backend, f'''
for dtn in {dtypes!r}:
    dt = np.dtype(dtn)
    for i, over in enumerate({CONFIGS!r}):
        g, tr, p = case(over, 11 + i, dt)
        dy = seeds(g, 200 + i, dt)
        def tl(dx):
            return [run_tl(g, tr, dict(zip(AC, dx)), False)[1][n] for n in ST]
        def ad(dys):
            sa, adj = run_ad(g, tr, dict(zip(ST, dys)))
            return [total(sa, adj, n) for n in AC]
        out[f"{{dtn}}/{{i}}"] = K.dot_product(
            tl, ad, [p[n] for n in AC], [dy[n] for n in ST], terms=dtn == "float32")
''', tmp_path)
    assert len(out) == (1 if backend == "mlx" else 2) * len(CONFIGS)
    for key, rel in out.items():
        limit = 1e-12 if key.startswith("float64") else 1e-5
        assert rel < limit, (key, rel)


@pytest.mark.parametrize("backend", BACKENDS)
def test_adjoint_accumulates(backend, tmp_path):
    """The AD adds into a nonzero ``adj`` (on the routine's columns, and
    nowhere else) and zeroes ``adj_state`` there, which the primal
    overwrites; off the columns the seed is left as it was."""
    dtn = "float32" if backend == "mlx" else "float64"
    out = _run(backend, f'''
dt = np.dtype({dtn!r})
for i, over in enumerate({CONFIGS!r}):
    g, tr, s = case(over, 51 + i, dt)
    q = seeds(g, 500 + i, dt)
    sa, zero = run_ad(g, tr, q)
    _, adj = run_ad(g, tr, q, {{n: s[n].copy() for n in AC}})
    contrib = 0.0
    for n in ST:
        m = mask(g, n)
        out[f"{{i}}/state_on_cols/{{n}}"] = float(np.abs(host(sa[n])[m]).max())
        out[f"{{i}}/state_off_cols/{{n}}"] = float(np.abs(host(sa[n] - q[n])[~m]).max()) if (~m).any() else 0.0
    for n in AC:
        want = host(s[n]) + host(zero[n])
        got = host(adj[n])
        scale = max(float(np.abs(want).max()), 1e-300)
        out[f"{{i}}/adj/{{n}}"] = float(np.abs(got - want).max()) / scale
        contrib += float(np.abs(host(zero[n])).max())
    out[f"{{i}}/contributes"] = contrib
''', tmp_path)
    limit = 1e-5 if backend == "mlx" else 1e-13
    for key, v in out.items():
        if key.endswith("contributes"):
            assert v > 0, (key, v)           # the adjoint is not a no-op
        elif "state_" in key:
            assert v == 0, (key, v)
        else:
            assert v < limit, (key, v)



@pytest.mark.parametrize("backend", NO_MLX)
def test_tl_matches_finite_differences(backend, tmp_path):
    """||NL(x + a dx) - NL(x) - a TL dx|| / ||a TL dx|| -> 0 as O(a), and
    ||NL(x + a dx) - NL(x)|| / ||a TL dx|| -> 1, in binary64.  The drag is
    smooth but for the branches on the wind speed (cd's 1e-4 v0 term and its
    caps) and the 1000 m layer's edge; the cases keep both off their edges."""
    out = _run(backend, f'''
for i, over in enumerate({CONFIGS!r}):
    g, tr, p = case(over, 31 + i, np.float64)
    def model(xs):
        t = dict(tr); t.update(dict(zip(AC, xs)))
        st = run_nl(g, t)
        return [st[n] for n in ST]
    def tl(dx):
        return [run_tl(g, tr, dict(zip(AC, dx)), False)[1][n] for n in ST]
    alphas = [1e-3, 1e-5, 1e-7]
    x, dx = [tr[n] for n in AC], [p[n] for n in AC]
    rows = K.tl_residual(model, tl, x, dx, alphas)
    conv = K.tl_convergence(model, tl, x, dx, alphas)
    r = dict(rows=rows, conv=conv, nonzero=float(max(np.abs(host(v)).max() for v in tl(dx))))

    out[str(i)] = r
''', tmp_path)
    assert len(out) == len(CONFIGS)
    for key, r in out.items():
        assert r["nonzero"] > 0, (key, r)
        misfits = [m for _, m in r["rows"]]
        # truncation falls as O(a) until roundoff (a 1e-16 / a) takes over
        assert min(misfits) < 1e-6, (key, r)
        assert misfits[1] < 1e-4, (key, r)
        assert min(abs(c - 1) for _, c in r["conv"]) < 1e-6, (key, r)


@pytest.mark.parametrize("backend", BACKENDS)
def test_wrfplus_oracle_agreement(backend, tmp_path):
    """On every column woof's NL, TL and AD reproduce WRFPLUS 4.7.1
    G_/A_SURFACE_DRAG (the four cases: land, water and coast at the domain's
    edge, and a small domain), and the TL is WRF 4.7.1's nonlinear
    surface_drag finite-differenced along the perturbation to that
    difference's accuracy.  Binary32 on Metal, with the tolerances of its
    rounding."""
    dtn = "float32" if backend == "mlx" else "float64"
    out = _run(backend, f'''
import json as J
z = np.load({str(FIXTURE)!r})
dt = np.dtype({dtn!r})
for name in sorted({{k.split("/")[0] for k in z.files if "/" in k}}):
    g = M.SDGeometry(**J.loads(str(z[name + "/geometry"])))
    pre = name + "/"
    pick = lambda kind: {{k[len(pre + kind) + 1:]: cp.asarray(z[k].astype(dt))
                          for k in z.files if k.startswith(pre + kind + "/")}}
    tr, pe, sd = pick("traj"), pick("pert"), pick("seed")
    w = pre + "wrfplus/"
    rel = lambda a, b, m: float(np.abs(a - b)[m].max()) / max(float(np.abs(b[m]).max()), 1e-300)
    st, ps = run_tl(g, tr, pe, True)
    for n in ST:
        m = mask(g, n)
        out[pre + "nl_" + n] = rel(host(st[n]), z[w + "nl_" + n], m)
        out[pre + "tl_" + n] = rel(host(ps[n]), z[w + "tl_" + n], m)
        out[pre + "fd_" + n] = rel(host(ps[n]), z[pre + "wrf/fd_" + n], m)
    sa, adj = run_ad(g, tr, sd)
    for n in AC:
        out[pre + "ad_" + n] = rel(host(total(sa, adj, n)), z[w + "ad_" + n], mask(g, n))

''', tmp_path)
    ncases = 4
    assert len(out) >= ncases * (3 * 2 + 3)
    # binary64: the routine's own arithmetic; WRF's central difference of its
    # nonlinear code is a finite difference (``fd``), looser
    limits = {"float64": dict(exact=1e-13, fd=1e-6),
              "float32": dict(exact=1e-4, fd=1e-3)}[dtn]
    bad = {}
    for key, v in out.items():
        if "/" not in key or key.rsplit("/", 1)[1].startswith("extra"):
            continue
        kind = key.rsplit("/", 1)[1].split("_")[0]
        if not v < limits["fd" if kind == "fd" else "exact"]:
            bad[key] = v
    assert not bad, sorted(bad.items())


@pytest.mark.parametrize("backend", BACKENDS)
def test_base_only_gives_the_nl_words(backend, tmp_path):
    """``base_only()`` (no tape) gives the state the TL path gives with
    nl=True, word for word, and writes no ``pert_state``."""
    dtypes = ["float32"] if backend == "mlx" else ["float64", "float32"]
    out = _run(backend, f'''
for dtn in {dtypes!r}:
    dt = np.dtype(dtn)
    for i, over in enumerate({CONFIGS!r}):
        g, tr, p = case(over, 71 + i, dt)
        st, _ = run_tl(g, tr, p, True)
        base = run_nl(g, tr)
        s0, sd0 = start(g, tr, p)
        with base_only():
            TLF(s0, sd0, tr, p, g, nl=True)
        udt = np.uint64 if dtn == "float64" else np.uint32
        for n in ST:
            out[f"{{dtn}}/{{i}}/{{n}}"] = int((cp.asnumpy(st[n]).view(udt)
                                              != cp.asnumpy(base[n]).view(udt)).sum())
            out[f"{{dtn}}/{{i}}/pert/{{n}}"] = int(
                (cp.asnumpy(sd0[n]) != cp.asnumpy(start(g, tr, p)[1][n])).sum())
        out[f"{{dtn}}/{{i}}/moves"] = float(max(np.abs(host(base[n]) - host(start(g, tr)[0][n])).max()
                                              for n in ST))
''', tmp_path)
    assert len(out) == (1 if backend == "mlx" else 2) * len(CONFIGS) * (2 * 2 + 1)
    for key, v in out.items():
        if key.endswith("moves"):
            assert v > 0, (key, v)           # the routine changes the state
        else:
            assert v == 0, (key, v)

