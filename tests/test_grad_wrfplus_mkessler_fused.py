"""The fused CUDA route of WRFPLUS's modified Kessler TL/AD (4D-Var L0;
woof/grad/wrfplus/kernels/mkessler.cu, mkessler._fused_record, selected by
woof.grad.wrfplus._fused).

Breakage this prevents:
- a fused base, TL or AD that departs from the tape route's (the spec,
  mkessler._record) beyond the last bits: columns whose rain falls from one
  to tens of substeps (nfall varies across them), saturation adjustment
  both ways, autoconversion; float64 within 1e-12 relative (of the field's
  largest value), float32 within 1e-4;
- a fused adjoint that is not its TL's transpose (dot-product test);
- a base-only build (-DWRFPLUS_TL=0) whose words differ from the joint
  build's base;
- a composite (physics.mp_tl / mp_ad) that changes with the route beyond
  those tolerances;
- a fused composite that reads the card ahead of a graph (``nmax``), or
  whose CUDA-graph capture is refused or replays other words;
- exact mode taking the fused route without the explicit opt-in.

CUDA only (the fused kernels are CuPy RawModules); each probe runs in a
child process.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from _grad_backends import BACKENDS

ROOT = Path(__file__).resolve().parents[1]
CUDA = [b for b in BACKENDS if b.values[0] == "cuda"]
pytestmark = pytest.mark.parametrize("backend", CUDA)

#: (geometry overrides, rain scale): heavy rain over long steps (nfall up
#: to tens), a specified ring, a short step, the L0 level count
CONFIGS = [(dict(nz=30, ny=9, nx=10, dt=600.0), 12.0),
           (dict(nz=20, ny=8, nx=9, dt=300.0, spec_zone=1), 3.0),
           (dict(nz=12, ny=7, nx=8, dt=20.0), 1.0),
           (dict(nz=40, ny=6, nx=7, dt=360.0), 6.0)]

_PRELUDE = '''
import json, os, numpy as np, woof
import cupy as cp
from woof.grad.wrfplus import mkessler as M, cases as C, _checks as K, _fused as F
from woof.grad.wrfplus._mode import base_only
out = {}
ST, AC, INOUT = M.MK_STATE, M.MK_ACTIVE, M.MK_INOUT
def route(fused):
    os.environ["WOOF_WRFPLUS_FUSED_PHYSICS"] = "1" if fused else "0"
def dev(d):
    return {k: cp.asarray(v) for k, v in d.items()}
def host(a):
    return cp.asnumpy(a).astype(np.float64)
def case(over, rainy, seed, dt):
    g = C.mk_geometry(**over)
    tr = C.mk_trajectory(g, seed, dt, rainy=rainy)
    return g, dev(tr), dev(C.mk_perturbation(g, seed + 1000, dt, traj=tr))
def start(g, tr, pe=None):
    sh = M.mk_shapes(g)
    z = lambda n: cp.zeros(sh[n], tr["th"].dtype)
    st = {n: tr[n].copy() if n in tr else z(n) for n in ST}
    sd = {n: pe[n].copy() if pe is not None and n in INOUT else z(n) for n in ST}
    return st, sd
def run_tl(g, tr, pe, nl=True):
    st, sd = start(g, tr, pe)
    M.mk_tl(st, sd, tr, pe, g, nl=nl)
    return st, sd
def run_ad(g, tr, seed):
    sa = {n: seed[n].copy() for n in ST}
    adj = {n: cp.zeros_like(tr[n]) for n in AC}
    M.mk_ad(sa, tr, adj, g)
    return {n: adj[n] + sa[n] if n in INOUT else adj[n] for n in AC}
def seeds(g, s, dt):
    rng = np.random.default_rng(s)
    return {n: cp.asarray(rng.standard_normal(M.mk_shapes(g)[n]).astype(dt)) for n in ST}
def rel(a, b):
    a, b = host(a), host(b)
    return float(np.abs(a - b).max()) / max(float(np.abs(b).max()), 1e-300)
'''

#: composite inputs at a small grid (bench_phys.py's fields)
_COMPOSITE = '''
from woof.grad.wrfplus import physics as PH, _tapegraph as TG
def mp_case(nz, ny, nx, seed, dtn):
    rng = np.random.default_rng(seed)
    k = np.arange(nz)[:, None, None] + 0.5
    kw = np.arange(nz + 1)[:, None, None]
    m = (nz, ny, nx)
    f = lambda a: cp.asarray(np.broadcast_to(a, a.shape).astype(dtn))
    nse = lambda shape, s: rng.standard_normal(shape) * s
    pb = 100000.0 * np.exp(-k / 14.0) * np.ones(m)
    x = {"thp": f(k * 1.5 + nse(m, 0.5)), "al": f(nse(m, 1e-3)), "p_pert": f(nse(m, 50)),
         "qv": f(np.abs(0.016 * np.exp(-k / 8) * (1 + nse(m, 0.2)))),
         "qc": f(np.maximum(nse(m, 2e-4), 0)), "qr": f(np.maximum(nse(m, 3e-3), 0)),
         "alb": f(1.0 / (1.2 * np.exp(-k / 9)) * np.ones(m)), "pb": f(pb),
         "php": f(nse((nz + 1, ny, nx), 5)), "phb": f(9.81 * 400.0 * kw * np.ones((nz + 1, ny, nx))),
         "h_diabatic": cp.zeros(m, dtype=dtn)}
    s = PH.PhysicsSpec(nz, ny, nx, dt=360.0, p_top=5000.0,
                       mp=M.MKGeometry(nz, ny, nx, 360.0, spec_zone=1), zero_out=2)
    return x, s
def mp_pert(x, seed):
    rng = np.random.default_rng(seed)
    return {n: cp.asarray(rng.standard_normal(a.shape).astype(a.dtype)) * float(cp.abs(a).max() + 1e-3) * 1e-3
            for n, a in x.items()}
def mp_tl(x, dx, s):
    xx = {n: a.copy() for n, a in x.items()}
    dd = {n: a.copy() for n, a in dx.items()}
    PH.mp_tl(xx, dd, s, True)
    return xx, dd
def mp_ad(x, ax, s):
    aa = {n: a.copy() for n, a in ax.items()}
    PH.mp_ad(aa, x, s)
    return aa
'''


def _run(backend, body, tmp_path, env=None):
    e = {k: v for k, v in os.environ.items()
         if not k.startswith(("GPUWM_WRF_EXACT", "WOOF_WRF_EXACT", "WOOF_WRFPLUS_"))}
    e.update(WOOF_BACKEND=backend, PYTHONPATH=str(ROOT), WOOF_HOST_CACHE=str(tmp_path / "hc"))
    e.update(env or {})
    script = _PRELUDE + body + "\nprint('RESULT ' + json.dumps(out))\n"
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True,
                          env=e, timeout=1800)
    assert done.returncode == 0, done.stderr[-4000:]
    line = [ln for ln in done.stdout.splitlines() if ln.startswith("RESULT ")][-1]
    return json.loads(line[len("RESULT "):])


LIMIT = {"float64": 1e-12, "float32": 1e-4}


def test_fused_matches_the_tape_route(backend, tmp_path):
    """Base, TL and AD of the fused route against the tape route's, each
    output relative to its largest value; the cases cover nfall from one
    to tens (varying across columns), condensation and evaporation, and
    autoconversion."""
    out = _run(backend, f'''
for dtn in ("float64", "float32"):
    dt = np.dtype(dtn)
    for i, (over, rainy) in enumerate({CONFIGS!r}):
        g, tr, p = case(over, rainy, 21 + i, dt)
        dy = seeds(g, 300 + i, dt)
        res = {{}}
        for fused in (True, False):
            route(fused)
            assert F.active(cp) == fused
            st, sd = run_tl(g, tr, p)
            res[fused] = (st, sd, run_ad(g, tr, dy))
        for n in ST:
            out[f"{{dtn}}/{{i}}/base/{{n}}"] = rel(res[True][0][n], res[False][0][n])
            out[f"{{dtn}}/{{i}}/tl/{{n}}"] = rel(res[True][1][n], res[False][1][n])
        for n in AC:
            out[f"{{dtn}}/{{i}}/ad/{{n}}"] = rel(res[True][2][n], res[False][2][n])
        if dtn == "float64":
            c = g.cols
            nf = host(M._smallstep(cp, tr["qr"][c], tr["rho"][c], 1.0 / tr["dz8w"][c], g.dt))
            out[f"cover/{{i}}/nfall_max"] = float(nf.max())
            out[f"cover/{{i}}/nfall_kinds"] = len(np.unique(nf))
            st = res[True][0]
            out[f"cover/{{i}}/condense"] = int((host(st["qv"])[c] < host(tr["qv"])[c] - 1e-12).sum())
            out[f"cover/{{i}}/evaporate"] = int((host(st["qv"])[c] > host(tr["qv"])[c] + 1e-12).sum())
            out[f"cover/{{i}}/rain"] = float(host(st["rainncv"]).max())
''', tmp_path)
    cover = {k: v for k, v in out.items() if k.startswith("cover/")}
    assert cover["cover/0/nfall_max"] >= 10 and cover["cover/0/nfall_kinds"] >= 5, cover
    for i in range(len(CONFIGS)):
        assert cover[f"cover/{i}/condense"] > 0 and cover[f"cover/{i}/evaporate"] > 0, cover
        assert cover[f"cover/{i}/rain"] > 0, cover
    bad = {k: v for k, v in out.items()
           if not k.startswith("cover/") and not v < LIMIT[k.split("/")[0]]}
    assert not bad, sorted(bad.items())
    print("max rel diff fused vs tape:",
          {(d, w): max(v for k, v in out.items() if k.startswith(f"{d}/") and f"/{w}/" in k)
           for d in LIMIT for w in ("base", "tl", "ad")})


def test_fused_dot_product(backend, tmp_path):
    """<TL dx, dy> == <dx, AD dy> on the fused route: 1e-12 in binary64,
    1e-5 (terms-scaled) in binary32."""
    out = _run(backend, f'''
route(True)
for dtn in ("float64", "float32"):
    dt = np.dtype(dtn)
    for i, (over, rainy) in enumerate({CONFIGS!r}):
        g, tr, p = case(over, rainy, 41 + i, dt)
        dy = seeds(g, 400 + i, dt)
        tl = lambda dx: [run_tl(g, tr, dict(zip(AC, dx)), False)[1][n] for n in ST]
        ad = lambda dys: [run_ad(g, tr, dict(zip(ST, dys)))[n] for n in AC]
        out[f"{{dtn}}/{{i}}"] = K.dot_product(tl, ad, [p[n] for n in AC], [dy[n] for n in ST],
                                             terms=dtn == "float32")
''', tmp_path)
    assert len(out) == 2 * len(CONFIGS)
    for key, r in out.items():
        assert r < (1e-12 if key.startswith("float64") else 1e-5), (key, r)


def test_fused_base_only_is_the_joint_base(backend, tmp_path):
    """The base-only build's state is the joint build's base, word for
    word, and leaves pert_state alone."""
    out = _run(backend, f'''
route(True)
for dtn in ("float64", "float32"):
    dt = np.dtype(dtn)
    for i, (over, rainy) in enumerate({CONFIGS!r}):
        g, tr, p = case(over, rainy, 61 + i, dt)
        st, _ = run_tl(g, tr, p)
        s0, sd0 = start(g, tr, p)
        with base_only():
            M.mk_tl(s0, sd0, tr, p, g, nl=True)
        _, sd1 = start(g, tr, p)
        for n in ST:
            out[f"{{dtn}}/{{i}}/{{n}}"] = int((cp.asnumpy(st[n]) != cp.asnumpy(s0[n])).sum())
            out[f"{{dtn}}/{{i}}/pert/{{n}}"] = int((cp.asnumpy(sd0[n]) != cp.asnumpy(sd1[n])).sum())
''', tmp_path)
    assert out and not any(out.values()), {k: v for k, v in out.items() if v}


def test_composite_fused_matches_tape(backend, tmp_path):
    """physics.mp_tl / mp_ad (the post-RK microphysics composite) on the
    fused route against the tape route, eager (no graphs)."""
    out = _run(backend, _COMPOSITE + '''
for dtn in ("float64", "float32"):
    x, s = mp_case(20, 9, 10, 5, dtn)
    dx, ax = mp_pert(x, 6), mp_pert(x, 7)
    res = {}
    for fused in (True, False):
        route(fused)
        res[fused] = mp_tl(x, dx, s) + (mp_ad(x, ax, s),)
    for j, kind in enumerate(("base", "tl", "ad")):
        for n in res[True][j]:
            if float(cp.abs(res[False][j][n]).max()) > 0:
                out[f"{dtn}/{kind}/{n}"] = rel(res[True][j][n], res[False][j][n])
    out[f"{dtn}/nmax"] = M.nfall_max(cp, PH._mp_prep(x, s)[0], s.mp)
''', tmp_path, env={"WOOF_WRFPLUS_TAPE_GRAPH": "0"})
    assert out["float64/nmax"] >= 3, out
    bad = {k: v for k, v in out.items()
           if not k.endswith("nmax") and not v < LIMIT[k.split("/")[0]]}
    assert not bad, sorted(bad.items())


def test_fused_composites_capture_without_a_host_read(backend, tmp_path):
    """On the fused route mp_tl / mp_ad capture as tape graphs and replay
    (never refused), read no ``nmax`` from the card (nfall_max is made to
    raise), and keep the eager words."""
    body = _COMPOSITE + '''
route(True)
def no_read(*a, **k):
    raise AssertionError("nfall_max read on the fused route")
M.nfall_max = no_read
seen = {}
_run0 = TG.run
def counted(name, key, io, written, fn):
    how = _run0(name, key, io, written, fn)
    seen.setdefault(name, []).append(how)
    assert len(key) == (3 if name == "mp_tl" else 2)
    if name == "mp_tl":
        assert key[2] is None
    else:
        assert key[1] is None
    return how
TG.run = counted
x0, s = mp_case(20, 9, 10, 5, "float64")
for rep in range(5):
    x = {n: a * (1.0 + 0.01 * rep) if n in ("qr", "qc") else a for n, a in x0.items()}
    xx, dd = mp_tl(x, mp_pert(x, 10 + rep), s)
    aa = mp_ad(x, mp_pert(x, 20 + rep), s)
    for m, tag in ((xx, "x"), (dd, "dx"), (aa, "ax")):
        for n in sorted(m):
            out[f"{rep}/{tag}/{n}"] = cp.asnumpy(m[n]).tobytes().hex()
out["seen"] = seen
'''
    on = _run(backend, body, tmp_path / "on", env={"WOOF_WRFPLUS_TAPE_GRAPH": "1"})
    off = _run(backend, body, tmp_path / "off", env={"WOOF_WRFPLUS_TAPE_GRAPH": "0"})
    seen_on, seen_off = on.pop("seen"), off.pop("seen")
    assert on == off
    assert set(seen_on) == {"mp_tl", "mp_ad"}, seen_on
    for name, hows in seen_on.items():
        assert "refused" not in hows, (name, hows)
        assert "captured" in hows and "replayed" in hows, (name, hows)
    assert {h for hows in seen_off.values() for h in hows} == {"eager"}


def test_exact_mode_takes_the_tape_route(backend, tmp_path):
    """GPUWM_WRF_EXACT=1 keeps the tape route unless
    WOOF_WRFPLUS_FUSED_PHYSICS=1 opts in; outside exact mode the fused
    route is the default; =0 keeps the tape route."""
    body = '''
calls = []
_f = M._fused_record
def spy(*a, **k):
    calls.append(1)
    return _f(*a, **k)
M._fused_record = spy
g, tr, p = case(dict(nz=12, ny=7, nx=8, dt=120.0), 2.0, 3, np.float64)
run_tl(g, tr, p)
run_ad(g, tr, seeds(g, 4, np.float64))
out["active"] = F.active(cp)
out["calls"] = len(calls)
'''
    rows = {}
    for exact in ("0", "1"):
        for opt in (None, "0", "1"):
            env = {"GPUWM_WRF_EXACT": exact}
            if opt is not None:
                env["WOOF_WRFPLUS_FUSED_PHYSICS"] = opt
            rows[(exact, opt)] = _run(backend, body, tmp_path / f"{exact}{opt}", env=env)
    for (exact, opt), r in rows.items():
        want = opt == "1" or (opt is None and exact == "0")
        assert r["active"] is want and (r["calls"] > 0) is want, (exact, opt, r)
