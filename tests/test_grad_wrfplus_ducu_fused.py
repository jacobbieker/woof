"""DUCU's fused CUDA route (woof.grad.wrfplus.ducu._fused_record,
kernels/ducu.cu; the default on CUDA outside exact mode,
woof.grad.wrfplus._fused) against the linear-tape route it replaces.

Breakage this prevents:
- a fused kernel whose base, TL or adjoint departs from the tape route's
  beyond summation order (the origins are summed in another order): f64
  within 1e-12 and f32 within 1e-4 of each output's largest magnitude,
  on columns where many parcels trigger;
- a fused adjoint that is not the fused TL's transpose (dot-product test);
- a base-only build (-DWRFPLUS_TL=0) whose words differ from the joint
  build's base;
- the composites physics.start_tl/start_ad drifting from the tape route
  with the fused kernels inside, or no longer capturing as tape graphs
  (a host read or upload inside the custom statement);
- a selector that lets exact mode take the fused route unasked, or
  refuses the explicit opt-in.

CUDA only: the fused route is off on every other backend.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from _grad_backends import BACKENDS
from test_grad_wrfplus_ducu import CONFIGS, _run

ROOT = Path(__file__).resolve().parents[1]
CUDA = [b for b in BACKENDS if b.values[0] == "cuda"]
EXACT = {"GPUWM_WRF_EXACT": "1"}

# the default configs and two moist ones where most columns fire
FUSED_CONFIGS = CONFIGS + [dict(nz=40, ny=7, nx=9, _moist=1.0), dict(nz=40, ny=6, nx=6, _moist=0.97)]

_DUMP = '''
from woof.grad.wrfplus import _fused
res = {}
out["fused"] = bool(_fused.active(cp))
for dtn in ("float64", "float32"):
    dt = np.dtype(dtn)
    for i, over in enumerate(%r):
        g, tr, p = case(over, 11 + i, dt)
        st, ps = run_tl(g, tr, p, True)
        sa, adj = run_ad(g, tr, seeds(g, 200 + i, dt))
        pre = f"{dtn}/{i}/"
        for n in ST:
            res[pre + "nl_" + n] = host(st[n])
            res[pre + "tl_" + n] = host(ps[n])
        for n in AC:
            res[pre + "ad_" + n] = host(adj[n])
        nl = np.abs(host(st["rthcuten"]))[g.cols]
        out[pre + "fired"] = int((nl != 0).any(axis=0).sum())
        out[pre + "levels"] = int((nl != 0).sum())
np.savez(%r, **res)
'''


def _rel(a, b):
    scale = max(float(np.abs(b).max()), 1e-300)
    return float(np.abs(a - b).max()) / scale


@pytest.mark.parametrize("backend", CUDA)
def test_fused_matches_tape(backend, tmp_path):
    """NL, TL and AD of the fused route against the tape route
    (WOOF_WRFPLUS_FUSED_PHYSICS=0), on columns where many parcels fire."""
    runs = {}
    for route in ("1", "0"):
        path = tmp_path / f"r{route}.npz"
        info = _run(backend, _DUMP % (FUSED_CONFIGS, str(path)), tmp_path,
                    extra_env={"WOOF_WRFPLUS_FUSED_PHYSICS": route})
        runs[route] = (info, dict(np.load(path)))
    assert runs["1"][0]["fused"] and not runs["0"][0]["fused"]
    fused, tape = runs["1"][1], runs["0"][1]
    assert sorted(fused) == sorted(tape)
    worst, bad = {}, {}
    for key in fused:
        rel = _rel(fused[key], tape[key])
        kind = key.split("/")[0] + "/" + key.rsplit("/", 1)[1].split("_")[0]
        worst[kind] = max(worst.get(kind, 0.0), rel)
        if not rel < (1e-12 if key.startswith("float64") else 1e-4):
            bad[key] = rel
    print("max rel diff fused vs tape:", json.dumps(worst))
    assert not bad, sorted(bad.items())
    info = runs["1"][0]
    many = [k for k in info if k.endswith("/levels") and info[k] >= 20]
    assert len(many) >= 4, info
    assert info == runs["0"][0] | {"fused": True}, (info, runs["0"][0])


@pytest.mark.parametrize("backend", CUDA)
def test_fused_dot_product(backend, tmp_path):
    """<TL dx, dy> == <dx, AD dy> in the fused route: 1e-12 in binary64,
    1e-5 in binary32."""
    out = _run(backend, f'''
for dtn in ("float64", "float32"):
    dt = np.dtype(dtn)
    for i, over in enumerate({FUSED_CONFIGS!r}):
        g, tr, p = case(over, 11 + i, dt)
        dy = seeds(g, 200 + i, dt)
        def tl(dx):
            return [run_tl(g, tr, dict(zip(AC, dx)), False)[1][n] for n in ST]
        def ad(dys):
            sa, adj = run_ad(g, tr, dict(zip(ST, dys)))
            return [total(sa, adj, n) for n in AC]
        out[f"{{dtn}}/{{i}}"] = K.dot_product(
            tl, ad, [p[n] for n in AC], [dy[n] for n in ST], terms=dtn == "float32")
''', tmp_path, extra_env={"WOOF_WRFPLUS_FUSED_PHYSICS": "1"})
    assert len(out) == 2 * len(FUSED_CONFIGS)
    for key, rel in out.items():
        assert rel < (1e-12 if key.startswith("float64") else 1e-5), (key, rel)


@pytest.mark.parametrize("backend", CUDA)
def test_fused_base_only_words(backend, tmp_path):
    """The base-only build's tendencies are the joint build's, word for
    word, and the base-only call writes no perturbation."""
    out = _run(backend, f'''
for dtn in ("float64", "float32"):
    dt = np.dtype(dtn)
    udt = np.uint64 if dtn == "float64" else np.uint32
    for i, over in enumerate({FUSED_CONFIGS!r}):
        g, tr, p = case(over, 71 + i, dt)
        st, _ = run_tl(g, tr, p, True)
        base = run_nl(g, tr)
        s0, sd0 = start(g, tr, p)
        with base_only():
            TLF(s0, sd0, tr, p, g, nl=True)
        for n in ST:
            out[f"{{dtn}}/{{i}}/{{n}}"] = int((cp.asnumpy(st[n]).view(udt)
                                              != cp.asnumpy(base[n]).view(udt)).sum())
            out[f"{{dtn}}/{{i}}/pert/{{n}}"] = int(np.abs(cp.asnumpy(sd0[n])).max() != 0)
''', tmp_path, extra_env={"WOOF_WRFPLUS_FUSED_PHYSICS": "1"})
    assert out and all(v == 0 for v in out.values()), out


_SELECT = '''
from woof.grad.wrfplus import _fused, ducu as D
calls = []
_f = D._fused_record
def spy(*a, **k):
    calls.append(1)
    return _f(*a, **k)
D._fused_record = spy
g, tr, p = case({}, 5, np.float64)
run_tl(g, tr, p, True)
out["active"] = bool(_fused.active(cp))
out["calls"] = len(calls)
'''


@pytest.mark.parametrize("backend", CUDA)
@pytest.mark.parametrize("exact,env,want", [(False, None, True), (False, "0", False),
                                            (True, None, False), (True, "1", True),
                                            (True, "0", False)])
def test_route_selection(backend, tmp_path, exact, env, want):
    """Unset: fused outside exact mode, tape in it; 1 forces the fused
    route, 0 the tape route."""
    extra = dict(EXACT) if exact else {}
    if env is not None:
        extra["WOOF_WRFPLUS_FUSED_PHYSICS"] = env
    dropped = {k: os.environ.pop(k) for k in ("WOOF_WRFPLUS_FUSED_PHYSICS",) if k in os.environ}
    try:
        out = _run(backend, _SELECT, tmp_path, extra_env=extra, default_build=not exact)
    finally:
        os.environ.update(dropped)
    assert out == {"active": want, "calls": int(want)}, out


# ------------------------------------------------- the composites (physics.py)

_PHYS = r'''
import json, numpy as np, cupy as cp
from woof.grad.wrfplus import physics as PH, mkessler as MK, sfcdrag as SD, ducu as CU
from woof.grad.wrfplus import _tapegraph as TG
nz, ny, nx = 24, 9, 11
rng = np.random.default_rng(1)
k = np.arange(nz)[:, None, None] + 0.5
kw = np.arange(nz + 1)[:, None, None]
def f(a): return cp.asarray(np.broadcast_to(a, a.shape).astype(np.float64))
def noise(shape, s): return rng.standard_normal(shape) * s
m = (nz, ny, nx)
x = {"u0": f(10 + noise((nz, ny, nx + 1), 2)), "v0": f(5 + noise((nz, ny + 1, nx), 2)),
     "thp0": f(k * 0.4 + noise(m, 0.5)), "php0": f(noise((nz + 1, ny, nx), 5)),
     "qv0": f(np.abs(0.018 * np.exp(-k / 6) * (1 + noise(m, 0.1)))),
     "qc0": f(np.maximum(noise(m, 2e-4), 0)), "qr0": f(np.maximum(noise(m, 2e-4), 0)),
     "mup0": f(noise((ny, nx), 50)), "p_pert": f(noise(m, 50)),
     "alt": f(1.0 / (1.2 * np.exp(-k / 18)) * np.ones(m)),
     "pb": f(100000.0 * np.exp(-k / 14.0) * np.ones(m)),
     "phb": f(9.81 * 500.0 * kw * np.ones((nz + 1, ny, nx))),
     "mub2d": f(95000 + noise((ny, nx), 100)), "dnw": f(-np.ones(nz) / nz),
     "xland": f(np.where(rng.random((ny, nx)) < 0.5, 1.0, 2.0)), "ht": f(np.zeros((ny, nx)))}
for n in PH.START_HELD:
    x[n] = cp.zeros({"smag_ru": (nz, ny, nx + 1), "smag_rv": (nz, ny + 1, nx)}.get(n, m))
s = PH.PhysicsSpec(nz, ny, nx, dt=360.0, p_top=5000.0, mp=MK.MKGeometry(nz, ny, nx, 360.0, spec_zone=1),
                   sd=SD.SDGeometry(nz, ny, nx), cu=CU.CUGeometry(nz, ny, nx), zero_out=2)
seen = {}
_run0 = TG.run
def counted(name, key, io, written, body):
    how = _run0(name, key, io, written, body)
    seen.setdefault(name, []).append(how)
    return how
TG.run = counted
res = {}
for rep in range(4):
    r = np.random.default_rng(10 + rep)
    dx = {n: cp.asarray(r.standard_normal(a.shape)) * float(cp.abs(a).max() + 1e-12) * 1e-3
          for n, a in x.items()}
    xs = {n: a.copy() for n, a in x.items()}
    for n in PH.START_HELD:
        dx[n][...] = 0
    PH.start_tl(xs, dx, s, True)
    ax = {n: cp.zeros_like(a) for n, a in x.items()}
    for n in PH.START_HELD:
        ax[n] = cp.asarray(r.standard_normal(x[n].shape))
    PH.start_ad(ax, x, s)
    for n in PH.START_HELD:
        res[f"{rep}/nl/{n}"] = cp.asnumpy(xs[n])
        res[f"{rep}/tl/{n}"] = cp.asnumpy(dx[n])
    for n in PH.start_active(s):
        res[f"{rep}/ad/{n}"] = cp.asnumpy(ax[n])
np.savez(OUT, **res)
fired = np.abs(cp.asnumpy(xs["smag_rth"]))[:, 1:-1, 1:-1]
print("RESULT " + json.dumps({"seen": seen, "fired": int((fired != 0).any(axis=0).sum())}))
'''


def _phys(tmp_path, tag, **env):
    out = tmp_path / f"{tag}.npz"
    e = {k: v for k, v in os.environ.items()
         if not k.startswith(("GPUWM_WRF_EXACT", "WOOF_WRF_EXACT", "WOOF_WRFPLUS_"))}
    e.update(WOOF_BACKEND="cuda", PYTHONPATH=str(ROOT), **env)
    done = subprocess.run([sys.executable, "-c", f"OUT = {str(out)!r}\n" + _PHYS],
                          capture_output=True, text=True, env=e, timeout=1800)
    assert done.returncode == 0, done.stderr[-4000:]
    line = [ln for ln in done.stdout.splitlines() if ln.startswith("RESULT ")][-1]
    return json.loads(line[len("RESULT "):]), dict(np.load(out))


@pytest.mark.parametrize("backend", CUDA)
def test_composites_fused_vs_tape_and_graphs(backend, tmp_path):
    """physics.start_tl/start_ad with the fused DUCU: within 1e-12 of the
    tape route (each output's largest magnitude), the tape graphs capture
    and replay (no refusal), and the replays keep the eager words."""
    fg_info, fg = _phys(tmp_path, "fused_graph", WOOF_WRFPLUS_FUSED_PHYSICS="1",
                        WOOF_WRFPLUS_TAPE_GRAPH="1")
    _, fe = _phys(tmp_path, "fused_eager", WOOF_WRFPLUS_FUSED_PHYSICS="1",
                  WOOF_WRFPLUS_TAPE_GRAPH="0")
    _, tp = _phys(tmp_path, "tape", WOOF_WRFPLUS_FUSED_PHYSICS="0", WOOF_WRFPLUS_TAPE_GRAPH="0")
    assert fg_info["fired"] > 0, fg_info
    for name in ("start_tl", "start_ad"):
        hows = fg_info["seen"][name]
        assert "refused" not in hows and "captured" in hows and "replayed" in hows, (name, hows)
    for key in fg:
        assert np.array_equal(fg[key], fe[key]), key
    bad = {k: _rel(fe[k], tp[k]) for k in fe if not _rel(fe[k], tp[k]) < 1e-12}
    assert not bad, bad
