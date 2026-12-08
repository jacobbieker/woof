"""The step's TL/AD with WRFPLUS's simplified physics (4D-Var L0;
woof.grad.wrfplus.model with physics.py): a specified moist forecast's
mp_physics, bl_pbl_physics and cu_physics swapped as WRFDA's TL and AD
models swap them (the modified Kessler after the RK loop with
mp_zero_out 2, the surface drag and DUCU at rk_step 1 into the held rows,
the microphysics heating on every stage), one, two and none of the
start schemes, single steps and a chain.

Breakage this prevents:
- an adjoint that drops a scheme's share (the held rows' adds, the
  microphysics' species and theta, the heating's mass and h_diabatic, the
  second diagnosis after the microphysics);
- a TL that is not the derivative of the physics step;
- a base-only build that drifts from the joint TL build's words;
- a physics option the binding does not cover that is not refused.

The schemes themselves are checked against WRFPLUS's Fortran in
test_grad_wrfplus_{mkessler,sfcdrag,ducu}.py.
"""
import pytest

from test_grad_wrfplus_spec_step import BACKENDS, NO_MLX, _run

PHYS = dict(mp_physics=3, bl_pbl_physics=1, cu_physics=1, mp_zero_out=2,
            diff_opt=1, km_opt=4)
# (steps, overrides): every scheme over one step and a chain of two, the
# start without DUCU, the microphysics alone
CASES = [(1, {}), (2, {}), (1, dict(cu_physics=0)), (1, dict(bl_pbl_physics=0, cu_physics=0))]

_LOOP = f'''
import types
def cases():
    for i, (nstep, sel) in enumerate({CASES!r}):
        cfg, state = build(0, 0, 0.0, moist=1, **dict({PHYS!r}, **sel))
        if state.physics is None:   # land west, water east: both drag branches
            jj, ii = np.meshgrid(np.arange(cfg.ny), np.arange(cfg.nx), indexing="ij")
            state.physics = types.SimpleNamespace(
                fields={{"xland": cp.asarray(np.where(ii < cfg.nx // 2, 1.0, 2.0))}})
        # a previous step's heating, so the stages' add carries signal
        state.h_diabatic[...] = cp.asarray(np.random.default_rng(3).standard_normal(
            state.h_diabatic.shape) * 1e-3, dtype=state.h_diabatic.dtype)
        geoms = M.step_geometries(state, cfg, nstep, physics="wrfplus")
        IN, PAR = M.step_inputs(geoms[0]), M.step_parameters(geoms[0])
        yield (f"case{{i}}", cfg, state, geoms, IN, PAR,
               [n in M.PROGNOSTICS for n in IN])
'''


def test_physics_cases_cover_each_scheme():
    """The cases switch each start scheme off once, keep the
    microphysics on throughout, and chain at least two steps."""
    assert {s.get("cu_physics", 1) for _, s in CASES} == {0, 1}
    assert {s.get("bl_pbl_physics", 1) for _, s in CASES} == {0, 1}
    assert max(n for n, _ in CASES) >= 2


@pytest.mark.parametrize("backend", BACKENDS)
def test_physics_step_dot_product(backend, tmp_path):
    """<(T - I) dx, dy> == <dx, (T - I)^T dy> over the step's inputs
    (h_diabatic among them) and the boundary tables: 1e-12 in binary64,
    1e-5 (terms-scaled) in binary32."""
    dtypes = ["float32"] if backend == "mlx" else ["float64", "float32"]
    out = _run(backend, _LOOP + f"DTYPES = {dtypes!r}\n" + '''
for dtn in DTYPES:
    for key, cfg, state, geoms, IN, PAR, PROG in cases():
        assert "h_diabatic" in IN
        x0 = M.run_state(state, cfg, np.dtype(dtn), physics="wrfplus")
        ALL = IN + PAR
        p, q = pert(x0, ALL, 10), pert(x0, IN, 20)
        def tl(dx):
            d = run_tl(x0, ALL, dx, geoms)[1]
            return [d[n] - a if k else d[n] for n, a, k in zip(IN, dx, PROG)]
        def ad(dy):
            a = run_ad(x0, ALL, IN, dy, geoms)
            return ([a[n] - b if k else a[n] for n, b, k in zip(IN, dy, PROG)]
                    + [a[n] for n in PAR])
        out[f"{dtn}/{key}"] = K.dot_product(tl, ad, p, q, terms=dtn == "float32")
''', tmp_path)
    assert len(out) == len(CASES) * len(dtypes)
    for key, rel in out.items():
        limit = 1e-12 if key.startswith("float64") else 1e-5
        assert rel < limit, (key, rel)


@pytest.mark.parametrize("backend", NO_MLX)
def test_physics_step_tl_matches_finite_differences(backend, tmp_path):
    """||NL(x + a dx) - NL(x)|| / ||a TL dx|| -> 1 in binary64, the base
    the step's own (the schemes' branches held by small steps)."""
    out = _run(backend, _LOOP + '''
for key, cfg, state, geoms, IN, PAR, PROG in cases():
    ALL = IN + PAR
    x0 = M.run_state(state, cfg, np.float64, physics="wrfplus")
    p = pert(x0, ALL, 30)
    def model(xs):
        t = copy(x0)
        for n, a in zip(ALL, xs):
            t[n][...] = a
        x = run_tl(t, ALL, [cp.zeros_like(t[n]) for n in ALL], geoms)[0]
        return [x[n] for n in IN]
    def tl(dx):
        d = run_tl(x0, ALL, dx, geoms)[1]
        return [d[n] for n in IN]
    out[key] = K.tl_convergence(model, tl, [x0[n] for n in ALL], p, [1e-1, 1e-3, 1e-5])
''', tmp_path)
    assert len(out) == len(CASES)
    for key, rows in out.items():
        misfits = [abs(r - 1.0) for _, r in rows]
        assert min(misfits) < 1e-6, (key, rows)
        assert misfits[0] < 1e-2, (key, rows)


@pytest.mark.parametrize("backend", BACKENDS)
def test_physics_moves_words_and_base_only_is_the_joint_base(backend, tmp_path):
    """Each case's physics moves the winds, theta, every species and
    h_diabatic against the same step without it; DUCU and the drag each
    move theta or the winds against the case without them; and step_base
    advances the physics step's base to the joint TL build's words with
    the same snapshots."""
    dtn = "float32" if backend == "mlx" else "float64"
    out = _run(backend, _LOOP + f"dtn = {dtn!r}\n" + '''
for key, cfg, state, geoms, IN, PAR, PROG in cases():
    x0 = M.run_state(state, cfg, np.dtype(dtn), physics="wrfplus")
    x, y = copy(x0), copy(x0)
    for g in geoms:
        M.step_tl(x, zeros(x), g)
        M.step_tl(y, zeros(y), dataclasses.replace(g, phys=None))
    out[f"moves/{key}"] = {n: float(cp.abs(x[n] - y[n]).max())
                           for n in ("u", "v", "thp", "qv", "qc", "qr", "h_diabatic")}
    out[f"thp/{key}"] = cp.asnumpy(x["thp"]).ravel().tolist()[:2000]
    out[f"u/{key}"] = cp.asnumpy(x["u"]).ravel().tolist()[:2000]
    ta, tb = [[] for _ in geoms], [[] for _ in geoms]
    xa, d = copy(x0), zeros(x0)
    for n in IN:
        d[n][...] = cp.asarray(np.random.default_rng(40).standard_normal(
            x0[n].shape)).astype(x0[n].dtype) * float(cp.abs(x0[n]).max() * 1e-3 + 1e-12)
    for g, tape in zip(geoms, ta):
        M.step_tl(xa, d, g, tape)
    xb, scr = copy(x0), None
    for g, tape in zip(geoms, tb):
        scr = M.step_base(xb, g, tape, scr)
    words = lambda a: cp.asnumpy(a).view(np.uint64 if dtn == "float64" else np.uint32)
    bad = sum(int((words(xa[n]) != words(xb[n])).sum()) for n in xa)
    for sa, sb in zip(ta, tb):
        assert len(sa) == len(sb)
        for da, db in zip(sa, sb):
            assert sorted(da) == sorted(db)
            bad += sum(int((words(da[n]) != words(db[n])).sum()) for n in da)
    out[f"base/{key}"] = bad
''', tmp_path)
    for i in range(len(CASES)):
        moved = out[f"moves/case{i}"]
        assert all(v > 0 for v in moved.values()), (i, moved)
        assert out[f"base/case{i}"] == 0, i
    # case 0 against 2 (DUCU off): theta; case 2 against 3 (drag off): u
    assert out["thp/case0"] != out["thp/case2"]
    assert out["u/case2"] != out["u/case3"]


@pytest.mark.parametrize("backend", BACKENDS)
def test_physics_window_dot_product(backend, tmp_path):
    """Window(physics="wrfplus") over two steps: its TL and AD are each
    other's transposes from the window's base."""
    dtn = "float32" if backend == "mlx" else "float64"
    out = _run(backend, _LOOP + f"dtn = {dtn!r}\n" + '''
for key, cfg, state, geoms, IN, PAR, PROG in cases():
    if len(geoms) < 2:
        continue
    w = W.Window(state, cfg, len(geoms), dtype=np.dtype(dtn), physics="wrfplus")
    w.forward()
    x0 = w._start
    p, q = pert(x0, w.inputs, 10), pert(x0, w.inputs, 20)
    def tl(dx):
        r = w.tl(dict(zip(w.inputs, dx)))[w.nsteps]
        return [r[n] for n in w.inputs]
    def ad(dy):
        r = w.ad(dict(zip(w.inputs, dy)))
        return [r[n] for n in w.inputs]
    out[key] = K.dot_product(tl, ad, p, q, terms=dtn == "float32")
''', tmp_path)
    assert out
    for key, rel in out.items():
        assert rel < (1e-5 if backend == "mlx" else 1e-12), (key, rel)


@pytest.mark.parametrize("backend", NO_MLX[:1])
def test_physics_refuses_what_it_does_not_cover(backend, tmp_path):
    """mp_physics 98, mp_zero_out 3, mp_zero_out_all, no_mp_heating, the
    drag with gwd_opt and a periodic domain are refused by name, physics
    without mixing (diff_opt 0) is accepted (4D.6.A1); physics=None still refuses any physics,
    and an unknown physics value is a ValueError."""
    out = _run(backend, f'''
import types
base = {PHYS!r}
bad = {{"mp98": dict(mp_physics=98), "zero3": dict(mp_zero_out=3),
       "zero_all": dict(mp_zero_out_all=1), "noheat": dict(no_mp_heating=1),
       "gwd": dict(gwd_opt=1), "nomix": dict(diff_opt=0, km_opt=0), "ok": {{}},
       "none": {{}}, "name": {{}}}}
for key, over in bad.items():
    try:
        cfg, state = build(0, 0, 0.0, moist=1, attach=True, **dict(base, **over))
        state.physics = types.SimpleNamespace(
            fields={{"xland": cp.ones((cfg.ny, cfg.nx))}})
        phys = None if key == "none" else ("other" if key == "name" else "wrfplus")
        M.step_geometry(state, cfg, physics=phys)
        out[key] = "accepted"
    except (NotImplementedError, ValueError, TypeError) as e:
        out[key] = f"{{type(e).__name__}}: {{e}}"
''', tmp_path)
    assert out["ok"] == "accepted" and out["nomix"] == "accepted", out
    for key, word in (("mp98", "mp_physics 98"), ("zero3", "mp_zero_out outside"),
                      ("zero_all", "mp_zero_out_all"), ("noheat", "no_mp_heating"),
                      ("gwd", "gwd_opt")):
        assert out[key].startswith("NotImplementedError") and word in out[key], (key, out[key])
    assert out["none"].startswith("NotImplementedError"), out["none"]
    assert out["name"].startswith("ValueError"), out["name"]
