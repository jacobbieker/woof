"""The step's TL/AD about a full-physics forecast's configuration (4D-Var
4D.6.A1; woof.grad.wrfplus.model with physics.py and sixth.py): an ice
microphysics scheme (mp_physics 8: qv, qc, qr, qi, qs, qg), a PBL scheme,
diff_opt 2 / km_opt 4 with the moist rows, diff_6th_opt 2 with
diff_6th_slopeopt, zadvect_implicit and terrain on a specified domain,
swapped as WRFDA 4.8.1's TL and AD models swap them (mp_physics_ad,
bl_pbl 98, no IEVA in WRFPLUS), and diff_6th_opt 1 with the warm scheme.

Breakage this prevents:
- an adjoint that drops the ice species (the zero-outs' loops over
  n_moist, phy_prep's qtot, the moist mixing and sixth-order rows, the
  load the buoyancy and the column mass read);
- a sixth-order row (the dry rows at rk_step 1 into the held tendencies,
  the scalar rows at rk_scalar_tend) whose AD is not its TL's transpose;
- a TL that is not the derivative of the step;
- a base-only build that drifts from the joint TL build's words.

The sixth-order rows themselves are checked against WRF's and WRFPLUS's
Fortran in test_grad_wrfplus_sixth.py.
"""
import pytest

from test_grad_wrfplus_spec_step import BACKENDS, NO_MLX, _run

FULL = dict(mp_physics=8, bl_pbl_physics=5, sf_sfclay_physics=5, cu_physics=0,
            diff_opt=2, km_opt=4, diff_6th_opt=2, diff_6th_slopeopt=1,
            diff_6th_factor=0.12, zadvect_implicit=1, w_crit_cfl=2.0, mp_zero_out=2,
            hybrid_opt=2, damp_opt=3, zdamp=5000.0, dampcoef=0.2, w_damping=1)
# (steps, overrides): the full case over one step and a chain of two, the
# warm scheme with diff_6th_opt 1 and diff_opt 1, the sixth-order rows
# without any physics, and the ice scheme with DUCU and no mixing (the
# held rows the start alone fills)
CASES = [(1, FULL), (2, FULL),
         (1, dict(mp_physics=3, bl_pbl_physics=1, cu_physics=1, mp_zero_out=0, diff_opt=1,
                  km_opt=4, diff_6th_opt=1, diff_6th_factor=0.12)),
         (2, dict(diff_6th_opt=2, diff_6th_slopeopt=1, diff_6th_factor=0.12, diff_opt=1,
                  km_opt=4)),
         (1, dict(mp_physics=8, bl_pbl_physics=1, cu_physics=1, mp_zero_out=2, diff_opt=0,
                  km_opt=1, diff_6th_opt=2, diff_6th_factor=0.12))]

_LOOP = f'''
import types
ICE = ("qi", "qs", "qg")
def cases():
    for i, (nstep, over) in enumerate({CASES!r}):
        phys = "wrfplus" if over.get("mp_physics") else None
        cfg, state = build(0, 0, 0.0, moist=1, nz=10, **over)
        rng = np.random.default_rng(11)
        k = np.arange(state.qv.shape[0], dtype=np.float64)[:, None, None]
        nzq = state.qv.shape[0]
        for n in ICE:   # ice aloft, so each species' rows carry signal
            q = getattr(state, n, None)
            if q is not None:
                q[...] = cp.asarray(np.maximum(3e-4 * np.exp(-((k - 0.7 * nzq) / (nzq / 5)) ** 2)
                                    * (1.0 + 0.3 * rng.standard_normal(q.shape)), 0.0),
                                    dtype=q.dtype)
        # every field off its neighbours' values: diff_6th_opt 2's flux
        # limiter (flux * (f(i) - f(i-1)) <= 0, WRF's and WRFPLUS's IF)
        # jumps where neighbours are equal, as on a uniform flow or a
        # species' zero region, which no finite difference resolves
        for n in ("u", "v", "thp", "qv", "qc", "qr") + ICE:
            q = getattr(state, n, None)
            if q is not None:
                a = cp.asnumpy(q).astype(np.float64)
                a += rng.standard_normal(a.shape) * (1e-3 * np.abs(a).max() + 1e-7)
                if n.startswith("q"):
                    a = np.abs(a)
                q[...] = cp.asarray(a, dtype=q.dtype)
        if phys and state.physics is None:   # land west, water east
            jj, ii = np.meshgrid(np.arange(cfg.ny), np.arange(cfg.nx), indexing="ij")
            state.physics = types.SimpleNamespace(
                fields={{"xland": cp.asarray(np.where(ii < cfg.nx // 2, 1.0, 2.0))}})
        if phys:
            state.h_diabatic[...] = cp.asarray(np.random.default_rng(3).standard_normal(
                state.h_diabatic.shape) * 1e-3, dtype=state.h_diabatic.dtype)
        geoms = M.step_geometries(state, cfg, nstep, physics=phys)
        IN, PAR = M.step_inputs(geoms[0]), M.step_parameters(geoms[0])
        yield (f"case{{i}}", cfg, state, phys, geoms, IN, PAR,
               [n in M.PROGNOSTICS or n in M.WRFPLUS_SPECIES for n in IN])
'''


def test_cases_cover_the_full_physics_options():
    """The full case carries an ice scheme, a PBL scheme, diff_opt 2,
    diff_6th_opt 2 with the slope damping and zadvect_implicit; the others
    diff_6th_opt 1 and the rows without physics; one case chains."""
    full = CASES[0][1]
    assert full["mp_physics"] == 8 and full["bl_pbl_physics"] and full["diff_opt"] == 2
    assert full["diff_6th_opt"] == 2 and full["diff_6th_slopeopt"] and full["zadvect_implicit"]
    assert {o.get("diff_6th_opt") for _, o in CASES} == {1, 2}
    assert any(not o.get("mp_physics") for _, o in CASES)
    assert max(n for n, _ in CASES) >= 2


@pytest.mark.parametrize("backend", NO_MLX)
def test_fullphys_step_dot_product(backend, tmp_path):
    """<(T - I) dx, dy> == <dx, (T - I)^T dy> over the step's inputs (every
    species among them) and the boundary tables, 1e-12 in binary64; the
    ice species are inputs of the full case."""
    out = _run(backend, _LOOP + '''
for key, cfg, state, phys, geoms, IN, PAR, PROG in cases():
    if key == "case0":
        assert {"qi", "qs", "qg"} <= set(IN), IN
    x0 = M.run_state(state, cfg, np.float64, physics=phys)
    ALL = IN + PAR
    p, q = pert(x0, ALL, 10), pert(x0, IN, 20)
    def tl(dx):
        d = run_tl(x0, ALL, dx, geoms)[1]
        return [d[n] - a if k else d[n] for n, a, k in zip(IN, dx, PROG)]
    def ad(dy):
        a = run_ad(x0, ALL, IN, dy, geoms)
        return ([a[n] - b if k else a[n] for n, b, k in zip(IN, dy, PROG)]
                + [a[n] for n in PAR])
    out[key] = K.dot_product(tl, ad, p, q)
''', tmp_path)
    assert len(out) == len(CASES)
    for key, rel in out.items():
        assert rel < 1e-12, (key, rel)


@pytest.mark.parametrize("backend", NO_MLX)
def test_fullphys_step_tl_matches_finite_differences(backend, tmp_path):
    """||NL(x + a dx) - NL(x)|| / ||a TL dx|| -> 1 in binary64."""
    out = _run(backend, _LOOP + '''
for key, cfg, state, phys, geoms, IN, PAR, PROG in cases():
    ALL = IN + PAR
    x0 = M.run_state(state, cfg, np.float64, physics=phys)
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


@pytest.mark.parametrize("backend", NO_MLX)
def test_fullphys_rows_move_words_and_base_only_is_the_joint_base(backend, tmp_path):
    """The sixth-order rows move u, v, w, theta and each species against
    the same step without them (diff_6th_opt 0); step_base advances the
    base to the joint TL build's words with the same snapshots."""
    out = _run(backend, _LOOP + '''
for key, cfg, state, phys, geoms, IN, PAR, PROG in cases():
    x0 = M.run_state(state, cfg, np.float64, physics=phys)
    x, y = copy(x0), copy(x0)
    off = M.step_geometries(state, dataclasses.replace(cfg, diff_6th_opt=0), len(geoms),
                            physics=phys)
    for g, h in zip(geoms, off):
        M.step_tl(x, zeros(x), g)
        M.step_tl(y, zeros(y), h)
    names = ("u", "v", "w", "thp", "qv", "qc") + (("qi", "qs", "qg") if key in ("case0", "case1", "case4") else ())
    out[f"moves/{key}"] = {n: float(cp.abs(x[n] - y[n]).max()) for n in names}
    ta, tb = [[] for _ in geoms], [[] for _ in geoms]
    xa, d = copy(x0), zeros(x0)
    for n in IN:
        d[n][...] = cp.asarray(np.random.default_rng(40).standard_normal(
            x0[n].shape)) * float(cp.abs(x0[n]).max() * 1e-3 + 1e-12)
    for g, tape in zip(geoms, ta):
        M.step_tl(xa, d, g, tape)
    xb, scr = copy(x0), None
    for g, tape in zip(geoms, tb):
        scr = M.step_base(xb, g, tape, scr)
    words = lambda a: cp.asnumpy(a).view(np.uint64)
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
