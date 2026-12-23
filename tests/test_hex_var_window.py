"""woof.hex.var.window: the 4D-Var window over hex's dry dynamical core.

The changes of variables run everywhere (NumPy): finite differences of the nonlinear maps and dot products.
The model itself needs CUDA, the geometry bridge and MPAS files: ``WOOF_MPASJEDI_H7_DATA`` (see
``tests/test_hex_var_h7.py``) names the x1.2562 oracle directory.  MPAS-JEDI has no tangent-linear MPAS, so
the window's gates are dot products, differences of its own forward and agreement with the forecast's loader.
"""
from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex.var import varchange as vc
from woof.hex.var import window as W
from woof.hex.var.fgat import Slots
from woof.hex.var.fourd import FourDRefusal
from woof.hex.var.geometry import HexVarGeometry
from woof.hex.var.geovals import Q2
from woof.hex.var.threedvar import add_increment_state, analysis_fields, state_from_background

DATA = os.environ.get("WOOF_MPASJEDI_H7_DATA")
SIZE = {vc.T: 1.0, vc.SH: 1e-4, vc.UZ: 2.0, vc.UM: 2.0, vc.PS: 150.0}
DOT = 1e-12


def _dot(a, b):
    return sum(float(np.sum(np.asarray(a[k]) * np.asarray(b[k]))) for k in a)


def _rel(lhs, rhs):
    return abs(lhs - rhs) / max(abs(lhs), abs(rhs))


def _dx(geom, seed, scale=1.0):
    rng = np.random.default_rng(seed)
    return {v: scale * s * rng.standard_normal(geom.n_cells if v in vc.SURFACE else (geom.n_cells, geom.n_levels))
            for v, s in SIZE.items()}


@pytest.fixture(scope="module")
def column():
    """A small mesh with terrain coefficients, and MPAS fields on it."""

    from woof.hex.graded_mesh import graded_sphere_mesh

    mesh = graded_sphere_mesh(level=2, dtype=np.float64)
    rng = np.random.default_rng(0)
    n, nlev = mesh.arrays["latCell"].size, 9
    zgrid = np.linspace(0.0, 24000.0, nlev + 1)[None, :] + np.linspace(300.0, 0.0, nlev + 1)[None, :] * rng.random((n, 1))
    geom = HexVarGeometry.from_mesh(mesh, zgrid=zgrid)
    zz = 1.0 + 0.02 * rng.standard_normal((nlev, n))
    max_edges = geom["edgesOnCell"].shape[1]
    vertical = SimpleNamespace(zz=zz, fzm=np.full(nlev, 0.45), fzp=np.full(nlev, 0.55))
    terrain = SimpleNamespace(zb_cell=5.0 * rng.standard_normal((nlev + 1, n, max_edges)),
                              zb3_cell=rng.standard_normal((nlev + 1, n, max_edges)))
    from woof.hex.acoustic import edge_signs_on_cells

    maps = W.PrognosticMaps(geom, vertical, terrain, edge_signs_on_cells(mesh))
    p = 101325.0 * np.exp(-geom.zmid / 7600.0)
    t = np.maximum(290.0 - 0.0065 * geom.zmid, 216.0) + rng.standard_normal(p.shape)
    qv = 0.01 * np.exp(-geom.zmid / 2500.0) + 1e-5
    fields = {"theta": t * (vc.P0 / p) ** vc.KAPPA, "qv": qv, "rho": p / (vc.RGAS * t * (1.0 + W.RVORD * qv)),
              "u": 10.0 * rng.standard_normal((geom.n_edges, nlev)), "w": 0.05 * rng.standard_normal((n, nlev + 1)),
              "qc": 1e-5 * rng.random(p.shape)}
    return geom, maps, fields


def test_the_prognostics_give_the_fields_back(column):
    geom, maps, f = column
    g = maps.prognostics(f)
    back = maps.fields(g)
    for k in ("rho", "theta", "qv", "u"):
        np.testing.assert_allclose(back[k], f[k], rtol=1e-12, atol=1e-13, err_msg=k)
    s = maps.state(g, {"eastward_wind_at_10m": np.ones(geom.n_cells)})
    # the equation of state closes, and the ground pressure is above the lowest level's
    np.testing.assert_allclose(s[vc.P], vc.RGAS * s[vc.RHO] * s[vc.T] * (1.0 + W.RVORD * s[vc.QV]), rtol=1e-12)
    assert np.all(s[vc.PS] > s[vc.P][:, 0]) and s["eastward_wind_at_10m"].all()
    assert np.array_equal(g["scalars"][1], f["qc"].T) and not g["rho_w"][[0, -1]].any()


def test_the_slot_transfer_is_the_derivative_of_the_state(column):
    geom, maps, f = column
    g = maps.prognostics(f)
    rng = np.random.default_rng(1)
    dg = {k: 1e-3 * np.abs(v).max() * rng.standard_normal(v.shape) for k, v in g.items()}
    lin = W.SlotTransfer(maps, g)
    tl = lin.tl(dg)
    h = 1e-3
    up, down = (maps.state({k: g[k] + s * h * dg[k] for k in g}, {}) for s in (1, -1))
    for v in W.SLOT_VARIABLES:
        fd = (up[v] - down[v]) / (2 * h)
        assert np.linalg.norm(tl[v] - fd) < 1e-7 * np.linalg.norm(fd), v
    y = {v: rng.standard_normal(a.shape) / np.abs(a).max() for v, a in tl.items()}
    assert _rel(_dot(tl, y), _dot(dg, lin.ad(y))) < DOT


@pytest.mark.parametrize("cut", (False, True))
def test_the_start_transfer_is_the_derivative_of_add_incr(column, monkeypatch, cut):
    """``cut``: with add_incr's humidity limits acting, the stratospheric cut (moved into this short column) and
    the clip of a negative background humidity."""

    geom, maps, f = column
    if cut:
        monkeypatch.setattr(vc, "SH_CUT_LEVEL", 4)
        monkeypatch.setattr(vc, "SH_CUT_PRESSURE", 30000.0)
        f = {**f, "qv": f["qv"].copy()}
        f["qv"][::7, 2] = -1e-6
    state = maps.state(maps.prognostics(f), {})
    state["mpas:u"] = f["u"]
    if cut:
        state[vc.QV] = f["qv"]
        state[vc.SH] = vc.w_to_q(f["qv"])
    start = W.StartTransfer(maps, state, f)
    assert bool(start.cut.any()) == bool(start.clip.any()) == cut
    dx = _dx(geom, 2)
    if cut:
        dx[vc.SH] = 0.1 * np.clip(dx[vc.SH], -1e-6, 1e-6)
    tl = start.tl(dx)

    def prognostics(h):
        s = add_increment_state(geom, state, {k: h * v for k, v in dx.items()})
        return maps.prognostics({**f, **analysis_fields(s)})

    h = 1e-3
    up, down = prognostics(h), prognostics(-h)
    for k in W.PROGNOSTIC:
        fd = (up[k] - down[k]) / (2 * h)
        assert np.linalg.norm(tl[k] - fd) < 1e-6 * np.linalg.norm(fd), k
    rng = np.random.default_rng(3)
    y = {k: rng.standard_normal(a.shape) / max(np.abs(a).max(), 1e-30) for k, a in tl.items()}
    y["scalars"][1:] = 0.0
    assert _rel(_dot(tl, y), _dot(dx, start.ad(y))) < DOT


@pytest.mark.parametrize(("name", "opt", "runs"), [("cuda", "", True), ("mlx", "", False), ("mlx", "0", False),
                                                   ("mlx", "1", True), ("host", "1", False)])
def test_the_backends_the_model_runs_on(monkeypatch, name, opt, runs):
    from woof import backend

    monkeypatch.setattr(backend, "active", lambda: name)
    monkeypatch.setenv("WOOF_VAR4D_METAL", opt)
    if runs:
        W.refuse_backend()
    else:
        with pytest.raises(FourDRefusal, match="CUDA only"):
            W.refuse_backend()


def test_refusals_before_any_card():
    geom = SimpleNamespace(is_regional=True, zgrid=np.zeros((1, 4)), n_levels=3)
    slots = Slots(0, 10800, 3600)
    with pytest.raises(FourDRefusal, match="global"):
        W.HexWindowModel(geom, "x", "x", slots, dt=600.0)
    geom.is_regional = False
    for dt in (700.0, 7200.0, 0.0):
        with pytest.raises(FourDRefusal, match="whole number"):
            W.HexWindowModel(geom, "x", "x", slots, dt=dt)


# ---------------------------------------------------------------------------------------------
# the model on x1.2562 (CUDA, or Metal with WOOF_VAR4D_METAL=1)
# ---------------------------------------------------------------------------------------------
def _cuda() -> bool:
    from woof import backend

    if backend.active() == "mlx":
        return os.environ.get("WOOF_VAR4D_METAL") == "1"
    if backend.active() != "cuda":
        return False
    try:
        import cupy

        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


FIELDS = ("theta", "rho", "qv", "u", "w", "qc", "qr", "qi", "qs", "qg", "pressure_p", "pressure_base", "surface_pressure",
          "uReconstructZonal", "uReconstructMeridional", "u10", "v10")


@pytest.fixture(scope="module")
def window():
    if not DATA:
        pytest.skip("WOOF_MPASJEDI_H7_DATA names no oracle directory")
    if not _cuda():
        pytest.skip("the window model runs on CUDA (on Metal with WOOF_VAR4D_METAL=1)")
    from netCDF4 import Dataset

    root = Path(DATA)
    grid, bg = root / "x1.2562.invariant.nc", root / "mpasout.2018-04-14_21.00.00.nc"
    geom = HexVarGeometry.from_mpas_file(grid)
    with Dataset(bg) as ds:
        fields = {k: np.asarray(ds[k][0], dtype=np.float64) for k in FIELDS if k in ds.variables}
    model = W.HexWindowModel(geom, grid, bg, Slots(0, 7200, 3600), dt=1200.0)
    state = state_from_background(fields)
    return geom, model, fields, state, model.run(fields, state)


def test_the_start_is_the_forecasts(window):
    """The binary64 change of variables gives the state the forecast's own loader makes from the file."""

    _geom, model, fields, _state, run = window
    g = model.maps.prognostics(fields)
    for k in W.PROGNOSTIC:
        np.testing.assert_allclose(g[k], model.loaded[k], rtol=2e-6, atol=2e-6 * np.abs(model.loaded[k]).max(), err_msg=k)
    # and it moves: a slot later is another state
    assert np.abs(run.states[1][vc.T] - run.states[0][vc.T]).max() > 0.01
    # the surface fields the observation operators may read are held in every slot
    held = {**_state, Q2: np.full(_geom.n_cells, 0.004)}
    assert all(np.array_equal(s[Q2], held[Q2]) for s in W.WindowTrajectory(model, fields, held, run.steps).states)


def test_the_reference_winds_are_the_files(tmp_path):
    from netCDF4 import Dataset

    with Dataset(tmp_path / "a.nc", "w") as ds:
        ds.createDimension("nVertLevels", 3)
    with Dataset(tmp_path / "b.nc", "w") as ds:
        ds.createDimension("nVertLevels", 3)
        for k, name in enumerate(("u_init", "v_init")):
            ds.createVariable(name, "f4", ("nVertLevels",))[:] = [k + 1.0, k + 2.0, k + 3.0]
    assert not W._reference_winds([tmp_path / "a.nc"], 3).u_init.any()
    got = W._reference_winds([tmp_path / "a.nc", tmp_path / "b.nc"], 3)
    assert list(got.u_init) == [1.0, 2.0, 3.0] and list(got.v_init) == [2.0, 3.0, 4.0]


def test_the_window_is_adjoint(window):
    geom, _model, _f, _s, run = window
    rng = np.random.default_rng(5)
    dx = _dx(geom, 4)
    g0 = run.start.tl(dx)
    gs = run.tl(g0, run.nslots)
    out = [t.tl(g) for t, g in zip(run.at_slots, gs)]
    y = [{v: rng.standard_normal(a.shape) / np.abs(a).max() for v, a in o.items()} for o in out]
    for live in ([0, 1, 2], [1], [0]):
        lhs = sum(_dot(out[k], y[k]) for k in live)
        a = run.ad([run.at_slots[k].ad(y[k]) if k in live else {} for k in range(run.nslots)])
        rel = _rel(lhs, _dot(dx, run.start.ad(a)))
        print("dot", live, rel)
        assert rel < DOT, live
    # repeatable, and linear at zero
    again = run.tl(g0, run.nslots)
    assert all(np.array_equal(a[k], b[k]) for a, b in zip(gs, again) for k in a)
    zero = run.ad([{}] * run.nslots)
    assert not any(v.any() for v in zero.values())


def test_the_tape_on_the_card_gives_the_spilled_tapes_words(window, monkeypatch):
    geom, _model, _f, _s, run = window
    rng = np.random.default_rng(6)
    seed = [{k: rng.standard_normal(v.shape) for k, v in run.steps[0].items() if k in W.PROGNOSTIC}] * run.nslots
    card = run.ad(seed)
    from woof.hex.ad.compiled import engine, tape

    real, calls = engine.run_dycore_uncheckpointed_adjoint, []

    def watched(*args, max_vram_bytes, **kw):
        calls.append([max_vram_bytes, None])
        grads, info = real(*args, max_vram_bytes=max_vram_bytes, **kw)
        calls[-1][1] = info
        return grads, info

    monkeypatch.setattr(engine, "run_dycore_uncheckpointed_adjoint", watched)
    monkeypatch.setenv("HEX_AD_TAPE_VRAM_GB", "0")
    host = run.ad(seed)
    assert all(b == 0 and i["tape_peak_vram_bytes"] == 0 < i["tape_peak_host_bytes"] for b, i in calls)
    assert all(np.array_equal(card[k], host[k]) for k in card)
    # the card runs out in the middle of a reverse: that step is taken again with the smallest tape
    calls.clear()
    monkeypatch.setenv("HEX_AD_TAPE_VRAM_GB", "9")
    restore, seen = tape.StepTape.restore_snapshot, []

    def short(self, *args, **kw):
        seen.append(self.max_vram_bytes)
        if self.max_vram_bytes > tape.LEAST_TAPE_BYTES and len(seen) == 5:
            raise RuntimeError("Reverse callback failed: OutOfMemoryError('test')")
        return restore(self, *args, **kw)

    monkeypatch.setattr(tape.StepTape, "restore_snapshot", short)
    again = run.ad(seed)
    assert calls[0] == [9 * 1024**3, None] and {b for b, _ in calls[1:]} == {tape.LEAST_TAPE_BYTES}
    assert all(np.array_equal(card[k], again[k]) for k in card)


def test_the_tape_budget_follows_free_memory(monkeypatch):
    """Half of what is free (the pool's unused blocks count, its limit binds), or the caller's limit."""
    tape = pytest.importorskip("woof.hex.ad.compiled.tape")
    from types import SimpleNamespace as NS

    gib = 1024**3
    pool = NS(free_bytes=lambda: 2 * gib, used_bytes=lambda: 6 * gib, get_limit=lambda: 0)
    fake = NS(get_default_memory_pool=lambda: pool,
              cuda=NS(runtime=NS(memGetInfo=lambda: (30 * gib, 48 * gib))))
    monkeypatch.setattr(tape, "cp", fake)
    monkeypatch.delenv("HEX_AD_TAPE_VRAM_GB", raising=False)
    assert tape.tape_budget_from_free() == 16 * gib
    pool.get_limit = lambda: 26 * gib
    assert tape.tape_budget_from_free() == 10 * gib
    pool.get_limit = lambda: 8 * gib
    assert tape.tape_budget_from_free() == 4 * gib   # never below the old fixed budget
    monkeypatch.setenv("HEX_AD_TAPE_VRAM_GB", "1.5")
    assert tape.tape_budget_from_free() == int(1.5 * gib)
    for wrong in ("8GB", "-1", "inf", "nan"):
        monkeypatch.setenv("HEX_AD_TAPE_VRAM_GB", wrong)
        with pytest.raises(ValueError, match="HEX_AD_TAPE_VRAM_GB"):
            tape.tape_budget_from_free()


def test_the_window_is_the_derivative_of_its_forecast(window):
    """Differences of the binary32 forward, for a smooth increment: the error falls with the step until
    binary32 rounding stops it."""

    geom, model, fields, state, run = window
    lat, lon = geom["latCell"][:, None], geom["lonCell"][:, None]
    shape = np.cos(lat) ** 2 * np.cos(2 * lon) * np.sin(np.pi * (np.arange(geom.n_levels) + 0.5) / geom.n_levels)
    dx = {vc.T: 2.0 * shape, vc.SH: 0.05 * np.maximum(state[vc.SH], 0.0) * shape, vc.UZ: 4.0 * shape, vc.UM: 2.0 * shape,
          vc.PS: 100.0 * shape[:, 0]}
    last = run.nslots - 1
    tl = run.at_slots[last].tl(run.tl(run.start.tl(dx), run.nslots)[last])

    def at(h):
        s = add_increment_state(geom, state, {k: h * v for k, v in dx.items()})
        return model.run({**fields, **analysis_fields(s)}, s).states[last]

    for v in (vc.T, vc.SH, vc.P, vc.UZ, vc.UM, vc.PS):
        errors = []
        for h in (1.0, 0.25):
            fd = (at(h)[v] - at(-h)[v]) / (2 * h)
            errors.append(float(np.linalg.norm(fd - tl[v]) / np.linalg.norm(fd)))
        print("difference", v, errors)
        assert errors[-1] < 0.02, (v, errors)


def test_the_humidity_response_without_the_limiter(window):
    """The monotonic limiter's branches hide the humidity's tangent linear from grid-scale steps (docs/var.md);
    without it, 5% noise in the humidity is predicted in every variable, the change over the window on its own,
    and the unlimited transport's reverse is the transpose."""

    geom, on, fields, state, _ = window
    root = Path(DATA)
    model = W.HexWindowModel(geom, root / "x1.2562.invariant.nc", root / "mpasout.2018-04-14_21.00.00.nc", on.slots, dt=on.dt,
                             config={"config_monotonic": False, "config_positive_definite": False})
    run = model.run(fields, state)
    rng = np.random.default_rng(3)
    dx = {vc.SH: 0.05 * np.maximum(state[vc.SH], 0.0) * rng.uniform(-1.0, 1.0, state[vc.SH].shape)}
    lin = [t.tl(g) for t, g in zip(run.at_slots, run.tl(run.start.tl(dx), run.nslots))]
    up, down = (model.run({**fields, **analysis_fields(s)}, s).states
                for s in (add_increment_state(geom, state, {vc.SH: h * dx[vc.SH]}) for h in (1.0, -1.0)))
    last = run.nslots - 1
    for v in (vc.SH, vc.T, vc.P, vc.UZ):
        fd = [(up[k][v] - down[k][v]) / 2 for k in (0, last)]
        change = fd[1] - fd[0]
        error = float(np.linalg.norm(change - (lin[last][v] - lin[0][v])) / np.linalg.norm(change))
        print("humidity", v, error)
        assert error < 0.02, (v, error)
    dx = _dx(geom, 5)
    g0 = run.start.tl(dx)
    gs = run.tl(g0, run.nslots)
    forcings = [{k: rng.standard_normal(v.shape) / max(float(np.abs(v).max()), 1e-30) for k, v in g.items()} for g in gs]
    rel = _rel(sum(_dot(f, g) for f, g in zip(forcings, gs)), _dot(dx, run.start.ad(run.ad(forcings))))
    print("dot without the limiter", rel)
    assert rel < DOT
