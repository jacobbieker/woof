"""woof.hex.flood.crest and woof.hex.flood.d8 against EF5 (HyDROSLab/EF5 d71621b9, built with g++ on x86-64).

The fixtures (tests/fixtures/flood/crest, synthetic grids only) are EF5's own CarveBasin, CRESTModel, KWRoute and
LRRoute run by tools/flood_oracle/crest/build_crest.sh: the node table, every water-balance output and every
routing state after each step.  Checked here:

* the D8 network (node order, downstream, accumulation, channel flag, slope, length, area, upstream area) is
  EF5's, byte for byte;
* in exact mode every water-balance and routing word of every step is EF5's (0 ULP), kinematic and linear,
  on three grids (one basin of a straight channel, a random tree with ESRI codes, two basins with a self-counting
  accumulation) that include EF5's parameter clamps;
* each correction changes what its ID names and nothing it does not;
* the EF5 options not ported are refused by name.

The kernels run as host C++ under WOOF_BACKEND=host and on the device under cuda or mlx
(tests/test_hex_flood_crest_gpu.py holds the device run to the same fixtures).
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

from woof.hex.flood.d8 import D8Grid

FIXTURES = Path(__file__).parent / "fixtures" / "flood" / "crest"
CASES = ("plane16_kw", "plane16_lr", "branch_kw", "branch_lr", "two_basins_kw", "two_basins_lr")
WB_FIELDS = ("sm", "excess_overland", "excess_interflow", "act_et", "sm_percent", "fast_flow", "slow_flow")


def load(name):
    return dict(np.load(FIXTURES / f"{name}.npz"))


def grid_of(z):
    return D8Grid(z["ddm"], z["fam"], z["dem"], [tuple(int(v) for v in o) for o in z["outlets"]],
                  cell_size=float(z["cell_size"]), codes="esri" if bool(z["esri"]) else "simple",
                  self_accumulation=bool(z["self_fam"]))


def params_of(z):
    from woof.hex.flood.crest import CREST_PARAMS, KINEMATIC_PARAMS, LINEAR_PARAMS
    names = CREST_PARAMS + (KINEMATIC_PARAMS if str(z["routing"]) == "kw" else LINEAR_PARAMS)
    return {k: z["params"][..., i] for i, k in enumerate(names)}


def build(z, mode="exact", fixes=None):
    """The grid and a :class:`Crest`; ``fixes`` (a crest._FIX bit mask) overrides the mode's corrections."""
    from woof.hex.flood.crest import Crest
    g = grid_of(z)
    routing = "kinematic" if str(z["routing"]) == "kw" else "linear"
    model = Crest(g, params_of(z), routing=routing, dt_seconds=int(z["dt_seconds"]), mode=mode)
    if fixes is not None:
        model._mode = np.int32(fixes)
    return g, model


def route_fields(model, h):
    """The model's routing state in the fixture's field names."""
    if model.routing == "kinematic":
        out = {k: h[k] for k in ("fast_flow", "slow_flow", "discharge", "pq", "po", "ir", "amount0", "amount1",
                                 "nex_time")}
        out["target0"], out["target1"] = h["target0"].astype(np.int64), h["target1"].astype(np.int64)
        return out
    res, nex = h["reservoir"].reshape(-1, 2), h["nex_time"].reshape(-1, 2)
    target, amount = h["target"].reshape(-1, 2, 2).astype(np.int64), h["amount"].reshape(-1, 2, 2)
    out = {k: h[k] for k in ("fast_flow", "slow_flow", "discharge")}
    out["res_overland"], out["res_interflow"] = res[:, 0], res[:, 1]
    for layer, tag in enumerate(("ov", "if")):
        for slot in range(2):
            out[f"{tag}_target{slot}"] = np.ascontiguousarray(target[:, layer, slot])
            out[f"{tag}_amount{slot}"] = np.ascontiguousarray(amount[:, layer, slot])
        out[f"{tag}_nex_time"] = np.ascontiguousarray(nex[:, layer])
    return out


def run(z, mode="exact", steps=None, fixes=None):
    """Yield (step, water-balance outputs, routing state) as host numpy."""
    import cupy as cp
    g, model = build(z, mode, fixes)
    forcing = z["forcing"]
    for s in range(forcing.shape[0] if steps is None else steps):
        model.water_balance(cp.asarray(g.node_values(forcing[s, 0])), cp.asarray(g.node_values(forcing[s, 1])))
        wb = model.to_host()
        model.route()
        yield s, {k: wb[k] for k in WB_FIELDS}, route_fields(model, model.to_host())


def same_words(a, b):
    a, b = np.ascontiguousarray(a), np.ascontiguousarray(b)
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def assert_exact(name):
    z = load(name)
    for s, wb, route in run(z):
        for k, v in wb.items():
            assert same_words(v, z[f"wb_{k}"][s]), f"{name} step {s}: water balance {k}"
        for k, v in route.items():
            assert same_words(v, z[f"route_{k}"][s]), f"{name} step {s}: routing {k}"


def test_fixture_digests():
    """The fixtures are the ones the oracle build recorded."""
    recorded = {}
    for line in (FIXTURES / "oracle-sha256sums.txt").read_text().splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[1].endswith(".npz"):
            recorded[parts[1]] = parts[0]
    assert sorted(recorded) == sorted(f"{c}.npz" for c in CASES)
    for name, digest in recorded.items():
        assert hashlib.sha256((FIXTURES / name).read_bytes()).hexdigest() == digest, name


def test_fixtures_exercise_the_schemes():
    """Not a trivial run: water reaches the outlets, the clamps fire, both soil branches and a Newton solve run."""
    for name in CASES:
        z = load(name)
        assert np.any(z["route_discharge"] > 0) or str(z["routing"]) == "lr"
        assert np.any(z["wb_excess_overland"] > 0) and np.any(z["wb_excess_interflow"] > 0)
        assert np.any(z["wb_act_et"] > 0)
        assert np.any(z["node_channel"] == 1) and np.any(z["node_channel"] == 0)
    kw = load("branch_kw")
    assert len(np.unique(kw["route_pq"][-1])) > kw["node_x"].size // 2


@pytest.mark.parametrize("name", CASES)
def test_d8_network_is_ef5s(name):
    z = load(name)
    g = grid_of(z)
    for field, value in (("x", g.x), ("y", g.y), ("downstream", g.downstream), ("fac", g.fac),
                         ("slope", g.slope), ("hor_len", g.hor_len), ("area", g.area),
                         ("contrib_area", g.contrib_area)):
        assert same_words(value, z[f"node_{field}"]), field
    th = z["params"][..., 8].reshape(-1)[g.cell] if str(z["routing"]) == "kw" else \
        z["params"][..., 11].reshape(-1)[g.cell]
    assert same_words(g.channel(th).astype(np.int64), z["node_channel"])


def test_d8_levels_and_children():
    g = grid_of(load("branch_kw"))
    for i in range(g.n):
        kids = g.children[g.children_ptr[i]:g.children_ptr[i + 1]]
        assert list(kids) == sorted(np.nonzero(g.downstream == i)[0], reverse=True)
        assert all(g.level[k] < g.level[i] for k in kids)
    assert sorted(g.level_nodes) == list(range(g.n))


def test_d8_refuses_an_undercounting_accumulation():
    z = load("plane16_kw")
    fam = z["fam"].copy()
    fam[z["fam"] > 0] = 0
    with pytest.raises(ValueError):
        D8Grid(z["ddm"], fam, z["dem"], [tuple(int(v) for v in o) for o in z["outlets"]],
               cell_size=float(z["cell_size"]))


@pytest.mark.parametrize("name", CASES)
def test_exact_mode_is_ef5_word_for_word(name):
    pytest.importorskip("cupy")
    assert_exact(name)


def _steps(name, mode, fixes=None):
    return [(wb, route) for _, wb, route in run(load(name), mode, fixes=fixes)]


def test_c1_linear_discharge():
    """CREST-C1: EF5's linear routing leaves the discharge 0; correct mode gives the arriving water in m3/s."""
    pytest.importorskip("cupy")
    z = load("branch_lr")
    exact, correct = _steps("branch_lr", "exact"), _steps("branch_lr", "correct")
    g = grid_of(z)
    assert all(not np.any(r["discharge"]) for _, r in exact)
    # C3 changes the linear routing too: compare the first step, before any channel depth carries water.
    _, r = correct[0]
    q = (r["fast_flow"].astype(np.float64) + r["slow_flow"]) * g.area * 1000.0
    np.testing.assert_allclose(r["discharge"], q, rtol=1e-6)
    assert np.any(r["discharge"] > 0)
    for k in WB_FIELDS:
        assert same_words(exact[0][0][k], correct[0][0][k])


def test_c2_kinematic_hillslope_interflow_units():
    """CREST-C2: correct mode converts a hillslope cell's interflow (mm/s over km2) with x 1000, not / 3.6; channel
    cells and the routing state are EF5's (C4, which changes the routing state, is held off here)."""
    pytest.importorskip("cupy")
    from woof.hex.flood.crest import _FIX
    for name in ("plane16_kw", "branch_kw"):
        channel = load(name)["node_channel"].astype(bool)
        changed = False
        c2 = _steps(name, "correct", fixes=_FIX["C2"])
        for s, ((_, ex), (_, co)) in enumerate(zip(_steps(name, "exact"), c2)):
            for k in ex:
                if k != "discharge":
                    assert same_words(ex[k], co[k]), f"{name} step {s}: {k}"
            assert same_words(ex["discharge"][channel], co["discharge"][channel])
            changed |= not same_words(ex["discharge"], co["discharge"])
        assert changed, name


def test_c3_linear_channel_depth():
    """CREST-C3: correct mode adds the overland water that reached a channel cell to its depth; EF5 reads it after
    zeroing it, so only channel cells' crossing times differ."""
    pytest.importorskip("cupy")
    name = "plane16_lr"
    z = load(name)
    channel = z["node_channel"].astype(bool)
    import cupy as cp
    from woof.hex.flood.crest import Crest
    g = grid_of(z)
    a = Crest(g, params_of(z), routing="linear", dt_seconds=int(z["dt_seconds"]), mode="exact")
    b = Crest(g, params_of(z), routing="linear", dt_seconds=int(z["dt_seconds"]), mode="correct")
    for s in range(6):
        p, e = cp.asarray(g.node_values(z["forcing"][s, 0])), cp.asarray(g.node_values(z["forcing"][s, 1]))
        a.step(p, e)
        b.step(p, e)
    ha, hb = a.to_host(), b.to_host()
    if_a, if_b = ha["nex_time"].reshape(-1, 2), hb["nex_time"].reshape(-1, 2)
    assert same_words(if_a[~channel, 0], if_b[~channel, 0])
    assert same_words(if_a[:, 1], if_b[:, 1])
    arrived = hb["incoming"].reshape(-1, 2)[:, 0]
    wet = channel & (arrived > 0)
    assert wet.any()
    assert np.all(if_b[wet, 0] <= if_a[wet, 0]) and np.any(if_b[wet, 0] < if_a[wet, 0])


def _chain(n=12):
    """A straight east-flowing chain of ``n`` 500 m cells, one outlet (synthetic)."""
    return D8Grid(np.ones((1, n), np.int64), np.arange(n, dtype=np.int64)[None, :],
                  (100.0 - 0.5 * np.arange(n))[None, :], [(n - 1, 0)], cell_size=500.0)


def _chain_budget(mode, threshold, rate_mm_h, steps=100, dt=300):
    """(inflow, outflow + stored) volume in m3 after ``steps`` of uniform overland runoff on the chain.

    The kinematic state's storage is alpha0 pq^0.6 dx (per unit width) on a hillslope cell, and alpha0 po^0.6 dx
    plus alpha pq^beta (m2, per unit length) on a channel cell; widths and lengths are the cell's hor_len.
    """
    import cupy as cp
    from woof.hex.flood.crest import Crest
    g = _chain()
    prm = dict(wm=100.0, b=1.0, im=0.0, ke=1.0, fc=10.0, iwu=50.0, under=1.0, leaki=0.1, th=threshold, isu=0.0,
               alpha=2.0, beta=0.6, alpha0=1.5)
    model = Crest(g, prm, routing="kinematic", dt_seconds=dt, mode=mode)
    runoff, zero = cp.full(g.n, np.float32(rate_mm_h / 3600.0), cp.float32), cp.zeros(g.n, cp.float32)
    dx = g.hor_len.astype(np.float64)
    inflow_rate = rate_mm_h / 3600.0 / 1000.0 * float((dx * dx).sum())
    outflow = 0.0
    for _ in range(steps):
        model.route(runoff, zero)
        outflow += dt * float(cp.asnumpy(model.discharge)[g.downstream < 0].astype(np.float64).sum())
    h = model.to_host()
    pq, po = h["pq"].astype(np.float64), h["po"].astype(np.float64)
    stored = np.where(h["channel"].astype(bool), dx * dx * 1.5 * po ** 0.6 + dx * 2.0 * pq ** 0.6,
                      dx * dx * 1.5 * pq ** 0.6).sum()
    return steps * dt * inflow_rate, outflow + float(stored)


@pytest.mark.parametrize("threshold", [-1.0, 1.0e6], ids=["channel", "hillslope"])
@pytest.mark.parametrize("rate_mm_h", [0.5, 5.0, 50.0])
def test_c4_kinematic_solve_converges(threshold, rate_mm_h):
    """CREST-C4: EF5's kinematic Newton solve stops at |residual| < 0.01 (m or m2), so a step that brings less
    than that to a cell (here up to 4 mm in 5 minutes) is solved by q = 0 and the water is lost, or is passed
    straight through with no storage; correct mode solves the cell equation to convergence and the routing keeps
    its volume to float32 rounding."""
    pytest.importorskip("cupy")
    inflow, accounted = _chain_budget("correct", threshold, rate_mm_h)
    assert abs(accounted - inflow) <= 1e-5 * inflow
    inflow, accounted = _chain_budget("exact", threshold, rate_mm_h)
    assert abs(accounted - inflow) > 0.05 * inflow


def test_c4_changes_only_the_kinematic_routing():
    """C4 leaves the water balance and the interflow table alone; with C1-C3 held as EF5 does them it changes
    only the routed flows."""
    pytest.importorskip("cupy")
    from woof.hex.flood.crest import _FIX
    name = "branch_kw"
    changed = False
    for s, ((wb_ex, ex), (wb_c4, c4)) in enumerate(zip(_steps(name, "exact"),
                                                      _steps(name, "correct", fixes=_FIX["C4"]))):
        for k in WB_FIELDS:
            assert same_words(wb_ex[k], wb_c4[k]), f"step {s}: water balance {k}"
        for k in ("target0", "target1", "amount0", "amount1", "nex_time"):
            assert same_words(ex[k], c4[k]), f"step {s}: {k}"
        changed |= not same_words(ex["pq"], c4["pq"])
    assert changed


@pytest.mark.parametrize("option,value,word", [
    ("model", "sac", "sac"), ("model", "hymod", "hymod"), ("model", "hp", "hp"), ("snow", "snow17", "snow17"),
    ("dams", True, "dams"), ("calibration", "dream", "calibration")])
def test_unported_options_are_refused_by_name(option, value, word):
    from woof.hex.flood.crest import Crest
    z = load("plane16_kw")
    with pytest.raises(NotImplementedError, match=word):
        Crest(grid_of(z), params_of(z), routing="kinematic", dt_seconds=3600, **{option: value})


def test_bad_arguments_are_refused():
    from woof.hex.flood.crest import Crest
    z = load("plane16_kw")
    g, p = grid_of(z), params_of(z)
    with pytest.raises(ValueError, match="routing"):
        Crest(g, p, routing="muskingum", dt_seconds=3600)
    with pytest.raises(ValueError, match="mode"):
        Crest(g, p, dt_seconds=3600, mode="fast")
    with pytest.raises(ValueError, match="missing"):
        Crest(g, {k: v for k, v in p.items() if k != "wm"}, dt_seconds=3600)
    with pytest.raises(ValueError, match="dt_seconds"):
        Crest(g, p, dt_seconds=0.5)


def test_route_takes_outside_runoff():
    """route() adds another land surface's runoff (mm/s) to the routing input: the same words as handing CREST's
    own excess through the water balance."""
    cp = pytest.importorskip("cupy")
    from woof.hex.flood.crest import Crest
    z = load("branch_kw")
    g = grid_of(z)
    a, b = build(z)[1], Crest(g, params_of(z), routing="kinematic", dt_seconds=int(z["dt_seconds"]),
                              mode="exact")
    for s in range(4):
        p, e = cp.asarray(g.node_values(z["forcing"][s, 0])), cp.asarray(g.node_values(z["forcing"][s, 1]))
        a.step(p, e)
        # b: the same balance, then hand its routing input in from outside
        b.water_balance(p, e)
        ov, inter = b.fast_flow.copy(), b.slow_flow.copy()
        b.fast_flow.fill(0)
        b.slow_flow.fill(0)
        b.route(ov, inter)
        assert same_words(cp.asnumpy(a.discharge), cp.asnumpy(b.discharge))
