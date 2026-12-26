"""woof.hex.flood.hand against EF5's SimpleInundation (HyDROSLab/EF5 d71621b9, g++ on x86-64) and FIM's
inundation core (NOAA-OWP/inundation-mapping afce9e4e, numpy on x86-64).

The fixtures (tests/fixtures/flood/hand, synthetic grids only) come from tools/flood_oracle/hand/build_hand.sh:
EF5's own CarveBasin, kinematic channel flag and SimpleInundation on three grids (a tilted valley, a branching
basin with cells below their channel, two basins where some flow paths meet no channel cell) with six discharge
fields each, and the verbatim numpy core of FIM's tools/inundation.py on the same HAND with seven catchments
(varied rating curves, a lake, a catchment with no forecast) and five forecasts.  Checked here:

* exact mode: HAND, the drainage node and every EF5 depth word, and every FIM stage and depth word (0 ULP);
* each correction changes what its ID names and nothing it does not;
* bad arguments are refused.

The kernels run as host C++ under WOOF_BACKEND=host and on the device under cuda or mlx
(tests/test_hex_flood_hand_gpu.py holds the device run to the same fixtures).
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

from woof.hex.flood.d8 import D8Grid

FIXTURES = Path(__file__).parent / "fixtures" / "flood" / "hand"
CASES = ("plane16", "branch", "two_basins")
TH, ALPHA, BETA = 2, 7, 8  # params columns: the kinematic th, then EF5's simple-inundation alpha and beta


def load(name):
    return dict(np.load(FIXTURES / f"{name}.npz"))


def load_owp(name):
    return dict(np.load(FIXTURES / f"owp_{name}.npz"))


def grid_of(z):
    return D8Grid(z["ddm"], z["fam"], z["dem"], [tuple(int(v) for v in o) for o in z["outlets"]],
                  cell_size=float(z["cell_size"]), codes="esri" if bool(z["esri"]) else "simple",
                  self_accumulation=bool(z["self_fam"]))


def build(z, mode="exact"):
    from woof.hex.flood.hand import Hand
    g = grid_of(z)
    return g, Hand(g, channel_threshold=z["params"][..., TH], mode=mode)


def same_words(a, b):
    a, b = np.ascontiguousarray(a), np.ascontiguousarray(b)
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def power_law_depths(z, mode="exact", clamp=False):
    import cupy as cp
    g, h = build(z, mode)
    out = []
    for q in z["discharge"]:
        q = np.maximum(q, np.float32(0)) if clamp else q
        out.append(cp.asnumpy(h.depth_power_law(cp.asarray(g.node_values(q)), z["params"][..., ALPHA],
                                                z["params"][..., BETA])))
    return h, out


def rating_depths(name, mode="exact"):
    import cupy as cp
    z, o = load(name), load_owp(name)
    g, h = build(z, mode)
    out = []
    for f in range(o["discharge"].shape[0]):
        stage, matched = h.stage_rating_curve(cp.asarray(o["discharge"][f]), o["stage_table"], o["discharge_table"])
        depth = h.depth_rating_curve(cp.asarray(o["discharge"][f]), o["stage_table"], o["discharge_table"],
                                     o["catchment_index"])
        out.append((cp.asnumpy(stage), cp.asnumpy(matched), cp.asnumpy(depth)))
    return g, out


def assert_exact(name):
    z, o = load(name), load_owp(name)
    h, depths = power_law_depths(z)
    host = h.to_host()
    assert same_words(host["hand"], z["node_elev_diff"]), f"{name}: HAND"
    assert same_words(host["drainage_index"].astype(np.int64), z["node_channel_index"]), f"{name}: drainage"
    for f, d in enumerate(depths):
        assert same_words(d, z["depth"][f]), f"{name} field {f}: EF5 depth"
    g, rated = rating_depths(name)
    hydro = list(o["hydro_ids"])
    for f, (stage, matched, depth) in enumerate(rated):
        assert same_words(depth, o["depth"][f][g.y, g.x]), f"{name} forecast {f}: FIM depth"
        keys = [k for k in o["keys"][f] if k >= 0]
        assert sorted(np.nonzero(matched)[0]) == sorted(hydro.index(k) for k in keys + [1006])
        for k, s in zip(o["keys"][f], o["stages"][f]):
            if k >= 0:
                assert same_words(stage[hydro.index(k)], s), f"{name} forecast {f}: stage of {k}"


def test_fixture_digests():
    """The fixtures are the ones the oracle build recorded."""
    recorded = {}
    for line in (FIXTURES / "oracle-sha256sums.txt").read_text().splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[1].endswith(".npz"):
            recorded[parts[1]] = parts[0]
    assert sorted(recorded) == sorted([f"{c}.npz" for c in CASES] + [f"owp_{c}.npz" for c in CASES])
    for name, digest in recorded.items():
        assert hashlib.sha256((FIXTURES / name).read_bytes()).hexdigest() == digest, name


def test_fixtures_exercise_the_methods():
    """Not a trivial run: wet and dry cells, NaN depths, HAND below 0, paths with no channel, every FIM branch."""
    neg = nochannel = nan = 0
    for name in CASES:
        z, o = load(name), load_owp(name)
        assert np.any(z["depth"] > 0) and np.any(z["depth"] == 0)
        nan += np.isnan(z["depth"]).sum()
        neg += (z["node_elev_diff"] < 0).sum()
        nochannel += (z["node_channel"][z["node_channel_index"]] == 0).sum()
        assert np.any(o["depth"] > 0) and np.any(o["depth"] == 0)
        assert np.isnan(o["stages"]).any()  # a NaN forecast
    assert neg and nochannel and nan


@pytest.mark.parametrize("name", CASES)
def test_d8_network_is_ef5s(name):
    z = load(name)
    g = grid_of(z)
    for field, value in (("x", g.x), ("y", g.y), ("downstream", g.downstream), ("fac", g.fac)):
        assert same_words(value, z[f"node_{field}"]), field
    th = g.node_values(z["params"][..., TH])
    assert same_words(g.channel(th).astype(np.int64), z["node_channel"])
    assert same_words(g.node_values(g.dem), z["node_elevation"])


@pytest.mark.parametrize("name", CASES)
def test_exact_mode_is_upstream_word_for_word(name):
    pytest.importorskip("cupy")
    assert_exact(name)


def test_alpha_beta_are_read_at_the_drainage_node():
    """EF5 copies the channel cell's alpha and beta to every node it drains (the fixture's per-node values)."""
    z = load("branch")
    g = grid_of(z)
    for k, col in (("alpha", ALPHA), ("beta", BETA)):
        values = g.node_values(z["params"][..., col])
        assert same_words(values[z["node_channel_index"]], z[f"node_{k}"])


def test_scalar_parameters_match_constant_arrays():
    cp = pytest.importorskip("cupy")
    z = load("plane16")
    g, h = build(z)
    q = cp.asarray(g.node_values(z["discharge"][2]))
    a = h.depth_power_law(q, 0.7, 0.45)
    b = h.depth_power_law(q, cp.full(g.n, 0.7, cp.float32), np.full(g.shape, 0.45, np.float32))
    assert same_words(cp.asnumpy(a), cp.asnumpy(b))


def test_c1_paths_without_a_channel():
    """HAND-C1: a node whose path reaches a non-channel outlet has no drainage (-1, NaN HAND, depth 0); every
    other node keeps EF5's words."""
    cp = pytest.importorskip("cupy")
    z = load("two_basins")
    orphan = z["node_channel"][z["node_channel_index"]] == 0
    assert orphan.any() and not orphan.all()
    g, ex = build(z, "exact")
    _, co = build(z, "correct")
    he, hc = ex.to_host(), co.to_host()
    assert np.all(hc["drainage_index"][orphan] == -1) and np.all(np.isnan(hc["hand"][orphan]))
    assert same_words(hc["drainage_index"][~orphan], he["drainage_index"][~orphan])
    assert same_words(hc["hand"][~orphan], he["hand"][~orphan])
    q = cp.asarray(g.node_values(z["discharge"][1]))
    a, b = z["params"][..., ALPHA], z["params"][..., BETA]
    de, dc = cp.asnumpy(ex.depth_power_law(q, a, b)), cp.asnumpy(co.depth_power_law(q, a, b))
    assert np.any(de[orphan] > 0) and np.all(dc[orphan] == 0)
    assert same_words(dc[~orphan], de[~orphan])
    o = load_owp("two_basins")
    args = (cp.asarray(o["discharge"][0]), o["stage_table"], o["discharge_table"], o["catchment_index"])
    re, rc = cp.asnumpy(ex.depth_rating_curve(*args)), cp.asnumpy(co.depth_rating_curve(*args))
    assert np.all(rc[orphan] == 0)
    assert same_words(rc[~orphan], re[~orphan])


def test_c2_negative_discharge_counts_as_none():
    """HAND-C2: correct mode gives the depth of a zero discharge where EF5 raises a negative one to beta."""
    pytest.importorskip("cupy")
    z = load("plane16")
    field = 3
    assert np.any(z["discharge"][field] < 0)
    _, exact = power_law_depths(z, "exact")
    _, correct = power_law_depths(z, "correct")
    _, clamped = power_law_depths(z, "exact", clamp=True)
    assert np.isnan(exact[field]).any()
    assert same_words(correct[field], clamped[field])
    for f in (0, 1, 2, 4, 5):
        assert same_words(correct[f], exact[f])


def test_c3_nan_discharge_on_a_one_point_curve():
    """HAND-C3: np.interp gives a one-point curve's stage for a NaN discharge; correct mode gives none."""
    cp = pytest.importorskip("cupy")
    z = load("plane16")
    stage_table = np.array([[1.25, np.nan], [0.5, 2.0]])
    discharge_table = np.array([[12.0, np.nan], [1.0, 3.0]])
    q = cp.asarray(np.array([np.nan, np.nan]))
    for mode, first in (("exact", np.float32(1.25)), ("correct", None)):
        _, h = build(z, mode)
        stage, matched = (cp.asnumpy(a) for a in h.stage_rating_curve(q, stage_table, discharge_table))
        assert list(matched) == [1, 1] and np.isnan(stage[1])
        assert (np.isnan(stage[0]) if first is None else stage[0] == first)
        depth = cp.asnumpy(h.depth_rating_curve(q, stage_table, discharge_table, np.zeros(h.n, np.int32)))
        assert np.any(depth > 0) if first is not None else not np.any(depth)
    assert np.float32(np.interp(np.nan, [12.0], [1.25])) == np.float32(1.25)


def test_on_raster_matches_the_host_grid():
    cp = pytest.importorskip("cupy")
    z = load("branch")
    g, h = build(z)
    got = cp.asnumpy(h.on_raster(h.hand, fill=-1.0))
    assert same_words(got, g.to_grid(h.to_host()["hand"], fill=np.float32(-1.0)))


def test_bad_arguments_are_refused():
    cp = pytest.importorskip("cupy")
    from woof.hex.flood.hand import Hand
    z = load("plane16")
    g, h = build(z)
    with pytest.raises(ValueError, match="mode"):
        Hand(g, channel_threshold=10.0, mode="fast")
    with pytest.raises(ValueError, match="discharge"):
        h.depth_power_law(np.zeros(g.n, np.float32), 1.0, 0.5)
    with pytest.raises(ValueError, match="discharge"):
        h.depth_power_law(cp.zeros(g.n, cp.float64), 1.0, 0.5)
    q = cp.zeros(2)
    with pytest.raises(ValueError, match="nondecreasing"):
        h.stage_rating_curve(q, np.ones((2, 3)), np.array([[1.0, 3.0, 2.0], [1.0, 2.0, 3.0]]))
    with pytest.raises(ValueError, match="padding"):
        h.stage_rating_curve(q, np.ones((2, 3)), np.array([[1.0, np.nan, 2.0], [1.0, 2.0, 3.0]]))
    with pytest.raises(ValueError, match="NaN stage"):
        h.stage_rating_curve(q, np.array([[1.0, np.nan, 2.0], [1.0, 2.0, 3.0]]), np.ones((2, 3)))
    with pytest.raises(ValueError, match="differ"):
        h.stage_rating_curve(q, np.ones((2, 2)), np.ones((2, 3)))
    with pytest.raises(ValueError, match="one per table row"):
        h.stage_rating_curve(cp.zeros(3), np.ones((2, 3)), np.ones((2, 3)))
    with pytest.raises(ValueError, match="integers"):
        h.depth_rating_curve(q, np.ones((2, 3)), np.ones((2, 3)), np.zeros(g.n))
