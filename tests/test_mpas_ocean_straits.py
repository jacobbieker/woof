"""MPAS-Ocean strait tests (plan item S3a): two-basin exchange through a narrow channel.

Two basins on a plane, joined by a channel ``rows`` hexagons wide, are parted at the channel's middle by
the compass lock exchange's cold and warm water (:mod:`woof.verify.mpas_ocean_straits`).  The exchange
through the channel is compared with inviscid two-layer hydraulics' maximal exchange ``1/4 W sqrt(g' H^3)``.
MPAS-Ocean v8.4.2 (which the port matches word for word on this case) loses about half a row of the
channel's width to its no-slip walls and moves 0.85-0.90 of the theory with no contraction at all, so the
plan's 15 % holds only ten or more cells wide (the module docstring has the numbers).  The gate, with
:data:`woof.verify.mpas_ocean_straits.GATE_OPTIONS` (biharmonic viscosity, convective mixing):

- contraction (the basins as deep as the channel), CUDA or ``WOOF_OCEAN_S3_FULL=1``: at least
  :data:`FLOOR` of the theory ten and twenty cells wide; one, three and six cells wide reported, the
  exchange growing with the width across all five, and the walls' loss (``R_inf (1 - delta / N)`` fitted
  three cells wide and wider) at most :data:`MAX_WALL_LOSS` row; Metal and host: three and ten cells
  wide (the floor at ten, growth);
- sill (the basins three times deeper), CUDA or ``WOOF_OCEAN_S3_FULL=1``, report-only with a loose floor
  :data:`SILL_FLOOR` three, six and ten cells wide: its exchange is not steady and its inviscid value lies
  between 0.208 (a pure sill) and 0.25.

Every ratio is also held below :data:`CEILING`: above it the exchange beats inviscid hydraulics.

The meshes come from :func:`woof.verify.mpas_ocean_planar.planar_hex`, first checked against the compass
lock exchange's own mesh (MPAS-Tools' ``planar_hex`` 4 x 128 at 0.5 km, culled by MPAS init): the same
cells, edges and vertices at the same places, the same neighbours, and the same TRiSK weights once each
edge's orientation is matched.

THE BREAKAGES THESE PREVENT
---------------------------
1. A planar mesh whose stencils are not MPAS's (a weight with the wrong sign, a vertex out of order):
   the mesh check.
2. A port that cannot carry exchange flow through a narrow strait (a pressure gradient or a thickness
   flux wrong at the channel's walls, a sill's step): the exchange falls short of hydraulics.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from conftest import requires_gpu
from woof.verify import mpas_ocean_planar as planar
from woof.verify import mpas_ocean_straits as st

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "tests" / "data" / "oracles" / "mpas_ocean_native_cases" / "lock_exchange"
#: the contraction's floor on the exchange over the theory at the gated widths (the plan's 15 %), the
#: sill's loose floor, the ceiling of every ratio, and the most the walls may take (rows)
FLOOR, SILL_FLOOR, CEILING, MAX_WALL_LOSS = 0.85, 0.5, 1.2, 1.0
#: how far the widest width's exchange may fall below the next one's (run-to-run spread on CUDA)
ORDER_SLACK = 0.005
#: the gated widths (rows of hexagons), the reported ones, the sill's, and Metal's and host's subset
GATED_ROWS, REPORTED_ROWS, SILL_ROWS, CHEAP_ROWS = (10, 20), (1, 3, 6), (3, 6, 10), (3, 10)


def _position_map(xa, ya, xb, yb, period):
    """Index in b of each point of a (positions equal modulo the periods, to 1 mm)."""
    def key(x, y):
        return (round(float(x) % period[0], 3) % period[0], round(float(y) % period[1], 3) % period[1])
    index = {key(x, y): i for i, (x, y) in enumerate(zip(xb, yb))}
    return np.array([index.get(key(x, y), -1) for x, y in zip(xa, ya)])


def _renumber(array, mapping):
    a = np.asarray(array, np.int64)
    return np.where(a > 0, mapping[np.maximum(a - 1, 0)] + 1, 0)


def test_planar_hex_is_the_compass_lock_exchange_mesh():
    from woof.hex.mpas_ocean import cull_v842, stream_io_v842

    want, attrs, _ = stream_io_v842.read_mesh_file(LOCK / "init.nc")
    variables, attributes = planar.planar_hex(4, 128, 500.0)
    assert attributes["x_period"] == float(attrs["x_period"])
    assert abs(attributes["y_period"] - float(attrs["y_period"])) < 1e-9
    cull = np.zeros(512, np.int32)
    cull[:4] = cull[-4:] = 1  # MPAS init culls the lock exchange's first and last rows
    got = cull_v842.cull_mesh(variables, cull, attributes=attributes, file_id="woofplanar").fields
    period = (attributes["x_period"], attributes["y_period"])

    for name in ("xCell", "yCell", "areaCell"):
        np.testing.assert_allclose(got[name], want[name], rtol=0, atol=1e-8 * max(1.0, np.abs(want[name]).max()))
    assert np.array_equal(got["nEdgesOnCell"], want["nEdgesOnCell"])
    edge = _position_map(got["xEdge"], got["yEdge"], want["xEdge"], want["yEdge"], period)
    vertex = _position_map(got["xVertex"], got["yVertex"], want["xVertex"], want["yVertex"], period)
    assert (edge >= 0).all() and (vertex >= 0).all()
    assert len(set(edge)) == edge.size and len(set(vertex)) == vertex.size
    e_inv, v_inv = np.argsort(edge), np.argsort(vertex)

    # cells: the same neighbours, edges and vertices, each counter-clockwise
    for name, mapping in (("cellsOnCell", None), ("edgesOnCell", edge), ("verticesOnCell", vertex)):
        a = got[name] if mapping is None else _renumber(got[name], mapping)
        for mine, theirs in zip(np.asarray(a), np.asarray(want[name])):
            m, t = [int(x) for x in mine if x > 0], [int(x) for x in theirs if x > 0]
            assert sorted(m) == sorted(t)
            if len(m) == 6:
                k = t.index(m[0])
                assert m == t[k:] + t[:k], name
    # vertices: the same cells counter-clockwise, each edge between the same two cells, the same kites
    cov = np.asarray(got["cellsOnVertex"])[v_inv]
    eov = _renumber(got["edgesOnVertex"], edge)[v_inv]
    kite = np.asarray(got["kiteAreasOnVertex"])[v_inv]
    for v in range(cov.shape[0]):
        t = [int(x) for x in want["cellsOnVertex"][v]]
        if 0 in t:
            assert sorted(int(x) for x in cov[v] if x > 0) == sorted(x for x in t if x > 0)
            continue
        k = t.index(int(cov[v][0]))
        assert [int(x) for x in cov[v]] == t[k:] + t[:k], v
        assert [int(x) for x in eov[v]] == [int(x) for x in np.roll(want["edgesOnVertex"][v], -k)], v
        np.testing.assert_allclose(kite[v], np.roll(want["kiteAreasOnVertex"][v], -k), rtol=1e-12)
    # edges: the same cells (either way round), lengths and, orientation matched, angles and TRiSK weights
    coe = np.asarray(got["cellsOnEdge"])[e_inv]
    same = (coe == want["cellsOnEdge"]).all(axis=1)
    flipped = (coe[:, ::-1] == want["cellsOnEdge"]).all(axis=1)
    assert (same | flipped).all()
    sign = np.where(same, 1.0, -1.0)
    for name in ("dvEdge", "dcEdge"):
        np.testing.assert_allclose(np.asarray(got[name])[e_inv], want[name], rtol=1e-12)
    turn = np.mod(np.asarray(got["angleEdge"])[e_inv] - want["angleEdge"] + np.where(same, 0.0, np.pi), 2 * np.pi)
    assert np.all(np.minimum(turn, 2 * np.pi - turn) < 1e-12)
    assert np.array_equal(np.asarray(got["nEdgesOnEdge"])[e_inv], want["nEdgesOnEdge"])
    eoe = _renumber(got["edgesOnEdge"], edge)[e_inv]
    woe = np.asarray(got["weightsOnEdge"])[e_inv]
    for e in range(coe.shape[0]):
        n = int(want["nEdgesOnEdge"][e])
        # a culled edge (0) can appear twice in a boundary stencil: compare the kept edges' weights
        mine = {int(o): woe[e, k] * sign[e] * sign[int(o) - 1] for k, o in enumerate(eoe[e, :n]) if o > 0}
        theirs = {int(o): want["weightsOnEdge"][e, k] for k, o in enumerate(want["edgesOnEdge"][e, :n]) if o > 0}
        assert mine.keys() == theirs.keys(), e
        assert all(abs(mine[o] - theirs[o]) < 1e-12 for o in mine), e


def test_layout_keeps_two_basins_and_the_channel():
    lay = st.layout(rows=3)
    keep, channel = st.keep_cells(lay)
    assert channel.sum() == 3 * (lay["channel"][1] - lay["channel"][0])
    j, i = np.divmod(np.arange(keep.size), lay["nx"])
    # closed: no kept cell on the periodic box's first or last row or column
    assert not keep[(j == 0) | (j == lay["ny"] - 1) | (i == 0) | (i == lay["nx"] - 1)].any()
    # the channel is the only way between the basins
    assert not keep[(i >= lay["channel"][0]) & (i < lay["channel"][1]) & ~channel].any()


def test_theory_and_section():
    assert st.theory(width=1.0, depth=1.0, reduced_gravity=1.0) == 0.25
    # two cells west, two east, joined by two edges and one edge between the west cells
    coe = np.array([[1, 3], [4, 2], [1, 2]])
    edges, sign = st.lock_edges({"cellsOnEdge": coe}, np.array([True, True, False, False]))
    assert edges.tolist() == [0, 1] and sign.tolist() == [1.0, -1.0]
    u = np.array([[1.0, -1.0], [1.0, -1.0], [5.0, 5.0]])
    h = np.ones((4, 2))
    q = st.eastward_layer_transport(u, h, edges=edges, sign=sign, cells_on_edge=coe, dv_edge=np.full(3, 2.0))
    assert q.tolist() == [0.0, 0.0]
    # the walls' loss: exact for ratios on R_inf (1 - delta / N)
    r_inf, delta = st.wall_loss({n: 0.9 * (1.0 - 0.5 / n) for n in (1, 3, 6, 10, 20)})
    assert abs(r_inf - 0.9) < 1e-12 and abs(delta - 0.5) < 1e-12


def _backend() -> str:
    from woof import backend
    return backend.requested()


def _full() -> bool:
    return _backend() == "cuda" or os.environ.get("WOOF_OCEAN_S3_FULL", "") == "1"


def _run(tmp_path, geometry, rows) -> dict:
    result = st.run_case(tmp_path / f"{geometry}-{rows}", rows=rows, geometry=geometry,
                         base_namelist=LOCK / "namelist.ocean")
    print(json.dumps({k: v for k, v in result.items() if k not in ("hours", "eastward", "westward")}))
    assert np.isfinite(result["q"]) and result["q"] > 0, result
    return result


@pytest.mark.slow
@requires_gpu
def test_contraction_exchange_meets_hydraulics(tmp_path):
    """The contraction's exchange through the channel's middle, averaged over the quasi-steady window: at
    least :data:`FLOOR` of 1/4 W sqrt(g' H^3) at :data:`GATED_ROWS`, growing with the width, and (three
    cells wide and wider) the walls' fitted loss at most :data:`MAX_WALL_LOSS` row (CUDA or ``WOOF_OCEAN_S3_FULL=1``;
    elsewhere :data:`CHEAP_ROWS`)."""
    widths = REPORTED_ROWS + GATED_ROWS if _full() else CHEAP_ROWS
    ratios = {rows: _run(tmp_path, "contraction", rows)["ratio"] for rows in widths}
    print("contraction", ratios)
    assert all(ratios[rows] >= FLOOR for rows in GATED_ROWS if rows in ratios), ratios
    assert all(r <= CEILING for r in ratios.values()), ratios
    # growing with the width (the full run's widest pair, 0.015 apart on Metal, within :data:`ORDER_SLACK`)
    ordered = [ratios[rows] for rows in sorted(ratios)]
    slack = [0.0] * (len(ordered) - 2) + [ORDER_SLACK if _full() else 0.0]
    assert all(b > a - d for a, b, d in zip(ordered, ordered[1:], slack)), ratios
    if _full():
        # the fit over three cells and wider (one cell is a chain of single edges, not a channel)
        r_inf, delta = st.wall_loss({rows: r for rows, r in ratios.items() if rows >= 3})
        print("contraction R_inf", r_inf, "wall loss (rows)", delta)
        assert 0.0 < delta <= MAX_WALL_LOSS, (r_inf, delta)


@pytest.mark.slow
@requires_gpu
def test_sill_exchange_reported(tmp_path):
    """The sill's exchange (report-only): at least :data:`SILL_FLOOR` and at most :data:`CEILING` of the
    theory at :data:`SILL_ROWS` (CUDA or ``WOOF_OCEAN_S3_FULL=1``)."""
    if not _full():
        pytest.skip("the sill runs on CUDA (WOOF_OCEAN_S3_FULL=1 elsewhere)")
    ratios = {rows: _run(tmp_path, "sill", rows)["ratio"] for rows in SILL_ROWS}
    print("sill", ratios)
    assert all(SILL_FLOOR <= r <= CEILING for r in ratios.values()), ratios
