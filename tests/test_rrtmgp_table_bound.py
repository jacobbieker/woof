"""GFS's bound of the radiation column to the RRTMGP gas tables' range (GFS_rrtmgp_pre.F90 lines 236-261).

THE BREAKAGE THIS PREVENTS (1 Dec 2026, 60 km x1.163842, 127 layers to 79.3 km, GFS 2024-05-21 00Z): the first
radiation call stopped the forecast with "play range [0.630883455, 103442.031] Pa is outside allowed range
[1.00518357, 109663.316] Pa": the cold polar mesosphere puts the top layer of some columns under the tables' lowest
reference pressure.  GFS radiates such a layer at that pressure; so do we now.  Inside the range nothing moves: every
column that ran before is radiated word for word as before.
"""
import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from woof.core.rrtmgp import DTYPE, _bound_to_gas_tables, _gas_table_bounds, load_gas_tables  # noqa: E402


def test_inside_the_tables_nothing_moves_and_outside_lands_on_the_edge():
    tables = (load_gas_tables("lw"), load_gas_tables("sw"))
    pmin, pmax, tmin, tmax = _gas_table_bounds(tables)
    assert float(pmin) >= max(float(np.min(t.press_ref)) for t in tables)
    assert float(pmin) == pytest.approx(1.005183574463, rel=1e-6)
    rng = np.random.default_rng(7)
    play = rng.uniform(float(pmin), float(pmax), (64, 127)).astype(DTYPE)
    tlay = rng.uniform(float(tmin), float(tmax), (64, 127)).astype(DTYPE)
    p2, t2 = _bound_to_gas_tables(cp.asarray(play), cp.asarray(tlay), tables)
    assert cp.asnumpy(p2).tobytes() == play.tobytes()
    assert cp.asnumpy(t2).tobytes() == tlay.tobytes()
    play[:, -1] = np.float32(0.630883455)
    tlay[:, -1] = np.float32(150.0)
    p3, t3 = _bound_to_gas_tables(cp.asarray(play), cp.asarray(tlay), tables)
    p3, t3 = cp.asnumpy(p3), cp.asnumpy(t3)
    assert np.all(p3[:, -1] == pmin) and np.all(t3[:, -1] == tmin)
    assert p3[:, :-1].tobytes() == play[:, :-1].tobytes()
    # the edge is inside the float64 range the validator applies
    assert float(p3.min()) >= max(float(np.min(t.press_ref)) for t in tables)
    assert float(t3.min()) >= max(float(np.min(t.temp_ref)) for t in tables)


def test_no_tables_is_the_identity():
    play = cp.asarray(np.array([[0.5, 2.0]], dtype=DTYPE))
    assert _bound_to_gas_tables(play, None, (None, None))[0] is play


def test_the_top_interfaces_keep_positive_mass_and_lower_lids_keep_their_words():
    from woof.core.rrtmgp import RRTMGP_TOA_PRESSURE_PA, TOP_LADDER_INTERFACES, _bound_top_interfaces
    # a cold polar column of the 79.3 km grid: the top three interfaces above 1 Pa
    cold = np.array([[2.0e3, 300.0, 40.0, 9.0, 4.0, 2.2, 1.4, 0.9, 0.5]], dtype=DTYPE)
    cold[:, -1] = np.maximum(cold[:, -1], DTYPE(RRTMGP_TOA_PRESSURE_PA))
    out = cp.asnumpy(_bound_top_interfaces(cp.asarray(cold.copy())))
    assert np.all(np.diff(out[0]) < 0)            # strictly ordered: every layer keeps a positive mass
    assert out[0, -1] == DTYPE(RRTMGP_TOA_PRESSURE_PA)
    # a 66 km lid (l127-v3) and a 30 km lid: every interface already below the ladder keeps its word
    for top in (7.0, 1000.0):
        column = (top * 1.3 ** np.arange(40)[::-1]).astype(DTYPE)[None, :]
        assert cp.asnumpy(_bound_top_interfaces(cp.asarray(column.copy()))).tobytes() == column.tobytes()
    assert TOP_LADDER_INTERFACES == 9


def test_the_ladder_is_uploaded_once_and_a_captured_firing_replays_it_word_for_word():
    """Breakage this prevents: the ladder was uploaded on every radiation firing, so a firing inside a captured step
    raised "the current stream is capturing, so H2D transfers are disallowed" and no radiation-due step was captured
    (R6, 2 Dec 2026: tests/test_rrtmgp_night.py fused workspace rows, tilestream/test_graphcap.py radiation step)."""
    from woof.core.rrtmgp import (RRTMGP_TOA_PRESSURE_PA, TOP_LADDER_INTERFACES, TOP_LADDER_RATIO,
                                   _bound_top_interfaces, _top_ladder_device)
    # every suffix is the ladder the per-firing upload built for that many interfaces, word for word
    for n in range(1, TOP_LADDER_INTERFACES + 1):
        built = (np.float64(RRTMGP_TOA_PRESSURE_PA)
                 * np.float64(TOP_LADDER_RATIO) ** np.arange(n - 1, -1, -1)).astype(DTYPE)
        assert cp.asnumpy(_top_ladder_device()[-n:]).tobytes() == built.tobytes()
    cold = np.array([[2.0e3, 300.0, 40.0, 9.0, 4.0, 2.2, 1.4, 0.9, 0.5],
                     [2.0e3, 300.0, 40.0, 20.0, 15.0, 11.0, 9.0, 8.0, 7.0]], dtype=DTYPE)
    eager = cp.asnumpy(_bound_top_interfaces(cp.asarray(cold)))
    plev = cp.asarray(cold)
    stream = cp.cuda.Stream(non_blocking=True)
    cp.cuda.get_current_stream().synchronize()
    with stream:
        stream.begin_capture()
        _bound_top_interfaces(plev)
        graph = stream.end_capture()
        graph.launch(stream)
    stream.synchronize()
    assert cp.asnumpy(plev).tobytes() == eager.tobytes()


def test_the_ladder_kernel_matches_the_array_formula_word_for_word():
    """The raise is one launch (so a captured step replays it on Metal); it must equal max(plev, ladder) on the top
    interfaces, NaN kept, every lower interface untouched."""
    from woof.core.rrtmgp import TOP_LADDER_INTERFACES, _bound_top_interfaces, _top_ladder_device
    rng = np.random.default_rng(11)
    col = rng.uniform(0.2, 3.0e3, (37, 20)).astype(DTYPE)
    col[3, -2] = np.nan
    col[5, -1] = _top_ladder_device().get()[-1] if hasattr(_top_ladder_device(), "get") else 0.0
    n = TOP_LADDER_INTERFACES
    ladder = cp.asnumpy(_top_ladder_device())
    want = col.copy()
    want[:, -n:] = np.where(np.isnan(want[:, -n:]) | (want[:, -n:] >= ladder[-n:]), want[:, -n:], ladder[-n:])
    got = cp.asnumpy(_bound_top_interfaces(cp.asarray(col.copy())))
    assert got.tobytes() == want.tobytes()


def test_the_radiation_bounds_replay_inside_a_graph_capture_word_for_word():
    """Breakage this prevents (FU-9, 7 Dec 2026): ``plev[:, -1] = cp.maximum(...)`` and ``_bound_to_gas_tables``
    returned new arrays, which the Metal facade cannot record, so no captured radiation step could contain them.  The
    clamp is now the ladder launch alone (its last word is the TOA pressure) and the table bound writes ``out=``
    buffers; both must replay the eager words, NaN and the clamped edges included."""
    from types import SimpleNamespace

    from woof.core import rrtmgp as rr
    tables = (load_gas_tables("lw"), load_gas_tables("sw"))
    pmin, _, tmin, tmax = _gas_table_bounds(tables)
    rng = np.random.default_rng(3)
    ncol, nlev = 21, 30
    plev = np.sort(rng.uniform(0.2, 1.0e5, (ncol, nlev + 1)), axis=1)[:, ::-1].astype(DTYPE)
    plev[:, -1] = rng.uniform(0.0, 3.0, ncol).astype(DTYPE)
    plev[4, -1] = np.nan
    play = rng.uniform(0.3, 9.0e4, (ncol, nlev)).astype(DTYPE)
    tlay = rng.uniform(120.0, 340.0, (ncol, nlev)).astype(DTYPE)
    # the removed clamp was a no-op over the ladder launch: the same words either way
    clamped = plev.copy()
    clamped[:, -1] = np.where(np.isnan(clamped[:, -1]), clamped[:, -1],
                              np.maximum(clamped[:, -1], DTYPE(rr.RRTMGP_TOA_PRESSURE_PA)))
    assert (cp.asnumpy(rr._bound_top_interfaces(cp.asarray(clamped.copy()))).tobytes()
            == cp.asnumpy(rr._bound_top_interfaces(cp.asarray(plev.copy()))).tobytes())
    want_p, want_t = (cp.asnumpy(a) for a in _bound_to_gas_tables(cp.asarray(play), cp.asarray(tlay), tables))
    want_l = cp.asnumpy(rr._bound_top_interfaces(cp.asarray(plev.copy())))
    d_plev, d_play, d_tlay = cp.asarray(plev.copy()), cp.asarray(play), cp.asarray(tlay)
    holder = SimpleNamespace()
    out = rr.RRTMGPRadiation._gas_bound_out(holder, "play", d_play, d_tlay, force=True)
    stream = cp.cuda.Stream(non_blocking=True)
    cp.cuda.get_current_stream().synchronize()
    with stream:
        stream.begin_capture()
        got_out = rr.RRTMGPRadiation._gas_bound_out(holder, "play", d_play, d_tlay)
        assert got_out[0] is out[0] and got_out[1] is out[1]
        rr._bound_top_interfaces(d_plev)
        _bound_to_gas_tables(d_play, d_tlay, tables, out=got_out)
        graph = stream.end_capture()
        graph.launch(stream)
    stream.synchronize()
    assert cp.asnumpy(d_plev).tobytes() == want_l.tobytes()
    assert cp.asnumpy(out[0]).tobytes() == want_p.tobytes()
    assert cp.asnumpy(out[1]).tobytes() == want_t.tobytes()
    assert np.all(want_p[:, -1] >= pmin) and np.all(want_t <= tmax) and np.all(want_t >= tmin)
    # a replay reads the buffers' current inputs again
    d_play[...] = cp.asarray(play[::-1].copy())
    with stream:
        graph.launch(stream)
    stream.synchronize()
    assert cp.asnumpy(out[0]).tobytes() == np.maximum(play[::-1], pmin).tobytes()
