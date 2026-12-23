"""The parent's microphysics held under a two-way Kessler nest (woof.core.nest_held)."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from woof.config import RunConfig
from woof.core import nest_held


def _run(**over):
    base = dict(nx=24, ny=24, nz=10, dx=1000., dy=1000., ztop=10000., dt=3.,
                run_seconds=0., moist=True)
    return RunConfig(**{**base, **over})


def _child(gid, *, started=True, holds=True):
    node = SimpleNamespace(cfg=SimpleNamespace(grid_id=gid, run=_run(mp_physics=1, nested=True)),
                           _started=started)
    node.coupler = SimpleNamespace(child_node=node, registrations={"m": None},
                                   holds_parent_microphysics=holds)
    return node


@pytest.fixture
def bounds(monkeypatch):
    import woof.core.nest_interp as interp
    monkeypatch.setattr(interp, "feedback_parent_bounds",
                        lambda reg, spec_zone: (10, 15, 11, 16))


def test_every_started_two_way_child_holds_its_own_columns(bounds):
    parent = SimpleNamespace(state=SimpleNamespace(), children=[
        _child(2), _child(3), _child(4, started=False), _child(5, holds=False)])
    nest_held.bind(parent, feedback=True)
    held = getattr(parent.state, nest_held.ATTR)
    assert [label for label, _, _ in held] == ["nest2", "nest3"]
    assert held[0][1] == (Ellipsis, slice(11, 17), slice(10, 16))
    assert held[0][2] == (6, 6)
    nest_held.bind(parent, feedback=False)
    assert not hasattr(parent.state, nest_held.ATTR)


def test_tiles_take_their_part_of_the_window():
    held = (("nest2", (Ellipsis, slice(11, 17), slice(10, 16)), (6, 6)),)
    grid = np.zeros((40, 40), int)
    grid[held[0][1]] = 1
    for cj0 in (-2, 8, 14, 30):
        for ci0 in (-2, 9, 13):
            spec = SimpleNamespace(cj0=cj0, ci0=ci0, cny=12, cnx=10)
            tile = np.zeros((12, 10), int)
            for _, slc, extent in nest_held.tile_windows(held, spec):
                assert extent == (6, 6)
                tile[slc] = 1
            want = np.array([[grid[j, i] if 0 <= j < 40 and 0 <= i < 40 else 0
                              for i in range(ci0, ci0 + 10)] for j in range(cj0, cj0 + 12)])
            np.testing.assert_array_equal(tile, want)


def test_exact_mode_keeps_nothing_and_holds_nothing():
    from woof.core.microphysics_transition import feedback_kept_species
    parent, child = _run(mp_physics=8), _run(mp_physics=1, nested=True)
    on, off = (replace(child, nest_keeps_parent_ice=value) for value in (True, False))
    assert feedback_kept_species(parent, on) == ("qi", "qs", "qg", "ni")
    assert feedback_kept_species(parent, off) == ()
    dc = lambda run: SimpleNamespace(run=run, grid_id=2, parent_grid_ratio=3, partial_nest=None)
    root = SimpleNamespace(run=parent)
    assert nest_held.save_shapes(dc(off), root) == {}
    slots = nest_held.save_shapes(dc(on), root)
    assert slots["mp_ring_save_qg_nest2"] == (10 * 6 * 6,)
    assert slots["nest_held_rain_mark"] == (24, 24)
    assert not any("eff" in slot for slot in slots)


def test_a_checkpoint_classifies_what_the_hold_adds():
    from woof.io.restart import REBUILT_SCRATCH_PREFIXES, STATE_REBUILT_ATTRS
    assert {nest_held.ATTR, "_microphysics_transition_init_count"} <= STATE_REBUILT_ATTRS
    assert nest_held._MARK.startswith(REBUILT_SCRATCH_PREFIXES)


def test_a_wsm5_nest_keeps_what_it_lacks():
    from woof.core.microphysics_transition import PORTED_MP_PHYSICS, feedback_kept_species
    child = _run(mp_physics=4, nested=True, nest_keeps_parent_ice=True)
    kept = {mp: feedback_kept_species(_run(mp_physics=mp), child) for mp in PORTED_MP_PHYSICS}
    assert kept[8] == kept[6] == kept[28] == ("qg",)
    assert kept[4] == kept[1] == kept[13] == kept[50] == ()
    assert set(kept[10]) == {"qg", "ng"} and set(kept[9]) == {"qg", "qh", "ng", "nh"}
    assert set(kept[18]) == {"qg", "qh", "qng", "qnh", "qvolg", "qvolh"}
    for mp, names in kept.items():
        assert not {"qi", "qs", "qr"} & set(names), mp


def test_each_tile_buffer_is_priced_with_its_own_save_columns():
    parent = SimpleNamespace(grid_id=1, run=_run(mp_physics=8, nx=100, ny=100, nz=10))
    nest = SimpleNamespace(grid_id=2, parent_grid_ratio=3, run=_run(
        mp_physics=1, nested=True, nest_keeps_parent_ice=True, nx=120, ny=120, nz=10))
    whole = nest_held.save_shapes(nest, parent)
    side = 120 // 3 - 2 * nest.run.spec_zone
    for columns, held in ((400, 400), (10_000, side * side)):
        tile = nest_held.save_shapes(nest, parent, tile_columns=columns)
        assert tile["mp_ring_save_qg_nest2"] == (10 * held,)
        assert tile.keys() == whole.keys() - {nest_held._MARK}


# ------------------------------------------------------------------ on a card
def _tree(monkeypatch, *, steps=4, feedback=1, start=17, restart_s=0.0, n=48, mp=1, root_mp=8, **over):
    from tilestream import test_moving_nest as moving
    from tilestream import test_nest_executor as executor
    monkeypatch.setattr(executor, "I_PARENT_START", start)
    monkeypatch.setattr(executor, "J_PARENT_START", start)
    monkeypatch.setattr(executor, "PARENT_DT", 6.)
    pcfg = moving.parent_cfg(nx=n, ny=n, dt=6., run_seconds=6. * steps, mp_physics=root_mp, **over)
    ccfg = replace(moving.child_cfg(pcfg, nx=24, ny=24), mp_physics=mp, nest_keeps_parent_ice=True)
    bnd = moving.domain_boundaries(pcfg, seconds=21600.)
    state, geo = moving.build_parent(pcfg, boundaries=bnd)
    _supercool(state)
    exp = executor.experiment(pcfg, ccfg, steps=steps)
    if restart_s:
        exp = replace(exp, restart_interval_s=restart_s, domains=(replace(
            exp.domains[0], run=replace(pcfg, restart_interval_s=restart_s)),) + exp.domains[1:])
    model = executor.assemble(exp, state, geo.grid, feedback=feedback)
    if feedback:
        executor.initial_feedback(model)
    return SimpleNamespace(model=model, exp=exp, geo=geo, bnd=bnd, moving=moving)


def _supercool(state):
    """Rain, cloud and ice everywhere, so every process of the scheme runs."""
    state.qc[...] = 5e-4
    state.qr[...] = 1e-3
    for name, value in (("qi", 1e-5), ("qs", 3e-4), ("qg", 8e-4)):
        getattr(state, name)[...] = value
    for name in ("ni", "nr"):
        if getattr(state, name, None) is not None:
            getattr(state, name)[...] = 1e4


@pytest.mark.gpu
def test_the_scheme_leaves_a_held_column_alone_and_the_rest_unchanged(monkeypatch):
    import cupy as cp
    from woof.core import microphysics
    case = _tree(monkeypatch)
    root, cfg = case.model.root.state, case.model.root.cfg.run
    names = ("thp", "qv", "qc", "qr", "qi", "qs", "qg", "ni", "nr")
    start = {n: getattr(root, n).copy() for n in names}
    slots = lambda: {s: root.existing_scratch(s).copy() for s in
                     ("mp_rainnc", "mp_rainncv", "mp_snownc", "mp_graupelnc", "mp_cloudnc",
                      "mp_cloudncv")
                     if root.existing_scratch(s) is not None}

    def call(held):
        for n in names:
            getattr(root, n)[...] = start[n]
        for s in slots():
            root.existing_scratch(s)[...] = 2.0
        root.h_diabatic[...] = 7.0
        nest_held._publish(root, held)
        microphysics.apply(root, cfg, 6.0)
        return {**{n: getattr(root, n).copy() for n in names}, **slots(),
                "h_diabatic": root.h_diabatic.copy(), "effs": root.effs.copy()}

    call(())                                    # every slot exists from here
    free = call(())
    window = nest_held.window(case.model.node(2).coupler)
    held = call((window,))
    slc = window[1]
    inside = cp.zeros(root.qv.shape[1:], bool)
    inside[slc] = True
    assert int(inside.sum()) == 36
    for n, value in held.items():
        outside = cp.broadcast_to(~inside, value.shape)
        assert bool((value[outside] == free[n][outside]).all()), n
        was = start[n] if n in start else 0.0 if n in ("h_diabatic", "mp_cloudncv") else 2.0
        if n == "effs":                         # still diagnosed under the nest
            assert bool((value[slc] == free[n][slc]).all())
        elif n in start:
            assert bool((value[slc] == was[slc]).all()), n
            assert not bool((free[n][slc] == was[slc]).all()), n
        else:
            assert bool((value[slc] == was).all()), n


@pytest.mark.gpu
@pytest.mark.parametrize("root_mp", (6, 9, 10, 16))
def test_a_wsm5_nest_holds_other_graupel_parents(monkeypatch, root_mp):
    import cupy as cp
    from woof.core import microphysics
    from woof.core.microphysics_transition import feedback_kept_species
    from woof.core.model import execute_experiment
    case = _tree(monkeypatch, steps=2, mp=4, root_mp=root_mp)
    root, leaf = case.model.root, case.model.node(2)
    kept = feedback_kept_species(root.cfg.run, leaf.cfg.run)
    assert "qg" in kept and leaf.coupler.holds_parent_microphysics
    assert float(root.state.qg.min()) > 0           # through the start feedback
    nest_held.bind(root, feedback=True)
    names = [n for n in ("thp", "qv", "qc", "qr", "qi", "qs") + kept
             if getattr(root.state, n, None) is not None]
    was = {n: getattr(root.state, n).copy() for n in names}
    microphysics.apply(root.state, root.cfg.run, 6.0)
    slc = nest_held.window(leaf.coupler)[1]
    for n in names:
        now = getattr(root.state, n)
        assert bool((now[slc] == was[n][slc]).all()), n
    assert not bool((root.state.qr == was["qr"]).all())
    if root_mp == 9:        # Milbrandt-Yau rains out this soup, with or without a hold
        return
    execute_experiment(case.model, experiment=case.exp, pool_trim_per_period=False)
    assert float(root.state.qg[slc].max()) > 0
    assert all(bool(cp.isfinite(getattr(root.state, n)).all()) for n in names)


@pytest.mark.gpu
@pytest.mark.parametrize("mp", (1, 4))
def test_the_parents_rain_under_the_nest_is_the_nests(monkeypatch, mp):
    import cupy as cp
    from woof.core.model import execute_experiment
    from woof.core.nest_interp import copy_fcn
    case = _tree(monkeypatch, mp=mp)
    leaf, root = case.model.node(2), case.model.root.state
    leaf.state.qr[...] = 2e-3
    if mp == 4:
        leaf.state.qs[...] = 2e-3
    totals, snows = [], []

    def nests_mean(slot, slc):
        mean = cp.zeros(root.qv.shape[1:], cp.float32)
        copy_fcn(mean, leaf.state.existing_scratch(slot),
                 leaf.coupler.registrations["m"], spec_zone=leaf.cfg.run.spec_zone)
        return mean[slc]

    finalize = leaf.coupler.feedback_finalize

    def after(node, **kwargs):
        finalize(node, **kwargs)
        slc = nest_held.window(leaf.coupler)[1]
        mean = nests_mean("mp_rainnc", slc)
        assert bool((root.existing_scratch("mp_rainnc")[slc] == mean).all())
        totals.append((mean.get(), root.existing_scratch("mp_rainncv")[slc].get()))
        part = {name: root.existing_scratch(name)[slc]
                for name in ("mp_snowncv", "mp_graupelncv", "mp_sr")}
        assert not bool(part["mp_graupelncv"].any())
        assert 0 <= float(part["mp_sr"].min()) and float(part["mp_sr"].max()) <= 1
        if mp == 4:
            snows.append((nests_mean("mp_snownc", slc).get(), part["mp_snowncv"].get()))
        else:                                   # Kessler has none
            assert not bool(part["mp_snowncv"].any())

    leaf.coupler.feedback_finalize = after
    execute_experiment(case.model, experiment=case.exp, pool_trim_per_period=False)
    assert len(totals) == 4 and totals[-1][0].max() > 0
    assert mp == 1 or snows[-1][0].max() > 0
    for series in (totals, snows):              # the per-step amounts sum to the total
        previous = 0.0
        for total, step in series:
            np.testing.assert_allclose(step, total - previous, atol=2e-6 + 1e-6 * total.max())
            previous = total


@pytest.mark.gpu
@pytest.mark.parametrize("start", (40, 9))     # whole in every tile; cut by the second
def test_a_streamed_parent_is_bit_identical(monkeypatch, start):
    from tilestream.test_moving_nest import carrier_digest, stream_parent
    from woof.core.model import execute_experiment
    seen = []
    for streamed in (False, True):
        case = _tree(monkeypatch, start=start, n=96)
        steppers = (stream_parent(case.model, case.geo, case.bnd, store="host", tile=48)
                    if streamed else {})
        execute_experiment(case.model, steppers=steppers, validate_state=True,
                           pool_trim_per_period=False)
        source = steppers[1].store if streamed else case.model.root.state
        seen.append((carrier_digest(source), carrier_digest(case.model.node(2).state)))
    for (_, want), (_, got) in zip(*seen):
        assert sorted(n for n in want if want[n] != got.get(n)) == []


@pytest.mark.gpu
def test_a_moved_nests_rain_is_read_once(monkeypatch):
    """The parent's surface reads a delivery in its next step: the columns
    the nest leaves read it at the move, and those it covers read nothing
    again."""
    case = _tree(monkeypatch)
    leaf, root = case.model.node(2), case.model.root.state
    from woof.core import microphysics
    microphysics.apply(root, case.model.root.cfg.run, 6.0)
    rain, pending = root.existing_scratch("mp_rainncv"), root.physics._pending_rainbl
    rain[...], pending[...] = 3.0, 0.0
    import cupy as cp
    snow = root.existing_scratch("mp_snowncv")
    fallen = root.physics.fields.setdefault("surface_snowncv", cp.zeros_like(pending))
    snow[...], fallen[...] = 1.0, 0.0
    before = nest_held.window(leaf.coupler)[1]
    leaf.cfg = replace(leaf.cfg, i_parent_start=leaf.cfg.i_parent_start + 2)
    leaf.coupler.remember_rain_window()
    leaf.coupler.relocate()
    after = nest_held.window(leaf.coupler)[1]
    assert (after[2].start, after[2].stop) == (before[2].start + 2, before[2].stop + 2)
    was, now = np.zeros(rain.shape, bool), np.zeros(rain.shape, bool)
    was[before], now[after] = True, True
    np.testing.assert_array_equal(pending.get(), np.where(was & ~now, 3.0, 0.0))
    np.testing.assert_array_equal(rain.get(), np.where(now & ~was, 0.0, 3.0))
    np.testing.assert_array_equal(fallen.get(), np.where(was & ~now, 1.0, 0.0))
    # A checkpoint's rebuild is no move: nothing is read or cleared.
    pending[...] = 0.0
    leaf.coupler.relocate()
    assert not bool(pending.any())
    # The parent moves under the nest: its rain moved with the ground, the
    # nest's window did not.
    def ground(shift):
        mask = np.zeros(rain.shape, bool)
        mask[after[1], slice(after[2].start - shift, after[2].stop - shift)] = True
        return mask
    rain[...] = 3.0
    nest_held.ride_along(leaf.coupler, 2, 0)
    leaf.coupler.relocate()
    old = ground(2)
    np.testing.assert_array_equal(pending.get(), np.where(old & ~now, 3.0, 0.0))
    np.testing.assert_array_equal(rain.get(), np.where(now & ~old, 0.0, 3.0))
    # A nest that ends hands over its last delivery.
    rain[...], pending[...], snow[...], fallen[...] = 3.0, 0.0, 1.0, 0.0
    nest_held.retire(leaf.coupler)
    np.testing.assert_array_equal(fallen.get(), np.where(now, 1.0, 0.0))
    np.testing.assert_array_equal(pending.get(), np.where(now, 3.0, 0.0))
    np.testing.assert_array_equal(rain.get(), np.where(now, 0.0, 3.0))
    rain[...], pending[...] = 3.0, 0.0
    # A step without the scheme still reads the nest's delivery.
    nest_held.bind(case.model.root, feedback=True)
    nest_held.read_skipped(root)
    np.testing.assert_array_equal(pending.get(), np.where(now, 3.0, 0.0))


@pytest.mark.gpu
@pytest.mark.parametrize("mp", (1, 4))
def test_exact_modes_key_writes_the_nests_zero_ice(monkeypatch, mp):
    from woof.core.nest import NestCoupler
    case = _tree(monkeypatch, mp=mp)
    leaf, root = case.model.node(2), case.model.root.state
    leaf.cfg = replace(leaf.cfg, run=replace(leaf.cfg.run, nest_keeps_parent_ice=False))
    leaf.coupler = NestCoupler(leaf, feedback=1)
    assert not leaf.coupler.holds_parent_microphysics
    from tilestream.test_nest_executor import initial_feedback
    assert float(root.qg.min()) > 0
    initial_feedback(case.model)
    assert float(root.qg.min()) == 0.0
    nest_held.bind(case.model.root, feedback=True)
    assert not hasattr(root, nest_held.ATTR)


@pytest.mark.gpu
@pytest.mark.parametrize("mp", (1, 4))
def test_a_resumed_tree_is_the_continuous_one(monkeypatch, tmp_path, mp):
    from test_partial_nest_restart import _members
    from test_partial_nest_restart import _run as run
    from woof.io.restart import restore_tree_restart
    whole = run(_tree(monkeypatch, restart_s=12.0, mp=mp).model, tmp_path / "whole")
    model = _tree(monkeypatch, restart_s=12.0, mp=mp).model
    restore_tree_restart(whole[12.0], model)
    resumed = run(model, tmp_path / "resumed")
    want, got = _members(whole[24.0]), _members(resumed[24.0])
    assert want.keys() == got.keys() == {1, 2}
    for gid in want:
        assert sorted(want[gid]) == sorted(got[gid])
        for key in want[gid]:
            np.testing.assert_array_equal(want[gid][key], got[gid][key], err_msg=f"d{gid:02d} {key}")
