"""Partial-depth nest: a resumed band is the continuous band, word for word.

A tree with bands (one band, a chain, map factors, moist physics with
radiation on the extended column, the urban LES leaf with TKE and
buildings) runs through ``execute_experiment`` and writes a tree checkpoint
at two root step boundaries (woof.io.restart.write_tree_restart).  A fresh
build restored from the first and run on to the second must write the same
second checkpoint: every array of every domain's member, state, physics
carriers and held radiation included (partial_nest_run.py, "Restart").
"""

import dataclasses
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from conftest import requires_gpu


def _skip_strict():
    from woof import wrf_exact
    if wrf_exact.ENABLED:
        pytest.skip("the partial-depth nest runs in the default build only (refused by name)")


@pytest.fixture(autouse=True)
def _unstable_schemes_run(monkeypatch):
    """A scheme refused for a runaway (UNSTABLE) keeps its resume test."""
    from woof.core import partial_nest_fall
    monkeypatch.setattr(partial_nest_fall, "UNSTABLE", {})


def _map_factor(x, y):
    return 1.0 + 0.02 * np.sin(np.asarray(x) / 6.0e4) * np.cos(np.asarray(y) / 3.0e4)


def _tree(nests, *, name, seconds, restart_s, time_step, fract=(0, 1)):
    """The idealized tree execute_experiment steps, over an already coupled
    chain of bands (coarse to fine), or over bands of the root side by side."""
    from woof.core.partial_nest_run import PartialNestCoupler, chain_experiment
    from woof.verify.cases.nest_ideal_common import assemble_idealized_tree
    exp = chain_experiment(nests[0].pcfg, [(n.band, n.ccfg) for n in nests],
                           run_seconds=seconds, time_step=time_step, time_step_fract=fract)
    root = dataclasses.replace(exp.domains[0], run=dataclasses.replace(
        exp.domains[0].run, restart_interval_s=restart_s))
    bands = tuple(dataclasses.replace(dc, parent_id=1) if nest.parent is nests[0].parent else dc
                  for dc, nest in zip(exp.domains[1:], nests))
    exp = dataclasses.replace(exp, name=name, restart_interval_s=restart_s, domains=(root,) + bands)
    by_id = {n + 2: nest for n, nest in enumerate(nests)}
    model = assemble_idealized_tree(
        exp, nests[0].parent, grids=[SimpleNamespace()] * len(exp.domains),
        child_initializer=lambda dc, parent: SimpleNamespace(state=by_id[dc.grid_id].child),
        coupler_factory=lambda node: PartialNestCoupler(
            by_id[node.cfg.grid_id], node=node),
        domain_preparer=lambda *a: None)
    model._partial_nests = by_id
    return model


def _run(model, directory):
    from datetime import timedelta
    from woof.core.model import execute_experiment
    from woof.io.restart import write_tree_restart
    written = {}

    def restart(tree, ticks):
        clock = tree.schedule.clock
        written[ticks / clock.tick_den] = write_tree_restart(
            directory, tree, clock.start_time + timedelta(seconds=ticks / clock.tick_den))

    execute_experiment(model, restart_handler=restart, validate_state=False,
                       pool_trim_per_period=False)
    return written


def _members(root_path):
    from woof.io.restart import tree_restart_members
    out = {}
    for gid, path in tree_restart_members(root_path).items():
        with np.load(Path(path), allow_pickle=False) as data:
            out[gid] = {key: data[key].copy() for key in data.files if "header" not in key}
    return out


def _chain(case, **kw):
    from woof.verify.partial_nest_envelope import build_chain
    return lambda directory: build_chain(case, **kw)[0]


def _urban(directory, **kw):
    """The urban LES band with its buildings read from obstacle_file, as a
    checkpointed run needs them (a checkpoint binds the product's bytes)."""
    from woof.core import obstacles
    from woof.static.buildings import write_product
    from woof.verify.partial_nest_envelope import build_urban_les, urban_morphology
    nest = build_urban_les(**kw)[0]
    band, dx = nest.band, nest.pcfg.dx
    origins = {"root": (0.0, 0.0), "band": ((band.i_parent_start - 1) * dx,
                                            (band.j_parent_start - 1) * dx)}
    configs = {}
    for name, state, cfg in (("root", nest.parent, nest.pcfg), ("band", nest.child, nest.ccfg)):
        path = directory / f"buildings-{name}.nc"
        if not path.exists():
            write_product(path, urban_morphology(cfg.nx, cfg.ny, cfg.dx, *origins[name]))
        configs[name] = dataclasses.replace(cfg, obstacle_file=str(path))
        assert obstacles.attach(state, configs[name]) is not None
    nest.pcfg, nest.ccfg = configs["root"], configs["band"]
    return (nest,)


def _falling(directory, child_mp, parent_mp=8):
    from test_partial_nest_fall import falling_band
    nest = falling_band(parent_mp, child_mp, carry_fallout=True,
                        build=lambda **kw: _urban(directory, **kw))
    assert nest.fall is not None
    return (nest,)


def _owing(directory, bands=1):
    """Thompson bands whose parent takes back what they lift (balance_water), with cells
    in debt from the start; two of them stand side by side under one parent."""
    from woof.core.partial_nest_run import PartialNest
    from woof.verify.partial_nest_envelope import _attach_child_physics, build_chain
    physics = dict(feedback=1, balance_water=True)
    nests = [build_chain("moist_bubble", band_overrides=dict(physics, **o))[0][0]
             for o in (({},) if bands == 1 else (dict(i_parent_start=6, nx=54), dict(i_parent_start=34, nx=54)))]
    if bands == 2:
        first, second = nests
        nests[1] = PartialNest(first.parent, first.pcfg, second.coord, second.child, second.ccfg, second.band)
        _attach_child_physics(nests[1])
    for nest in nests:
        owed, m = nest.balance.debt(), nest.species.index("qv")
        for i in range(owed.shape[2]):                  # some of it is soon paid, some is not
            owed[m, :, i] = -4.0 * i
    return tuple(nests)


CASES = {
    # name: (builder, seconds, restart interval, time_step, fraction)
    "one_band": (_chain("gravity_wave"), 72.0, 36.0, 12, (0, 1)),
    "one_way_map_factors": (_chain("gravity_wave", band_overrides={"feedback": 0},
                                   map_factor=_map_factor), 72.0, 36.0, 12, (0, 1)),
    "chain": (_chain("chain_gravity_wave"), 144.0, 72.0, 36, (0, 1)),
    # radt = 1 min: the checkpoint at 36 s holds the t = 0 heating, and the
    # resumed leg calls the radiation on its own extended column.
    "moist_radiation": (_chain("moist_bubble"), 72.0, 36.0, 12, (0, 1)),
    "urban_les": (_urban, 6.0, 3.0, 0, (3, 10)),
    # Kessler under Thompson, two-way (mixed_scheme_feedback).
    "urban_les_mixed": (lambda directory: _urban(
        directory, physics=dict(moist=True, moist_cq=True, mp_physics=8),
        child_physics=dict(mp_physics=1), band_overrides=dict(feedback=1)),
        6.0, 3.0, 0, (3, 10)),
    # Water owed at the interface (balance_water), part of it unpaid at the checkpoint.
    "owing": (_owing, 72.0, 36.0, 12, (0, 1)),
    "owing_side_by_side": (lambda directory: _owing(directory, bands=2), 72.0, 36.0, 12, (0, 1)),
    # Rain and ice falling through the interface (carry_fallout).
    "falling": (lambda directory: _falling(directory, 8), 6.0, 3.0, 0, (3, 10)),
    "falling_mixed": (lambda directory: _falling(directory, 1), 6.0, 3.0, 0, (3, 10)),
    "falling_wdm5": (lambda directory: _falling(directory, 14, 14), 6.0, 3.0, 0, (3, 10)),
    "falling_wdm6": (lambda directory: _falling(directory, 16, 16), 6.0, 3.0, 0, (3, 10)),
    "falling_wdm7": (lambda directory: _falling(directory, 26, 26), 6.0, 3.0, 0, (3, 10)),
    "falling_wsm6": (lambda directory: _falling(directory, 6, 6), 6.0, 3.0, 0, (3, 10)),
    "falling_lin": (lambda directory: _falling(directory, 2, 2), 6.0, 3.0, 0, (3, 10)),
    "falling_goddard": (lambda directory: _falling(directory, 7, 7), 6.0, 3.0, 0, (3, 10)),
    "falling_sbu_ylin": (lambda directory: _falling(directory, 13, 13), 6.0, 3.0, 0, (3, 10)),
    "falling_goddard_3ice": (lambda directory: _falling(directory, 97, 97), 6.0, 3.0, 0, (3, 10)),
    "falling_milbrandt": (lambda directory: _falling(directory, 9, 9), 6.0, 3.0, 0, (3, 10)),
    "falling_nssl": (lambda directory: _falling(directory, 18, 18), 6.0, 3.0, 0, (3, 10)),
    "falling_wsm3": (lambda directory: _falling(directory, 3, 3), 6.0, 3.0, 0, (3, 10)),
    "falling_wsm5": (lambda directory: _falling(directory, 4, 4), 6.0, 3.0, 0, (3, 10)),
    "falling_wsm7": (lambda directory: _falling(directory, 24, 24), 6.0, 3.0, 0, (3, 10)),
    "falling_morrison": (lambda directory: _falling(directory, 10, 10), 6.0, 3.0, 0, (3, 10)),
    "falling_aerosol": (lambda directory: _falling(directory, 28, 28), 6.0, 3.0, 0, (3, 10)),
}


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("name", sorted(CASES))
def test_a_resumed_band_is_the_continuous_band(name, tmp_path):
    _skip_strict()
    from woof.io.restart import read_restart_header, restore_tree_restart
    build, seconds, interval, time_step, fract = CASES[name]
    options = dict(name=name, seconds=seconds, restart_s=interval, time_step=time_step,
                   fract=fract)
    whole = _run(_tree(build(tmp_path), **options), tmp_path / "whole")
    assert {interval, seconds} <= set(whole)
    nests = build(tmp_path)
    model = _tree(nests, **options)
    info = restore_tree_restart(whole[interval], model)
    assert info.elapsed_ticks == interval * info.tick_den
    for nest in nests:
        assert nest.parent_clock is None
    resumed = _run(model, tmp_path / "resumed")
    want, got = _members(whole[seconds]), _members(resumed[seconds])
    first = _members(whole[interval])
    assert set(want) == set(got) == set(range(1, len(nests) + 2))
    for gid in range(2, len(nests) + 2) if name.startswith("owing") else ():
        owed = first[gid]["scratch/band_water_debt"]
        assert owed.min() < 0.0 and not np.array_equal(owed, want[gid]["scratch/band_water_debt"])
    for gid in want:
        assert set(want[gid]) == set(got[gid]), gid
        for key, value in want[gid].items():
            assert got[gid][key].tobytes() == value.tobytes(), f"d{gid:02d} {key}"
        # The leg moved the state it is judged on.
        assert (want[gid]["state/w"] != first[gid]["state/w"]).any()
        if gid > 1:
            assert (read_restart_header(whole[seconds])["domain_ids"]
                    == list(range(1, len(nests) + 2)))
            assert want[gid]["state/thp"].shape[0] == nests[gid - 2].k
    for gid in range(2, len(nests) + 2):
        receipt = model.node(gid).coupler.transition_receipt()
        assert receipt["current_process_coverage_complete"], gid
        assert receipt["force_count_matches_parent_steps"], gid
        assert (receipt.get("interface_water_owed", {}).get("qv", 0.0) > 0.0) is name.startswith("owing")


@requires_gpu
@pytest.mark.gpu
def test_a_restore_forgets_the_abandoned_forcing(tmp_path):
    """A leg rolled back in place (a restore into a tree that has already
    stepped) steps its band only after a new FORCE, and repeats the words."""
    _skip_strict()
    from woof.core.partial_nest import PartialNestRefused
    from woof.core.partial_nest_run import ChildTop
    from woof.io.restart import restore_tree_restart
    build, seconds, interval, time_step, fract = CASES["one_band"]
    nests = build(tmp_path)
    model = _tree(nests, name="roll", seconds=seconds, restart_s=interval,
                  time_step=time_step, fract=fract)
    whole = _run(model, tmp_path / "whole")
    coupler = model.node(2).coupler
    assert coupler.valid and nests[0].parent_clock is not None
    restore_tree_restart(whole[interval], model)
    assert not coupler.valid and coupler.force_count == 0
    with pytest.raises(PartialNestRefused, match="after a FORCE"):
        ChildTop(nests[0], model.node(2).clock)
    again = _run(model, tmp_path / "again")
    want, got = _members(whole[seconds]), _members(again[seconds])
    for gid in want:
        for key, value in want[gid].items():
            assert got[gid][key].tobytes() == value.tobytes(), f"d{gid:02d} {key}"


@requires_gpu
@pytest.mark.gpu
def test_a_band_resumed_at_its_stop_tick_writes_its_receipt(tmp_path):
    """``--restart`` from the last checkpoint has nothing left to integrate;
    the route still publishes the transition receipt."""
    _skip_strict()
    from woof.io.restart import restore_tree_restart
    from woof.runtime import _write_microphysics_transition_receipt
    build, seconds, interval, time_step, fract = CASES["one_band"]
    options = dict(name="stop", seconds=seconds, restart_s=interval,
                   time_step=time_step, fract=fract)
    whole = _run(_tree(build(tmp_path), **options), tmp_path / "whole")
    model = _tree(build(tmp_path), **options)
    restore_tree_restart(whole[seconds], model)
    edge = model.node(2).coupler.transition_receipt()
    assert edge["process_force_count"] == 0 and edge["current_process_coverage_complete"]
    path, _, _ = _write_microphysics_transition_receipt(
        tmp_path, model, SimpleNamespace(name="stop"), resumed=True)
    assert path.is_file()


def test_a_bands_history_carries_its_own_vertical_words():
    """Each frame's DNW, C1H, ... have the band's levels (the route hands the
    writers the truncated coordinate; the root's stopped the first frame)."""
    import inspect
    from woof import prepared_domain_tree_forecast as route
    from woof.core.partial_nest import truncated_vertical_coord
    from woof.io.history_layout import vertical_history_fields
    from test_partial_nest_d4 import _coord
    root = _coord()
    whole = vertical_history_fields(root)
    band = vertical_history_fields(truncated_vertical_coord(root, 21))
    for name in ("DNW", "RDNW", "DN", "RDN", "FNM", "FNP", "C1H", "C2H", "C3H", "C4H"):
        assert whole[name].shape == (30,) and band[name].shape == (21,), name
    for name in ("C1F", "C2F", "C3F", "C4F"):
        assert band[name].shape == (22,), name
    np.testing.assert_array_equal(band["DNW"], whole["DNW"][:21])
    assert ("coord=truncated_vertical_coord(root_coord, nest.k)"
            in inspect.getsource(route.run_prepared_tree))


def test_the_prepared_tree_writes_and_resumes_band_checkpoints():
    """The route (run_prepared_tree) neither skips a band tree's checkpoint
    nor refuses its --restart; a WRF restart file stays refused by name."""
    import ast
    import inspect
    from woof import prepared_domain_tree_forecast as route
    tree = ast.parse(inspect.getsource(route))
    functions = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    handler = ast.dump(functions["restart_handler"])
    assert "_partial_nests" not in handler and "write_tree_restart" in handler
    realize = functions["_realize_prepared_partial_nests"]
    assert "restart" not in {n.id for n in ast.walk(realize) if isinstance(n, ast.Name)}
    assert "warm_start_clocks" in ast.dump(realize)
