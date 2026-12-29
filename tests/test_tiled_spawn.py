"""A nest born mid-run that streams: built window by window into a host store."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

import test_nest_spawn_init as micro

pytestmark = pytest.mark.gpu


def _gpu_parent(exp):
    import cupy as cp
    from woof.core.state import DomainState
    from woof.ingest.nest_init import ParentInitView

    host, _ = micro._live_parent(exp)
    state = DomainState(exp.root.run)
    for name, value in vars(host.state).items():
        if isinstance(value, np.ndarray):
            setattr(state, name, cp.asarray(value) if value.ndim else value)
        elif name != "_host_setup_state" and isinstance(value, (bool, int, float, str, np.generic)):
            setattr(state, name, value)
    return ParentInitView(cfg=exp.root, grid=host.grid, state=state)


class _Preparer:
    def __init__(self):
        self.prepared_by_grid_id, self.windows = {}, []

    def prepare(self, initialized, child_dc, parent_node, **kwargs):
        self.windows.append(kwargs["window"])
        return {}

    def publish(self, initialized, child_dc, parent_node):
        self.prepared_by_grid_id[child_dc.grid_id] = SimpleNamespace()


def test_the_store_holds_the_resident_newborns_words(monkeypatch):
    import cupy as cp
    from woof.core import streaming
    from woof.core.uh_diag import follow_window_slot
    from woof.ingest.nest_spawn_init import spawn_child_from_parent
    from woof.ingest.tiled_spawn import materialize_tiled_spawn

    monkeypatch.setattr(micro, "NZ", 10)  # a store needs more levels than Noah-MP's 7 layers
    exp = micro._experiment()
    child_dc = exp.domains[1]
    cfg = child_dc.run
    parent = _gpu_parent(exp)
    y, x = np.mgrid[0:cfg.ny, 0:cfg.nx]
    hill = 300.0 * np.exp(-((x - 15.0) ** 2 + (y - 27.0) ** 2) / 60.0)
    statics = {"static_fields": {"HGT_M": hill}}

    resident = spawn_child_from_parent(child_dc, parent, static_fields=statics)
    want = resident["child_result"].state
    streaming.prime_lazy_carriers(want, cfg)

    preparer = _Preparer()
    decision = SimpleNamespace(tile_nx=30, tile_ny=30, halo=6, stream=True)
    receipt = materialize_tiled_spawn(
        child_dc, parent, static_fields=statics, preparer=preparer,
        blend_width=5, trigger_receipt=None, vertical=exp.vertical,
        decision=decision, follower_slots=(follow_window_slot(7),))
    assert receipt["tiles"]["count"] > 1 and len(preparer.windows) == receipt["tiles"]["count"]
    bundle, chosen = preparer.prepared_by_grid_id[child_dc.grid_id].tiled_birth
    assert chosen is decision

    have = streaming.streamed_store_inventory()(want)
    # a followed child's window is in the store before the carrier set freezes; the resident birth adds it later
    (window,) = [name for name in bundle.store if name not in have]
    assert follow_window_slot(7) in window and not bundle.store[window].any()
    assert have.keys() == bundle.store.keys() - {window}
    differ = [name for name, value in have.items()
              if cp.asnumpy(value).tobytes() != bundle.store[name].tobytes()]
    assert differ == []


def _physics_experiment(parent_mp, feedback=1):
    exp = micro._experiment()
    scheme = dict(ra_lw_physics=1, ra_sw_physics=1, radt=1.0,
                  mp_physics=1, sf_sfclay_physics=1, sf_surface_physics=2,
                  bl_pbl_physics=1, num_soil_layers=4)
    root, child = (replace(dc, run=replace(dc.run, **scheme, specified=False))
                   for dc in exp.domains)
    # Large enough that a 24-cell tile and its halo fit inside the nest.
    # The nest is Kessler; under Thompson (8) the parent holds its ice.
    return replace(exp, feedback=feedback, domains=(
        replace(root, run=replace(root.run, mp_physics=parent_mp)),
        replace(child, run=replace(child.run, nx=72, ny=72))))


def _statics(ny, nx):
    y, x = np.mgrid[0:ny, 0:nx]
    water = (x < 9) & (y > 20)
    month = np.arange(12, dtype=np.float32)[:, None, None]
    return {
        "HGT_M": 300.0 * np.exp(-((x - 15.0) ** 2 + (y - 27.0) ** 2) / 60.0),
        "LU_INDEX": np.where(water, 17, 10).astype(np.float32),
        "LANDMASK": np.where(water, 0.0, 1.0).astype(np.float32),
        "SCT_DOM": np.where(water, 14, 6).astype(np.float32),
        "TMN": np.full((ny, nx), 285.0, np.float32),
        "SNOALB": np.full((ny, nx), 60.0, np.float32),
        "GREENFRAC": np.broadcast_to(0.3 + 0.02 * month, (12, ny, nx)).astype(np.float32),
        "LAI12M": np.broadcast_to(1.0 + 0.1 * month, (12, ny, nx)).astype(np.float32),
        "ALBEDO12M": np.broadcast_to(18.0 + 0.0 * month, (12, ny, nx)).astype(np.float32),
    }


def _peak_hook():
    """Peak growth of live pool bytes while the hook is installed."""
    import cupy as cp

    class Peak(cp.cuda.MemoryHook):
        name = "peak"
        used = peak = 0

        def malloc_postprocess(self, **kwargs):
            self.used += kwargs["mem_size"]
            self.peak = max(self.peak, self.used)

        def free_postprocess(self, **kwargs):
            self.used -= kwargs["mem_size"]

    return Peak()


def _born(exp, *, decision, peak=None):
    """A two-domain tree whose d02 was born at t=0, resident or streamed."""
    import cupy as cp
    from woof import runtime
    from woof.core import streaming
    from woof.core.nest import NestCoupler
    from woof.core.physics import initialize_physics
    from woof.ingest.nest_init import ChildInitResult
    from woof.ingest.nest_spawn_init import spawn_child_from_parent
    from woof.ingest.tiled_spawn import materialize_tiled_spawn
    from woof.verify.cases.nest_ideal_common import assemble_idealized_tree

    root_dc, child_dc = exp.domains
    cfg = child_dc.run
    parent = _gpu_parent(exp)
    prun = root_dc.run
    tsk = np.full((prun.ny, prun.nx), 299.0, np.float32)
    initialize_physics(parent.state, prun, tsk=tsk,
                       soil_temperature=np.full((4, prun.ny, prun.nx), 290.0, np.float32),
                       soil_moisture=np.full((4, prun.ny, prun.nx), 0.25, np.float32),
                       liquid_moisture=np.full((4, prun.ny, prun.nx), 0.25, np.float32),
                       radiation_start_time=exp.start_time,
                       radiation_latitude=parent.grid.latlon_mass()[0],
                       radiation_longitude=parent.grid.latlon_mass()[1])
    root_only = replace(exp, domains=(root_dc,))
    nothing = lambda *_args, **_kwargs: None
    pre = assemble_idealized_tree(root_only, parent.state,
                                  grids=(parent.grid,), domain_preparer=nothing)
    model = SimpleNamespace(
        _prepared_by_grid_id={1: SimpleNamespace(
            static_fields=_statics(prun.ny, prun.nx))},
        _activation_context={})
    preparer = runtime.PreparedTreeSpawnChildPreparer(exp=exp, model=model)
    statics = {"static_fields": _statics(cfg.ny, cfg.nx)}
    if decision is None:
        born = spawn_child_from_parent(child_dc, pre.root, static_fields=statics,
                                       on_child_built=preparer)["child_result"]
        streaming.prime_lazy_carriers(born.state, cfg)
    else:
        with peak:
            born = materialize_tiled_spawn(
                child_dc, pre.root, static_fields=statics, preparer=preparer,
                blend_width=5, trigger_receipt=None, vertical=exp.vertical,
                decision=decision)["child_result"]

    def adopt(dc, _parent_node, **_kwargs):
        return ChildInitResult(
            state=born.state, grid=born.grid, coord=born.coord, real=None,
            static_fields=None, horizontal=None, soil=None, domain=dc)

    tree = assemble_idealized_tree(
        exp, parent.state, grids=(parent.grid, born.grid),
        child_initializer=adopt, domain_preparer=nothing,
        coupler_factory=lambda node: NestCoupler(node, feedback=exp.feedback))
    return tree, preparer


# Two-way under a Thompson parent is not word-equal: a tile-streamed child of
# another scheme feeds back only the fields both carry (the coupler warns).
@pytest.mark.parametrize("parent_mp, feedback", [(1, 1), (8, 0), (8, 1)],
                         ids=["kessler", "thompson-one-way", "thompson-keeps-ice"])
def test_a_streamed_newborn_steps_to_the_resident_newborns_words(monkeypatch, parent_mp, feedback):
    """Real per-window land, radiation and physics preparation, then 6 nest steps."""
    import cupy as cp
    from woof.core import streaming
    from woof.core.model import execute_experiment

    from woof.verify.cases import nest_ideal_common

    monkeypatch.setattr(micro, "NZ", 10)
    # The idealized assembler's WK82 map step is a no-op on this projected
    # parent, and probes a resident method a host store does not carry.
    monkeypatch.setattr(nest_ideal_common, "_preserve_parent_map_policy",
                        lambda *_states: None)
    exp = _physics_experiment(parent_mp, feedback)
    exp = replace(exp, run_seconds=120.0, domains=tuple(
        replace(dc, history_interval_s=120.0, run=replace(
            dc.run, run_seconds=120.0, output_interval_s=120.0))
        for dc in exp.domains))
    cfg = exp.domains[1].run
    take = streaming.streamed_store_inventory()

    tree, _ = _born(exp, decision=None)
    execute_experiment(tree, validate_state=False, pool_trim_per_period=False)
    want = {name: cp.asnumpy(value).copy()
            for name, value in take(tree.node(2).state).items()}
    parent_want = {name: cp.asnumpy(value).copy()
                   for name, value in take(tree.root.state).items()}
    del tree

    options = streaming.StreamingOptions(mode="on", tile_nx=24, tile_ny=24,
                                         nbuffers=2, store="host")
    decision = streaming.decide(cfg, options)
    birth, stepping = _peak_hook(), _peak_hook()
    tree, preparer = _born(exp, decision=decision, peak=birth)
    node = tree.node(2)
    bundle, chosen = preparer.prepared_by_grid_id[2].tiled_birth
    stepper = streaming.store_domain_builder(
        bundle, clock=node.clock, node=node)(node.state, node.cfg.run, chosen)
    stepper._state = node.state
    node.state._streamed_domain = stepper
    setattr(node.state, streaming._STORE_ATTR, stepper.store)
    setattr(node.state, streaming.STREAMED_SCRATCH_ATTR, node.state._scratch)
    with stepping:
        execute_experiment(tree, steppers={2: stepper}, validate_state=False,
                           pool_trim_per_period=False)
    holds = parent_mp == 8 and feedback == 1
    assert bool(getattr(tree.root.state, "_mp_held_windows", ())) == holds
    print("birth peak", birth.peak, "stepping peak", stepping.peak)
    assert birth.peak <= stepping.peak
    store = stepper.store
    if holds:
        assert all(np.isfinite(cp.asnumpy(store[n])).all() for n in want)
        return
    assert [n for n, v in want.items()
            if cp.asnumpy(store[n]).tobytes() != v.tobytes()] == []
    assert [n for n, v in take(tree.root.state).items()
            if cp.asnumpy(v).tobytes() != parent_want[n].tobytes()] == []


def test_a_newborn_needing_a_wider_halo_than_planned_is_refused(monkeypatch):
    from woof.core import streaming
    from woof.ingest.nest_spawn_init import SpawnInitRefusal
    from woof.ingest.tiled_spawn import materialize_tiled_spawn

    exp = micro._experiment()
    child_dc = replace(exp.domains[1], run=replace(
        exp.domains[1].run, use_adaptive_time_step=True))
    monkeypatch.setattr(streaming, "_halo_for", lambda cfg, options=None: 9)
    with pytest.raises(SpawnInitRefusal, match="needs tile halo 9"):
        materialize_tiled_spawn(
            child_dc, _gpu_parent(exp), static_fields={}, preparer=None,
            blend_width=5, trigger_receipt=None, vertical=exp.vertical,
            decision=SimpleNamespace(halo=6))
