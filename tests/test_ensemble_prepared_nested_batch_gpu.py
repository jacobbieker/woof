"""Hybrid edge dispatch retains stock member coupling and integer schedules.

The carried STEP is a GPU word-addition fixture. This qualifies executor and
nest-edge composition, not a production atmospheric STEP or full forecast.
"""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

import _numerics_child
from conftest import requires_gpu

pytestmark = [pytest.mark.gpu, requires_gpu]


def _member_models(members, smooth, extra=None):
    import cupy as cp
    from woof.core.clock import build_schedule, resolve_clock
    from woof.core.model import DomainNode
    from woof.core.nest import NestCoupler
    from test_clock import _chain_experiment
    from test_model import _model
    from test_ensemble_batch_nesting_gpu import _fixture
    # The existing physical fixture distinguishes every parent donor and
    # exercises actual resident coupling, restriction and diagnostic code.
    _, _, pairs, _ = _fixture(members, ratio=3, mapped=True, smooth=smooth, terrain=extra == "terrain")
    models = []
    add = cp.ElementwiseKernel("float32 delta", "float32 u",
        "u = __fadd_rn(u, delta);", "test_member_nested_carried_step")
    for member, (parent, child, _) in enumerate(pairs):
        exp = _chain_experiment((1, 3), run_seconds=54., history_s=54.)
        domains = tuple(replace(domain, run=replace(source.cfg.run, run_seconds=54., output_interval_s=54.,
                                                    **_EXTRA_RUN.get(extra, {})),
            history_interval_s=54., i_parent_start=1 if domain.parent_id == 0 else 5,
            j_parent_start=1 if domain.parent_id == 0 else 5,
            time_step=9 if domain.parent_id == 0 else None)
            for domain, source in zip(exp.domains, (parent, child), strict=True))
        exp = replace(exp, domains=domains, feedback=1, smooth_option=smooth)
        clock = resolve_clock(exp, lbc_interval_s=54.)
        clocks = clock.clocks()
        _, model = _model()
        pnode = DomainNode(domains[0], model.root.grid, parent.state, clocks[1], None, [], None)
        cnode = DomainNode(domains[1], model.node(2).grid, child.state, clocks[2], pnode, [], None)
        if extra not in (None, "terrain"):
            for node in (pnode, cnode):
                _attach_extra(cp, node, extra, member)
        cnode.coupler = NestCoupler(cnode, feedback=1, smooth_option=smooth)
        pnode.children.append(cnode)
        model.root, model.nodes_by_grid_id = pnode, {1: pnode, 2: cnode}
        model.schedule = build_schedule(exp, clock)
        def step(state, cfg, *, member=member, **unused):
            add(np.float32((member + 1) * .03125), state.u)
        options = {"validate_state": False, "pool_trim_per_period": False,
                   "steppers": {1: step, 2: step}, "experiment": exp}
        models.append((model, options))
    return models


#: Run options of the per-member feedback the packed edge does not restrict.
_EXTRA_RUN = {"slab": {"sf_surface_physics": 1, "num_soil_layers": 5},
              "ssib": {"sf_surface_physics": 8},
              "noahmp": {"sf_surface_physics": 4, "opt_btr": 2, "opt_rsf": 2}}


def _extra_fields(extra):
    if extra == "slab":
        return {name: (5,) if name == "tslb" else () for name in ("tsk", "tslb", "achfx", "aclhf")}
    if extra == "ssib":
        from woof.core.ssib_nesting import PICK_FIELDS, MEAN_FIELDS
        return {name: (3,) if name in ("smois", "tslb") else () for name in PICK_FIELDS + MEAN_FIELDS + ("ssib_ect",)}
    if extra == "noahmp":
        from woof.core.noahmp_nest import feedback_fields
        from woof.core.noahmp_runtime import NOAHMP_STATE_SNOW_3D, NOAHMP_STATE_SNOWSOIL_3D
        return {name: (3,) if name in NOAHMP_STATE_SNOW_3D else (7,) if name in NOAHMP_STATE_SNOWSOIL_3D
                else (4,) if name in ("tslb", "smois", "sh2o") else () for name in feedback_fields()}
    return {}


def _attach_extra(cp, node, extra, member):
    """Member- and domain-distinct words for one scheme's feedback carriers."""
    ny, nx = node.state.mup.shape[-2:]
    child = node.cfg.parent_id != 0
    if extra == "trajectory":
        capacity = 7
        words = cp.arange(5 * capacity, dtype=cp.float32).reshape(5, capacity) + 100 * member + (50 if child else 0)
        if child:
            # A child that has lost a point takes the parent's; the rest go up.
            words[3, ::3] = -9999.
            words[4, 1::3] = -9999.
        node.state.traj_coordinates = words
        return
    fields = {}
    for index, (name, levels) in enumerate(_extra_fields(extra).items()):
        size = int(np.prod((*levels, ny, nx)))
        if name == "isnowxy":
            value = cp.arange(size, dtype=cp.int32) % 5 - 3 + member + (7 if child else 0)
        else:
            value = cp.arange(size, dtype=cp.float32) / np.float32(37) + np.float32(
                index + 1000 * member + (500 if child else 0))
        fields[name] = value.reshape(*levels, ny, nx)
    node.state.physics = SimpleNamespace(fields=fields)


def _words(cp, model):
    from woof.core.device_inventory import state_array_shapes
    from woof.core.state import refresh_model_time
    result = {}
    for node in model.walk_parent_first():
        gid, clock = int(node.cfg.grid_id), node.clock
        result[gid] = {"fields": {name: cp.asnumpy(getattr(node.state, name)).tobytes()
                                    for name in state_array_shapes(node.cfg.run)},
            "clock": (clock.ticks, clock.step_ticks, clock.tick_den, clock.step_count,
                clock.dt_fp32.tobytes(), clock.dtbc_fp32.tobytes(), clock.adaptive_state),
            "elapsed": node.state.elapsed_seconds}
        physics = getattr(node.state, "physics", None)
        for name, value in sorted(getattr(physics, "fields", {}).items()):
            result[gid]["fields"]["physics:" + name] = cp.asnumpy(value).tobytes()
        if hasattr(node.state, "traj_coordinates"):
            result[gid]["fields"]["traj_coordinates"] = cp.asnumpy(node.state.traj_coordinates).tobytes()
        if node.coupler is not None:
            result[gid]["edge"] = {name: getattr(node.coupler, name) for name in (
                "force_count", "feedback_count", "first_parent_ticks", "last_parent_ticks",
                "first_parent_step", "last_parent_step", "last_feedback_ticks", "valid")}
            result[gid]["feedback_pending"] = node.coupler._prepared_feedback
    return result


@pytest.mark.parametrize("members", [2, 4])
@pytest.mark.parametrize("smooth", [0, 2])
def test_hybrid_original_model_callbacks_and_packed_edges_equal_standalone_words(members, smooth):
    import cupy as cp
    from woof.core.model import execute_experiment
    from woof.ensemble.prepared_nested_batch import (
        capture_original_member_schedule, PreparedHybridNestedBatch, ResidentNestedEdgeFactory,
    )
    standalone = _member_models(members, smooth)
    for model, options in standalone:
        execute_experiment(model, **options)
    cp.cuda.get_current_stream().synchronize()
    expected = [_words(cp, model) for model, _ in standalone]
    together = _member_models(members, smooth)
    bindings = [capture_original_member_schedule(member, model,
        operation_authority=lambda **unused: {"layout": "resident-carried-step-edge-fixture"},
        execution_options=options) for member, (model, options) in enumerate(together)]
    batch = PreparedHybridNestedBatch(bindings, ordinary_forecast_bytes={member: 1 << 26 for member in range(members)},
        available_bytes=2 << 30, ordinary_memory_evidence="bounded physical fixture full ordinary reserve",
        pack_factory=ResidentNestedEdgeFactory(qualification_receipt={
            "scope": "resident nest component integration gate", "production_step": False}),
        completion_wait=cp.cuda.get_current_stream().synchronize, array_module=cp)
    receipt = batch.execute()
    assert [_words(cp, model) for model, _ in together] == expected
    assert any(row["packed"] and row["kind"] == "force" for row in receipt["operations"])
    assert any(row["packed"] and row["kind"] == "feedback_commit" for row in receipt["operations"])
    assert all(not row["packed"] for row in receipt["operations"] if row["kind"] == "step")
    assert receipt["copies"]["to_originals_bytes"] > 0
    assert receipt["memory"]["ordinary_forecasts_retained_bytes"] == members * (1 << 26)
    assert receipt["complete_native_forecast"] is False


@pytest.mark.parametrize("members", [2, 4, 8])
@pytest.mark.parametrize("smooth", [0, 2])
def test_edge_dependency_subset_preserves_all_original_state_and_edge_words(members, smooth):
    import cupy as cp
    from woof.core.model import execute_experiment
    from woof.ensemble.prepared_nested_batch import (
        capture_original_member_schedule, PreparedHybridNestedBatch, ResidentNestedEdgeFactory)
    from woof.ensemble.batch_state import state_array_specs
    standalone = _member_models(members, smooth)
    for model, options in standalone:
        execute_experiment(model, **options)
    cp.cuda.get_current_stream().synchronize()
    expected = [_words(cp, model) for model, _ in standalone]
    together = _member_models(members, smooth)
    bindings = [capture_original_member_schedule(member, model,
        operation_authority=lambda **unused: {"layout": "edge-dependency-original-step"},
        execution_options=options) for member, (model, options) in enumerate(together)]
    batch = PreparedHybridNestedBatch(bindings, ordinary_forecast_bytes={member: 1 << 26 for member in range(members)},
        available_bytes=2 << 30, ordinary_memory_evidence="unchanged complete physical fixture forecast envelope",
        pack_factory=ResidentNestedEdgeFactory(qualification_receipt={"scope": "minimal original edge dependencies"},
            edge_state_only=True), completion_wait=cp.cuda.get_current_stream().synchronize, array_module=cp)
    try:
        receipt = batch.execute()
        assert [_words(cp, model) for model, _ in together] == expected
        for gid, bank in batch.banks.items():
            assert len(bank.plan.arrays) < len(state_array_specs(together[0][0].node(gid).cfg.run))
        assert receipt["memory"]["ordinary_forecasts_retained_bytes"] == members * (1 << 26)
        assert any(row["packed"] and row["kind"] == "force" for row in receipt["operations"])
        assert any(row["packed"] and row["kind"] == "feedback_finalize" for row in receipt["operations"])
    finally:
        batch.close()


@pytest.mark.parametrize("members", [2, 3])
@pytest.mark.parametrize("smooth", [0, 2])
@pytest.mark.parametrize("extra", ["terrain", "slab", "ssib", "noahmp", "trajectory"])
def test_packed_edge_carries_each_members_scheme_and_base_feedback(members, smooth, extra):
    """Slab, SSiB, Noah-MP, trajectory and (terrain, exact mode) base-state feedback
    run on each member after the packed restriction, word- and clock-equal
    to the standalone members."""
    import cupy as cp
    from woof.core.model import execute_experiment
    from woof.ensemble.prepared_nested_batch import (
        capture_original_member_schedule, PreparedHybridNestedBatch, ResidentNestedEdgeFactory)
    from woof.wrf_exact import ENABLED as wrf_exact
    standalone = _member_models(members, smooth, extra)
    before = [_words(cp, model) for model, _ in _member_models(members, smooth, extra)]
    for model, options in standalone:
        execute_experiment(model, **options)
    cp.cuda.get_current_stream().synchronize()
    expected = [_words(cp, model) for model, _ in standalone]
    for start, end in zip(before, expected, strict=True):
        # The feedback under test moved its parent carriers in the standalone
        # run (SSiB's private ssib_ect has no feedback).
        names = {"terrain": ["phb", "pb", "alb"] if wrf_exact else [],
                 "trajectory": ["traj_coordinates"]}.get(
            extra, [f"physics:{name}" for name in _extra_fields(extra) if name != "ssib_ect"])
        assert all(start[1]["fields"][name] != end[1]["fields"][name] for name in names), names
    together = _member_models(members, smooth, extra)
    bindings = [capture_original_member_schedule(member, model,
        operation_authority=lambda **unused: {"layout": "resident-carried-step-edge-fixture"},
        execution_options=options) for member, (model, options) in enumerate(together)]
    batch = PreparedHybridNestedBatch(bindings, ordinary_forecast_bytes={member: 1 << 26 for member in range(members)},
        available_bytes=2 << 30, ordinary_memory_evidence="bounded physical fixture full ordinary reserve",
        pack_factory=ResidentNestedEdgeFactory(qualification_receipt={
            "scope": "packed member scheme/base feedback gate", "production_step": False}),
        completion_wait=cp.cuda.get_current_stream().synchronize, array_module=cp)
    try:
        receipt = batch.execute()
        assert [_words(cp, model) for model, _ in together] == expected
        assert any(row["packed"] and row["kind"] == "feedback_commit" for row in receipt["operations"])
        assert any(row["packed"] and row["kind"] == "feedback_finalize" for row in receipt["operations"])
    finally:
        batch.close()


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize(*_numerics_child.MODES)
def test_packed_member_feedback_identity_holds_under_each_numerics(numerics, exact):
    """The battery runs strict; production runs fast and the parity gates
    run WRF-exact, where the base state feeds back too. One child each."""
    _numerics_child.run(__file__, ["test_packed_edge_carries_each_members_scheme_and_base_feedback",
                                   "test_hybrid_original_model_callbacks_and_packed_edges_equal_standalone_words"],
                        numerics, exact)
