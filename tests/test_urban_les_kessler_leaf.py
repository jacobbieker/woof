"""Kessler microphysics as an option in an urban LES leaf (2026-12-11).

The leaf of an urban LES tree may run Kessler (mp_physics = 1) while its
parents keep their scheme (Thompson here); the full-depth leaf takes the
mixed-edge matrix (woof.core.microphysics_transition, MP8 -> MP1 maps qv,
qc, qr and drops ice and numbers), and a partial-depth band takes the same
mapping one-way (woof.core.partial_nest_run.mixed_scheme_transition).
Thompson in the leaf stays the default: nothing changes unless the leaf's
[[domain]] table sets mp_physics = 1.
"""

from datetime import datetime

import numpy as np
import pytest
from conftest import requires_gpu

_MOIST = dict(moist=True, moist_cq=True, mp_physics=8)
_KESSLER = dict(mp_physics=1)


def _skip_strict():
    from woof import wrf_exact
    if wrf_exact.ENABLED:
        pytest.skip("the partial-depth nest runs in the default build only (refused by name)")


@requires_gpu
def test_a_two_way_mixed_band_is_refused_by_name():
    _skip_strict()
    from woof.core.partial_nest import PartialNestRefused
    from woof.verify.partial_nest_envelope import build_urban_les
    with pytest.raises(PartialNestRefused, match="feedback = 1"):
        build_urban_les(physics=_MOIST, child_physics=_KESSLER,
                        band_overrides=dict(feedback=1))


@requires_gpu
@pytest.mark.gpu
def test_a_kessler_band_under_a_thompson_root_runs_one_way():
    _skip_strict()
    import cupy as cp
    from woof.core.partial_nest_run import run
    from woof.verify.partial_nest_envelope import URBAN_GEOMETRY, build_urban_les
    nest, _ = build_urban_les(physics=_MOIST, child_physics=_KESSLER,
                              band_overrides=dict(feedback=0))
    assert int(nest.pcfg.mp_physics) == 8 and int(nest.ccfg.mp_physics) == 1
    assert nest.species == ("qv", "qc", "qr")
    assert nest.transition is not None and nest.transition.mixed
    assert getattr(nest.child, "qi", None) is None
    run(nest, run_seconds=3.0, time_step=0, time_step_fract=URBAN_GEOMETRY["dt_fract"])
    for name in ("u", "v", "w", "thp", "qv", "qc", "qr", "tke"):
        assert bool(cp.isfinite(getattr(nest.child, name)).all()), name
    # One-way: the band never writes the parent.  A control parent with the
    # same root and no band ends word for word where the banded one does.
    control, _ = build_urban_les(physics=_MOIST, child_physics=_KESSLER,
                                 band_overrides=dict(feedback=0))
    from woof.core import dycore
    for _ in range(int(round(3.0 / control.pcfg.dt))):
        dycore.step(control.parent, control.pcfg)
    for name in ("u", "v", "w", "thp", "qv", "qc", "qr", "qi"):
        a, b = getattr(nest.parent, name, None), getattr(control.parent, name, None)
        if a is None:
            continue
        assert bool(cp.array_equal(a, b)), name


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("feedback", [0, 1])
def test_a_full_depth_kessler_leaf_with_obstacles_under_thompson(feedback):
    import cupy as cp
    from dataclasses import replace

    from test_physics_driver import _full_state
    from woof.core import obstacles
    from woof.core.model import execute_experiment
    from woof.core.nest import NestCoupler
    from woof.experiment import (DomainConfig, ExperimentConfig,
                                 ProjectionConfig, VerticalConfig)
    from woof.ingest.lateral_bc import (attach_lateral_boundaries,
                                        build_state_lateral_boundaries)
    from woof.verify.cases.nest_ideal_common import assemble_idealized_tree
    from woof.verify.partial_nest_envelope import urban_morphology

    les = dict(km_opt=2, diff_opt=2, mix_isotropic=1, bl_pbl_physics=0,
               sf_sfclay_physics=1, diff_6th_opt=2, diff_6th_factor=0.06,
               epssm=0.5, cu_physics=0)
    dt = 0.5
    parent, cfg, _ = _full_state(**_MOIST, **les, specified=True, nx=24, ny=24, nz=24,
                                 dx=40.0, dy=40.0, ztop=4000.0, dt=dt,
                                 time_step_sound=8, run_seconds=1.5,
                                 output_interval_s=1.5)
    attach_lateral_boundaries(parent, build_state_lateral_boundaries(
        (parent, parent), (0.0, 1.5), spec_bdy_width=cfg.spec_bdy_width,
        spec_zone=cfg.spec_zone, relax_zone=cfg.relax_zone))
    child_cfg = replace(cfg, nx=40, ny=40, dx=10.0, dy=10.0,
                        dt=float(np.float32(dt) / np.float32(4)),
                        grid_id=2, nested=True, specified=False,
                        obstacle_opt=1, **_KESSLER)
    domains = (
        DomainConfig(grid_id=1, parent_id=0, i_parent_start=1, j_parent_start=1,
                     parent_grid_ratio=1, parent_time_step_ratio=1,
                     history_interval_s=1.5, run=cfg, time_step=0,
                     time_step_fract_num=1, time_step_fract_den=2),
        DomainConfig(grid_id=2, parent_id=1, i_parent_start=8, j_parent_start=8,
                     parent_grid_ratio=4, parent_time_step_ratio=4,
                     history_interval_s=1.5, run=child_cfg))
    exp = ExperimentConfig(
        name="kessler-leaf", start_time=datetime(2000, 1, 1), run_seconds=1.5,
        restart_interval_s=0.0, domains=domains,
        vertical=VerticalConfig((), 0.0, cfg.hybrid_opt, cfg.etac),
        projection=ProjectionConfig("lambert", 39.0, -87.0, 30.0, 60.0, -97.0),
        feedback=feedback)

    def prepare(state, dc, grid, start):
        if dc.grid_id == 2:
            obstacles.attach(state, dc.run, urban_morphology(
                dc.run.nx, dc.run.ny, dc.run.dx, 280.0, 280.0))
        if getattr(state, "physics", None) is None:
            from woof.core.physics import initialize_physics
            return initialize_physics(state, dc.run, swdown=450.0, glw=310.0)
        return state.physics

    model = assemble_idealized_tree(
        exp, parent, domain_preparer=prepare,
        coupler_factory=lambda node: NestCoupler(node, feedback=feedback))
    execution = execute_experiment(model, experiment=exp)
    assert execution.forces == 3
    leaf = model.node(2)
    assert int(leaf.cfg.run.mp_physics) == 1
    assert getattr(leaf.state, "qi", None) is None
    assert leaf.state._obstacles is not None
    receipt = leaf.coupler.transition_receipt()
    assert receipt["effective_policy"] == "mp-edge-mass-diagnosed-v1", receipt
    for node in model.walk_parent_first():
        for name in ("u", "v", "w", "thp", "qv", "qc", "qr"):
            assert bool(cp.isfinite(getattr(node.state, name)).all()), (node.cfg.grid_id, name)
