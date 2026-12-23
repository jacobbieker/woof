"""Kessler microphysics as an option in an urban LES leaf (2026-12-11).

The leaf of an urban LES tree may run Kessler (mp_physics = 1) while its
parents keep their scheme (Thompson here); the full-depth leaf takes the
mixed-edge matrix (woof.core.microphysics_transition, MP8 -> MP1 maps qv,
qc, qr and drops ice and numbers), and a partial-depth band takes the same
mapping one-way (woof.core.partial_nest_run.mixed_scheme_transition) or, for
Kessler under Thompson, two-way with the parent's ice kept
(mixed_scheme_feedback).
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
def test_a_two_way_mixed_band_the_feedback_does_not_carry_is_refused():
    """MP8 -> MP6 maps every WSM6 species by name, so it runs one-way; its
    reverse edge is not one the band carries."""
    _skip_strict()
    from woof.core.partial_nest import PartialNestRefused
    from woof.verify.partial_nest_envelope import build_urban_les
    with pytest.raises(PartialNestRefused, match="feedback = 1"):
        build_urban_les(physics=_MOIST, child_physics=dict(mp_physics=6),
                        band_overrides=dict(feedback=1))


@requires_gpu
@pytest.mark.gpu
def test_a_two_way_kessler_band_feeds_rain_back_and_keeps_the_parents_ice():
    """One feedback on planted fields: qv, qc and qr are copy_fcn's words of
    the child's own; nr is copy_fcn of Thompson's rain number of the child's
    rain (the reverse edge's closure, recomputed here in NumPy); the
    parent's ice and everything above the interface are untouched."""
    _skip_strict()
    import cupy as cp
    from woof.core.nest_interp import copy_fcn
    from woof.verify.partial_nest_envelope import build_urban_les
    nest, _ = build_urban_les(physics=_MOIST, child_physics=_KESSLER,
                              band_overrides=dict(feedback=1))
    p, c, k, reg = nest.parent, nest.child, nest.k, nest.regs[""]
    rng = np.random.default_rng(7)

    def plant(state, name, scale):
        field = getattr(state, name)
        field[...] = cp.asarray(rng.random(field.shape) * scale, dtype=cp.float32)

    for name, scale in (("qv", 8e-3), ("qc", 1e-3), ("qr", 2e-3)):
        plant(c, name, scale)
        plant(p, name, scale)
    c.qr[:, ::3] = 0.0                       # rain-free rows: no rain number
    for name, scale in (("qi", 1e-4), ("qs", 1e-3), ("qg", 1e-3), ("ni", 1e5), ("nr", 1e4)):
        plant(p, name, scale)
    names = ("qv", "qc", "qr", "nr", "qi", "qs", "qg", "ni")
    before = {n: getattr(p, n).copy() for n in names}

    def restricted(name, source):
        target = before[name][:k].copy()
        copy_fcn(target, source, reg, spec_zone=nest.ccfg.spec_zone)
        return target

    want = {n: restricted(n, getattr(c, n)) for n in ("qv", "qc", "qr")}
    # thompson_edge_rain_number (kernels/nest_microphysics.cu), in binary32.
    f = np.float32
    qr = cp.asnumpy(c.qr)
    lam = f(3.672) / f(1.0e-3)
    number = (f(1.0) / f(6.0)) * qr / (f(3.1415926536) * f(1000.0) / f(6.0)) * lam * lam * lam
    number = np.where(qr <= f(1.0e-12), f(0.0), number).astype(np.float32)
    want_nr = cp.asnumpy(restricted("nr", cp.asarray(number)))
    nest.feedback()
    for name, value in want.items():
        assert bool(cp.array_equal(getattr(p, name)[:k], value)), name
    got_nr = cp.asnumpy(p.nr[:k])
    np.testing.assert_allclose(got_nr, want_nr, rtol=2e-6)
    assert (got_nr != cp.asnumpy(before["nr"][:k])).any()
    for name in names:
        assert bool(cp.array_equal(getattr(p, name)[k:], before[name][k:])), name + " above"
    for name in ("qi", "qs", "qg", "ni"):
        assert bool(cp.array_equal(getattr(p, name), before[name])), name


@requires_gpu
@pytest.mark.gpu
def test_a_two_way_kessler_band_under_a_thompson_root_runs():
    _skip_strict()
    import cupy as cp
    from woof.core.partial_nest_run import run
    from woof.verify.partial_nest_envelope import URBAN_GEOMETRY, build_urban_les
    nest, _ = build_urban_les(physics=_MOIST, child_physics=_KESSLER,
                              band_overrides=dict(feedback=1))
    reverse, diagnosed, kept = nest.mixed_feedback
    assert reverse.policy_id == "mp-edge-mass-diagnosed-reverse-v1"
    assert (diagnosed, kept) == (("nr",), ("qi", "qs", "qg", "ni"))
    run(nest, run_seconds=3.0, time_step=0, time_step_fract=URBAN_GEOMETRY["dt_fract"])
    assert nest.stats["feedbacks"] == 10
    for state, names in ((nest.child, ("u", "v", "w", "thp", "qv", "qc", "qr", "tke")),
                         (nest.parent, ("u", "v", "w", "thp", "qv", "qc", "qr", "nr", "qi"))):
        for name in names:
            assert bool(cp.isfinite(getattr(state, name)).all()), name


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
    if not feedback:
        assert leaf.coupler.feedback_kept == ()
        return
    # The parent's ice is its own, at the start and at each feedback: Kessler
    # carries none (microphysics_transition.FEEDBACK_KEPT_SPECIES).
    from woof.core.model import FeedbackScratch
    root = model.root.state
    kept = leaf.coupler.feedback_kept
    assert kept == ("qi", "qs", "qg", "ni")
    assert receipt["feedback_parent_kept_species"] == list(kept)
    leaf.state.qr[...] = 1e-3

    def feed_back(start):
        for name in kept:
            getattr(root, name)[...] = 1e-4
        before = root.nr.copy(), root.qr.copy()
        leaf.coupler.feedback_prepare(leaf, FeedbackScratch())
        leaf.coupler.feedback_commit(leaf, start=start)
        leaf.coupler.feedback_finalize(leaf, start=start)
        return before

    for start in (True, False):
        root.nr[...] = 0.0
        root.qr[...] = 0.0
        nr, qr = feed_back(start)
        for name in kept:
            assert bool((getattr(root, name) == np.float32(1e-4)).all()), (name, start)
        assert bool((root.nr != nr).any()) and bool((root.qr != qr).any())
    # What the list prevents: the reverse edge's zero over the footprint.
    leaf.coupler.feedback_kept = ()
    feed_back(False)
    assert float(root.qi.min()) == 0.0


def test_a_kessler_child_leaves_only_thompsons_species_alone():
    from woof.config import RunConfig
    from woof.core.microphysics_transition import (
        PORTED_MP_PHYSICS, feedback_kept_species)
    base = dict(nx=24, ny=24, nz=24, dx=40.0, dy=40.0, ztop=4000.0, dt=0.5,
                run_seconds=0.0, moist=True)
    cfg = {mp: RunConfig(**base, mp_physics=mp) for mp in PORTED_MP_PHYSICS}
    got = {(child, parent): feedback_kept_species(cfg[parent], cfg[child])
           for child in cfg for parent in cfg}
    # (WSM5, mp_physics = 4, lacks graupel: tests/test_nest_held.py.)
    assert {pair: kept for pair, kept in got.items() if kept and pair[0] != 4} == {
        (1, 8): ("qi", "qs", "qg", "ni")}


def test_the_start_feedback_keeps_only_what_a_kessler_band_lacks():
    from woof.config import RunConfig
    from woof.core.partial_nest_run import start_feedback_kept
    base = dict(nx=24, ny=24, nz=24, dx=40.0, dy=40.0, ztop=4000.0, dt=0.5,
                run_seconds=0.0, moist=True)
    cfg = {mp: RunConfig(**base, mp_physics=mp) for mp in (1, 6, 8, 28)}
    assert start_feedback_kept(cfg[8], cfg[1]) == ("qi", "qs", "qg", "ni")
    assert start_feedback_kept(cfg[6], cfg[1]) == ("qi", "qs", "qg")
    aerosol = start_feedback_kept(cfg[28], cfg[1])
    assert {"qi", "qs", "qg", "ni", "nwfa", "nifa"} <= set(aerosol)
    assert not {"qc", "qr", "nc", "nr"} & set(aerosol)
    for parent, child in ((8, 8), (1, 1), (8, 6)):
        assert start_feedback_kept(cfg[parent], cfg[child]) == ()


def test_a_two_way_kessler_band_under_thompson_warns_at_load(tmp_path):
    """The parent freezes the band's supercooled water and keeps the ice."""
    from test_experiment import _write
    from woof.experiment import load_experiment
    from woof.runplan import collect_warnings

    def said(band, child=1, feedback=1):
        said_ = []
        with collect_warnings(said_):
            load_experiment(_write(
                tmp_path, experiment=f"restart_interval_s = 0.0\nfeedback = {feedback}",
                shared="moist = true\nmoist_cq = true",
                d01="mp_physics = 8", d02=f"mp_physics = {child}\npartial_nest = {{ k_top = 21{band} }}"))
        return [w for w in said_ if "two-way band runs Kessler" in str(w)]

    lost = ", carry_fallout = false"
    assert len(said(lost)) == 1
    assert "feedback = 0" in str(said(lost)[0])
    assert said("") == []                  # the fallout is carried by default
    assert said(lost, feedback=0) == []    # the tree is one-way
    assert said(lost + ", feedback = 0") == []
    assert said(lost + ', feedback_fields = ["w"]') == []
    assert said(lost, child=8) == []
