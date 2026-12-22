"""Partial-depth nest, Phase D4: chains, moisture and radiation through the
interface, and the model integration.

woof/core/partial_nest.py (chains), partial_nest_run.py (the child stepped
by dycore.step's hooks), partial_nest_physics.py (the extended radiation
column), kernels/partial_nest_d4.cu, woof/core/model.py
(realize_partial_nests, partial_nest_steppers) and the experiment loader's
``partial_nest`` domain key.  The gates:

* config: a chain parses coarse to fine and is validated band by band
  (footprint, a finer interface below its parent band's top zone, phi
  feedback refused by name); the loader's ``partial_nest`` key builds the
  band from its domain, refuses it on the root, on a moving or delayed or
  streamed domain, and refuses a full-depth child under a partial parent;
  without the key the restart identity has no trace of it;
* the dycore with ``partial_top=None`` is the step it always was (a whole
  run, word for word, against a run without the keyword);
* moist scalars: a uniform qv stays uniform through the interface (it does
  not without the interface flux);
* the extended radiation column: the child's levels below the interface,
  the parent's SINT above, heating handed back below the interface only;
* a two-band chain stays at rest; and an experiment run through
  ``execute_experiment`` (the idealized tree, realize_partial_nests) is
  word for word the standalone driver's run.
"""

import dataclasses
import textwrap

import numpy as np
import pytest
from conftest import requires_gpu


def _skip_strict():
    from woof import wrf_exact
    if wrf_exact.ENABLED:
        pytest.skip("the partial-depth nest runs in the default build only (refused by name)")


def _coord(nz=30, etac=0.7):
    from woof.core.grid import make_base_state, make_vertical_coord
    from woof.verify.partial_nest_envelope import G
    coord = make_vertical_coord(nz, hybrid_opt=2, etac=etac)
    make_base_state(coord, lambda z: 300.0 * np.exp(1e-4 * np.asarray(z) / G),
                    p_surf=1.0e5, ztop=10000.0)
    return coord


def _cfg(**kw):
    from woof.config import RunConfig
    values = dict(nx=40, ny=12, nz=30, dx=9000.0, dy=9000.0, ztop=10000.0, dt=36.0,
                  run_seconds=0.0, hybrid_opt=2, etac=0.7)
    values.update(kw)
    return RunConfig(**values)


def _bands():
    from woof.core.partial_nest import PartialNestBand
    return (PartialNestBand(k_top=21, parent_grid_ratio=3, parent_time_step_ratio=3,
                            i_parent_start=11, j_parent_start=3, nx=60, ny=24),
            PartialNestBand(k_top=12, parent_grid_ratio=3, parent_time_step_ratio=3,
                            i_parent_start=16, j_parent_start=8, nx=90, ny=27))


# ---------------------------------------------------------------------------
# config (no device)
# ---------------------------------------------------------------------------

def test_a_chain_is_validated_band_by_band():
    from woof import wrf_exact
    from woof.core.partial_nest import PartialNestRefused, validate_band_chain
    if wrf_exact.ENABLED:
        pytest.skip("strict build: refused by name (test_partial_nest_run)")
    coord, cfg = _coord(), _cfg()
    b1, b2 = _bands()
    assert validate_band_chain((b1, b2), cfg, coord) == (b1, b2)
    with pytest.raises(PartialNestRefused, match="must lie below"):
        validate_band_chain((b1, dataclasses.replace(b2, k_top=21)), cfg, coord)
    with pytest.raises(PartialNestRefused, match="top zone"):
        validate_band_chain((b1, dataclasses.replace(b2, k_top=15)), cfg, coord)
    with pytest.raises(PartialNestRefused, match="not inside its parent"):
        validate_band_chain((b1, dataclasses.replace(b2, i_parent_start=40)), cfg, coord)
    with pytest.raises(PartialNestRefused, match="not inside its parent"):
        validate_band_chain((dataclasses.replace(b1, i_parent_start=30), b2), cfg, coord)
    with pytest.raises(PartialNestRefused, match="phi is not fed back"):
        validate_band_chain((b1, dataclasses.replace(b2, feedback_fields=("ph",))),
                            cfg, coord)


def _load(tmp_path, d01="", d02=""):
    from test_experiment import _write
    from woof.experiment import load_experiment
    return load_experiment(_write(tmp_path, d01=d01, d02=d02))


def _loads_or_skip(tmp_path, **kw):
    try:
        return _load(tmp_path, **kw)
    except ValueError as exc:
        if "partial_nest" in str(exc):
            raise
        pytest.skip(f"the synthetic experiment does not load here: {exc}")


def test_the_loader_builds_the_band_from_its_domain(tmp_path):
    from woof.core.partial_nest import PartialNestBand
    from woof.core.model import restart_identity_payload
    plain = _loads_or_skip(tmp_path)
    assert plain.domain(2).partial_nest is None
    assert "partial_nest" not in repr(restart_identity_payload(plain))
    exp = _load(tmp_path, d02='partial_nest = { k_top = 21, relax_levels = 4, '
                              'feedback_fields = ["t", "w"] }')
    band = exp.domain(2).partial_nest
    assert band == PartialNestBand(k_top=21, parent_grid_ratio=3, parent_time_step_ratio=3,
                                   i_parent_start=40, j_parent_start=30, nx=60, ny=60,
                                   relax_levels=4, feedback_fields=("t", "w"))
    assert "partial_nest" in repr(restart_identity_payload(exp))
    with pytest.raises(ValueError, match="repeats"):
        _load(tmp_path, d02="partial_nest = { k_top = 21, nx = 60 }")
    with pytest.raises(ValueError, match="unknown"):
        _load(tmp_path, d02="partial_nest = { k_tpo = 21 }")
    with pytest.raises(ValueError, match="root"):
        _load(tmp_path, d01="partial_nest = { k_top = 21 }")


def test_the_real_data_route_refuses_partial_bands(tmp_path):
    from woof.core.model import refuse_real_partial_nests
    exp = _load(tmp_path, d02="partial_nest = { k_top = 21 }")
    with pytest.raises(ValueError, match="idealized experiment tree"):
        refuse_real_partial_nests(exp, "woof run (experiment-tree)")
    refuse_real_partial_nests(_loads_or_skip(tmp_path), "woof run (experiment-tree)")


def test_the_prepared_tree_preflight_asks_what_its_bands_do_not_carry():
    """`woof go`'s domain-tree route realizes its bands on the restored tree
    (run_prepared_tree's _realize_prepared_partial_nests ->
    realize_partial_nests); its preflight refuses, by name, only what that
    route does not carry beside a band.  (It used to refuse every band,
    after a GFS 9 km -> 3 km tree with partial_nest = { k_top = 20 } on d02
    wrote history bit-identical to the same tree without the key: the
    route built every child full depth.)"""
    import ast
    import inspect
    from woof import prepared_domain_tree_forecast as tree
    body = ast.parse(textwrap.dedent(inspect.getsource(tree.preflight_prepared_tree)))
    called = {node.func.id for node in ast.walk(body)
              if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)}
    assert "refuse_prepared_tree_partial_nests" in called
    assert "refuse_real_partial_nests" not in called
    run = ast.parse(textwrap.dedent(inspect.getsource(tree.run_prepared_tree)))
    called = {node.func.id for node in ast.walk(run)
              if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)}
    assert {"_realize_prepared_partial_nests", "realize_partial_nests"} <= called


def test_the_prepared_tree_refuses_what_a_band_does_not_carry(tmp_path):
    from woof.core.model import refuse_prepared_tree_partial_nests
    band = "partial_nest = { k_top = 21 }"
    exp = _load(tmp_path, d02=band)
    refuse_prepared_tree_partial_nests(exp, "woof go")          # carried
    refuse_prepared_tree_partial_nests(_loads_or_skip(tmp_path), "woof go")
    adaptive = dataclasses.replace(
        exp, domains=tuple(dataclasses.replace(
            dc, run=dataclasses.replace(dc.run, use_adaptive_time_step=True))
            for dc in exp.domains))
    with pytest.raises(ValueError, match="adaptive clock.*--clock fixed"):
        refuse_prepared_tree_partial_nests(adaptive, "woof go")


def test_woof_go_launches_partial_bands_on_the_tree_route(tmp_path):
    """The forecast launch passes a band the tree route carries, refuses one
    it does not (before any download or preparation), and keeps refusing a
    band on a [case_data] launch (the experiment-tree route builds its
    children full depth)."""
    import ast
    import inspect
    import tomllib
    from test_experiment import _write
    from woof import go_cli
    path = _write(tmp_path, d02="partial_nest = { k_top = 21 }")
    go_cli._refuse_partial_nests(path, tomllib.loads(path.read_text()))
    payload = tomllib.loads(path.read_text())
    with pytest.raises(go_cli.GoRefusal, match="d02 declares partial_nest"):
        go_cli._refuse_partial_nests(path, {**payload, "case_data": {}})
    (tmp_path / "adaptive").mkdir()
    adaptive = _write(tmp_path / "adaptive", shared="use_adaptive_time_step = true",
                      d02="partial_nest = { k_top = 21 }")
    try:
        loaded = tomllib.loads(adaptive.read_text())
        go_cli._refuse_partial_nests(adaptive, loaded)
    except go_cli.GoRefusal as error:
        assert "adaptive clock" in str(error)
    else:
        pytest.fail("an adaptive-clock band launched")
    (tmp_path / "plain").mkdir()
    plain = _write(tmp_path / "plain")
    go_cli._refuse_partial_nests(plain, tomllib.loads(plain.read_text()))
    body = ast.parse(textwrap.dedent(inspect.getsource(go_cli._go_launch)))
    called = {node.func.id for node in ast.walk(body)
              if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)}
    assert "_refuse_partial_nests" in called


# ---------------------------------------------------------------------------
# device gates
# ---------------------------------------------------------------------------

def _words(a):
    import cupy as cp
    return np.ascontiguousarray(cp.asnumpy(a)).view(np.uint32)


def _same(got, want, what):
    g, w = _words(got), _words(want)
    bad = np.flatnonzero(g.ravel() != w.ravel())
    assert bad.size == 0, f"{what}: {bad.size} of {g.size} words differ"


@requires_gpu
@pytest.mark.gpu
def test_partial_top_none_is_the_step_it_always_was():
    """dycore.step(partial_top=None) runs the identical step: ten steps of
    the gravity-wave parent, word for word."""
    _skip_strict()
    from woof.core import dycore
    from woof.verify.partial_nest_envelope import build
    _, parent_only, _ = build("gravity_wave")
    a, cfg = parent_only()
    b, _ = parent_only()
    for _ in range(10):
        dycore.step(a, cfg)
        dycore.step(b, cfg, partial_top=None)
    for name in ("u", "v", "w", "thp", "php", "mup", "p"):
        _same(getattr(a, name), getattr(b, name), name)


def _moist_rest(feedback=1):
    """A one-band moist rest state with uniform qv (no physics)."""
    from woof.verify import partial_nest_envelope as E
    case = dataclasses.replace(E.CASES["rest"], name="moist_rest",
                               qv=lambda z: 0.004 + 0.0 * np.asarray(z),
                               physics=dict(moist=True, mp_physics=0, moist_adv_opt=1))
    E.CASES["moist_rest"] = case
    try:
        nests, _, _ = E.build_chain("moist_rest", band_overrides={"feedback": feedback})
    finally:
        del E.CASES["moist_rest"]
    return nests[0]


@requires_gpu
@pytest.mark.gpu
def test_uniform_vapour_stays_uniform_through_the_interface(monkeypatch):
    """qv = const telescopes against the mass the acoustic loop moves
    through the interface (nest_top_scalar_face_flux/apply); with the
    interface flux removed the child's top level drifts."""
    _skip_strict()
    import cupy as cp
    from woof.core.partial_nest_run import ChildTop, run
    # A little flow through the interface: the rest state's own noise is
    # too quiet to show the missing flux, so tilt it with a uniform wind.

    def spread(nest):
        q = cp.asnumpy(nest.child.qv[:, 6:-6, 6:-6]).astype(np.float64)
        return float(np.abs(q - 0.004).max())

    nest = _moist_rest()
    assert nest.species and "qv" in nest.species
    nest.parent.w[nest.k] += np.float32(0.05)
    run(nest, run_seconds=360.0, time_step=12)
    with_flux = spread(nest)
    nest = _moist_rest()
    nest.parent.w[nest.k] += np.float32(0.05)
    monkeypatch.setattr(ChildTop, "scalars_after", lambda self, istage, dt: None)
    run(nest, run_seconds=360.0, time_step=12)
    without = spread(nest)
    assert with_flux < 1e-7, with_flux
    assert without > 10 * max(with_flux, 1e-9), (with_flux, without)


@requires_gpu
@pytest.mark.gpu
def test_the_extended_column_is_the_child_below_and_the_parent_above():
    _skip_strict()
    import cupy as cp
    from woof.core.nest_interp import sint
    from woof.core.partial_nest_physics import (ExtendedColumn,
                                                ExtendedColumnRadiation)
    from woof.core.physics import RadiationResult
    from woof.verify.partial_nest_envelope import build
    nest, _, _ = build("bubble")
    col = ExtendedColumn(nest)
    ext = col.refresh()
    k, nz = nest.k, nest.pcfg.nz
    assert ext.thp.shape[0] == nz and float(ext.p_top) == float(nest.parent.p_top)
    # Perturbations re-expressed on the column's base: within an ulp of
    # the total.
    np.testing.assert_allclose(cp.asnumpy(ext.thp[:k]), cp.asnumpy(nest.child.thp),
                               rtol=0, atol=6e-5)
    np.testing.assert_allclose(cp.asnumpy(ext.php[:k + 1]), cp.asnumpy(nest.child.php),
                               rtol=0, atol=1e-2)
    _same(ext.p[:k], nest.child.p, "p below")
    want = sint(cp.ascontiguousarray(nest.parent.p[k:]), nest.regs[""])
    _same(ext.p[k:], want, "p above")
    tot = sint(cp.ascontiguousarray(nest.parent.thp[k:] + nest.parent.thb[k:, None, None]),
               nest.regs[""])
    _same(ext.thp[k:], tot - ext.thb[k:, None, None], "theta above")
    # Column mass: the child's plus the constant mass above its interface.
    above = np.float32(nest.p_i - float(nest.parent.p_top))
    _same(ext.mub2d, nest.child.mub2d + above, "mub")
    seen = {}

    def inner(*, atmosphere, fields, state, cfg):
        seen["nz"] = state.p.shape[0]
        seen["atm"] = atmosphere["pressure"].shape[0]
        level = cp.arange(nz, dtype=cp.float32)[:, None, None] + 0 * state.p
        z2 = cp.zeros(state.p.shape[1:], dtype=cp.float32)
        return RadiationResult(rthratenlw=level, rthratensw=2 * level, swdown=z2, glw=z2)

    res = ExtendedColumnRadiation(inner, col)(atmosphere=None, fields={},
                                             state=nest.child, cfg=nest.ccfg)
    assert seen == {"nz": nz, "atm": nz}
    assert res.rthratenlw.shape == nest.child.p.shape
    assert float(res.rthratensw[k - 1].max()) == 2.0 * (k - 1)


def test_an_output_asked_of_the_wrapper_reaches_the_wrapped_adapter():
    """The driver asks for SWDDIR/SWDDIF and SWDOWNC/SWDDIRC by setting an
    attribute on the attached adapter; the wrapped one computes them."""
    from types import SimpleNamespace
    from woof.core.partial_nest_physics import ExtendedColumnRadiation
    inner, column = SimpleNamespace(surface_clearsky_requested=False), object()
    wrapper = ExtendedColumnRadiation(inner, column)
    wrapper.surface_direct_requested = True
    wrapper.surface_clearsky_requested = True
    assert inner.surface_direct_requested is inner.surface_clearsky_requested is True
    assert wrapper.inner is inner and wrapper.column is column
    assert set(vars(wrapper)) == {"inner", "column"}


@requires_gpu
@pytest.mark.gpu
def test_a_band_radiates_with_its_microphysics_cloud_radii(monkeypatch):
    """A Thompson band under RRTMG: the run passes its radiation calls, the
    driver holds the surface direct and clear-sky fluxes, and the extended
    column holds the band's cloud radii below the interface and the
    parent's above."""
    _skip_strict()
    import cupy as cp
    from woof.core.nest_interp import sint
    from woof.core.partial_nest_run import run
    from woof.verify import partial_nest_envelope as E
    case = E.CASES["moist_bubble"]
    monkeypatch.setitem(E.CASES, "moist_bubble", dataclasses.replace(
        case, physics=dict(case.physics, mp_physics=8, moist_cq=True)))
    nests, _, _ = E.build_chain("moist_bubble")
    nest, = nests
    run(nests, run_seconds=72.0, time_step=12)
    driver = nest.child.physics
    for name in ("surface_dni", "surface_dif", "surface_swdownc", "surface_swddirc"):
        assert float(getattr(driver, name).min()) > 0.0, name
    # Planted radii, away from the allocation background.
    ramp = cp.arange(nest.child.p.size, dtype=cp.float32).reshape(nest.child.p.shape) % 40
    for i, name in enumerate(("effc", "effi", "effs")):
        getattr(nest.child, name)[...] = 10.0 + 5 * i + ramp
        parent = getattr(nest.parent, name)
        parent[...] = (20.0 + 5 * i + cp.arange(parent.size, dtype=cp.float32)
                       .reshape(parent.shape) % 37)
    ext, k = nest.extended.refresh(), nest.k
    for name in ("effc", "effi", "effs"):
        _same(getattr(ext, name)[:k], getattr(nest.child, name), f"{name} below")
        _same(getattr(ext, name)[k:], sint(cp.ascontiguousarray(
            getattr(nest.parent, name)[k:]), nest.regs[""]), f"{name} above")
    # A parent of another scheme: its radii stay out of the band's column.
    background = {"effc": 2.49, "effi": 4.99, "effs": 9.99}
    for name, value in background.items():
        getattr(nest.extended.state, name)[...] = value
    monkeypatch.setattr(nest, "pcfg", dataclasses.replace(nest.pcfg, mp_physics=10))
    ext = nest.extended.refresh()
    for name, value in background.items():
        _same(getattr(ext, name)[:k], getattr(nest.child, name), f"{name} below, mixed")
        assert (cp.asnumpy(getattr(ext, name)[k:]) == np.float32(value)).all(), name


@requires_gpu
@pytest.mark.gpu
def test_the_external_mode_filter_reads_the_bands_column_mass_tendency(monkeypatch):
    """emdiv on a band: MUDF is the change of the column mass over the last
    substep, the interface flux in it, and zero on the specified frame; the
    filter acts on the band's winds."""
    _skip_strict()
    import cupy as cp
    from woof.core.partial_nest_run import ChildTop, run
    from woof.verify import partial_nest_envelope as E
    case, inner, seen = E.CASES["gravity_wave"], ChildTop.acoustic_launch, {}

    def recording(self, dtau, coefficients, istage):
        launch, child = inner(self, dtau, coefficients, istage), self.nest.child

        def substep(*, first):
            before = child.mu_pp.copy()
            launch(first=first)
            seen["mudf"] = cp.asnumpy(child.scratch(child.mup.shape, "acoustic_mudf"))
            seen["rate"] = cp.asnumpy(child.mu_pp - before) / np.float32(dtau)
            seen["flux"] = float(cp.abs(self.nest.top.ww_pp + self.nest.top.ww_rf).max())
            seen["ulp"] = float(np.spacing(np.float32(float(cp.abs(child.mu_pp).max())))) / dtau
        return substep

    winds = {}
    for emdiv in (0.0, 0.01):
        monkeypatch.setitem(E.CASES, "gravity_wave", dataclasses.replace(
            case, physics=dict(case.physics, emdiv=emdiv)))
        with monkeypatch.context() as m:
            if emdiv:
                m.setattr(ChildTop, "acoustic_launch", recording)
            nest, _, _ = E.build("gravity_wave")
            run(nest, run_seconds=72.0, time_step=12)
        winds[emdiv] = cp.asnumpy(nest.child.u)
        assert np.isfinite(winds[emdiv]).all()
    mudf, rate = seen["mudf"], seen["rate"]
    frame = np.ones(mudf.shape, dtype=bool)
    frame[1:-1, 1:-1] = False
    assert (mudf[frame] == 0.0).all()
    assert seen["flux"] > 0.0 and np.abs(mudf).max() > 0.0
    np.testing.assert_allclose(mudf[~frame], rate[~frame], rtol=0, atol=2 * seen["ulp"])
    assert (winds[0.0] != winds[0.01]).any()
    assert np.abs(winds[0.01] - winds[0.0]).max() < 0.05


@requires_gpu
@pytest.mark.gpu
def test_a_two_band_chain_stays_at_rest():
    _skip_strict()
    import cupy as cp
    from woof.core.partial_nest_run import run
    from woof.verify.partial_nest_envelope import build_chain
    nests, _, _ = build_chain("chain_rest")
    assert len(nests) == 2 and nests[1].parent is nests[0].child
    run(nests, run_seconds=1800.0, time_step=36)
    for n in nests:
        assert np.isfinite(cp.asnumpy(n.child.w)).all()
        assert float(cp.abs(n.child.w).max()) < 5e-3


@requires_gpu
@pytest.mark.gpu
def test_execute_experiment_is_the_standalone_driver():
    """The band declared on a DomainConfig, realized on the idealized tree
    and run by execute_experiment, is word for word the standalone run."""
    _skip_strict()
    from types import SimpleNamespace
    from woof.core.grid import make_base_state, make_vertical_coord
    from woof.core.model import execute_experiment
    from woof.core.partial_nest_run import chain_experiment, child_config, run
    from woof.verify import partial_nest_envelope as E
    from woof.verify.cases.nest_ideal_common import assemble_idealized_tree
    seconds = 120.0
    nest_ref, _, _ = E.build("gravity_wave")
    run(nest_ref, run_seconds=seconds, time_step=12)
    case = E.CASES["gravity_wave"]
    g = E.GEOMETRY
    rcfg = E._root_cfg(g, case)
    coord = make_vertical_coord(g["nz"], hybrid_opt=2, etac=g["etac"])
    base = make_base_state(coord, case.sounding, p_surf=rcfg.p_surf, ztop=rcfg.ztop)
    band = nest_ref.band
    cfull_cfg = child_config(rcfg, band)
    exp = chain_experiment(rcfg, [(band, cfull_cfg)], run_seconds=seconds, time_step=12)
    exp = dataclasses.replace(exp, domains=(
        exp.domains[0], dataclasses.replace(exp.domains[1], partial_nest=band)))
    root = E._init(rcfg, coord, base, case, 0.0, 0.0, cells=g["ratio"])
    x0 = (band.i_parent_start - 1) * rcfg.dx
    y0 = (band.j_parent_start - 1) * rcfg.dy

    def child_init(dc, parent):
        return SimpleNamespace(state=E._init(dc.run, coord, base, case, x0, y0))

    grids = [SimpleNamespace(latlon_mass=lambda: (None, None))] * 2
    model = assemble_idealized_tree(exp, root, grids=grids, child_initializer=child_init,
                                    coupler_factory=lambda node: None,
                                    domain_preparer=lambda *a: None, coord=coord)
    execute_experiment(model, validate_state=False, pool_trim_per_period=False)
    child = model.node(2).state
    for name in ("u", "v", "w", "thp", "php", "mup"):
        _same(getattr(child, name), getattr(nest_ref.child, name), "child " + name)
        _same(getattr(model.node(1).state, name), getattr(nest_ref.parent, name),
              "parent " + name)
