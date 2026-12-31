"""The LES-nest box perturbation (woof/core/box_perturbation.py).

Schema, the OFF contract at the coupler seam, the box layout, Ma & Senocak
(2023) Eq. 8 and the pseudo-gravity option, and both modes on a small
state: every face's rates are zero-mean, sit only in its strip, hold for
``lref / Um`` +/- 10 %, and reach theta through the tendency (``source``) or
the state (``direct``).  Runs on whichever backend the process selected.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from woof.config import RunConfig, validate_run_config
from woof.core import box_perturbation as bp
from woof.core import constants as c


def _cfg(**overrides):
    keys = dict(
        nx=48, ny=40, nz=12, dx=100.0, dy=100.0, ztop=3000.0, dt=1.0,
        run_seconds=60.0, nested=True, km_opt=2, isfflx=1,
        sf_sfclay_physics=1, sf_surface_physics=0, bl_pbl_physics=0,
        moist=False, mp_physics=0, hybrid_opt=0, h_sca_adv_order=5)
    keys.update(overrides)
    return RunConfig(**keys)


# -- schema -------------------------------------------------------------------

def test_default_is_off_and_valid():
    cfg = _cfg()
    assert cfg.box_perturbation == "off"
    validate_run_config(cfg)


@pytest.mark.parametrize("bad, match", [
    (dict(box_perturbation="both"), "box_perturbation must be one of"),
    (dict(box_perturbation_seed=-1), "seed"),
    (dict(box_perturbation_faces="west,up"), "box_perturbation_faces"),
    (dict(box_perturbation_layers=(1, 2)), "box_perturbation_layers"),
    (dict(box_perturbation_layers=(0,)), ">= 1"),
    (dict(box_perturbation="source", box_perturbation_offset=(0,)), "spec_zone"),
    (dict(box_perturbation_box_cells=(4,)), "box_cells"),
    (dict(box_perturbation_depth=-5.0), "box_perturbation_depth"),
    (dict(box_perturbation_richardson=0.0), "richardson"),
    (dict(box_perturbation_intensity=float("nan")), "intensity"),
])
def test_keys_fail_loud_even_when_off(bad, match):
    with pytest.raises(ValueError, match=match):
        validate_run_config(_cfg(**bad))


def test_on_requires_a_nest_child_and_one_seeding():
    with pytest.raises(ValueError, match="nested = true"):
        validate_run_config(_cfg(nested=False, specified=True,
                                 box_perturbation="source"))
    with pytest.raises(ValueError, match="choose one"):
        validate_run_config(_cfg(box_perturbation="direct",
                                 inflow_perturbation=True))
    validate_run_config(_cfg(box_perturbation="direct",
                             box_perturbation_faces="west,south",
                             box_perturbation_layers=(3, 2, 2, 1),
                             box_perturbation_offset=(5,),
                             box_perturbation_box_cells=(4, 2)))


# -- the coupler seam -----------------------------------------------------------

class _Cfg:
    def __init__(self, run, grid_id=2):
        self.run = run
        self.grid_id = grid_id
        self.i_parent_start = 3
        self.j_parent_start = 3
        self.parent_grid_ratio = 3


class _Node:
    def __init__(self, run, parent=None, state=None):
        self.cfg = _Cfg(run)
        self.parent = parent
        self.state = state


def test_off_builds_nothing():
    assert bp.build_box_perturbation(_Node(_cfg(), parent=_Node(_cfg()))) is None


def test_auto_depth_needs_a_pbl_parent():
    child = _Node(_cfg(box_perturbation="source"),
                  parent=_Node(_cfg(bl_pbl_physics=0)))
    with pytest.raises(ValueError, match="PBL scheme"):
        bp.build_box_perturbation(child)
    child = _Node(_cfg(box_perturbation="source", box_perturbation_depth=600.0),
                  parent=_Node(_cfg(bl_pbl_physics=0)))
    assert isinstance(bp.build_box_perturbation(child), bp.BoxPerturbation)


# -- layout and box arithmetic -------------------------------------------------

def _cover(layout, ny, nx):
    hits = np.zeros((ny, nx), dtype=int)
    for y0, y1, x0, x1, _n in layout.values():
        hits[y0:y1, x0:x1] += 1
    return hits


def test_strips_fit_and_never_overlap_at_corners():
    layers = bp.per_face((3, 2, 1, 2), "l")
    offsets = bp.per_face((4,), "o")
    layout = bp.strip_layout(bp.FACES, 48, 40, layers, offsets, 4)
    hits = _cover(layout, 40, 48)
    assert hits.max() == 1
    y0, y1, x0, x1, n = layout["west"]
    assert (x0, x1) == (4, 16) and (y1 - y0) == 4 * n
    y0, y1, x0, x1, n = layout["south"]
    assert (y0, y1) == (4, 8) and x0 >= 16 and x1 <= 48 - 4 - 8
    # Nothing inside the offset rows.
    assert hits[:4].sum() == hits[-4:].sum() == hits[:, :4].sum() == 0


def test_a_strip_that_does_not_fit_is_refused():
    with pytest.raises(ValueError, match="does not fit"):
        bp.strip_layout(bp.FACES, 20, 20, bp.per_face((3,), "l"),
                        bp.per_face((4,), "o"), 4)


@pytest.mark.parametrize("face", bp.FACES)
def test_box_means_and_expansion_are_inverse_layouts(face):
    rng = np.random.default_rng(3)
    h, v, nzb, n_along, layers = 3, 2, 2, 5, 2
    values = rng.normal(size=(nzb, n_along, layers))
    cells = bp.expand_boxes(values, face, h, v)
    along_y = face in ("west", "east")
    assert cells.shape == (nzb * v, (n_along if along_y else layers) * h,
                           (layers if along_y else n_along) * h)
    np.testing.assert_allclose(bp.box_means(cells, face, h, v), values)
    # Layer 0 is the one nearest the face.
    edge = {"west": cells[:, :, 0], "east": cells[:, :, -1],
            "south": cells[:, 0, :], "north": cells[:, -1, :]}[face]
    np.testing.assert_allclose(edge[::v, ::h], values[:, :, 0])


def test_eq8_amplitude_and_pseudo_gravity():
    um = np.array([0.0, 2.0, 5.0])
    got = bp.box_amplitude(um, 50.0, richardson=0.042, theta_ref=300.0,
                           intensity=0.0)
    np.testing.assert_allclose(got, 0.042 * um**2 * 300.0 / (c.G * 50.0))
    pseudo = bp.box_amplitude(um, 50.0, richardson=0.042, theta_ref=300.0,
                              intensity=0.002)
    np.testing.assert_allclose(pseudo, [0.0, 0.6, 0.6])


def test_draws_are_keyed_and_bounded():
    a = bp.draw_cells(1, 2, "west", 3, (4, 5))
    np.testing.assert_array_equal(a, bp.draw_cells(1, 2, "west", 3, (4, 5)))
    assert not np.array_equal(a, bp.draw_cells(1, 2, "west", 4, (4, 5)))
    assert not np.array_equal(a, bp.draw_cells(1, 2, "east", 3, (4, 5)))
    assert a.min() >= -1.0 and a.max() < 1.0
    f = bp.interval_factor(1, 2, "west", 3)
    assert 0.9 <= f <= 1.1


# -- both modes on a small state -----------------------------------------------

class _State:
    def __init__(self, cp, nz, ny, nx, u=4.0, v=-2.0):
        # Full levels every 100 m: half levels at 50, 150, ...
        self.phb = cp.asarray(
            np.tile((np.arange(nz + 1) * 100.0 * c.G)[:, None, None],
                    (1, ny, nx)).astype(np.float32))
        self.u = cp.asarray(np.full((nz, ny, nx + 1), u, dtype=np.float32))
        self.v = cp.asarray(np.full((nz, ny + 1, nx), v, dtype=np.float32))
        self.thp = cp.zeros((nz, ny, nx), dtype=cp.float32)
        self.qv = None
        self.use_theta_m = 0
        self.has_msf = False
        self.mub2d = cp.full((ny, nx), 80000.0, dtype=cp.float32)
        self.mup = cp.full((ny, nx), 500.0, dtype=cp.float32)
        self.c1h = cp.ones(nz, dtype=cp.float32)
        self.c2h = cp.zeros(nz, dtype=cp.float32)
        self.elapsed_seconds = 0.0


def _built(cp, mode, **keys):
    run = _cfg(box_perturbation=mode, box_perturbation_depth=600.0,
               box_perturbation_box_cells=(4, 2), **keys)
    validate_run_config(run)
    state = _State(cp, run.nz, run.ny, run.nx)
    node = _Node(run, parent=_Node(_cfg(bl_pbl_physics=1)), state=state)
    box = bp.build_box_perturbation(node)
    box.at_force(node)
    assert state._box_perturbation is box
    return box, state, run


def _host(cp, a):
    return cp.asnumpy(a) if hasattr(cp, "asnumpy") else np.asarray(a)


def test_refresh_puts_zero_mean_rates_in_the_strips_only():
    cp = pytest.importorskip("cupy")
    box, state, run = _built(cp, "source")
    box.before_step(state, run)
    rate = _host(cp, box.rate).astype(np.float64)
    assert np.all(rate[6:] == 0.0)                     # 600 m: 6 levels
    layout = bp.strip_layout(bp.FACES, run.nx, run.ny, box.layers,
                             box.offsets, 4)
    inside = np.zeros(rate.shape, dtype=bool)
    for face, (y0, y1, x0, x1, _n) in layout.items():
        strip = rate[:6, y0:y1, x0:x1]
        assert abs(strip.mean()) < 1e-6 * np.abs(strip).max(), face
        assert np.count_nonzero(strip) == strip.size, face
        inside[:6, y0:y1, x0:x1] = True
    assert np.all(rate[~inside] == 0.0)
    um = math.hypot(4.0, 2.0)
    lref = math.hypot(400.0, 400.0)
    for face in bp.FACES:
        row = box.receipt_rows[face]
        assert row["um_face_ms"] == pytest.approx(um)
        assert 0.9 * lref / um <= row["interval_s"] <= 1.1 * lref / um
        assert row["dtheta_max_k"] == pytest.approx(
            0.042 * um * um * 300.0 / (c.G * 200.0), rel=1e-6)
    # The held rates stay until the face's interval has passed.
    before = rate.copy()
    state.elapsed_seconds = 10.0
    box.before_step(state, run)
    np.testing.assert_array_equal(_host(cp, box.rate), before.astype(np.float32))
    state.elapsed_seconds = 1000.0
    box.before_step(state, run)
    assert not np.array_equal(_host(cp, box.rate), before.astype(np.float32))


def test_inflow_mode_holds_leaving_faces_at_zero():
    cp = pytest.importorskip("cupy")
    box, state, run = _built(cp, "source", box_perturbation_faces="inflow")
    box.before_step(state, run)
    rate = _host(cp, box.rate)
    layout = bp.strip_layout(bp.FACES, run.nx, run.ny, box.layers,
                             box.offsets, 4)
    # u = +4 enters west, v = -2 enters north.
    for face, entering in (("west", True), ("east", False),
                           ("south", False), ("north", True)):
        y0, y1, x0, x1, _n = layout[face]
        assert bool(np.any(rate[:, y0:y1, x0:x1])) is entering, face
        assert box.receipt_rows[face]["active"] is entering


def test_source_mode_folds_the_coupled_rate_into_the_theta_tendency():
    cp = pytest.importorskip("cupy")
    box, state, run = _built(cp, "source")
    box.before_step(state, run)
    assert not np.any(_host(cp, state.thp))
    held = box.fold(state, run, None)
    rth = _host(cp, held.slow["rth_t"]).astype(np.float64)
    want = _host(cp, box.rate).astype(np.float64) * 80500.0
    np.testing.assert_allclose(rth, want, rtol=1e-6)


def test_direct_mode_adds_rate_times_dt_to_theta():
    cp = pytest.importorskip("cupy")
    box, state, run = _built(cp, "direct")
    box.before_step(state, run)
    assert box.fold(state, run, "base") == "base"
    np.testing.assert_array_equal(
        _host(cp, state.thp),
        _host(cp, box.rate) * np.float32(run.dt))


def test_the_same_seed_gives_the_same_bits():
    cp = pytest.importorskip("cupy")
    one, s1, run = _built(cp, "source")
    two, s2, _ = _built(cp, "source")
    one.before_step(s1, run)
    two.before_step(s2, run)
    np.testing.assert_array_equal(_host(cp, one.rate), _host(cp, two.rate))
