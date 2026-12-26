"""``physics_cell_dx`` on the device: the two orographic drags, through the generic column seam.

* Unset and on against off with every spacing equal to the nominal: identical words.
* Unset on a graded mesh: the words of on.
* Graded: the drag's launch is recorded with the seam's own inputs and
  replayed once per spacing with one scalar ``dx``; a column's words must be
  those of the replay at its own spacing.
"""
from __future__ import annotations

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

import mpas_column_physics_cases as cases  # noqa: E402
from woof.core import physics, physics_cell_dx, terrain_drag  # noqa: E402

NCOL = 13
STEPS = 2
#: 2 to 26 km: below, inside and above GSL's 1-12 and 3-13 km tapers.
SPACING = np.linspace(2000.0, 26000.0, NCOL).astype(np.float32)
DRAGS = {
    "ysu-wrf471": ({"gwd_opt": 1, "gwdo_version": "wrf_471"}, "launch_gwdo"),
    "gsl": ({"gwd_opt": 3}, "launch_gwdo_gsl"),
}


def _seam(drag, on, spacing):
    """``on``: physics_cell_dx, None to leave it unset."""
    physics = dict(cases.selections(("drag",))["drag.gwdo"], **DRAGS[drag][0],
                   **({} if on is None else {"physics_cell_dx": on}))
    return cases.build(physics, ncol=NCOL, dx_column_m=spacing)


@pytest.mark.parametrize("drag", sorted(DRAGS))
def test_a_uniform_mesh_keeps_every_word(drag):
    uniform = np.full(NCOL, 12000.0, np.float32)
    off = cases.run(cp, _seam(drag, False, uniform), STEPS, NCOL)
    for value in (True, None):
        _same(off, cases.run(cp, _seam(drag, value, uniform), STEPS, NCOL), f"{drag} {value}")


@pytest.mark.parametrize("drag", sorted(DRAGS))
def test_unset_a_graded_mesh_runs_the_per_cell_drag(drag, monkeypatch):
    # True also moves the gust; hold it, so that only the drag is compared.
    monkeypatch.setattr(physics, "physics_dx", lambda cfg, driver, shape: cfg.dx)
    unset, true, false = (_seam(drag, value, SPACING) for value in (None, True, False))
    assert [seam.drag_spacing for seam in (unset, true, false)] == ["per cell", "per cell", "one"]
    unset, true, false = (cases.run(cp, seam, STEPS, NCOL) for seam in (unset, true, false))
    _same(true, unset, drag)
    with pytest.raises(AssertionError):
        _same(false, unset, drag)


def test_a_state_from_before_the_per_cell_drag_keeps_one_spacing_unless_the_key_asks_for_the_other():
    unset = _seam("ysu-wrf471", None, SPACING)
    state = unset.export_state()
    assert state["identity"]["orographic_drag_spacing"] == "per cell"
    unset.restore_state(state)
    older = {**state, "identity": {k: v for k, v in state["identity"].items() if k != "orographic_drag_spacing"}}
    with pytest.raises(ValueError, match="orographic drag read the mesh's finest"):
        _seam("ysu-wrf471", True, SPACING).restore_state(older)
    unset.restore_state(older)
    assert unset.drag_spacing == "one" and unset._driver.drag_keeps_one_spacing
    assert "orographic_drag_spacing" not in unset.export_state()["identity"]
    # Where nothing changed, the identity did not either.
    uniform = np.full(NCOL, 12000.0, np.float32)
    for seam in (_seam("ysu-wrf471", None, uniform), _seam("gsl", None, uniform)):
        assert "orographic_drag_spacing" not in seam.export_state()["identity"]


def _same(off, on, label):
    for step, (a, b) in enumerate(zip(off, on)):
        for group in (None, "scalar_rates", "species", "receipt"):
            left, right = (a, b) if group is None else (a[group], b[group])
            for name, value in left.items():
                if isinstance(value, np.ndarray):
                    assert value.tobytes() == right[name].tobytes(), (
                        f"{label} step {step} {name}")


SURFACES = {
    "revised-mm5": ("revised-mm5", {}), "mm5": ("classic-mm5", {}), "px": ("pleim-xiu", {}), "mynn": ("mynn", {}),
}


def _surface_run(surface, spacing, on=True, chunk=None):
    name, extra = SURFACES[surface]
    physics_keys = dict(cases.selections(("surface_layer",))[f"surface_layer.{name}"], **extra,
                        **({"physics_cell_dx": True} if on else {}))
    seam = cases.build(physics_keys, ncol=NCOL, dx_column_m=spacing,
                       extra_surface=cases.SURFACE_PARTNERS.get(f"surface_layer.{name}"))
    if chunk is not None:
        seam._driver.state._mynn_rank_column_chunk = chunk
    return cases.run(cp, seam, STEPS, NCOL)


def _arrays(frame):
    for group, value in frame.items():
        for name, array in (value.items() if isinstance(value, dict) else ((group, value),)):
            if isinstance(array, np.ndarray) and array.ndim and array.shape[-1] == NCOL:
                yield f"{group}:{name}", array


@pytest.mark.parametrize("surface", sorted(SURFACES))
def test_a_uniform_mesh_keeps_every_surface_word(surface):
    uniform = np.full(NCOL, 12000.0, np.float32)
    off, on = _surface_run(surface, uniform, on=False), _surface_run(surface, uniform)
    for step, (a, b) in enumerate(zip(off, on)):
        right = dict(_arrays(b))
        for name, value in _arrays(a):
            assert value.tobytes() == right[name].tobytes(), f"{surface} step {step} {name}"


@pytest.mark.parametrize("surface", sorted(SURFACES))
def test_a_graded_surface_column_is_the_run_at_its_own_spacing(surface, monkeypatch):
    graded = [dict(_arrays(frame)) for frame in _surface_run(surface, SPACING)]
    spread = 0
    for column in (0, 4, 8, NCOL - 1):
        # The same run with one scalar where the switch hands the column array; every other reader keeps dx_m.
        spacing = float(SPACING[column])
        with monkeypatch.context() as patch:
            for module in (physics, physics_cell_dx):
                patch.setattr(module, "physics_dx", lambda cfg, driver, shape: spacing)
            single = [dict(_arrays(frame)) for frame in _surface_run(surface, SPACING)]
        for step, (a, b) in enumerate(zip(graded, single)):
            for name, value in a.items():
                assert value[..., column].tobytes() == b[name][..., column].tobytes(), f"{surface} {step} {name}"
                spread += int(value.tobytes() != b[name].tobytes())
    assert spread, "the spacing reached nothing"


def test_the_mynn_boundary_layer_reads_the_columns_in_any_piece(monkeypatch):
    step, seen = physics.mynn_pbl_step, []

    def record(*args, **kwargs):
        seen.append(cp.asnumpy(kwargs["dx"]).ravel())
        return step(*args, **kwargs)

    monkeypatch.setattr(physics, "mynn_pbl_step", record)
    whole, pieces = _surface_run("mynn", SPACING), _surface_run("mynn", SPACING, chunk=5)
    assert seen and all(np.array_equal(dx, SPACING) for dx in seen)
    for a, b in zip(whole, pieces):
        right = dict(_arrays(b))
        for name, value in _arrays(a):
            assert value.tobytes() == right[name].tobytes(), name


def _copy(value):
    if isinstance(value, cp.ndarray):
        return value.copy()
    if isinstance(value, dict):
        return {key: _copy(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(_copy(item) for item in value)
    return value


def test_the_perturbed_mynn_surface_layer_reads_each_spacing(monkeypatch):
    """spp_pbl builds its unit from edited source, so it is launched here on the seam's own inputs."""
    from woof.core.mynn_sfclay import MYNN_SURFACE_OUTPUTS
    launch, calls = physics.launch_mynn_surface_layer, []

    def record(inputs, mol, ustm, result, **kwargs):
        calls.append((_copy(inputs), mol.copy(), ustm.copy(), type(result), kwargs))
        launch(inputs, mol, ustm, result, **kwargs)

    monkeypatch.setattr(physics, "launch_mynn_surface_layer", record)
    _surface_run("mynn", SPACING)
    inputs, mol, ustm, kind, kwargs = calls[-1]
    pattern = cp.asarray(np.linspace(-0.4, 0.4, NCOL), cp.float32).reshape(mol.shape)

    def run(dx):
        result = kind(**{name: cp.zeros_like(mol) for name in MYNN_SURFACE_OUTPUTS})
        launch(_copy(inputs), mol.copy(), ustm.copy(), result,
               **dict(kwargs, dx=dx, spp_pbl=1, pattern_spp_pbl=pattern))
        return np.stack([cp.asnumpy(getattr(result, name)).ravel() for name in MYNN_SURFACE_OUTPUTS])

    graded = run(cp.asarray(SPACING).reshape(mol.shape))
    single = [run(float(spacing)) for spacing in SPACING]
    for column, alone in enumerate(single):
        assert graded[:, column].tobytes() == alone[:, column].tobytes(), column
    assert (graded != single[0]).any(), "the spacing reached nothing"


@pytest.mark.parametrize("drag", sorted(DRAGS))
def test_a_graded_column_is_the_run_at_its_own_spacing(drag, monkeypatch):
    name = DRAGS[drag][1]
    launch, calls = getattr(terrain_drag, name), []

    def record(atmosphere, du, dv, **kwargs):
        before = _copy(atmosphere), du.copy(), dv.copy(), _copy(kwargs)
        launch(atmosphere, du, dv, **kwargs)
        calls.append((before, cp.asnumpy(du), cp.asnumpy(dv)))

    monkeypatch.setattr(terrain_drag, name, record)
    cases.run(cp, _seam(drag, True, SPACING), STEPS, NCOL)
    assert calls
    dragged = spread = 0
    for (atmosphere, du0, dv0, kwargs), du, dv in calls:
        np.testing.assert_array_equal(cp.asnumpy(kwargs["dx"]).ravel(), SPACING)
        dragged += int((du != cp.asnumpy(du0)).any(axis=0).sum())
        nominal = None
        for column, spacing in enumerate(SPACING):
            u, v = du0.copy(), dv0.copy()
            launch(_copy(atmosphere), u, v, **dict(_copy(kwargs), dx=float(spacing)))
            u, v = cp.asnumpy(u), cp.asnumpy(v)
            assert u[..., column].tobytes() == du[..., column].tobytes()
            assert v[..., column].tobytes() == dv[..., column].tobytes()
            nominal = u if nominal is None else nominal
        spread += int((du != nominal).any(axis=0).sum())
    assert dragged, "no column was dragged, so nothing was compared"
    assert spread, "the spacing reached nothing"


@pytest.mark.parametrize("surface", ["mynn", "revised-mm5"])
def test_unset_the_hex_backend_runs_the_gust_and_mynn_per_cell_in_correct_mode(surface):
    from types import SimpleNamespace

    from woof.hex.cuda_suite_physics_v841 import PersistentSuiteCudaPhysicsBackendV841 as Backend

    def run(value, mode=None, spacing=SPACING, checkpoint=None):
        name, extra = SURFACES[surface]
        keys = dict(cases.selections(("surface_layer",))[f"surface_layer.{name}"], **extra,
                    **({} if value is None else {"physics_cell_dx": value}))
        seam = cases.build(keys, ncol=NCOL, dx_column_m=spacing,
                           extra_surface=cases.SURFACE_PARTNERS.get(f"surface_layer.{name}"))
        if mode is not None:
            backend = object.__new__(Backend)
            backend._constructor = SimpleNamespace(physics_mode=mode)
            backend._bind_scheme_spacing(seam)
            backend._seam = seam
            if checkpoint is not None:
                backend._follow_scheme_rule(backend._scheme_rule_of(checkpoint))
        return cases.run(cp, seam, STEPS, NCOL)

    on, off = run(True), run(False)
    with pytest.raises(AssertionError):
        _same(on, off, surface)
    _same(on, run(None, "correct"), surface)
    _same(off, run(None, "exact"), surface)
    _same(off, run(None, "correct", checkpoint={}), surface)
    uniform = np.full(NCOL, 12000.0, np.float32)
    _same(run(None, spacing=uniform), run(None, "correct", spacing=uniform), surface)
