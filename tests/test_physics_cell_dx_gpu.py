"""``physics_cell_dx`` on the device: the two orographic drags, through the generic column seam.

* Unset and on against off with every spacing equal to the nominal: identical words.
* Unset on a graded mesh: the words of on for the YSU drag, of off for GSL's.
* Graded: the drag's launch is recorded with the seam's own inputs and
  replayed once per spacing with one scalar ``dx``; a column's words must be
  those of the replay at its own spacing.
"""
from __future__ import annotations

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

import mpas_column_physics_cases as cases  # noqa: E402
from woof.core import terrain_drag  # noqa: E402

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


@pytest.mark.parametrize("drag,default", [("ysu-wrf471", "true"), ("gsl", "false")])
def test_unset_a_graded_mesh_runs_the_drags_default(drag, default):
    unset, true, false = (_seam(drag, value, SPACING) for value in (None, True, False))
    assert [seam.drag_spacing for seam in (unset, true, false)] == [
        "per cell" if default == "true" else "one", "per cell", "one"]
    unset, true, false = (cases.run(cp, seam, STEPS, NCOL) for seam in (unset, true, false))
    same, other = (true, false) if default == "true" else (false, true)
    _same(same, unset, drag)
    with pytest.raises(AssertionError):
        _same(other, unset, drag)


def test_a_state_from_before_the_per_cell_drag_is_refused_by_name():
    unset = _seam("ysu-wrf471", None, SPACING)
    state = unset.export_state()
    assert state["identity"]["orographic_drag_spacing"] == "per cell"
    unset.restore_state(state)
    older = {**state, "identity": {k: v for k, v in state["identity"].items() if k != "orographic_drag_spacing"}}
    with pytest.raises(ValueError, match="orographic drag read the mesh's finest"):
        unset.restore_state(older)
    # Where nothing changed, the identity did not either.
    uniform = np.full(NCOL, 12000.0, np.float32)
    for seam in (_seam("ysu-wrf471", None, uniform), _seam("gsl", None, SPACING)):
        assert "orographic_drag_spacing" not in seam.export_state()["identity"]


def _same(off, on, label):
    for step, (a, b) in enumerate(zip(off, on)):
        for group in (None, "scalar_rates", "species", "receipt"):
            left, right = (a, b) if group is None else (a[group], b[group])
            for name, value in left.items():
                if isinstance(value, np.ndarray):
                    assert value.tobytes() == right[name].tobytes(), (
                        f"{label} step {step} {name}")


def _copy(value):
    if isinstance(value, cp.ndarray):
        return value.copy()
    if isinstance(value, dict):
        return {key: _copy(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(_copy(item) for item in value)
    return value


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
