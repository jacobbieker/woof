"""``cumulus_cell_dx`` on the device, every served scheme, through the generic column seam.

* Off against on with every spacing equal to the nominal: identical words.
* Graded: each scheme's launch is recorded with the seam's own inputs and
  replayed once per spacing with one scalar ``dx``; a column's words must be
  those of the replay at its own spacing.
"""
from __future__ import annotations

import dataclasses
import importlib

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

import mpas_column_physics_cases as cases  # noqa: E402
from woof.core.cumulus_cell_dx import CELL_DX_CU_SCHEMES, DX_READ_ONLY_WITH, is_column  # noqa: E402

NCOL = 13
STEPS = 3
#: 3 to 27 km, both sides of MSKF's and KSAS's own thresholds.
SPACING = np.linspace(3000.0, 27000.0, NCOL).astype(np.float32)
#: CAM's closure time is flat under 45.8 km (600 s of 3600 s * dx / 275 km).
SPACINGS = {7: np.linspace(3000.0, 123000.0, NCOL).astype(np.float32)}
LAUNCHERS = {1: ("kf", "launch_kf"), 99: ("kf", "launch_kf_old"),
             10: ("kf", "launch_kfcup_columns"), 11: ("mskf", "launch_mskf"),
             14: ("sas", "launch_column"), 5: ("g3", "run_g3"),
             7: ("camzm", "camzm_step"),
             96: ("column_cumulus", "launch_columns")}
WORKSPACES = ("workspace", "ws")


def _unstable(xp, plan, ncol=NCOL, seed=0):
    """``cases.profile`` with a deep, moist, conditionally unstable column."""
    fields, species = _PROFILE(xp, plan, ncol, seed)
    z = np.linspace(0.0, cases.ZTOP, cases.NZ + 1)
    zm = 0.5 * (z[1:] + z[:-1])
    theta = np.where(zm < 12000.0, 300.0 + 3.4e-3 * zm,
                     340.8 + 1.8e-2 * (zm - 12000.0))
    jitter = np.random.default_rng(3).standard_normal((cases.NZ, ncol))
    fields["theta"] = xp.asarray(
        (theta[:, None] * (1 + 2e-4 * jitter)).astype(np.float32))
    species["qv"] = xp.asarray(np.ascontiguousarray(
        (0.0185 * np.exp(-zm / 2800.0))[:, None] * (1 + 2e-3 * jitter),
        dtype=np.float32))
    w = 0.3 * np.sin(np.linspace(0.0, np.pi, cases.NZ + 1))
    fields["w"] = xp.asarray(np.ascontiguousarray(
        np.repeat(w[:, None], ncol, 1), dtype=np.float32))
    return fields, species


_PROFILE = cases.profile


def _physics(cu, on):
    row = next(row for row in cases.selections(("cumulus",)).values()
               if row.get("cu_physics") == cu)
    needed = DX_READ_ONLY_WITH.get(cu)
    return dict(row, **({needed[0]: needed[1]} if needed else {}),
                **({"cumulus_cell_dx": True} if on else {}))


def _seam(cu, on, spacing):
    return cases.build(_physics(cu, on), ncol=NCOL, dx_column_m=spacing)


def _snap(value):
    if isinstance(value, cp.ndarray):
        return value.copy()
    if isinstance(value, dict):
        return {key: _snap(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(_snap(item) for item in value)
    return value


def _columns(value, out, path=""):
    """Every array of ``value`` whose last axis is the columns."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        value = {f.name: getattr(value, f.name)
                 for f in dataclasses.fields(value)}
    if isinstance(value, cp.ndarray):
        if value.ndim and value.shape[-1] == NCOL:
            out[path] = cp.asnumpy(value)
    elif isinstance(value, dict):
        for key, item in value.items():
            if key not in WORKSPACES:
                _columns(item, out, f"{path}/{key}")
    elif isinstance(value, (tuple, list)):
        for index, item in enumerate(value):
            _columns(item, out, f"{path}/{index}")
    return out


@pytest.fixture(autouse=True)
def _case(monkeypatch):
    monkeypatch.setattr(cases, "profile", _unstable)


@pytest.mark.parametrize("cu", sorted(CELL_DX_CU_SCHEMES))
def test_a_uniform_mesh_keeps_every_word(cu):
    uniform = np.full(NCOL, 12000.0, np.float32)
    off = cases.run(cp, _seam(cu, False, uniform), STEPS, NCOL)
    on = cases.run(cp, _seam(cu, True, uniform), STEPS, NCOL)
    for step, (a, b) in enumerate(zip(off, on)):
        for group in (None, "scalar_rates", "species", "receipt"):
            left, right = (a, b) if group is None else (a[group], b[group])
            for name, value in left.items():
                if isinstance(value, np.ndarray):
                    assert value.tobytes() == right[name].tobytes(), (
                        f"cu {cu} step {step} {name}")


@pytest.mark.parametrize("cu", sorted(CELL_DX_CU_SCHEMES))
def test_a_graded_column_is_the_run_at_its_own_spacing(cu, monkeypatch):
    module = importlib.import_module(f"woof.core.{LAUNCHERS[cu][0]}")
    name = LAUNCHERS[cu][1]
    launch, calls = getattr(module, name), []
    spacings = SPACINGS.get(cu, SPACING)

    def record(*args, **kwargs):
        before = _snap(args), _snap({key: item for key, item in kwargs.items()
                                     if key not in WORKSPACES})
        result = launch(*args, **kwargs)
        calls.append((before, _columns((result, args, kwargs), {})))
        return result

    monkeypatch.setattr(module, name, record)
    cases.run(cp, _seam(cu, True, spacings), STEPS, NCOL)
    assert calls

    def replay(before, spacing):
        args, kwargs = _snap(before)
        if cu == 96:
            slot = module.SC_FIELDS.index("dx")
            np.testing.assert_array_equal(
                cp.asnumpy(kwargs["sc"][:, slot]), spacings)
            kwargs["sc"][:, slot] = np.float32(spacing)
        else:
            assert is_column(kwargs["dx"])
            kwargs["dx"] = float(spacing)
        return _columns((launch(*args, **kwargs), args, kwargs), {})

    moved = False
    for before, graded in calls:
        for column, spacing in enumerate(spacings):
            alone = replay(before, spacing)
            for path, value in alone.items():
                if path.endswith("/dx"):
                    continue
                assert (graded[path][..., column].tobytes()
                        == value[..., column].tobytes()), (
                    f"cu {cu} {path} column {column} dx {spacing}")
        nominal = replay(before, 12000.0)
        moved |= any(nominal[path].tobytes() != graded[path].tobytes()
                     for path in nominal if not path.endswith("/dx"))
    assert moved, f"cu {cu}: the spacing reached nothing in this case"


def test_a_seam_without_a_column_spacing_refuses_at_construction():
    with pytest.raises(ValueError, match="needs dx_column_m"):
        cases.build(_physics(1, True), ncol=NCOL)
