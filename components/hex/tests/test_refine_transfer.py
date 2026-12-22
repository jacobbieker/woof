"""AMR C4: the exact carry of an epoch change, its operator file, and the scripted run's case checks."""

import json

import numpy as np
import pytest
from scipy.sparse import identity

from woof.hex import refine_prepare, refine_run
from woof.hex.moving_remap import ConservativeMap
from woof.hex.refine_amr import AmrRefusal
from woof.hex.refine_transfer import EpochCarry


def _carry(velocity="cell"):
    return EpochCarry(np.array([0, 2]), np.array([1, 3]), np.array([1]), np.array([4]), np.array([-1.0], np.float32),
                      velocity)


def test_the_operator_file_carries_the_epoch_change_and_a_moving_operator_does_not(tmp_path):
    path = tmp_path / "operator.npz"
    ConservativeMap(identity(4, format="csr"), np.ones(4), np.ones(4), {"order": 1}).save(path)
    assert EpochCarry.load(path) is None
    _carry("psichi").append(path)
    got = EpochCarry.load(path)
    assert got.velocity == "psichi"
    for name in EpochCarry.FIELDS:
        assert np.array_equal(getattr(got, name), getattr(_carry(), name)) and \
            getattr(got, name).dtype == getattr(_carry(), name).dtype
    assert ConservativeMap.load(path).overlap.nnz == 4   # the operator itself is unchanged


def test_carried_columns_are_the_old_words_and_a_moved_column_is_refused():
    old, new = np.arange(8, dtype=np.float32).reshape(2, 4), np.zeros((2, 3), np.float32)
    assert _carry().cells(new, old).tolist() == [[1, 0, 3], [5, 0, 7]]
    frozen = np.zeros((2, 3), np.float32)
    frozen.flags.writeable = False
    assert _carry().cells(frozen, old).tolist() == [[1, 0, 3], [5, 0, 7]]
    same = old[:, [1, 0, 3]]
    assert _carry().check_columns(old, same) == 0.0
    with pytest.raises(ValueError, match="vertical coordinate moved"):
        _carry().check_columns(old, same + 0.5)
    with pytest.raises(ValueError, match="velocity must be one of"):
        _carry("edge")


def _case(**changes):
    patch = {"id": "r1", "kind": "refine", "centre_lat": 35, "centre_lon": -98, "dx_km": 60, "size_km": 7200}
    case = {"start_time": "2025-05-19_12:00:00", "dt_seconds": 90, "n_levels": 55, "vertical_spec": "x.txt",
            "amr": {"base": {"background_km": 120}, "dx_min_km": 60},
            "schedule": [{"hours": 1, "add": patch}, {"hours": 3, "remove": "r1"}]}
    case.update(changes)
    return case


def _load(tmp_path, **changes):
    path = tmp_path / "case.json"
    path.write_text(json.dumps(_case(**changes)))
    return refine_run.load_case(path)


def test_the_case_resolves_and_drives_the_member_preparation(tmp_path):
    case = _load(tmp_path)
    assert case["amr"]["transition_cells"] == 32 and case["amr"]["velocity_remap"] == "cell"
    member = refine_run.member_case(case)
    assert member["mesh"]["fine_km"] == 60 and member["storm"]["initial_center_deg"] == [35.0, -98.0]
    assert "amr" not in member and "schedule" not in member


@pytest.mark.parametrize("changes, why", [
    ({"schedule": [{"hours": 1, "remove": "r1"}]}, "not live"),
    ({"schedule": [{"hours": 0, "remove": "r1"}]}, "in order"),
    ({"schedule": [{"hours": 1}]}, "either add"),
    ({"schedule": []}, "at least one"),
    ({"schedule": [{"hours": "one", "remove": "r1"}]}, "hours must be a number"),
    ({"schedule": [{"hours": 1, "add": "r1"}]}, "needs a patch"),
    ({"schedule": [{"hours": 1, "add": {"id": "r1"}}]}, "needs a patch"),
    ({"amr": {"base": {"background_km": 120}, "dx_min_km": 60, "colour": 1}}, "colour"),
    ({"amr": {"base": {"background_km": 120}, "dx_min_km": 60, "transition_cells": 8}}, "under 24"),
    ({"amr": {"base": {"background_km": 120}, "dx_min_km": 60, "velocity_remap": "edge"}}, "velocity_remap"),
    ({"physics_args": ["--physics-mode", "exact"]}, "physics-mode exact"),
    ({"physics_args": ["--physics-mode=exact"]}, "physics-mode exact"),
    ({"physics_args": ["--local-timestep"]}, "acoustic LTS"),
])
def test_a_case_that_cannot_run_is_refused_by_name(tmp_path, changes, why):
    with pytest.raises(AmrRefusal, match=why):
        _load(tmp_path, **changes)


def test_the_sampling_factor_is_the_finest_patch_s_for_every_epoch():
    assert refine_prepare.static_supersample(3.0) == 1
    assert refine_prepare.static_supersample(0.5) >= 3


@pytest.mark.parametrize("sign", ["positive", "signed"])
def test_the_terrain_remainder_is_closed_in_the_changed_columns_only(sign):
    from woof.hex.moving_vertical import HeightConservativeMap

    n, dzw = 6, np.full(4, 0.25)
    area = np.array([1.0, 2.0, 1.5, 1.0, 3.0, 2.0])
    heights = np.linspace(0.0, 8000.0, 5)[:, None]
    ground = np.array([0.0, 50.0, 100.0, 400.0, 0.0, 20.0])
    source = ground + heights * (1.0 - ground / 8000.0)
    raised = ground + np.array([0.0, 0.0, 0.0, 120.0, -0.0, 35.0])
    target = raised + heights * (1.0 - raised / 8000.0)
    held = np.array([True, True, True, False, True, False])
    values = np.random.default_rng(3).uniform(0.5, 1.0, (4, n)) - (0.0 if sign == "positive" else 0.75)
    horizontal = ConservativeMap(identity(n, format="csr").multiply(area).tocsr(), area, area, {})
    everywhere, inside = (HeightConservativeMap(horizontal, source, target, dzw, dzw, endpoint_alignment=False,
                                                backend="cpu") for _ in range(2))
    inside.held_columns = held
    a, b = everywhere.mass_intensive(values), inside.mass_intensive(values)
    total = float(dzw @ (values @ area))
    for got in (a, b):
        assert float(dzw @ (got @ area)) == pytest.approx(total, rel=1e-13, abs=1e-12)
    assert np.allclose(b[:, held], values[:, held], rtol=1e-12, atol=1e-13)
    assert not np.allclose(a[:, held], values[:, held], rtol=1e-6, atol=1e-7)   # the uniform factor moves them
    assert inside.last_domain_reconciliation["columns"] == 2


def test_cell_mean_terrain_keeps_the_mountain_s_volume_when_the_cells_change():
    from types import SimpleNamespace

    from scipy.spatial import cKDTree

    from woof.hex.moving_jolt_check import cell_mean_terrain, terrain_for

    def mesh(n):   # a Fibonacci sphere and the area each point owns
        k = np.arange(n) + 0.5
        lat, lon = np.arcsin(1 - 2 * k / n), np.mod(np.pi * (1 + 5 ** 0.5) * k + np.pi, 2 * np.pi) - np.pi
        return SimpleNamespace(arrays=dict(latCell=lat, lonCell=lon))

    # each cell's area on the averaging grid itself, so the volume is the plateau's own to round-off
    la, lo = (x.ravel() for x in np.meshgrid(np.radians(np.arange(-89.875, 90, 0.25)),
                                             np.radians(np.arange(-179.875, 180, 0.25)), indexing="ij"))
    unit = lambda p, q: np.stack([np.cos(p) * np.cos(q), np.cos(p) * np.sin(q), np.sin(p)], axis=-1)
    volume = {}
    for how in (terrain_for, cell_mean_terrain):
        for n in (1000, 3000):
            m = mesh(n)
            own = cKDTree(unit(m.arrays["latCell"], m.arrays["lonCell"])).query(unit(la, lo))[1]
            volume[how, n] = np.bincount(own, np.cos(la), n) @ how(m, "steep")
    change = {how: abs(volume[how, 1000] / volume[how, 3000] - 1) for how in (terrain_for, cell_mean_terrain)}
    assert change[cell_mean_terrain] < 1e-12 and change[terrain_for] > 1e-3


def test_a_remap_drops_the_old_mesh_s_running_accumulators_and_a_continuation_keeps_them():
    from woof.hex.mpasphys.moving_mpi_v842 import continued_accumulators

    held = {"output_accumulators": {"rain": np.zeros(4)}}
    assert continued_accumulators(held, None) is held["output_accumulators"]
    assert continued_accumulators(held, object()) is None and continued_accumulators(None, None) is None


def test_the_generator_s_refusal_reaches_the_caller_by_its_code(tmp_path, monkeypatch):
    from woof.hex import refine_prepare
    from woof.hex.moving_case import MovingCaseError

    def refuse(argv, log, env=None):
        assert "--generate" in argv and json.loads((tmp_path / "request.json").read_text())["dx_min_km"] == 60.0
        (tmp_path / "refusal.json").write_text(json.dumps(dict(code="sliver", message="cell 7")))
        raise MovingCaseError("exit 3")

    monkeypatch.setattr(refine_prepare, "_run_logged", refuse)
    monkeypatch.setattr(refine_prepare, "tool", lambda name: name)
    with pytest.raises(refine_prepare.PatchRefused, match=r"sliver.*cell 7") as why:
        refine_prepare.patch_epoch(dict(grid=tmp_path / "old.nc", folder=tmp_path), tmp_path, base={}, live=[],
                                   change={}, dx_min_km=60.0)
    assert why.value.code == "sliver"
    (tmp_path / "refusal.json").unlink()   # a crash is not a refusal
    monkeypatch.setattr(refine_prepare, "_run_logged", lambda *a, **k: (_ for _ in ()).throw(MovingCaseError("exit 101")))
    with pytest.raises(MovingCaseError, match="exit 101"):
        refine_prepare.patch_epoch(dict(grid=tmp_path / "old.nc", folder=tmp_path), tmp_path, base={}, live=[],
                                   change={}, dx_min_km=60.0)


def test_the_door_is_registered():
    from woof.hex.cli import build_parser

    parsed = build_parser().parse_args(["amr", "run", "--case", "c.json", "--casedir", "d", "--out", "o", "--hours", "3"])
    assert parsed.hours == 3 and callable(parsed.handler)


def _reconciler(held, area, dzw):
    from woof.hex.moving_vertical import HeightConservativeMap

    m = object.__new__(HeightConservativeMap)
    m.held_columns, m.target_dzw, m.target_area = held, dzw, area
    m.totals = lambda values, source: (float((dzw[:, None] * values * area).sum()),)
    return m


def test_a_product_only_the_held_columns_hold_is_left_alone_at_round_off():
    rng = np.random.default_rng(3)
    held = np.arange(400) < 340
    area, dzw = rng.uniform(1, 2, 400), np.full(5, 0.2)
    for trace in (0.0, 1e-25):
        values = np.where(held, rng.random((5, 400)), trace)
        total = float((dzw[:, None] * values * area).sum())
        for sign in (-1, 1):
            result = values.copy()
            receipt = _reconciler(held, area, dzw)._reconcile_free_columns(
                values, result, total * (1 + sign * 1e-14), total, True)
            np.testing.assert_array_equal(result, values)
            assert "round-off" in receipt["policy"]
    with pytest.raises(ValueError, match="held columns hold more"):
        _reconciler(held, area, dzw)._reconcile_free_columns(values, values.copy(), 0.9 * total, total, True)


@pytest.mark.parametrize("positive", [True, False])
def test_a_remainder_with_no_changed_column_to_hold_it_is_refused(positive):
    held, area, dzw = np.ones(4, bool), np.ones(4), np.full(2, 0.5)
    values = np.ones((2, 4))
    with pytest.raises(ValueError, match="no column changed"):
        _reconciler(held, area, dzw)._reconcile_free_columns(values, values.copy(), 4.0004, 4.0, positive)


def test_a_product_the_terrain_cut_off_goes_into_the_lowest_changed_layer():
    held = np.arange(10) < 6
    area, dzw = np.full(10, 2.0), np.full(4, 0.25)
    result = np.where(held, np.ones((4, 10)), 0.0)
    m = _reconciler(held, area, dzw)
    raw = m.totals(result, False)[0]
    m._reconcile_free_columns(result.copy(), result, 1.01 * raw, raw, True)
    assert m.totals(result, False)[0] == pytest.approx(1.01 * raw, rel=1e-13)
    assert (result[0, ~held] > 0).all() and not result[1:, ~held].any() and (result[:, held] == 1).all()


def test_carried_cells_keep_the_words_a_moving_region_takes_from_its_init():
    """Through the pools the class and rank routes hand over, where the static's MODIS lakes are not folded yet."""
    from types import SimpleNamespace

    from woof.hex.mpasphys.moving_mpi_v842 import PoolWords, WindowWords
    from woof.hex.mpasphys.moving_v842 import MovingRoute, _key

    def row(pool, name, kind="real", shape=(4,), pool_name=None):
        return dict(pool=pool, name=name, pool_name=pool_name or name, nlevels=1, kind=kind, shape=shape)

    moved, absent = row("diag", "rain"), row("diag", "newer")
    sst, veg = row("sfc_input", "sst"), row("sfc_input", "ivgtyp", "integer")
    keep, water = row("diag", "keepfr3d", shape=(2, 4)), row("sfc_input", "iswater_lu", "integer", (1,), "iswater")
    static = dict(sst=np.full(4, -1.0), ivgtyp=np.array([21, 21, 5, 0]), keepfr3d=np.full((2, 4), -1.0),
                  iswater_lu=np.array([17]))
    layout = SimpleNamespace(fields=[moved, absent, sst, veg, keep, water])
    native = PoolWords(layout, SimpleNamespace(field_buffer=lambda pool, name: static[name]))
    # new cells 0 and 2 were old cells 1 and 0; cell 1 is new and a lake; the last word is padding
    route = SimpleNamespace(
        epoch_carry=lambda: EpochCarry(np.array([0, 2]), np.array([1, 0]), *[np.array([], int)] * 2, np.array([])),
        carrier=dict(physics=dict(isice=15, fields={"diag.rain", "sfc_input.sst", "sfc_input.ivgtyp", "diag.keepfr3d"},
                                  window=dict(sum=np.array([5.0, 6.0])), surface_service=None, pools={
            _key(sst, 1): np.array([10.0, 20.0]), _key(veg, 1): np.array([5, 17]),
            _key(keep, 1): np.array([[1.0, 2.0], [3.0, 4.0]])})),
        _restoring_moving=True, _pool_name=MovingRoute._pool_name)
    route.carried_rows = lambda layout: [moved] if route._restoring_moving else [moved, sst, veg, keep, absent]
    assert MovingRoute._carry_other_words(route, native, layout, None, [moved]) == 3 and route._restoring_moving
    words = {key[1]: value for key, value in native.written_words().items()}
    np.testing.assert_array_equal(words["sst"], [20.0, -1.0, 10.0, -1.0])
    np.testing.assert_array_equal(words["ivgtyp"], [17, 17, 5, 0])
    np.testing.assert_array_equal(words["keepfr3d"], [[2.0, -1.0, 1.0, -1.0], [4.0, -1.0, 3.0, -1.0]])

    session = SimpleNamespace(precipitation_window=WindowWords())
    weights = SimpleNamespace(source_area=np.ones(2), intensive=lambda cells: np.full(3, 5.5))
    MovingRoute._restore_windows(route, session, weights, np.array([1, 0, 0]))
    np.testing.assert_array_equal(session.precipitation_window.snapshot()["sum"], [6.0, 5.5, 5.0])


def test_the_state_hash_sees_every_word_name_and_shape():
    from woof.hex.refine_transfer import STATE_WORDS, state_hash

    words = {name: np.arange(6, dtype=np.float32).reshape(2, 3) + i for i, name in enumerate(STATE_WORDS)}
    first = state_hash(words)
    assert first == state_hash({k: np.asfortranarray(v) for k, v in words.items()})   # the words, not their layout
    for name in STATE_WORDS:
        changed = dict(words, **{name: words[name].copy()})
        changed[name][1, 2] = np.nextafter(changed[name][1, 2], np.float32(np.inf))
        assert state_hash(changed) != first
    assert state_hash(dict(words, rho=words["rho"].reshape(3, 2))) != first
