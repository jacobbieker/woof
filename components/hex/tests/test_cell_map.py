"""Per-cell values across a mesh change (woof.hex.cell_map)."""

import json
from pathlib import Path
import subprocess

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from woof.hex.cell_map import CellMap
from woof.hex.moving_remap import ConservativeMap

from test_refine_epoch import MESH, needs_bins


def _map():
    # new cell 0 is old cell 1; new cell 1 covers a quarter of old 0 and three of old 2
    overlap = csr_matrix(np.array([[0, 0.7, 0], [1.0, 0, 3.0]]))
    return CellMap.of(ConservativeMap(overlap, np.array([1.0, 0.7, 3.0]), np.array([0.7, 4.0]), {}))


def test_shared_cells_keep_their_words_and_the_rest_take_the_area_mean():
    old = np.array([[1.0, 0.1, 3.0], [5.0, -0.0, 5.0]], np.float32)
    new = _map()(old)
    assert new.dtype == np.float32 and new.shape == (2, 2)
    assert new[:, 0].tobytes() == old[:, 1].tobytes()   # -0.0 too
    assert _map()(np.zeros((0, 3))).shape == (0, 2) and _map().adjoint(np.zeros((0, 2))).shape == (0, 3)
    assert new[:, 1].tolist() == [2.5, 5.0]


def test_categories_take_the_largest_donor_and_have_no_mean():
    kinds = np.array([7, 8, 9], np.int32)
    assert _map().nearest(kinds).tolist() == [8, 9]
    with pytest.raises(TypeError, match="nearest"):
        _map()(kinds)


def test_maps_compose_and_the_adjoint_is_the_transpose():
    first = _map()
    later = CellMap(csr_matrix(np.array([[0.5, 0.5], [1.0, 0.0], [0.0, 1.0]])))
    rng = np.random.default_rng(3)
    x, y = rng.normal(size=(4, 3)), rng.normal(size=(4, 3))
    both = first.then(later)
    assert np.allclose(both(x), later(first(x)), rtol=1e-14)
    assert np.sum(both(x) * y) == pytest.approx(np.sum(x * both.adjoint(y)), rel=1e-13)
    row, col, weight = both.triplets()
    by_hand = np.zeros((3, 3))
    np.add.at(by_hand, (row, col), weight)
    assert np.array_equal(by_hand, both.matrix.toarray())


def test_wrong_extents_and_uncovered_cells_are_refused():
    with pytest.raises(ValueError, match="3 cells"):
        _map()(np.zeros(2))
    with pytest.raises(ValueError, match="2 cells"):
        _map().adjoint(np.zeros(3))
    with pytest.raises(ValueError, match="starts from"):
        _map().then(_map())
    with pytest.raises(ValueError, match="1 cells of the new mesh"):
        CellMap.of(ConservativeMap(csr_matrix(np.array([[1.0], [0.0]])), np.ones(1), np.ones(2), {}))


@needs_bins
@pytest.mark.parametrize("fine", [False, True], ids=["uniform", "variable"])
def test_real_meshes(tmp_path: Path, fine) -> None:
    netCDF4 = pytest.importorskip("netCDF4")
    grids = []
    for name, km in (("a", 480.0), ("b", 400.0)):
        spec = {"background_km": km}
        if fine:
            spec["regions"] = [{"shape": {"kind": "cap", "center_deg": [35.0, -40.0], "radius_km": 1500},
                                "spacing_km": km / 2, "transition_km": 3000.0}]
        out = tmp_path / f"{name}.nc"
        (tmp_path / f"{name}.json").write_text(json.dumps(spec))
        made = subprocess.run([str(MESH), "--out", str(out), "--spec", str(tmp_path / f"{name}.json")], capture_output=True, text=True)
        assert made.returncode == 0, made.stderr
        grids.append(out)
    area, lat = [], []
    for grid in grids:
        with netCDF4.Dataset(grid) as data:
            area.append(np.asarray(data["areaCell"][:])), lat.append(np.asarray(data["latCell"][:]))
    move = CellMap.between(*grids)
    assert np.all(move(np.full(len(lat[0]), 0.1, np.float32)) == np.float32(0.1))
    new = move(np.sin(lat[0]))
    assert np.max(abs(new - np.sin(lat[1]))) < 0.05
    # the mean over the globe is kept, to the areas' own reconciliation
    assert np.sum(new * area[1]) == pytest.approx(np.sum(np.sin(lat[0]) * area[0]), abs=1e-7 * np.sum(area[0]))
    same = CellMap.between(grids[0], grids[0])
    values = np.random.default_rng(0).normal(size=len(lat[0])).astype(np.float32)
    assert same(values).tobytes() == values.tobytes()
