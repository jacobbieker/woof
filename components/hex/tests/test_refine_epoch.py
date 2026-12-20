"""``woof.hex.refine_epoch``: the new epoch's tables from the old ones on the device
equal, word for word, the grid ``rw_mpas_patch`` writes (a refined cap, twice)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

REPO = Path(__file__).resolve().parents[3]


def _built(name: str) -> Path | None:
    targets = [Path(t) for t in [os.environ.get("CARGO_TARGET_DIR")] if t]
    targets.append(REPO / "tools" / "rustwx" / "target")
    for target in targets:
        for profile in ("release", "debug"):
            path = target / profile / name
            if path.is_file() and os.access(path, os.X_OK):
                return path
    return None


PATCH, MESH = _built("rw_mpas_patch"), _built("rw_mpas_mesh")
needs_bins = pytest.mark.skipif(PATCH is None or MESH is None,
                                reason="rw_mpas_patch / rw_mpas_mesh are not built (cargo build --release -p rw-mpas)")

INT1 = {"cells_on_cell": "cellsOnCell", "edges_on_cell": "edgesOnCell", "vertices_on_cell": "verticesOnCell",
        "cells_on_edge": "cellsOnEdge", "vertices_on_edge": "verticesOnEdge", "edges_on_edge": "edgesOnEdge",
        "cells_on_vertex": "cellsOnVertex", "edges_on_vertex": "edgesOnVertex"}
INT0 = {"n_edges_on_cell": "nEdgesOnCell", "n_edges_on_edge": "nEdgesOnEdge"}
FLOAT = {"mesh_density": "meshDensity", "weights_on_edge": "weightsOnEdge", "dc_edge": "dcEdge",
         "dv_edge": "dvEdge", "angle_edge": "angleEdge", "area_cell": "areaCell",
         "area_triangle": "areaTriangle", "kite_areas_on_vertex": "kiteAreasOnVertex"}


def read_tables(path: Path) -> dict[str, np.ndarray]:
    from netCDF4 import Dataset

    with Dataset(path) as d:
        get = lambda n: np.ma.getdata(d.variables[n][:])
        out = {k: get(v).astype(np.int32) - 1 for k, v in INT1.items()}
        out.update({k: get(v).astype(np.int32) for k, v in INT0.items()})
        out.update({k: get(v).astype(np.float64) for k, v in FLOAT.items()})
        for kind in ("Cell", "Edge", "Vertex"):
            out[f"{kind.lower()}_xyz"] = np.stack([get(f"{a}{kind}") for a in "xyz"], axis=1).astype(np.float64)
    return out


def refine_cap(t: dict[str, np.ndarray], centre, radius):
    """Carried ids, new points and densities: the cap's cells replaced by themselves plus edge midpoints."""
    pts, ring, ne = t["cell_xyz"], t["cells_on_cell"], t["n_edges_on_cell"]
    inside = np.linalg.norm(pts - centre, axis=1) < radius
    carried = np.flatnonzero(~inside).astype(np.int32)
    new, dens = [pts[carried]], [t["mesh_density"][carried]]
    for i in np.flatnonzero(inside):
        new.append(pts[i][None])
        mids = [pts[i] + pts[j] for j in ring[i, : ne[i]] if j > i and inside[j]]
        new.append(np.array(mids).reshape(-1, 3))
    new = np.concatenate(new)
    new[len(carried):] /= np.linalg.norm(new[len(carried):], axis=1, keepdims=True)
    dens = np.concatenate(dens + [np.full(len(new) - len(carried), 0.5)])
    return carried, new, dens


def run_patch(old: Path, t, centre, radius, out: Path):
    carried, pts, dens = refine_cap(t, centre, radius)
    out.mkdir()
    for name, a in (("carried.i32", carried), ("points.f64", pts), ("density.f64", dens)):
        a.tofile(out / name)
    subprocess.run([str(PATCH), "--old", str(old), "--carried", str(out / "carried.i32"), "--points",
                    str(out / "points.f64"), "--density", str(out / "density.f64"), "--out", str(out / "art")],
                   check=True, capture_output=True)
    art = out / "art"
    maps = {k: np.fromfile(art / f"{k}_from.i32", dtype="<i4") for k in ("cell", "edge", "vertex")}
    touched = {k: np.fromfile(art / f"touched_{k}.i32", dtype="<i4")
               for k in ("cells", "edges", "vertices")}
    touched = dict(zip(("cell", "edge", "vertex"), touched.values()))
    return art / "grid.nc", maps, touched, len(carried)


def check_epoch(old_grid: Path, new_grid: Path, maps, touched, tag: str):
    from woof.backend import array_module
    from woof.hex import refine_epoch

    xp = array_module()
    old, new = read_tables(old_grid), read_tables(new_grid)
    # the host-side rows of the artefact: the touched ids' rows of the new grid
    patch = {}
    for kind, (ints, floats) in refine_epoch.TABLES.items():
        ids = touched[kind]
        patch[kind] = (ids, {n: new[n][ids] for n in (*ints, *floats)})
    got = refine_epoch.refine_tables(xp, {k: xp.asarray(v) for k, v in old.items()}, maps, patch)
    assert set(got) == set(new)
    for name, want in new.items():
        have = np.asarray(xp.asnumpy(got[name]) if hasattr(xp, "asnumpy") else got[name])
        assert have.shape == want.shape and have.dtype == want.dtype, f"{tag} {name}"
        assert have.tobytes() == want.tobytes(), f"{tag} {name} differs"


@needs_bins
def test_refined_epochs_equal_the_artefact_word_for_word(tmp_path: Path) -> None:
    pytest.importorskip("netCDF4")
    old = tmp_path / "old.nc"
    subprocess.run([str(MESH), "--out", str(old), "--background-km", "2500"], check=True, capture_output=True)
    t0 = read_tables(old)
    unit = lambda v: np.array(v) / np.linalg.norm(v)
    grid, maps, touched, n_carried = run_patch(old, t0, unit([0.6, 0.2, 0.77]), 0.6, tmp_path / "e1")
    n0, n1 = len(t0["cell_xyz"]), len(maps["cell"])
    assert n1 > n0 and (maps["cell"] < 0).sum() == n1 - n_carried
    assert len(touched["cell"]) < n1 and len(touched["edge"]) < len(maps["edge"])
    check_epoch(old, grid, maps, touched, "epoch 1")
    # a second patch on the patched (non-canonically numbered) epoch
    t1 = read_tables(grid)
    grid2, maps2, touched2, _ = run_patch(grid, t1, unit([-0.5, 0.6, -0.4]), 0.5, tmp_path / "e2")
    check_epoch(grid, grid2, maps2, touched2, "epoch 2")


def test_a_patch_that_changes_max_edges_is_refused() -> None:
    import numpy as np
    import pytest

    from woof.hex import refine_epoch as re_

    n, w = 3, 10
    old = {"n_edges_on_cell": np.full(n, 6, np.int32), "cells_on_cell": np.zeros((n, w), np.int32),
           "edges_on_cell": np.zeros((n, w), np.int32), "vertices_on_cell": np.zeros((n, w), np.int32),
           "cell_xyz": np.zeros((n, 3)), "mesh_density": np.ones(n), "area_cell": np.ones(n)}
    patch = {"n_edges_on_cell": np.array([12], np.int32), "cells_on_cell": np.zeros((1, 12), np.int32)}
    with pytest.raises(ValueError, match="max_edges"):
        re_.refine_tables(np, old, {"cell": np.arange(n, dtype=np.int32)}, {"cell": (np.array([0]), patch)})
