"""woof.hex.mpas_ocean.cull_v842 word for word against MpasCellCuller.x (mpas_tools 2.2.2).

The oracle (tests/data/oracles/mpas_ocean_cull, PROVENANCE.md;
tools/mpas_ocean_cull/make_cull_oracle.py) is the binary's own output on:

- ``planar``: a 10 x 12 planar hex mesh (periodic in y, open in x) with a
  synthetic continent, an island cell whose neighbours are all culled, a lake
  cell whose neighbours are all kept, a ``cullCell == 2`` cell and a negative
  ``areaCell`` (committed whole);
- ``planar_masks``: the same mesh culled by ``-i`` (regions + a transect) then
  ``-p`` (a seed strip) mask files (committed whole);
- ``qu240``: the QU240 mesh (jigsaw, 240 km) culled to the connected ocean of
  a realistic land mask (the hex x1.40962 static's landmask at the nearest
  cell);
- ``x1.40962``: the hex atmosphere's 120 km mesh (the Ian 2022 case's)
  culled to the connected ocean of its static landmask.

The spherical cases' inputs are too large to commit: their ``words.json`` is
committed and their ``mesh.nc`` (sha256 pinned) is read from
``$WOOF_MPAS_OCEAN_CULL_CASES`` (default ``~/.cache/woof/mpas_ocean_cull/cases``);
the test skips a case whose input is absent.

The culler is host NumPy code (no device kernel): one backend.
"""
from __future__ import annotations

import dataclasses
import hashlib
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pytest

from woof.hex.mpas_ocean import cull_v842 as cull

FIXTURE = Path(__file__).parent / "data" / "oracles" / "mpas_ocean_cull"
CACHE = Path(os.environ.get("WOOF_MPAS_OCEAN_CULL_CASES", Path.home() / ".cache/woof/mpas_ocean_cull/cases"))
CASES = ("planar", "planar_masks", "qu240", "x1.40962")


def _tool():
    path = Path(__file__).resolve().parents[1] / "tools" / "mpas_ocean_cull" / "make_cull_oracle.py"
    spec = importlib.util.spec_from_file_location("make_cull_oracle", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _case_dir(case: str) -> Path:
    here = FIXTURE / case
    return here if (here / "mesh.nc").exists() else CACHE / case


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _run(case: str, rules=None):
    words = json.loads((FIXTURE / case / "words.json").read_text())
    meta = json.loads((FIXTURE / case / "case.json").read_text())
    d = _case_dir(case)
    if not (d / "mesh.nc").exists():
        pytest.skip(f"{case}: input mesh.nc not in {d} (tools/mpas_ocean_cull/make_cull_oracle.py inputs)")
    assert _sha(d / "mesh.nc") == words["input_sha256"]["mesh.nc"], f"{case}: mesh.nc is not the oracle's input"
    mesh, attrs = cull.read_mesh(d / "mesh.nc")
    args = meta["args"]
    masks = [cull.read_masks(d / args[i + 1], args[i]) for i in range(0, len(args), 2)]
    for m in masks:
        name = {"-i": "mask_invert.nc", "-p": "mask_preserve.nc", "-m": "mask_merge.nc"}[m.op]
        assert _sha(d / name) == words["input_sha256"][name]
    return words, cull.cull_mesh(mesh, attributes=attrs, masks=masks, input_name="mesh.nc",
                                 output_name="culled_mesh.nc", file_id="0123456789")


def _attr(value):
    return ["char", value] if isinstance(value, str) else ["type6", [float(value)]]


def _mismatches(words: dict, culled: cull.CulledMesh) -> list[str]:
    """Every variable (dims, dtype, shape, words, attributes), the dims, the global attributes
    (every character; file_id is random) and the side files of ``culled`` against the oracle."""
    tool = _tool()
    bad = []
    if list(words["variables"]) != list(culled.fields):
        bad.append(f"variables {list(culled.fields)} != {list(words['variables'])}")
    dims = {spec[0]: spec[1] for spec in cull.OUTPUT_VARIABLES}
    for name, ref in words["variables"].items():
        if name not in culled.fields:
            continue
        a = np.asarray(culled.fields[name])
        got = {"dims": list(dims[name]), "dtype": a.dtype.str.lstrip("<>|="), "shape": list(a.shape),
               "sha256": tool.array_words(a),
               "attributes": {k: _attr(v) for k, v in culled.variable_attributes[name].items()}}
        if got != ref:
            bad.append(f"{name}: {got} != {ref}")
    if culled.dims != words["dims"] or list(culled.dims) != list(words["dims"]):
        bad.append(f"dims {culled.dims} != {words['dims']}")
    attrs = {k: _attr(v) for k, v in culled.attributes.items() if k != "file_id"}
    if attrs != words["attributes"] or list(attrs) != list(words["attributes"]):
        bad.append(f"attributes {attrs} != {words['attributes']}")
    side = {"culled_graph.info": culled.graph_info, "cellMapForward.txt": culled.cell_map_forward_text(),
            "cellMapBackward.txt": culled.cell_map_backward_text()}
    for name, text in side.items():
        if hashlib.sha256(text.encode()).hexdigest() != words["side_files"][name]:
            bad.append(f"{name} differs")
    return bad


@pytest.mark.parametrize("case", CASES)
def test_word_for_word_with_mpas_cell_culler(case):
    words, culled = _run(case)
    assert _mismatches(words, culled) == []


@pytest.mark.parametrize("case", CASES)
def test_written_file_word_for_word(case, tmp_path):
    words, culled = _run(case)
    out = tmp_path / "culled_mesh.nc"
    cull.write_culled_mesh(out, culled, graph_info=True, cell_maps=True)
    got = _tool().file_words(out)
    # the container is the classic CDF-5 one, not the native culler's HDF5 one (write_mesh_file says why)
    assert got["format"] == "NETCDF3_64BIT_DATA" and words["format"] == "NETCDF4"
    assert got["dims"] == words["dims"] and list(got["dims"]) == list(words["dims"])
    assert got["variables"] == words["variables"] and list(got["variables"]) == list(words["variables"])
    assert got["attributes"] == words["attributes"] and list(got["attributes"]) == list(words["attributes"])
    assert {f: _sha(tmp_path / f) for f in words["side_files"]} == words["side_files"]


def test_mutation_wrong_vertex_rule_fails(monkeypatch):
    """A vertex kept only when ALL its cells are kept (not ANY) must fail the gate."""
    def all_cells(cells_on_vertex0, cell_map):
        cov = cells_on_vertex0
        kept = np.where(cov != -1, cell_map[np.where(cov != -1, cov, 0)] != -1, False)
        return cull._renumber(kept.all(axis=1))
    monkeypatch.setattr(cull, "mark_vertices", all_cells)
    words, culled = _run("planar")
    assert _mismatches(words, culled)


def test_mutation_fixed_edges_on_edge_fails(monkeypatch):
    """The 2.2.2 ``==`` slip fixed (empty stencil when a NEW cell is culled) must fail the gate."""
    words, culled = _run("planar")
    f = dict(culled.fields)
    coe = f["cellsOnEdge"]
    eoe = f["edgesOnEdge"].copy()
    eoe[coe[:, 1] == 0] = 0
    f["edgesOnEdge"] = eoe
    assert any(m.startswith("edgesOnEdge") for m in _mismatches(words, dataclasses.replace(culled, fields=f)))


def test_edge_cases_planar():
    """The island (all neighbours culled), the lake, cullCell == 2, the negative area, isolated vertices."""
    meta = json.loads((FIXTURE / "planar" / "case.json").read_text())
    words, culled = _run("planar")
    mesh, _ = cull.read_mesh(FIXTURE / "planar" / "mesh.nc")
    island, lake, two, neg = meta["island"], meta["lake"], meta["cull_two"], meta["negative_area"]
    assert culled.cell_map[island] >= 0 and culled.cell_map[lake] == -1
    assert culled.cell_map[two] >= 0 and culled.cell_map[neg] == -1
    new = culled.cell_map[island]
    n = culled.fields["nEdgesOnCell"][new]
    assert (culled.fields["cellsOnCell"][new, :n] == 0).all()        # every neighbour culled -> 0
    assert (culled.fields["edgesOnCell"][new, :n] > 0).all()         # its edges are kept
    # the island's vertices are kept with one kept cell each: the other kites are 0, areaTriangle = its kite
    verts = culled.fields["verticesOnCell"][new, :n] - 1
    cov = culled.fields["cellsOnVertex"][verts]
    assert ((cov == new + 1).sum(axis=1) == 1).all() and ((cov != 0).sum(axis=1) == 1).all()
    kites = culled.fields["kiteAreasOnVertex"][verts]
    np.testing.assert_array_equal(culled.fields["areaTriangle"][verts], kites.sum(axis=1))
    # vertices whose cells are all culled are gone (isolated vertices), none kept without a kept cell
    cov_old = np.asarray(mesh["cellsOnVertex"]) - 1
    any_kept = ((cov_old >= 0) & (culled.cell_map[np.maximum(cov_old, 0)] >= 0)).any(axis=1)
    np.testing.assert_array_equal(culled.vertex_map >= 0, any_kept)
    assert (culled.fields["cellsOnVertex"] != 0).any(axis=1).all()


def test_maps_round_trip_and_gather_scatter():
    _, culled = _run("planar")
    mesh, _ = cull.read_mesh(FIXTURE / "planar" / "mesh.nc")
    np.testing.assert_array_equal(culled.cell_map[culled.cell_to_old], np.arange(culled.dims["nCells"]))
    np.testing.assert_array_equal(culled.edge_map[culled.edge_to_old], np.arange(culled.dims["nEdges"]))
    np.testing.assert_array_equal(culled.vertex_map[culled.vertex_to_old], np.arange(culled.dims["nVertices"]))
    area = np.asarray(mesh["areaCell"], np.float64)
    np.testing.assert_array_equal(culled.gather_cells(area), culled.fields["areaCell"])
    np.testing.assert_array_equal(culled.gather_edges(np.asarray(mesh["dvEdge"])), culled.fields["dvEdge"])
    np.testing.assert_array_equal(culled.gather_vertices(np.asarray(mesh["xVertex"])), culled.fields["xVertex"])
    two_d = np.stack([area, -area])
    back = culled.scatter_cells(culled.gather_cells(two_d) * 2.0, two_d)
    np.testing.assert_array_equal(back[:, culled.cell_to_old], 2.0 * two_d[:, culled.cell_to_old])
    gone = culled.cell_map < 0
    np.testing.assert_array_equal(back[:, gone], two_d[:, gone])


def test_long_stencil_keeps_old_count():
    """An edge whose culled cell has more sides than any kept cell: nEdgesOnEdge keeps the old length,
    the slots past the new maxEdges2 dropped (the C++ overruns into the next row, which overwrites them)."""
    mesh, attrs = cull.read_mesh(FIXTURE / "planar" / "mesh.nc")
    mesh = {k: np.array(v) for k, v in mesh.items()}
    # every kept cell a quadrilateral in nEdgesOnCell's eyes: maxEdges shrinks to 4, maxEdges2 to 8,
    # while the input's stencils stay 10 long
    keep = cull.mark_cells(mesh["areaCell"], mesh["cullCell"]) >= 0
    mesh["nEdgesOnCell"] = np.where(keep, 4, mesh["nEdgesOnCell"]).astype(np.int32)
    culled = cull.cull_mesh(mesh, attributes=attrs, file_id="x")
    assert culled.dims["maxEdges2"] == 8
    long = culled.fields["nEdgesOnEdge"] > 8
    assert long.any()
    old = np.asarray(mesh["nEdgesOnEdge"])[culled.edge_to_old]
    np.testing.assert_array_equal(culled.fields["nEdgesOnEdge"][long], old[long])


def test_ocean_keep_mask_drops_inland_lake():
    """landmask == 0 in the connected main ocean: a water cell walled in by land is culled."""
    mesh, _ = cull.read_mesh(FIXTURE / "planar" / "mesh.nc")
    coc, nec = np.asarray(mesh["cellsOnCell"]), np.asarray(mesh["nEdgesOnCell"])
    x = np.asarray(mesh["xCell"])
    meta = json.loads((FIXTURE / "planar" / "case.json").read_text())
    lake = meta["island"]                       # inside the planar continent: make it a lake in the land
    land = (x > np.percentile(x, 60)).astype(np.int32)
    land[lake] = 0
    for c in coc[lake, :nec[lake]] - 1:
        land[c] = 1
    keep = cull.ocean_keep_mask(land, coc, nec)
    assert not keep[lake]
    assert keep[land == 0].sum() == (land == 0).sum() - 1
    np.testing.assert_array_equal(cull.ocean_cull_cell(land, coc, nec), (~keep).astype(np.int32))


def test_cull_error_on_out_of_range_index():
    mesh, attrs = cull.read_mesh(FIXTURE / "planar" / "mesh.nc")
    mesh = {k: np.array(v) for k, v in mesh.items()}
    mesh["cellsOnVertex"][0, 0] = mesh["areaCell"].size + 5
    with pytest.raises(cull.CullError):
        cull.cull_mesh(mesh, attributes=attrs)
