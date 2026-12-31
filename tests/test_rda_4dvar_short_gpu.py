"""One whole short WOOF-RDA 4D-Var analysis on a card: start, both minimisations, analysis file.

The case is made here: a disk cut out of a graded sphere with its seven boundary rings, flat ground, one moist column
everywhere, a zonal wind, and a few wind profiles.  THE BREAKAGE THIS PREVENTS: #1667 gave the shared transport
step two kernels without a derivative rule, and every regional 4D-Var stopped at its first adjoint step while each
kernel's own check still passed."""
from __future__ import annotations

import datetime as dt
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("woof_rda")

ROOT = Path(__file__).resolve().parents[1]
START = dt.datetime(2026, 1, 1, tzinfo=dt.timezone.utc)
LEVELS = 24
TOP_M = 24000.0


def _cut(a, inner_deg: float):
    """The disk within inner_deg of the finest cell and seven boundary rings around it, renumbered as a cull does:
    every edge and vertex of a kept cell stays, a neighbour outside is -1."""
    xyz = np.stack([a["xCell"], a["yCell"], a["zCell"]], 1)
    xyz = xyz / np.linalg.norm(xyz, axis=1)[:, None]
    inside = np.degrees(np.arccos(np.clip(xyz @ xyz[np.argmin(a["areaCell"])], -1, 1))) < inner_deg
    mask = np.where(inside, 0, 8)
    left, right = a["cellsOnEdge"].T
    for ring in range(1, 8):
        near = np.zeros_like(inside)
        np.logical_or.at(near, left, inside[right])
        np.logical_or.at(near, right, inside[left])
        mask[near & ~inside] = ring
        inside = inside | near

    sizes = {"Cell": mask.size, "Edge": left.size, "Vertex": a["latVertex"].size}
    keep = {"Cell": np.flatnonzero(mask < 8)}
    for kind, table in (("Edge", a["edgesOnCell"]), ("Vertex", a["verticesOnCell"])):
        used = table[keep["Cell"]]
        keep[kind] = np.unique(used[used >= 0])
    new = {}
    for kind, size in sizes.items():
        new[kind] = np.full(size + 1, -1, np.int64)   # the last entry answers for -1
        new[kind][keep[kind]] = np.arange(keep[kind].size)
    points_at = {"cells": "Cell", "edges": "Edge", "vertices": "Vertex"}
    out = {}
    for name, value in a.items():
        value = np.asarray(value)
        kind = next((k for k, n in sizes.items() if value.ndim and value.shape[0] == n), None)
        if kind is None:
            continue
        value = value[keep[kind]]
        target = points_at.get(name.split("On")[0]) if "On" in name else None
        out[name] = new[target][value] if target else value
    ring = mask[keep["Cell"]].astype(np.int32)
    out["bdyMaskCell"] = ring
    for name, table in (("bdyMaskEdge", out["cellsOnEdge"]), ("bdyMaskVertex", out["cellsOnVertex"])):
        out[name] = np.where(table >= 0, ring[table], 8).min(1).astype(np.int32)
    return out


def _write_case(folder: Path) -> Path:
    """grid/static/init in one file, and the mesh receipt that names it."""
    import netCDF4 as nc

    from woof.hex.graded_mesh import graded_sphere_mesh
    from woof.hex.transport import initialize_deriv_two
    from woof.hex.var.geometry import HexVarGeometry

    mesh = graded_sphere_mesh(level=4, zoom=4.0, dtype=np.float64)
    a = dict(mesh.arrays)
    geom = HexVarGeometry.from_arrays(a, one_based=False)
    normals = geom.edge_normal_vectors
    out = np.stack([a["xEdge"], a["yEdge"], a["zEdge"]], 1) / float(mesh.sphere_radius)
    zonal = np.cross([0.0, 0.0, 1.0], out)
    east = zonal / np.linalg.norm(zonal, axis=1)[:, None]
    a["angleEdge"] = np.arctan2((normals * np.cross(out, east)).sum(1), (normals * east).sum(1))
    mesh.arrays["angleEdge"] = a["angleEdge"]
    a.update(edgeNormalVectors=normals, cellTangentPlane=geom.cell_tangent_plane,
             coeffs_reconstruct=geom.coeffs_reconstruct, deriv_two=initialize_deriv_two(mesh, stencil_width=15),
             fEdge=1.4584e-4 * np.sin(a["latEdge"]), fVertex=1.4584e-4 * np.sin(a["latVertex"]),
             wind=8.0 * (zonal * normals).sum(1), meshDensity=(a["areaCell"].min() / a["areaCell"]) ** 2)
    a = _cut(a, 25.0)
    wind = a.pop("wind")
    cells, edges, vertices = a["latCell"].size, a["dvEdge"].size, a["latVertex"].size
    max_edges = a["cellsOnCell"].shape[1]

    dzw = np.full(LEVELS, TOP_M / LEVELS)
    zw = np.concatenate([[0.0], np.cumsum(dzw)])
    z = 0.5 * (zw[:-1] + zw[1:])
    dzu = np.concatenate([[0.0], 0.5 * (dzw[1:] + dzw[:-1])])
    rdzu, fzm, fzp = np.zeros(LEVELS), np.zeros(LEVELS), np.zeros(LEVELS)
    rdzu[1:], fzm[1:], fzp[1:] = 1 / dzu[1:], 0.5 * dzw[:-1] / dzu[1:], 0.5 * dzw[1:] / dzu[1:]
    d1, d2, d3 = 0.5 * dzw[0], dzw[0] + 0.5 * dzw[1], dzw[0] + dzw[1] + 0.5 * dzw[2]
    cf = np.array([d2 * d3 * (d3 - d2), d1 * d3 * (d1 - d3), d1 * d2 * (d2 - d1)])
    cf /= cf.sum()

    def column(temperature, vapour):
        """(pressure, dry density, theta) of a hydrostatic column."""
        tv = temperature * (1 + 1.608 * vapour) / (1 + vapour)
        p = np.empty(LEVELS)
        p[0] = 1.0e5 * np.exp(-9.80616 * z[0] / (287.0 * tv[0]))
        for k in range(1, LEVELS):
            p[k] = p[k - 1] * np.exp(-9.80616 * dzu[k] / (287.0 * 0.5 * (tv[k] + tv[k - 1])))
        rho = p / (287.0 * temperature * (1 + 1.608 * vapour))
        return p, rho, temperature * (1.0e5 / p) ** (2 / 7)

    temperature = np.maximum(298.0 - 6.5e-3 * z, 215.0)
    vapour = np.maximum(0.012 * np.exp(-z / 2200.0), 3.0e-6)
    p, rho, theta = column(temperature, vapour)
    p_base, rho_base, theta_base = column(np.full(LEVELS, 250.0), np.zeros(LEVELS))


    path = folder / "case.nc"
    with nc.Dataset(str(path), "w", format="NETCDF3_64BIT_OFFSET") as ds:
        ds.on_a_sphere, ds.is_periodic, ds.sphere_radius = "YES", "NO", float(mesh.sphere_radius)
        for name, size in (("Time", None), ("StrLen", 64), ("nCells", cells), ("nEdges", edges),
                           ("nVertices", vertices),
                           ("maxEdges", max_edges), ("maxEdges2", a["edgesOnEdge"].shape[1]), ("TWO", 2), ("R3", 3),
                           ("vertexDegree", 3), ("FIFTEEN", 15), ("nVertLevels", LEVELS),
                           ("nVertLevelsP1", LEVELS + 1), ("nSoilLevels", 4)):
            ds.createDimension(name, size)

        def put(name, dims, value):
            value = np.asarray(value)
            kind = "i4" if value.dtype.kind in "iu" else "f4"
            shape = tuple(1 if d == "Time" else len(ds.dimensions[d]) for d in dims)
            ds.createVariable(name, kind, dims)[:] = np.broadcast_to(value, shape)

        at = {cells: "nCells", edges: "nEdges", vertices: "nVertices"}
        inner = {max_edges: "maxEdges", a["edgesOnEdge"].shape[1]: "maxEdges2", 3: "vertexDegree", 2: "TWO"}
        special = {"edgeNormalVectors": ("nEdges", "R3"), "cellTangentPlane": ("nCells", "TWO", "R3"),
                   "coeffs_reconstruct": ("nCells", "maxEdges", "R3"), "deriv_two": ("nEdges", "TWO", "FIFTEEN")}
        for name, value in a.items():
            if name in special:
                put(name, special[name], value)
                continue
            if "On" in name and value.dtype.kind in "iu" and not name.startswith("nEdges"):
                value = value + 1  # 1-based in the file, 0 for none
            put(name, (at[value.shape[0]],) + tuple(inner[n] for n in value.shape[1:]), value)

        put("ter", ("nCells",), 0.0)
        put("zgrid", ("nCells", "nVertLevelsP1"), zw)
        for name, value in (("rdzw", 1 / dzw), ("dzu", dzu), ("rdzu", rdzu), ("fzm", fzm), ("fzp", fzp)):
            put(name, ("nVertLevels",), value)
        for name, value in zip(("cf1", "cf2", "cf3"), cf):
            put(name, (), value)
        put("zz", ("nCells", "nVertLevels"), 1.0)
        put("dss", ("nCells", "nVertLevels"), 0.0)
        put("zxu", ("nEdges", "nVertLevels"), 0.0)
        for name in ("zb", "zb3"):
            put(name, ("nEdges", "TWO", "nVertLevelsP1"), 0.0)

        level = ("Time", "nCells", "nVertLevels")
        for name, value in (("rho", rho), ("theta", theta), ("qv", vapour), ("rho_base", rho_base),
                            ("theta_base", theta_base), ("pressure_base", p_base), ("pressure_p", p - p_base),
                            ("pressure", p)):
            put(name, level, value)
        for name, value in (("qc", 0), ("qr", 0), ("qi", 0), ("qs", 0), ("qg", 0), ("ni", 0), ("nr", 0), ("nc", 0),
                            ("ng", 0), ("volg", 0), ("nwfa", 1.0e8), ("nifa", 1.0e6)):
            put(name, level, float(value))
        put("u", ("Time", "nEdges", "nVertLevels"), wind[:, None])
        put("w", ("Time", "nCells", "nVertLevelsP1"), 0.0)

        for name in ("uReconstructZonal", "uReconstructMeridional", "relhum", "refl10cm", "tke", "ns", "qh"):
            put(name, level, 0.0)
        put("t_init", ("nCells", "nVertLevels"), theta)
        put("qv_init", ("nVertLevels",), vapour)
        for name in ("u_init", "v_init"):
            put(name, ("nVertLevels",), 0.0)
        put("nominalMinDc", (), a["dcEdge"].min())

        put("landmask", ("nCells",), np.ones(cells, np.int32))
        for name, value in (("ivgtyp", 10), ("isltyp", 6)):
            put(name, ("nCells",), np.full(cells, value, np.int32))
        for name, value in (("t2m", 298.0), ("q2", 0.012), ("u10", 5.0), ("v10", 0.0), ("surface_pressure", 1.0e5),
                            ("xland", 1.0), ("xice", 0.0), ("seaice", 0.0), ("snow", 0.0), ("snowh", 0.0),
                            ("tmn", 295.0), ("sst", 299.0)):
            put(name, ("Time", "nCells"), value)
        put("skintemp", ("Time", "nCells"), 299.0)
        put("vegfra", ("Time", "nCells"), 40.0)
        put("znt", ("Time", "nCells"), 0.1)
        put("tslb", ("Time", "nCells", "nSoilLevels"), 297.0)
        put("smois", ("Time", "nCells", "nSoilLevels"), 0.25)
        stamp = START.strftime("%Y-%m-%d_%H:%M:%S").ljust(64)
        ds.createVariable("xtime", "S1", ("Time", "StrLen"))[0] = np.array(list(stamp), "S1")

    (folder / "lbc").mkdir()
    receipt = folder / "receipt.json"
    receipt.write_text(json.dumps({
        "mesh_row": "test", "grid_nc": str(path), "static_nc": str(path), "init_nc": str(path),
        "lbc_dir": str(folder / "lbc"), "background_source": "ifs", "lbc_source": "ifs"}))

    centre = int(np.argmin(a["areaCell"]))
    heights = np.array([1500.0, 3500.0, 6500.0])
    column_at = np.full(heights.size, np.degrees(a["latCell"][centre])), np.full(
        heights.size, (np.degrees(a["lonCell"][centre]) + 180.0) % 360.0 - 180.0)
    (folder / "aux").mkdir()
    np.savez(folder / "aux" / "vad_winds_test.npz", epoch=np.full(heights.size, START.timestamp()),
             qc_flag=np.zeros(heights.size, np.int32), u=np.full(heights.size, 14.0), v=np.full(heights.size, 3.0),
             lat=column_at[0], lon=column_at[1], z_msl=heights, se_u=np.ones(heights.size),
             se_v=np.ones(heights.size))
    return receipt


def _recipe(folder: Path) -> Path:
    """The shipped global-background recipe: 5-minute window, replayed in segments, two iterations a stage, wind
    profiles only."""
    import yaml

    cfg = yaml.safe_load((ROOT / "recast-woof-rda/woof_rda/configs/4dvar_southern_africa_ifs_2026-12-13.yaml")
                         .read_text(encoding="utf-8"))
    cfg["model"].update(dt_s=20.0, n_steps=15, window_minutes=5, segment_steps=5)
    cfg["observations"].update(vad_wind_profiles=True, mtg_fci_clear_wv=False, mtg_li_lightning=False,
                               include_raob=False, include_acars=False)
    cfg["guardrails"].update(min_iters_required=1, min_cost_drop_pct=0.0)
    cfg["hardware_gates"].update(min_vram_gib=2.0)
    for stage in ("stage1_synoptic", "stage2_storm"):
        cfg[stage]["max_iters"] = 2
    path = folder / "recipe.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return path


@pytest.mark.gpu
def test_a_short_regional_4dvar_runs_from_start_to_analysis(tmp_path):
    pytest.importorskip("cupy")
    from woof import backend

    if backend.active() not in ("cuda", "mlx"):
        pytest.skip("needs a card")
    receipt, recipe = _write_case(tmp_path), _recipe(tmp_path)
    (tmp_path / "obs").mkdir()
    out = tmp_path / "out"
    # tests/conftest.py puts strict numerics in the environment; the command runs in its default, fast
    env = {k: v for k, v in os.environ.items() if k not in ("GPUWM_NUMERICS", "WOOF_NUMERICS", "WOOF_HEX_NUMERICS")}
    env["PYTHONPATH"] = os.pathsep.join(
        [str(ROOT), str(ROOT / "recast-woof-rda"), *filter(None, [env.get("PYTHONPATH")])])
    (tmp_path / "tape").mkdir()
    env["WOOF_RDA_TAPE_SPILL_DIR"] = str(tmp_path / "tape")   # what leaves the card goes to disk, not host memory
    run = subprocess.run(
        [sys.executable, "-m", "woof_rda.engines.fourdvar.runner", "--phase", "da", "--background", "ifs",
         "--config", str(recipe), "--mesh-receipt", str(receipt), "--obs-dir", str(tmp_path / "obs"),
         "--aux-obs-dir", str(tmp_path / "aux"), "--start", (START + dt.timedelta(minutes=5)).isoformat(),
         "--gpu", "0", "--max-vram-gib", "14", "--out-dir", str(out)],
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=1500)
    assert run.returncode == 0, (run.stdout + run.stderr)[-6000:]

    receipt = json.loads((out / "da_receipt.json").read_text(encoding="utf-8"))
    for stage in ("stage1_summary", "stage2_summary"):
        assert receipt[stage]["iters_completed"] == 2
    assert receipt["stage1_summary"]["J_final"] < 0.5 * receipt["stage1_summary"]["J0"]
    # The second pass starts from the first one's result (WOOF 1.2.12), so its J0 holds that result's distance from
    # the forecast already: it goes on falling, and ends under half of what the forecast itself costs.
    forecast = float(re.search(r"([\d,.]+) at the forecast", run.stdout)[1].replace(",", ""))
    second = receipt["stage2_summary"]
    assert second["J_final"] < second["J0"] < forecast and second["J_final"] < 0.5 * forecast
    import netCDF4 as nc

    with nc.Dataset(receipt["out_an_nc"]) as ds:
        assert b"".join(ds["xtime"][0]).decode().startswith("2026-01-01_00:05:00")
        for name in ("u", "theta", "qv", "rho"):
            assert np.isfinite(np.ma.filled(ds[name][:], np.nan)).all(), name
