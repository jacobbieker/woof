"""The MpasCellCuller.x oracle for tests/test_mpas_ocean_cull_v842.py (woof.hex.mpas_ocean.cull_v842).

Stages (PROVENANCE.md in tests/data/oracles/mpas_ocean_cull):

1. ``planar DIR`` (pb ``mesh`` env, mpas_tools 2.2.2): the planar cases' meshes
   (``make_planar_hex_mesh`` + ``convert``), their synthetic cull masks and mask
   files: ``DIR/<case>/mesh.nc`` (+ ``mask_*.nc``), small enough to commit.
2. ``qu240 DIR`` (pb ``mesh`` env): the QU240 base mesh (``build_spherical_mesh``,
   240 km everywhere, jigsaw): ``DIR/base_mesh.nc``.
3. ``inputs DIR --grid G --static S --qu240 B`` (woof env): the spherical cases'
   ``mesh.nc``: the culler's input variables of the mesh plus ``cullCell`` from
   ``cull_v842.ocean_cull_cell`` (landmask == 0 in the connected main ocean):
   ``x1.40962`` from the hex 120 km grid G and its static S's landmask (the Ian
   2022 case's mesh); ``qu240`` from B with each cell's landmask the static's at
   the nearest x1.40962 cell centre.
4. ``oracle CASEDIR [mask args]`` (pb ``mesh`` env): ``MpasCellCuller.x mesh.nc
   culled_mesh.nc [args] -c`` in CASEDIR and ``words.json``: every output
   variable's dims, dtype and sha256 of its little-endian words, the dims, the
   attributes but file_id, the sha256 of ``culled_graph.info`` and the ``-c`` maps,
   the sha256 of mesh.nc.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

CULLER_INPUTS = (
    "areaCell", "cellsOnVertex", "verticesOnEdge", "cellsOnEdge",
    "xCell", "yCell", "zCell", "latCell", "lonCell", "xEdge", "yEdge", "zEdge", "latEdge", "lonEdge",
    "xVertex", "yVertex", "zVertex", "latVertex", "lonVertex",
    "edgesOnCell", "nEdgesOnCell", "cellsOnCell", "verticesOnCell", "meshDensity",
    "nEdgesOnEdge", "edgesOnEdge", "weightsOnEdge", "dvEdge", "dcEdge", "angleEdge",
    "edgesOnVertex", "kiteAreasOnVertex", "areaTriangle",
)
SIDE_FILES = ("culled_graph.info", "cellMapForward.txt", "cellMapBackward.txt")


def sha256_file(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def array_words(a: np.ndarray) -> str:
    a = np.ascontiguousarray(a)
    return hashlib.sha256(a.astype(a.dtype.newbyteorder("<")).tobytes()).hexdigest()


def _libnetcdf():
    """The netCDF-C library netCDF4-python runs on (the env's), for the raw text attributes:
    netCDF4-python drops every NUL from a text attribute, and the culler writes one. This is the
    independent reference reader of the oracle: the product reads through the Rust bridge."""
    import ctypes
    import glob
    import os
    import netCDF4
    here = os.path.dirname(netCDF4.__file__)
    for pattern in (os.path.join(sys.prefix, "lib", "libnetcdf.so*"), os.path.join(sys.prefix, "lib", "libnetcdf*.dylib"),
                    os.path.join(here, ".dylibs", "libnetcdf*"), os.path.join(here, "..", "netCDF4.libs", "libnetcdf*"),
                    os.path.join(here, "..", "netcdf4.libs", "libnetcdf*")):
        for name in sorted(glob.glob(pattern)):
            try:
                lib = ctypes.CDLL(name)
            except OSError:
                continue
            c_int_p, c_size_p = ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_size_t)
            sig = {"nc_open": ([ctypes.c_char_p, ctypes.c_int, c_int_p], ctypes.c_int),
                   "nc_close": ([ctypes.c_int], ctypes.c_int),
                   "nc_inq_nvars": ([ctypes.c_int, c_int_p], ctypes.c_int),
                   "nc_inq_varname": ([ctypes.c_int, ctypes.c_int, ctypes.c_char_p], ctypes.c_int),
                   "nc_inq_natts": ([ctypes.c_int, c_int_p], ctypes.c_int),
                   "nc_inq_varnatts": ([ctypes.c_int, ctypes.c_int, c_int_p], ctypes.c_int),
                   "nc_inq_attname": ([ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_char_p], ctypes.c_int),
                   "nc_inq_att": ([ctypes.c_int, ctypes.c_int, ctypes.c_char_p, c_int_p, c_size_p], ctypes.c_int),
                   "nc_get_att_text": ([ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.c_char_p], ctypes.c_int),
                   "nc_get_att_double": ([ctypes.c_int, ctypes.c_int, ctypes.c_char_p,
                                          ctypes.POINTER(ctypes.c_double)], ctypes.c_int)}
            for fname, (argtypes, restype) in sig.items():
                getattr(lib, fname).argtypes, getattr(lib, fname).restype = argtypes, restype
            return lib
    raise RuntimeError(f"no libnetcdf under {sys.prefix}/lib or beside netCDF4")


def raw_attributes(path) -> dict:
    """``{"": {global}, var: {...}}``: each attribute as ``[type, value]``; text as every
    character (NULs too), numbers as lists."""
    import ctypes
    lib = _libnetcdf()
    ncid = ctypes.c_int()
    if lib.nc_open(str(path).encode(), 0, ctypes.byref(ncid)):
        raise RuntimeError(f"nc_open {path}")
    try:
        nvars = ctypes.c_int()
        lib.nc_inq_nvars(ncid, ctypes.byref(nvars))
        out = {}
        for varid in [-1] + list(range(nvars.value)):
            vname = ""
            if varid >= 0:
                buf = ctypes.create_string_buffer(257)
                lib.nc_inq_varname(ncid, varid, buf)
                vname = buf.value.decode()
            natts = ctypes.c_int()
            if varid < 0:
                lib.nc_inq_natts(ncid, ctypes.byref(natts))
            else:
                lib.nc_inq_varnatts(ncid, varid, ctypes.byref(natts))
            atts = {}
            for i in range(natts.value):
                nbuf = ctypes.create_string_buffer(257)
                lib.nc_inq_attname(ncid, varid, i, nbuf)
                xtype, alen = ctypes.c_int(), ctypes.c_size_t()
                lib.nc_inq_att(ncid, varid, nbuf, ctypes.byref(xtype), ctypes.byref(alen))
                if xtype.value == 2:          # NC_CHAR
                    tbuf = ctypes.create_string_buffer(alen.value + 1)
                    lib.nc_get_att_text(ncid, varid, nbuf, tbuf)
                    atts[nbuf.value.decode()] = ["char", tbuf.raw[:alen.value].decode("latin-1")]
                else:
                    dbuf = (ctypes.c_double * max(alen.value, 1))()
                    lib.nc_get_att_double(ncid, varid, nbuf, dbuf)
                    atts[nbuf.value.decode()] = [f"type{xtype.value}", list(dbuf[:alen.value])]
            out[vname] = atts
        return out
    finally:
        lib.nc_close(ncid)


def file_words(path) -> dict:
    """Every variable's words, dims and attributes, the dims and the global attributes
    (file_id dropped: random per run) of a netCDF file."""
    import netCDF4
    raw = raw_attributes(path)
    with netCDF4.Dataset(path) as ds:
        ds.set_auto_mask(False)
        dims = {n: (0 if d.isunlimited() else len(d)) for n, d in ds.dimensions.items()}
        variables = {}
        for name, var in ds.variables.items():
            data = np.asarray(var[...])
            variables[name] = {"dims": list(var.dimensions), "dtype": data.dtype.str.lstrip("<>|="),
                               "shape": list(data.shape), "sha256": array_words(data),
                               "attributes": raw.get(name, {})}
        fmt = ds.data_model
    attrs = {k: v for k, v in raw[""].items() if k != "file_id"}
    return {"format": fmt, "dims": dims, "variables": variables, "attributes": attrs}


def write_input(path, variables: dict, dims_of: dict, attributes: dict, cull_cell=None):
    """mesh.nc: the culler's input variables (stored dtypes and dims) + cullCell."""
    import netCDF4
    with netCDF4.Dataset(path, "w", format="NETCDF3_64BIT_OFFSET") as ds:
        sizes = {}
        for name, value in variables.items():
            for dn, n in zip(dims_of[name], np.shape(value)):
                sizes[dn] = n
        if cull_cell is not None:
            sizes["nCells"] = len(cull_cell)
        for dn, n in sizes.items():
            ds.createDimension(dn, n)
        for k, v in attributes.items():
            ds.setncattr(k, v)
        for name, value in variables.items():
            var = ds.createVariable(name, np.asarray(value).dtype, dims_of[name])
            var[...] = value
        if cull_cell is not None:
            ds.createVariable("cullCell", "i4", ("nCells",))[...] = np.asarray(cull_cell, np.int32)


def read_culler_inputs(path):
    import netCDF4
    with netCDF4.Dataset(path) as ds:
        ds.set_auto_mask(False)
        vs = {n: np.asarray(ds[n][...]) for n in CULLER_INPUTS if n in ds.variables}
        dims_of = {n: ds[n].dimensions for n in vs}
        attrs = {n: ds.getncattr(n) for n in ds.ncattrs()}
    return vs, dims_of, attrs


# -- stage 1: planar cases --------------------------------------------------------------------------

def planar(out: Path) -> None:
    from mpas_tools.mesh.conversion import convert
    from mpas_tools.planar_hex import make_planar_hex_mesh
    import netCDF4
    out.mkdir(parents=True, exist_ok=True)
    ds = make_planar_hex_mesh(nx=10, ny=12, dc=10.0e3, nonperiodic_x=True, nonperiodic_y=False)
    base = out / "planar_base.nc"
    convert(ds, graphInfoFileName=str(out / "graph.info")).to_netcdf(base, format="NETCDF3_64BIT")
    vs, dims_of, attrs = read_culler_inputs(base)
    n = vs["areaCell"].size
    coc = vs["cellsOnCell"].astype(np.int64) - 1
    nec = vs["nEdgesOnCell"].astype(np.int64)
    x, y = vs["xCell"], vs["yCell"]
    cull = ((x > np.percentile(x, 60)) & (y > np.percentile(y, 30))).astype(np.int32)   # a "continent"
    # an island: a kept cell inside the continent whose neighbours are all culled
    inside = np.flatnonzero(cull == 1)
    for c in inside:
        nbrs = coc[c, :nec[c]]
        if (nbrs >= 0).all() and (cull[nbrs] == 1).all():
            island = int(c)
            break
    cull[island] = 0
    # a lake: a culled cell whose neighbours are all kept
    for c in np.flatnonzero(cull == 0):
        nbrs = coc[c, :nec[c]]
        if (x[c] < np.percentile(x, 40)) and (nbrs >= 0).all() and (cull[nbrs] == 0).all():
            lake = int(c)
            break
    cull[lake] = 1
    # a cell with cullCell == 2 (not removed: the culler tests == 1) and one with a negative area
    two = int(np.flatnonzero(cull == 0)[5])
    cull[two] = 2
    neg = int(np.flatnonzero(cull == 0)[17])
    vs["areaCell"] = vs["areaCell"].copy()
    vs["areaCell"][neg] = -vs["areaCell"][neg]
    case = out / "planar"
    case.mkdir(exist_ok=True)
    write_input(case / "mesh.nc", vs, dims_of, attrs, cull)
    (case / "case.json").write_text(json.dumps({"island": island, "lake": lake, "cull_two": two,
                                                "negative_area": neg, "args": []}, indent=1))
    # the masks case: no cullCell; -i (keep a disc and a transect) then -p (preserve a seed strip)
    case = out / "planar_masks"
    case.mkdir(exist_ok=True)
    write_input(case / "mesh.nc", {k: v for k, v in vs.items() if k != "areaCell"} | {"areaCell": np.abs(vs["areaCell"])},
                dims_of, attrs, None)
    r = np.hypot(x - x.mean(), y - y.mean())
    region = np.stack([(r < 0.25 * r.max()), (x < np.percentile(x, 15))], axis=1).astype(np.int32)
    transect = (np.abs(y - np.median(y)) < 6.0e3).astype(np.int32)[:, None]
    with netCDF4.Dataset(case / "mask_invert.nc", "w", format="NETCDF3_64BIT_OFFSET") as m:
        m.createDimension("nCells", n)
        m.createDimension("nRegions", 2)
        m.createDimension("nTransects", 1)
        m.createVariable("regionCellMasks", "i4", ("nCells", "nRegions"))[...] = region
        m.createVariable("transectCellMasks", "i4", ("nCells", "nTransects"))[...] = transect
    seed = (np.abs(x - np.percentile(x, 70)) < 6.0e3).astype(np.int32)
    with netCDF4.Dataset(case / "mask_preserve.nc", "w", format="NETCDF3_64BIT_OFFSET") as m:
        m.createDimension("nCells", n)
        m.createVariable("cellSeedMask", "i4", ("nCells",))[...] = seed
    (case / "case.json").write_text(json.dumps({"args": ["-i", "mask_invert.nc", "-p", "mask_preserve.nc"]},
                                               indent=1))


# -- stage 2: QU240 ---------------------------------------------------------------------------------

def qu240(out: Path) -> None:
    from mpas_tools.mesh.creation.build_mesh import build_spherical_mesh
    out.mkdir(parents=True, exist_ok=True)
    lon = np.arange(-180.0, 181.0, 1.0)
    lat = np.arange(-90.0, 91.0, 1.0)
    build_spherical_mesh(240.0 * np.ones((lat.size, lon.size)), lon, lat, out_filename="base_mesh.nc",
                         earth_radius=6371.0e3, dir=str(out), plot_cellWidth=False)


# -- stage 3: the spherical cases' inputs (woof env) ------------------------------------------------

def inputs(out: Path, grid: Path, static: Path, base_qu240: Path | None) -> None:
    from woof.hex.mpas_ocean import cull_v842
    from woof.hex.mpas_ocean import stream_io_v842
    sv, _, _ = stream_io_v842.read_mesh_file(static, ("landmask", "xCell", "yCell", "zCell"))
    landmask = np.asarray(sv["landmask"]).ravel()
    vs, dims_of, attrs = read_culler_inputs(grid)
    cull = cull_v842.ocean_cull_cell(landmask, vs["cellsOnCell"], vs["nEdgesOnCell"])
    case = out / "x1.40962"
    case.mkdir(parents=True, exist_ok=True)
    write_input(case / "mesh.nc", vs, dims_of, attrs, cull)
    (case / "case.json").write_text(json.dumps({"args": [], "source_grid_sha256": sha256_file(grid),
                                                "landmask_sha256": array_words(landmask.astype(np.int32)),
                                                "kept_cells": int((cull == 0).sum())}, indent=1))
    if base_qu240 is None:
        return
    qv, qdims, qattrs = read_culler_inputs(base_qu240)
    # each QU240 cell takes the landmask of the nearest x1.40962 cell centre (largest dot product)
    a = np.stack([sv["xCell"], sv["yCell"], sv["zCell"]], axis=1)
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    b = np.stack([qv["xCell"], qv["yCell"], qv["zCell"]], axis=1)
    b /= np.linalg.norm(b, axis=1, keepdims=True)
    nearest = np.concatenate([np.argmax(b[i:i + 512] @ a.T, axis=1) for i in range(0, len(b), 512)])
    qland = landmask[nearest]
    qcull = cull_v842.ocean_cull_cell(qland, qv["cellsOnCell"], qv["nEdgesOnCell"])
    case = out / "qu240"
    case.mkdir(parents=True, exist_ok=True)
    write_input(case / "mesh.nc", qv, qdims, qattrs, qcull)
    (case / "case.json").write_text(json.dumps({"args": [], "source_mesh_sha256": sha256_file(base_qu240),
                                                "kept_cells": int((qcull == 0).sum())}, indent=1))


# -- stage 4: the oracle ----------------------------------------------------------------------------

def oracle(case: Path, culler: str) -> None:
    meta = json.loads((case / "case.json").read_text()) if (case / "case.json").exists() else {"args": []}
    for f in ("culled_mesh.nc",) + SIDE_FILES:
        (case / f).unlink(missing_ok=True)
    cmd = [culler, "mesh.nc", "culled_mesh.nc", *meta["args"], "-c"]
    run = subprocess.run(cmd, cwd=case, capture_output=True, text=True)
    (case / "culler.log").write_text(run.stdout + run.stderr)
    if run.returncode:
        sys.exit(f"{cmd}: exit {run.returncode}")
    words = file_words(case / "culled_mesh.nc")
    words["command"] = ["MpasCellCuller.x", *cmd[1:]]
    words["side_files"] = {f: sha256_file(case / f) for f in SIDE_FILES}
    words["input_sha256"] = {f.name: sha256_file(f) for f in sorted(case.glob("m*.nc")) if f.name != "culled_mesh.nc"}
    (case / "words.json").write_text(json.dumps(words, indent=1, sort_keys=False) + "\n")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="stage", required=True)
    sub.add_parser("planar").add_argument("out", type=Path)
    sub.add_parser("qu240").add_argument("out", type=Path)
    s = sub.add_parser("inputs")
    s.add_argument("out", type=Path)
    s.add_argument("--grid", type=Path, required=True)
    s.add_argument("--static", type=Path, required=True)
    s.add_argument("--qu240", type=Path)
    s = sub.add_parser("oracle")
    s.add_argument("case", type=Path)
    s.add_argument("--culler", default="MpasCellCuller.x")
    a = p.parse_args(argv)
    if a.stage == "planar":
        planar(a.out)
    elif a.stage == "qu240":
        qu240(a.out)
    elif a.stage == "inputs":
        inputs(a.out, a.grid, a.static, a.qu240)
    else:
        oracle(a.case, a.culler)


if __name__ == "__main__":
    main()
