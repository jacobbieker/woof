"""MPAS-Ocean's file I/O runs on the Rust NetCDF path (rw_netcdf read, netcdf-writer write), not netCDF4.

netCDF4-python is only the independent reference reader here. What is pinned: the stored types
survive a round trip (an NC_INT stays an NC_INT, an NC_FLOAT an NC_FLOAT; the bridge's JSON
numbers alone cannot say), the words of a written file are the words handed in, a record appended
to a finished file keeps the old ones, and the run's output file is not there as a complete file
until it is closed.
"""
from __future__ import annotations

import numpy as np
import pytest

netCDF4 = pytest.importorskip("netCDF4")

from woof import netcdf_bridge  # noqa: E402
from woof.hex.mpas_ocean import stream_io_v842 as sio  # noqa: E402
from woof.io import nc_writer_bridge  # noqa: E402


def _need_bridges():
    try:
        netcdf_bridge.resolve_netcdf_bin()
    except Exception as error:  # noqa: BLE001
        pytest.skip(f"no rw_netcdf: {error}")
    if nc_writer_bridge.netcdf4_unavailable_reason() is not None:
        pytest.skip("no NetCDF-4 writer")


@pytest.fixture(autouse=True)
def _bridges():
    _need_bridges()


def _typed_file(path):
    with netCDF4.Dataset(path, "w", format="NETCDF4") as ds:
        ds.createDimension("Time", None)
        ds.createDimension("nCells", 3)
        ds.setncattr("zeta", "text")
        ds.setncattr("n_int", np.int32(7))
        ds.setncattr("r_float", np.float32(1.077))
        ds.setncattr("r_double", np.float64(2.5))
        ds.setncattr("alpha", np.int32(1))
        var = ds.createVariable("h", "f4", ("Time", "nCells"))
        var.setncattr("units", "m")
        var.setncattr("k", np.int32(3))
        var[0] = [1, 2, 3]


def test_the_bridge_names_each_attributes_stored_type_in_file_order(tmp_path):
    path = tmp_path / "typed.nc"
    _typed_file(path)
    ds = netcdf_bridge.Dataset(path)
    assert list(ds.global_attribute_types.items()) == [
        ("zeta", "char"), ("n_int", "i4"), ("r_float", "f4"), ("r_double", "f8"), ("alpha", "i4")]
    assert list(ds.variables["h"].attribute_types.items()) == [("units", "char"), ("k", "i4")]
    with sio._Source(path) as src:
        assert src.attribute_order() == ["zeta", "n_int", "r_float", "r_double", "alpha"]
        assert src.getncattr("r_float") == np.float32(1.077)
        assert type(src.getncattr("r_float")) is np.float32
        assert type(src.getncattr("n_int")) is np.int32
        assert src.variables["h"].dtype == np.float32
        assert src.variables["h"][...].tolist() == [[1.0, 2.0, 3.0]]


def test_a_mesh_file_round_trips_and_netcdf4_reads_it(tmp_path):
    path = tmp_path / "mesh.nc"
    words = {"areaCell": np.array([0.1, 0.2, 0.3], np.float32), "ids": np.array([3, 1, 2], np.int32),
             "x": np.array([1e300, -0.0, np.nan]), "xtime": np.frombuffer(b"abcdefgh", "S1").reshape(1, 8),
             "h": np.arange(3, dtype=np.float64).reshape(1, 3)}
    sio.write_mesh_file(path, dims={"Time": 1, "nCells": 3, "StrLen": 8}, attributes={
        "on_a_sphere": "NO", "sphere_radius": np.float32(1.5), "n": np.int32(7)}, variables={
        "xtime": (("Time", "StrLen"), words["xtime"]),
        "areaCell": (("nCells",), words["areaCell"], {"units": "m2", "k": np.int32(3)}),
        "ids": (("nCells",), words["ids"]), "x": (("nCells",), words["x"]), "h": (("Time", "nCells"), words["h"])})
    assert not path.with_name(path.name + ".partial").exists()
    with netCDF4.Dataset(path) as ds:
        assert ds.dimensions["Time"].isunlimited() and len(ds.dimensions["Time"]) == 1
        assert [type(ds.getncattr(k)) for k in ("on_a_sphere", "sphere_radius", "n")] == [str, np.float32, np.int32]
        assert type(ds.variables["areaCell"].getncattr("k")) is np.int32
        for name, want in words.items():
            ds.variables[name].set_auto_maskandscale(False)
            got = np.asarray(ds.variables[name][...])
            assert got.dtype == want.dtype and got.tobytes() == want.tobytes(), name
    variables, attributes, dims = sio.read_mesh_file(path)
    assert list(variables) == ["xtime", "areaCell", "ids", "x", "h"] and dims == {"Time": 1, "nCells": 3, "StrLen": 8}
    assert list(attributes) == ["on_a_sphere", "sphere_radius", "n"]
    for name, want in words.items():
        assert variables[name].dtype == want.dtype and variables[name].tobytes() == want.tobytes(), name


def test_a_text_attribute_with_a_nul_keeps_it_and_the_numbers_become_doubles(tmp_path):
    path = tmp_path / "nul.nc"
    sio.write_mesh_file(path, dims={"nCells": 1}, variables={"a": (("nCells",), np.zeros(1))},
                        attributes={"parent_id": "x\0y", "n": np.int32(7), "r": np.float32(0.5)})
    with netcdf_bridge.Dataset(path) as ds:
        assert ds.global_attributes["parent_id"] == "x\0y"
        assert dict(ds.global_attribute_types) == {"parent_id": "char", "n": "f8", "r": "f8"}


def test_variables_append_to_a_finished_file_and_keep_its_words_and_types(tmp_path):
    path = tmp_path / "init.nc"
    _typed_file(path)
    sio.append_variables(path, {"cm": (("nCells",), np.arange(3, dtype=np.int32), {"long_name": "cells"})},
                         {"beta": np.int32(5)})
    with netCDF4.Dataset(path) as ds:
        assert list(ds.variables) == ["h", "cm"]
        assert [type(ds.getncattr(k)).__name__ for k in ds.ncattrs()] == [
            "str", "int32", "float32", "float64", "int32", "int32"]
        assert ds.variables["h"][0].tolist() == [1.0, 2.0, 3.0] and ds.variables["cm"].dtype == np.int32
        assert ds.variables["cm"].long_name == "cells" and len(ds.dimensions["Time"]) == 1


def test_a_record_appended_to_a_finished_file_keeps_the_old_ones(tmp_path):
    path = tmp_path / "out.nc"
    dims = [("Time", 0, True), ("StrLen", 8, False), ("nCells", 2, False)]
    variables = [("xtime", "S1", ("Time", "StrLen"), {}), ("h", "f4", ("Time", "nCells"), {"units": "m"}),
                 ("area", "f8", ("nCells",), {}), ("start", "S1", ("StrLen",), {})]

    def record(t):
        return {"xtime": np.frombuffer(f"t{t}".ljust(8).encode(), "S1"), "h": np.array([t, t + 0.5], np.float32),
                "area": np.array([1.0, 2.0 + t]), "start": np.frombuffer(b"begin   ", "S1")}

    stream = sio._start(path, dims, [("title", "x")], variables)
    assert path.with_name(path.name + ".partial").exists() and not path.exists()
    stream.write(record(0))
    sio.finish_outputs(path)
    assert path.exists() and not path.with_name(path.name + ".partial").exists()
    for t in (1, 2):
        sio._stream_of(path).write(record(t))
        sio.finish_outputs(path)
    with netCDF4.Dataset(path) as ds:
        assert len(ds.dimensions["Time"]) == 3 and ds.getncattr("title") == "x"
        assert ds.variables["h"][:].tolist() == [[0.0, 0.5], [1.0, 1.5], [2.0, 2.5]]
        assert ds.variables["h"].units == "m"
        assert ds.variables["area"][:].tolist() == [1.0, 4.0]      # the last write of a fixed field wins
        assert [b"".join(r).decode().strip() for r in ds.variables["xtime"][:]] == ["t0", "t1", "t2"]
    assert sio.read_output(path)["xtime"] == ["t0", "t1", "t2"]


def test_reading_a_file_that_is_still_being_written_finishes_it(tmp_path):
    path = tmp_path / "open.nc"
    stream = sio._start(path, [("Time", 0, True), ("nCells", 2, False)], [],
                        [("h", "f8", ("Time", "nCells"), {})])
    stream.write({"h": np.array([1.0, 2.0])})
    assert sio.read_output(path)["h"].tolist() == [[1.0, 2.0]]
    assert not sio._STREAMS


def test_a_mesh_file_with_an_empty_time_reads_back_and_keeps_its_fixed_variables(tmp_path):
    path = tmp_path / "culled.nc"
    sio.write_mesh_file(path, dims={"Time": 0, "nCells": 3}, attributes={"on_a_sphere": "NO"}, variables={
        "areaCell": (("nCells",), np.array([0.1, 0.2, 0.3]))})
    variables, attributes, dims = sio.read_mesh_file(path)
    assert dims == {"Time": 0, "nCells": 3} and variables["areaCell"].tolist() == [0.1, 0.2, 0.3]
    # a replay of that file (an append to it) keeps the fixed variable though Time has no records
    sio.append_variables(path, {"cm": (("nCells",), np.arange(3, dtype=np.int32), {})})
    variables, attributes, dims = sio.read_mesh_file(path)
    assert list(variables) == ["areaCell", "cm"] and variables["areaCell"].tolist() == [0.1, 0.2, 0.3]
    assert dims["Time"] == 0 and variables["cm"].tolist() == [0, 1, 2]
    assert netcdf_bridge.Dataset(path).format == "Cdf5"       # the classic container is kept


def test_append_variables_makes_a_dimension_the_file_lacks(tmp_path):
    path = tmp_path / "init.nc"
    _typed_file(path)
    sio.append_variables(path, {"ro": (("nRunoff",), np.arange(4, dtype=np.int32), {})})
    _, _, dims = sio.read_mesh_file(path)
    assert dims["nRunoff"] == 4


def test_a_mesh_file_in_the_hdf5_container_with_an_empty_time_is_refused(tmp_path):
    path = tmp_path / "hdf5.nc"
    with pytest.raises(ValueError, match="HDF5"):
        sio.write_mesh_file(path, dims={"Time": 0, "nCells": 1}, attributes={}, format="NETCDF4",
                            variables={"a": (("nCells",), np.zeros(1))})
    assert not path.exists() and not sio._STREAMS


def test_a_failed_stream_is_unregistered_and_cannot_replace_a_good_file(tmp_path):
    path = tmp_path / "out.nc"
    dims = [("Time", 0, True), ("nCells", 2, False)]
    stream = sio._start(path, dims, [], [("h", "f8", ("Time", "nCells"), {})])
    stream.write({"h": np.array([1.0, 2.0])})
    sio.finish_outputs(path)
    good = path.read_bytes()
    pools = {"diagnostics": {}}
    with pytest.raises(Exception):
        sio.append_output(path, pools=pools)       # no pools to take the record from: it fails
    assert not sio._STREAMS and not path.with_name(path.name + ".partial").exists()
    sio.finish_outputs()
    assert path.read_bytes() == good
