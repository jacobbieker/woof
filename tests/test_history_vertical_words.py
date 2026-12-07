"""History frames carry the vertical-coordinate and base-state words a
WRFDA-style analysis rebuilds the column from, on every route."""
from types import SimpleNamespace

import numpy as np
import pytest

from woof.core.grid import finalize_vertical_coord, make_vertical_coord
from woof.io.history_layout import vertical_history_fields


def _coord(nz=10, p_top=5000.0):
    coord = make_vertical_coord(nz, hybrid_opt=2, etac=0.2)
    finalize_vertical_coord(coord, p_top)
    return coord


def test_the_words_are_the_integrated_coordinate_and_wrfs_base_state():
    coord = _coord()
    words = vertical_history_fields(coord, SimpleNamespace(base_temp=285.0))
    for name in ("DNW", "RDNW", "DN", "RDN", "FNM", "FNP", "C1H", "C2H", "C3H", "C4H"):
        assert words[name].shape == (10,) and words[name].dtype == np.float32
        np.testing.assert_array_equal(words[name], np.asarray(getattr(coord, name.lower()), np.float32))
    for name in ("C1F", "C2F", "C3F", "C4F"):
        assert words[name].shape == (11,)
    assert float(words["T00"]) == 285.0 and words["T00"].shape == ()
    assert {n: float(words[n]) for n in ("P00", "TLP", "TISO", "TLP_STRAT", "P_STRAT")} == {
        "P00": 1e5, "TLP": 50.0, "TISO": 200.0, "TLP_STRAT": -11.0, "P_STRAT": 0.0}
    # the c2/c4 pairs are the finalized ones (they carry p0 - p_top)
    assert np.any(words["C2H"] != 0)


def test_no_words_before_the_coordinate_is_finalized():
    assert vertical_history_fields(make_vertical_coord(10, hybrid_opt=2, etac=0.2)) == {}
    assert vertical_history_fields(None) == {}


def test_a_compressed_frame_becomes_a_classic_copy_word_for_word(tmp_path):
    netCDF4 = pytest.importorskip("netCDF4")
    from woof.io.analysis_bundle import classic_copy, file_format

    src = tmp_path / "wrfout_d01"
    with netCDF4.Dataset(src, "w", format="NETCDF4_CLASSIC") as nc:
        nc.createDimension("Time", None)
        nc.createDimension("bottom_top", 3)
        nc.createDimension("DateStrLen", 19)
        nc.TITLE = "woof"
        t = nc.createVariable("T", "f4", ("Time", "bottom_top"), zlib=True)
        t.units = "K"
        t[0] = np.array([1.5, np.float32(1e-38), -2.0], np.float32)
        times = nc.createVariable("Times", "S1", ("Time", "DateStrLen"))
        times[0] = netCDF4.stringtochar(np.array(["2026-02-09_08:00:00"], "S19"))
    out = classic_copy(src, tmp_path / "fg.nc")
    assert file_format(out) == "Cdf5"
    with netCDF4.Dataset(src) as a, netCDF4.Dataset(out) as b:
        assert b.TITLE == "woof" and b.variables["T"].units == "K"
        assert b.dimensions["Time"].isunlimited()
        assert a.variables["T"][:].tobytes() == b.variables["T"][:].tobytes()
        assert b"".join(b.variables["Times"][0]) == b"2026-02-09_08:00:00"
    # a classic file is used as it is
    assert classic_copy(out, tmp_path / "again.nc") == out
