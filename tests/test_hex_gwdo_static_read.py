"""The v8.4.1 driver's GWDO static read: MPAS's 0/0 effective length.

``get_ol4`` writes NaN on a one-pixel box (sub-700 m cells at mid latitude),
where ``var2d`` is 0 and ``bl_gwdo``'s ``ldrag`` keeps the word unread.  The
reader makes those words 0 and still refuses a NaN the drag would read.
"""

import numpy as np
import pytest

netCDF4 = pytest.importorskip("netCDF4")

from woof.hex.drivers import run_cuda_v841_full_physics_x4 as proof  # noqa: E402

FIELDS = proof.GWDO_STATIC_FIELDS


def _write(path, values):
    with netCDF4.Dataset(path, "w") as ds:
        ds.createDimension("nCells", 4)
        for name in FIELDS:
            ds.createVariable(name, "f4", ("nCells",))[:] = values[name]


def _statics():
    rng = np.random.default_rng(7)
    values = {name: rng.uniform(0.0, 1.0, 4).astype(np.float32)
              for name in FIELDS}
    values["var2d"] = np.array([0.0, 12.5, 0.0, 3.0], np.float32)
    return values


def _read(path):
    with netCDF4.Dataset(path) as ds:
        return proof._read_gwdo_statics(ds)


def test_a_finite_static_reads_word_for_word(tmp_path):
    values = _statics()
    _write(tmp_path / "s.nc", values)
    out = _read(tmp_path / "s.nc")
    assert list(out) == list(FIELDS)
    for name in FIELDS:
        assert out[name].dtype == np.float32
        assert out[name].tobytes() == values[name].tobytes(), name


def test_the_one_pixel_box_nan_becomes_zero_where_var2d_is_zero(tmp_path):
    values = _statics()
    values["ol4"][[0, 2]] = np.float32("nan")
    _write(tmp_path / "s.nc", values)
    out = _read(tmp_path / "s.nc")
    assert out["ol4"][[0, 2]].view(np.uint32).tolist() == [0, 0]
    assert out["ol4"][[1, 3]].tobytes() == values["ol4"][[1, 3]].tobytes()
    for name in FIELDS[:-1]:
        assert out[name].tobytes() == values[name].tobytes(), name


def test_a_nan_the_drag_would_read_is_still_refused(tmp_path):
    values = _statics()
    values["ol2"][1] = np.float32("nan")
    _write(tmp_path / "s.nc", values)
    with pytest.raises(FloatingPointError, match="ol2.*var2d > 0"):
        _read(tmp_path / "s.nc")


def test_the_other_statics_stay_finite_or_refused(tmp_path):
    values = _statics()
    values["oa3"][0] = np.float32("nan")
    _write(tmp_path / "s.nc", values)
    with pytest.raises(FloatingPointError, match="oa3"):
        _read(tmp_path / "s.nc")
