"""The chem preparation-time arrays reach the state on every preparation route.

The breakage this prevents: the dust statics and the sulfur latitude and
longitude were written only by woof.runtime.prepare_real_case, so a chem
forecast prepared on the mapped (hrrr-prs), ERA5 or GFS route reached the dust
process with no erodible cell and was refused at init.  CPU-only: the routes
may build their state on the host, so the writer must not assume the card.
"""
from types import SimpleNamespace

import numpy as np
import pytest

from woof.chem_table import chem_names, load_sets
from woof.core import chem_dust, chem_sulfur
from woof.core.chem_state import process_attr
from woof.core.chem_statics import attach_chem_statics, put_plane

ROUTES = ("woof/runtime.py", "woof/mapped_direct.py",
          "woof/era5_direct.py", "woof/gfs_direct.py")


def _state(table, ny=3, nx=4):
    state = SimpleNamespace(chem=SimpleNamespace(table=table))
    for module in (chem_dust, chem_sulfur):
        for alloc in module.ALLOCATES:
            shape = {"2d": (ny, nx), "rows_2d": (5, ny, nx)}.get(alloc.shape)
            if shape is not None:
                setattr(state, process_attr(alloc),
                        np.zeros(shape, dtype=alloc.dtype))
    return state


class _Grid:
    def latlon_mass(self):
        lat = np.linspace(30.0, 32.0, 12, dtype=np.float64).reshape(3, 4)
        return lat, -lat - 80.0


def test_host_state_takes_lat_lon_without_geography_and_dust_waits():
    table = load_sets(chem_names("gocart_simple"), ())
    state = _state(table)
    attach_chem_statics(state, _Grid(), None)
    by_name = {a.name: a for a in chem_sulfur.ALLOCATES}
    lat = getattr(state, process_attr(by_name["sulfur_xlat"]))
    np.testing.assert_array_equal(
        lat, _Grid().latlon_mass()[0].astype(np.float32))
    ready = {a.name: a for a in chem_dust.ALLOCATES}["dust_statics_ready"]
    # No geography: the dust statics stay unwritten, and the dust process's
    # init refuses by name rather than emitting from no erodible cell.
    assert not getattr(state, process_attr(ready)).any()


def test_chem_off_state_is_untouched():
    attach_chem_statics(SimpleNamespace(), object(), None)


def test_put_plane_writes_host_arrays_in_float32():
    state = SimpleNamespace(a=np.zeros((2, 2), np.float32))
    put_plane(state, "a", [[1.0, 2.0], [3.0, 1.0 / 3.0]])
    assert state.a.dtype == np.float32
    assert state.a[1, 1] == np.float32(1.0 / 3.0)


@pytest.mark.parametrize("route", ROUTES)
def test_every_real_preparation_route_attaches_the_chem_statics(route):
    from pathlib import Path
    source = (Path(__file__).resolve().parents[1] / route).read_text(
        encoding="utf-8")
    assert "attach_chem_statics(initial_result.state, grid," in source, route


def test_soilctop_reaches_the_uoc_planes():
    """SOILCTOP's categories 1-12 land in the UoC dust planes (dust_opt = 4
    reads them; written for every dust run so one prepared state serves all)."""
    from woof.core.chem_statics import UOC_SOILCTOP_NAMES, attach_dust_static_fields
    table = load_sets(chem_names("gocart_simple"), ())
    state = _state(table)
    top = np.arange(16 * 12, dtype=np.float64).reshape(16, 3, 4) / 1000.0
    ones = np.ones((3, 4))
    attach_dust_static_fields(state, {"EROD": np.stack([ones] * 3), "CLAYFRAC": ones,
                                      "SANDFRAC": ones, "SOILCTOP": top})
    by_name = {a.name: a for a in chem_dust.ALLOCATES}
    for k, name in enumerate(UOC_SOILCTOP_NAMES):
        np.testing.assert_array_equal(getattr(state, process_attr(by_name[name])),
                                      top[k].astype(np.float32))


def test_hex_uoc_soil_texture_is_the_cells_dominant_category():
    """An MPAS mesh carries one soil category per cell: under dust_opt = 4 the
    hex statics write it as the whole top-soil fraction."""
    from woof.hex.chem_wrf import attach_statics
    table = load_sets(chem_names("gocart_simple"), ())
    state = _state(table, ny=1, nx=5)
    runtime = SimpleNamespace(state=state, table=table, ncells=5,
                              cfg=SimpleNamespace(dust_opt=4))
    ones = np.ones(5)
    fields = {"EROD": np.stack([ones] * 3), "CLAYFRAC": ones, "SANDFRAC": ones}
    receipt = attach_statics(runtime, lat_deg=ones, lon_deg=ones, fields=fields,
                             isltyp=np.array([1, 12, 14, 3, 16]))
    assert "soil_top_cat" in receipt
    by_name = {a.name: a for a in chem_dust.ALLOCATES}
    plane = lambda k: getattr(state, process_attr(by_name[f"dust_soilctop_{k}"]))[0]
    np.testing.assert_array_equal(plane(1), [1, 0, 0, 0, 0])
    np.testing.assert_array_equal(plane(12), [0, 1, 0, 0, 0])
    np.testing.assert_array_equal(plane(3), [0, 0, 0, 1, 0])
    assert sum(plane(k)[2] + plane(k)[4] for k in range(1, 13)) == 0
