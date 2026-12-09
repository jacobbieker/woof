"""Host-side inputs for run_multi_inc.sh (the multi_inc lane; netCDF4 is on the host, not in the
oracle container).

``crop SRC DST N``
    A wrfinput with ``N`` points dropped on every side (the grid-dimension and
    patch-end attributes follow; the centre, and so WRFDA's map, stays).  The
    tutorial's 90x60 grid cannot be thinned (``(e_we - 1) mod f = 0`` needs a
    divisor of 89 and of 59); cropped by 1 it is 88x58, which thins by 3 to 30x20.
``be SRC DST NI NJ``
    ``SRC``'s ``be.dat`` (``bin_type`` 5: every column's bins are ``k``, the 2-D bin
    1) on an ``NI`` x ``NJ`` mass grid: ``da_setup_be_regional`` refuses a file
    whose ``ni``/``nj`` are not the grid's, and nothing else in a bin_type-5 file
    depends on them.
"""

from __future__ import annotations

import dataclasses
import sys

import numpy as np

_DIMS = {"west_east": 0, "west_east_stag": 0, "south_north": 1, "south_north_stag": 1}


def crop(src, dst, n: int) -> None:
    import netCDF4

    with netCDF4.Dataset(src) as a, netCDF4.Dataset(dst, "w", format=a.data_model) as b:
        a.set_auto_maskandscale(False)
        b.set_auto_maskandscale(False)
        for k, d in a.dimensions.items():
            b.createDimension(k, None if d.isunlimited() else (len(d) - 2 * n if k in _DIMS else len(d)))
        attrs = {k: a.getncattr(k) for k in a.ncattrs()}
        for k in ("WEST-EAST_GRID_DIMENSION", "SOUTH-NORTH_GRID_DIMENSION", "WEST-EAST_PATCH_END_UNSTAG",
                  "WEST-EAST_PATCH_END_STAG", "SOUTH-NORTH_PATCH_END_UNSTAG", "SOUTH-NORTH_PATCH_END_STAG"):
            if k in attrs:
                attrs[k] = np.int32(int(attrs[k]) - 2 * n)
        b.setncatts(attrs)
        for k, v in a.variables.items():
            o = b.createVariable(k, v.dtype, v.dimensions)
            o.setncatts({x: v.getncattr(x) for x in v.ncattrs()})
            idx = tuple(slice(n, len(a.dimensions[d]) - n) if d in _DIMS else slice(None) for d in v.dimensions)
            o[...] = v[idx]


def lowres_be(src, dst, ni: int, nj: int) -> None:
    from woof.da.var import be_dat as bd

    be = bd.read_be_dat(src)
    if be.bin_type != 5:
        raise SystemExit(f"{src}: bin_type {be.bin_type}; only bin_type 5 (no horizontal dependence) is re-gridded")
    col = be.bin[0, 0, :]
    if not (np.all(be.bin == col) and np.all(be.bin2d == be.bin2d[0, 0])):
        raise SystemExit(f"{src}: bins vary horizontally")
    out = dataclasses.replace(be, ni=ni, nj=nj, bin=np.broadcast_to(col, (ni, nj, be.nk)).copy(),
                              bin2d=np.full((ni, nj), be.bin2d[0, 0], dtype=be.bin2d.dtype))
    bd.write_be_dat(dst, out, endian=be.endian, real_size=be.real_size)


if __name__ == "__main__":
    cmd, *rest = sys.argv[1:]
    if cmd == "crop":
        crop(rest[0], rest[1], int(rest[2]))
    elif cmd == "be":
        lowres_be(rest[0], rest[1], int(rest[2]), int(rest[3]))
    else:
        raise SystemExit("usage: multi_inc_prep.py crop SRC DST N | be SRC DST NI NJ")
