"""The six-species first guess of the WRFDA ``cloud_cv_options`` lanes.

The tutorial's first guess (WSM3) has QCLOUD and QRAIN only, both zero.  This
copies it with the hydrometeors of a WRF forecast of the same domain run with
``mp_physics = 6`` (``MP=6 run_fgat.sh fc NAME``), whatever that file's time:
the lanes compare two programs on one state, which need not be balanced.

usage: python cloud_fg.py WRFINPUT FORECAST OUT
"""

import shutil
import sys

import netCDF4

SPECIES = ("QCLOUD", "QRAIN", "QICE", "QSNOW", "QGRAUP")


def main(first_guess, forecast, out) -> None:
    shutil.copyfile(first_guess, out)
    with netCDF4.Dataset(forecast) as src, netCDF4.Dataset(out, "a") as dst:
        src.set_auto_mask(False)
        for name in SPECIES:
            v = src.variables[name]
            if name not in dst.variables:
                w = dst.createVariable(name, v.dtype, v.dimensions)
                w.setncatts({k: v.getncattr(k) for k in v.ncattrs()})
            dst.variables[name][0] = v[0]
        dst.setncattr("MP_PHYSICS", src.getncattr("MP_PHYSICS"))


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])
