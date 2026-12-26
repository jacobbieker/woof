"""A cv5 ``be.dat`` with the hydrometeors' records of WRFDA's ``gen_be_v3`` (``cloud_cv_options = 2``).

``gen_be_v3`` writes one ``be_QCLOUD.dat`` ... ``be_QGRAUP.dat`` per species, and its
``combine_be_cv7_ccv2`` joins them to cv7 statistics (bin_type 5) with a ``w`` record.  This joins them to
the tutorial's cv5 file instead, without ``w``, so the lane changes one thing.  The domain's statistics are
repeated for each of the cv5 file's 2-D bins.

usage: python tools/wrfda_oracle/cloud_be.py CV5_BE_DAT GEN_BE_V3_DIR OUT
"""

import dataclasses
import sys
from pathlib import Path

import numpy as np
from scipy.io import FortranFile

from woof.da.var import be_dat as bd


def species(path: Path, nk: int, nb2d: int):
    with FortranFile(path, "r", ">u4") as f:
        if int(np.frombuffer(f.read_record("V1").tobytes(), ">i4")[2]) != nk:
            raise SystemExit(f"{path}: not {nk} levels")
        for _ in range(4):   # bin_type, num_bins, bin, bin2d
            f.read_record("V1")
        name = f.read_record("S10")[0].decode().strip().lower()
        if int(f.read_record(">i4")[0]) != 3:
            raise SystemExit(f"{path}: not a 3-D variable")
        evec, eval_, evec_loc, eval_loc, length = (f.read_record(">f8").astype(np.float64) for _ in range(5))
    eigen = bd.BeEigen(name, evec.reshape((nk, nk), order="F"), eval_,
                       np.repeat(evec_loc.reshape((nk, nk, 1), order="F"), nb2d, axis=2),
                       np.repeat(eval_loc.reshape((nk, 1)), nb2d, axis=1))
    return eigen, length


def main(cv5: str, gen_be: str, out: str) -> None:
    be = bd.read_be_dat(cv5)
    parts = [species(Path(gen_be) / f"be_{n.upper()}.dat", be.nk, be.num_bins2d) for n in bd._HYDRO_NAMES]
    be = dataclasses.replace(be, hydro=tuple(e for e, _ in parts), rf_lengthscale_hydro=tuple(s for _, s in parts))
    bd.write_be_dat(out, be)
    for e, s in parts:
        print(f"{e.name:7s} {e.eval_glo.sum() ** 0.5:.3e} kg/kg over the column, modes above 1e-12: "
              f"{int((e.eval_glo > 1e-12).sum())}, length scales {s.min():.2f}-{s.max():.2f} grid lengths")


if __name__ == "__main__":
    main(*sys.argv[1:4])
