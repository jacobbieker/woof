# WOOF-OPTIN: wrfchem_pnnl
"""WRF-Chem's CBM-Z gas phase, WRF v4.8.1 (chem/module_cbmz*.F), on device: one thread per (i, j) column.

``Cbmz(runtime)`` holds the Registry's species indices and counts and the namelist keys the files read (in
oracle/cbmz/runtime_names.txt's order).  ``step`` is ``cbmz_driver`` (the mechanism, box by box, integrated by
RODAS3), ``addemiss`` is ``cbmz_addemiss_anthro`` and ``init`` is ``cbmz_init_wrf_mixrats``; all are graded word for
word against the gfortran -O0 oracle (oracle/cbmz, tests/test_wrfchem_pnnl_cbmz_parity.py).  The kernel is
tools/transcribe_cbmz.py's translation; a box whose RODAS integration fails records a fatal instead of falling back
to LSODES as WRF does.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import mosaic as _mo

KERNEL = Path(__file__).resolve().parent / "cbmz.cu"
#: per-thread workspace of cbmz.cu (CZ_WS_F, CZ_WS_D, CZ_WS_I)
_WS = (16384, 16384, 4096)
#: per-level fields of ``col``: T, p8w, t8w, p, rho, dz8w, z, z_at_w, alt, then the 13 photolysis rates
NLEV = 22
LDROG = 17
CHUNK = 256


def runtime_names() -> list[str]:
    path = Path(__file__).resolve().parents[1] / "oracle" / "cbmz" / "runtime_names.txt"
    return path.read_text().split()


class Cbmz:
    def __init__(self, runtime):
        rt = np.ascontiguousarray(runtime, np.int32).ravel()
        if rt.size != len(runtime_names()):
            raise ValueError(f"Cbmz takes {len(runtime_names())} runtime values, given {rt.size}")
        self.runtime = rt
        names = runtime_names()
        self.num_chem = int(rt[names.index("num_chem")])
        self.num_moist = int(rt[names.index("num_moist")])
        self.num_emis_ant = int(rt[names.index("num_emis_ant")])
        self.bytes = _mo.module_bytes(KERNEL) + 256

    def _run(self, mode, chem, col, *, moist=None, vdrog3=None, emis_ant=None, ipar=(1, 1, 180, 0, 9),
             fpar=(60.0, 60.0, 12.0, 9.81), curr_secs=0.0):
        import cupy as cp
        chem = np.ascontiguousarray(chem, np.float32)
        ncol, nc, nk = chem.shape
        moist = np.zeros((ncol, self.num_moist, nk), np.float32) if moist is None else moist
        vdrog3 = np.zeros((ncol, LDROG, nk), np.float32) if vdrog3 is None else vdrog3
        kemit = int(ipar[4])
        emis_ant = np.zeros((ncol, self.num_emis_ant, kemit), np.float32) if emis_ant is None else emis_ant
        d = [cp.asarray(np.ascontiguousarray(a, np.float32).ravel()) for a in (chem, moist, col, vdrog3, emis_ant)]
        chunk = min(CHUNK, ncol)
        mods = cp.zeros(chunk * self.bytes // 4, cp.int32)
        wf, wd, wi = (cp.zeros(chunk * n, t) for n, t in zip(_WS, (cp.float32, cp.float64, cp.int32)))
        status = cp.zeros(ncol, cp.int32)
        fn = _mo._module(KERNEL).get_function("wrfchem_pnnl_cbmz")
        rt = cp.asarray(self.runtime)
        fp = cp.asarray(np.asarray(fpar, np.float32))
        dp = cp.asarray(np.array([curr_secs], np.float64))
        for offset in range(0, ncol, chunk):
            n = min(chunk, ncol - offset)
            ip = cp.asarray(np.array([mode, nk, ncol, offset, *ipar], np.int32))
            fn(((n + 31) // 32,), (32,), (mods, rt, d[0], d[1], d[2], d[3], d[4], wf, wd, wi, ip, fp, dp, status))
        st = cp.asnumpy(status)
        if st.any():
            raise RuntimeError(f"cbmz: fatal at line(s) {sorted(set(st[st != 0].tolist()))}")
        return cp.asnumpy(d[0]).reshape(ncol, nc, nk), cp.asnumpy(d[3]).reshape(ncol, LDROG, nk)

    def step(self, chem, moist, col, vdrog3=None, *, dtstep, dtstepc=None, ktau=1, ktauc=None, julday=180,
             gmt=12.0, curr_secs=0.0):
        """``cbmz_driver`` on each column: chem (ncol, num_chem, nk) ppmv, moist (ncol, num_moist, nk), col (ncol,
        NLEV, nk); ``dtstepc``/``ktauc`` the chem step's (default dtstep/ktau).  Returns (chem, vdrog3 (ncol, 17,
        nk))."""
        return self._run(0, chem, col, moist=moist, vdrog3=vdrog3,
                         ipar=(ktau, ktau if ktauc is None else ktauc, julday, 0, 9),
                         fpar=(dtstep, dtstep if dtstepc is None else dtstepc, gmt, 9.81), curr_secs=curr_secs)

    def addemiss(self, chem, col, emis_ant, *, dtstep, kemit):
        """``cbmz_addemiss_anthro``: emis_ant (ncol, num_emis_ant, kemit).  Returns chem."""
        return self._run(1, chem, col, emis_ant=emis_ant, ipar=(1, 1, 180, 0, kemit), fpar=(dtstep, dtstep, 0, 9.81))[0]

    def init(self, chem, col, *, numgas, g=9.81):
        """``cbmz_init_wrf_mixrats``: the HCl start profile from z_at_w.  Returns chem."""
        return self._run(2, chem, col, ipar=(1, 1, 180, numgas, 9), fpar=(60.0, 60.0, 0.0, g))[0]
