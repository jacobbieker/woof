"""IFS turbulent diffusion core (woof.core.ifs_vdf) word for word against OpenIFS CY48R1.1 VDFMAIN itself.

The fixtures (tests/data/ifs_vdf_oracle, tools/ifs_vdf_oracle) are VDFMAIN's calls recorded in the OpenIFS SCM
with the IFS flux boundary condition: 20 columns on L91 and L137 covering the four boundary-layer types, the
EDMF updraft, turbulent orographic form drag and the subgrid-orography coefficients.  ``vdf_core`` takes
VDFMAIN's inputs, the surface seam and the updraft's results as recorded, and must land on every word of the
exchange coefficients, the form-drag coefficients, the implicit solutions, the tendencies, the flux profiles
and the diagnostics VDFMAIN returns, on whichever backend runs it (CUDA, the host backend, Metal).
"""
from __future__ import annotations

import struct
from decimal import Decimal, getcontext

import numpy as np
import pytest

from conftest import requires_gpu

from woof.core import ifs_vdf

GRIDS = ("L91", "L137")
DATA = ifs_vdf.KERNEL.parents[3] / "tests" / "data" / "ifs_vdf_oracle"


def _load(grid):
    with np.load(DATA / f"{grid}.npz", allow_pickle=False) as d:
        return {k: d[k] for k in d.files}


def _inputs(d):
    lev = dict(zip(ifs_vdf.LEVEL_IN, ["in.PUM1", "in.PVM1", "in.PTM1", "in.PQM1", "in.PLM1", "in.PIM1", "in.PGEOM1",
                                       "in.PHRLW", "in.PHRSW", "in.PSOTEU", "in.PSOTEV", "in.PSOBETA", "in.PTE",
                                       "in.PQE", "in.PLE", "in.PIE", "in.PVOM", "in.PVOL", "plume.PRI"]))
    half = dict(zip(ifs_vdf.HALF_IN, ["in.PAPHM1", "in.PGEOH", "plume.ZMFLX", "plume.ZSLGUH", "plume.ZQTUH",
                                       "plume.ZUUH", "plume.ZVUH"]))
    cols = dict(zip(ifs_vdf.COLUMN_IN, ["sfc.PZ0M", "in.PSIGFLT", "in.PUCURR", "in.PVCURR", "sfc.ZKMFL",
                                         "sfc.ZCFM(:,KLEV)", "sfc.PKH(:,KLEV)", "sfc.PEVAPSNW", None, None, None,
                                         "setup.ZEXTSHF", "setup.ZEXTLHF", "plume.ZKHVFL", "plume.PZINV",
                                         "pp.PDIFTS(:,KLEV)", "pp.PDIFTQ(:,KLEV)"]))
    ints = dict(zip(ifs_vdf.INT_IN, ["plume.KPBLTYPE", "plume.IINV", "plume.ICBASE", "plume.ICTOP"]))
    out = {k: d[v] for k, v in {**lev, **half, **cols, **ints}.items() if v}
    out["frti7"] = d["in.PFRTI"][6]
    out["tskti1"] = d["sfc.PTSKTI"][0]
    out["tskti7"] = d["sfc.PTSKTI"][6]
    return out


#: port output -> fixture key (and whether the lowest level is VDFMAIN's unset word)
EXPECTED = {
    "kh": ("excu.PKH", False), "km": ("excu.PKM", True), "cfm": ("excu.ZCFM", False), "cfh": ("excu.ZCFH", True),
    "tofdc": ("tofd.ZTOFDC", False), "udif": ("dif.ZUDIF", False), "vdif": ("dif.ZVDIF", False),
    "slgdif": ("dif.ZSLGDIF", False), "qtdif": ("dif.ZQTDIF", False), "slge": ("incr.ZSLGE", False),
    "qte": ("incr.ZQTE", False), "slgewodis": ("incr.ZSLGEWODIS", False), "disgw3d": ("incr.PDISGW3D", False),
    "vom": ("out.PVOM", False), "vol": ("out.PVOL", False), "te": ("out.PTE", False), "qe": ("out.PQE", False),
    "le": ("out.PLE", False), "ie": ("out.PIE", False), "difts": ("out.PDIFTS", False),
    "diftq": ("out.PDIFTQ", False), "diftl": ("out.PDIFTL", False), "difti": ("out.PDIFTI", False),
    "strtu": ("out.PSTRTU", False), "strtv": ("out.PSTRTV", False), "strsou": ("out.PSTRSOU", False),
    "strsov": ("out.PSTRSOV", False), "pblh": ("dpbl.PBLH", False), "zinv": ("pbltype.PZINV", False),
    "vdis": ("out.PVDIS", False), "vdisg": ("out.PVDISG", False), "tofdu": ("out.PTOFDU", False),
    "tofdv": ("out.PTOFDV", False), "khfl": ("flx.ZKHFL", False), "kqfl": ("flx.ZKQFL", False),
    "pbltype": ("pbltype.KPBLTYPE", False), "iinv": ("pbltype.IINV", False), "icbase": ("pbltype.ICBASE", False),
    "ictop": ("pbltype.ICTOP", False),
}


@pytest.mark.parametrize("grid", GRIDS)
def test_setup_levels_are_sucumf(grid):
    d = _load(grid)
    levels = ifs_vdf.setup_levels(d["grid.vah"], d["grid.vbh"])
    for n in range(1, 7):
        assert levels[f"njkt{n}"] == int(d[f"setup.NJKT{n}"][0]), n


def test_constants_are_the_oracle_setup():
    d = _load("L137")
    assert (d["setup.RVDIFTS"] == ifs_vdf.RVDIFTS).all() and (d["setup.RLAM"] == ifs_vdf.RLAM).all()
    assert (d["setup.REPQMI"] == ifs_vdf.REPQMI).all()
    assert ifs_vdf.RCPD == 3.5 * ifs_vdf.RD and abs(ifs_vdf.RD - 287.0597) < 1e-4
    # VDFTOFDC's folded constant: each pow correctly rounded from the binary32 literals
    f32 = lambda x: struct.unpack("f", struct.pack("f", x))[0]  # noqa: E731
    k1, ih, kflt, n1, n2 = f32(0.003), f32(0.00102), f32(0.00035), f32(-1.9), f32(-2.8)
    getcontext().prec = 80
    crpow = lambda x, y: float((Decimal(x).ln() * Decimal(y)).exp())  # noqa: E731
    assert ifs_vdf.TOFD_FACT1 == crpow(k1, n1 - n2) / (ih * crpow(kflt, n1))


def test_the_kernel_carries_the_openifs_notice():
    head = ifs_vdf.KERNEL.read_text().splitlines()[:4]
    assert any("Apache" in line for line in head) and any("ECMWF" in line for line in head)


@requires_gpu
def test_bad_shapes_are_refused():
    d = _load("L91")
    inputs = _inputs(d)
    with pytest.raises(ValueError, match="njkt6"):
        ifs_vdf.vdf_core(inputs, njkt6=0, tstep=450.0)
    bad = dict(inputs, aphm1=inputs["aphm1"][:-1])
    with pytest.raises(ValueError, match="aphm1"):
        ifs_vdf.vdf_core(bad, njkt6=72, tstep=450.0)


@requires_gpu
@pytest.mark.parametrize("grid", GRIDS)
def test_word_for_word_against_openifs(grid):
    import cupy as cp
    d = _load(grid)
    out = ifs_vdf.vdf_core(_inputs(d), njkt6=int(d["setup.NJKT6"][0]), tstep=float(d["in.PTSPHY"][0]))
    bad = {}
    for name, (key, unset_lowest) in EXPECTED.items():
        ref = d[key]
        got = cp.asnumpy(out[name])
        assert got.shape == ref.shape, (name, got.shape, ref.shape)
        if unset_lowest:
            got, ref = got[:-1], ref[:-1]
        n = int((got.astype(ref.dtype).view(np.uint8).reshape(-1, ref.itemsize)
                 != ref.view(np.uint8).reshape(-1, ref.itemsize)).any(axis=1).sum())
        if n:
            bad[name] = n
    assert not bad, bad
