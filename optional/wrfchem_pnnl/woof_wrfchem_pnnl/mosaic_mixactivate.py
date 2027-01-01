# WOOF-OPTIN: wrfchem_pnnl
"""``mosaic_mixactivate`` (chem/module_mixactivate_wrappers.F, WRF v4.8.1): MOSAIC's aerosol description from the
set-up (:class:`woof_wrfchem_pnnl.mosaic.Setup`) and the bulk hygroscopicity of each section, handed to
``mixactivate`` (:func:`woof_wrfchem_pnnl.activate.launch_mixactivate`, graded by oracle/activate).

What the wrapper hands mixactivate is graded word for word against oracle/mosaic_mixactivate, whose mixactivate is a
stand-in that writes its arguments (tests/test_wrfchem_pnnl_mosaic_mixactivate_parity.py).  The description is
repacked from MOSAIC's dimensions (maxd_acomp 400, maxd_asize 8, maxd_atype 1, maxd_aphase 2) into the kernel's
(20, 8, 2, 2): mixactivate reads every array through ncomp_aer, nsize_aer, ntype_aer and nphase_aer only.
"""
from __future__ import annotations

import numpy as np

from .activate import launch_mixactivate

#: launch_mixactivate's array dimensions (maxd_acomp, maxd_asize, maxd_atype, maxd_aphase)
KMAX = (20, 8, 2, 2)
#: the x86 default NaN (0xFFC00000), what 0.0/0.0 gives in the Fortran
X86_NAN = np.uint32(0xFFC00000).view(np.float32)


def mosaic_dims(setup):
    """MOSAIC's (maxd_acomp, maxd_asize, maxd_atype, maxd_aphase), from its struct's array sizes."""
    asize = setup.member("dlo_sect").size // setup.member("ncomp_aer").size
    atype = setup.member("ncomp_aer").size
    aphase = setup.member("numptr_aer").size // (asize * atype)
    acomp = setup.member("dens_aer").size // atype
    return acomp, asize, atype, aphase


def descriptor(setup):
    """The arguments mosaic_mixactivate hands mixactivate from MOSAIC's module data, in Fortran's shapes at MOSAIC's
    own dimensions: {name: array}."""
    acomp, asize, atype, aphase = mosaic_dims(setup)
    m = setup.member
    scalar = lambda name: int(m(name)[0])
    return {
        "msectional": scalar("msectional"), "ntype_aer": scalar("ntype_aer"), "nphase_aer": scalar("nphase_aer"),
        "ai_phase": scalar("ai_phase"), "cw_phase": scalar("cw_phase"),
        "ncomp_aer": m("ncomp_aer"), "nsize_aer": m("nsize_aer"),
        "numptr_aer": m("numptr_aer").reshape((asize, atype, aphase), order="F"),
        "massptr_aer": m("massptr_aer").reshape((acomp, asize, atype, aphase), order="F"),
        "waterptr_aer": m("waterptr_aer").reshape((asize, atype), order="F"),
        "dlo_sect": m("dlo_sect").reshape((asize, atype), order="F"),
        "dhi_sect": m("dhi_sect").reshape((asize, atype), order="F"),
        "sigmag_aer": m("sigmag_aer").reshape((asize, atype), order="F"),
        # the wrapper passes dcen_sect where mixactivate takes dpvolmean_aer
        "dpvolmean_aer": m("dcen_sect").reshape((asize, atype), order="F"),
        "dens_aer": m("dens_aer").reshape((acomp, atype), order="F"),
        "mw_aer": m("mw_aer").reshape((acomp, atype), order="F"),
        "hygro_aer": m("hygro_aer").reshape((acomp, atype), order="F"),
    }


def hygro(desc, chem):
    """The wrapper's bulk hygroscopicity (module_mixactivate_wrappers.F:86-100): ``chem`` [..., species] (float32,
    the species last, Fortran's chem index - 1) -> [..., maxd_asize, maxd_atype] at MOSAIC's dimensions, each sum
    accumulated in float32 in the Fortran's order."""
    chem = np.asarray(chem, np.float32)
    asize, atype = desc["dlo_sect"].shape
    out = np.zeros(chem.shape[:-1] + (asize, atype), np.float32)
    ai = desc["ai_phase"] - 1
    for n in range(desc["ntype_aer"]):
        for s in range(int(desc["nsize_aer"][n])):
            sumhygro = np.zeros(chem.shape[:-1], np.float32)
            sumvol = np.zeros(chem.shape[:-1], np.float32)
            for c in range(int(desc["ncomp_aer"][n])):
                q = chem[..., desc["massptr_aer"][c, s, n, ai] - 1]
                sumhygro = sumhygro + desc["hygro_aer"][c, n] * q / desc["dens_aer"][c, n]
                sumvol = sumvol + q / desc["dens_aer"][c, n]
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = sumhygro / sumvol
            # an empty section: WRF's 0/0, whose NaN is the x86 default (sign set) the oracle's gfortran gives
            out[..., s, n] = np.where(sumvol == 0, X86_NAN, ratio)
    return out


def kernel_descriptor(desc):
    """``desc`` repacked into launch_mixactivate's (20, 8, 2, 2) arrays."""
    acomp, asize, atype, aphase = KMAX
    nc = int(max(desc["ncomp_aer"][:desc["ntype_aer"]]))
    a_size, a_type = desc["dlo_sect"].shape
    if nc > acomp or a_size > asize or a_type > atype or desc["numptr_aer"].shape[2] > aphase:
        raise ValueError(f"MOSAIC's description ({nc}, {a_size}, {a_type}) exceeds the kernel's {KMAX}")
    out = {k: desc[k] for k in ("msectional", "ntype_aer", "nphase_aer", "ai_phase", "cw_phase")}
    def pad(a, shape, dtype):
        z = np.zeros(shape, dtype)
        z[tuple(slice(0, min(n, m)) for n, m in zip(a.shape, shape))] = a[tuple(slice(0, min(n, m))
                                                                              for n, m in zip(a.shape, shape))]
        return z
    out["ncomp_aer"] = pad(desc["ncomp_aer"], (atype,), np.int32)
    out["nsize_aer"] = pad(desc["nsize_aer"], (atype,), np.int32)
    out["numptr_aer"] = pad(desc["numptr_aer"], (asize, atype, aphase), np.int32)
    out["massptr_aer"] = pad(desc["massptr_aer"], (acomp, asize, atype, aphase), np.int32)
    out["waterptr_aer"] = pad(desc["waterptr_aer"], (asize, atype), np.int32)
    for k in ("dlo_sect", "dhi_sect", "sigmag_aer", "dpvolmean_aer"):
        out[k] = pad(desc[k], (asize, atype), np.float32)
    for k in ("dens_aer", "mw_aer"):
        out[k] = pad(desc[k], (acomp, atype), np.float32)
    return out


def mosaic_mixactivate(setup, dims, fields, *, chem, ddvel, dtstep, grid_id=1, ktau=1, idrydep_onoff=1,
                       f_qc=True, f_qi=True):
    """WRF's mosaic_mixactivate over one tile: launch_mixactivate's arguments, with MOSAIC's description and the
    wrapper's hygroscopicity (``chem`` [i, k, j, species] over the memory dims, as launch_mixactivate takes it)."""
    desc = descriptor(setup)
    (_ids, _ide, _jds, _jde, _kds, _kde, ims, _ime, jms, _jme, kms, _kme, its, ite, jts, jte, kts, kte) = dims
    tile = np.asarray(chem, np.float32)[its - ims:ite - ims + 1, kts - kms:kte - kms + 1, jts - jms:jte - jms + 1, :]
    hyg = hygro(desc, tile)
    acomp, asize, atype, aphase = KMAX
    padded = np.zeros(hyg.shape[:3] + (asize, atype), np.float32)
    padded[..., :hyg.shape[3], :hyg.shape[4]] = hyg
    return launch_mixactivate(dims, kernel_descriptor(desc), fields, chem=chem, hygro=padded, ddvel=ddvel,
                              dtstep=dtstep, grid_id=grid_id, ktau=ktau, idrydep_onoff=idrydep_onoff, f_qc=f_qc,
                              f_qi=f_qi)
