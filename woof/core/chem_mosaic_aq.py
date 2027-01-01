"""MOSAIC's aqueous processes in a chem_opt = 9 (CBMZ_MOSAIC_4BIN_AQ) run: shared helpers.

The three processes (``activation.mosaic``, ``cloudchem.mosaic``, ``wetdep.mosaic``: woof/core/chem_mosaic_
activation.py, chem_mosaic_cloudchem.py, chem_mosaic_wetdep.py) run the Battelle/PNNL opt-in's code
(``woof_wrfchem_pnnl``: mosaic_mixactivate, mosaic_cloudchem_driver, wetscav_cbmz_mosaic, each graded word for word
against its WRF v4.8.1 oracle).  Here: the set-up of the aqueous unit and the column views they share.
"""
from __future__ import annotations

import numpy as np


def aq_setup(ctx):
    """The aqueous unit's MOSAIC set-up (``mosaic.Setup(runtime, kernel=CLOUDCHEM_KERNEL)``), once per run."""
    chem = ctx.state.chem
    setup = getattr(chem, "mosaic_aq_setup", None)
    if setup is None:
        from woof import optin
        from woof.core import chem_cbmz
        optin.load("wrfchem_pnnl")
        from woof_wrfchem_pnnl import mosaic
        setup = chem.mosaic_aq_setup = mosaic.Setup(
            chem_cbmz.runtime_values(mosaic.runtime_names(mosaic.CLOUDCHEM_KERNEL), ctx.cfg),
            kernel=mosaic.CLOUDCHEM_KERNEL)
    return setup


def padded(a, nk):
    """(ncol, nz) -> (ncol, nk) with zeros above (the extra memory level WRF's w-level arrays have)."""
    out = np.zeros((a.shape[0], nk), np.float32)
    out[:, :a.shape[1]] = a
    return out


def column_host(ctx, name, nz):
    """A met field's first ``nz`` levels as host (ncol, nz)."""
    import cupy as cp
    from woof.core.chem_cbmz import columns
    return cp.asnumpy(columns(ctx.met(name)[:nz]))


def store_planes(a, field):
    """Host (ncol, nz) back into a device (nz, ny, nx) field."""
    import cupy as cp
    field[...] = cp.asarray(np.ascontiguousarray(a.T)).reshape(field.shape)
