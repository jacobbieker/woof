# WOOF-OPTIN: bump
# Copyright: a port of JCSDA SABER 1.13.0 src/saber/bump (CeCILL-C); see ../LICENSE and ../NOTICE.md.
"""SABER's BUMP readers for hex 3D-Var: an explicit opt-in.

:mod:`.nicas` applies the BUMP NICAS correlation and :mod:`.vbal` the BUMP vertical balance, read
from the local files BUMP writes.  SABER's BUMP sources are under the CeCILL-C licence, so this
package lives under ``optional/bump`` and loads only through ``woof.optin.load("bump")`` with
``WOOF_ENABLE_BUMP=1``; ``woof.hex.var.bmatrix.NicasB`` and
``woof.hex.var.ensemble.NicasLocalization`` use it.
"""
from .nicas import Com, DuplicatedNicas, Linop, NicasComponent, NicasCorrelation, NicasRefusal
from .vbal import VbalRefusal, VerticalBalance, c2_to_c0_nearest

__all__ = ["Com", "DuplicatedNicas", "Linop", "NicasComponent", "NicasCorrelation", "NicasRefusal", "VbalRefusal",
           "VerticalBalance", "c2_to_c0_nearest"]
