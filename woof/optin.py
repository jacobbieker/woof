"""Explicit opt-ins for code under licences the default build cannot carry.

Some ports are allowed in this repository only as opt-ins, the way the glibc
2.39 libm transcription is (#145): their source lives under ``optional/<name>``
at the repository root, outside every Python package, with its licence text
beside it.  No wheel and no default build contains it.  This module is the
only door to it, and it opens only when the opt-in's environment variable is
set and the source tree is present:

==============  ==========================  ==================================
opt-in          environment variable        licence
==============  ==========================  ==================================
``wrf_hydro``   ``WOOF_ENABLE_WRF_HYDRO=1`` UCAR WRF-Hydro licence (no sale
                                            or transfer for a fee)
``nemo``        ``WOOF_ENABLE_NEMO=1``      CeCILL v2.0 (copyleft; a build
                                            that loads it may be redistributed
                                            only under CeCILL or the GNU GPL)
``wrfchem_pnnl`` ``WOOF_ENABLE_WRFCHEM_PNNL=1`` Battelle/PNNL's WRF-Chem terms
                                            (research and educational use;
                                            commercial use by request)
``gsi_lightning`` ``WOOF_ENABLE_GSI_LIGHTNING=1`` LGPL-3.0 (NOAA-EMC GSI's
                                            ``gsdcloud`` lightning proxy)
``bump``        ``WOOF_ENABLE_BUMP=1``      CeCILL-C (file-level copyleft;
                                            SABER's BUMP NICAS and vertical
                                            balance readers)
``gotm``        ``WOOF_ENABLE_GOTM=1``      GNU GPL v2 text, no version stated
                                            (copyleft for the whole program:
                                            GOTM's turbulence closures)
==============  ==========================  ==================================

``WOOF_OPTIONAL_ROOT`` points at another ``optional/`` directory (an install
whose checkout lives elsewhere); by default it is the one beside the package.
Nothing here is derived from the opted-in code.
"""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path
from types import ModuleType

#: opt-in -> (environment variable, importable package inside optional/<name>,
#: one line naming the licence for the refusal text)
OPT_INS = {
    "wrf_hydro": ("WOOF_ENABLE_WRF_HYDRO", "woof_wrf_hydro",
                  "UCAR's WRF-Hydro licence, which forbids selling or "
                  "transferring for a fee any work that contains it"),
    "nemo": ("WOOF_ENABLE_NEMO", "woof_nemo",
             "the CeCILL v2.0 copyleft licence, under which a build that loads "
             "it may be redistributed only as CeCILL or GNU GPL as a whole"),
    "wrfchem_pnnl": ("WOOF_ENABLE_WRFCHEM_PNNL", "woof_wrfchem_pnnl",
                     "Battelle/PNNL's WRF-Chem terms of use (research and "
                     "educational purposes; commercial use only by request to "
                     "the authors), which are not a licence grant"),
    "gsi_lightning": ("WOOF_ENABLE_GSI_LIGHTNING", "woof_gsi_lightning",
                      "the GNU LGPL v3.0 (NOAA-EMC GSI's gsdcloud), which the "
                      "default build and the wheels do not carry"),
    "bump": ("WOOF_ENABLE_BUMP", "woof_bump",
             "the CeCILL-C licence of SABER's BUMP sources (a file-level copyleft), "
             "which the default build and the wheels do not carry"),
    "gotm": ("WOOF_ENABLE_GOTM", "woof_gotm",
             "the GNU General Public License (GOTM), under which a program that "
             "loads it may be passed on to others only as GPL software as a whole"),
}


class OptInUnavailable(NotImplementedError):
    """The opt-in is not enabled or its source is not present."""


def optional_root() -> Path:
    root = os.environ.get("WOOF_OPTIONAL_ROOT")
    if root:
        return Path(root)
    return Path(__file__).resolve().parents[1] / "optional"


def unavailable_reason(name: str) -> str | None:
    """Why ``load(name)`` would refuse, or None when it would load."""
    if name not in OPT_INS:
        return f"{name!r} is not a WOOF opt-in; known: {sorted(OPT_INS)}"
    variable, package, licence = OPT_INS[name]
    if os.environ.get(variable) != "1":
        return (f"the {name} opt-in is off: it is under {licence}, so it is "
                f"in no wheel and no default build; set {variable}=1 in a "
                "source checkout to enable it")
    if not (optional_root() / name / package / "__init__.py").is_file():
        return (f"{variable}=1 but {optional_root() / name} has no {package} "
                "package; the opt-in source ships only in a source checkout "
                "(set WOOF_OPTIONAL_ROOT to its optional/ directory)")
    return None


def load(name: str) -> ModuleType:
    """Import and return the opt-in's package, or raise OptInUnavailable."""
    reason = unavailable_reason(name)
    if reason is not None:
        raise OptInUnavailable(reason)
    _variable, package, _licence = OPT_INS[name]
    path = str(optional_root() / name)
    if path not in sys.path:
        sys.path.insert(0, path)
    return importlib.import_module(package)
