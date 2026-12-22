# WOOF-OPTIN: gotm
# Copyright by the GOTM-team under the GNU Public License - www.gnu.org
# Original author(s): Karsten Bolding, Hans Burchard, Manuel Ruiz Villarreal, Lars Umlauf
# From GOTM's src/turbulence/turbulence.F90 (init_turbulence), 2026. GNU General Public License: see ../NOTICE.md.
"""``gotmturb.nml``: GOTM's eight groups with init_turbulence's defaults.

A default-real default is binary32 widened, as gfortran stores it; a value read from the file is binary64.
"""
from __future__ import annotations

import re

import numpy as np

GROUPS = {
    "turbulence": {"turb_method": 2, "tke_method": 2, "len_scale_method": 8, "stab_method": 3},
    "bc": {"k_ubc": 1, "k_lbc": 1, "kb_ubc": 1, "kb_lbc": 1, "psi_ubc": 1, "psi_lbc": 1, "ubc_type": 1,
           "lbc_type": 1},
    "turb_param": {"cm0_fix": 0.5477, "prandtl0_fix": 0.74, "cw": 100.0, "compute_kappa": False, "kappa": 0.4,
                   "compute_c3": False, "ri_st": 0.25, "length_lim": False, "galp": 0.53, "const_num": 5.0e-4,
                   "const_nuh": 5.0e-4, "k_min": 1.0e-8, "eps_min": 1.0e-12, "kb_min": 1.0e-8, "epsb_min": 1.0e-12},
    "generic": {"compute_param": False, "gen_m": 1.5, "gen_n": -1.0, "gen_p": 3.0, "cpsi1": 1.44, "cpsi2": 1.92,
                "cpsi3minus": 0.0, "cpsi3plus": 1.0, "sig_kpsi": 1.0, "sig_psi": 1.3, "gen_d": -1.2,
                "gen_alpha": -2.0, "gen_l": 0.2},
    "keps": {"ce1": 1.44, "ce2": 1.92, "ce3minus": 0.0, "ce3plus": 1.0, "sig_k": 1.0, "sig_e": 1.3,
             "sig_peps": False},
    "my": {"e1": 1.8, "e2": 1.33, "e3": 1.8, "sq": 0.2, "sl": 0.2, "my_length": 1, "new_constr": False},
    "scnd": {"scnd_method": 0, "kb_method": 0, "epsb_method": 0, "scnd_coeff": 0, "cc1": 0.0, "ct1": 0.0, "ctt": 0.0,
             "cc2": 0.0, "cc3": 0.0, "cc4": 0.0, "cc5": 0.0, "cc6": 0.0, "ct2": 0.0, "ct3": 0.0, "ct4": 0.0,
             "ct5": 0.0},
    "iw": {"iw_model": 0, "alpha": 0.0, "klimiw": 1e-6, "rich_cr": 0.7, "numiw": 1.0e-4, "nuhiw": 5.0e-5,
           "numshear": 5.0e-3},
}


def defaults() -> dict:
    return {name: float(np.float32(value)) if isinstance(value, float) else value
            for group in GROUPS.values() for name, value in group.items()}


def read(text: str) -> dict:
    """Every scalar of a ``gotmturb.nml``; ValueError for a group that is missing, or a name or value GOTM's
    read would stop at."""
    values, found = defaults(), {}
    text = "\n".join(line.split("!")[0] for line in text.splitlines())
    for m in re.finditer(r"&(\w+)(.*?)(?:^\s*/|\s/)\s*$", text, re.S | re.M):
        found.setdefault(m.group(1).lower(), m.group(2))
    for group, known in GROUPS.items():
        if group not in found:
            raise ValueError(f"group &{group} is missing (GOTM reads all of {', '.join(GROUPS)})")
        entry = r"(\w+)\s*=\s*([^\s,=]+)[\s,]*"
        if re.sub(entry, "", found[group]).strip():
            raise ValueError(f"&{group} has text that is not name = value: {re.sub(entry, '', found[group]).strip()}")
        for name, raw in re.findall(entry, found[group]):
            name = name.lower()
            if name not in known:
                raise ValueError(f"&{group} has no {name}")
            values[name] = _value(name, raw, known[name])
    return values


def _value(name, raw, default):
    if isinstance(default, bool):
        if not re.fullmatch(r"\.?[tf]\w*\.?", raw, re.I):
            raise ValueError(f"{name} = {raw} is not a logical")
        return raw.lstrip(".")[0].lower() == "t"
    try:
        if "_" in raw:  # Python's digit separator
            raise ValueError
        return int(raw) if isinstance(default, int) else float(raw.lower().replace("d", "e"))
    except ValueError:
        raise ValueError(f"{name} = {raw} is not {'an integer' if isinstance(default, int) else 'a real'}") from None
