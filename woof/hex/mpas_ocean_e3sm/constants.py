"""The constants E3SM v3.2.0's ocean step reads, as words.

Two sources (both compiled with E3SM's ``MPAS_ESM_SHR_CONST``):

* the framework's ``mpas_constants`` (mpas_constants.F:16-26), whose
  literals carry no kind suffix: ``gravity = 9.80616`` is the default-real
  (binary32) literal widened to RKIND 8, 9.806159973144531, and pii,
  omega and rv likewise (a and rgas are whole numbers, exact either way).
  v8.4.2 spells them ``_RKIND``.  Which words the port takes is correction
  ``woof_e3sm_framework_constants`` (:mod:`woof.quirk_corrections`):
  'e3sm', the binary32 words, in exact mode; 'r8', the literals read at
  double precision as written, in correct mode (the default).
* ``ocn_constants_init`` with E3SM's shared constants (mpas_ocn_constants.F:
  164-181 over shr_const_mod.F90): T0_Kelvin is 273.15 (v8.4.2: 273.16),
  rho_sw is SHR_CONST_RHOSW (1026, not config_density0), and the rest as
  :data:`OCEAN` lists.  The shared constants are _R8 literals: no choice.
"""
from __future__ import annotations

import numpy as np

from woof import quirk_corrections
from woof.hex.errors import ConfigurationRefusal

KEY = "woof_e3sm_framework_constants"
VALUES = ("e3sm", "r8")

#: mpas_constants.F's literals as written (E3SM v3.2.0)
FRAMEWORK_LITERALS = {
    "pii": "3.141592653589793", "a": "6371229.0", "omega": "7.29212e-5", "gravity": "9.80616",
    "rgas": "287.0", "rv": "461.6", "prandtl": "1.0",
}


def framework_constants(configs: dict | None = None) -> dict[str, float]:
    """``mpas_constants``' words under ``woof_e3sm_framework_constants``.
    The derived parameters (rvord, cp, cv, cvpm) are folded at RKIND 8 from
    the words, as gfortran folds them (one correctly rounded operation each)."""
    which = quirk_corrections.option(configs or {}, KEY)
    if which not in VALUES:
        raise ConfigurationRefusal(knob=KEY, value=which, reason="not an option",
                                   declaration=f"{KEY} = " + " | ".join(repr(v) for v in VALUES))
    if which == "e3sm":
        out = {name: float(np.float32(text)) for name, text in FRAMEWORK_LITERALS.items()}
    else:
        out = {name: float(text) for name, text in FRAMEWORK_LITERALS.items()}
    out["rvord"] = out["rv"] / out["rgas"]
    out["cp"] = 7.0 * out["rgas"] / 2.0
    out["cv"] = out["cp"] - out["rgas"]
    out["cvpm"] = -out["cv"] / out["cp"]
    return out


_RGAS = 6.02214e26 * 1.38065e-23  # SHR_CONST_AVOGAD*SHR_CONST_BOLTZ
_RDAIR = _RGAS / 28.966

#: ocn_constants_init's values with MPAS_ESM_SHR_CONST (RKIND 8)
OCEAN = {
    "T0_Kelvin": 273.15, "pi": 3.14159265358979323846, "cp_sw": 3.996e3, "cp_air": 1.00464e3,
    "rho_air": 101325.0 / (_RDAIR * 273.15), "rho_sw": 1.026e3, "rho_fw": 1.000e3, "rho_ice": 0.917e3,
    "vonkar": 0.4, "stefan_boltzmann": 5.670374419e-8, "latent_heat_vapor_mks": 2.501e6,
    "latent_heat_fusion_mks": 3.337e5, "ocn_ref_salinity": 34.7, "sea_ice_salinity": 4.0,
    "latent_heat_fusion": 3.34e6, "sound": 1.5e2, "emissivity": 1.0, "atm_ref_pressure": 101325.0,
}
OCEAN["hflux_factor"] = 1.0 / (OCEAN["rho_sw"] * OCEAN["cp_sw"])
