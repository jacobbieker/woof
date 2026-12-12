"""E3SM v3.2.0 MPAS-Ocean's split-explicit step: the forward-mode skeleton.

What exists (plan E0a): the oracle (``tools/e3sm_ocean_oracle``, one
``ocn_time_integrator_split`` step and ``ocn_meshCreate`` alone, compiled
verbatim), its fixture (``tests/data/oracles/e3sm_ocean_split_step``), the
registry's defaults (``data/registry-defaults.json``), the mesh
rederivation (:mod:`.mesh`, word-exact against the oracle's) and the
constants (:mod:`.constants`).  What does not (plan E0b): the step itself on
the device.  :func:`check_config` names what the E3SM lane refuses; every
configuration :func:`run_case` is given is then refused as not ported, so no
caller gets v8.4.2's step under E3SM's name.
"""
from __future__ import annotations

from woof.hex.errors import ConfigurationRefusal

#: E3SM options whose code the oracle does not compile (stand-ins that
#: refuse; tools/e3sm_ocean_oracle/stubs_unported.F90), with the value the
#: lane carries
NOT_COMPILED = {
    "config_use_cvmix": False,  # CVMix pin 52aac958: not built
    "config_use_gotm": False,
    "config_use_ecosysTracers": False,
    "config_use_DMSTracers": False,
    "config_use_MacroMoleculesTracers": False,
    "config_use_CFCTracers": False,
    "config_use_self_attraction_loading": False,
}
#: integrators the lane is built for
INTEGRATORS = ("split_explicit",)


def check_config(configs: dict) -> None:
    """Refuse, by name, an E3SM option the lane has no code for."""
    for knob, carried in NOT_COMPILED.items():
        value = configs.get(knob, carried)
        if value != carried:
            raise ConfigurationRefusal(knob=knob, value=value,
                                       reason="the E3SM v3.2.0 ocean oracle does not compile this module",
                                       declaration=f"{knob} = {carried!r}")
    integrator = str(configs.get("config_time_integrator", "split_explicit_ab2")).strip()
    if integrator not in INTEGRATORS:
        raise ConfigurationRefusal(knob="config_time_integrator", value=integrator,
                                   reason="the E3SM lane carries the split-explicit step only",
                                   declaration="config_time_integrator = 'split_explicit'")
    method = str(configs.get("config_vert_advection_method", "flux-form")).strip()
    if method != "flux-form":
        raise ConfigurationRefusal(knob="config_vert_advection_method", value=method,
                                   reason="vertical remapping (PPR) is plan item E3",
                                   declaration="config_vert_advection_method = 'flux-form'")


def run_case(case: dict, *args, **kwargs):
    """One step of a case: refused until plan E0b ports it."""
    check_config(case["config"])
    raise ConfigurationRefusal(
        knob="config_time_integrator", value=case["config"].get("config_time_integrator"),
        reason="E3SM v3.2.0's split-explicit step is not ported yet (plan E0b; the oracle and its fixture "
               "are in place)",
        declaration="the v8.4.2 step (woof.hex.mpas_ocean.split_step_v842) for an MPAS v8.4.2 run")
