"""Whole E3SM ocean steps with the remap on, as WOOF's split-step cases (name,
the v8.4.2 case whose mesh and state it draws, option overrides)."""
from __future__ import annotations

from woof.verify import e3sm_ocean_split_step_oracle as oo

REMAP = {"config_vert_advection_method": "remap"}
AB2 = {**REMAP, "config_time_integrator": "split_explicit_ab2"}
CASES = (
    ("remap_split_ppm_monotonic", "split_defaults", REMAP),
    ("remap_split_pcm", "split_defaults", {**REMAP, "config_vert_remap_order": 1}),
    ("remap_ab2_plm_none", "split_defaults", {
        **AB2, "config_vert_remap_order": 2, "config_remap_limiter": "none"}),
    ("remap_ab2_pqm_weno_every_step", "split_defaults", {
        **AB2, "config_vert_remap_order": 5, "config_remap_limiter": "weno", "config_vert_remap_interval": 1}),
    ("remap_ab2_ppm_weno_gm_redi", "split_defaults", {
        **AB2, **oo.REDI_BASE, "config_remap_limiter": "weno", "config_use_GM": True,
        "config_GM_closure": "constant", "config_GM_constant_kappa": 1.5e5, "config_Redi_closure": "equalGM"}),
    ("remap_split_implicit_pqm_monotonic", "split_defaults", {
        **REMAP, **oo.SI_BASE, "config_vert_remap_order": 5}),
)

#: what the fixture keeps: the prognostic fields and the diagnostics the remap moves
KEEP = ("state/layerThickness@2", "state/layerThicknessLag@2", "state/normalVelocity@2", "state/ssh@2",
        "state/normalBarotropicVelocity@2", "state/normalBaroclinicVelocity@2", "tracers/activeTracers@2",
        "diagnostics/vertVelocityTop", "diagnostics/vertAleTransportTop", "diagnostics/vertTransportVelocityTop",
        "diagnostics/density", "diagnostics/displacedDensity", "diagnostics/pressure", "diagnostics/zMid",
        "diagnostics/layerThicknessEdgeMean", "diagnostics/layerThicknessEdgeFlux", "diagnostics/kineticEnergyCell",
        "diagnostics/relativeVorticity", "diagnostics/divergence", "diagnostics/normalTransportVelocity",
        "diagnostics/vertDiffTopOfCell", "diagnostics/vertViscTopOfEdge")


def cases() -> list[dict]:
    return [oo.make_case(*row) for row in CASES]
