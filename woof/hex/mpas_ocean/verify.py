"""``woof hex ocean verify``: grade every ported MPAS-Ocean piece against its oracle.

Each piece runs on the active backend (CUDA, or Metal through the facade) over
the committed oracle fixture, and every output word must be bit-identical.
The core's registry status stays ``stub`` until every piece is ported;
docs/mpas-coupled-roadmap.md lists what remains.
"""
from __future__ import annotations

from types import SimpleNamespace


def verify() -> dict:
    from woof import backend, correct_mode
    from woof.hex.coupled import oracle, registry
    from woof.verify import (mpas_ocean_btr_subcycle_oracle, mpas_ocean_diagnostics_oracle, mpas_ocean_forward_oracle,
                             mpas_ocean_split_step_oracle, mpas_ocean_eos_oracle, mpas_ocean_pgrad_hmix_oracle,
                             mpas_ocean_tend_oracle, mpas_ocean_tendency_oracle, mpas_ocean_tracer_advection_oracle,
                             mpas_ocean_tracer_hmix_oracle, mpas_ocean_tend_tracer_oracle, mpas_ocean_vmix_oracle,
                             mpas_ocean_tend_tracer_forcing_oracle, mpas_ocean_vmix_tanh_oracle,
                             mpas_ocean_vert_transport_oracle, mpas_ocean_frazil_oracle,
                             mpas_ocean_forward_frazil_oracle, mpas_ocean_land_ice_oracle,
                             mpas_ocean_land_ice_diagnostics_oracle, mpas_ocean_forward_land_ice_oracle,
                             mpas_ocean_gm_oracle, mpas_ocean_redi_oracle, mpas_ocean_split_step_gm_oracle,
                             mpas_ocean_forward_gm_oracle, mpas_ocean_cvmix_oracle,
                             mpas_ocean_forward_rk4_oracle, mpas_ocean_forward_rk4_gm_oracle,
                             mpas_ocean_forward_rk4_cvmix_oracle, mpas_ocean_forward_rk4_frazil_oracle,
                             mpas_ocean_forward_rk4_land_ice_oracle, mpas_ocean_forward_ztilde_oracle,
                             mpas_ocean_forward_rk4_ztilde_oracle, mpas_ocean_init_oracle,
                             mpas_ocean_forward_mesh_scaling_oracle, mpas_ocean_units_oracle)

    from . import (btr_subcycle_v842, diagnostics_v842, forward_v842, split_step_v842, eos_v842, forcing_v842, pgrad_hmix_v842, tend_tracer_v842, tend_v842,
                   tracer_advection_v842, tracer_hmix_v842, vert_transport_v842, vmix_v842, frazil_v842,
                   land_ice_v842, gm_v842, cvmix_v842, rk4_v842, freq_filtered_thickness_v842, init_v842)

    pieces = []
    for label, oracle_module, port in (("tendency_terms", mpas_ocean_tend_oracle, tend_v842),
                                       ("pressure_gradient_hmix", mpas_ocean_pgrad_hmix_oracle, pgrad_hmix_v842),
                                       ("full_tendencies", mpas_ocean_tendency_oracle, forcing_v842),
                                       ("equation_of_state", mpas_ocean_eos_oracle, eos_v842),
                                       ("diagnostic_solve", mpas_ocean_diagnostics_oracle, diagnostics_v842),
                                       ("tracer_advection", mpas_ocean_tracer_advection_oracle,
                                        tracer_advection_v842),
                                       ("tracer_hmix", mpas_ocean_tracer_hmix_oracle, tracer_hmix_v842),
                                       ("tracer_tendency", mpas_ocean_tend_tracer_oracle, tend_tracer_v842),
                                       ("tracer_packages", mpas_ocean_tend_tracer_forcing_oracle,
                                        tend_tracer_v842),
                                       ("vertical_mixing", mpas_ocean_vmix_oracle, vmix_v842),
                                       ("vertical_mixing_tanh", mpas_ocean_vmix_tanh_oracle, vmix_v842),
                                       ("cvmix_kpp", mpas_ocean_cvmix_oracle, cvmix_v842),
                                       ("vertical_transport", mpas_ocean_vert_transport_oracle,
                                        vert_transport_v842),
                                       ("barotropic_stage", mpas_ocean_btr_subcycle_oracle, btr_subcycle_v842),
                                       ("split_explicit_step", mpas_ocean_split_step_oracle, split_step_v842),
                                       ("forward_mode", mpas_ocean_forward_oracle, forward_v842),
                                       ("frazil_formation", mpas_ocean_frazil_oracle, frazil_v842),
                                       ("forward_mode_frazil", mpas_ocean_forward_frazil_oracle, frazil_v842),
                                       ("land_ice_fluxes", mpas_ocean_land_ice_oracle, land_ice_v842),
                                       ("land_ice_diagnostics", mpas_ocean_land_ice_diagnostics_oracle,
                                        land_ice_v842),
                                       ("forward_mode_land_ice", mpas_ocean_forward_land_ice_oracle, land_ice_v842),
                                       ("gm_bolus_velocity", mpas_ocean_gm_oracle, gm_v842),
                                       ("redi_isoneutral_mixing", mpas_ocean_redi_oracle, tracer_hmix_v842),
                                       ("split_explicit_step_gm", mpas_ocean_split_step_gm_oracle,
                                        split_step_v842),
                                       ("forward_mode_gm", mpas_ocean_forward_gm_oracle, forward_v842),
                                       ("forward_mode_mesh_scaling", mpas_ocean_forward_mesh_scaling_oracle,
                                        forward_v842),
                                       ("forward_mode_rk4", mpas_ocean_forward_rk4_oracle, rk4_v842),
                                       ("forward_mode_rk4_gm", mpas_ocean_forward_rk4_gm_oracle, rk4_v842),
                                       ("forward_mode_rk4_cvmix", mpas_ocean_forward_rk4_cvmix_oracle, rk4_v842),
                                       ("forward_mode_rk4_frazil", mpas_ocean_forward_rk4_frazil_oracle, rk4_v842),
                                       ("forward_mode_rk4_land_ice", mpas_ocean_forward_rk4_land_ice_oracle,
                                        rk4_v842),
                                       ("forward_mode_ztilde", mpas_ocean_forward_ztilde_oracle,
                                        freq_filtered_thickness_v842),
                                       ("forward_mode_rk4_ztilde", mpas_ocean_forward_rk4_ztilde_oracle,
                                        freq_filtered_thickness_v842),
                                       ("init_mode", mpas_ocean_init_oracle, init_v842),
                                       ("forcing_and_filter_units", mpas_ocean_units_oracle, SimpleNamespace(
                                           SOURCE_FILES=tuple(dict.fromkeys(
                                               (*forcing_v842.SOURCE_FILES, *split_step_v842.SOURCE_FILES,
                                                *land_ice_v842.SOURCE_FILES,
                                                *freq_filtered_thickness_v842.SOURCE_FILES)))))):
        fixture_dir = oracle_module.FIXTURE_DIR
        for precision in oracle_module.PRECISIONS:
            if not (fixture_dir / f"oracle-{precision}.npz").is_file():
                raise FileNotFoundError(
                    f"the MPAS-Ocean oracle fixture is not here ({fixture_dir}); it ships with the "
                    "source tree (tests/data/oracles), not the wheel: run verify from a checkout")
            # the fixtures are v8.4.2's words: grade in exact mode whatever this process's default
            saved, correct_mode.PHYSICS_MODE_DEFAULT = correct_mode.PHYSICS_MODE_DEFAULT, correct_mode.PHYSICS_MODE_EXACT
            try:
                report = oracle_module.measure(precision)
            finally:
                correct_mode.PHYSICS_MODE_DEFAULT = saved
            mismatched = sum(n for fields in report.values() for n in fields.values())
            pieces.append({
                "name": f"{label}_{precision}",
                "source": list(port.SOURCE_FILES),
                "fixture": str(fixture_dir.relative_to(fixture_dir.parents[3])),
                "cases": sorted(report),
                "mismatched_words": report,
                "passed": mismatched == 0,
            })
    return {
        "model": "ocean",
        "status": registry.component("ocean").status,
        "backend": backend.active(),
        "oracle": {"repo": oracle.ORACLE_REPO, "tag": oracle.ORACLE_TAG, "pin": oracle.ORACLE_PIN},
        "pieces": pieces,
        "remaining": "docs/mpas-coupled-roadmap.md",
        "passed": all(p["passed"] for p in pieces),
    }
