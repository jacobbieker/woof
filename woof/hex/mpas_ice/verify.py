"""``woof hex ice verify``: grade every ported MALI piece against its oracle.

Each piece runs on the active backend (CUDA, or Metal through the facade) over
the committed oracle fixtures, at RKIND 4 and RKIND 8, and every output word
must be bit-identical.
The core's registry status is ``ported_subset``: the forward mode with the
'sia' and 'none' velocity solvers (docs/mpas-coupled-roadmap.md lists what
remains).
"""
from __future__ import annotations


def verify() -> dict:
    from woof import backend
    from woof.hex.coupled import oracle, registry
    from woof.verify import mali_advection_oracle as advection_oracle
    from woof.verify import mali_fct_oracle as fct_oracle
    from woof.verify import mali_forward_oracle as forward_oracle
    from woof.verify import mali_geometry_oracle as geometry_oracle
    from woof.verify import mali_melt_oracle as melt_oracle
    from woof.verify import mali_sia_oracle as sia_oracle
    from woof.verify import mali_thermal_oracle as thermal_oracle
    from woof.verify import mali_thermal_solver_oracle as thermal_solver_oracle
    from woof.verify import mali_time_integration_fe_oracle as fe_oracle

    from . import (advection_v842, fct_e3sm, forward_v842, geometry_v842, iceshelf_melt_e3sm, rkind, sia_v842,
                   thermal_init_v842, thermal_solver_v842, time_integration_fe_v842)

    pieces = []
    for name, module, oracle_module in (("sia_velocity_solver", sia_v842, sia_oracle),
                                        ("geometry_diagnostics", geometry_v842, geometry_oracle),
                                        ("thermal_init_and_conversions", thermal_init_v842, thermal_oracle),
                                        ("thickness_tracer_advection", advection_v842, advection_oracle),
                                        ("thermal_solver_and_basal_melt", thermal_solver_v842,
                                         thermal_solver_oracle),
                                        ("forward_euler_step", time_integration_fe_v842, fe_oracle),
                                        ("forward_mode", forward_v842, forward_oracle),
                                        ("flux_corrected_transport_e3sm", fct_e3sm, fct_oracle),
                                        ("ice_shelf_melt_e3sm", iceshelf_melt_e3sm, melt_oracle)):
        if not (oracle_module.FIXTURE_DIR / "oracle-r4.npz").is_file():
            raise FileNotFoundError(
                f"the MALI oracle fixture is not here ({oracle_module.FIXTURE_DIR}); it ships with the source "
                "tree (tests/data/oracles), not the wheel: run verify from a checkout")
        report = {precision: oracle_module.measure(precision=precision) for precision in ("r4", "r8")}
        mismatched = sum(n for by_case in report.values() for fields in by_case.values() for n in fields.values())
        pieces.append({
            "name": name,
            "source": list(module.SOURCE_FILES),
            "fixture": str(oracle_module.FIXTURE_DIR.relative_to(oracle_module.FIXTURE_DIR.parents[3])),
            "cases": {precision: sorted(by_case) for precision, by_case in report.items()},
            "mismatched_words": report,
            "passed": mismatched == 0,
        })
    return {
        "model": "ice",
        "status": registry.component("landice").status,
        "backend": backend.active(),
        "oracle": {"repo": oracle.ORACLE_REPO, "tag": oracle.ORACLE_TAG, "pin": oracle.ORACLE_PIN},
        "pieces": pieces,
        "refused": {"config_velocity_solver": list(sia_v842.EXTERNAL_DYCORES),
                    "config_basal_mass_bal_float at RKIND 8":
                        [] if rkind.trig64() else sorted(thermal_solver_v842.R8_REFUSED_FLOAT_MELT)},
        "remaining": "docs/mpas-coupled-roadmap.md",
        "passed": all(p["passed"] for p in pieces),
    }
