"""The resolved moisture and heating rates the column route's cumulus schemes read (rqvdynten, rthdynten).

MPAS v8.4.2 mpas_atm_time_integration.F:2767-2796: under config_monotonic the vapour rate is
``(scalars_2 - scalars_1) / dt``, where the limiter has already added the physics sources to scalars_1 (:5199-5210), so
the rate is advection alone; without config_monotonic it is zero.  The dry-theta rate subtracts the same vapour rate.

THE BREAKAGE THIS ENDS: the column route wrote zero for the vapour rate whatever config_monotonic said (it is on by
default), so Grell-Freitas, New Tiedtke, Grell-3D and Tiedtke never saw the large-scale moisture convergence.
"""
from __future__ import annotations

from typing import Any


def transport_rates(driver: Any, *, outer: Any, transported: Any, source: Any, theta_m: Any,
                    modified_theta_rate: Any, dt: float) -> tuple[Any, Any] | None:
    """``(rthdynten, rqvdynten)`` of the finished transport, or None where MPAS's vapour rate is zero.

    Call before the negative-value clamp and the specified-zone reset, as MPAS does.  Needs vapour first in the
    scalar order.  ``source`` is the coupled scalar source transport applied, or None.
    """
    if not driver.config.config_monotonic or modified_theta_rate is None:
        return None
    from .cuda_physics_v841 import prepare_mpas_post_transport_v842, prepare_mpas_transport_source_baseline_v842

    regional = driver.regional_v841
    solve = int(theta_m.shape[1] if regional is None else regional.n_cells_solve)
    dt = float(dt)
    before = outer.scalars[:1]
    if source is not None:
        before = prepare_mpas_transport_source_baseline_v842(
            before=before, source=source[:1], rho_old=outer.rho, dt=dt, n_cells_solve=solve, kernel_cache=driver.cache)
    heating, vapour = modified_theta_rate.copy(), theta_m.copy()
    # The kernel also clamps the plane it is given; the driver's own clamp stays the only one on the state.
    prepare_mpas_post_transport_v842(
        before=before, after=transported[:1].copy(), theta_m=theta_m, scalar_names=("qv",), rqvdynten=vapour,
        rthdynten=heating, convection_scheme="cu_ntiedtke", monotonic=True, dt=dt, n_cells_solve=solve,
        kernel_cache=driver.cache)
    return heating, vapour
