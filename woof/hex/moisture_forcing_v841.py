"""The resolved moisture and heating rates the column route's cumulus schemes read (rqvdynten, rthdynten).

MPAS v8.4.2 mpas_atm_time_integration.F:2767-2796: under config_monotonic the vapour rate is
``(scalars_2 - scalars_1) / dt``, where the limiter has already added the physics sources to scalars_1 (:5199-5210), so
the rate is advection alone; without config_monotonic it is zero.  The dry-theta rate subtracts the same vapour rate.

THE BREAKAGE THIS ENDS: the column route wrote zero for the vapour rate whatever config_monotonic said (it is on by
default), so Grell-Freitas, New Tiedtke, Grell-3D, Tiedtke and Grell-Devenyi never saw the large-scale moisture convergence.
"""
from __future__ import annotations

import os
from typing import Any

import numpy as np

#: The kernels this launches in the column route's step.  No physics with an adjoint reads the two rates, so the
#: compiled reverses need no rule for them.  The MPAS suites' step launches the same kernels to clamp the scalars,
#: which does carry a derivative: exempt them per model, never in general.
RATE_KERNELS = frozenset({"mpas_transport_source_baseline_v842_f32", "mpas_transport_handoff_v842_f32"})


def boundary_columns(driver: Any) -> Any | None:
    """Columns whose rates carry the lateral-boundary relaxation and reset, or None where they are kept.

    The MPAS suites' rule and switch (LB1, mpasphys/runtime_v842.py boundary_forcing_columns): read as convergence,
    that forcing rained a ring round the region.  Exact mode (``--physics-mode exact`` or ``GPUWM_WRF_EXACT=1``) and
    ``WOOF_HEX_MPAS_LB1=0`` keep native MPAS, which reads it.
    """
    from woof import wrf_exact
    from woof.correct_mode import exact_run

    exact = wrf_exact.ENABLED or exact_run() or getattr(driver, "physics_mode_v841", None) == "exact"
    if driver.regional_v841 is None or exact or os.environ.get("WOOF_HEX_MPAS_LB1", "1") == "0":
        return None
    return driver.regional_v841.bdy_mask_cell > 0


def _handoff_f64(before: Any, after: Any, theta_m: Any, rate: Any, source: Any, rho: Any, dt: float,
                 solve: int) -> tuple[Any, Any]:
    """The two kernels' formula in binary64, for the comparison forward (their source is FP32)."""
    # The FP32 kernel's constants, widened, as the binary64 build of a kernel has them.
    rv, rd = float(np.float32(461.6)), float(np.float32(287.0))
    ratio = float(np.float32(461.6) / np.float32(287.0))
    before = before.copy()
    if source is not None:
        before[:, :solve] += (dt * source / rho)[:, :solve]
    vapour = (after - before) / dt
    fac = 1.0 / (1.0 + ratio * after)
    heating = rate.copy()
    heating[:, :solve] = (fac * (rate - theta_m * fac * rv / rd * vapour))[:, :solve]
    return heating, vapour


def transport_rates(driver: Any, *, outer: Any, transported: Any, source: Any, theta_m: Any,
                    modified_theta_rate: Any, dt: float, flag: Any) -> tuple[Any, Any] | None:
    """``(rthdynten, rqvdynten)`` of the finished transport, or None where MPAS's vapour rate is zero.

    Call before the negative-value clamp and the specified-zone reset, as MPAS does.  Needs vapour first in the
    scalar order.  ``source`` is the coupled scalar source the limited stage applied, or None.  ``flag`` is set
    where a rate is not finite.
    """
    if not driver.config.config_monotonic or modified_theta_rate is None:
        return None
    import cupy as cp

    regional = driver.regional_v841
    solve = int(theta_m.shape[1] if regional is None else regional.n_cells_solve)
    if theta_m.dtype == np.float64:
        heating, vapour = _handoff_f64(outer.scalars[0], transported[0], theta_m, modified_theta_rate,
                                       None if source is None else source[0], outer.rho, float(dt), solve)
    else:
        from .cuda_physics_v841 import prepare_mpas_post_transport_v842, prepare_mpas_transport_source_baseline_v842

        before = outer.scalars[:1]
        if source is not None:
            before = prepare_mpas_transport_source_baseline_v842(
                before=before, source=source[:1], rho_old=outer.rho, dt=float(dt), n_cells_solve=solve,
                kernel_cache=driver.cache)
        heating, vapour = modified_theta_rate.copy(), cp.empty_like(theta_m)
        # The kernel also clamps the plane it is given; the driver's own clamp stays the only one on the state.
        prepare_mpas_post_transport_v842(
            before=before, after=transported[:1].copy(), theta_m=theta_m, scalar_names=("qv",), rqvdynten=vapour,
            rthdynten=heating, convection_scheme="cu_ntiedtke", monotonic=True, dt=float(dt), n_cells_solve=solve,
            kernel_cache=driver.cache)
    finite = cp.isfinite(heating[:, :solve]).all() & cp.isfinite(vapour[:, :solve]).all()
    cp.maximum(flag, cp.logical_not(finite).astype(flag.dtype), out=flag)
    masked = boundary_columns(driver)
    if masked is not None:
        heating, vapour = (cp.where(masked, rate.dtype.type(0), rate) for rate in (heating, vapour))
    return heating, vapour
