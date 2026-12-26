"""The radiation driver's surface direct/diffuse split for a shortwave
scheme that computes none (WRF 4.8.1 ``module_radiation_driver.F:2882-2914``).

WRF's radiation driver zeroes SWDDIR, SWDDNI and SWDDIF at the top of every
radiation call (:1724-1726).  RRTMG (``ra_sw_physics = 4``, and its fast and
RRTMK twins), FLG, CAM and the new Goddard scheme hand their own surface
direct beam back through the call (``module_ra_rrtmg_sw``'s swdkdir/swdkdif);
for every other shortwave scheme the driver fills the three fields right
after the call with the empirical Ruiz-Arias et al. (2010) diffuse fraction
(Eq. 33), on the clearness index corrected for air mass by Perez et al.
(1990), the air mass from Rigollier et al. (2000)::

    ioh     = solcon * coszen
    kt      = swdown / max(ioh, 1e-3)
    airmass = exp(-ht/8434.5) / (coszen + 0.50572*(asin(coszen)*57.29...+6.07995)**(-1.6364))
    kt      = kt / (0.1 + 1.031*exp(-1.4/(0.9 + 9.4/max(airmass, 1e-3))))
    kd      = 0.952 - 1.041*exp(-exp(2.300 - 4.702*kt))
    swddif  = kd*swdown;  swddir = (1-kd)*swdown;  swddni = swddir/max(coszen, 1e-4)

on the columns where the radiation call's ``coszen > 1e-3``; elsewhere the
three stay zero.  SWDDIR then feeds ``swint_opt = 1``'s fit
(``update_swinterp_parameters``, :2932-2938) and SWDDNI/SWDDIF the
WRF-Solar time series and the solar-site window.

This is the one place woof evaluates the split on the WRF route's fields:
BEP+BEM (``UrbanCoupler.split_shortwave``) and the physics driver
call :func:`ruiz_arias_split`.  The driver runs it on every radiation call
of a scheme in :data:`RUIZ_ARIAS_SW_SCHEMES` and publishes SWDDIR, SWDDIF
and SWDDNI in history (:func:`split_history_default`); on an urban run it
runs only for an opt-in consumer (``swint_opt = 1``, tslist
``solar_diagnostics = 1``, ``[output] solar_sites``).  It is float32 elementwise CuPy, so the
CUDA, Metal (the CuPy facade) and host roads evaluate the same expression.
"""
from __future__ import annotations

#: The admitted ``ra_sw_physics`` values for which WRF 4.8.1's driver applies
#: the split and woof's adapter returns the radiation call's COSZEN and
#: SOLCON: Dudhia (1) and the old GSFC scheme (2).  GFDL (99) is in WRF's
#: set too, but its adapter returns the interval-mean CZMEAN, not the
#: driver's call-time cosine the split reads, so it is not admitted here.
RUIZ_ARIAS_SW_SCHEMES = (1, 2)


def split_history_default(cfg) -> bool:
    """Whether the split runs on every radiation call and its SWDDIR,
    SWDDIF and SWDDNI are published in history, as WRF 4.8.1 writes them.

    True for a shortwave scheme in :data:`RUIZ_ARIAS_SW_SCHEMES` without an
    urban canopy model.  An urban run (``sf_urban_physics > 0``) keeps the
    urban coupler's own split (``UrbanCoupler.split_shortwave``, on the
    coupler's solar geometry), so BEP+BEM's words do not move; there the
    driver's split runs only for an opt-in consumer and history carries
    none of the three, as before.
    """
    from woof.config import radiation_scheme_ids
    return (radiation_scheme_ids(cfg)[1] in RUIZ_ARIAS_SW_SCHEMES
            and int(getattr(cfg, "sf_urban_physics", 0) or 0) == 0)


def ruiz_arias_split(swdown, coszen, ht, *, solcon: float, swddir, swddif,
                     swddni=None) -> None:
    """Fill ``swddir``/``swddif`` (and ``swddni`` when given) in place.

    ``swdown``, ``coszen`` and ``ht`` are (ny, nx) float32 device arrays:
    the radiation call's surface downward shortwave, its own
    (interval-midpoint) zenith cosine and the terrain height in metres.
    ``solcon`` is the call's solar constant (radconst's eccentricity-
    corrected value).  ``swdown`` is the driver's SWDOWN at this point of
    WRF's driver; for GSFC that is ``GSW/(1-ALBEDO)``, as WRF forms it.  Night columns (``coszen <= 1e-3``) are written zero,
    as the driver zeroes them before every call.
    """
    import cupy as cp

    f4 = cp.float32
    cosz = cp.asarray(coszen, dtype=f4)
    day = cosz > f4(1.0e-3)
    c = cp.where(day, cosz, f4(1.0))
    ioh = f4(solcon) * c
    kt = swdown / cp.maximum(ioh, f4(1.0e-3))
    airmass = cp.exp(-cp.asarray(ht, dtype=f4) / f4(8434.5)) / (
        c + f4(0.50572) * cp.power(
            cp.arcsin(c) * f4(57.295779513082323) + f4(6.07995),
            f4(-1.6364)))
    kt = kt / (f4(0.1) + f4(1.031) * cp.exp(
        f4(-1.4) / (f4(0.9) + f4(9.4) / cp.maximum(airmass, f4(1.0e-3)))))
    kd = f4(0.952) - f4(1.041) * cp.exp(-cp.exp(f4(2.300) - f4(4.702) * kt))
    swddif[...] = cp.where(day, kd * swdown, f4(0.0))
    swddir[...] = cp.where(day, (f4(1.0) - kd) * swdown, f4(0.0))
    if swddni is not None:
        swddni[...] = cp.where(day, swddir / cp.maximum(c, f4(1.0e-4)),
                               f4(0.0))


__all__ = ["RUIZ_ARIAS_SW_SCHEMES", "ruiz_arias_split", "split_history_default"]
