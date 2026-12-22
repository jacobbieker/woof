"""Most-unstable CAPE and CIN of model columns on arrays the host can hold (numpy or another numpy-like namespace).

The arithmetic of :mod:`woof.hex.mpasdiag.convective_v842`'s ``compute_diag`` and ``getcape`` (MPAS-A v8.4.2
mpas_convective_diagnostics.F:595-1037, source=2, adiabat=1), over all columns at once and in single precision.  The
card runs the kernel; this is for a caller without one.  ``log``, ``exp`` and ``pow`` are correctly rounded where the
kernel's are within an ulp, so about 95 % of columns get the kernel's words and the rest agree to rounding.  The
exception is native's own: a parcel whose saturation step does not settle in 100 iterations keeps the CAPE summed so
far, and one ulp of input decides whether it settles (0.3 to 0.5 % of the test's columns, kernel against kernel).
"""

from __future__ import annotations

from typing import Any

import numpy as np

_F = np.float32
RVORD = _F(_F(461.6) / _F(287.0))
RD, RV, CP, G, CPV, CPL = (_F(x) for x in (287.04, 461.5, 1005.7, 9.81, 1875.0, 4190.0))
P00, EPS, REPS, RDDCP, CPDG = _F(1.0) / _F(1.0e5), RD / RV, RV / RD, RD / CP, CP / G
LV1, LV2 = _F(2501000.0) + (CPL - CPV) * _F(273.15), CPL - CPV
#: The kernel gives up on a parcel whose saturation step has not settled by here, and keeps what it has summed.
MAX_ITERATIONS = 100


def _exp(xp: Any, x: Any) -> Any:
    return xp.exp(x.astype(xp.float64)).astype(xp.float32)


def _log(xp: Any, x: Any) -> Any:
    return xp.log(x.astype(xp.float64)).astype(xp.float32)


def _pow(xp: Any, x: Any, y: Any) -> Any:
    return (x.astype(xp.float64) ** y.astype(xp.float64)).astype(xp.float32)


def _qvs(p: Any, t: Any, xp: Any) -> Any:
    es = _F(611.2) * _exp(xp, _F(17.67) * (t - _F(273.15)) / (t - _F(29.65)))
    return EPS * es / (p - es)


def _theta_e(p: Any, t: Any, td: Any, q: Any, xp: Any) -> Any:
    lifted = _F(56.0) + _F(1.0) / (_F(1.0) / (td - _F(56.0)) + _F(0.00125) * _log(xp, t / td))
    tlcl = xp.where(td - t >= _F(-0.1), t, lifted)
    return (t * _pow(xp, _F(1.0e5) / p, _F(0.2854) * (_F(1.0) - _F(0.28) * q))
            * _exp(xp, (_F(3376.0) / tlcl - _F(2.54)) * q * (_F(1.0) + _F(0.81) * q)))


def most_unstable_cape(theta_m: Any, qv: Any, exner: Any, pressure: Any, xp: Any = np) -> tuple[Any, Any]:
    """CAPE and CIN (J/kg), one value per column.

    ``theta_m`` (K), ``qv`` (kg/kg), ``exner`` and ``pressure`` (Pa): (levels, columns), lowest level first."""

    theta_m, qv, exner, pressure = (xp.asarray(a, dtype=xp.float32) for a in (theta_m, qv, exner, pressure))
    levels, columns = theta_m.shape
    temperature = theta_m / (_F(1.0) + RVORD * qv) * exner
    vapour = xp.maximum(_F(0.01) * pressure * qv / (qv + _F(0.622)), _F(1.0e-8))
    log = _log(xp, vapour / _F(6.112))
    dew = _F(243.5) * log / (_F(17.67) - log) + _F(273.15)
    # through hPa and Celsius and back, as native hands them to getcape
    p = _F(100.0) * (pressure / _F(100.0))
    t = _F(273.15) + (temperature - _F(273.15))
    td = _F(273.15) + (dew - _F(273.15))
    pi = _pow(xp, p * P00, RDDCP)
    q = _qvs(p, td, xp)
    thv = t / pi * (_F(1.0) + REPS * q) / (_F(1.0) + q)

    low = (p >= _F(5.0e4)) & (p[:1] >= _F(5.0e4))
    start = xp.argmax(xp.where(low, _theta_e(p, t, td, q, xp), _F(0.0)), axis=0)   # the lowest of equal maxima
    column = xp.arange(columns)
    zero = xp.zeros((columns,), dtype=xp.float32)
    cape, cin, narea, b2 = zero, zero, zero, zero
    p2, t2, qv2 = p[start, column], t[start, column], q[start, column]
    th2 = t2 / pi[start, column]
    done = xp.zeros((columns,), dtype=bool)
    for k in range(1, levels):
        rising = (k > start) & ~done
        if not bool(rising.any()):
            continue
        b1 = b2
        dp = p[k - 1] - p[k]
        steps = xp.where(dp >= _F(100.0), 1 + (dp / _F(100.0)).astype(xp.int32), 1)
        dp = dp / steps.astype(xp.float32)
        failed = xp.zeros((columns,), dtype=bool)
        for n in range(int(steps[rising].max())):
            on = rising & (n < steps) & ~failed
            p1, t1, th1, qt = p2, t2, th2, qv2          # pseudoadiabatic: the condensate has left the parcel
            p2 = xp.where(on, p1 - dp, p1)
            pi2 = _pow(xp, p2 * P00, RDDCP)
            rise = _log(xp, p2 / p1)
            guess, open_ = th1, on
            for _ in range(MAX_ITERATIONS):
                t_new = guess * pi2
                qv_new = xp.minimum(qt, _qvs(p2, t_new, xp))
                ql = xp.maximum(qt - qv_new, _F(0.0))
                tbar, qvbar, qlbar = _F(0.5) * (t1 + t_new), _F(0.5) * (qt + qv_new), _F(0.5) * ql
                cpm = CP + CPV * qvbar + CPL * qlbar
                th_new = th1 * _exp(xp, (LV1 - LV2 * tbar) * ql / (cpm * tbar)
                                      + ((RD + RV * qvbar) / cpm - RD / CP) * rise)
                t2, qv2, th2 = (xp.where(open_, new, old) for new, old in ((t_new, t2), (qv_new, qv2), (th_new, th2)))
                open_ = open_ & (xp.abs(th_new - guess) > _F(0.0002))
                if not bool(open_.any()):
                    break
                guess = xp.where(open_, guess + _F(0.3) * (th_new - guess), guess)
            failed = failed | open_
        done = done | failed
        rising = rising & ~failed

        thv2 = th2 * (_F(1.0) + REPS * qv2) / (_F(1.0) + qv2)
        b2 = xp.where(rising, G * (thv2 - thv[k]) / thv[k], b1)
        dz = -CPDG * _F(0.5) * (thv[k] + thv[k - 1]) * (pi[k] - pi[k - 1])
        up, down = (b2 >= 0) & (b1 < 0), (b2 < 0) & (b1 > 0)
        span = xp.where(up | down, b2 - b1, _F(1.0))
        fup, fdown = b2 / span, b1 / -span
        whole = _F(0.5) * dz * (b1 + b2)
        area = xp.where(up, _F(0.5) * b2 * dz * fup,
                        xp.where(down, _F(0.5) * b1 * dz * fdown, xp.where(b2 < 0, _F(0.0), whole)))
        # the negative area only becomes CIN once the parcel is buoyant again
        crossing = narea - _F(0.5) * b1 * dz * (_F(1.0) - fup)
        cin = xp.where(rising & up, cin + crossing, cin)
        after = xp.where(down, -_F(0.5) * b2 * dz * (_F(1.0) - fdown),
                         xp.where((b2 < 0) & ~up, narea - whole, _F(0.0)))
        narea = xp.where(rising, after, narea)
        cape = xp.where(rising, cape + xp.maximum(_F(0.0), area), cape)
        done = done | (rising & (p[k] <= _F(1.0e4)) & (b2 < 0))
    return cape, cin
