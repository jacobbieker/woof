"""SFIRE fire-nest sizing check, run before the first fire step.

A burnt fire-mesh node inside the ``fire_boundary_guard`` band at the edge
of the fire domain raises :class:`woof.core.sfire_core.FireBoundaryReached`
and ends the run.  A nest too small for its fire therefore dies mid-run,
after the compute it already spent.  This module bounds, before the run,
how far the fire can spread by the end of the forecast and compares that
with the guard band (docs/dev/WILDFIRE-SPEED.md, "Size the nest before the
run").

The bound is conservative by construction:

* **Rate of spread.**  WRF v4.7.1's ``fire_ros`` head-fire rate on the
  model's own per-node fuel coefficients (``r_0``, ``phiwc``, ``bbb``,
  ``betafl``, ``ischap``, which ``set_fire_params`` computed from the fuel
  map and its starting moisture), evaluated in float64 with the wind
  along the fire-line normal at the wind bound and the steepest slope of
  the fire domain upslope, then capped at WRF's 6 m/s (times
  ``fire_slope_factor`` when that exceeds 1).  The maximum over every
  burnable node of the domain is used, whatever fuel the fire meets.
* **Wind.**  ``fire_nest_check_wind`` (m/s) when positive; otherwise the
  fastest lowest-model-level wind of the starting atmosphere on the
  domain, ``hypot(max|u|, max|v|)``.  The starting wind is an estimate,
  not a bound on the forecast: a forecast whose wind strengthens (or a
  strongly coupled fire's own inflow) should state its maximum 10 m wind
  there.
* **Reach.**  ``ros_max * (t_end - t_ignition)`` beyond each ignition
  line's ignited footprint (its radius around the segment), or beyond the
  observed perimeter (``LFN_HIST``) for ``fire_is_real_perim``.
  ``t_end`` is ``run_seconds``; ``fire_const_time`` ends spread earlier.

The distance beyond the footprint is 1-Lipschitz in metres, so the slack
``reach - distance`` on the outermost physical row gives how far the
reachable area extends past the domain, and so how many fire-mesh cells
(and atmospheric cells) each side of the nest needs.

Not bounded here, and named in the message when configured: firebrand
spotting (``fs_firebrand_gen_lim``), fuel the moisture model dries after the
start (``fmoist_run``/``fmoist_interp``), suppression burnout ignitions and
the crown fire.  The required size is a minimum: the added cells' own
terrain, fuel and wind are unknown before the run.  Nothing here touches the model: the check reads the fire
grid's static fields once, at construction, and writes nothing back, so a
run that fits is the same run, word for word.

``fire_nest_check`` selects the action: ``"warn"`` (default, the
recommendation of WILDFIRE-SPEED.md: a :class:`FireNestSizeWarning` with
the required nest size, and the run continues unchanged), ``"refuse"``
(raise :class:`FireNestTooSmall` before the first step) or ``"off"``.
"""
from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field

import numpy as np

#: Accepted ``fire_nest_check`` values.
FIRE_NEST_CHECK_MODES = ("off", "warn", "refuse")
#: WRF v4.7.1 fire_ros cap on base + wind + slope rate, m/s.
WRF_ROS_MAX = 6.0


class FireNestTooSmall(ValueError):
    """The fire can reach the fire-nest boundary guard before the forecast ends."""


class FireNestSizeWarning(UserWarning):
    """The fire can reach the fire-nest boundary guard before the forecast ends."""


def head_fire_ros(r_0, phiwc, bbb, betafl, ischap, *, wind, tan_slope, slope_factor=1.0):
    """Upper-bound head-fire rate of spread per node, m/s, float64.

    WRF v4.7.1 ``fire_ros`` (``module_fr_fire_phys.F``; the device copy is
    ``sfire_ros_device``) with the wind along the normal equal to ``wind``
    and the slope along the normal equal to ``tan_slope``: the largest
    either can be for any front direction.  The base + wind + slope sum is
    capped at 6 m/s as WRF caps it; the slope factor then scales the slope
    share, so the cap on the level set's rate is ``6 max(1, factor)``.
    Nodes whose moisture is above extinction (``r_0 < 0``) do not spread.
    """
    r_0, phiwc, bbb, betafl, ischap = (np.asarray(a, dtype=np.float64)
                                       for a in (r_0, phiwc, bbb, betafl, ischap))
    wind = max(float(wind), 0.0)
    tan_slope = max(float(tan_slope), 0.0)
    factor = max(float(slope_factor), 0.0)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        umid = min(wind, 30.0) * 196.850
        phiw = np.where(umid > 0.0, np.power(umid, bbb) * phiwc, 0.0)
        phis = np.where(tan_slope > 0.0,
                        5.275 * np.power(np.where(betafl > 0.0, betafl, 1.0), -0.3) * tan_slope**2, 0.0)
        rb = r_0 * 0.00508
        rate = rb + rb * phiw + factor * rb * phis
        chap = max(1.2974 * wind**1.41, 0.03333)
        rate = np.where(ischap > 0.0, chap, rate)
    rate = np.where(np.isfinite(rate), rate, WRF_ROS_MAX * max(1.0, factor))
    return np.clip(rate, 0.0, WRF_ROS_MAX * max(1.0, factor))


def _segment_distance(x, y, sx, sy, ex, ey, ux, uy):
    """Metric distance from each node to the segment, units ``ux``/``uy`` per coordinate unit."""
    px, py = (x - sx) * ux, (y - sy) * uy
    qx, qy = (ex - sx) * ux, (ey - sy) * uy
    length2 = qx * qx + qy * qy
    if length2 > 0.0:
        t = np.clip((px * qx + py * qy) / length2, 0.0, 1.0)
        px, py = px - t * qx, py - t * qy
    return np.hypot(px, py)


@dataclass(frozen=True)
class NestSizing:
    """What :func:`fire_nest_sizing` found; ``fits`` is the verdict."""

    fits: bool
    ros_bound_ms: float
    wind_bound_ms: float
    wind_source: str
    tan_slope: float
    spread_seconds: float
    reach_m: float
    guard_cells: int
    fine_dx_m: float
    fine_dy_m: float
    #: Fire-mesh cells each side needs added: west, east, south, north.
    extra_fine_cells: tuple[int, int, int, int] = (0, 0, 0, 0)
    fine_interior: tuple[int, int] = (0, 0)
    required_fine_interior: tuple[int, int] = (0, 0)
    sr: tuple[int, int] = (1, 1)
    notes: tuple[str, ...] = field(default_factory=tuple)

    @property
    def extra_atmosphere_cells(self) -> tuple[int, int, int, int]:
        """Atmospheric cells each side needs added: west, east, south, north."""
        rx, ry = self.sr
        w, e, s, n = self.extra_fine_cells
        return (math.ceil(w / rx), math.ceil(e / rx), math.ceil(s / ry), math.ceil(n / ry))

    @property
    def required_atmosphere_cells(self) -> tuple[int, int]:
        """Nest size (nx, ny) in atmospheric cells that holds the bound, the same placement widened."""
        w, e, s, n = self.extra_atmosphere_cells
        rx, ry = self.sr
        return (self.fine_interior[0] // rx + w + e, self.fine_interior[1] // ry + s + n)

    def describe(self) -> str:
        nx, ny = self.fine_interior[0] // self.sr[0], self.fine_interior[1] // self.sr[1]
        rnx, rny = self.required_atmosphere_cells
        w, e, s, n = self.extra_atmosphere_cells
        width_km = rnx * self.sr[0] * self.fine_dx_m / 1000.0
        height_km = rny * self.sr[1] * self.fine_dy_m / 1000.0
        sides = ", ".join(f"{count} {name}" for count, name in
                          ((w, "west"), (e, "east"), (s, "south"), (n, "north")) if count)
        text = (f"SFIRE fire nest too small (fire_nest_check): the fire can reach the "
                f"fire_boundary_guard band ({self.guard_cells} fire cells) before the forecast ends. "
                f"Head-fire rate of spread bound {self.ros_bound_ms:.3g} m/s (WRF fire_ros on this fuel map "
                f"at wind {self.wind_bound_ms:.3g} m/s from {self.wind_source}, slope {self.tan_slope:.3g}) "
                f"x {self.spread_seconds:.0f} s = {self.reach_m:.0f} m beyond the ignition. "
                f"The nest is {nx} x {ny} atmospheric cells; it needs at least {rnx} x {rny} "
                f"({width_km:.2f} x {height_km:.2f} km) at minimum, adding atmospheric cells {sides} "
                f"(sr {self.sr[0]} x {self.sr[1]}). Widen the fire nest, shorten the run, or state a "
                f"lower fire_nest_check_wind if the forecast's wind stays below it.")
        if self.notes:
            text += " Not bounded: " + "; ".join(self.notes) + "."
        return text


def fire_nest_sizing(*, r_0, phiwc, bbb, betafl, ischap, dzdxf, dzdyf,
                     coord_xf, coord_yf, domain, dx, dy, unit_x=1.0, unit_y=1.0,
                     ignitions=(), lfn_hist=None, real_perimeter=False, guard=8,
                     t_end, wind, wind_source="fire_nest_check_wind", slope_factor=1.0,
                     const_time=0.0, sr=(1, 1), spotting=False, unbounded=()) -> NestSizing:
    """Bound the fire's reach by ``t_end`` and compare it with the guard band.

    Arrays are the fire grid's host copies, shape ``(ny, nx)`` with halos;
    ``domain`` is the physical interior ``(xlo, xhi, ylo, yhi)``, inclusive,
    as :class:`woof.core.sfire.FireState` holds it.  ``ignitions`` are
    :class:`woof.core.sfire_core.IgnitionLine` values in the coordinates
    of ``coord_xf``/``coord_yf`` (``unit_x``/``unit_y`` metres per unit).
    """
    xlo, xhi, ylo, yhi = map(int, domain)
    nxi, nyi = xhi - xlo + 1, yhi - ylo + 1
    rx, ry = map(int, sr)
    region = (slice(ylo, yhi + 1), slice(xlo, xhi + 1))
    notes = (("firebrand spotting (fs_firebrand_gen_lim > 0)",) if spotting else ()) + tuple(unbounded)
    base = dict(wind_bound_ms=float(wind), wind_source=wind_source, guard_cells=int(guard),
                fine_dx_m=float(dx), fine_dy_m=float(dy), fine_interior=(nxi, nyi),
                required_fine_interior=(nxi, nyi), sr=(rx, ry), notes=notes)
    if guard < 0:
        return NestSizing(fits=True, ros_bound_ms=0.0, tan_slope=0.0, spread_seconds=0.0,
                          reach_m=0.0, **base)
    # set_fire_params gives no-fuel nodes r_0 = 0 and ischap = 0: they never spread.
    burnable = (np.asarray(r_0)[region] > 0) | (np.asarray(ischap)[region] > 0)
    gx, gy = (np.asarray(a, dtype=np.float64)[region] for a in (dzdxf, dzdyf))
    slope = np.hypot(gx, gy)
    tan_slope = float(slope[burnable].max()) if burnable.any() else 0.0
    params = [np.asarray(a)[region][burnable] for a in (r_0, phiwc, bbb, betafl, ischap)]
    rate = head_fire_ros(*params, wind=wind, tan_slope=tan_slope, slope_factor=slope_factor)
    ros = float(rate.max()) if rate.size else 0.0
    x, y = (np.asarray(a, dtype=np.float64)[region] for a in (coord_xf, coord_yf))
    # slack: how far (m) the fire can still spread past each node by t_end.
    slack = np.full((nyi, nxi), -np.inf)
    spread_seconds = 0.0
    sources = []
    if real_perimeter:
        if lfn_hist is not None and ignitions:
            sources.append((ignitions[0].start_time,
                            np.asarray(lfn_hist, dtype=np.float64)[region]))
    else:
        for line in ignitions:
            if line.start_time >= t_end:
                continue
            d = _segment_distance(x, y, line.start_x, line.start_y, line.end_x, line.end_y,
                                  float(unit_x), float(unit_y))
            sources.append((line.start_time, d - float(line.radius)))
    first = min((start for start, _ in sources), default=0.0)
    stop = float(t_end)
    if const_time > 0:
        stop = min(stop, first + float(const_time))
    for start, distance in sources:
        seconds = max(stop - float(start), 0.0)
        spread_seconds = max(spread_seconds, seconds)
        slack = np.maximum(slack, ros * seconds - distance)
    reach = ros * spread_seconds
    result = dict(base, ros_bound_ms=ros, tan_slope=tan_slope, spread_seconds=spread_seconds,
                  reach_m=reach)
    if not sources:
        return NestSizing(fits=True, **result)
    reachable = slack >= 0.0
    g = int(guard)
    band = np.zeros_like(reachable)
    band[:, :g] = band[:, nxi - g:] = band[:g, :] = band[nyi - g:, :] = True
    if not (reachable & band).any():
        return NestSizing(fits=True, **result)

    def extra(edge_slack, spacing, inner_first):
        """Cells a side needs: the reachable area's extent past the edge, plus the guard."""
        if edge_slack.max() >= 0.0:
            beyond = math.ceil(float(edge_slack.max()) / spacing)
            return beyond + g
        return max(0, g - inner_first)

    cols, rows = reachable.any(axis=0), reachable.any(axis=1)
    west = extra(slack[:, 0], dx, int(np.argmax(cols)))
    east = extra(slack[:, -1], dx, int(np.argmax(cols[::-1])))
    south = extra(slack[0, :], dy, int(np.argmax(rows)))
    north = extra(slack[-1, :], dy, int(np.argmax(rows[::-1])))
    sides = (west, east, south, north)
    result.update(required_fine_interior=(nxi + west + east, nyi + south + north))
    return NestSizing(fits=False, extra_fine_cells=sides, **result)


def _host(value):
    try:
        import cupy as cp
        return cp.asnumpy(value)
    except ImportError:  # pragma: no cover - host arrays
        return np.asarray(value)


def grid_nest_sizing(grid, *, t_end, wind, wind_source="fire_nest_check_wind", sr=(1, 1),
                     spotting=False, unbounded=()) -> NestSizing:
    """:func:`fire_nest_sizing` on a :class:`woof.core.sfire.FireState` (one host read per field)."""
    data, opt = grid.data, grid.options
    host = {name: _host(data[name]) for name in
            ("r_0", "phiwc", "bbb", "betafl", "ischap", "dzdxf", "dzdyf", "coord_xf", "coord_yf")}
    return fire_nest_sizing(**host, domain=grid.domain, dx=grid.dx, dy=grid.dy,
        unit_x=grid.unit_x, unit_y=grid.unit_y, ignitions=grid.ignitions,
        lfn_hist=_host(data["lfn_hist"]) if opt.fire_is_real_perim else None,
        real_perimeter=opt.fire_is_real_perim, guard=opt.core.boundary_guard,
        t_end=t_end, wind=wind, wind_source=wind_source, slope_factor=opt.core.slope_factor,
        const_time=opt.const_time, sr=sr, spotting=spotting, unbounded=unbounded)


def check_fire_nest(sizing: NestSizing, mode: str) -> NestSizing:
    """Act on a sizing: refuse, warn or pass, per ``fire_nest_check``."""
    if mode not in FIRE_NEST_CHECK_MODES:
        raise ValueError(f"fire_nest_check must be one of {FIRE_NEST_CHECK_MODES}, not {mode!r}")
    if sizing.fits or mode == "off":
        return sizing
    if mode == "refuse":
        raise FireNestTooSmall(sizing.describe())
    warnings.warn(sizing.describe(), FireNestSizeWarning, stacklevel=3)
    return sizing


def starting_wind_bound(state) -> float:
    """``hypot(max|u|, max|v|)`` on the lowest model level of ``state``, m/s (host read)."""
    u, v = (np.abs(np.asarray(_host(getattr(state, name)[0]), dtype=np.float64)) for name in ("u", "v"))
    return float(math.hypot(float(u.max()), float(v.max())))


__all__ = ["FIRE_NEST_CHECK_MODES", "FireNestTooSmall", "FireNestSizeWarning", "NestSizing",
           "head_fire_ros", "fire_nest_sizing", "grid_nest_sizing", "check_fire_nest",
           "starting_wind_bound"]
