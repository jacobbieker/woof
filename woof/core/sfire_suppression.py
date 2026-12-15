"""Fire suppression on the SFIRE fire grid: control lines, breaching, fuel treatments, burnouts.

Opt-in through ``fire_suppression = "plan.toml"`` (``woof.sfire_config``); with no plan nothing here is built
and :class:`woof.core.sfire.FireState` runs its unchanged WRF-SFIRE path.  Nothing changes a level-set
kernel: every effect goes through the per-node fields the WRF kernels already read.

* A **control line** (hand line, dozer line, road, fuel break) is a subgrid barrier along a polyline.  Its
  fire-grid nodes take ``r_0 = 0`` and ``ischap = 0`` in the parameter overlay the level set reads, so the WRF
  rate of spread there is 0 (``ros_base``, ``ros_wind`` and ``ros_slope`` are all proportional to ``r_0`` for
  the non-chaparral formula, and the Clark chaparral branch is switched off).  The fuel itself is unchanged: a
  0.6 m hand line does not remove a 30 m cell's fuel.  Nodes within ``max(width/2, 0.75 max(dx, dy))`` of the
  line are blocked; the 0.75-cell floor keeps an oblique line a 4-connected wall for the axis-wise stencils.
* **Breaching** is per node and deterministic: after the step's flame-length pass, an unbreached line node
  breaches when the largest fireline intensity of the actively burning nodes in its 3x3 neighbourhood exceeds
  the node's threshold, and is then released for good (its breach time is kept).  Rules:
  ``wilson`` -- Wilson (1988, Can. J. For. Res. 18:682) logistic breach probability
  ``P = 1/(1+exp(-(1.36 + 0.00036 I - c w)))`` (I in kW/m, w in m, c = 0.99 without and 0.38 with trees or
  shrubs within 20 m), breach where ``P > breach_probability``, i.e. ``I > (logit(p) - 1.36 + c w)/0.00036``;
  ``intensity`` -- breach where ``I > hold_intensity_kw_m`` (Andrews & Rothermel 1982 suppression
  interpretations: 346 kW/m hand crews, 1730 kW/m engines, dozers and retardant aircraft);
  ``never``.  WRF's firebrand model is diagnostic (it never ignites the level set), so spotting across a line
  enters only through Wilson's trees variant.
* A **fuel treatment** reassigns the fuel category inside a polygon at its start time (FARSITE/FlamMap
  practice) and recomputes the WRF fuel parameters, so spread, heat release, moisture weighting and smoke follow.
* A **burnout** fires the fuel on the fire side of a line: one WRF ignition line per path segment, offset
  from the line, through the native ignition routine.
* An **aerial drop** deposits a coverage level C (US gallons per 100 ft^2, from the gallons over the drop's
  footprint, or given) at its time.  **Long-term retardant** scales the spread rate by ``1 - min(1, C/C_req)``,
  ``C_req`` the coverage the fuel model needs (USFS drop-guide Table 1); at full coverage a node is a barrier
  that breaches by intensity (default 1730 kW/m, Andrews & Rothermel's limit for retardant aircraft).  It does
  not wear off (long-term retardant stays effective after its water dries).  **Water, foam and gel** add fuel
  moisture ``dfmc = interception * 0.4074 C / fgip`` (0.4074 kg m^-2 of water per gpc, ``fgip`` the WRF fuel
  load), which enters WRF's own moisture damping (and the latent heat of burning) and dries as
  ``exp(-t/tau)`` (tau 3600 s, WRF's 1-h fuel time lag, for water).  Retardant's factor scales the uncapped
  WRF rate (before its 6 m/s cap); Clark's chaparral rate ignores ``r_0`` and moisture, so on chaparral cells
  only a full-coverage retardant barrier acts.

Lines, breaching and treatments are device array operations with no atomics and no per-step host reads;
burnouts go through WRF's ignition routine, whose atomics only count ignited nodes.  A run is deterministic on
CUDA and on the Metal facade.  Geometry follows the ignition conventions: times are model seconds on the ignition
clock, points are metres on the metric fire grid (``coordinates = "xy"``) or lon/lat (``"lonlat"``) with the
same metre-per-unit factors WRF's ignition uses.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

SCHEMA = "woof-fire-suppression-v1"
COORDINATES = ("xy", "lonlat")
BREACH_RULES = ("wilson", "intensity", "never")
#: Wilson (1988) logistic coefficients: intercept, intensity (per kW/m), width (per m) without and with trees.
WILSON_INTERCEPT, WILSON_INTENSITY, WILSON_WIDTH, WILSON_WIDTH_TREES = 1.36, 0.00036, 0.99, 0.38
#: Andrews & Rothermel (1982) fireline-intensity limits, kW/m (100, 500, 1000 BTU/ft/s).
HAND_CREW_LIMIT_KW_M, EQUIPMENT_LIMIT_KW_M, HEAD_LIMIT_KW_M = 346.0, 1730.0, 3460.0
#: Per-kind defaults: physical width (m) and breach rule.  A fuel break has no default width.
LINE_KINDS = {
    "handline": dict(width_m=0.6, breach="intensity", hold_intensity_kw_m=HAND_CREW_LIMIT_KW_M),
    "dozer": dict(width_m=4.0, breach="intensity", hold_intensity_kw_m=EQUIPMENT_LIMIT_KW_M),
    "road": dict(width_m=6.0, breach="wilson"),
    "fuelbreak": dict(width_m=None, breach="wilson"),
}
#: Blocked half-width floor in fire cells (see the module docstring).
MIN_HALF_WIDTH_CELLS = 0.75
DATA_FIELDS = ("supp_barrier", "supp_ithr", "supp_breach_t")
DROP_FIELDS = ("supp_ret_cov", "supp_ros_factor", "supp_dfmc", "supp_tau", "supp_fmc_ref")
AGENTS = ("retardant", "water", "foam", "gel")
#: Per-agent defaults: interception (fraction of the water reaching the fuel), drying e-folding time (s).
#: Water dries with WRF's 1-h fuel time lag; foam and gel holding water longer are assumptions, configurable.
AGENT_DEFAULTS = {"water": dict(interception=1.0, lifetime_s=3600.0),
                  "foam": dict(interception=1.0, lifetime_s=5400.0),
                  "gel": dict(interception=1.0, lifetime_s=14400.0),
                  "retardant": dict(interception=1.0, lifetime_s=math.inf)}
#: m^2 in 100 ft^2, and kg of water per m^2 at a coverage of 1 US gallon per 100 ft^2.
M2_PER_100FT2 = 9.290304
KG_M2_PER_GPC = 3.785411784 / M2_PER_100FT2
#: Retardant coverage level (gpc) each Anderson (1982) fuel model needs, USFS drop-guide Table 1 (confirmed
#: rows: FM2 3, FM5 3, FM11 3, FM4 > 6; the others as commonly published).  Scott & Burgan numbers take the
#: level of the Anderson model they descend from (GR, GS, SH, TU, TL, SB families).  Override per drop with
#: ``required_gpc``.
COVERAGE_ANDERSON = {1: 1.0, 2: 3.0, 3: 3.0, 4: 6.0, 5: 3.0, 6: 4.0, 7: 4.0, 8: 2.0, 9: 3.0, 10: 4.0,
                     11: 3.0, 12: 6.0, 13: 8.0}
COVERAGE_SCOTT_BURGAN = {**{n: 1.0 for n in (101, 102)}, **{n: 2.0 for n in range(103, 110)},
                         **{n: 3.0 for n in range(121, 125)}, **{n: 4.0 for n in range(141, 150)},
                         **{n: 4.0 for n in range(161, 166)}, **{n: 2.0 for n in range(181, 190)},
                         **{n: 6.0 for n in range(201, 205)}}
#: Water-type moisture increments are capped (fraction of dry fuel mass); far above any extinction moisture.
MAX_DFMC = 2.0
#: Moisture overlay refresh cadence (s): WRF's fuel parameters are recomputed at most this often.
MOISTURE_REFRESH_S = 60.0

# ------------------------------------------------------------------------------------ line-building resources
CHAIN_M = 20.1168
#: Host check cadence (s) for resources: progress, pause and overrun are decided this often.
RESOURCE_CHECK_S = 60.0
#: Per type: line kind (for breaching), default width, breach intensity, and the flame length above which the
#: resource cannot work at its build head (Andrews & Rothermel 1982: 1.2 m hand crews, 2.4 m equipment).
RESOURCE_TYPES = {
    "crew_type1": dict(kind="handline", width_m=0.6, hold_intensity_kw_m=HAND_CREW_LIMIT_KW_M, pause_flame_m=1.2),
    "crew_type2": dict(kind="handline", width_m=0.6, hold_intensity_kw_m=HAND_CREW_LIMIT_KW_M, pause_flame_m=1.2),
    "engine": dict(kind="handline", width_m=0.6, hold_intensity_kw_m=EQUIPMENT_LIMIT_KW_M, pause_flame_m=2.4),
    "dozer_type1": dict(kind="dozer", width_m=4.0, hold_intensity_kw_m=EQUIPMENT_LIMIT_KW_M, pause_flame_m=2.4),
    "dozer_type2": dict(kind="dozer", width_m=4.0, hold_intensity_kw_m=EQUIPMENT_LIMIT_KW_M, pause_flame_m=2.4),
    "dozer_type3": dict(kind="dozer", width_m=3.0, hold_intensity_kw_m=EQUIPMENT_LIMIT_KW_M, pause_flame_m=2.4),
}
#: Sustained line production of a 20-person crew, chains per hour, by Anderson model: NWCG fireline production
#: rate tables (2021, from PMS 210), after Broyles (2011) SDTDC Tech Tip 1151-1805P for FM1-6 and 8-10; the
#: pre-1980 rates for FM7 and 11-13 have no direct/indirect split.
_CREW_GROUPS = {(1, 2, 3): "grass", (4,): "chaparral", (5, 6): "brush", (8, 9, 10): "timber"}
_CREW_2011 = {  # (type, method): grass, chaparral, brush, timber
    ("crew_type1", "direct"): (17.0, 6.6, 16.5, 10.5), ("crew_type1", "indirect"): (9.5, 5.0, 4.9, 6.9),
    ("crew_type2", "direct"): (10.0, 7.0, 7.0, 7.0), ("crew_type2", "indirect"): (4.2, 4.2, 4.2, 4.2)}
_CREW_PRE1980 = {"crew_type1": {7: 4.0, 11: 15.0, 12: 7.0, 13: 5.0},
                 "crew_type2": {7: 2.0, 11: 9.0, 12: 4.0, 13: 3.0}}
#: Initial-action engine crews, chains per crew-hour by crew size 1..5+ (first listed condition per model).
ENGINE_CH_H = {1: (6, 12, 24, 35, 40), 2: (3, 7, 15, 21, 25), 3: (2, 5, 10, 14, 16), 4: (2, 3, 8, 15, 20),
               5: (3, 6, 12, 16, 20), 6: (3, 6, 12, 16, 20), 7: (2, 5, 12, 16, 20), 8: (3, 8, 15, 20, 24),
               9: (3, 7, 12, 18, 22), 10: (3, 8, 12, 16, 20), 11: (3, 8, 12, 16, 20), 12: (3, 5, 10, 16, 20),
               13: (2, 4, 8, 15, 20)}
#: Single-pass dozer rates, chains per hour: (low, high) per slope class 0-25, 26-40, 41-55, 56-74 %, uphill and
#: downhill, by fuel group; the model uses the middle of each range.  Above 74 % a dozer builds no line.
_DOZER_GROUPS = {1: 0, 2: 0, 3: 1, 5: 1, 8: 1, 4: 2, 6: 3, 7: 3, 9: 3, 11: 4, 12: 4, 10: 5, 13: 5}
_DOZER = {
    "dozer_type3": {"up": [(55, 90, 30, 55, 8, 30, 0, 8), (45, 70, 25, 45, 2, 25, 0, 2), (20, 35, 10, 20, 0, 10, 0, 0),
                           (35, 55, 15, 35, 0, 15, 0, 0), (15, 25, 7, 15, 0, 7, 0, 0), (8, 15, 3, 8, 0, 3, 0, 0)],
                    "down": [(90, 110, 90, 110, 20, 90, 0, 20), (70, 80, 65, 80, 0, 65, 0, 0),
                             (35, 40, 25, 40, 0, 25, 0, 0), (55, 60, 40, 60, 0, 40, 0, 0),
                             (25, 30, 10, 30, 0, 10, 0, 0), (10, 15, 5, 10, 0, 5, 0, 0)]},
    "dozer_type2": {"up": [(85, 125, 60, 85, 30, 60, 0, 30), (70, 105, 45, 70, 15, 45, 0, 15),
                           (35, 60, 20, 35, 2, 20, 0, 2), (50, 85, 30, 50, 7, 30, 0, 7), (25, 40, 15, 25, 1, 15, 0, 1),
                           (10, 20, 7, 10, 0, 7, 0, 0)],
                    "down": [(125, 145, 130, 145, 75, 130, 0, 75), (105, 120, 105, 120, 55, 105, 0, 55),
                             (60, 75, 65, 76, 20, 65, 0, 20), (85, 100, 85, 100, 40, 85, 0, 40),
                             (40, 55, 45, 55, 0, 45, 0, 0), (20, 25, 20, 25, 0, 20, 0, 0)]},
    "dozer_type1": {"up": [(100, 140, 70, 100, 35, 70, 0, 35), (75, 110, 50, 75, 20, 50, 0, 20),
                           (45, 70, 30, 45, 8, 30, 0, 8), (65, 95, 40, 65, 15, 40, 0, 15), (35, 55, 20, 35, 3, 20, 0, 3),
                           (20, 35, 9, 20, 0, 9, 0, 0)],
                    "down": [(140, 155, 140, 155, 85, 140, 0, 85), (110, 130, 110, 130, 55, 110, 0, 55),
                             (70, 80, 75, 85, 25, 75, 0, 25), (95, 110, 90, 110, 50, 90, 0, 50),
                             (55, 65, 55, 65, 6, 55, 0, 6), (35, 40, 30, 40, 0, 30, 0, 0)]},
}
SLOPE_CLASS_TOP_PCT = (25.0, 40.0, 55.0, 74.0)


def anderson_analogue(fuel: int) -> int:
    """The Anderson (1982) model whose production rates apply: Anderson numbers as they are; Scott & Burgan
    numbers by family (GR1-2 short grass 1, GR3-9 tall grass 3, GS 2, SH 5, TU 10, TL 8, SB1 11, SB2 12,
    SB3-4 13); anything else (no fuel, water, urban) the short-grass rate."""
    fuel = int(fuel)
    if 1 <= fuel <= 13:
        return fuel
    for lo, hi, fm in ((101, 102, 1), (103, 109, 3), (121, 124, 2), (141, 149, 5), (161, 165, 10),
                       (181, 189, 8), (201, 201, 11), (202, 202, 12), (203, 204, 13)):
        if lo <= fuel <= hi:
            return fm
    return 1


def production_rate_ch_h(rtype: str, fuel: int, *, method="direct", persons=3, slope_pct=0.0, uphill=True) -> float:
    """Line production of one unit, chains per hour, from the NWCG tables."""
    fm = anderson_analogue(fuel)
    if rtype.startswith("crew"):
        if fm in _CREW_PRE1980[rtype]:
            return _CREW_PRE1980[rtype][fm]
        group = next(i for i, fms in enumerate(_CREW_GROUPS) if fm in fms)
        return _CREW_2011[(rtype, method)][group]
    if rtype == "engine":
        return float(ENGINE_CH_H[fm][min(max(int(persons), 1), 5) - 1])
    slope = abs(float(slope_pct))
    cls = next((i for i, top in enumerate(SLOPE_CLASS_TOP_PCT) if slope <= top), None)
    if cls is None:
        return 0.0
    row = _DOZER[rtype]["up" if uphill else "down"][_DOZER_GROUPS[fm]]
    return 0.5 * (row[2 * cls] + row[2 * cls + 1])


def _point(value, where):
    if (not isinstance(value, (list, tuple)) or len(value) != 2
            or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in value)):
        raise ValueError(f"{where}: a point is two finite numbers, got {value!r}")
    return (float(value[0]), float(value[1]))


def _points(value, where, minimum):
    if not isinstance(value, (list, tuple)) or len(value) < minimum:
        raise ValueError(f"{where} needs at least {minimum} points")
    return tuple(_point(p, where) for p in value)


def _number(row, key, where, default=None, *, minimum=None, positive=False):
    value = row.get(key, default)
    if value is None:
        raise ValueError(f"{where}: {key} is required")
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{where}: {key} must be a finite number")
    if positive and not value > 0:
        raise ValueError(f"{where}: {key} must be positive")
    if minimum is not None and value < minimum:
        raise ValueError(f"{where}: {key} must be at least {minimum}")
    return float(value)


def _known(row, keys, where):
    unknown = sorted(set(row) - set(keys))
    if unknown:
        raise ValueError(f"{where}: unknown keys {unknown}")


@dataclass(frozen=True)
class ControlLine:
    """A control line (barrier) along a polyline, active from ``start_time``."""

    name: str
    kind: str
    points: tuple
    width_m: float
    start_time: float = 0.0
    breach: str = "wilson"
    breach_probability: float = 0.5
    trees_within_20m: bool = False
    hold_intensity_kw_m: float = HAND_CREW_LIMIT_KW_M
    burnout: bool = False
    burnout_side: str = "left"
    burnout_offset_m: float = 30.0
    burnout_radius_m: float = 0.0
    burnout_start_time: float | None = None
    burnout_end_time: float | None = None
    burnout_ros: float = 0.05

    def intensity_threshold(self) -> float:
        """Fireline intensity (kW/m) above which a node of this line breaches."""
        if self.breach == "never":
            return math.inf
        if self.breach == "intensity":
            return self.hold_intensity_kw_m
        p = self.breach_probability
        c = WILSON_WIDTH_TREES if self.trees_within_20m else WILSON_WIDTH
        return (math.log(p / (1.0 - p)) - WILSON_INTERCEPT + c * self.width_m) / WILSON_INTENSITY


def wilson_breach_probability(intensity_kw_m, width_m, *, trees_within_20m=False):
    """Wilson (1988) probability that a grass fire of ``intensity_kw_m`` breaches a break ``width_m`` wide."""
    c = WILSON_WIDTH_TREES if trees_within_20m else WILSON_WIDTH
    z = WILSON_INTERCEPT + WILSON_INTENSITY * np.asarray(intensity_kw_m, float) - c * np.asarray(width_m, float)
    return 1.0 / (1.0 + np.exp(-z))


@dataclass(frozen=True)
class FuelTreatment:
    """Reassign the fuel category inside ``polygon`` from ``start_time``."""

    name: str
    polygon: tuple
    fuel_cat: int
    start_time: float = 0.0


@dataclass(frozen=True)
class AerialDrop:
    """An aerial drop at ``time`` over a buffered line (``points``, ``width_m``) or a ``polygon``."""

    name: str
    agent: str
    time: float
    points: tuple = ()
    width_m: float = 0.0
    polygon: tuple = ()
    gallons: float = 0.0
    coverage_gpc: float = 0.0
    required_gpc: float = 0.0
    interception: float = 1.0
    lifetime_s: float = 3600.0
    hold_intensity_kw_m: float = EQUIPMENT_LIMIT_KW_M

    def footprint_m2(self, ux=1.0, uy=1.0) -> float:
        """Footprint area: a buffered polyline (rectangles plus round ends) or the polygon (shoelace)."""
        if self.polygon:
            pts = [(x * ux, y * uy) for x, y in self.polygon]
            return 0.5 * abs(sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(pts, pts[1:] + pts[:1])))
        length = sum(math.hypot((b[0] - a[0]) * ux, (b[1] - a[1]) * uy)
                     for a, b in zip(self.points[:-1], self.points[1:]))
        return length * self.width_m + math.pi * (0.5 * self.width_m) ** 2

    def coverage(self, ux=1.0, uy=1.0) -> float:
        """Coverage level in US gallons per 100 ft^2."""
        if self.coverage_gpc > 0:
            return self.coverage_gpc
        return self.gallons / (self.footprint_m2(ux, uy) / M2_PER_100FT2)


@dataclass(frozen=True)
class Resource:
    """A line-building resource: arrives at ``arrive`` and builds a line along ``points`` from the first point
    (its anchor), at the NWCG production rate of the fuel and slope under its build head."""

    name: str
    type: str
    points: tuple
    arrive: float = 0.0
    count: int = 1
    persons: int = 3
    method: str = "direct"
    width_m: float = 0.6
    breach: str = "intensity"
    breach_probability: float = 0.5
    trees_within_20m: bool = False
    hold_intensity_kw_m: float = HAND_CREW_LIMIT_KW_M
    pause_flame_m: float = 1.2
    rate_ch_h: float = 0.0

    def line(self) -> "ControlLine":
        return ControlLine(self.name, RESOURCE_TYPES[self.type]["kind"], self.points, self.width_m,
                           start_time=self.arrive, breach=self.breach, breach_probability=self.breach_probability,
                           trees_within_20m=self.trees_within_20m, hold_intensity_kw_m=self.hold_intensity_kw_m)

    def rate_m_s(self, fuel, slope_pct=0.0, uphill=True) -> float:
        per_unit = self.rate_ch_h or production_rate_ch_h(self.type, fuel, method=self.method, persons=self.persons,
                                                         slope_pct=slope_pct, uphill=uphill)
        return self.count * per_unit * CHAIN_M / 3600.0


@dataclass(frozen=True)
class SuppressionPlan:
    coordinates: str = "xy"
    lines: tuple = ()
    treatments: tuple = ()
    source_sha256: str = ""
    drops: tuple = ()
    resources: tuple = ()

    def identity(self) -> dict:
        """The parsed plan (not its file bytes): a reformatted plan file still restarts."""
        identity = _json_safe(json.loads(json.dumps(asdict(self), default=str)))
        identity.pop("source_sha256", None)
        return identity

    @property
    def empty(self) -> bool:
        return not (self.lines or self.treatments or self.drops or self.resources)


def _json_safe(value):
    """Non-finite floats as strings ("inf"), so the identity is strict JSON (a retardant's lifetime is inf)."""
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_safe(v) for v in value]
    return value


def _line(row, index):
    where = f"[[line]] {index + 1}"
    _known(row, ("name", "kind", "points", "width_m", "start_time", "breach", "breach_probability",
                 "trees_within_20m", "hold_intensity_kw_m", "burnout", "burnout_side", "burnout_offset_m",
                 "burnout_radius_m", "burnout_start_time", "burnout_end_time", "burnout_ros"), where)
    kind = row.get("kind", "road")
    if kind not in LINE_KINDS:
        raise ValueError(f"{where}: kind must be one of {sorted(LINE_KINDS)}")
    defaults = LINE_KINDS[kind]
    width = row.get("width_m", defaults["width_m"])
    if width is None:
        raise ValueError(f"{where}: a {kind} needs width_m")
    width = _number(dict(width_m=width), "width_m", where, positive=True)
    breach = row.get("breach", defaults["breach"])
    if breach not in BREACH_RULES:
        raise ValueError(f"{where}: breach must be one of {BREACH_RULES}")
    p = _number(row, "breach_probability", where, 0.5)
    if not 0.0 < p < 1.0:
        raise ValueError(f"{where}: breach_probability must lie strictly between 0 and 1")
    trees = row.get("trees_within_20m", False)
    burnout = row.get("burnout", False)
    if not isinstance(trees, bool) or not isinstance(burnout, bool):
        raise ValueError(f"{where}: trees_within_20m and burnout are true/false")
    side = row.get("burnout_side", "left")
    if side not in ("left", "right"):
        raise ValueError(f"{where}: burnout_side is left or right of the path direction")
    start = _number(row, "start_time", where, 0.0, minimum=0.0)
    b_start = row.get("burnout_start_time")
    b_end = row.get("burnout_end_time")
    b_start = start if b_start is None else _number(row, "burnout_start_time", where, minimum=0.0)
    b_end = b_start if b_end is None else _number(row, "burnout_end_time", where, minimum=0.0)
    if b_end < b_start:
        raise ValueError(f"{where}: burnout_end_time cannot precede burnout_start_time")
    return ControlLine(
        name=str(row.get("name", f"line{index + 1}")), kind=kind, points=_points(row.get("points"), where, 2),
        width_m=width, start_time=start, breach=breach, breach_probability=p, trees_within_20m=trees,
        hold_intensity_kw_m=_number(row, "hold_intensity_kw_m", where,
                                    defaults.get("hold_intensity_kw_m", HAND_CREW_LIMIT_KW_M), positive=True),
        burnout=burnout, burnout_side=side,
        burnout_offset_m=_number(row, "burnout_offset_m", where, 30.0, positive=True),
        burnout_radius_m=_number(row, "burnout_radius_m", where, 0.0, minimum=0.0),
        burnout_start_time=b_start, burnout_end_time=b_end,
        burnout_ros=_number(row, "burnout_ros", where, 0.05, positive=True))


def _treatment(row, index):
    where = f"[[treatment]] {index + 1}"
    _known(row, ("name", "polygon", "fuel_cat", "start_time"), where)
    cat = row.get("fuel_cat")
    if isinstance(cat, bool) or not isinstance(cat, int) or not 1 <= cat <= 204:
        raise ValueError(f"{where}: fuel_cat is a WRF fuel number 1..204 (14 = no fuel)")
    return FuelTreatment(name=str(row.get("name", f"treatment{index + 1}")),
                         polygon=_points(row.get("polygon"), where, 3), fuel_cat=cat,
                         start_time=_number(row, "start_time", where, 0.0, minimum=0.0))


def _drop(row, index):
    where = f"[[drop]] {index + 1}"
    _known(row, ("name", "agent", "time", "points", "width_m", "polygon", "gallons", "coverage_gpc",
                 "required_gpc", "interception", "lifetime_s", "hold_intensity_kw_m"), where)
    agent = row.get("agent")
    if agent not in AGENTS:
        raise ValueError(f"{where}: agent must be one of {AGENTS}")
    if ("points" in row) == ("polygon" in row):
        raise ValueError(f"{where}: give either points (a drop line, with width_m) or polygon")
    points = polygon = ()
    width = 0.0
    if "points" in row:
        points = _points(row["points"], where, 1)
        width = _number(row, "width_m", where, positive=True)
    else:
        polygon = _points(row["polygon"], where, 3)
    if ("gallons" in row) == ("coverage_gpc" in row):
        raise ValueError(f"{where}: give either gallons or coverage_gpc")
    defaults = AGENT_DEFAULTS[agent]
    lifetime = row.get("lifetime_s", defaults["lifetime_s"])
    if agent == "retardant" and "lifetime_s" in row:
        raise ValueError(f"{where}: long-term retardant does not wear off here; lifetime_s is for water, foam, gel")
    return AerialDrop(
        name=str(row.get("name", f"drop{index + 1}")), agent=agent,
        time=_number(row, "time", where, minimum=0.0), points=points, width_m=width, polygon=polygon,
        gallons=_number(row, "gallons", where, 0.0, minimum=0.0) if "gallons" in row else 0.0,
        coverage_gpc=_number(row, "coverage_gpc", where, positive=True) if "coverage_gpc" in row else 0.0,
        required_gpc=_number(row, "required_gpc", where, positive=True) if "required_gpc" in row else 0.0,
        interception=_number(row, "interception", where, defaults["interception"], positive=True),
        lifetime_s=lifetime if lifetime == math.inf else _number(dict(l=lifetime), "l", where, positive=True),
        hold_intensity_kw_m=_number(row, "hold_intensity_kw_m", where, EQUIPMENT_LIMIT_KW_M, positive=True))


def _resource(row, index):
    where = f"[[resource]] {index + 1}"
    _known(row, ("name", "type", "points", "arrive", "count", "persons", "method", "width_m", "breach",
                 "breach_probability", "trees_within_20m", "hold_intensity_kw_m", "pause_flame_m", "rate_ch_h"),
           where)
    rtype = row.get("type")
    if rtype not in RESOURCE_TYPES:
        raise ValueError(f"{where}: type must be one of {sorted(RESOURCE_TYPES)}")
    defaults = RESOURCE_TYPES[rtype]
    method = row.get("method", "direct")
    if method not in ("direct", "indirect"):
        raise ValueError(f"{where}: method is direct or indirect")
    for key in ("count", "persons"):
        if key in row and (not isinstance(row[key], int) or isinstance(row[key], bool) or row[key] < 1):
            raise ValueError(f"{where}: {key} must be a whole number of at least 1")
    breach = row.get("breach", "intensity")
    if breach not in BREACH_RULES:
        raise ValueError(f"{where}: breach must be one of {BREACH_RULES}")
    p = _number(row, "breach_probability", where, 0.5)
    if not 0.0 < p < 1.0:
        raise ValueError(f"{where}: breach_probability must lie strictly between 0 and 1")
    trees = row.get("trees_within_20m", False)
    if not isinstance(trees, bool):
        raise ValueError(f"{where}: trees_within_20m is true/false")
    return Resource(
        name=str(row.get("name", f"resource{index + 1}")), type=rtype, points=_points(row.get("points"), where, 2),
        arrive=_number(row, "arrive", where, 0.0, minimum=0.0), count=int(row.get("count", 1)),
        persons=int(row.get("persons", 3)), method=method,
        width_m=_number(row, "width_m", where, defaults["width_m"], positive=True), breach=breach,
        breach_probability=p, trees_within_20m=trees,
        hold_intensity_kw_m=_number(row, "hold_intensity_kw_m", where, defaults["hold_intensity_kw_m"], positive=True),
        pause_flame_m=_number(row, "pause_flame_m", where, defaults["pause_flame_m"], positive=True),
        rate_ch_h=_number(row, "rate_ch_h", where, positive=True) if "rate_ch_h" in row else 0.0)


def path_length_m(points, ux=1.0, uy=1.0) -> float:
    return sum(math.hypot((b[0] - a[0]) * ux, (b[1] - a[1]) * uy) for a, b in zip(points[:-1], points[1:]))


def path_at(points, s_m, ux=1.0, uy=1.0):
    """The point ``s_m`` metres along a path and the path's unit direction (metres) there."""
    run = 0.0
    last = len(points) - 2
    for n, (a, b) in enumerate(zip(points[:-1], points[1:])):
        ex, ey = (b[0] - a[0]) * ux, (b[1] - a[1]) * uy
        seg = math.hypot(ex, ey)
        if seg > 0 and (s_m <= run + seg or n == last):
            f = min(max((s_m - run) / seg, 0.0), 1.0)
            return (a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1])), (ex / seg, ey / seg)
        run += seg
    return tuple(points[-1]), (0.0, 0.0)


def sub_path(points, s0, s1, ux=1.0, uy=1.0):
    """The part of a path between ``s0`` and ``s1`` metres along it, with its interior vertices."""
    out = [path_at(points, s0, ux, uy)[0]]
    run = 0.0
    for a, b in zip(points[:-1], points[1:]):
        run += math.hypot((b[0] - a[0]) * ux, (b[1] - a[1]) * uy)
        if s0 < run < s1:
            out.append(tuple(b))
    out.append(path_at(points, s1, ux, uy)[0])
    return tuple(out)


def required_coverage(nfuel_cat):
    """Retardant coverage level (gpc) the fuel at each node needs (0 where the number has no fuel model)."""
    from woof.core.sfire_core import _cupy
    cp = _cupy()
    table = np.zeros(205, np.float32)
    for number, gpc in {**COVERAGE_ANDERSON, **COVERAGE_SCOTT_BURGAN}.items():
        table[number] = gpc
    k = cp.clip(cp.asarray(nfuel_cat).astype(cp.int32), 0, 204)
    return cp.asarray(table)[k]


def parse_plan(document: Mapping, *, source_sha256: str = "") -> SuppressionPlan:
    """Validate a suppression plan document (the parsed TOML)."""
    _known(document, ("schema", "coordinates", "line", "treatment", "drop", "resource"), "fire_suppression")
    schema = document.get("schema", SCHEMA)
    if schema != SCHEMA:
        raise ValueError(f"fire_suppression schema must be {SCHEMA!r}, got {schema!r}")
    coordinates = document.get("coordinates", "xy")
    if coordinates not in COORDINATES:
        raise ValueError(f"fire_suppression coordinates must be one of {COORDINATES}")
    for key in ("line", "treatment", "drop", "resource"):
        if not isinstance(document.get(key, []), list):
            raise ValueError(f"fire_suppression [[{key}]] must be an array of tables")
    return SuppressionPlan(
        coordinates=coordinates,
        lines=tuple(_line(row, i) for i, row in enumerate(document.get("line", []))),
        treatments=tuple(_treatment(row, i) for i, row in enumerate(document.get("treatment", []))),
        drops=tuple(_drop(row, i) for i, row in enumerate(document.get("drop", []))),
        resources=tuple(_resource(row, i) for i, row in enumerate(document.get("resource", []))),
        source_sha256=source_sha256)


def load_plan(path) -> SuppressionPlan:
    """Read and validate a suppression plan TOML file."""
    import tomllib
    raw = Path(path).read_bytes()
    return parse_plan(tomllib.loads(raw.decode("utf-8")), source_sha256=hashlib.sha256(raw).hexdigest())


def refuse_exact_mode(cfg) -> None:
    """Exact mode is WRF-SFIRE word for word; upstream has no suppression, so a plan is refused there."""
    from woof import correct_mode
    if correct_mode.resolution_of(cfg).mode == correct_mode.PHYSICS_MODE_EXACT:
        raise ValueError(
            "fire_suppression is refused in physics.mode = 'exact': exact mode runs WRF-SFIRE word for word "
            "and neither WRF 4.7.1/4.8.1 nor openwfm WRF-SFIRE has a suppression equivalent; run the plan in "
            "the default correct mode")


# ---------------------------------------------------------------------------------------------- device side

def _segment_distance(cp, x, y, a, b, ux, uy):
    """Metres from every node to segment a-b (coordinate units scaled by ux, uy), float32."""
    f = cp.float32
    px = (x - f(a[0])) * f(ux)
    py = (y - f(a[1])) * f(uy)
    sx = f((b[0] - a[0]) * ux)
    sy = f((b[1] - a[1]) * uy)
    length2 = sx * sx + sy * sy
    if length2 > 0:
        t = cp.clip((px * sx + py * sy) / length2, f(0), f(1))
        px = px - t * sx
        py = py - t * sy
    return cp.sqrt(px * px + py * py)


def polyline_distance(x, y, points, ux=1.0, uy=1.0):
    """Metres from every node of the coordinate fields ``x, y`` to a polyline."""
    from woof.core.sfire_core import _cupy
    cp = _cupy()
    if len(points) == 1:
        return _segment_distance(cp, x, y, points[0], points[0], ux, uy)
    out = None
    for a, b in zip(points[:-1], points[1:]):
        d = _segment_distance(cp, x, y, a, b, ux, uy)
        out = d if out is None else cp.minimum(out, d)
    return out


def polygon_mask(x, y, polygon):
    """Even-odd point-in-polygon test on every node (boolean device array)."""
    from woof.core.sfire_core import _cupy
    cp = _cupy()
    f = cp.float32
    inside = cp.zeros(x.shape, dtype=cp.bool_)
    n = len(polygon)
    for k in range(n):
        (xi, yi), (xj, yj) = polygon[k], polygon[(k - 1) % n]
        if yi == yj:
            continue
        crosses = (y > f(yi)) != (y > f(yj))
        xcross = f(xi) + (y - f(yi)) * f((xj - xi) / (yj - yi))
        inside = inside ^ (crosses & (x < xcross))
    return inside


def _offset_path(points, offset_m, side, ux, uy):
    """The path moved ``offset_m`` metres to one side, segment by segment (vertex normals averaged)."""
    sign = 1.0 if side == "left" else -1.0
    normals = []
    for a, b in zip(points[:-1], points[1:]):
        dx, dy = (b[0] - a[0]) * ux, (b[1] - a[1]) * uy
        length = math.hypot(dx, dy)
        normals.append((-dy / length, dx / length) if length > 0 else (0.0, 0.0))
    out = []
    for k, p in enumerate(points):
        ns = [normals[i] for i in (k - 1, k) if 0 <= i < len(normals)]
        nx, ny = sum(n[0] for n in ns), sum(n[1] for n in ns)
        norm = math.hypot(nx, ny)
        nx, ny = (nx / norm, ny / norm) if norm > 0 else (0.0, 0.0)
        out.append((p[0] + sign * offset_m * nx / ux, p[1] + sign * offset_m * ny / uy))
    return tuple(out)


def burnout_ignitions(line: ControlLine, *, ux=1.0, uy=1.0, min_radius_m=0.0):
    """WRF ignition lines firing the fire side of ``line``, timed along its length."""
    from woof.core.sfire_core import IgnitionLine
    path = _offset_path(line.points, line.burnout_offset_m, line.burnout_side, ux, uy)
    lengths = [math.hypot((b[0] - a[0]) * ux, (b[1] - a[1]) * uy) for a, b in zip(path[:-1], path[1:])]
    total = sum(lengths) or 1.0
    t0, t1 = line.burnout_start_time, line.burnout_end_time
    radius = max(line.burnout_radius_m, min_radius_m)
    out, run = [], 0.0
    for (a, b), length in zip(zip(path[:-1], path[1:]), lengths):
        ts = t0 + (t1 - t0) * run / total
        run += length
        te = t0 + (t1 - t0) * run / total
        out.append(IgnitionLine(a[0], a[1], b[0], b[1], ts, te, radius, line.burnout_ros))
    return tuple(out)


@dataclass
class SuppressionState:
    """The device side of a plan, bound to one fire grid.

    ``coord_x``/``coord_y`` are the fire-grid coordinates the plan's points are in (metres for ``xy``,
    lon/lat for ``lonlat``) and ``unit_x``/``unit_y`` their metres per unit, exactly as for ignition.
    """

    plan: SuppressionPlan
    coord_x: object
    coord_y: object
    unit_x: float
    unit_y: float
    dx: float
    dy: float
    lines_active: list = field(default_factory=list)
    treatments_applied: list = field(default_factory=list)
    drops_applied: list = field(default_factory=list)
    resources_state: list = field(default_factory=list)
    ignitions: tuple = ()
    moisture_time: float = -math.inf

    def __post_init__(self):
        self.lines_active = list(self.lines_active) or [False] * len(self.plan.lines)
        self.treatments_applied = list(self.treatments_applied) or [False] * len(self.plan.treatments)
        self.drops_applied = list(self.drops_applied) or [False] * len(self.plan.drops)
        self.resources_state = list(self.resources_state) or [
            dict(status="waiting", built_m=0.0, last=None, next_check=r.arrive, end_time=None)
            for r in self.plan.resources]
        self._profiles = {}        # resource index -> (sample spacing m, host node index per sample)
        self._coords_host = None   # host copy of the fine coordinates, read when a resource first arrives
        self._moist = None          # (base r_0 array, effective parameter dict) of the last moisture refresh
        self._restored_r_0 = None   # the restored r_0 array until the first refresh after a restart
        self._decay_time = None
        floor = MIN_HALF_WIDTH_CELLS * max(self.dx, self.dy)
        self.ignitions = tuple(ign for line in self.plan.lines if line.burnout
                               for ign in burnout_ignitions(line, ux=self.unit_x, uy=self.unit_y,
                                                            min_radius_m=floor))

    @classmethod
    def bind(cls, plan, fire_state, *, coord_x=None, coord_y=None, unit_x=None, unit_y=None):
        """Bind ``plan`` to ``fire_state`` and allocate its fields in the state's data."""
        from woof.core.sfire_core import _cupy
        cp = _cupy()
        d = fire_state.data
        x = d["coord_xf"] if coord_x is None else cp.asarray(coord_x, dtype=cp.float32)
        y = d["coord_yf"] if coord_y is None else cp.asarray(coord_y, dtype=cp.float32)
        if x.shape != d["lfn"].shape or y.shape != d["lfn"].shape:
            raise ValueError("fire_suppression coordinates must cover the fire grid including its halo")
        shape = d["lfn"].shape
        d.setdefault("supp_barrier", cp.zeros(shape, cp.float32))
        # 0 is the same as any negative threshold: breaching needs a burning neighbour (intensity > 0).
        d.setdefault("supp_ithr", cp.zeros(shape, cp.float32))
        d.setdefault("supp_breach_t", cp.full(shape, -1.0, cp.float32))
        if plan.drops:
            d.setdefault("supp_ret_cov", cp.zeros(shape, cp.float32))
            d.setdefault("supp_ros_factor", cp.ones(shape, cp.float32))
            d.setdefault("supp_dfmc", cp.zeros(shape, cp.float32))
            d.setdefault("supp_tau", cp.full(shape, 3600.0, cp.float32))
            d.setdefault("supp_fmc_ref", cp.zeros(shape, cp.float32))
        return cls(plan, x, y, float(fire_state.unit_x if unit_x is None else unit_x),
                   float(fire_state.unit_y if unit_y is None else unit_y), float(fire_state.dx),
                   float(fire_state.dy))

    # -- activation -------------------------------------------------------------------------------------
    def activate(self, fire_state, ts) -> None:
        """Add lines and apply treatments whose start time has come (host clock, no device read)."""
        from woof.core.sfire_core import _cupy
        cp = _cupy()
        d = fire_state.data
        t = float(ts)
        floor = MIN_HALF_WIDTH_CELLS * max(self.dx, self.dy)
        for k, line in enumerate(self.plan.lines):
            if self.lines_active[k] or line.start_time > t:
                continue
            half = cp.float32(max(0.5 * line.width_m, floor))
            hit = polyline_distance(self.coord_x, self.coord_y, line.points, self.unit_x, self.unit_y) <= half
            # 'never' is the largest float32, so restart fields stay finite.
            thr = cp.float32(min(line.intensity_threshold(), float(np.finfo(np.float32).max)))
            d["supp_barrier"] = cp.where(hit, cp.float32(1), d["supp_barrier"])
            d["supp_ithr"] = cp.where(hit, cp.maximum(d["supp_ithr"], thr), d["supp_ithr"])
            # A new line over a breached stretch closes it again (burnt nodes stay burnt regardless).
            d["supp_breach_t"] = cp.where(hit, cp.float32(-1), d["supp_breach_t"])
            self.lines_active[k] = True
        changed = False
        for k, treatment in enumerate(self.plan.treatments):
            if self.treatments_applied[k] or treatment.start_time > t:
                continue
            inside = polygon_mask(self.coord_x, self.coord_y, treatment.polygon)
            d["nfuel_cat"] = cp.where(inside, cp.float32(treatment.fuel_cat), d["nfuel_cat"])
            self.treatments_applied[k] = True
            changed = True
        if changed:
            from woof.core.sfire_phys import set_fire_params
            opt = fire_state.options
            d.update(set_fire_params(d["nfuel_cat"], d["fmc_g"].copy(), fire_state.table, fire_fmc_read=0,
                                     nfuel_cat0=opt.nfuel_cat0))
        for k, drop in enumerate(self.plan.drops):
            if self.drops_applied[k] or drop.time > t:
                continue
            self._apply_drop(d, drop, t)
            self.drops_applied[k] = True
            self.moisture_time = -math.inf      # refresh the moisture overlay now
        due = [k for k, st in enumerate(self.resources_state)
               if st["status"] in ("waiting", "building", "paused") and st["next_check"] <= t]
        if due:
            self._build(d, due, t)

    # -- line-building resources ------------------------------------------------------------------------
    def _profile(self, d, k):
        """Fire-grid node nearest each point every half cell along resource ``k``'s path.

        The fine coordinates are read to the host once (the first time any resource arrives); the path
        is then walked node to node on the host, each sample searching a 5 x 5 window round the last hit."""
        if k not in self._profiles:
            if self._coords_host is None:
                from woof.core.sfire_core import _cupy
                cp = _cupy()
                self._coords_host = (np.asarray(cp.asnumpy(self.coord_x), np.float64),
                                     np.asarray(cp.asnumpy(self.coord_y), np.float64))
            cx, cy = self._coords_host
            ny, nx = cx.shape
            ux, uy = float(self.unit_x), float(self.unit_y)
            res = self.plan.resources[k]
            step = 0.5 * min(self.dx, self.dy)
            n = int(math.ceil(path_length_m(res.points, self.unit_x, self.unit_y) / step)) + 1
            samples = [path_at(res.points, i * step, self.unit_x, self.unit_y)[0] for i in range(n)]
            px, py = samples[0]
            j, i = divmod(int(np.argmin(((cx - px) * ux) ** 2 + ((cy - py) * uy) ** 2)), nx)
            hits = np.empty(n, np.int64)
            for s, (px, py) in enumerate(samples):
                while True:
                    j0, j1, i0, i1 = max(j - 2, 0), min(j + 3, ny), max(i - 2, 0), min(i + 3, nx)
                    w = ((cx[j0:j1, i0:i1] - px) * ux) ** 2 + ((cy[j0:j1, i0:i1] - py) * uy) ** 2
                    jj, ii = divmod(int(np.argmin(w)), i1 - i0)
                    if (j0 + jj, i0 + ii) == (j, i):
                        break
                    j, i = j0 + jj, i0 + ii
                hits[s] = j * nx + i
            self._profiles[k] = (step, hits)
        return self._profiles[k]

    def _build(self, d, due, t):
        """Advance the resources whose check is due: one gathered device read for all of them."""
        from woof.core.sfire_core import _cupy
        cp = _cupy()
        ny, nx = d["lfn"].shape
        heads, reads = [], []
        for k in due:
            res, st = self.plan.resources[k], self.resources_state[k]
            step, nodes = self._profile(d, k)
            node = int(nodes[min(int(st["built_m"] / step), len(nodes) - 1)])
            j, i = divmod(node, nx)
            r = 2
            window = d["flame_length"][max(j - r, 0):j + r + 1, max(i - r, 0):i + r + 1]
            reads.append(cp.stack([d["lfn"][j, i], window.max(), d["nfuel_cat"][j, i], d["dzdxf"][j, i],
                                   d["dzdyf"][j, i]]).astype(cp.float32))
            heads.append((k, res, st))
        values = cp.asnumpy(cp.stack(reads))
        for (k, res, st), (lfn, flame, fuel, gx, gy) in zip(heads, values):
            if st["status"] == "waiting":
                st.update(status="building", last=res.arrive)      # work starts at arrival
            elapsed = t - st["last"]
            st["last"] = t
            st["next_check"] = t + RESOURCE_CHECK_S
            if lfn < 0:
                st.update(status="overrun", end_time=t)       # the fire burnt over the build head
                continue
            if flame > res.pause_flame_m:
                st["status"] = "paused"                       # too hot to work the head; resumes when it is not
                continue
            st["status"] = "building"
            (_, _), (ex, ey) = path_at(res.points, st["built_m"], self.unit_x, self.unit_y)
            grade = float(gx) * ex + float(gy) * ey
            total = path_length_m(res.points, self.unit_x, self.unit_y)
            start = st["built_m"]
            rate = res.rate_m_s(int(round(float(fuel))), 100.0 * abs(grade), grade >= 0)
            if rate <= 0:
                st.update(status="stalled", end_time=t)       # a dozer facing a slope over 74 % stops for good
                continue
            st["built_m"] = min(total, start + rate * elapsed)
            if st["built_m"] > start:
                self._raster_line(d, res.line(), sub_path(res.points, start, st["built_m"], self.unit_x,
                                                          self.unit_y))
            if st["built_m"] >= total:
                st.update(status="done", end_time=t)

    def _raster_line(self, d, line, points):
        from woof.core.sfire_core import _cupy
        cp = _cupy()
        floor = MIN_HALF_WIDTH_CELLS * max(self.dx, self.dy)
        half = cp.float32(max(0.5 * line.width_m, floor))
        hit = polyline_distance(self.coord_x, self.coord_y, points, self.unit_x, self.unit_y) <= half
        thr = cp.float32(min(line.intensity_threshold(), float(np.finfo(np.float32).max)))
        d["supp_barrier"] = cp.where(hit, cp.float32(1), d["supp_barrier"])
        d["supp_ithr"] = cp.where(hit, cp.maximum(d["supp_ithr"], thr), d["supp_ithr"])
        d["supp_breach_t"] = cp.where(hit, cp.float32(-1), d["supp_breach_t"])

    @property
    def barrier_active(self) -> bool:
        return (any(self.lines_active) or any(st["built_m"] > 0 for st in self.resources_state)
                or any(d.agent == "retardant" and a for d, a in zip(self.plan.drops, self.drops_applied)))

    def _apply_drop(self, d, drop, t):
        from woof.core.sfire_core import _cupy
        cp = _cupy()
        f = cp.float32
        if drop.polygon:
            inside = polygon_mask(self.coord_x, self.coord_y, drop.polygon)
        else:
            inside = polyline_distance(self.coord_x, self.coord_y, drop.points, self.unit_x,
                                       self.unit_y) <= f(0.5 * drop.width_m)
        coverage = f(drop.coverage(self.unit_x, self.unit_y))
        if drop.agent == "retardant":
            d["supp_ret_cov"] = cp.where(inside, d["supp_ret_cov"] + coverage, d["supp_ret_cov"])
            need = (cp.full(d["lfn"].shape, f(drop.required_gpc), cp.float32) if drop.required_gpc
                    else required_coverage(d["nfuel_cat"]))
            ratio = cp.where(need > 0, d["supp_ret_cov"] / cp.maximum(need, f(1e-6)), f(0))
            factor = cp.clip(f(1) - ratio, f(0), f(1))
            d["supp_ros_factor"] = cp.where(inside, cp.minimum(d["supp_ros_factor"], factor),
                                            d["supp_ros_factor"])
            full = inside & (d["supp_ros_factor"] <= 0)
            d["supp_barrier"] = cp.where(full, f(1), d["supp_barrier"])
            d["supp_ithr"] = cp.where(full, cp.maximum(d["supp_ithr"], f(drop.hold_intensity_kw_m)), d["supp_ithr"])
            d["supp_breach_t"] = cp.where(full, f(-1), d["supp_breach_t"])
            return
        water = f(drop.interception * KG_M2_PER_GPC) * coverage
        load = cp.maximum(d["fgip"], f(1e-3))
        add = cp.where(d["fgip"] > 0, water / load, f(0))
        d["supp_dfmc"] = cp.where(inside, cp.minimum(d["supp_dfmc"] + add, f(MAX_DFMC)), d["supp_dfmc"])
        tau = f(min(drop.lifetime_s, float(np.finfo(np.float32).max)))
        d["supp_tau"] = cp.where(inside, tau, d["supp_tau"])

    # -- per step ---------------------------------------------------------------------------------------
    def effective(self, d, fire_state=None, ts=None) -> Mapping:
        """The parameter overlay the fire reads.

        Wetted nodes take WRF's fuel parameters at their raised moisture (refreshed every
        ``MOISTURE_REFRESH_S``), retardant scales ``r_0`` by its factor, and blocked barrier nodes have no
        spread.  Without any of these it is ``d`` itself.
        """
        wet = any(a and drop.agent != "retardant" for drop, a in zip(self.plan.drops, self.drops_applied))
        retardant = any(a and drop.agent == "retardant" for drop, a in zip(self.plan.drops, self.drops_applied))
        if not (wet or self.barrier_active):
            return d
        from woof.core.sfire_core import _cupy
        cp = _cupy()
        fp = d
        if wet:
            # Spread parameters from the last refresh; the moisture the heat release reads is current.
            fp = {**d, **self._moisture_overlay(d, fire_state, ts), "fmc_g": self._wet_moisture(d)}
        zero = cp.float32(0)
        r_0, ischap = fp["r_0"], fp["ischap"]
        if retardant:
            # A breached full-coverage retardant node spreads again at its unretarded rate.
            factor = d["supp_ros_factor"]
            r_0 = r_0 * cp.where((d["supp_breach_t"] >= 0) & (factor <= 0), cp.float32(1), factor)
        blocked = (d["supp_barrier"] > 0) & (d["supp_breach_t"] < 0)
        return {**fp, "r_0": cp.where(blocked, zero, r_0), "ischap": cp.where(blocked, zero, ischap)}

    def _moisture_overlay(self, d, fire_state, ts):
        """WRF's fuel parameters at fmc_g + dfmc, recomputed at most every MOISTURE_REFRESH_S seconds and
        whenever the model's own parameters were refreshed (fuel-moisture model, treatment)."""
        from woof.core.sfire_phys import set_fire_params
        from woof.core.sfire_core import _cupy
        cp = _cupy()
        t = float(ts)
        # The model replaced its parameters (fuel-moisture refresh, treatment) since the last overlay:
        # compared by array identity, against the restored array on the first step after a restart.
        base = self._moist[0] if self._moist is not None else self._restored_r_0
        stale = base is not None and base is not d["r_0"]
        resumed = self._moist is None and math.isfinite(self.moisture_time)
        if resumed and not stale and t - self.moisture_time < MOISTURE_REFRESH_S:
            # A restart rebuilds the parameters of the last refresh from the moisture it used.
            moisture = d["supp_fmc_ref"]
        elif self._moist is None or stale or t - self.moisture_time >= MOISTURE_REFRESH_S:
            moisture = self._wet_moisture(d)
            d["supp_fmc_ref"] = moisture
            self.moisture_time = t
        else:
            return self._moist[1]
        params = set_fire_params(d["nfuel_cat"], cp.ascontiguousarray(moisture), fire_state.table,
                                 fire_fmc_read=0, nfuel_cat0=fire_state.options.nfuel_cat0)
        # Only the fuel parameters: winds and the level set come from the live state every step.
        params.pop("fmc_g", None)
        self._moist = (d["r_0"], params)
        self._restored_r_0 = None
        return params

    @staticmethod
    def _wet_moisture(d):
        from woof.core.sfire_core import _cupy
        cp = _cupy()
        return cp.minimum(d["fmc_g"] + d["supp_dfmc"], cp.float32(MAX_DFMC))

    def dry(self, d, dt) -> None:
        """Water, foam and gel dry as exp(-dt/tau) over the step."""
        if not any(a and drop.agent != "retardant" for drop, a in zip(self.plan.drops, self.drops_applied)):
            return
        from woof.core.sfire_core import _cupy
        cp = _cupy()
        d["supp_dfmc"] = d["supp_dfmc"] * cp.exp(-cp.float32(dt) / d["supp_tau"])

    def update_breach(self, d, time_end) -> None:
        """Release barrier nodes next to burning fire more intense than their threshold."""
        if not self.barrier_active:
            return
        from woof.core.sfire_core import _cupy
        cp = _cupy()
        intensity = d["flineint"]
        ny, nx = intensity.shape
        padded = cp.zeros((ny + 2, nx + 2), cp.float32)
        padded[1:-1, 1:-1] = intensity
        near = padded[1:-1, 1:-1]
        for oy in (0, 1, 2):
            for ox in (0, 1, 2):
                near = cp.maximum(near, padded[oy:oy + ny, ox:ox + nx])
        newly = ((d["supp_barrier"] > 0) & (d["supp_breach_t"] < 0) & (near > 0) & (near > d["supp_ithr"]))
        d["supp_breach_t"] = cp.where(newly, cp.float32(time_end), d["supp_breach_t"])

    # -- restart ----------------------------------------------------------------------------------------
    def metadata(self) -> dict:
        return dict(plan=self.plan.identity(), lines_active=list(self.lines_active),
                    treatments_applied=list(self.treatments_applied),
                    **({"drops_applied": list(self.drops_applied),
                        "moisture_time": self.moisture_time if math.isfinite(self.moisture_time) else None}
                       if self.plan.drops else {}),
                    **({"resources": [dict(st) for st in self.resources_state]} if self.plan.resources else {}))

    def validate(self, metadata: Mapping) -> None:
        """Refuse restart metadata from another plan, before anything is swapped."""
        if not isinstance(metadata, Mapping) or metadata.get("plan") != self.plan.identity():
            raise ValueError("SFIRE restart suppression plan differs from the configured fire_suppression")
        checks = [("lines_active", self.plan.lines), ("treatments_applied", self.plan.treatments)]
        if self.plan.drops:
            checks.append(("drops_applied", self.plan.drops))
        if self.plan.resources:
            checks.append(("resources", self.plan.resources))
        for key, items in checks:
            if not isinstance(metadata.get(key), list) or len(metadata[key]) != len(items):
                raise ValueError(f"SFIRE restart suppression {key} does not match the plan")

    def restore(self, metadata: Mapping, d: Mapping | None = None) -> None:
        """Restore from restart metadata; ``d`` is the restored fire data (its ``r_0`` anchors the
        check for a parameter refresh on the first step after the restart)."""
        self.validate(metadata)
        self.lines_active = [bool(v) for v in metadata["lines_active"]]
        self.treatments_applied = [bool(v) for v in metadata["treatments_applied"]]
        self.drops_applied = [bool(v) for v in metadata.get("drops_applied", [])]
        mt = metadata.get("moisture_time")
        self.moisture_time = -math.inf if mt is None else float(mt)
        self._moist = None
        self._restored_r_0 = None if d is None else d.get("r_0")
        if self.plan.resources:
            self.resources_state = [dict(st) for st in metadata["resources"]]

    def summary(self, d) -> dict:
        """Host summary (reads the device): blocked and breached node counts per active line set."""
        from woof.core.sfire_core import _cupy
        cp = _cupy()
        barrier = d["supp_barrier"] > 0
        breached = barrier & (d["supp_breach_t"] >= 0)
        return dict(line_nodes=int(cp.count_nonzero(barrier).item()),
                    breached_nodes=int(cp.count_nonzero(breached).item()),
                    lines_active=list(self.lines_active), treatments_applied=list(self.treatments_applied),
                    resources={r.name: dict(st) for r, st in zip(self.plan.resources, self.resources_state)})


__all__ = ["SCHEMA", "ControlLine", "FuelTreatment", "AerialDrop", "Resource", "production_rate_ch_h", "required_coverage", "SuppressionPlan", "SuppressionState", "parse_plan",
           "load_plan", "refuse_exact_mode", "wilson_breach_probability", "polyline_distance", "polygon_mask",
           "burnout_ignitions", "DATA_FIELDS", "LINE_KINDS"]
