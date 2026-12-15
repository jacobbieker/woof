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
class SuppressionPlan:
    coordinates: str = "xy"
    lines: tuple = ()
    treatments: tuple = ()
    source_sha256: str = ""

    def identity(self) -> dict:
        """The parsed plan (not its file bytes): a reformatted plan file still restarts."""
        identity = json.loads(json.dumps(asdict(self), default=str))
        identity.pop("source_sha256", None)
        return identity

    @property
    def empty(self) -> bool:
        return not (self.lines or self.treatments)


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


def parse_plan(document: Mapping, *, source_sha256: str = "") -> SuppressionPlan:
    """Validate a suppression plan document (the parsed TOML)."""
    _known(document, ("schema", "coordinates", "line", "treatment"), "fire_suppression")
    schema = document.get("schema", SCHEMA)
    if schema != SCHEMA:
        raise ValueError(f"fire_suppression schema must be {SCHEMA!r}, got {schema!r}")
    coordinates = document.get("coordinates", "xy")
    if coordinates not in COORDINATES:
        raise ValueError(f"fire_suppression coordinates must be one of {COORDINATES}")
    for key in ("line", "treatment"):
        if not isinstance(document.get(key, []), list):
            raise ValueError(f"fire_suppression [[{key}]] must be an array of tables")
    return SuppressionPlan(
        coordinates=coordinates,
        lines=tuple(_line(row, i) for i, row in enumerate(document.get("line", []))),
        treatments=tuple(_treatment(row, i) for i, row in enumerate(document.get("treatment", []))),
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
    ignitions: tuple = ()

    def __post_init__(self):
        self.lines_active = list(self.lines_active) or [False] * len(self.plan.lines)
        self.treatments_applied = list(self.treatments_applied) or [False] * len(self.plan.treatments)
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

    # -- per step ---------------------------------------------------------------------------------------
    def effective(self, d) -> Mapping:
        """The parameter overlay the level set reads: blocked line nodes have no spread."""
        if not any(self.lines_active):
            return d
        from woof.core.sfire_core import _cupy
        cp = _cupy()
        blocked = (d["supp_barrier"] > 0) & (d["supp_breach_t"] < 0)
        zero = cp.float32(0)
        return {**d, "r_0": cp.where(blocked, zero, d["r_0"]), "ischap": cp.where(blocked, zero, d["ischap"])}

    def update_breach(self, d, time_end) -> None:
        """Release line nodes next to burning fire more intense than their threshold."""
        if not any(self.lines_active):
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
                    treatments_applied=list(self.treatments_applied))

    def validate(self, metadata: Mapping) -> None:
        """Refuse restart metadata from another plan, before anything is swapped."""
        if not isinstance(metadata, Mapping) or metadata.get("plan") != self.plan.identity():
            raise ValueError("SFIRE restart suppression plan differs from the configured fire_suppression")
        for key, items in (("lines_active", self.plan.lines), ("treatments_applied", self.plan.treatments)):
            if not isinstance(metadata.get(key), list) or len(metadata[key]) != len(items):
                raise ValueError(f"SFIRE restart suppression {key} does not match the plan")

    def restore(self, metadata: Mapping) -> None:
        self.validate(metadata)
        self.lines_active = [bool(v) for v in metadata["lines_active"]]
        self.treatments_applied = [bool(v) for v in metadata["treatments_applied"]]

    def summary(self, d) -> dict:
        """Host summary (reads the device): blocked and breached node counts per active line set."""
        from woof.core.sfire_core import _cupy
        cp = _cupy()
        barrier = d["supp_barrier"] > 0
        breached = barrier & (d["supp_breach_t"] >= 0)
        return dict(line_nodes=int(cp.count_nonzero(barrier).item()),
                    breached_nodes=int(cp.count_nonzero(breached).item()),
                    lines_active=list(self.lines_active), treatments_applied=list(self.treatments_applied))


__all__ = ["SCHEMA", "ControlLine", "FuelTreatment", "SuppressionPlan", "SuppressionState", "parse_plan",
           "load_plan", "refuse_exact_mode", "wilson_breach_probability", "polyline_distance", "polygon_mask",
           "burnout_ignitions", "DATA_FIELDS", "LINE_KINDS"]
