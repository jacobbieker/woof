"""Where the moving fine region goes when conditions change: the ``[hex_refine]`` table and its decision.

THE GAP THIS FILLS: a moving hex run's fine region follows a target picked when the case is authored (a TC
from a track fix, or a severe-weather setup); nothing could move it onto a storm because a CONDITION held
(45 dBZ over 500 km2, a 2-5 km UH object, ...).  ``[hex_nests]`` could start a separate one-way nest there,
but the parent's own refined region stayed where it was.

This module is the decision only (``refine_policy`` in the design note
``conditional-nests-adaptive-refinement-design.md``).  It reads the same look record the ``[hex_nests]``
loop's :class:`woof.hex.nest_triggers.DeviceEvaluator` forms on the card, and returns a
:class:`RefocusDecision` (where the region should be centred, and why) or nothing.  It holds host scalars only,
rides the checkpoint as a dict, and never touches a field, a mesh or the card: the moving controller turns a
decision into a move (member preparation, the conservative remap), exactly as it does for a tracker fix.

THE TABLE (one grammar with ``[hex_nests]``: ``area``, ``when``, ``earliest``, ``latest``, ``cadence_s``,
``sustain_looks``, ``cooldown_s``, ``max_firings`` and ``merge_km`` mean the same; the ``when`` blocks and the
area are resolved by the same functions)::

    [hex_refine]
    max_firings   = 4          # moves conditions may cause in the run (a release does not count)
    earliest      = "+3h"
    latest        = "+36h"
    cadence_s     = 900
    sustain_looks = 2          # looks in a row a block must hold before the region moves
    cooldown_s    = 0          # after a move, no new move for this long (beside min_dwell_s)
    min_dwell_s   = 3600       # the region stays put at least this long after any move
    merge_km      = 0          # 0: half the fine region's radius; an object this close to the centre is the region's own
    release       = "stay"     # "stay" (default) or "return" to the authored centre once nothing holds
    release_looks = 4          # looks in a row with no block holding before a "return" release (default sustain_looks)
    priority      = "biggest"  # "biggest" object, or the one "nearest" the region's centre
    area          = { box = { south = 30, north = 40, west = -104, east = -92 } }

    [[hex_refine.when]]
    all = [ { field = "refl", op = ">=", value = 40, object_km2 = 400 } ]

THE DECISION, per look:

* a block holds for ``sustain_looks`` looks in a row; its candidate is the biggest object (or, under
  ``priority = "nearest"``, the one nearest the region's centre) that the look reported for it;
* a candidate within ``merge_km`` of the region's centre is the region's own storm: the region stays;
* otherwise the region moves onto the candidate's track (:func:`woof.hex.nest_triggers.place_on_track`, half the
  dwell ahead), unless it is before ``earliest``, after ``latest``, ``max_firings`` moves are used, or less than
  ``max(min_dwell_s, cooldown_s)`` has passed since the last move;
* with ``release = "return"``, ``release_looks`` looks in a row in which no block holds bring the region back to
  its authored centre (after the dwell).  A release is not a condition move: it does not count against
  ``max_firings`` and is allowed outside ``earliest``/``latest`` (the window bounds moves ONTO storms).

The ``area`` is applied by the look (the evaluator's area cells, R2), not here.

EXACT MODE refuses the table by name: a moving run has no MPAS v8.4.2 counterpart, so a run that moves is not
word-exact with MPAS whatever moved it (user decision 2026-12-20).  A run with no ``[hex_refine]`` table reads
nothing here.
"""

from __future__ import annotations

from dataclasses import dataclass, field as dataclass_field
from datetime import datetime
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from . import nest_triggers as nt

TABLE = "hex_refine"
SCHEMA = "gpuwm-hex.refine.v1"
DECISION_SCHEMA = "gpuwm-hex.refine-decision.v1"
KEYS = frozenset({
    "max_firings", "earliest", "latest", "cadence_s", "sustain_looks", "cooldown_s", "min_dwell_s", "merge_km",
    "release", "release_looks", "priority", "area", "when",
})
#: ``[hex_nests]`` keys that have no meaning for a region that moves (it is not a new nest), refused by name.
NEST_ONLY_KEYS = frozenset({"nest", "max_live", "lead_back_s", "hold"})
RELEASES = ("stay", "return")
PRIORITIES = ("biggest", "nearest")
DEFAULTS = {
    "max_firings": 4,
    "earliest": 0.0,
    "latest": None,
    "cadence_s": 900.0,
    "sustain_looks": 2,
    "cooldown_s": 0.0,
    "min_dwell_s": 3600.0,
    "merge_km": 0.0,
    "release": "stay",
    "release_looks": None,
    "priority": "biggest",
}
#: The physics mode in which the table is refused (``--physics-mode exact``).
EXACT_MODE = "exact"


class RefineRefusal(nt.NestTriggerRefusal):
    """A ``[hex_refine]`` request this module will not arm."""


def resolve(raw: Mapping[str, Any], *, start: datetime | None = None, physics_mode: str | None = None,
            fields: Mapping[str, Mapping[str, Any]] | None = None) -> dict[str, Any]:
    """The ``[hex_refine]`` table with defaults filled in and every key checked (refused by name otherwise).

    Every refusal is a :class:`RefineRefusal`, the shared grammar's checks included.
    """

    try:
        return _resolve(raw, start=start, physics_mode=physics_mode, fields=fields)
    except RefineRefusal:
        raise
    except nt.NestTriggerRefusal as error:
        raise RefineRefusal(str(error)) from None


def _resolve(raw: Mapping[str, Any], *, start: datetime | None, physics_mode: str | None,
             fields: Mapping[str, Mapping[str, Any]] | None) -> dict[str, Any]:

    if physics_mode == EXACT_MODE:
        raise RefineRefusal(
            f"[{TABLE}] is refused in --physics-mode exact: a moving region has no MPAS v8.4.2 counterpart, so a run "
            "whose refined region moves cannot be word-exact with MPAS. Run it in the default correct mode, or drop "
            f"[{TABLE}]")
    if not isinstance(raw, Mapping):
        raise RefineRefusal(f"[{TABLE}] must be a table")
    nest_only = sorted(set(raw) & NEST_ONLY_KEYS)
    if nest_only:
        raise RefineRefusal(f"[{TABLE}] does not take {nest_only}: those size and start a separate nest "
                            f"([hex_nests]); [{TABLE}] moves the run's own fine region")
    unknown = sorted(set(raw) - KEYS)
    if unknown:
        raise RefineRefusal(f"[{TABLE}] does not have key(s) {unknown}; it takes {sorted(KEYS)}")
    fields = nt.load_field_table() if fields is None else fields
    out: dict[str, Any] = dict(DEFAULTS)
    out.update(raw)
    for key in ("max_firings", "sustain_looks"):
        value = out[key]
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise RefineRefusal(f"[{TABLE}] {key} must be a whole number >= 1, got {value!r}")
    if out["release_looks"] is None:
        out["release_looks"] = out["sustain_looks"]
    value = out["release_looks"]
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise RefineRefusal(f"[{TABLE}] release_looks must be a whole number >= 1, got {value!r}")
    out["cadence_s"] = nt._positive(out, "cadence_s", label=TABLE)
    for key in ("cooldown_s", "min_dwell_s", "merge_km"):
        out[key] = nt._positive(out, key, allow_zero=True, label=TABLE)
    if out["release"] not in RELEASES:
        raise RefineRefusal(f"[{TABLE}] release must be one of {list(RELEASES)}, got {out['release']!r}")
    if out["priority"] not in PRIORITIES:
        raise RefineRefusal(f"[{TABLE}] priority must be one of {list(PRIORITIES)}, got {out['priority']!r}")
    out["earliest_s"] = nt._seconds(out.pop("earliest"), key="earliest", start=start, label=TABLE) or 0.0
    out["latest_s"] = nt._seconds(out.pop("latest"), key="latest", start=start, label=TABLE)
    if out["latest_s"] is not None and out["latest_s"] <= out["earliest_s"]:
        raise RefineRefusal(f"[{TABLE}] latest must come after earliest")
    out["area"] = nt._resolve_area(out.get("area"), label=TABLE)
    out["when"] = nt.resolve_when(out.get("when"), fields=fields, label=TABLE)
    out["schema"] = SCHEMA
    return out


def load_table_file(path: Path, *, start: datetime | None = None, physics_mode: str | None = None) -> dict[str, Any]:
    """Read ``[hex_refine]`` from a TOML or JSON file (the file may hold only the table's keys)."""

    text = Path(path).read_text(encoding="utf-8")
    if str(path).endswith(".json"):
        raw = json.loads(text)
    else:
        try:
            import tomllib
        except ModuleNotFoundError:  # pragma: no cover - Python < 3.11
            import tomli as tomllib  # type: ignore[no-redef]
        raw = tomllib.loads(text)
    if TABLE in raw:
        raw = raw[TABLE]
    return resolve(raw, start=start, physics_mode=physics_mode)


@dataclass(frozen=True)
class RefocusDecision:
    """Centre the fine region here from ``at_s`` (model seconds); ``reason`` is ``"condition"`` or ``"release"``."""

    lat: float
    lon: float
    at_s: float
    reason: str
    detail: Mapping[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {"schema": DECISION_SCHEMA, "lat": self.lat, "lon": self.lon, "at_s": self.at_s,
                "reason": self.reason, **dict(self.detail)}


def _objects(row: Sequence[float]) -> list[dict[str, float]]:
    found = []
    for k in range(nt.OBJECT_SLOTS):
        x, y, z, area = (float(v) for v in row[nt.RECORD_HEAD + 4 * k: nt.RECORD_HEAD + 4 * k + 4])
        if area > 0.0:
            lat, lon = nt._latlon((x, y, z))
            found.append({"lat": round(lat, 4), "lon": round(lon, 4), "km2": round(area, 1)})
    return found


def _distance_km(a: Mapping[str, float], lat: float, lon: float) -> float:
    return float(nt._great_circle_km(float(a["lat"]), float(a["lon"]), lat, lon))


@dataclass
class RefinePolicy:
    """Host bookkeeping for one run's refocus decisions: rides the checkpoint as a dict.

    ``authored`` is the centre the case authored (``[lat, lon]``), ``radius_km`` the fine region's radius (the
    case's ``mesh.fine_radius_km``), ``centre`` where the region is now.
    """

    table: dict[str, Any]
    authored: tuple[float, float]
    radius_km: float
    centre: tuple[float, float] | None = None
    moves: list[dict[str, Any]] = dataclass_field(default_factory=list)
    releases: list[dict[str, Any]] = dataclass_field(default_factory=list)
    sustain: list[int] = dataclass_field(default_factory=list)
    quiet_looks: int = 0
    last_move_s: float | None = None
    looks: int = 0
    track: list[dict[str, Any]] = dataclass_field(default_factory=list)

    def __post_init__(self) -> None:
        self.authored = (float(self.authored[0]), float(self.authored[1]))
        if self.centre is None:
            self.centre = self.authored
        self.centre = (float(self.centre[0]), float(self.centre[1]))
        if not math.isfinite(float(self.radius_km)) or float(self.radius_km) <= 0.0:
            raise RefineRefusal(f"[{TABLE}] the fine region's radius must be > 0 km, got {self.radius_km!r}")
        if not self.sustain:
            self.sustain = [0] * len(self.table["when"])

    @property
    def merge_km(self) -> float:
        return float(self.table["merge_km"]) or 0.5 * float(self.radius_km)

    def to_dict(self) -> dict[str, Any]:
        return {"schema": SCHEMA, "table": self.table, "authored": list(self.authored), "radius_km": self.radius_km,
                "centre": list(self.centre), "moves": self.moves, "releases": self.releases,
                "sustain": self.sustain, "quiet_looks": self.quiet_looks, "last_move_s": self.last_move_s,
                "looks": self.looks, "track": self.track}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "RefinePolicy":
        if value.get("schema") != SCHEMA or (value.get("table") or {}).get("schema") != SCHEMA:
            raise RefineRefusal(f"[{TABLE}] saved state is not {SCHEMA}; it cannot be resumed by this release")
        return cls(table=dict(value["table"]), authored=tuple(value["authored"]), radius_km=float(value["radius_km"]),
                   centre=tuple(value["centre"]), moves=list(value.get("moves") or []),
                   releases=list(value.get("releases") or []), sustain=list(value.get("sustain") or []),
                   quiet_looks=int(value.get("quiet_looks", 0)), last_move_s=value.get("last_move_s"),
                   looks=int(value.get("looks", 0)), track=list(value.get("track") or []))

    def _dwelling(self, model_seconds: float) -> float:
        """Seconds the region must still stay put (0 when it may move)."""

        if self.last_move_s is None:
            return 0.0
        hold = max(float(self.table["min_dwell_s"]), float(self.table["cooldown_s"]))
        return max(0.0, hold - (model_seconds - float(self.last_move_s)))

    def _pick(self, objects: list[dict[str, float]]) -> dict[str, float] | None:
        """The block's candidate among objects OUTSIDE the region (``merge_km``): the region's own storm never
        hides another, whichever the priority."""

        objects = [o for o in objects if _distance_km(o, *self.centre) >= self.merge_km]
        if not objects:
            return None
        if self.table["priority"] == "nearest":
            return min(objects, key=lambda o: _distance_km(o, *self.centre))
        return max(objects, key=lambda o: float(o["km2"]))

    def consider(self, record: Sequence[Sequence[float]], *, model_seconds: float
                 ) -> tuple[RefocusDecision | None, dict[str, Any]]:
        """One look's record (``DeviceEvaluator`` layout, no live-nest masking) -> a decision or None, and the look row."""

        table = self.table
        self.looks += 1
        look: dict[str, Any] = {"model_seconds": float(model_seconds), "centre": list(self.centre), "blocks": []}
        if len(record) != len(self.sustain):
            raise ValueError(f"[{TABLE}] a look record has {len(record)} block rows; the table has "
                             f"{len(self.sustain)} when blocks")
        candidate = None
        any_held = False
        sustained_own = False
        for b, row in enumerate(record):
            held = bool(float(row[0]) > 0.5)
            any_held = any_held or held
            self.sustain[b] = self.sustain[b] + 1 if held else 0
            objects = _objects(row)
            look["blocks"].append({"held": held, "sustain": self.sustain[b], "max": float(row[1]),
                                   "size_km2": round(float(row[2]), 1), "objects": objects})
            if candidate is None and held and self.sustain[b] >= table["sustain_looks"]:
                # The first sustained block with an object outside the region; a block whose objects are all
                # the region's own does not stop a later block from moving it.
                picked = self._pick(objects)
                if picked is not None:
                    candidate = (b, picked)
                else:
                    sustained_own = True
        earlier = list(self.track)
        self.track = (earlier + [{"model_seconds": float(model_seconds),
                                  "objects": [blk["objects"] for blk in look["blocks"]]}])[-nt.TRACK_LOOKS:]
        self.quiet_looks = 0 if any_held else self.quiet_looks + 1
        dwelling = self._dwelling(model_seconds)
        if candidate is None:
            if (table["release"] == "return" and self.quiet_looks >= table["release_looks"]
                    and _distance_km({"lat": self.authored[0], "lon": self.authored[1]}, *self.centre) > 1e-3):
                if dwelling > 0.0:
                    look["decision"] = f"release held: dwell {dwelling:.0f} s left"
                    return None, look
                decision = RefocusDecision(lat=self.authored[0], lon=self.authored[1], at_s=float(model_seconds),
                                           reason="release",
                                           detail={"quiet_looks": self.quiet_looks, "from": list(self.centre)})
                self.releases.append(decision.to_dict())
                self._moved(decision, model_seconds)
                look["decision"] = "released to the authored centre"
                return decision, look
            if sustained_own:
                look["decision"] = (f"held on the region's own storm (no object outside merge_km "
                                    f"{self.merge_km:.0f} of the centre)")
            else:
                look["decision"] = "not held" if not any_held else "held, not sustained"
            return None, look
        b, target = candidate
        reasons = []
        if model_seconds < table["earliest_s"]:
            reasons.append("before earliest")
        if table["latest_s"] is not None and model_seconds > table["latest_s"]:
            reasons.append("after latest")
        if len(self.moves) >= table["max_firings"]:
            reasons.append(f"max_firings {table['max_firings']} used")
        if dwelling > 0.0:
            reasons.append(f"dwell {dwelling:.0f} s left")
        if reasons:
            look["decision"] = "held but not moved: " + "; ".join(reasons)
            return None, look
        dwell_hours = max(float(table["min_dwell_s"]), float(table["cadence_s"])) / 3600.0
        placed = nt.place_on_track(target, earlier, block=b, model_seconds=float(model_seconds),
                                   size_km=2.0 * float(self.radius_km), hours=dwell_hours)
        decision = RefocusDecision(
            lat=float(placed["lat"]), lon=float(placed["lon"]), at_s=float(model_seconds), reason="condition",
            detail={"index": len(self.moves), "block": b, "object_km2": target["km2"],
                    "storm": {"lat": target["lat"], "lon": target["lon"]}, "placement": placed["placement"],
                    "from": list(self.centre), "sustain_looks": self.sustain[b]})
        self.moves.append(decision.to_dict())
        self.sustain[b] = 0
        self._moved(decision, model_seconds)
        look["decision"] = f"move {decision.detail['index']} onto a {target['km2']:.0f} km2 object"
        return decision, look

    def _moved(self, decision: RefocusDecision, model_seconds: float) -> None:
        self.centre = (decision.lat, decision.lon)
        self.last_move_s = float(model_seconds)
        self.quiet_looks = 0
