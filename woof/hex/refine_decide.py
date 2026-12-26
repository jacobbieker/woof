"""Where and when ``[hex_amr]`` refines, releases and follows (phase C6), from the run's own looks.

Pure host code: a look's records go in, at most one change of the live patches and the schedule rows come out.  The
records are :class:`woof.hex.nest_triggers.DeviceEvaluator`'s, one row per ``when`` block, taken three ways:

* ``outside``: the area with the live patches masked, where a new patch may be needed;
* ``everywhere``: the area with nothing masked, whose objects a live patch is matched to;
* ``inside[id]``: the area of one live patch, which decides whether it is still needed.

A patch is a circle over one or more parts, each placed for one object.  An object that leaves its part has that part
placed again, and the circles are drawn anew over the parts: two that touch become one, one whose parts no longer touch
becomes two.  So a patch over two storms does not chase either of them.

Every rule is an indicator I against a threshold T (:func:`woof.hex.nest_triggers.indicator_value`; for a follow the
distance the part is behind, for a merge the distance between two circles).  Each look row keeps I, T and the margin of
every rule that was read, also of those that did not fire.  A change keeps the last look before its indicator crossed
and the first one after, which need not be the look that decided it (``sustain_looks``, ``min_dwell_s``).
"""

from __future__ import annotations

import copy
import math
from typing import Any, Callable, Mapping

import numpy as np

from . import nest_triggers as nt
from .refine_amr import TABLE, AmrRefusal

SCHEMA = "woof.hex.amr_policy/1"


def release_threshold(test: Mapping[str, Any], fraction: float) -> float:
    """The value on the quiet side of the refine threshold: ``fraction`` of it, or 1 / ``fraction`` where that is the
    quiet side (a rising indicator with a negative threshold, a falling one with a positive)."""

    value = nt.indicator_threshold(test)
    return value * fraction if (value >= 0) == (nt.indicator_sign(test) > 0) else value / fraction


def _margin(value: float, threshold: float, sign: int) -> float:
    """Signed distance past the threshold as a fraction of it (of 1 for a zero threshold); >= 0 meets it."""

    return sign * (value - threshold) / (abs(threshold) or 1.0)


def _objects(row) -> list[dict[str, float]]:
    out = []
    for k in range(nt.OBJECT_SLOTS):
        x, y, z, km2 = (float(v) for v in row[nt.RECORD_HEAD + 4 * k: nt.RECORD_HEAD + 4 * k + 4])
        if km2 > 0.0:
            lat, lon = nt._latlon((x, y, z))
            out.append(dict(lat=lat, lon=lon, km2=km2))
    return out


def _apart_km(a: Mapping[str, float], b: Mapping[str, float]) -> float:
    return float(nt._great_circle_km(a["lat"], a["lon"], b["lat"], b["lon"]))


def _centre(patch: Mapping[str, Any]) -> dict[str, float]:
    return dict(lat=float(patch["centre_lat"]), lon=float(patch["centre_lon"]))


def _vector(p: Mapping[str, float]) -> np.ndarray:
    lat, lon = math.radians(p["lat"]), math.radians(p["lon"])
    return np.array([math.cos(lat) * math.cos(lon), math.cos(lat) * math.sin(lon), math.sin(lat)])


def _moved(point: Mapping[str, float], a: Mapping[str, float], b: Mapping[str, float]) -> tuple[float, float]:
    """``point`` turned with the sphere as ``a`` goes to ``b`` along their great circle."""

    p, u, v = _vector(point), _vector(a), _vector(b)
    axis, cosine = np.cross(u, v), float(u @ v)
    return nt._latlon(tuple(p * cosine + np.cross(axis, p) + axis * (axis @ p) / (1.0 + cosine)))


def _along(a: Mapping[str, float], b: Mapping[str, float], share: float) -> tuple[float, float]:
    """The point ``share`` of the way from ``a`` to ``b`` on their great circle (two patches lie a continent apart)."""

    ends = [_vector(p) for p in (a, b)]
    angle = math.atan2(float(np.linalg.norm(np.cross(*ends))), float(ends[0] @ ends[1]))
    return nt._latlon(tuple(math.sin((1 - share) * angle) * ends[0] + math.sin(share * angle) * ends[1]))


def _union(a: Mapping[str, Any], b: Mapping[str, Any]) -> dict[str, Any]:
    """The smallest circle over two patches' circles, at the finer spacing."""

    big, small = (a, b) if a["size_km"] >= b["size_km"] else (b, a)
    apart = _apart_km(_centre(a), _centre(b))
    size = max(big["size_km"], apart + 0.5 * (a["size_km"] + b["size_km"]))
    lat, lon = big["centre_lat"], big["centre_lon"]
    if size > big["size_km"]:
        lat, lon = _along(_centre(big), _centre(small), 0.5 * (size - big["size_km"]) / apart)
    return dict(kind="refine", centre_lat=lat, centre_lon=lon, dx_km=min(a["dx_km"], b["dx_km"]), size_km=size)


def _side(sides: dict[str, Any], crossed: bool, look: Mapping[str, Any], *rows) -> None:
    """Keep the last look before an indicator crossed and the first one after."""

    seen = dict(look, indicators=[dict(r) for r in rows])
    if not crossed:
        sides.update(before=seen, after=None)
    elif sides.get("after") is None:
        sides["after"] = seen


class AmrPolicy:
    """The live patches and their hysteresis.  ``state`` (plain JSON) makes a resumed run decide as the first did.

    ``zone_km``: the width beyond a patch's edge that its change touches; two patches closer than that are one.
    ``cells``: the cell count of the mesh with a given list of patches, for ``max_cells``.
    """

    def __init__(self, table: Mapping[str, Any], *, zone_km: float, cells: Callable[[list[dict[str, Any]]], int],
                 state: Mapping[str, Any] | None = None) -> None:
        if table.get("quiet") is not None:
            raise AmrRefusal(f"[{TABLE}] quiet: coarsening below the base is scripted only; the in-run policy does not "
                             "decide it yet")
        if table.get("patch") is None:
            raise AmrRefusal(f"[{TABLE}] the in-run policy needs a patch")
        self.table, self.zone_km, self.cells = table, float(zone_km), cells
        self.state = copy.deepcopy(dict(state)) if state is not None else dict(
            schema=SCHEMA, looks=0, made=0, patches=[], cooled=[], waiting=[[] for _ in table["when"]],
            last=[None] * len(table["when"]), track=[])
        # how long an object unseen can have gone on moving and still be matched: looks stop while an adapt is due
        self.lost_s = table["release_sustain_looks"] * table["cadence_s"] \
            + table.get("adapt_lead_s", table["cadence_s"])
        if self.state["schema"] != SCHEMA:
            raise AmrRefusal(f"policy state is {self.state['schema']!r}, not {SCHEMA!r}")

    # ------------------------------------------------------------------ the rules

    def _read(self, record, *, release: bool) -> list[dict[str, Any]]:
        """Each block's indicator against its refine (or release) threshold."""

        rows = []
        for block, row in enumerate(record):
            test = self.table["when"][block][0]
            sign = nt.indicator_sign(test)
            limit = release_threshold(test, self.table["release_fraction"]) if release else nt.indicator_threshold(test)
            value = float(nt.indicator_value(row, test))
            rows.append(dict(block=block, field=test["field"], value=value, threshold=limit, sign=sign,
                             margin=_margin(value, limit, sign), held=bool(row[0] > 0.5)))
        return rows

    def _release(self, inside, look, rules: list) -> list[dict[str, Any]]:
        out, t_s = [], look["t_s"]
        for patch in self.state["patches"]:
            reads = self._read(inside[patch["id"]], release=True)
            needed = any(r["margin"] >= 0 for r in reads)
            patch["quiet_looks"] = 0 if needed else patch["quiet_looks"] + 1
            why = "needed" if needed else (
                "waits for more quiet looks" if patch["quiet_looks"] < self.table["release_sustain_looks"] else
                "min_dwell_s" if t_s - patch["born_s"] < self.table["min_dwell_s"] else
                "cooldown_s" if t_s < patch.get("kept_until_s", t_s) else "release")   # the generator refused it
            rows = [dict(r, rule="release", patch_id=patch["id"], verdict=why) for r in reads]
            _side(patch["quiet"], not needed, look, *rows)
            rules += rows
            if why == "release":
                out.append(dict(kind="release", remove=[patch["id"]], circles=[], block=0, object=None,
                                crossing=patch["quiet"]))
        return out

    def _place(self, target: Mapping[str, float], block: int, t_s: float) -> dict[str, Any]:
        """A patch over the object, half its dwell ahead on the object's track, wide enough for the object."""

        shape, dwell = self.table["patch"], self.table["min_dwell_s"]
        size = max(shape["size_km"], 2.0 * (math.sqrt(target["km2"] / math.pi) + self.table["margin_km"]))
        at = nt.place_on_track(target, self.state["track"], block=block, model_seconds=t_s, size_km=size,
                               hours=dwell / 3600.0)
        return dict(kind="refine", centre_lat=at["lat"], centre_lon=at["lon"], dx_km=shape["dx_km"], size_km=size)

    def _part(self, target: Mapping[str, float], block: int, t_s: float, shape=None, *, rest_of=None) -> dict[str, Any]:
        """``rest_of``: the storm that ``target`` is only the uncovered end of.  The part then goes where that storm
        goes: the end itself is not in the looks once it is covered."""

        return dict(block=block, object=dict(rest_of or target), seen_s=t_s, shape=shape or self._place(target, block, t_s),
                    anchor=None if rest_of is None else dict(rest_of), behind=dict(before=None, after=None))

    def _same(self, a: Mapping[str, float], b: Mapping[str, float], unseen_s: float) -> bool:
        return _apart_km(a, b) * 1000.0 <= nt.MATCH_SPEED_MS * min(unseen_s, self.lost_s)

    def _crossing(self, target: Mapping[str, float], read: Mapping[str, Any], look) -> dict[str, Any]:
        """The looks on both sides of ``target``'s first.  The indicator is the storm's own where the test measures one
        storm (``object_km2``); at the look before, a storm under the threshold has no value if another was over it."""

        before, after = self.state["last"][read["block"]], dict(read)
        if "object_km2" in self.table["when"][read["block"]][0]:
            after.update(value=target["km2"], margin=_margin(target["km2"], read["threshold"], read["sign"]))
        if before is not None and before["indicators"][0]["held"]:
            row = before["indicators"][0]
            before = dict(before, indicators=[dict(row, value=None, margin=None, held=False, block_value=row["value"])])
        return dict(before=before, after=dict(look, object=target, indicators=[after]))

    def _wait(self, outside, reads, look) -> None:
        """Count the looks each uncovered object has lasted, with the looks on both sides of its first."""

        state, t_s = self.state, look["t_s"]
        for read in reads:
            block, old, new = read["block"], state["waiting"][read["block"]], []
            for target in _objects(outside[block]) if read["held"] else []:
                was = min((w for w in old if self._same(target, w["object"], t_s - w["seen_s"])),
                          key=lambda w: _apart_km(target, w["object"]), default=None)
                if was is None:
                    was = dict(looks=0, crossing=self._crossing(target, read, look))
                else:
                    old = [w for w in old if w is not was]
                new.append(dict(was, object=target, seen_s=t_s, looks=was["looks"] + 1))
            state["waiting"][block] = new
            state["last"][block] = dict(look, indicators=[dict(read)])

    def _cooling(self, target: Mapping[str, float], t_s: float, *, refused: bool = False) -> bool:
        """Whether ``target`` lies in a released patch still cooling down, or in one the generator ``refused``."""

        return any(_apart_km(target, c) <= c["radius_km"] and t_s < c["until_s"]
                   for c in self.state["cooled"] if c.get("refused") or not refused)

    def _follow(self, everywhere, look, rules: list, why: list) -> list[dict[str, Any]]:
        """Match every part to its object; the patches with a part whose object, and so its place, has moved on."""

        out, t_s, table = [], look["t_s"], self.table
        for patch in self.state["patches"]:
            places, behind_by = {}, {}   # of the parts whose object this look saw
            for k, part in enumerate(patch["parts"]):
                near = min(everywhere[part["block"]], key=lambda o: _apart_km(o, part["object"]), default=None)
                if near is None or not self._same(near, part["object"], t_s - part["seen_s"]):
                    continue
                part.update(object=near, seen_s=t_s)
                if part["anchor"] is None:
                    place = self._place(near, part["block"], t_s)
                    # the object may start behind its patch's centre, so it is not enough that it is far from it
                    behind = min(_apart_km(near, _centre(part["shape"])),
                                 _apart_km(_centre(place), _centre(part["shape"])))
                else:
                    lat, lon = _moved(_centre(part["shape"]), part["anchor"], near)
                    place, behind = dict(part["shape"], centre_lat=lat, centre_lon=lon), _apart_km(near, part["anchor"])
                row = dict(rule="follow", patch_id=patch["id"], block=part["block"], field="behind_km", value=behind,
                           threshold=table["follow_km"], sign=1, margin=_margin(behind, table["follow_km"], 1),
                           held=behind > table["follow_km"])
                rules.append(row)
                _side(part["behind"], row["held"], dict(look, object=near), row)
                places[k] = place
                if row["held"]:
                    behind_by[k] = behind
            if not behind_by or not table["follow"]:
                continue
            if any(self._cooling(_centre(place), t_s, refused=True) for place in (places[k] for k in behind_by)):
                why.append("cooldown_s")
                continue
            parts = []
            for k, part in enumerate(patch["parts"]):
                if part["anchor"] is None and any(q["anchor"] is None and (part["block"], part["object"]) ==
                                                  (q["block"], q["object"]) for q in parts):
                    continue   # two objects became one
                if k in places:   # all of them: storms that move together cost one adapt
                    parts.append(self._part(part["object"], part["block"], t_s, places[k],
                                            rest_of=part["anchor"] and part["object"]))
                elif t_s - part["seen_s"] < self.lost_s:
                    parts.append(copy.deepcopy(part))
            first = patch["parts"][max(behind_by, key=behind_by.get)]
            out.append(dict(kind="follow_move", remove=[patch["id"]], block=first["block"], object=first["object"],
                            circles=[dict(id=patch["id"], shape=p["shape"], parts=[p]) for p in parts],
                            crossing=first["behind"]))
        return out

    @staticmethod
    def _storm(target: Mapping[str, float], everywhere, outside) -> dict[str, float] | None:
        """The storm that ``target``, an uncovered object, is only a piece of; None when it is a whole one."""

        def same(a, b):
            return abs(a["km2"] - b["km2"]) <= 1e-6 * b["km2"] and _apart_km(a, b) < 1.0

        partly = [o for o in everywhere if not any(same(o, q) for q in outside)]
        if any(same(o, target) for o in everywhere):
            return None
        if len(everywhere) == nt.OBJECT_SLOTS and target["km2"] <= min(o["km2"] for o in everywhere):
            return None   # the look lists only the biggest storms: this may be a whole one that it left out
        return min((o for o in partly if o["km2"] >= target["km2"]), key=lambda o: _apart_km(o, target), default=None)

    def _refine(self, everywhere, t_s: float, why: list) -> list[dict[str, Any]]:
        table, out = self.table, []
        for block, waiting in enumerate(self.state["waiting"]):
            uncovered = [w["object"] for w in waiting]
            crossing = {id(w["object"]): w["crossing"] for w in waiting}
            objects = [w["object"] for w in waiting if w["looks"] >= table["sustain_looks"]]
            if table["priority"] == "nearest" and self.state["patches"]:
                objects.sort(key=lambda o: min(_apart_km(o, _centre(p["shape"])) for p in self.state["patches"]))
            for target in objects:
                if self._cooling(target, t_s):
                    why.append("cooldown_s")
                    continue
                part = self._part(target, block, t_s, rest_of=self._storm(target, everywhere[block], uncovered))
                out.append(dict(kind="refine", remove=[], block=block, object=target, crossing=crossing[id(target)],
                                circles=[dict(id=None, shape=part["shape"], parts=[part])]))
        return out

    def _touch(self, a: Mapping[str, Any], b: Mapping[str, Any], rules: list) -> bool:
        reach = 0.5 * (a["shape"]["size_km"] + b["shape"]["size_km"]) + self.zone_km
        apart = _apart_km(_centre(a["shape"]), _centre(b["shape"]))
        rules.append(dict(rule="merge", patch_id=a["id"], other_id=b["id"], block=None, field="apart_km", value=apart,
                          threshold=reach, sign=-1, margin=_margin(apart, reach, -1), held=apart < reach))
        return apart < reach

    def _settle(self, change: dict[str, Any], rules: list) -> dict[str, Any]:
        """Join the change's circles, and every live patch they touch, until none touches another."""

        circles, remove = list(change["circles"]), list(change["remove"])
        k = 0
        while k < len(circles):
            a = circles[k]
            live = [dict(id=p["id"], shape=p["shape"], parts=p["parts"]) for p in self.state["patches"]
                    if p["id"] not in remove]
            b = next((c for c in [*circles[k + 1:], *live] if self._touch(a, c, rules)), None)
            if b is None:
                k += 1
                continue
            if any(b is c for c in live):
                remove.append(b["id"])
            else:
                circles = [c for c in circles if c is not b]
            circles[k] = dict(id=a["id"], shape=_union(a["shape"], b["shape"]), parts=[*a["parts"], *b["parts"]])
            k = 0   # the wider circle may touch one that was passed
        kind = change["kind"] if len(remove) == len(change["remove"]) and len(circles) <= 1 else "split_merge"
        return dict(change, kind=kind, remove=remove, circles=circles)

    def _over_budget(self, change: Mapping[str, Any]) -> str | None:
        live = [p["shape"] for p in self.state["patches"] if p["id"] not in change["remove"]]
        live += [c["shape"] for c in change["circles"]]
        if len(live) > self.table["max_patches"]:
            return f"max_patches {self.table['max_patches']}"
        count = int(self.cells(live))
        return f"max_cells: {count} of {self.table['max_cells']}" if count > self.table["max_cells"] else None

    # ------------------------------------------------------------------ a look

    def consider(self, *, outside, everywhere, inside: Mapping[str, Any], t_s: float
                 ) -> tuple[dict[str, Any] | None, dict[str, Any]]:
        """One look: the change to make (or None) and what the look row says (``candidates``, ``near_miss``, ``policy``).

        A change is ``{kind, remove: [ids], add: [patches], decision, crossing}``: at most one per look, made in one
        adapt.  A release comes before a follow, and a follow before a new patch; the first that fits the budget is
        made, and what waits is asked again next look.
        """

        table, state, rules, why = self.table, self.state, [], []
        t_s = float(t_s)
        look = dict(look_index=state["looks"], t_s=t_s)
        state["looks"] += 1
        state["cooled"] = [c for c in state["cooled"] if t_s < c["until_s"]]
        reads = self._read(outside, release=False)
        self._wait(outside, reads, look)
        rules += [dict(r, rule="refine", patch_id=None,
                       sustain=max((w["looks"] for w in state["waiting"][r["block"]]), default=0)) for r in reads]
        seen = [_objects(row) for row in everywhere]
        changes = self._release(inside, look, rules)
        follows = self._follow(seen, look, rules, why)
        if t_s < table["earliest_s"] or (table["latest_s"] is not None and t_s > table["latest_s"]):
            why = ["outside earliest..latest"]
        else:
            changes += follows + self._refine(seen, t_s, why)
        change = None
        for wanted in changes:
            wanted = self._settle(wanted, rules)
            over = self._over_budget(wanted) if wanted["circles"] else None
            if over is None:
                change = wanted
                break
            why.append(over)
        if change is None:
            for k, a in enumerate(state["patches"]):   # how near two patches are to being one
                for b in state["patches"][k + 1:]:
                    self._touch(a, b, rules)
        state["track"] = (state["track"] + [dict(model_seconds=t_s, objects=seen)])[-nt.TRACK_LOOKS:]
        if change is not None:
            self.looked = copy.deepcopy(state)
            change = self._commit(change, look)
            why = []
        near = [dict(r) for r in rules if abs(r["margin"]) <= table["near_miss_margin"]]
        return change, dict(candidates=rules, near_miss=near, policy=dict(
            decision="none" if change is None else change["kind"], why=list(dict.fromkeys(why)),
            live=[p["id"] for p in state["patches"]]))

    def undo(self) -> None:
        """Take back the last change, not the look that decided it."""

        self.state = dict(self.looked, made=self.state["made"])   # an id is given once

    def _commit(self, change: dict[str, Any], look: Mapping[str, Any]) -> dict[str, Any]:
        state, t_s = self.state, look["t_s"]
        crossing, field = copy.deepcopy(change["crossing"]), self.table["when"][change["block"]][0]["field"]
        gone = [p for p in state["patches"] if p["id"] in change["remove"]]
        state["patches"] = [p for p in state["patches"] if p["id"] not in change["remove"]]
        if change["kind"] == "release":
            state["cooled"] += [dict(_centre(p["shape"]), radius_km=0.5 * p["shape"]["size_km"],
                                     until_s=t_s + self.table["cooldown_s"]) for p in gone]
        added = []
        for circle in change["circles"]:
            state["made"] += 1
            shape = dict(circle["shape"], id=f"p{state['made']}")
            added.append(shape)
            state["patches"].append(dict(id=shape["id"], shape=shape, parts=copy.deepcopy(circle["parts"]), quiet_looks=0,
                                         quiet=dict(before=None, after=None),
                                         # a patch that moved or grew has been fine since its oldest part was made
                                         born_s=min([p["born_s"] for p in gone], default=t_s)))
        if added:
            state["waiting"][change["block"]] = [w for w in state["waiting"][change["block"]]
                                                 if w["object"] != change["object"]]
        return dict(kind=change["kind"], remove=change["remove"], add=added, crossing=crossing,
                    decision=dict(look, block=change["block"], field=field, object=change["object"]))
