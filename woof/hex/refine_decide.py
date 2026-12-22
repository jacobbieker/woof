"""Where and when ``[hex_amr]`` refines, releases and follows (phase C6), from the run's own looks.

Pure host code: a look's records go in, at most one change of the live patches and the schedule rows come out.  The
records are :class:`woof.hex.nest_triggers.DeviceEvaluator`'s, one row per ``when`` block, taken three ways:

* ``outside``: the area with the live patches masked, where a new patch may be needed;
* ``everywhere``: the area with nothing masked, whose objects a live patch is matched to;
* ``inside[id]``: the area of one live patch, which decides whether it is still needed.

Every rule is an indicator I against a threshold T (:func:`woof.hex.nest_triggers.indicator_value`); each look row
keeps I, T and the margin of every rule that was read, also of those that did not fire, and an adapt keeps the looks
on both sides of its crossing.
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


def _along(a: Mapping[str, float], b: Mapping[str, float], share: float) -> tuple[float, float]:
    """The point ``share`` of the way from ``a`` to ``b`` on their great circle (two patches lie a continent apart)."""

    ends = [np.array([math.cos(math.radians(p["lat"])) * math.cos(math.radians(p["lon"])),
                      math.cos(math.radians(p["lat"])) * math.sin(math.radians(p["lon"])),
                      math.sin(math.radians(p["lat"]))]) for p in (a, b)]
    angle = math.atan2(float(np.linalg.norm(np.cross(*ends))), float(ends[0] @ ends[1]))
    return nt._latlon(tuple(math.sin((1 - share) * angle) * ends[0] + math.sin(share * angle) * ends[1]))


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
            schema=SCHEMA, looks=0, made=0, patches=[], cooled=[], sustain=[0] * len(table["when"]), track=[],
            last=None)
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

    def _release(self, inside, t_s: float, rules: list) -> dict[str, Any] | None:
        chosen = None
        for patch in self.state["patches"]:
            reads = self._read(inside[patch["id"]], release=True)
            needed = any(r["margin"] >= 0 for r in reads)
            patch["quiet_looks"] = 0 if needed else patch["quiet_looks"] + 1
            why = "needed" if needed else (
                "waits for more quiet looks" if patch["quiet_looks"] < self.table["release_sustain_looks"] else
                "min_dwell_s" if t_s - patch["born_s"] < self.table["min_dwell_s"] else "release")
            rules += [dict(r, rule="release", patch_id=patch["id"], verdict=why) for r in reads]
            if why == "release" and chosen is None:
                chosen = dict(kind="release", remove=[patch["id"]], add=[], block=0, patch=patch)
        return chosen

    def _place(self, target: Mapping[str, float], block: int, t_s: float) -> dict[str, Any]:
        """A patch over the object, half its dwell ahead on the object's track, wide enough for the object."""

        shape, dwell = self.table["patch"], self.table["min_dwell_s"]
        size = max(shape["size_km"], 2.0 * (math.sqrt(target["km2"] / math.pi) + self.table["margin_km"]))
        at = nt.place_on_track(target, self.state["track"], block=block, model_seconds=t_s, size_km=size,
                               hours=dwell / 3600.0)
        return dict(kind="refine", centre_lat=at["lat"], centre_lon=at["lon"], dx_km=shape["dx_km"], size_km=size)

    def _reach(self, a: Mapping[str, Any], b: Mapping[str, Any]) -> float:
        return 0.5 * (a["size_km"] + b["size_km"]) + self.zone_km

    def _follow(self, everywhere, t_s: float) -> dict[str, Any] | None:
        chosen = None
        for patch in self.state["patches"]:
            near = min(everywhere[patch["block"]], key=lambda o: _apart_km(o, patch["object"]), default=None)
            seconds = t_s - patch["seen_s"]
            if near is None or _apart_km(near, patch["object"]) * 1000.0 > nt.MATCH_SPEED_MS * seconds:
                continue
            patch.update(object=near, seen_s=t_s)
            if self.table["follow"] and chosen is None and _apart_km(near, _centre(patch["shape"])) > self.table["follow_km"]:
                chosen = dict(kind="follow_move", remove=[patch["id"]], add=[self._place(near, patch["block"], t_s)],
                              block=patch["block"], patch=patch, object=near)
        return chosen

    def _refine(self, outside, t_s: float) -> tuple[dict[str, Any] | None, list[str]]:
        table, why = self.table, []
        for block, count in enumerate(self.state["sustain"]):
            if count < table["sustain_looks"]:
                continue
            objects = _objects(outside[block])
            if table["priority"] == "nearest" and self.state["patches"]:
                objects.sort(key=lambda o: min(_apart_km(o, _centre(p["shape"])) for p in self.state["patches"]))
            for target in objects:
                if any(_apart_km(target, c) <= c["radius_km"] and t_s < c["until_s"] for c in self.state["cooled"]):
                    why.append("cooldown_s")
                    continue
                add = self._place(target, block, t_s)
                return dict(kind="refine", remove=[], add=[add], block=block, patch=None, object=target), why
        return None, why

    def _merge(self, change: dict[str, Any]) -> dict[str, Any]:
        """Take in every live patch whose zone the new one touches: the smallest circle over both, until none does."""

        while change["add"]:
            new = change["add"][0]
            hit = next((p for p in self.state["patches"] if p["id"] not in change["remove"]
                        and _apart_km(_centre(p["shape"]), _centre(new)) < self._reach(p["shape"], new)), None)
            if hit is None:
                break
            old, apart = hit["shape"], _apart_km(_centre(hit["shape"]), _centre(new))
            size = max(old["size_km"], new["size_km"], apart + 0.5 * (old["size_km"] + new["size_km"]))
            bigger = old if old["size_km"] >= new["size_km"] else new
            lat, lon = bigger["centre_lat"], bigger["centre_lon"]
            if size > bigger["size_km"]:
                other = new if bigger is old else old
                share = 0.5 * (size - bigger["size_km"]) / apart
                lat, lon = _along(_centre(bigger), _centre(other), share)
            change.update(kind="split_merge", remove=[*change["remove"], hit["id"]],
                          add=[dict(new, centre_lat=lat, centre_lon=lon, size_km=size)])
        return change

    # ------------------------------------------------------------------ a look

    def consider(self, *, outside, everywhere, inside: Mapping[str, Any], t_s: float
                 ) -> tuple[dict[str, Any] | None, dict[str, Any]]:
        """One look: the change to make (or None) and what the look row says (``candidates``, ``near_miss``, ``policy``).

        A change is ``{kind, remove: [ids], add: [patch], decision, crossing}``: at most one per look, made in one
        adapt.  A release comes before a follow, and a follow before a new patch; what waits is asked again next look.
        """

        table, state, rules = self.table, self.state, []
        t_s, index = float(t_s), state["looks"]
        state["looks"] += 1
        reads = self._read(outside, release=False)
        for read in reads:
            block = read["block"]
            state["sustain"][block] = state["sustain"][block] + 1 if read["held"] else 0
            rules.append(dict(read, rule="refine", patch_id=None, sustain=state["sustain"][block]))
        seen = [_objects(row) for row in everywhere]
        release = self._release(inside, t_s, rules)
        follow = self._follow(seen, t_s)
        change, why = release or follow, []
        if t_s < table["earliest_s"] or (table["latest_s"] is not None and t_s > table["latest_s"]):
            change, why = release, ["outside earliest..latest"]
        elif change is None:
            change, why = self._refine(outside, t_s)
        if change is not None and change["add"]:
            change = self._merge(change)
            live = [p["shape"] for p in state["patches"] if p["id"] not in change["remove"]] + change["add"]
            count = int(self.cells(live))
            if len(live) > table["max_patches"]:
                change, why = None, [*why, f"max_patches {table['max_patches']}"]
            elif count > table["max_cells"]:
                change, why = None, [*why, f"max_cells: {count} of {table['max_cells']}"]
        state["track"] = (state["track"] + [dict(model_seconds=t_s, objects=seen)])[-nt.TRACK_LOOKS:]
        look = dict(look_index=index, t_s=t_s, indicators=[dict(r) for r in rules])
        if change is not None:
            change = self._commit(change, look, t_s)
        margin = table["near_miss_margin"]
        near = [dict(r) for r in rules if abs(r["margin"]) <= margin]
        state["last"] = look
        return change, dict(candidates=rules, near_miss=near, policy=dict(
            decision="none" if change is None else change["kind"], why=why, live=[p["id"] for p in state["patches"]]))

    def _commit(self, change: dict[str, Any], look: Mapping[str, Any], t_s: float) -> dict[str, Any]:
        state = self.state
        gone = [p for p in state["patches"] if p["id"] in change["remove"]]
        state["patches"] = [p for p in state["patches"] if p["id"] not in change["remove"]]
        if change["kind"] == "release":
            state["cooled"] = [c for c in state["cooled"] if t_s < c["until_s"]] + [
                dict(_centre(p["shape"]), radius_km=0.5 * p["shape"]["size_km"], until_s=t_s + self.table["cooldown_s"])
                for p in gone]
        added = []
        for shape in change["add"]:
            state["made"] += 1
            shape = dict(shape, id=f"p{state['made']}")
            added.append(shape)
            state["patches"].append(dict(id=shape["id"], shape=shape, block=change["block"], object=change["object"],
                                         seen_s=t_s, quiet_looks=0,
                                         # a patch that moved or grew has been fine since its oldest part was made
                                         born_s=min([p["born_s"] for p in gone], default=t_s)))
            state["sustain"][change["block"]] = 0
        return dict(kind=change["kind"], remove=list(change["remove"]), add=added,
                    decision=dict(look_index=look["look_index"], t_s=t_s, block=change["block"],
                                  field=self.table["when"][change["block"]][0]["field"], object=change.get("object")),
                    crossing=dict(before=state["last"], after=dict(look)))
