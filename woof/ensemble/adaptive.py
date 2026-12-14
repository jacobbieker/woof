"""Adaptive member count: plan N_max members, stop dispatching waves early.

``[ensemble.adaptive]`` is opt-in. Without it nothing here runs and every
ensemble keeps its plan, packing and products. With it the session plans the
roster for ``members`` (N_max), runs it in waves of whole members in roster
order, and after each wave evaluates a stop rule fixed before the run (it is
recorded in the request and the manifest) on the member diagnostics the
product spool already holds. Once the rule holds no further wave starts, and
the collector publishes the products of the completed prefix.

Why a prefix is a valid smaller ensemble: seeded members draw their
perturbations from ``member_seed(base_seed, member)`` alone, with no
dependence on the member count, so members 0..N-1 of an N_max roster are the
members of a plain N-member ensemble with the same seed. Rosters whose
members are not exchangeable draws (named arms, weighted or multi-source
trajectories, WoFS ladders, lineage records) are refused: a prefix of them is
a different, biased design rather than a smaller sample of the same one.

Why waves are barriers: the rule must see exactly the members 0..N-1 at
every check, so a decision never depends on which card finished first. The
packing inside a wave is unchanged (cards still refill their own queues).

The rule (all statistics over every output frame and domain; a frame's value
is its worst over the domain, and the rule takes the worst frame):

* ``exceedance``: standard error sqrt(p(1-p)/N) of the probability that
  ``field`` (one of the product fields, e.g. ``rain_total``) passes
  ``threshold`` (``comparison`` ge/gt/le/lt, default ge), reduced over grid
  points with ``reduce`` = "max" (default) or "mean", at most ``se_max``.
* ``mean_change_max`` / ``spread_change_max``: per field, the domain RMS of
  the change in ensemble mean / spread (ddof 1) between N - check_every and
  N members, at most the field's tolerance (in the field's product units).

``combine`` = "all" (default) needs every listed criterion to hold; "any"
needs one. A check before ``min_members`` never happens: the first wave is
``min_members`` members, then ``check_every`` members per wave.
"""
from __future__ import annotations

import math
from operator import index

import numpy as np

SCHEMA = "woof-ensemble-adaptive-members.v1"
KEYS = ("min_members", "check_every", "combine", "exceedance",
        "mean_change_max", "spread_change_max")
EXCEEDANCE_KEYS = ("field", "threshold", "comparison", "se_max", "reduce")
DEFAULT_CHECK_EVERY = 2

#: Recipes whose members are seeded draws of one design.
PREFIX_VALID_RECIPES = (None, "surface-state")


def _fields():
    from woof.ensemble.batch_products import DEFAULT_THRESHOLDS
    return tuple(DEFAULT_THRESHOLDS)


def _positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"[ensemble.adaptive] {name} must be a positive integer")
    return index(value)


def _tolerance(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError(f"[ensemble.adaptive] {name} must be a finite nonnegative number")
    return float(value)


def _field_tolerances(value, name):
    if value is None:
        return None
    if not isinstance(value, dict) or not value:
        raise ValueError(f"[ensemble.adaptive] {name} is a table of product field = tolerance, "
                         f"for example {{ temperature2 = 0.1 }}")
    unknown = sorted(set(value) - set(_fields()))
    if unknown:
        raise ValueError(f"[ensemble.adaptive] {name} names unknown product fields {unknown}; "
                         f"choose from {list(_fields())}")
    return {str(field): _tolerance(tol, f"{name}.{field}") for field, tol in sorted(value.items())}


def validate(value, *, members):
    """The normalized rule table, or a refusal naming the key at fault."""
    if not isinstance(value, dict):
        raise ValueError("[ensemble.adaptive] must be a table")
    unknown = sorted(set(value) - set(KEYS))
    if unknown:
        raise ValueError(f"unknown [ensemble.adaptive] keys {unknown}; the table takes {list(KEYS)}")
    if "min_members" not in value:
        raise ValueError("[ensemble.adaptive] needs min_members, the smallest ensemble the rule may stop at")
    minimum = _positive_int(value["min_members"], "min_members")
    if minimum < 2:
        raise ValueError("[ensemble.adaptive] min_members must be at least 2: one member has no spread")
    if minimum > members:
        raise ValueError(f"[ensemble.adaptive] min_members {minimum} exceeds members = {members} (N_max)")
    step = _positive_int(value.get("check_every", DEFAULT_CHECK_EVERY), "check_every")
    combine = value.get("combine", "all")
    if combine not in ("all", "any"):
        raise ValueError('[ensemble.adaptive] combine must be "all" or "any"')
    rule = {"min_members": minimum, "check_every": step, "combine": combine}
    exceedance = value.get("exceedance")
    if exceedance is not None:
        if not isinstance(exceedance, dict):
            raise ValueError("[ensemble.adaptive] exceedance is a table with field, threshold and se_max")
        unknown = sorted(set(exceedance) - set(EXCEEDANCE_KEYS))
        if unknown or not {"field", "threshold", "se_max"} <= set(exceedance):
            raise ValueError(f"[ensemble.adaptive] exceedance takes {list(EXCEEDANCE_KEYS)} "
                             "and needs field, threshold and se_max")
        if exceedance["field"] not in _fields():
            raise ValueError(f"[ensemble.adaptive] exceedance field {exceedance['field']!r} is not a "
                             f"product field; choose from {list(_fields())}")
        threshold = exceedance["threshold"]
        if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not math.isfinite(threshold):
            raise ValueError("[ensemble.adaptive] exceedance threshold must be a finite number")
        comparison = exceedance.get("comparison", "ge")
        if comparison not in ("ge", "gt", "le", "lt"):
            raise ValueError("[ensemble.adaptive] exceedance comparison must be ge, gt, le or lt")
        reduce = exceedance.get("reduce", "max")
        if reduce not in ("max", "mean"):
            raise ValueError('[ensemble.adaptive] exceedance reduce must be "max" or "mean"')
        rule["exceedance"] = {"field": exceedance["field"], "threshold": float(threshold),
            "comparison": comparison, "se_max": _tolerance(exceedance["se_max"], "exceedance.se_max"),
            "reduce": reduce}
    for name in ("mean_change_max", "spread_change_max"):
        tolerances = _field_tolerances(value.get(name), name)
        if tolerances is not None:
            rule[name] = tolerances
    if not any(name in rule for name in ("exceedance", "mean_change_max", "spread_change_max")):
        raise ValueError("[ensemble.adaptive] needs a stop rule: exceedance, mean_change_max "
                         "and/or spread_change_max")
    return rule


#: Lineage keys that may differ between exchangeable members: the member slot,
#: its seed and the labels derived from them.
_PER_MEMBER_LINEAGE = frozenset({"member", "seed", "label", "noise_seed", "noise_vector_id", "noise_id"})


def _exchangeable_provenance(rows):
    """True when lineage rows differ only by member slot and seed.

    The recipe door attaches a lineage record to every member of a plain
    seeded roster after its fetches (one source, one cycle, one family at mass
    1.0).  Those rows keep the roster exchangeable; rows that name distinct
    sources, cycles, families or physics arms do not.
    """
    def identity(row):
        if not isinstance(row, dict):
            return repr(row)
        kept = {key: value for key, value in row.items() if key not in _PER_MEMBER_LINEAGE}
        recipe = kept.get("perturbation_recipe")
        if isinstance(recipe, dict):
            kept["perturbation_recipe"] = {key: value for key, value in recipe.items() if key != "seed"}
        return repr(sorted(kept.items()))
    return len({identity(row) for row in rows}) <= 1


def refuse_request(request):
    """Rosters whose prefix is not the plain smaller ensemble are refused."""
    if request.recipe not in PREFIX_VALID_RECIPES:
        raise ValueError(f'[ensemble.adaptive] needs seeded, exchangeable members; recipe = '
                         f'"{request.recipe}" members are distinct sources or named arms, so stopping '
                         "early would keep a biased subset rather than a smaller ensemble")
    for name in ("trajectories", "member_variants", "sources", "member_fetches"):
        if getattr(request, name):
            raise ValueError(f"[ensemble.adaptive] cannot stop a roster that lists {name}: "
                             "its members are not exchangeable seeded draws")
    if request.provenance and not _exchangeable_provenance(request.provenance):
        raise ValueError("[ensemble.adaptive] cannot stop a roster whose provenance names "
                         "different sources, cycles, families or physics arms: its members "
                         "are not exchangeable seeded draws")
    # The door's own lineage carries one family at mass 1.0, which a prefix keeps.
    if request.family_weights and not (request.provenance and len(request.family_weights) == 1):
        raise ValueError("[ensemble.adaptive] cannot stop a weighted roster: a prefix would "
                         "change the member probability masses")
    if request.cyclone_products is not None:
        raise ValueError("[ensemble.adaptive] does not support every-step cyclone swaths")


def wave_sizes(members, rule):
    """Members per adaptive wave: min_members first, then check_every."""
    sizes = [rule["min_members"]]
    while sum(sizes) < members:
        sizes.append(min(rule["check_every"], members - sum(sizes)))
    return tuple(sizes)


def _passes(values, threshold, comparison):
    return {"ge": values >= threshold, "gt": values > threshold,
            "le": values <= threshold, "lt": values < threshold}[comparison]


class _Accumulator:
    """Running mean/spread/exceedance in roster order (deterministic Welford)."""

    def __init__(self):
        self.count = 0
        self.mean = self.m2 = self.hits = None

    def add(self, plane, exceed=None):
        plane = np.asarray(plane, np.float64)
        if self.mean is None:
            self.mean = np.zeros_like(plane)
            self.m2 = np.zeros_like(plane)
            self.hits = np.zeros_like(plane)
        self.count += 1
        delta = plane - self.mean
        self.mean = self.mean + delta / self.count
        self.m2 = self.m2 + delta * (plane - self.mean)
        if exceed is not None:
            self.hits = self.hits + exceed

    def snapshot(self):
        spread = (np.sqrt(self.m2 / (self.count - 1)) if self.count > 1 else None)
        return {"count": self.count, "mean": self.mean.copy(),
                "spread": None if spread is None else spread.copy(), "hits": self.hits.copy()}


def _rms(values):
    values = values[np.isfinite(values)]
    return float(np.sqrt(np.mean(values * values))) if values.size else None


def _member_planes(spool, valid, field, members):
    """(member, plane) for each wanted member present in the frame, roster order."""
    from woof import netcdf_bridge
    with spool._lock:
        frame = spool.frames.get(valid)
        if frame is None or field not in frame["available_fields"]:
            return None
        packs = [(pack["path"], tuple(pack["member_ids"])) for pack in frame["packs"]]
    wanted, planes = set(members), {}
    for path, ids in packs:
        if not wanted & set(ids):
            continue
        with netcdf_bridge.Dataset(path) as reader:
            data = np.asarray(reader.variables[field][:])
        for position, member in enumerate(ids):
            if member in wanted:
                planes[member] = data[position]
    if set(planes) != wanted:
        return None
    return [(member, planes[member]) for member in members]


def _frame_statistics(spool, valid, field, members, previous, exceedance=None):
    planes = _member_planes(spool, valid, field, members)
    if planes is None:
        return None
    accumulator, earlier = _Accumulator(), None
    for position, (_, plane) in enumerate(planes, start=1):
        exceed = None
        if exceedance is not None:
            exceed = _passes(np.asarray(plane, np.float64), exceedance["threshold"],
                             exceedance["comparison"]).astype(np.float64)
        accumulator.add(plane, exceed)
        if position == previous:
            earlier = accumulator.snapshot()
    return accumulator.snapshot(), earlier


def evaluate(collector, member_order, members_done, rule):
    """One check: criterion values for the prefix of ``members_done`` members."""
    members = tuple(member_order[:members_done])
    previous = members_done - rule["check_every"]
    spools = list(getattr(collector, "spools", {}).values())
    frames = [(spool, valid) for spool in spools for valid in sorted(spool.frames)]
    criteria = []

    def record(kind, field, value, tolerance, reason=None, frames_used=0):
        holds = value is not None and value <= tolerance
        criteria.append({"criterion": kind, "field": field, "value": value, "tolerance": tolerance,
                         "holds": bool(holds), "frames": frames_used,
                         **({} if reason is None or holds else {"reason": reason})})

    exceedance = rule.get("exceedance")
    if exceedance is not None:
        worst, used = None, 0
        for spool, valid in frames:
            stats = _frame_statistics(spool, valid, exceedance["field"], members, None, exceedance)
            if stats is None:
                continue
            current = stats[0]
            p = current["hits"] / current["count"]
            se = np.sqrt(p * (1.0 - p) / current["count"])
            se = se[np.isfinite(se)]
            if not se.size:
                continue
            value = float(se.max() if exceedance["reduce"] == "max" else se.mean())
            worst = value if worst is None else max(worst, value)
            used += 1
        record("exceedance_standard_error", exceedance["field"], worst, exceedance["se_max"],
               reason="no output frame carried this field for every member", frames_used=used)
    for kind, key, minimum in (("ensemble_mean_change", "mean_change_max", 1),
                               ("ensemble_spread_change", "spread_change_max", 2)):
        for field, tolerance in rule.get(key, {}).items():
            if previous < minimum:
                record(kind, field, None, tolerance,
                       reason=f"comparing against {previous} members needs at least {minimum}")
                continue
            worst, used = None, 0
            for spool, valid in frames:
                stats = _frame_statistics(spool, valid, field, members, previous)
                if stats is None or stats[1] is None:
                    continue
                current, earlier = stats
                name = "mean" if key == "mean_change_max" else "spread"
                value = _rms(current[name] - earlier[name])
                if value is None:
                    continue
                worst = value if worst is None else max(worst, value)
                used += 1
            record(kind, field, worst, tolerance,
                   reason="no output frame carried this field for every member", frames_used=used)
    holds = (all if rule["combine"] == "all" else any)(row["holds"] for row in criteria)
    return {"members": members_done, "compared_with_members": previous if previous >= 1 else None,
            "criteria": criteria, "rule_holds": bool(holds)}


class AdaptiveMembers:
    """The run's adaptive state: plan, checks and the final receipt."""

    def __init__(self, request):
        self.rule = dict(request.adaptive)
        self.n_max = request.members
        self.sizes = wave_sizes(self.n_max, self.rule)
        self.checks = []
        self.n_used = None
        self.stopped_early = False

    def check(self, collector, member_order, members_done):
        """Evaluate after a wave; True stops further waves."""
        if members_done >= self.n_max:
            # The whole roster has submitted, so its frames are complete and
            # the collector reduces them (consuming the member packs) as they
            # land.  There is nothing left to decide and no pack to read.
            row = {"members": members_done, "compared_with_members": None, "criteria": [],
                   "rule_holds": None, "decision": "budget_exhausted",
                   "reason": "the planned roster ran in full; its frames were reduced as they completed"}
            self.checks.append(row)
            self.n_used, self.stopped_early = members_done, False
            return True
        row = evaluate(collector, member_order, members_done, self.rule)
        if row["rule_holds"]:
            row["decision"] = "stop"
        else:
            row["decision"] = "continue"
        self.checks.append(row)
        if row["decision"] != "continue":
            self.n_used = members_done
            self.stopped_early = members_done < self.n_max
            return True
        return False

    def receipt(self, member_order=None):
        done = self.n_used
        return {"schema": SCHEMA, "n_max": self.n_max, "n_used": done,
                "stopped_early": self.stopped_early, "rule": dict(self.rule),
                "wave_members": list(self.sizes),
                "statistic_policy": ("each criterion takes its worst output frame and domain; "
                    "exceedance reduces its standard error over grid points by the rule's reduce; "
                    "mean/spread change is the domain RMS between N - check_every and N members; "
                    "nonfinite points are ignored"),
                "route": "ordinary member waves; a wave starts only after the previous wave's check",
                "checks": list(self.checks),
                **({} if member_order is None or done is None else
                   {"members_used": list(member_order[:done]),
                    "members_not_dispatched": list(member_order[done:])})}


__all__ = ["SCHEMA", "AdaptiveMembers", "evaluate", "refuse_request", "validate", "wave_sizes"]
