"""Branch perturbation members off the control at hour h (opt-in).

``[ensemble] branch_at_hours = h`` runs member 0, the control, unperturbed
from the initial time and keeps its ordinary checkpoint at ``t0 + h``.
Every other member restores that checkpoint, applies its own seeded
perturbation to the restored (advanced) state and runs from ``h`` to the
end.  Members share one prepared source, so the boundary trajectory after
``h`` is the control's.  The cost is about ``C + (N - 1) C (T - h) / T``
against ``N C`` for the full ensemble.

In a nest tree every domain is restored from the control's checkpoint set and
takes the member's perturbation at ``h``. Only nests that are fixed and present
from the initial time are admitted.

Before ``h`` only the control exists: the collector publishes no ensemble
statistics for those output times (their frames are retired as
``unavailable`` with :data:`SUPPRESSED_REASON`), and the control's own
history keeps them.

The perturbation applied at ``h`` has its own replay descriptor
(:func:`branch_descriptor`): the ordinary surface-state rule "does not
reapply initial perturbations to an advanced domain" still holds for every
other path, and a branched member replays only from the recorded parent
checkpoint, its seed and that descriptor.

Absent ``branch_at_hours`` nothing here runs.  Shared spin-up (B2) is the
same plumbing with a short ``h``; only the perturbation kinds accepted at
``h`` (:data:`BRANCH_PERTURBATIONS`) would grow.
"""
from __future__ import annotations

from datetime import timedelta
import math
import os
from pathlib import Path
import re
import shutil
import threading

CONTRACT = "gpuwm-ensemble-branch.v1"
#: Perturbation kinds whose consumer can act on a restored, advanced state.
BRANCH_PERTURBATIONS = ("surface-state",)
SUPPRESSED_REASON = ("before branch_at_hours only the control member ran; ensemble statistics "
                     "are suppressed (the control's own history holds these times)")
_INSTANT = re.compile(r"^gpuwmrst_d[0-9]+_(?P<instant>.+\.npz)$")


def validate_branch_hours(value):
    """A positive finite number of hours, as a float."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"[ensemble] branch_at_hours must be a positive number of hours, got {value!r}")
    return float(value)


def branch_seconds(hours):
    # Rounded to the microsecond so 0.5 h and 1/120 h name whole clock ticks.
    return round(float(hours) * 3600.0, 6)


def validate_branch_experiment(hours, experiment):
    """Refuse a branch time the control cannot checkpoint, by name."""
    seconds = branch_seconds(hours)
    run_seconds = float(experiment.run_seconds)
    if not seconds < run_seconds:
        raise ValueError(f"[ensemble] branch_at_hours = {hours:g} is not before the end of the "
                         f"{run_seconds / 3600:g} h forecast; branched members would not run")
    interval = float(getattr(experiment, "restart_interval_s", 0) or 0)
    if interval <= 0:
        raise ValueError("[ensemble] branch_at_hours restores members from the control's checkpoint at "
                         "that hour, and [experiment] restart_interval_s is 0, so the control writes none. "
                         "Next: set restart_interval_s to a divisor of the branch time (woof domain writes 3600)")
    ratio = seconds / interval
    if abs(ratio - round(ratio)) > 1e-9:
        raise ValueError(f"[ensemble] branch_at_hours = {hours:g} h is not a multiple of "
                         f"restart_interval_s = {interval:g} s, so the control writes no checkpoint at "
                         "the branch time. Next: choose a multiple, or a restart interval that divides it")
    _refuse_unbranchable_nests(experiment)
    return seconds


def _refuse_unbranchable_nests(experiment):
    """Nests that are fixed and present from the initial time branch; refuse the rest by name.

    Every such nest is in the control's checkpoint at h and takes the member's
    perturbation there, as its parent does. A domain that appears later, moves
    or steps a partial column has no branch rule yet.
    """
    domains = tuple(getattr(experiment, "domains", ()) or ())
    if len(domains) < 2:
        return
    reasons = []
    for domain in domains:
        grid = getattr(domain, "grid_id", "?")
        start = getattr(domain, "start_time", None)
        if start is not None and start != experiment.start_time:
            reasons.append(f"d{grid} starts after the initial time")
        if getattr(domain, "spawn", None) is not None:
            reasons.append(f"d{grid} is spawned during the run")
        if getattr(domain, "follow", None) is not None:
            reasons.append(f"d{grid} follows a storm")
        if getattr(domain, "partial_nest", None) is not None:
            reasons.append(f"d{grid} is a partial-depth nest")
    relocation = getattr(experiment, "relocation", None)
    if (relocation is not None and getattr(relocation, "enabled", False)
            and (getattr(relocation, "follow", None) is not None or getattr(relocation, "moves", None))):
        reasons.append("[relocation] moves a nest")
    if reasons:
        raise ValueError("[ensemble] branch_at_hours branches nests that are fixed and present from the "
                         "initial time; " + "; ".join(reasons))


def branch_descriptor(descriptor, *, hours, control_member_id, parent):
    """The replay descriptor of a perturbation applied to a restored state at h.

    It wraps (never edits) the ordinary t0 descriptor, so a t0 replay and a
    branched replay can never be mistaken for one another.
    """
    return {"contract": CONTRACT, "applied_at_hours": float(hours),
            "applied_at_seconds": branch_seconds(hours),
            "control_member_id": int(control_member_id),
            "parent_checkpoint": dict(parent),
            "perturbation": dict(descriptor),
            "rule": "applied once to the control's restored state at h, before the member's first step; "
                    "the t0 perturbation is not applied"}


class BranchPlan:
    """One run's control checkpoint at h and the members waiting on it."""

    def __init__(self, request, experiment, *, member_order, root):
        self.hours = request.branch_at_hours
        self.seconds = validate_branch_experiment(self.hours, experiment)
        self.member_order = tuple(member_order)
        self.control = self.member_order[0]
        self.branched = self.member_order[1:]
        self.valid_time = experiment.start_time + timedelta(seconds=self.seconds)
        self.root = Path(root) / "branch-parent"
        self.ready = threading.Event()
        self.failure = None
        self.parent = None
        self.applied = {}
        self.lock = threading.Lock()

    def is_branched(self, member):
        return member in self.branched

    # -- one interface for the session, shared with BranchTree --------------
    def controls(self, member):
        """Whether ``member`` writes a checkpoint other members branch from."""
        return member == self.control

    def progress_for(self, member, callback):
        """``member``'s progress callback with this plan's checkpoint keeping or restore hiding."""
        if member == self.control:
            return self.control_progress(callback)
        return self.branched_progress(callback, member)

    def wait_for_parent(self, member, control=None):
        return self.wait_parent(control)

    def member_finished(self, member, error=None):
        if member == self.control:
            self.control_finished(error)

    def instant(self):
        return self.valid_time.strftime("%Y-%m-%d_%H_%M_%S")

    def at_branch(self, name):
        """Whether a checkpoint file name is a set written at the branch time.

        The writer names a set ``gpuwmrst_dNN_<instant>.npz`` where the
        instant is the valid time, optionally followed by ``__<generation>``.
        """
        match = _INSTANT.match(name)
        if match is None:
            return None
        instant = match.group("instant")
        stamp = self.instant()
        if instant == stamp + ".npz" or instant.startswith(stamp + "__"):
            return instant
        return None

    # -- control side -----------------------------------------------------
    def control_progress(self, callback):
        """Wrap the control's progress: keep its checkpoint at h for the branches."""
        def observe(event):
            checkpoint = event.get("last_checkpoint")
            if checkpoint is not None and not self.ready.is_set():
                self._maybe_keep(Path(checkpoint))
            return event
        return _Progress(callback, observe)

    def _maybe_keep(self, checkpoint):
        instant = self.at_branch(checkpoint.name)
        if instant is None:
            return
        from woof.bridge_assets import sha256_file
        with self.lock:
            if self.ready.is_set():
                return
            self.root.mkdir(parents=True, exist_ok=True)
            files = []
            sources = sorted(checkpoint.parent.glob(f"gpuwmrst_d*_{instant}"))
            if checkpoint.name not in {source.name for source in sources}:
                # Leave ready unset: control_finished then names the miss.
                return
            for source in sources:
                target = self.root / source.name
                # A file left by an earlier run into the same directory is
                # not this control's parent: replace it.
                target.unlink(missing_ok=True)
                try:
                    # A hard link survives the control's own checkpoint
                    # retention; a copy is the fallback across devices.
                    os.link(source, target)
                except OSError:
                    shutil.copy2(source, target)
                files.append({"path": target.name, "sha256": sha256_file(target),
                              "bytes": target.stat().st_size})
            self.parent = {"member_id": self.control, "valid_time": self.valid_time.isoformat(),
                           "directory": self.root.name,
                           "checkpoint": self.root.name + "/" + checkpoint.name, "files": files}
            self.ready.set()

    def control_finished(self, error=None):
        """Release waiting members if the control ends without the checkpoint."""
        if self.ready.is_set():
            return
        self.failure = (f"the control member {self.control} " +
            ("failed" if error is not None else "finished") +
            f" without a checkpoint at branch_at_hours = {self.hours:g}" +
            ("" if error is None else f": {type(error).__name__}: {error}"))
        self.ready.set()

    # -- branched side ----------------------------------------------------
    def branched_progress(self, callback, member=None):
        """Hide the restored parent from a branch's checkpoint bookkeeping.

        After restore the runner reports the parent it restored as its last
        checkpoint. That set is the control's, under ``branch-parent/``, not
        this member's own, so the restart roster must not bind it to the
        branch ("checkpoint is outside every original ensemble member
        directory", first Metal run). The member's own checkpoints after h
        pass through unchanged. A branch that steps past h without its
        perturbation (a runner without the post-restore seam) is stopped at
        its first step rather than after its whole forecast.
        """
        parent = self.root.resolve()
        def observe(event):
            elapsed = event.get("model_elapsed_seconds")
            if (member is not None and elapsed is not None and float(elapsed) > self.seconds + 1e-6
                    and member not in self.applied):
                self.require_applied(member)
            checkpoint = event.get("last_checkpoint")
            if checkpoint is not None and Path(checkpoint).resolve().parent == parent:
                return dict(event, last_checkpoint=None)
            return event
        return _Progress(callback, observe)

    def wait_parent(self, control=None, poll=1.0):
        while not self.ready.wait(poll):
            if control is not None:
                check = getattr(control, "check", None) or getattr(control, "raise_if_stopped", None)
                if callable(check):
                    check()
        if self.failure is not None:
            raise RuntimeError(self.failure)
        return self.root / self.parent["checkpoint"].split("/", 1)[1]

    def restored_callback(self, member, *, perturbation, seed, record, array_module=None):
        """Apply member ``member``'s perturbation to its restored state at h."""
        from woof.ensemble.surface_recipe import _apply_to_domain, realize_surface_recipe
        from woof.ensemble.tiled_start import carrier_store
        def apply(*, model, restart_info=None):
            if member in self.applied:
                # Once only: a later restore from the member's own
                # checkpoint resumes the branch, it does not branch again.
                return
            nodes = [(getattr(node.cfg, "grid_id", None), node) for node in model.walk_parent_first()
                     if node.state is not None and getattr(node, "_started", True)]
            domains = []
            realization = None
            for domain_id, node in nodes:
                state = node.state
                # A tiled or split domain is perturbed in its carrier store:
                # the state beside the store is a tile template whose surface
                # arrays no restore writes. Its clock is read off the node.
                store = carrier_store(state, model=model, domain_id=domain_id)
                elapsed = float(node.clock.elapsed_seconds if store is not None
                                else getattr(state, "elapsed_seconds", 0.0))
                if abs(elapsed - self.seconds) > 1e-6:
                    raise ValueError(f"branched member {member} restored model time {elapsed:g} s, "
                                     f"not the branch time {self.seconds:g} s")
                if realization is None:
                    realization = realize_surface_recipe(perturbation, seed=seed, array_module=array_module)
                receipt = _apply_to_domain(state, store=store, value=perturbation, member_id=member,
                    seed=seed, domain_id=domain_id, array_module=array_module, realization=realization,
                    at_checkpoint_branch=True)
                receipt = dict(receipt, phase="restored control checkpoint at branch_at_hours, before the first branch step")
                domains.append(receipt)
            from woof.ensemble.surface_recipe import surface_recipe_descriptor
            row = {**branch_descriptor(surface_recipe_descriptor(perturbation, seed=seed),
                                       hours=self.hours, control_member_id=self.control, parent=self.parent),
                   "member_id": member, "seed": seed, "domains": domains}
            with self.lock:
                self.applied[member] = row
            record(row)
        return apply

    def require_applied(self, member):
        if self.is_branched(member) and member not in self.applied:
            raise RuntimeError(f"branched member {member} completed without its perturbation at h: "
                               "this runner has no post-restore branch seam")

    def suppress_control_only_frames(self, collector):
        """Retire pending frames at or before h that only the control filled.

        Called before the collector's own end-of-run accounting, which would
        otherwise call them incomplete rosters and refuse the run. Frames a
        branched member also filled are left to the ordinary roster rules.
        """
        valid = self.valid_time.strftime("%Y-%m-%d_%H:%M:%S")
        suppressed = []
        spools = getattr(collector, "spools", None)
        if spools is None:
            inner = getattr(collector, "collector", None) or getattr(collector, "inner", None)
            spools = getattr(inner, "spools", None)
        if spools is None:
            raise RuntimeError("[ensemble] branch_at_hours cannot find the product collector's spools "
                               "to suppress the frames before h")
        for spool in list(spools.values()):
            with spool._lock:
                rows = [(key, frame) for key, frame in spool.frames.items()]
            for key, frame in rows:
                if (frame["status"] == "pending" and str(key) <= valid
                        and list(frame["members_received"]) == [self.control]):
                    spool.retire_pending_frame(key, reason=SUPPRESSED_REASON, status="unavailable")
                    suppressed.append({"domain": getattr(spool, "domain", None), "valid_time": str(key)})
        self.suppressed = suppressed
        return suppressed

    def receipt(self):
        return {"contract": CONTRACT, "branch_at_hours": self.hours, "branch_seconds": self.seconds,
                "branch_valid_time": self.valid_time.isoformat(),
                "control_member_id": self.control, "control_perturbation": None,
                "branched_member_ids": list(self.branched),
                "branched_members_applied": sorted(self.applied),
                "parent_checkpoint": self.parent,
                "boundary_after_branch": "the control's prepared boundary trajectory (one shared source)",
                "statistics_before_branch": {"policy": "suppressed", "reason": SUPPRESSED_REASON,
                    "frames": list(getattr(self, "suppressed", ()))},
                "cost_model": "C + (N-1) C (T-h)/T against N C for the full ensemble"}


class _Progress:
    """A progress callback seen through ``observe``; every other attribute is the wrapped one's."""

    def __init__(self, callback, observe):
        self.callback, self._observe = callback, observe

    def __call__(self, **event):
        event = self._observe(event)
        return None if self.callback is None else self.callback(**event)

    def __getattr__(self, name):
        if self.__dict__.get("callback") is None:
            raise AttributeError(name)
        return getattr(self.callback, name)


class BranchGroup(BranchPlan):
    """One parent and the children it spawns at one branch time of a tree: a :class:`BranchPlan` of its own."""

    def __init__(self, *, parent, children, hours, root):
        self.hours = float(hours)
        self.seconds = branch_seconds(hours)
        self.member_order = (parent, *children)
        self.control, self.branched = parent, tuple(children)
        self.valid_time = None
        self.root = Path(root)
        self.ready = threading.Event()
        self.failure = None
        self.parent = None
        self.applied = {}
        self.lock = threading.Lock()


class BranchTree:
    """``branch_at_hours = [h1, h2, ...]`` with a fan-out each (:mod:`woof.ensemble.branch_tree`).

    Every (parent, branch time) is a :class:`BranchGroup`: the parent keeps its checkpoint at that time and the
    children it spawns wait for it, restore it and take their perturbation. A member that is itself a child keeps the
    checkpoints of the later times. Frames before the last branch time that not every member filled are suppressed.
    """

    def __init__(self, request, experiment, *, member_order, root):
        from woof.ensemble import branch_tree
        self.hours = [float(h) for h in request.branch_at_hours]
        self.fanout = [int(k) for k in request.branch_fanout]
        self.seconds_list = [validate_branch_experiment(h, experiment) for h in self.hours]
        self.member_order = tuple(member_order)
        self.control = self.member_order[0]
        self.branched = self.member_order[1:]
        self.nodes = branch_tree.tree(self.fanout)
        self.valid_times = [experiment.start_time + timedelta(seconds=s) for s in self.seconds_list]
        self.root = Path(root) / "branch-parent"
        self.groups, self.group_of, self.level_of = {}, {}, {}
        for node in self.nodes[1:]:
            parent = self.member_order[node.parent]
            self.level_of[self.member_order[node.index]] = node.level
        for level in range(1, len(self.hours) + 1):
            for node in self.nodes:
                kids = [self.member_order[n.index] for n in self.nodes if n.parent == node.index and n.level == level]
                if not kids:
                    continue
                parent = self.member_order[node.index]
                group = BranchGroup(parent=parent, children=kids, hours=self.hours[level - 1],
                                    root=self.root / f"m{parent}-l{level}")
                group.valid_time = self.valid_times[level - 1]
                group.root = self.root / f"m{parent}-l{level}"
                self.groups[(parent, level)] = group
                for kid in kids:
                    self.group_of[kid] = group
        self.suppressed = []

    def is_branched(self, member):
        return member in self.group_of

    def controls(self, member):
        return any(parent == member for parent, _ in self.groups)

    def _controlled(self, member):
        return [g for (parent, _), g in sorted(self.groups.items(), key=lambda i: i[0][1]) if parent == member]

    def progress_for(self, member, callback):
        wrapped = callback
        if member in self.group_of:
            wrapped = self.group_of[member].branched_progress(wrapped, member)
        for group in self._controlled(member):
            wrapped = group.control_progress(wrapped)
        return wrapped

    def wait_for_parent(self, member, control=None):
        return self.group_of[member].wait_parent(control)

    def member_finished(self, member, error=None):
        for group in self._controlled(member):
            group.control_finished(error)

    def restored_callback(self, member, *, perturbation, seed, record, array_module=None):
        return self.group_of[member].restored_callback(member, perturbation=perturbation, seed=seed, record=record,
                                                       array_module=array_module)

    def control_finished(self, error=None):
        """Release every waiting child: the run ends before some parent kept its checkpoint."""
        for group in self.groups.values():
            group.control_finished(error)

    def require_applied(self, member):
        if member in self.group_of:
            self.group_of[member].require_applied(member)

    def suppress_control_only_frames(self, collector):
        """Retire pending frames at or before the last branch time that some member never filled."""
        valid = self.valid_times[-1].strftime("%Y-%m-%d_%H:%M:%S")
        everyone = set(self.member_order)
        spools = getattr(collector, "spools", None)
        if spools is None:
            inner = getattr(collector, "collector", None) or getattr(collector, "inner", None)
            spools = getattr(inner, "spools", None)
        if spools is None:
            raise RuntimeError("[ensemble] branch_at_hours cannot find the product collector's spools "
                               "to suppress the frames before the last branch time")
        suppressed = []
        for spool in list(spools.values()):
            with spool._lock:
                rows = list(spool.frames.items())
            for key, frame in rows:
                if frame["status"] == "pending" and str(key) <= valid and set(frame["members_received"]) < everyone:
                    spool.retire_pending_frame(key, reason=SUPPRESSED_REASON, status="unavailable")
                    suppressed.append({"domain": getattr(spool, "domain", None), "valid_time": str(key)})
        self.suppressed = suppressed
        return suppressed

    def receipt(self):
        from woof.ensemble import branch_tree
        epochs = branch_tree.epoch_weights(self.nodes, self.fanout)
        return {"contract": CONTRACT, "branch_at_hours": self.hours, "branch_fanout": self.fanout,
                "branch_seconds": self.seconds_list, "control_member_id": self.control, "control_perturbation": None,
                "branched_member_ids": list(self.branched),
                "branched_members_applied": sorted(m for g in self.groups.values() for m in g.applied),
                "tree": [{"member_id": self.member_order[n.index], "parent_member_id":
                          None if n.parent is None else self.member_order[n.parent], "level": n.level}
                         for n in self.nodes],
                "parent_checkpoints": {f"m{parent}-l{level}": group.parent for (parent, level), group in
                                       sorted(self.groups.items())},
                "boundary_after_branch": "the control's prepared boundary trajectory (one shared source)",
                "statistics_before_branch": {"policy": "suppressed", "reason": SUPPRESSED_REASON,
                                             "frames": list(self.suppressed)},
                "member_masses_by_epoch": [{str(self.member_order[i]): m for i, m in e.items()} for e in epochs],
                "cost_model": "C + sum over branched members of C (T-h)/T against N C for the full ensemble"}
