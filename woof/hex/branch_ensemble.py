"""Hex ensembles branched off a control: ``--members N --branch-at-hours h``.

Member 0, the control, runs unperturbed to the end and writes its checkpoint at hour h. Members 1..N-1 restore that
checkpoint, take their own seeded perturbation and run from h to the end, so the cost is C + (N-1) C (T-h)/T against
N C. Before h only the control exists; ensemble statistics for those frames are suppressed, as on the WRF route
(``woof.ensemble.branching.SUPPRESSED_REASON``).

Perturbation kinds at h (``--branch-perturbation``):
  reseed        new stochastic-physics keys from h; the pattern state at h is the control's.
  random-field  a smooth Gaussian increment of theta (K) and qv (fraction), amplitude per variable, drawn from the
                child's key; the stochastic keys stay the control's, so zero amplitude is the control's words.

Each child's key is :func:`woof.ensemble.seeds.branch_key` of the control's lineage label, the branch time, the child
index and the kind; the key is recorded in its lineage row (``gpuwm-member-provenance.v2`` ``branch_lineage``), so a
clone replays on its own. Runs on the MPAS suite route on one card.

Fixed branching is under-dispersive (spread-skill about 0.6); ``--branch-inflation`` scales a random-field increment.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import time
import threading

import numpy as np

from .errors import MpasPortError

CONTRACT = "gpuwm-hex.branch-ensemble/v2"
KINDS = ("reseed", "random-field")
VARIABLES = ("theta", "qv")
ENV = "WOOF_HEX_BRANCH_CHILD"
UNDERDISPERSION = ("branching off one control is under-dispersive: the spread-skill ratio is about 0.6, where 1 is "
                   "calibrated; read the spread as a lower bound, or scale a random-field increment with "
                   "--branch-inflation")
RADIUS_M = 6371220.0


class BranchRefusal(MpasPortError):
    pass


def suppressed_reason():
    from woof.ensemble.branching import SUPPRESSED_REASON
    return SUPPRESSED_REASON


def requested(args) -> bool:
    return getattr(args, "branch_at_hours", None) is not None


def add_branch_arguments(parser) -> None:
    parser.add_argument("--branch-at-hours", default=None, metavar="H[,H...]",
                        help="with --members N: member 0 runs unperturbed and writes its checkpoint at hour H; the "
                             "other N-1 members restore it, take their own seeded perturbation and run on, for "
                             "C + (N-1) C (T-H)/T instead of N C. Statistics before H are suppressed; one shared "
                             "start (a source with members, --lagged and per-member starts are refused). Several "
                             "hours make a branch tree (see --branch-fanout)")
    parser.add_argument("--branch-fanout", default=None, metavar="K[,K...]",
                        help="a branch tree: at each --branch-at-hours time every member alive spawns K-1 children "
                             "(K descendants each, itself included), each carrying 1/K of its parent's weight; one K "
                             "per hour, and --members is their product (default: one hour, K = --members)")
    parser.add_argument("--branch-perturbation", choices=KINDS, default="reseed",
                        help="at H: reseed (new stochastic-physics keys from H, the default) or random-field (a "
                             "smooth Gaussian increment of --branch-amplitude)")
    parser.add_argument("--branch-amplitude", default=None, metavar="VAR=X[,VAR=X]",
                        help="random-field amplitude per variable: theta in K, qv as a fraction (default theta=0.3)")
    parser.add_argument("--branch-length-km", type=float, default=500.0, metavar="KM",
                        help="random-field correlation length (default 500)")
    parser.add_argument("--branch-inflation", type=float, default=1.0, metavar="F",
                        help="random-field only: multiply the increment by F (default 1); fixed branching is "
                             "under-dispersive")


def unread_words(args):
    """Why a branch word given without its partner would be read by nothing, or None."""
    if requested(args):
        if not getattr(args, "members", None):
            return "--branch-at-hours branches members off a control; give --members N, the number of members"
        return None
    given = [flag for flag, name, default in (
        ("--branch-perturbation", "branch_perturbation", "reseed"), ("--branch-amplitude", "branch_amplitude", None),
        ("--branch-fanout", "branch_fanout", None),
        ("--branch-length-km", "branch_length_km", 500.0), ("--branch-inflation", "branch_inflation", 1.0))
        if getattr(args, name, default) != default]
    return f"{', '.join(given)} shape a branched ensemble; give --branch-at-hours H too" if given else None


def parse_amplitudes(text) -> dict:
    """``theta=0.3,qv=0.02`` as ``{"theta": 0.3, "qv": 0.02}``; names and non-negative finite numbers."""
    if text is None:
        return {"theta": 0.3}
    found = {}
    for part in str(text).split(","):
        name, separator, number = part.strip().partition("=")
        if not separator or name not in VARIABLES or name in found:
            raise BranchRefusal(f"--branch-amplitude takes distinct VAR=X entries with VAR one of "
                                f"{', '.join(VARIABLES)}, got {part.strip()!r}")
        try:
            value = float(number)
        except ValueError:
            value = math.nan
        if not math.isfinite(value) or value < 0:
            raise BranchRefusal(f"--branch-amplitude {name} must be a finite number of at least 0, got {number!r}")
        found[name] = value
    return found


def parse_count(spec) -> int:
    """``--members N`` under a branch: a count of at least 2, never a roster."""
    text = str(spec).strip()
    if not text.isdigit() or int(text) < 2:
        raise BranchRefusal(f"--branch-at-hours branches N-1 members off one control, so --members is a count of "
                            f"at least 2; {spec!r} is a roster (ranges, lists and source members each start from "
                            "their own state and are for woof ensemble)")
    return int(text)


def validate(args, *, run_hours, count) -> dict:
    """The branch settings of one run, or a refusal naming the setting."""
    from woof.ensemble import branch_tree
    try:
        hours = branch_tree.parse_list(args.branch_at_hours, float, "--branch-at-hours")
        fanout = ([count] if args.branch_fanout is None and len(hours) == 1
                  else branch_tree.parse_list(args.branch_fanout, int, "--branch-fanout")
                  if args.branch_fanout is not None else None)
        if fanout is None:
            raise ValueError(f"--branch-at-hours names {len(hours)} times; give --branch-fanout with one fan-out each")
        branch_tree.validate(hours, fanout, run_hours)
    except ValueError as error:
        raise BranchRefusal(str(error)) from None
    if branch_tree.members(fanout) != count:
        raise BranchRefusal(f"--branch-fanout {','.join(map(str, fanout))} makes {branch_tree.members(fanout)} members "
                            f"and --members is {count}")
    seconds = [round(h * 3600.0, 6) for h in hours]
    if any(x != int(x) for x in seconds):
        raise BranchRefusal("--branch-at-hours must be whole numbers of seconds")
    if getattr(args, "prepare_ahead", False):
        raise BranchRefusal("--prepare-ahead starts member forecasts before the others are prepared; a branched "
                            "ensemble runs its control first and takes no member queue. Leave it out")
    if str(getattr(args, "cards_per_member", "auto")) not in ("auto", "1"):
        raise BranchRefusal("--branch-at-hours runs each member on one card; --cards-per-member must be 1 or auto")
    kind = args.branch_perturbation
    given = {"--branch-amplitude": args.branch_amplitude is not None,
             "--branch-inflation": args.branch_inflation != 1.0,
             "--branch-length-km": args.branch_length_km != 500.0}
    if kind == "reseed" and any(given.values()):
        raise BranchRefusal(f"{', '.join(k for k, v in given.items() if v)} shape a random-field increment and "
                            "--branch-perturbation reseed has none; add --branch-perturbation random-field")
    inflation = float(args.branch_inflation)
    if not math.isfinite(inflation) or inflation < 0:
        raise BranchRefusal("--branch-inflation must be a finite number of at least 0")
    length = float(args.branch_length_km)
    if not math.isfinite(length) or length <= 0:
        raise BranchRefusal("--branch-length-km must be positive and finite")
    amplitude = parse_amplitudes(args.branch_amplitude) if kind == "random-field" else {}
    return {"contract": CONTRACT, "hours": hours, "seconds": seconds, "fanout": fanout, "kind": kind,
            "members": count, "amplitude": amplitude, "inflation": inflation, "length_m": length * 1000.0,
            "run_hours": float(run_hours)}


def control_provenance(member) -> dict:
    """The control's lineage row: the root every child key hashes."""
    from woof.ensemble.lineage import provenance_label
    row = {"schema": "gpuwm-member-provenance.v1", "member": 0, "source": member["provenance"]["source"],
           "cycle": str(member["provenance"]["source_cycle"]), "role": "control",
           "stochastic": member.get("stochastic")}
    row["label"] = provenance_label(row)
    return row


def child_rows(settings, members) -> list:
    """One row per child in spawn order: parent, key, lineage and the stochastic words it runs with.

    ``members[0]`` is the control (the root); a child's key hashes its parent's lineage label, the branch time, its
    slot among the parent's children at that time and the kind.
    """
    from woof.ensemble import branch_tree
    from woof.ensemble.lineage import branch_lineage
    from woof.ensemble.seeds import branch_key
    control = members[0]
    nodes = branch_tree.tree(settings["fanout"])
    root = control_provenance(control)
    lineage = {0: root}
    taken = set()
    rows = []
    for node in nodes[1:]:
        parent_label = hashlib.sha256(lineage[node.parent]["label"].encode("utf-8")).hexdigest()[:16]
        at = node.level - 1
        key = branch_key(parent_label, settings["seconds"][at], node.child_of, settings["kind"], taken=taken)
        taken.add(key["label"])
        if settings["kind"] == "reseed":
            stochastic = {**control["stochastic"], "member": node.index, "seed": key["seed"], "branch": True}
            if not (stochastic.get("sppt") or stochastic.get("skeb")):
                raise BranchRefusal("--branch-perturbation reseed reseeds stochastic physics and this run has none "
                                    "(--sppt/--skeb off); use --branch-perturbation random-field")
            increment = None
        else:
            stochastic = dict(control["stochastic"])
            increment = {name: value * settings["inflation"] for name, value in settings["amplitude"].items()}
        branch = {"kind": settings["kind"], "at_hours": settings["hours"][at], "at_seconds": settings["seconds"][at],
                  "level": node.level, "parent_member": node.parent,
                  **({} if increment is None else {"amplitude": increment, "length_m": settings["length_m"]})}
        lineage[node.index] = branch_lineage(lineage[node.parent], branch, member=node.index, key=key)
        rows.append({"run_id": members[node.index]["run_id"], "member_index": node.index, "parent": node.parent,
                     "level": node.level, "key": key, "stochastic": stochastic, "increment": increment,
                     "branch": branch, "lineage": lineage[node.index]})
    return rows


def weights(members, mass, present):
    """A frame's member weights: the masses of the members ``present`` in it."""
    from woof.ensemble.member_weights import weight_receipt
    order = list(range(len(members)))
    return weight_receipt(order, [mass.get(i, 1.0) for i in order], present=present)


def epochs(settings, members):
    """The frames' weight receipts by epoch: before the first branch time only the control, then each branch
    time's members with the mass they inherited (``w_parent / k_j``)."""
    from woof.ensemble import branch_tree
    nodes = branch_tree.tree(settings["fanout"])
    masses = branch_tree.epoch_weights(nodes, settings["fanout"])
    starts = [0.0, *settings["hours"]]
    ends = [*settings["hours"], settings["run_hours"]]
    return [{"from_hours": a, "to_hours": b, "members_present": sorted(m), "suppressed": e == 0,
             "weights": weights(members, m, sorted(m))}
            for e, (a, b, m) in enumerate(zip(starts, ends, masses))]


def cost_fraction(settings, count):
    """(C + sum over spawned members of C (T - h) / T) / (N C)."""
    from woof.ensemble import branch_tree
    total, hours = settings["run_hours"], settings["hours"]
    nodes = branch_tree.tree(settings["fanout"])
    cost = 1.0 + sum((total - hours[n.level - 1]) / total for n in nodes[1:])
    return cost / count


def receipt(settings, members, rows, parent, *, suppressed_frames=()) -> dict:
    count = len(members)
    first = settings["hours"][0]
    return {"contract": CONTRACT, "branch_at_hours": settings["hours"], "branch_seconds": settings["seconds"],
            "fanout": settings["fanout"], "perturbation": settings["kind"], "amplitude": settings["amplitude"],
            "inflation": settings["inflation"], "control_run_id": members[0]["run_id"],
            "parent_checkpoints": parent, "children": [
                {"run_id": row["run_id"], "member": row["member_index"], "parent": row["parent"],
                 "level": row["level"], "key": row["key"], "stochastic": row["stochastic"],
                 "increment": row["increment"], "lineage": row["lineage"]} for row in rows],
            "statistics_before_branch": {"policy": "suppressed", "reason": suppressed_reason(),
                                         "until_hours": first, "frames": list(suppressed_frames)},
            "epochs": epochs(settings, members),
            "cost_model": "C + sum over branched members of C (T-h)/T against N C for the full ensemble",
            "cost_fraction": cost_fraction(settings, count),
            "dispersion_warning": UNDERDISPERSION}


# ---------------------------------------------------------------------------------------------------------------
# the increment, on the restored state of one child
# ---------------------------------------------------------------------------------------------------------------
def smooth_field(lat, lon, *, seed, length_m, radius=RADIUS_M, features=512, block=1 << 16):
    """A unit-variance Gaussian field of correlation exp(-r^2/(2 L^2)) at the points, from ``seed`` alone.

    Random Fourier features (Rahimi and Recht 2007) of the chord distance: the sum of cos(k . x + phase) over
    ``features`` wave vectors k ~ N(0, 1/L^2), so the same seed gives the same field on any mesh.
    """
    rng = np.random.default_rng(int(seed))
    wave = rng.standard_normal((features, 3)) / float(length_m)
    phase = rng.uniform(0.0, 2.0 * math.pi, features)
    lat, lon = np.asarray(lat, dtype=np.float64), np.asarray(lon, dtype=np.float64)
    out = np.empty(lat.size)
    for start in range(0, lat.size, block):
        a, b = lat[start:start + block], lon[start:start + block]
        x = radius * np.stack([np.cos(a) * np.cos(b), np.cos(a) * np.sin(b), np.sin(a)], axis=1)
        out[start:start + block] = np.cos(x @ wave.T + phase).sum(axis=1) * math.sqrt(2.0 / features)
    return out


def vertical_profile(levels):
    """Zero at the ground and the lid, one in the middle of the column."""
    return np.sin(math.pi * (np.arange(levels) + 0.5) / levels)


def child_from_environ(environ=None):
    """The child settings the door put in the environment, or None."""
    text = (os.environ if environ is None else environ).get(ENV)
    return None if not text else json.loads(text)


def apply_child(spec, atmosphere, mesh, scalar_names) -> dict:
    """Add the child's increment to the restored state, on the card. A zero amplitude changes no word."""
    amplitudes = {k: v for k, v in (spec.get("increment") or {}).items() if v}
    receipt_row = {"contract": CONTRACT, "kind": spec["kind"], "key": spec["key"], "increment": spec.get("increment"),
                   "applied": bool(amplitudes), "variables": sorted(amplitudes)}
    if not amplitudes:
        return receipt_row
    import cupy as cp
    state, saved = atmosphere.state, atmosphere.saved
    n = int(mesh.n_cells)
    levels = int(state.rho_theta.shape[0])
    lat = np.asarray(mesh.arrays["latCell"])[:n]
    lon = np.asarray(mesh.arrays["lonCell"])[:n]
    profile = cp.asarray(vertical_profile(levels)[:, None], dtype=cp.float32)
    seed = int(spec["key"]["seed"])
    if "theta" in amplitudes:
        field = cp.asarray(smooth_field(lat, lon, seed=seed, length_m=spec["length_m"]), dtype=cp.float32)
        delta = amplitudes["theta"] * profile * field[None, :]
        increment = state.rho[:, :n] * delta
        state.rho_theta[:, :n] += increment
        saved.theta_m[:, :n] += delta
        saved.rho_theta_perturbation[:, :n] += increment
    if "qv" in amplitudes:
        if "qv" not in scalar_names:
            raise ValueError("--branch-amplitude qv: this run carries no qv scalar")
        field = cp.asarray(smooth_field(lat, lon, seed=seed ^ 0x9E3779B97F4A7C15, length_m=spec["length_m"]),
                           dtype=cp.float32)
        qv = state.scalars[list(scalar_names).index("qv")]
        qv[:, :n] = cp.maximum(qv[:, :n] * (1.0 + amplitudes["qv"] * profile * field[None, :]), 0.0)
    return receipt_row


# ---------------------------------------------------------------------------------------------------------------
# the run: one control, then the children from its checkpoint
# ---------------------------------------------------------------------------------------------------------------
def checkpoint_of(folder, seconds):
    """The checkpoint at ``seconds`` under ``folder`` (``checkpoint.fHHH.pkl`` or ``checkpoint.tSSSSSSSS.pkl``)."""
    names = {f"checkpoint.f{int(seconds // 3600):03d}.pkl"} if seconds % 3600 == 0 else set()
    names.add(f"checkpoint.t{int(seconds):08d}.pkl")
    found = sorted(path for path in Path(folder).rglob("checkpoint.*.pkl") if path.name in names)
    return found[0] if found else None


def file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def refuse_route(argv):
    """Refuse a forecast argv the branch cannot restore: the MPAS suite route on one card only."""
    from .multi_member import argv_physics_route
    if argv_physics_route(argv) != "mpas":
        raise BranchRefusal("--branch-at-hours restores the MPAS suite route's checkpoint; this run's physics route "
                            "is the WOOF-ArWen route. Next: --physics-row mpas")
    for flag in ("--fullstep-local-timestep", "--local-timestep", "--hosts"):
        if flag in argv:
            raise BranchRefusal(f"--branch-at-hours restores a one-card, one-step checkpoint; {flag} is not admitted")
    for token in argv:
        if str(token).startswith(("--checkpoint-hours=", "--restart-from=")):
            raise BranchRefusal(f"--branch-at-hours sets the checkpoint and restart words itself; {token} would "
                                "repeat them. Pass --forecast-arg values in the two-token form without them")


def run_branched(value, members, args, status, env, *, mesh_kind="global", live=False, whole=None):
    """The forecast stage of a branched ensemble; the shape :func:`woof.hex.global_ensemble.run_forecasts` returns.

    ``members`` are rows with ``init``, ``start_time``, ``hours`` and ``stochastic`` (member 0 is the control, the
    root of the tree). The members run in waves: the control with a checkpoint at every branch time, then the members
    spawned at the first time from their parents' checkpoints, and so on; every member of a wave runs at once over the
    cards. All read the control's init (and boundaries).
    """
    from woof.ensemble import branch_tree
    from . import global_ensemble as ge
    work = Path(value["paths"]["work"])
    settings = value["branch"]
    if whole is not None and len(members) != len(whole):
        raise ge.EnsembleDoorError("a branched ensemble needs every member's start (they share one); "
                                   + ", ".join(m["run_id"] for m in whole if m not in members) + " has none")
    rows = {row["member_index"]: row for row in child_rows(settings, members)}
    nodes = branch_tree.tree(settings["fanout"])
    depth = len(settings["fanout"])
    devices = ge.forecast_devices(args.devices)
    cards = ge.card_slots(devices, 1)
    out, scratch = work / "ensemble" / "branch", work / "scratch" / "branch"
    out.mkdir(parents=True, exist_ok=True)
    scratch.mkdir(parents=True, exist_ok=True)
    groups, parents = [], {}
    status.stage("forecast", step_count=len(members))
    lock = threading.Lock()
    finished = [0]

    def argv_for(member, stochastic):
        # one card: the door's own one-card path, without the same-host rank flag member_forecast_argv appends
        argv = ge.member_forecast_argv(value, {**member, "stochastic": stochastic}, out, scratch, 1)[:-2]
        refuse_route(argv)
        return argv

    def run_member(node, card):
        member = members[node.index]
        row = rows.get(node.index)
        argv = argv_for(member, member["stochastic"] if row is None else row["stochastic"])
        levels = branch_tree.checkpoint_levels(node, depth)
        if levels:
            ge._set_flag(argv, "--checkpoint-hours", ",".join(f"{settings['hours'][level - 1]:g}" for level in levels))
        extra = {}
        if row is not None:
            parent = parents.get((node.parent, node.level))
            if parent is None:
                member.update(forecast_returncode=None, forecast_log=members[node.parent].get("forecast_log"),
                              forecast_error=f"{members[node.parent]['run_id']} wrote no checkpoint at "
                                             f"{settings['hours'][node.level - 1]:g} h")
                return
            ge._set_flag(argv, "--restart-from", parent["path"])
            extra = {ENV: json.dumps({"kind": row["branch"]["kind"], "key": row["key"], "increment": row["increment"],
                                      "length_m": settings["length_m"], "parent_sha256": parent["sha256"],
                                      "at_hours": row["branch"]["at_hours"]}, sort_keys=True)}
        name = f"b{node.index:02d}"
        log = work / "ensemble" / f"{name}.log"
        began = time.monotonic()
        rc = ge._cli(argv, log, {**env, "CUDA_VISIBLE_DEVICES": card, ge.MESH_KIND_ENV: mesh_kind, **extra})
        result = {"group": name, "card": card, "cards_per_member": 1, "returncode": rc, "log": str(log),
                  "seconds": round(time.monotonic() - began, 1), "out": str(out), "members": [member["run_id"]],
                  "wave": node.level}
        member.update(group=name, card=card, forecast=str(out / member["run_id"]), forecast_returncode=rc,
                      forecast_log=str(log), **({} if row is None else {"branch": row["branch"], "lineage": row["lineage"]}))
        if rc == 0:
            for level in levels:
                seconds = settings["seconds"][level - 1]
                checkpoint = checkpoint_of(out / member["run_id"], seconds)
                if checkpoint is None:
                    member.update(forecast_returncode=None, forecast_error=(
                        f"{member['run_id']} wrote no checkpoint at {settings['hours'][level - 1]:g} h under "
                        f"{out / member['run_id']}"))
                    break
                with lock:
                    parents[(node.index, level)] = {"member_id": node.index, "run_id": member["run_id"],
                                                    "path": str(checkpoint), "sha256": file_sha256(checkpoint),
                                                    "hours": settings["hours"][level - 1]}
        with lock:
            groups.append(result)
            finished[0] += 1
            status.step(finished[0], note=f"{name} on card {card} exited {rc}")

    for wave in branch_tree.waves(nodes):
        todo = list(wave)

        def worker(card):
            while True:
                with lock:
                    if not todo:
                        return
                    node = todo.pop(0)
                run_member(node, card)

        threads = [threading.Thread(target=worker, args=(card,), daemon=True) for card in cards]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    groups.sort(key=lambda g: g["group"])
    summary = receipt(settings, members, list(rows.values()),
                      {f"{run}:{level}": value for (run, level), value in sorted(parents.items())})
    (work / "branch-ensemble.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[branch] {UNDERDISPERSION}", flush=True)
    failed = [m["run_id"] for m in members if m.get("forecast_returncode") != 0]
    return {"members_per_group": 1, "cards_per_member": 1, "cards": cards,
            "cards_unused": [card for card in devices if card not in cards], "groups": groups, "failed": failed,
            "branch": str(work / "branch-ensemble.json")}
