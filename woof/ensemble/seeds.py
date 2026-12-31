"""Deterministic member seeds (EXPERIMENTAL).

A member's seed is a pure function of the ensemble's base seed and the
member index, so the same ensemble config reproduces the same member
streams on any machine, in any order, after any resume.  The derivation
string is versioned: changing how seeds are derived must change
:data:`SEED_DERIVATION` so that old manifests cannot be mistaken for new
ones.
"""

from __future__ import annotations

import hashlib

#: Versioned derivation label.  Recorded in every ensemble manifest.
SEED_DERIVATION = "gpuwm-ensemble-seed.v1"

#: Seeds are 64-bit unsigned: wide enough for any RNG this project uses,
#: narrow enough to survive JSON round-trips without precision games
#: (json.dumps writes it exactly; json.loads reads it back as an int).
SEED_BITS = 64


def member_seed(base_seed: int, index: int) -> int:
    """The seed for member ``index`` of an ensemble based on ``base_seed``.

    Deterministic, order-independent, and collision-resistant across both
    arguments: seeds are the leading 64 bits of
    ``sha256("gpuwm-ensemble-seed.v1:<base>:<index>")``.  Sequential base
    seeds therefore do not produce correlated member seeds, which a naive
    ``base_seed + index`` would.
    """
    if not isinstance(base_seed, int) or isinstance(base_seed, bool):
        raise TypeError(f"base_seed must be an int, got {base_seed!r}")
    if not isinstance(index, int) or isinstance(index, bool):
        raise TypeError(f"member index must be an int, got {index!r}")
    if base_seed < 0:
        raise ValueError(f"base_seed must be non-negative, got {base_seed}")
    if index < 0:
        raise ValueError(f"member index must be non-negative, got {index}")
    payload = f"{SEED_DERIVATION}:{base_seed}:{index}".encode("ascii")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[: SEED_BITS // 8], "big")


#: Versioned label of the branch-child key below, recorded in the key itself.
BRANCH_KEY_DERIVATION = "gpuwm-branch-key.v1"


def branch_time_text(branch_time) -> str:
    """A branch time as the string the key hashes: a string as is, a number as ``.17g``."""
    if isinstance(branch_time, str):
        return branch_time
    if isinstance(branch_time, bool) or not isinstance(branch_time, (int, float)):
        raise TypeError(f"branch_time must be a string or a number, got {branch_time!r}")
    return format(float(branch_time), ".17g")


def branch_key(parent_label, branch_time, child_index, kind, *, taken=()) -> dict:
    """The key of one branched child, a pure function of where it branches from.

    ``sha256("{parent_label}|{branch_time}|{child_index}|{kind}")``: the label is
    the first 16 hex characters and the seed the first 8 digest bytes, big-endian.
    A label already in ``taken`` is a collision: the index becomes
    ``"{child_index}#{c}"`` for the first free ``c`` = 1, 2, ...  The returned
    mapping is recorded in the child's lineage row, so any clone replays on its
    own with :func:`replay_branch_key`.
    """
    when = branch_time_text(branch_time)
    taken = set(taken)
    for attempt in range(0, 1 << 16):
        index = f"{child_index}" if attempt == 0 else f"{child_index}#{attempt}"
        digest = hashlib.sha256(f"{parent_label}|{when}|{index}|{kind}".encode("utf-8")).digest()
        label = digest.hex()[:16]
        if label not in taken:
            return {"derivation": BRANCH_KEY_DERIVATION, "parent_label": str(parent_label),
                    "branch_time": when, "child_index": index, "kind": str(kind),
                    "label": label, "seed": int.from_bytes(digest[:8], "big")}
    raise RuntimeError("branch_key found no free label after 65536 collisions")


def replay_branch_key(key) -> dict:
    """Recompute a recorded key from its own fields; a changed field is refused."""
    if key.get("derivation") != BRANCH_KEY_DERIVATION:
        raise ValueError(f"unknown branch key derivation {key.get('derivation')!r}")
    index = str(key["child_index"])
    digest = hashlib.sha256(
        f"{key['parent_label']}|{key['branch_time']}|{index}|{key['kind']}".encode("utf-8")).digest()
    again = {**key, "label": digest.hex()[:16], "seed": int.from_bytes(digest[:8], "big")}
    if again != key:
        raise ValueError("branch key does not replay from its own fields")
    return again
def seed_root(base_seed: int, start) -> int:
    """The base seed of an ensemble that starts at ``start``: the start's year, month, day and hour, then ``base_seed``.

    THE BREAKAGE THIS PREVENTS (23 Dec 2026): member 7 of a ladder drew the same wind offset, the same soil and sea change
    and the same random physics in every forecast cycle, so its errors never averaged out over many days (WRF's own
    random numbers take the start time in for this reason). The same start twice draws the same members; the storm-scale
    sets count theirs by the same rule."""
    return int(f"{start:%Y%m%d%H}") * 1_000_000 + base_seed


def variant_seed(base_seed: int, index: int, variants=()) -> int:
    """Member ``index``'s seed, drawn from its variant's own ``seed`` number when it names one.

    THE BREAKAGE THIS PREVENTS (21 Dec 2026): a storm-scale set runs two members a card, each pair its own run, and
    every run counted its members from 0.  The ten members of sixteen under stochastic physics drew two noise fields
    between them (one when a card held one member), and of 64 members 22 were another member run again."""
    number = variants[index].get("seed") if variants else None
    return member_seed(base_seed, index if number is None else number)
