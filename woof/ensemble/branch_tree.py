"""Branch trees: several branch times, each with a fan-out, and the weights the members inherit.

``branch_at_hours = [h1, h2, ...]`` with fan-out ``[k1, k2, ...]``. Member 0 is the root. At h_j every member alive
spawns k_j - 1 children (so each of its k_j descendants, itself included, carries 1/k_j of its weight): a child
inherits ``w_parent / k_j`` and the parent's own weight drops to the same. Members are numbered in spawn order (all
of level 1, then level 2, ...), parents before children, so a lineage row can nest its parent's.

A frame's statistics use the members present at its time with their masses at that time (``frame_weights``); the
masses of the members present always sum to one.
"""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Node:
    index: int
    parent: int | None
    level: int            # 0 for the root, j for a child spawned at hours[j - 1]
    child_of: int         # the spawn slot among the parent's k_j - 1 children (0 for the root)


def parse_list(text, cast, what):
    parts = [p.strip() for p in str(text).split(",")]
    try:
        values = [cast(p) for p in parts if p]
    except ValueError:
        raise ValueError(f"{what} takes a comma list of numbers, got {text!r}") from None
    if not values or len(values) != len([p for p in parts if p]):
        raise ValueError(f"{what} takes a comma list of numbers, got {text!r}")
    return values


def validate(hours, fanout, run_hours):
    """The hours and fan-outs of a tree, or a ValueError naming the setting."""
    if len(hours) != len(fanout):
        raise ValueError(f"--branch-at-hours names {len(hours)} branch time(s) and --branch-fanout {len(fanout)} "
                         "fan-out(s); give one fan-out per branch time")
    if any(not math.isfinite(h) or h <= 0 for h in hours):
        raise ValueError(f"branch times must be positive numbers of hours, got {hours}")
    if any(b <= a for a, b in zip(hours, hours[1:])):
        raise ValueError(f"branch times must increase, got {hours}")
    if not hours[-1] < float(run_hours):
        raise ValueError(f"branch time {hours[-1]:g} h is not before the end of the {float(run_hours):g} h forecast; "
                         "the branched members would not run")
    if any(k < 2 for k in fanout):
        raise ValueError(f"every fan-out is at least 2, got {fanout}")


def members(fanout):
    """How many members the tree has: the product of the fan-outs."""
    return math.prod(fanout)


def tree(fanout):
    """The nodes in spawn order, root first."""
    nodes = [Node(0, None, 0, 0)]
    for level, k in enumerate(fanout, 1):
        for parent in [n.index for n in nodes if n.level < level]:
            for slot in range(1, k):
                nodes.append(Node(len(nodes), parent, level, slot))
    return nodes


def weights(nodes, fanout):
    """Each node's mass after every branch time (the last epoch): w_parent / k_j at each spawn."""
    return epoch_weights(nodes, fanout)[-1]


def epoch_weights(nodes, fanout):
    """``[epoch 0 .. epoch J]``: ``{index: mass}`` of the members present after branch time j (epoch 0 is the root)."""
    out = [{0: 1.0}]
    for level, k in enumerate(fanout, 1):
        previous = out[-1]
        now = {}
        for index, mass in previous.items():
            now[index] = mass / k
        for node in nodes:
            if node.level == level:
                now[node.index] = previous[node.parent] / k
        out.append(now)
    return out


def frame_weights(nodes, fanout, hours, hour):
    """``{index: mass}`` of the members present at forecast ``hour`` (a frame at a branch time has the branched members)."""
    epoch = sum(1 for h in hours if h <= hour)
    return epoch_weights(nodes, fanout)[epoch]


def waves(nodes):
    """Spawn levels in run order: every node of a wave restores a parent that ran in an earlier wave."""
    return [[n for n in nodes if n.level == level] for level in range(max(n.level for n in nodes) + 1)]


def checkpoint_levels(node, depth):
    """The branch levels (1-based) whose checkpoint this node writes: those after its own spawn."""
    return list(range(node.level + 1, depth + 1))
