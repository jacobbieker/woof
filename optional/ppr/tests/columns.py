"""The columns the port is checked on, and the oracle's streams for them."""
from __future__ import annotations

import hashlib

import numpy as np

ORDERS = (1, 2, 3, 5)
LIMITERS = ("none", "monotonic", "weno")
LEVELS, VALUES = 24, 3


def cases() -> dict[str, dict]:
    """One set of columns for every order and limiter: 1 to 24 cells (each of
    the short columns' fallbacks), starting at any level; thicknesses drawn
    over a factor of 20, nearly even, exactly even (PPR's constant-spacing
    code), with cells of almost no thickness and with none (the singular
    systems); new layers close to the old, far from them and the same; smooth,
    noisy, stepped, constant and zero (of both signs) data. Plain arithmetic
    only, so every host draws the same words."""
    rs = np.random.RandomState(20261221)
    nc = 504
    top, bottom = np.empty(nc, np.int32), np.empty(nc, np.int32)
    now, new = np.empty((nc, LEVELS + 1)), np.empty((nc, LEVELS + 1))
    data = 1.0e3 * (rs.random_sample((nc, LEVELS, VALUES)) - 0.5)
    for c in range(nc):
        n = 1 + c % LEVELS if c % 3 else 1 + (c // 3) % 8
        t = rs.randint(0, LEVELS - n + 1)
        top[c], bottom[c] = t + 1, t + n
        kind = c % 7
        if kind == 0:
            h = np.full(n, 0.5 * (1 + c % 5))
        elif kind == 1:
            h = 10.0 * (1 + 1.0e-3 * rs.random_sample(n))
        elif kind == 2:
            h = np.where(rs.random_sample(n) < 0.3, 1.0e-9, 5.0 + rs.random_sample(n))
        elif kind == 3:
            h = np.where(rs.random_sample(n) < 0.3, 0.0, 5.0 + rs.random_sample(n))
        else:
            h = 1.0 + 19.0 * rs.random_sample(n)
        if not h.any():
            h[:] = 1.0
        x0 = 0.0 if kind == 0 else rs.random_sample() - 0.5
        x = x0 + np.concatenate([[0.0], np.cumsum(h)])
        move = 3 if kind == 3 else c % 5  # a zero-thick new layer has no mean
        if move == 0:
            y = x.copy()
        elif move in (1, 2):  # z-star of a resting profile
            r = h * (1 + 0.05 * (rs.random_sample(n) - 0.5))
            y = x[0] + (x[-1] - x[0]) * np.concatenate([[0.0], np.cumsum(r)]) / r.sum()
        else:
            y = np.sort(np.concatenate([x[:1], x[0] + (x[-1] - x[0]) * rs.random_sample(n - 1), x[-1:]]))
        y[0], y[-1] = x[0], x[-1]
        now[c], new[c] = x[-1], x[-1]
        now[c, t:t + n + 1], new[c, t:t + n + 1] = x, y
        mid = 0.5 * (x[1:] + x[:-1])
        data[c, t:t + n, 0] = 20.0 / (1.0 + mid / 30.0) + 0.05 * rs.random_sample(n)
        data[c, t:t + n, 1] = [rs.randint(0, 3, n), rs.random_sample(n) - 0.5, np.full(n, 34.7),
                               np.full(n, -0.0), np.cumsum(rs.random_sample(n))][c % 5]
        data[c, t:t + n, 2] = 35.0 + 0.02 * mid ** 2 * (-1) ** c
    column = {"top": top, "bottom": bottom, "now": now, "new": new, "data": data}
    return {f"order{order}_{limiter}": {**column, "order": order, "limiter": limiter}
            for order in ORDERS for limiter in LIMITERS}


def input_bytes(case: dict) -> bytes:
    nc, nl, nv = case["data"].shape
    head = np.array([nc, nl, nv, case["order"], LIMITERS.index(case["limiter"])], "<i4")
    return b"".join(a.tobytes() for a in (head, case["top"], case["bottom"], case["now"], case["new"], case["data"]))


def input_digest(case: dict) -> str:
    return hashlib.sha256(input_bytes(case)).hexdigest()
