"""Member-weighted ensemble scores: CRPS (plain and fair), PIT and spread-skill.

``weights`` are one positive mass per member (leading axis). With none, or with equal masses, every function runs the
unweighted arithmetic it always ran, so equal weights reproduce those words exactly (the rule of
``woof.ensemble.member_weights.weight_receipt``: ``equal_weight_arithmetic``).

CRPS of a weighted empirical distribution: sum_i w_i |x_i - y| - 1/2 sum_ij w_i w_j |x_i - x_j|; the fair form
divides the pair term by 1 - sum w^2 (Ferro 2014; equal weights give N(N-1)). PIT: u = sum_{x<y} w + V sum_{x=y} w, V
uniform on [0, 1) (Gneiting and Ranjan 2013). Spread: the reliability-weighted variance sum w (x - m)^2 / (1 - sum
w^2); the spread-skill consistency factor is sqrt(1 + 1/N_eff) with N_eff = 1 / sum w^2.
"""
from __future__ import annotations

import math

import numpy as np


def normalized(weights, members):
    """Masses summing to one, or None when there are none or they are all equal."""
    if weights is None:
        return None
    w = np.asarray(weights, dtype=np.float64)
    if w.shape != (members,) or not np.all(np.isfinite(w)) or np.any(w <= 0):
        raise ValueError("member weights need one finite positive mass per member")
    if np.all(w == w[0]):
        return None
    return w / w.sum()


def effective_members(weights, members):
    """N_eff = 1 / sum w^2 over the normalized masses; N when the masses are equal or absent."""
    w = normalized(weights, members)
    return float(members) if w is None else float(1.0 / np.sum(w * w))


def consistency_factor(weights, members):
    """sqrt(1 + 1/N_eff): the spread-skill ratio of a reliable ensemble is 1 when spread is scaled by it."""
    return math.sqrt(1.0 + 1.0 / effective_members(weights, members))


def _along(w, ndim):
    return w.reshape((-1,) + (1,) * (ndim - 1))


def crps(members, obs, weights=None, *, fair=False):
    """CRPS at every point; ``members`` is (N, ...) and ``obs`` is (...)."""
    members = np.asarray(members, dtype=np.float64)
    n = members.shape[0]
    w = normalized(weights, n)
    if w is None:
        a = np.abs(members - obs[None]).mean(0)
        s = np.sort(members, axis=0)
        k = _along(np.arange(1, n + 1, dtype=np.float64), members.ndim)
        pair = 2.0 * ((2 * k - n - 1) * s).sum(0)
        return a - pair / (2.0 * n * ((n - 1) if fair else n))
    order = np.argsort(members, axis=0)
    s = np.take_along_axis(members, order, axis=0)
    ws = w[order]
    a = (w[:, None].reshape((-1,) + (1,) * (members.ndim - 1)) * np.abs(members - obs[None])).sum(0)
    cum = np.cumsum(ws, axis=0)
    pair = 2.0 * (s * ws * (2.0 * cum - ws - 1.0)).sum(0)
    return a - 0.5 * pair / ((1.0 - float(np.sum(w * w))) if fair else 1.0)


def pit(members, obs, weights=None, *, seed=0):
    """Randomized PIT value at every point; V is drawn from ``seed`` (ties only)."""
    members = np.asarray(members, dtype=np.float64)
    n = members.shape[0]
    w = normalized(weights, n)
    mass = np.full(n, 1.0 / n) if w is None else w
    mass = _along(mass, members.ndim)
    below = (mass * (members < obs[None])).sum(0)
    tied = (mass * (members == obs[None])).sum(0)
    v = np.random.default_rng(seed).random(below.shape)
    return below + v * tied


def pit_histogram(members, obs, weights=None, *, bins=10, seed=0):
    """Counts of the PIT values in ``bins`` equal bins over the points with every member and the observation finite."""
    members = np.asarray(members, dtype=np.float64)
    obs = np.asarray(obs, dtype=np.float64)
    good = np.isfinite(obs) & np.all(np.isfinite(members), axis=0)
    u = pit(members[:, good], obs[good], weights, seed=seed)
    return np.histogram(u, bins=bins, range=(0.0, 1.0))[0].tolist()


def weighted_mean(members, weights=None):
    members = np.asarray(members, dtype=np.float64)
    w = normalized(weights, members.shape[0])
    return members.mean(0) if w is None else (_along(w, members.ndim) * members).sum(0)


def variance(members, weights=None):
    """The unbiased ensemble variance: ddof 1 for equal masses, the reliability weights form otherwise."""
    members = np.asarray(members, dtype=np.float64)
    w = normalized(weights, members.shape[0])
    if w is None:
        return members.var(0, ddof=1)
    m = (_along(w, members.ndim) * members).sum(0)
    return (_along(w, members.ndim) * (members - m[None]) ** 2).sum(0) / (1.0 - float(np.sum(w * w)))


def receipt(weights, members):
    """What the scores were weighted by, for the report that carries them."""
    w = normalized(weights, members)
    return {"weighting": "equal members" if w is None else "declared member masses",
            "effective_members": effective_members(weights, members),
            "consistency_factor": consistency_factor(weights, members),
            "spread_estimator": "ddof 1 sample variance" if w is None else
            "reliability-weighted sample variance: sum(w*(x-mean)^2)/(1-sum(w^2))",
            "crps_fair_divisor": "N(N-1)" if w is None else "1 - sum(w^2) on the pair term"}
