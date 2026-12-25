"""Desroziers-type consistency diagnostics of a hex 3-D-Var analysis (opt-in, host numpy).

The formulas are those of :mod:`woof.da.var.desroziers` (WRFDA's conventions), which this module
calls on a flat adapter built from the hex obs terms (:class:`~woof.hex.var.obs.HexObsTerm`):

- :func:`classic`: per obs space and simulated variable (optionally finer, by channel, station or
  any ``MetaData`` variable) ``<(O-A)(O-B)>`` against the specified error variance, ``<(A-B)(O-B)>``
  against ``H B H^T``, with ``O-B = d``, ``A-B = H'(xhat)`` and ``O-A = d - H'(xhat)``.
- :func:`randomised`: the Chapnik et al. (2004) / Desroziers and Ivanov (2001) perturbed-observation
  estimate: ``Tr(HK) = sum (y_p - y) z / sigma``, the expected ``Jo = (n - Tr(HK)) / 2``, the
  actual ``Jo`` at the unperturbed analysis and the error factor ``sqrt(Jo_actual / Jo_expected)``,
  per group and in total.  :func:`perturbation` draws ``z`` and the perturbed observations,
  :func:`run_randomised` runs both 3-D-Vars.

The obs-space increment ``H'(xhat)`` is ``term.tl(dx)`` of the term built about the background
(:func:`background_term`) at the analysis increment (:func:`total_increment`, the sum of the outer
loops' increments).  The error used is the observation error ``err_obs`` (what the filters leave,
before any VarQC reweighting), the nominal R.  Only observations the term uses (``mask``) count.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import replace

import numpy as np

from woof.da.var import desroziers as wd

from .obs import HexObsTerm, ObsSpaceConfig

__all__ = ["DesroziersRefusal", "background_term", "total_increment", "classic", "randomised",
           "perturbation", "perturbed_spaces", "run_randomised", "format_report", "STATION_KEYS"]

#: ``by="station"`` groups by the first of these ``MetaData`` variables the obs space carries
STATION_KEYS = ("stationIdentification", "stationID", "station_id", "stationName")
CHANNEL_KEY = "sensorChannelNumber"


class DesroziersRefusal(ValueError):
    """A diagnostic this module does not compute."""


class _Flat:
    """The flat term :mod:`woof.da.var.desroziers` reads: ``slots``, ``mask``, ``d``, ``err``."""

    def __init__(self, slots, mask, d, err):
        self.slots, self.mask, self.d, self.err = slots, mask, d, err


def _as_terms(terms) -> list[HexObsTerm]:
    out = [terms] if isinstance(terms, HexObsTerm) else list(terms)
    if not out:
        raise DesroziersRefusal("no obs terms")
    return out


def _flat_y(terms: Sequence[HexObsTerm], y) -> np.ndarray:
    if isinstance(y, np.ndarray) and y.ndim == 1:
        parts = [y]
    else:
        parts = [np.asarray(p, dtype=np.float64) for p in y]
    flat = np.concatenate(parts).astype(np.float64)
    n = sum(t.d.size for t in terms)
    if flat.size != n:
        raise DesroziersRefusal(f"the obs-space vector has {flat.size} entries, the terms {n}")
    return flat


def _location_keys(space, by: str):
    """Each location's group key (``MetaData`` variable), refusing by name when the space lacks it."""

    if by == "channel":
        name = CHANNEL_KEY
    elif by == "station":
        name = next((k for k in STATION_KEYS if space.obs.has("MetaData", k)), STATION_KEYS[0])
    elif by.startswith("MetaData/"):
        name = by[len("MetaData/"):]
    else:
        raise DesroziersRefusal(f"by={by!r}: give None, 'channel', 'station' or 'MetaData/<variable>'")
    if not space.obs.has("MetaData", name):
        raise DesroziersRefusal(f"by={by!r}: obs space {space.name!r} has no MetaData/{name}")
    keys = np.asarray(space.obs.get("MetaData", name))
    if keys.ndim != 1:
        raise DesroziersRefusal(f"by={by!r}: obs space {space.name!r} MetaData/{name} has shape {keys.shape}, not 1-D")
    return [k.decode() if isinstance(k, bytes) else k.item() if hasattr(k, "item") else k for k in keys]


def _ordered(keys):
    try:
        return sorted(keys)
    except TypeError:
        return sorted(keys, key=str)


def _build(terms: Sequence[HexObsTerm], by: str | None):
    """The flat adapter (each group a contiguous slot), the flat index order and slot-to-key map."""

    names = [n for t in terms for n in t.names]
    if len(set(names)) != len(names):
        names = [f"t{i}/{n}" for i, t in enumerate(terms) for n in t.names]
    order, slots, keymap = [], [], {}
    pos = 0
    base = 0
    space_names = iter(names)
    for t in terms:
        for s, off in zip(t.spaces, t.offsets[:-1]):
            name = next(space_names)
            nv = len(s.simulated)
            loc = np.arange(s.size // nv)
            keys = _location_keys(s, by) if by else [None] * loc.size
            if len(keys) != loc.size:
                raise DesroziersRefusal(f"by={by!r}: obs space {name!r} has {len(keys)} values of the key for "
                                        f"{loc.size} locations (it must be 1-D, one per location)")
            groups = {}
            for i, k in enumerate(keys):
                groups.setdefault(k, []).append(i)
            for j, var in enumerate(s.simulated):
                for k in _ordered(groups):
                    idx = base + off + np.asarray(groups[k], dtype=np.int64) * nv + j
                    label = var if by is None else f"{var}[{by}={k}]"
                    slots.append((name, label, pos, pos + idx.size))
                    keymap[(name, label)] = (name, var) if by is None else (name, var, k)
                    order.append(idx)
                    pos += idx.size
        base += t.d.size
    order = np.concatenate(order) if order else np.zeros(0, dtype=np.int64)

    def cat(attr: str) -> np.ndarray:
        return np.concatenate([getattr(t, attr) for t in terms])

    flat = _Flat(slots, cat("mask")[order], cat("d")[order], cat("err_obs")[order])
    return flat, order, keymap


def background_term(driver, *, iteration: int = 0) -> HexObsTerm:
    """The obs term of a 3-D-Var driver about its background: its first loop's (iteration 0), with the
    driver's own state or trajectory (``driver._about``, so FGAT and 4DEnVar drivers get theirs)."""

    return HexObsTerm(driver.geom, driver._about(driver.xb, iteration), driver.spaces, mode=driver.mode, analysis_variables=driver.variables,
                      iteration=iteration, linearisation=driver.linearisation)


def total_increment(result) -> dict[str, np.ndarray]:
    """The analysis increment of a 3-D-Var result: the sum of the outer loops' increments."""

    if not result.loops:
        raise DesroziersRefusal("the result has no outer loops")
    out = {k: np.array(v, dtype=np.float64) for k, v in result.loops[0].dx.items()}
    for lp in result.loops[1:]:
        for k, v in lp.dx.items():
            out[k] = out[k] + v
    return out


def classic(terms, y, *, by: str | None = None) -> dict:
    """Per ``(space, variable)`` (or ``(space, variable, key)`` with ``by``) the statistics of
    :func:`woof.da.var.desroziers.classic`: ``n``, ``omb2``, ``sigma_o2``, ``so2_est``, ``hbht_est``,
    ``ratio_o`` and ``ratio_b``.

    ``terms`` is a :class:`HexObsTerm` or a sequence of them and ``y`` the obs-space increment
    ``H'(xhat)`` (``term.tl(dx)``; one flat array, or one per term).  ``by`` is ``None``,
    ``"channel"`` (``MetaData/sensorChannelNumber``), ``"station"`` (the first of
    :data:`STATION_KEYS`) or ``"MetaData/<variable>"``; a space without the key is refused by name.
    """

    terms = _as_terms(terms)
    flat, order, keymap = _build(terms, by)
    rows = wd.classic(flat, _flat_y(terms, y)[order])
    return {keymap[k]: v for k, v in rows.items()}


def _totals(rows: dict, jb: float | None) -> dict:
    total_obs = sum(r["n"] for r in rows.values())
    trace = sum(r["trace"] for r in rows.values())
    jo_a = sum(r["jo_actual"] for r in rows.values())
    expected = 0.5 * (total_obs - trace)
    out = {"total_obs": total_obs, "trace_total": trace, "j_expected": 0.5 * total_obs, "jo_actual": jo_a,
           "jo_expected": expected, "jo_factor": math.sqrt(jo_a / expected) if expected > 0 else math.nan,
           "jb_expected": 0.5 * trace}
    if jb is not None:
        out["jb_actual"] = jb
        out["j_actual"] = jo_a + jb
    return out


def randomised(terms, y, y_pert, z, *, by: str | None = None, jb: float | None = None) -> wd.DesroziersResult:
    """The perturbed-observation trace, expected and actual ``Jo`` and error factors per group, and totals.

    ``y`` and ``y_pert`` are the obs-space increments ``H'(xhat)`` of the unperturbed and the
    perturbed analyses (as for :func:`classic`) and ``z`` the N(0,1) draws that perturbed the
    observations by ``sigma z`` (flat, as :func:`perturbation` returns; NaN where unused).  The rows
    are :func:`woof.da.var.desroziers.randomised`'s; its totals only cover WRFDA's tabulated
    types, so the totals here sum these rows (the groups partition the used observations).
    """

    terms = _as_terms(terms)
    flat, order, keymap = _build(terms, by)
    zf = _flat_y(terms, z)[order]
    zd = {}
    for n, v, a, b in flat.slots:
        zd.setdefault(n, {})[v] = zf[a:b]
    res = wd.randomised(flat, _flat_y(terms, y)[order], _flat_y(terms, y_pert)[order], zd)
    out = wd.DesroziersResult(rows={keymap[k]: v for k, v in res.rows.items()})
    out.totals = _totals(out.rows, jb)
    return out


def perturbation(terms, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """``(z, y_perturbed)``: seeded N(0,1) draws over the terms' flat obs vector (NaN where the term
    does not use the observation) and ``yo + err_obs z`` (the observations themselves where unused)."""

    terms = _as_terms(terms)
    mask = np.concatenate([t.mask for t in terms])
    sigma = np.concatenate([t.err_obs for t in terms])
    yo = np.concatenate([s.yo for t in terms for s in t.spaces])
    z = np.random.default_rng(seed).standard_normal(mask.size)
    return np.where(mask, z, np.nan), np.where(mask, yo + sigma * z, yo)


def perturbed_spaces(term: HexObsTerm, spaces: Sequence[ObsSpaceConfig], y_perturbed: np.ndarray):
    """``spaces`` with each obs space's ``ObsValue`` replaced by the perturbed observations (a copy).

    The perturbed values are binary64 whatever the stored dtype, so the draws are not rounded."""

    if len(spaces) != len(term.spaces):
        raise DesroziersRefusal(f"{len(spaces)} obs spaces, the term has {len(term.spaces)}")
    out = []
    for cfg, s, a, b in zip(spaces, term.spaces, term.offsets[:-1], term.offsets[1:]):
        yp = np.asarray(y_perturbed[a:b]).reshape(-1, len(s.simulated))
        obs_value = dict(cfg.obs.groups["ObsValue"])
        for j, var in enumerate(s.simulated):
            obs_value[var] = yp[:, j].astype(np.float64)
        out.append(replace(cfg, obs=replace(cfg.obs, groups={**cfg.obs.groups, "ObsValue": obs_value})))
    return out


def run_randomised(driver, ninner: Sequence[int] = (10,), *, seed: int = 0, by: str | None = None,
                   tolerance=1.0e-10) -> dict:
    """Run ``driver`` and a second 3-D-Var with observations perturbed by ``sigma z``; return both
    results with :func:`classic` and :func:`randomised` (``jb`` is the unperturbed final nonlinear Jb).

    ``driver`` is a :class:`~woof.hex.var.threedvar.HexThreeDVar` (exactly; other drivers: build the
    perturbed one yourself from :func:`perturbation` and :func:`perturbed_spaces` and call
    :func:`randomised`).  Each run's mask is the iteration-0 one about the background; the two must
    agree (a filter that flags different observations in the perturbed run is refused, naming the
    space and the count).  Keys: ``result``, ``perturbed``, ``classic``, ``randomised``, ``z``.
    """

    from .threedvar import HexThreeDVar

    if type(driver) is not HexThreeDVar:
        raise DesroziersRefusal(f"run_randomised drives HexThreeDVar, not {type(driver).__name__}")
    term = background_term(driver)
    z, yp = perturbation(term, seed)
    second = HexThreeDVar(driver.geom, driver.xb, driver.B, perturbed_spaces(term, driver.spaces, yp),
                          mode=driver.mode, variables=driver.variables, linearisation=driver.linearisation)
    res = driver.run(ninner, tolerance=tolerance)
    res_p = second.run(ninner, tolerance=tolerance)
    y = term.tl(total_increment(res))
    term_p = background_term(second)
    for name, a, b, sp in zip(term.names, term.offsets[:-1], term.offsets[1:], term.spaces):
        differ = int(np.sum(term.mask[a:b] != term_p.mask[a:b]))
        if differ:
            raise DesroziersRefusal(f"obs space {name!r}: {differ} observations are used by only one of the "
                                    "unperturbed and perturbed runs (the filters flag them differently)")
    y_pert = term_p.tl(total_increment(res_p))
    return {"result": res, "perturbed": res_p, "classic": classic(term, y, by=by), "z": z,
            "randomised": randomised(term, y, y_pert, z, by=by, jb=res.final.jb)}


def format_report(res: wd.DesroziersResult) -> str:
    """The per-group ``Jo (expected)``, ``Jo (actual)`` and ``Error Factor`` table and the totals."""

    out = [f"{'group':<48}{'n':>8}{'Jo expected':>16}{'Jo actual':>16}{'factor':>10}"]
    for key, r in res.rows.items():
        if r["n"]:
            out.append(f"{'/'.join(str(k) for k in key):<48}{r['n']:>8d}{r['jo_expected']:>16.5f}"
                       f"{r['jo_actual']:>16.5f}{r['factor']:>10.5f}")
    t = res.totals
    out += ["", f" Total number of obs.    = {t['total_obs']:8d}"]
    if "j_actual" in t:
        out.append(f" Total J (actual)        = {t['j_actual']:15.5f}")
    out += [f" Total J (expected)      = {t['j_expected']:15.5f}", "",
            f" Total Jo(actual)        = {t['jo_actual']:15.5f}",
            f" Total Jo(expected)      = {t['jo_expected']:15.5f}",
            f" Total Jo factor         = {t['jo_factor']:15.5f}", ""]
    if "jb_actual" in t:
        out.append(f" Total Jb(actual)        = {t['jb_actual']:15.5f}")
    out.append(f" Total Jb(expected)      = {t['jb_expected']:15.5f}")
    return "\n".join(out)
