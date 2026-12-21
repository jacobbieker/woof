"""Convective cell growth diagnostic: cell width, maximum depth and the near-cloud environment (opt-in).

Tracks convective cells in model output or a radar composite, tags each track with its lifetime-maximum
depth, its width and the environment it initiated in, and fits a multivariate linear regression of depth on
width plus environment.  A run is scored against radar on the width-depth slope and on the mid-level RH
sensitivity of narrow cells.

Idea and variable choice follow Feng, Varble, Marquis, Jo, Gustafson & Xiao (2026, JGR-A,
doi:10.1029/2026JD046369; abstract only, the full text and the ESSOAr preprint
doi:10.22541/essoar.176859078.82460138 were not retrievable) and the published definitions of its
predecessor, Varble et al. (2024, JGR-A, doi:10.1029/2024JD041769): area-equivalent diameter as width,
lifetime-maximum 10 dBZ echo-top height as depth, narrow < 12 km and wide > 16 km, sqrt(2 MUCAPE) and 5 km
RH as predictors, only tracks with a complete life cycle (no split, no merge).  Both papers are
CC BY-NC-ND: no text or code from them, or from PyFLEXTRKR, is used here.  Everything below is written from
the definitions in :class:`CellGrowthConfig`, which a differentiable twin (torch-hex TH49a) mirrors.

All arrays are on one regular projected grid (ny, nx) with spacing ``dx``, ``dy`` in metres; 3-D arrays are
(nz, ny, nx) on mass levels, level 0 at the bottom.  Pure numpy plus ``scipy.ndimage.label``; nothing here
touches a forecast.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from itertools import combinations

import numpy as np

from woof.setup_targets import CP, G, RD, _lcl_temperature, _saturation_mixing_ratio, _theta_e

SCHEMA = "woof.cell_growth.v1"
KAPPA = RD / CP


@dataclass(frozen=True)
class CellGrowthConfig:
    """Every threshold the diagnostic uses.  Defaults are the v1 definitions."""
    cell_dbz: float = 30.0            # cell = connected composite (column-max) reflectivity >= this
    connectivity: int = 4             # 4: edge neighbours only; 8: edges and corners
    min_pixels: int = 2               # smaller objects are dropped before tracking
    echo_top_dbz: float = 10.0        # depth proxy: highest height reaching this reflectivity
    updraft_w: float = 1.0            # m/s; cloud-base updraft point: w >= this at the cloud-base height
    cloud_q: float = 1.0e-5           # kg/kg; cloudy point: qcloud + qice >= this
    annulus_inner_km: float = 5.0     # environment annulus: r_eq + inner < r <= r_eq + outer from the centroid
    annulus_outer_km: float = 20.0
    min_env_points: int = 4           # fewer clear annulus points -> environment is NaN
    mu_depth_pa: float = 30000.0      # most-unstable parcel searched in the lowest 300 hPa
    rh_height_m: float = 5000.0       # mid-level RH: RH (liquid) of the annulus-mean profile at 5 km ASL
    shear_depth_m: float = 6000.0     # bulk wind difference over 0-6 km AGL
    max_speed_ms: float = 25.0        # tracking: centroid link radius = max_speed_ms * dt when nothing overlaps
    narrow_km: float = 12.0           # narrow: width < narrow_km; wide: width > wide_km
    wide_km: float = 16.0
    predictors: tuple = ("width_km", "rh_mid", "sqrt2cape", "bwd06")

    def __post_init__(self):
        if self.connectivity not in (4, 8):
            raise ValueError("connectivity must be 4 or 8")
        if not 0.0 <= self.annulus_inner_km < self.annulus_outer_km:
            raise ValueError("need 0 <= annulus_inner_km < annulus_outer_km")
        if self.narrow_km > self.wide_km:
            raise ValueError("narrow_km must not exceed wide_km")


# --------------------------------------------------------------------------- column diagnostics
def rain_rate_to_dbz(rate_mmh) -> np.ndarray:
    """Marshall-Palmer Z = 200 R^1.6 for rain-rate composites (mm/h); R = 0 -> -inf (no echo); R < 0 (the
    missing-data codes) and NaN -> NaN."""
    r = np.asarray(rate_mmh, np.float64)
    dbz = 10.0 * np.log10(200.0) + 16.0 * np.log10(np.maximum(r, 1e-30))
    return np.where(r > 0, dbz, np.where(r == 0, -np.inf, np.nan))


def echo_top_height(dbz, z, threshold) -> np.ndarray:
    """Per-column echo-top height (m, same datum as ``z``): the highest level k with dbz >= threshold, moved up
    to the linear crossing between k and k+1 when k is not the top level.  NaN where no level reaches it."""
    dbz = np.asarray(dbz, np.float64)
    z = np.asarray(z, np.float64)
    nz = dbz.shape[0]
    hit = dbz >= threshold
    any_hit = hit.any(axis=0)
    k = nz - 1 - np.argmax(hit[::-1], axis=0)
    kp = np.minimum(k + 1, nz - 1)
    zk = np.take_along_axis(z, k[None], 0)[0]
    zp = np.take_along_axis(z, kp[None], 0)[0]
    dk = np.take_along_axis(dbz, k[None], 0)[0]
    dp = np.take_along_axis(dbz, kp[None], 0)[0]
    with np.errstate(divide="ignore", invalid="ignore"):
        frac = np.where((kp > k) & (dk > dp), (dk - threshold) / (dk - dp), 0.0)
    out = zk + np.clip(frac, 0.0, 1.0) * (zp - zk)
    return np.where(any_hit, out, np.nan)


def relative_humidity(p, t, qv) -> np.ndarray:
    """RH (%) over liquid: mixing ratio over the Bolton saturation mixing ratio."""
    return 100.0 * np.asarray(qv, np.float64) / _saturation_mixing_ratio(np.asarray(t, np.float64), np.asarray(p, np.float64))


def mu_parcel(p, t, qv, z, *, mu_depth_pa=30000.0) -> dict:
    """Most-unstable pseudoadiabatic parcel of one column (level 0 at the bottom, qv a mixing ratio).

    Start level: max Bolton theta_e among levels with p >= p[0] - mu_depth_pa.  Dry adiabat (Rd/cp) to the Bolton
    LCL, then the pseudoadiabat holding theta_e (30-step bisection on T in [150, 350] K).  Buoyancy uses virtual
    temperature, Tv = T (1 + 0.608 q), q = r / (1 + r).  CAPE (J/kg) is the trapezoid integral in z of max(B, 0)
    from the start level up to the top level (total positive area).  LCL height = z_start + (T_start - T_lcl) cp / g.
    """
    p, t, qv, z = (np.asarray(a, np.float64) for a in (p, t, qv, z))
    r = np.maximum(qv, 1e-10)
    t_lcl = _lcl_temperature(t, r, p)
    the = _theta_e(t, p, r, t_lcl)
    cand = np.nonzero(p >= p[0] - mu_depth_pa)[0]
    s = int(cand[np.argmax(the[cand])])
    ts, ps, rs, thes, tl = t[s], p[s], r[s], the[s], t_lcl[s]
    p_lcl = ps * (tl / ts) ** (1.0 / KAPPA)
    lo, hi = np.full_like(p, 150.0), np.full_like(p, 350.0)
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        warm = _theta_e(mid, p, _saturation_mixing_ratio(mid, p), mid) > thes
        hi = np.where(warm, mid, hi)
        lo = np.where(warm, lo, mid)
    moist = 0.5 * (lo + hi)
    above = p < p_lcl
    tp = np.where(above, moist, ts * (p / ps) ** KAPPA)
    rp = np.where(above, _saturation_mixing_ratio(moist, p), rs)
    tvp = tp * (1.0 + 0.608 * rp / (1.0 + rp))
    tve = t * (1.0 + 0.608 * r / (1.0 + r))
    b = np.maximum(G * (tvp - tve) / tve, 0.0)
    b[:s] = 0.0
    cape = float(np.sum(0.5 * (b[s + 1:] + b[s:-1]) * np.diff(z[s:]))) if s < p.size - 1 else 0.0
    return {"start": s, "cape": cape, "z_lcl": float(z[s] + (ts - tl) * CP / G), "t_lcl": float(tl)}


def interp_height(values, z, height) -> np.ndarray:
    """Linear interpolation of (nz, ...) values to one height; NaN outside the column."""
    values = np.asarray(values, np.float64)
    z = np.asarray(z, np.float64)
    flat_v = values.reshape(values.shape[0], -1)
    flat_z = z.reshape(z.shape[0], -1)
    out = np.empty(flat_v.shape[1])
    for c in range(flat_v.shape[1]):
        out[c] = np.interp(height, flat_z[:, c], flat_v[:, c], left=np.nan, right=np.nan)
    return out.reshape(values.shape[1:])


def environment(p, t, qv, z, u, v, cfg: CellGrowthConfig) -> dict:
    """Environment of one (annulus-mean) column: MUCAPE, sqrt(2 MUCAPE), MU LCL height ASL, 5 km RH, 0-6 km BWD."""
    par = mu_parcel(p, t, qv, z, mu_depth_pa=cfg.mu_depth_pa)
    rh = float(np.interp(cfg.rh_height_m, z, relative_humidity(p, t, qv), left=np.nan, right=np.nan))
    if u is None or v is None:
        bwd = math.nan
    else:
        top = z[0] + cfg.shear_depth_m
        ut = np.interp(top, z, u, left=np.nan, right=np.nan)
        vt = np.interp(top, z, v, left=np.nan, right=np.nan)
        bwd = float(math.hypot(ut - u[0], vt - v[0]))
    return {"mucape": par["cape"], "sqrt2cape": math.sqrt(2.0 * par["cape"]), "z_lcl": par["z_lcl"],
            "rh_mid": rh, "bwd06": bwd}


# --------------------------------------------------------------------------- one frame
@dataclass
class ModelColumns:
    """3-D model state of one frame (nz, ny, nx) on mass levels; z is height ASL (m), qv a mixing ratio."""
    p: np.ndarray
    t: np.ndarray
    qv: np.ndarray
    z: np.ndarray
    w: np.ndarray | None = None
    qcond: np.ndarray | None = None
    u: np.ndarray | None = None
    v: np.ndarray | None = None


def label_cells(zc, cfg: CellGrowthConfig) -> tuple[np.ndarray, int]:
    """Connected components of zc >= cell_dbz (``connectivity``), dropping those under ``min_pixels``; labels 1..n
    in scan order of each object's first pixel."""
    from scipy import ndimage
    structure = np.ones((3, 3), bool) if cfg.connectivity == 8 else ndimage.generate_binary_structure(2, 1)
    mask = np.nan_to_num(np.asarray(zc, np.float64), nan=-np.inf) >= cfg.cell_dbz
    lab, n = ndimage.label(mask, structure=structure)
    if n == 0:
        return lab, 0
    sizes = np.bincount(lab.ravel(), minlength=n + 1)
    keep = sizes >= cfg.min_pixels
    keep[0] = False
    remap = np.zeros(n + 1, np.int64)
    remap[keep] = np.arange(1, int(keep.sum()) + 1)
    return remap[lab], int(keep.sum())


def frame_cells(zc, dx, dy, cfg: CellGrowthConfig, *, eth=None, model: ModelColumns | None = None) -> tuple[np.ndarray, list]:
    """Label one frame and measure each cell.

    ``zc`` composite reflectivity (dBZ); ``eth`` per-column echo-top height (m ASL, NaN for none) or None;
    ``model`` the 3-D state the environment, cloud-base updraft and cloud top are read from (None for radar
    without a gridded environment).  Updraft width is 0 (not NaN) when the environment is valid and no footprint
    column reaches ``updraft_w`` at the LCL height.  Returns the label image and one dict per cell (index = label - 1).
    """
    zc = np.asarray(zc, np.float64)
    ny, nx = zc.shape
    lab, n = label_cells(zc, cfg)
    cells = []
    if n == 0:
        return lab, cells
    clear = ~(np.nan_to_num(zc, nan=-np.inf) >= cfg.cell_dbz)
    jj, ii = np.meshgrid(np.arange(nx), np.arange(ny))
    for c in range(1, n + 1):
        m = lab == c
        npx = int(m.sum())
        area = npx * dx * dy
        r_eq = math.sqrt(area / math.pi)
        ci, cj = float(ii[m].mean()), float(jj[m].mean())
        cell = {"label": c, "pixels": npx, "area_km2": area / 1e6, "width_km": 2.0 * r_eq / 1e3,
                "ci": ci, "cj": cj, "max_dbz": float(np.nanmax(zc[m])),
                "edge": bool(m[0].any() or m[-1].any() or m[:, 0].any() or m[:, -1].any() or np.isnan(zc[_ring1(m)]).any()),
                "eth_m": math.nan, "updraft_width_km": math.nan, "w_cb_max": math.nan, "cloud_top_m": math.nan,
                "cloud_depth_m": math.nan, "env_points": 0, "mucape": math.nan, "sqrt2cape": math.nan,
                "z_lcl": math.nan, "rh_mid": math.nan, "bwd06": math.nan}
        if eth is not None:
            e = np.asarray(eth, np.float64)[m]
            cell["eth_m"] = float(np.nanmax(e)) if np.isfinite(e).any() else math.nan
        if model is not None:
            r = np.hypot((ii - ci) * dy, (jj - cj) * dx)
            ring = (r > r_eq + cfg.annulus_inner_km * 1e3) & (r <= r_eq + cfg.annulus_outer_km * 1e3) & clear
            cell["env_points"] = int(ring.sum())
            if cell["env_points"] >= cfg.min_env_points:
                prof = {k: (None if getattr(model, k) is None else getattr(model, k)[:, ring].mean(axis=1))
                        for k in ("p", "t", "qv", "z", "u", "v")}
                cell.update(environment(prof["p"], prof["t"], prof["qv"], prof["z"], prof["u"], prof["v"], cfg))
            if model.w is not None and math.isfinite(cell["z_lcl"]):
                wcb = interp_height(model.w[:, m], model.z[:, m], cell["z_lcl"])
                nup = int(np.sum(wcb >= cfg.updraft_w))
                cell["updraft_width_km"] = 2.0 * math.sqrt(nup * dx * dy / math.pi) / 1e3
                cell["w_cb_max"] = float(np.nanmax(wcb)) if np.isfinite(wcb).any() else math.nan
            if model.qcond is not None:
                cloudy = (model.qcond[:, m] >= cfg.cloud_q).any(axis=1)
                if cloudy.any():
                    k = int(np.nonzero(cloudy)[0].max())
                    cell["cloud_top_m"] = float(model.z[k][m].max())
                    if math.isfinite(cell["z_lcl"]):
                        cell["cloud_depth_m"] = cell["cloud_top_m"] - cell["z_lcl"]
        cells.append(cell)
    return lab, cells


def _ring1(m) -> np.ndarray:
    """The 4-neighbours of a mask outside it (a cell next to missing data counts as an edge cell)."""
    d = m.copy()
    d[1:] |= m[:-1]
    d[:-1] |= m[1:]
    d[:, 1:] |= m[:, :-1]
    d[:, :-1] |= m[:, 1:]
    return d & ~m


# --------------------------------------------------------------------------- tracking
def track(labels, cells, dx, dy, dt_s, cfg: CellGrowthConfig) -> list[dict]:
    """Link per-frame cells into tracks.

    Candidates of a cell at frame t are the frame t-1 cells it overlaps; with none, those whose centroid lies within
    ``max_speed_ms * dt_s``.  Its predecessor is the candidate with most overlap pixels (ties and the no-overlap
    case: nearest centroid).  When several cells claim one predecessor, the one with most overlap (then nearest)
    continues it and the others start new tracks marked ``split``; a cell with more than one candidate continues its
    predecessor and the other candidates' tracks end marked ``merged``.  A track is ``complete`` when it did not
    begin as a split, did not end by merging, never touches the domain edge or missing data, and starts after the
    first and ends before the last frame.  As in Varble et al. (2024), only the split-born and the absorbed tracks
    are excluded: the parent of a split and the survivor of a merge stay complete.
    """
    nt = len(labels)
    reach = cfg.max_speed_ms * dt_s
    owner: list[list[int]] = []
    tracks: list[dict] = []
    for t in range(nt):
        cur = cells[t]
        own = [-1] * len(cur)
        if t == 0 or not cells[t - 1]:
            for i in range(len(cur)):
                own[i] = _new_track(tracks, t, i, born_first=(t == 0))
            owner.append(own)
            continue
        prev = cells[t - 1]
        a, b = labels[t - 1].ravel(), labels[t].ravel()
        both = (a > 0) & (b > 0)
        ov = np.zeros((len(prev) + 1, len(cur) + 1), np.int64)
        np.add.at(ov, (a[both], b[both]), 1)
        choice, cands = [], []
        for i, c in enumerate(cur):
            dist = np.array([math.hypot((c["ci"] - p["ci"]) * dy, (c["cj"] - p["cj"]) * dx) for p in prev])
            o = ov[1:, i + 1]
            cand = np.nonzero(o > 0)[0] if (o > 0).any() else np.nonzero(dist <= reach)[0]
            cands.append(cand)
            if cand.size == 0:
                choice.append((-1, 0, math.inf))
                continue
            best = min(cand, key=lambda k: (-o[k], dist[k]))
            choice.append((int(best), int(o[best]), float(dist[best])))
        claimed: dict[int, list[int]] = {}
        for i, (k, _, _) in enumerate(choice):
            if k >= 0:
                claimed.setdefault(k, []).append(i)
        for k, users in claimed.items():
            users.sort(key=lambda i: (-choice[i][1], choice[i][2]))
            tid = owner[t - 1][k]
            own[users[0]] = tid
            tracks[tid]["members"].append((t, users[0]))
            for i in users[1:]:
                own[i] = _new_track(tracks, t, i)
                tracks[own[i]]["split"] = True
        for i in range(len(cur)):
            if own[i] < 0:
                own[i] = _new_track(tracks, t, i)
        for i, cand in enumerate(cands):
            for k in cand:
                if k != choice[i][0] and owner[t - 1][k] not in own:
                    tracks[owner[t - 1][k]]["merged"] = True
        owner.append(own)
    for tr in tracks:
        t_end = tr["members"][-1][0]
        tr["alive_at_end"] = t_end == nt - 1
        tr["edge"] = any(cells[t][i]["edge"] for t, i in tr["members"])
        tr["complete"] = not (tr["split"] or tr["merged"] or tr["edge"] or tr["born_first"] or tr["alive_at_end"])
    return tracks


def _new_track(tracks, t, i, born_first=False) -> int:
    tracks.append({"members": [(t, i)], "split": False, "merged": False, "born_first": born_first})
    return len(tracks) - 1


def track_summary(tracks, cells, dt_s) -> list[dict]:
    """One row per track: lifetime maxima of width, updraft width, echo top and cloud depth; environment at
    initiation (the track's first frame)."""
    rows = []
    for n, tr in enumerate(tracks):
        mem = [cells[t][i] for t, i in tr["members"]]
        first = mem[0]

        def lmax(key):
            vals = np.array([c[key] for c in mem], np.float64)
            return float(np.nanmax(vals)) if np.isfinite(vals).any() else math.nan

        rows.append({"track": n, "t0": tr["members"][0][0], "frames": len(mem), "lifetime_s": (len(mem) - 1) * dt_s,
                     "complete": tr["complete"], "split": tr["split"], "merged": tr["merged"], "edge": tr["edge"],
                     "width_km": lmax("width_km"), "updraft_width_km": lmax("updraft_width_km"),
                     "eth_km": lmax("eth_m") / 1e3, "cloud_depth_km": lmax("cloud_depth_m") / 1e3,
                     "max_dbz": lmax("max_dbz"), "w_cb_max": lmax("w_cb_max"),
                     **{k: first[k] for k in ("mucape", "sqrt2cape", "z_lcl", "rh_mid", "bwd06", "env_points")}})
    return rows


# --------------------------------------------------------------------------- regression
def fit_mlr(rows, depth="eth_km", predictors=("width_km", "rh_mid", "sqrt2cape", "bwd06"), *, lmg=True) -> dict:
    """OLS of ``depth`` on ``predictors`` (raw units, intercept added) over rows with every value finite.

    Returns n, coefficients with standard errors, t and two-sided p, standardized coefficients, r2 and, with
    ``lmg``, each predictor's share of r2 averaged over all orderings (Lindeman, Merenda & Gold 1980)."""
    from scipy import stats
    y = np.array([r[depth] for r in rows], np.float64)
    x = np.array([[r[k] for k in predictors] for r in rows], np.float64).reshape(len(rows), len(predictors))
    ok = np.isfinite(y) & np.isfinite(x).all(axis=1)
    y, x = y[ok], x[ok]
    n, p = x.shape
    out = {"depth": depth, "predictors": list(predictors), "n": int(n)}
    if n < p + 3 or np.any(np.std(x, axis=0) == 0) or np.std(y) == 0:
        out["refused"] = f"need >= {p + 3} cells with varying finite values (have {n})"
        return out
    a = np.column_stack([np.ones(n), x])
    beta, *_ = np.linalg.lstsq(a, y, rcond=None)
    resid = y - a @ beta
    dof = n - p - 1
    s2 = float(resid @ resid) / dof
    cov = s2 * np.linalg.pinv(a.T @ a)
    se = np.sqrt(np.diag(cov))
    tval = beta / np.where(se > 0, se, np.nan)
    pval = 2.0 * stats.t.sf(np.abs(tval), dof)
    r2 = _r2(x, y)
    std = beta[1:] * np.std(x, axis=0, ddof=1) / np.std(y, ddof=1)
    out.update(r2=r2, intercept=float(beta[0]),
               coef={k: {"b": float(beta[j + 1]), "se": float(se[j + 1]), "t": float(tval[j + 1]),
                         "p": float(pval[j + 1]), "std_b": float(std[j])} for j, k in enumerate(predictors)})
    if lmg:
        out["lmg"] = dict(zip(predictors, _lmg(x, y)))
    return out


def _r2(x, y) -> float:
    if x.shape[1] == 0:
        return 0.0
    a = np.column_stack([np.ones(len(y)), x])
    beta, *_ = np.linalg.lstsq(a, y, rcond=None)
    res = y - a @ beta
    return float(1.0 - (res @ res) / np.sum((y - y.mean()) ** 2))


def _lmg(x, y) -> list[float]:
    p = x.shape[1]
    r2 = {(): 0.0}
    for k in range(1, p + 1):
        for s in combinations(range(p), k):
            r2[s] = _r2(x[:, s], y)
    share = []
    for j in range(p):
        others = [i for i in range(p) if i != j]
        tot = 0.0
        for k in range(p):
            w = math.factorial(k) * math.factorial(p - k - 1) / math.factorial(p)
            for s in combinations(others, k):
                tot += w * (r2[tuple(sorted(s + (j,)))] - r2[s])
        share.append(float(tot))
    return share


def regressions(rows, cfg: CellGrowthConfig, depth="eth_km", width="width_km") -> dict:
    """The diagnostic's three fits over complete tracks: all cells, narrow (width < narrow_km), wide (> wide_km)."""
    keep = [r for r in rows if r["complete"]]
    preds = tuple(width if k == "width_km" else k for k in cfg.predictors)
    narrow = [r for r in keep if r[width] < cfg.narrow_km]
    wide = [r for r in keep if r[width] > cfg.wide_km]
    return {"depth": depth, "width": width, "complete_tracks": len(keep),
            "all": fit_mlr(keep, depth, preds), "narrow": fit_mlr(narrow, depth, preds), "wide": fit_mlr(wide, depth, preds)}


def score(model_fits: dict, radar_fits: dict) -> dict:
    """Model against radar on the width-depth slope (all cells) and the mid-level RH slope of narrow cells:
    each metric's model and radar coefficient, difference, ratio and z = diff / sqrt(se_m^2 + se_r^2)."""
    out = {}
    for name, fit, key in (("width_depth_slope", "all", None), ("narrow_rh_sensitivity", "narrow", "rh_mid")):
        mf, rf = model_fits[fit], radar_fits[fit]
        m = mf.get("coef", {}).get(key or model_fits["width"])
        r = rf.get("coef", {}).get(key or radar_fits["width"])
        if m is None or r is None:
            out[name] = {"refused": mf.get("refused") or rf.get("refused") or "predictor missing"}
            continue
        diff = m["b"] - r["b"]
        se = math.hypot(m["se"], r["se"])
        out[name] = {"model": m["b"], "radar": r["b"], "diff": diff, "ratio": m["b"] / r["b"] if r["b"] else math.nan,
                     "z": diff / se if se > 0 else math.nan, "n_model": mf["n"], "n_radar": rf["n"]}
    return out


# --------------------------------------------------------------------------- driver
@dataclass
class Frames:
    """A time series on one grid: composite dBZ (nt, ny, nx), optional echo tops (m ASL) and model states."""
    zc: list
    dx: float
    dy: float
    dt_s: float
    eth: list | None = None
    model: list | None = None
    meta: dict = field(default_factory=dict)


def diagnose(frames: Frames, cfg: CellGrowthConfig | None = None, *, depth="eth_km", width="width_km") -> dict:
    """Label, measure, track, summarise and regress one series.  Returns a JSON-ready dict.  A frame that is all
    NaN (no radar scan) is missing: tracks that start just after or end just before it are incomplete."""
    cfg = cfg or CellGrowthConfig()
    labels, cells = [], []
    for t in range(len(frames.zc)):
        lab, cs = frame_cells(frames.zc[t], frames.dx, frames.dy, cfg,
                              eth=None if frames.eth is None else frames.eth[t],
                              model=None if frames.model is None else frames.model[t])
        labels.append(lab)
        cells.append(cs)
    tracks = track(labels, cells, frames.dx, frames.dy, frames.dt_s, cfg)
    missing = {t for t, z in enumerate(frames.zc) if not np.any(~np.isnan(np.asarray(z, np.float64)))}
    for tr in tracks:
        if tr["members"][0][0] - 1 in missing or tr["members"][-1][0] + 1 in missing:
            tr["gap"] = True
            tr["complete"] = False
    rows = track_summary(tracks, cells, frames.dt_s)
    return {"schema": SCHEMA, "config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in asdict(cfg).items()},
            "meta": frames.meta, "frames": len(frames.zc), "cells": sum(len(c) for c in cells), "tracks": rows,
            "fits": regressions(rows, cfg, depth=depth, width=width)}
