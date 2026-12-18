"""Fit the WIS2 AMSU-A brightness temperature -> NNJA antenna temperature table.

WIS2 relays EUMETSAT's Metop AMSU-A with the antenna-pattern correction
applied (brightness temperature); NNJA's ``1bamua``, which HealDA learnt on, is
antenna temperature. Both archives hold the same footprints, so the
correction is undone empirically: per (satellite, channel, field of view) a
least-squares line TA = a + b * TB over co-located footprints (same
satellite and field of view, times within 2 s, positions within 0.05
degrees).

A channel is used only where the line holds on footprints it was not fitted
to: fitted on even minutes, its residual on odd minutes (robust standard
deviation, 1.4826 x the median absolute deviation, the median over fields of
view) must not exceed ``--threshold`` (default 0.1 K), and the held-out
residuals beyond 1 K (pooled over fields of view) must be at most
``--max-tail`` of them (default 0.02). The second test catches a channel
whose core fits but whose pairs disagree by whole scan lines (Metop-C
channel 8, 2026-11: about 8% of lines off by 1-2 K, no WIS2-side predictor
of which). The written coefficients are then refitted on every pair.

    python -m tools.fit_wis2_amsua_ta --nnja amsua.parquet [--out woof/obs/data/wis2_amsua_ta.json]

``amsua.parquet``: Earth2Studio ``NNJAObsSat(layout="wide")`` ``amsua`` rows
(any window inside NNJA's and the WIS2 archive's); the window fitted is the
frame's time span.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
from collections import Counter
from pathlib import Path

import numpy as np

from woof.obs import wis2
from woof.obs import wis2_e2s_sat as sat

TIME_TOLERANCE_S = 2
POSITION_TOLERANCE_DEG = 0.05
MIN_PAIRS = 50
POSITIONS = 30
CHANNELS = 15


def _robust_sd(x):
    x = np.asarray(x, float)
    return float(1.4826 * np.median(np.abs(x - np.median(x)))) if x.size else float("nan")


def pairs(nnja, root, counts):
    """Co-located (TA, TB, satellite, fov, time) of the frame's window."""
    import pandas as pd
    start = pd.Timestamp(nnja["time"].min()).to_pydatetime()
    end = pd.Timestamp(nnja["time"].max()).to_pydatetime()
    table, channels = sat.mw_frame(root, "amsua_tb", start, end, counts)
    w = table.to_pandas()
    wis = pd.DataFrame({"sat": w["satellite"].astype(str), "t": w["time"].astype("datetime64[s]").astype(np.int64),
                        "fov": w["scan_position"].astype("float64").fillna(-1).astype(int), "lat": w["lat"].astype(float),
                        "lon": w["lon"].astype(float), "i": np.arange(len(w))})
    arc = pd.DataFrame({"sat": nnja["satellite"].astype(str).to_numpy(),
                        "t": pd.to_datetime(nnja["time"]).to_numpy().astype("datetime64[s]").astype(np.int64),
                        "fov": nnja["scan_position"].astype("float64").fillna(-1).astype(int).to_numpy(),
                        "lat_n": nnja["lat"].astype(float).to_numpy(), "lon_n": nnja["lon"].astype(float).to_numpy(),
                        "j": np.arange(len(nnja))})
    m = pd.merge_asof(wis.sort_values("t"), arc.sort_values("t"), on="t", by=["sat", "fov"],
                      tolerance=TIME_TOLERANCE_S, direction="nearest").dropna(subset=["j"])
    dlon = np.mod(m["lon"] - m["lon_n"] + 180.0, 360.0) - 180.0
    dist = np.hypot(m["lat"] - m["lat_n"], dlon * np.cos(np.radians(m["lat"])))
    m = m[dist < POSITION_TOLERANCE_DEG]
    tb = np.stack(w["observation_amsua_tb"].to_numpy())[m["i"].to_numpy()].astype(float)
    ta = np.stack(nnja["observation_amsua"].to_numpy())[m["j"].astype(int).to_numpy()].astype(float)
    counts["pairs"] = int(len(m))
    return ta, tb, m["sat"].to_numpy(), m["fov"].to_numpy(), m["t"].to_numpy(), (start, end)


def _json_floats(values, digits):
    """Nested lists of rounded values, null where unfitted (strict JSON has no NaN; the reader reads null as NaN)."""
    return [[None if not np.isfinite(v) else float(np.round(v, digits)) for v in row] for row in np.asarray(values)]


def fit(ta, tb, sats, fov, t, threshold, max_tail=1.0):
    """``{satellite: {a, b, n, heldout_sd_k, heldout_tail_1k, used}}`` (a, b, n: channel x field of view)."""
    odd = (t // 60) % 2 == 1
    out = {}
    for name in sorted(set(sats)):
        a = np.full((CHANNELS, POSITIONS), np.nan)
        b = np.full((CHANNELS, POSITIONS), np.nan)
        n = np.zeros((CHANNELS, POSITIONS), int)
        heldout = np.full(CHANNELS, np.nan)
        tail = np.full(CHANNELS, np.nan)
        for c in range(CHANNELS):
            residuals, beyond = [], []
            for f in range(1, POSITIONS + 1):
                sel = (sats == name) & (fov == f) & np.isfinite(ta[:, c]) & np.isfinite(tb[:, c])
                if sel.sum() < MIN_PAIRS:
                    continue
                train, test = sel & ~odd, sel & odd
                if train.sum() >= MIN_PAIRS // 2 and test.sum() >= MIN_PAIRS // 2:
                    slope, intercept = np.polyfit(tb[train, c], ta[train, c], 1)
                    r = ta[test, c] - (intercept + slope * tb[test, c])
                    residuals.append(_robust_sd(r))
                    beyond.append(np.abs(r) > 1.0)
                b[c, f - 1], a[c, f - 1] = np.polyfit(tb[sel, c], ta[sel, c], 1)
                n[c, f - 1] = int(sel.sum())
            if residuals:
                heldout[c] = float(np.median(residuals))
                tail[c] = float(np.concatenate(beyond).mean())
        used = np.isfinite(heldout) & (heldout <= threshold) & (tail <= max_tail)
        out[name] = {"a": _json_floats(a, 6), "b": _json_floats(b, 8), "n": n.tolist(),
                     "heldout_sd_k": [None if not np.isfinite(h) else round(float(h), 4) for h in heldout],
                     "heldout_tail_1k": [None if not np.isfinite(h) else round(float(h), 4) for h in tail],
                     "used": used.tolist()}
    return out


def main(argv=None) -> int:
    import pyarrow.parquet as pq
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--nnja", required=True, help="Earth2Studio NNJAObsSat wide amsua frame (Parquet)")
    p.add_argument("--out", default=str(sat.AMSUA_TA_TABLE))
    p.add_argument("--threshold", type=float, default=0.1, help="held-out robust residual limit, K (default 0.1)")
    p.add_argument("--max-tail", type=float, default=0.02,
                   help="largest held-out fraction of residuals beyond 1 K (default 0.02)")
    p.add_argument("--snapshot", help="WIS2 Icechunk snapshot (default main's head)")
    args = p.parse_args(argv)
    nnja = pq.read_table(args.nnja).replace_schema_metadata(None).to_pandas()
    root, snapshot = wis2.open_store(snapshot=args.snapshot)
    counts = Counter()
    ta, tb, sats, fov, t, (start, end) = pairs(nnja, root, counts)
    table = {
        "method": "TA = a + b * TB per (satellite, channel, field of view): least squares over footprints in both "
                  "WIS2 (EUMETSAT, brightness temperature) and NNJA 1bamua (antenna temperature), matched by "
                  f"satellite, field of view, time within {TIME_TOLERANCE_S} s and position within "
                  f"{POSITION_TOLERANCE_DEG} degrees; a channel is used where the median over fields of view of the "
                  "held-out robust residual (fitted on even minutes, tested on odd) is at most threshold_k and at most "
                  "max_tail of the held-out residuals exceed 1 K",
        "source": "tools/fit_wis2_amsua_ta.py",
        "window": [start.isoformat(), end.isoformat()],
        "snapshot": snapshot,
        "threshold_k": args.threshold,
        "max_tail": args.max_tail,
        "pairs": counts["pairs"],
        "fitted": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "satellites": fit(ta, tb, sats, fov, t, args.threshold, args.max_tail),
    }
    Path(args.out).write_text(json.dumps(table, separators=(",", ":")) + "\n", encoding="utf-8")
    for name, entry in table["satellites"].items():
        print(name, "held-out sd (K) by channel:", entry["heldout_sd_k"])
        print(name, "held-out fraction beyond 1 K:", entry["heldout_tail_1k"])
        print(name, "left out:", [i + 1 for i, u in enumerate(entry["used"]) if not u])
    print("pairs", counts["pairs"], "window", table["window"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
