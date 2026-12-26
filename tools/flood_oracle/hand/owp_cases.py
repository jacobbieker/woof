"""The NOAA-OWP/inundation-mapping oracle for woof.hex.flood.hand's rating-curve depth (build_hand.sh runs it).

``extract INUNDATION_PY OUT_PY`` copies the numeric core of ``tools/inundation.py`` at the pin, verbatim, into a
scratch module: ``__subset_hydroTable_to_forecast`` (the hydroTable rating-curve interpolation, ``np.interp`` of
the forecast discharge into each HydroID's stage-discharge table) and ``_fast_inundate`` (depth = stage - HAND
where the cell's HydroID matched, HAND >= 0 and the depth reaches ``min_value``), with the two exceptions they
raise.  Nothing else of the file (raster I/O, HUC windows, mosaicking) is copied or run.

``run CORE_PY HAND_FIXTURE_DIR OUT_DIR`` builds, for each EF5 HAND fixture, a synthetic catchment raster, a
hydroTable and five forecasts, runs the scratch core as ``inundate`` does for a float32 REM and an int32 catchment
raster (``process_int16=False``, ``min_value=0.03048``, catchment nodata 0) with the fixture's HAND as the REM,
and writes one ``owp_<case>.npz`` with the inputs in woof's form and the oracle depths.  Run it with
``python -I`` from outside the inundation-mapping checkout.
"""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import sys
from pathlib import Path

import numpy as np

PIN = "afce9e4e44ec800767c308cf331f5d25662dbe35"
#: sha256 of tools/inundation.py at the pin.
INUNDATION_SHA256 = "87c3c306e96066933c04e3cc167c501a00cc07747d2a7610cc0f47ebacd07c9d"
FUNCTIONS = ("hydroTableHasOnlyLakes", "NoForecastFound", "__subset_hydroTable_to_forecast", "_fast_inundate")
HEADER = '''"""Scratch copy of the numeric core of NOAA-OWP/inundation-mapping tools/inundation.py at
afce9e4e44ec800767c308cf331f5d25662dbe35 (Apache-2.0), extracted verbatim by owp_cases.py."""
from typing import List, Optional, Tuple, Union

import numpy as np
import pandas as pd

'''
HYDRO_IDS = (1001, 1002, 1003, 1004, 1005, 1006, 1007)
NO_FORECAST, LAKE = 1006, 1007
MIN_VALUE = 0.03048
FORECASTS = 5


def extract(source, out):
    text = Path(source).read_text(encoding="utf-8")
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    if digest != INUNDATION_SHA256:
        sys.exit(f"tools/inundation.py sha256 {digest} is not the pinned file's")
    tree = ast.parse(text)
    found = {node.name: ast.get_source_segment(text, node) for node in tree.body
             if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in FUNCTIONS}
    missing = [f for f in FUNCTIONS if f not in found]
    if missing:
        sys.exit(f"not in tools/inundation.py: {missing}")
    Path(out).write_text(HEADER + "\n\n".join(found[f] for f in FUNCTIONS) + "\n", encoding="utf-8")
    print(f"inundation.py sha256 {digest}")


def _load(core):
    spec = importlib.util.spec_from_file_location("owp_core", core)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _tables(rng):
    """Per HydroID (stage, discharge) rows: varied lengths, a flat run, a single row, a three-row table."""
    rows = {}
    stage = np.round(np.arange(40) * 0.3048, 4)
    rows[1001] = (stage[:20], np.cumsum(rng.uniform(0.5, 30.0, 20)) - 0.5)
    q = np.cumsum(rng.uniform(1.0, 20.0, 15))
    q[5:8] = q[5]  # repeated discharges (a flat run of the curve)
    rows[1002] = (stage[:15], q)
    rows[1003] = (np.array([1.25]), np.array([12.0]))
    rows[1004] = (stage[:3] + 0.1, np.array([0.0, 4.0, 9.5]))
    rows[1005] = (stage, np.cumsum(rng.uniform(0.2, 60.0, 40)))
    rows[NO_FORECAST] = (stage[:10], np.cumsum(rng.uniform(1.0, 5.0, 10)))
    rows[LAKE] = (stage[:10], np.cumsum(rng.uniform(1.0, 5.0, 10)))
    return rows


def _forecasts(rows, rng):
    """Five discharge sets (m3/s by HydroID): interior, outside the tables, on table points, NaN, large."""
    out = []
    ids = [h for h in HYDRO_IDS if h != NO_FORECAST]
    out.append({h: float(rng.uniform(rows[h][1][0], rows[h][1][-1])) if rows[h][1].size > 1 else 7.0 for h in ids})
    out.append({h: (-3.0 if i % 2 else float(rows[h][1][-1]) * 4.0) for i, h in enumerate(ids)})
    out.append({h: float(rows[h][1][min(5, rows[h][1].size - 1)]) for h in ids})
    out.append({h: (np.nan if h in (1001, 1003, 1005) else float(rows[h][1][-1]) * 0.5) for h in ids})
    out.append({h: float(rows[h][1][-1]) * 1.0e3 for h in ids})
    return out


def _catchments(z):
    """A HydroID per cell: by the cell's drainage node, with unassigned (0), no-forecast and lake cells."""
    ny, nx = z["dem"].shape
    grid = np.zeros((ny, nx), np.int32)
    n = z["node_x"].size
    for i in range(n):
        if i % 11 == 10:
            continue
        hid = HYDRO_IDS[int(z["node_channel_index"][i]) % 5]
        if i % 13 == 12:
            hid = NO_FORECAST
        elif i % 17 == 16:
            hid = LAKE
        grid[z["node_y"][i], z["node_x"][i]] = hid
    return grid


def run(core, hand_dir, out_dir):
    import pandas as pd
    owp = _load(core)
    subset = getattr(owp, "__subset_hydroTable_to_forecast")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for k, path in enumerate(sorted(Path(hand_dir).glob("*.npz"))):
        z = dict(np.load(path))
        rng = np.random.default_rng(500 + k)
        rows = _tables(rng)
        records = []
        for hid in HYDRO_IDS:
            for s, q in zip(*rows[hid]):
                records.append({"HUC": "00000001", "feature_id": str(5000 + hid), "HydroID": str(hid),
                                "stage": float(s), "precalb_discharge_cms": float(q), "discharge_cms": float(q),
                                "LakeID": 7 if hid == LAKE else -999})
        table = pd.DataFrame.from_records(records).set_index(["HUC", "feature_id", "HydroID"])
        catchment = _catchments(z)
        ny, nx = catchment.shape
        rem0 = np.full((ny, nx), np.float32(-9999.0), np.float32)
        rem0[z["node_y"], z["node_x"]] = z["node_elev_diff"]
        m = max(r[0].size for r in rows.values())
        stage_table = np.full((len(HYDRO_IDS), m), np.nan)
        discharge_table = np.full((len(HYDRO_IDS), m), np.nan)
        for c, hid in enumerate(HYDRO_IDS):
            if hid == LAKE:
                continue  # inundate drops lake rows: woof's table row is empty
            s, q = rows[hid]
            stage_table[c, :s.size], discharge_table[c, :q.size] = s, q
        cat_index = np.full((ny, nx), -1, np.int32)
        for c, hid in enumerate(HYDRO_IDS):
            cat_index[catchment == hid] = c
        flows, keys, stages, depths = [], [], [], []
        for f in _forecasts(rows, rng):
            forecast = pd.DataFrame({"feature_id": [str(5000 + h) for h in f], "discharge": list(f.values())})
            forecast = forecast.set_index("feature_id")
            (key, value), _hucs = subset(table, forecast, None, False, False)
            rem, cat = rem0.copy(), catchment.copy()
            rem, _ = owp._fast_inundate(rem, cat, (key, value), np.int32(0), MIN_VALUE)
            flows.append([f.get(h, np.nan) for h in HYDRO_IDS])
            keys.append(np.pad(key.astype(np.int64), (0, len(HYDRO_IDS) - key.size), constant_values=-1))
            stages.append(np.pad(value, (0, len(HYDRO_IDS) - value.size), constant_values=np.nan))
            depths.append(rem)
        np.savez_compressed(out_dir / f"owp_{path.stem}.npz", hydro_ids=np.array(HYDRO_IDS, np.int64),
                            catchment=catchment, catchment_index=cat_index, rem=rem0, stage_table=stage_table,
                            discharge_table=discharge_table, discharge=np.array(flows, np.float64),
                            keys=np.array(keys), stages=np.array(stages, np.float32),
                            depth=np.array(depths, np.float32), min_value=np.float64(MIN_VALUE))


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "extract":
        extract(sys.argv[2], sys.argv[3])
    elif len(sys.argv) == 5 and sys.argv[1] == "run":
        run(sys.argv[2], sys.argv[3], sys.argv[4])
    else:
        sys.exit("usage: owp_cases.py extract INUNDATION_PY OUT_PY | run CORE_PY HAND_FIXTURE_DIR OUT_DIR")
