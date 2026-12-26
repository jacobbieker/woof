"""woof per-step wrfout frames vs native multi-frame wrfout: words and magnitudes (mp=88 oracle)."""
import json, re, sys
from datetime import datetime
from pathlib import Path
import numpy as np
from netCDF4 import Dataset
native, woofdir, out, step_s = sys.argv[1], Path(sys.argv[2]), sys.argv[3], float(sys.argv[4])
N = Dataset(native); N.set_auto_maskandscale(False)
times = ["".join(t.astype(str)) for t in N.variables["Times"][:]]
t0 = datetime.strptime(times[0], "%Y-%m-%d_%H:%M:%S")
pat = re.compile(r"wrfout_d01_(\d{4}-\d{2}-\d{2})_(\d{2})[_:](\d{2})[_:](\d{2})$")
frames = {}
for p in sorted(woofdir.rglob("wrfout_d01_*")):
    m = pat.match(p.name)
    if m:
        v = datetime.strptime(f"{m[1]} {m[2]}:{m[3]}:{m[4]}", "%Y-%m-%d %H:%M:%S")
        frames[int(round((v - t0).total_seconds() / step_s))] = p
names = ["U", "V", "W", "T", "MU", "P", "QVAPOR", "QCLOUD", "QRAIN", "QICE", "QSNOW", "QGRAUP",
         "QNICE", "QNRAIN", "QNCLOUD", "QNWFA", "QNIFA", "QNGRAUPEL", "QVGRAUPEL", "RAINNC", "SNOWNC", "GRAUPELNC", "SR"]
res = {}
for step, path in sorted(frames.items()):
    W = Dataset(path); W.set_auto_maskandscale(False)
    row = {}
    for n in names:
        if n not in N.variables or n not in W.variables:
            row[n] = "absent:" + ("native" if n not in N.variables else "woof"); continue
        x = np.asarray(N.variables[n][step]).astype(np.float64); y = np.asarray(W.variables[n][:]).astype(np.float64)
        if y.ndim == x.ndim + 1: y = y[0]
        if x.shape != y.shape: row[n] = f"shape {x.shape} {y.shape}"; continue
        d = np.abs(x - y); scale = max(float(np.abs(x).max()), 1e-30)
        row[n] = dict(diff_words=int((x != y).sum()), words=int(x.size), max_abs=float(d.max()),
                      max_abs_over_max=float(d.max() / scale), native_max=float(np.abs(x).max()),
                      native_sum=float(x.sum()), woof_sum=float(y.sum()))
    res[step] = row
    W.close()
json.dump(res, open(out, "w"), indent=1)
last = max(res)
for n, v in res[last].items():
    print(last, n, v if isinstance(v, str) else {k: (round(val, 6) if isinstance(val, float) else val) for k, val in v.items()})
