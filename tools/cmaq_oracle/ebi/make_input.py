"""Input points for run_ebi: python make_input.py OUT.  Surface to stratosphere, day and night, sea and land, clean to
polluted; the last points are made so that the solver has to halve its step."""
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
CLEAN = {"O3": 3.5e-2, "H2O2": 1e-3, "NO2": 1e-4, "NO": 3e-5, "HNO3": 1e-4, "HCHO": 5e-4, "CO": 1e-1, "ALD": 1e-4,
         "ACD": 2e-4, "ACT": 8e-4, "PAN": 1e-4, "SO2": 5e-5, "ETH": 1e-3, "ISO": 1e-4, "ECH4": 1.8, "HC3": 1e-3,
         "ORA1": 1e-4, "MOH": 1e-3, "OP1": 3e-4}
DIRTY = {"O3": 6e-2, "NO": 2e-2, "NO2": 3e-2, "HONO": 1e-3, "CO": 6e-1, "SO2": 5e-3, "HC3": 2e-2, "HC5": 8e-3,
         "TOL": 4e-3, "XYL": 3e-3, "OLT": 3e-3, "OLI": 1e-3, "ETE": 4e-3, "HCHO": 5e-3, "ALD": 2e-3, "ISO": 3e-3,
         "API": 5e-4, "LIM": 3e-4, "SESQ": 1e-4, "BEN": 1e-3, "EOH": 5e-3, "VROCP6ARO": 5e-4, "HC10": 1e-3}


def points(mech, count, seed):
    rng = np.random.default_rng(seed)
    ns, nj, nh = len(mech["species"]), len(mech["photolysis"]), len(mech["surface"])
    index = {n: i for i, n in enumerate(mech["species"])}
    out = np.zeros((count, 7 + nj + nh + ns), np.float32)
    for k in range(count):
        height = [0.0, 0.0, 1.0, 3.0, 8.0, 16.0, 25.0, 0.5][k % 8]
        t = max(205.0, 300.0 - 6.5 * height) + rng.uniform(-15, 10)
        p = 101325.0 * np.exp(-height / 7.6) * rng.uniform(0.96, 1.01)
        qv = 0.018 * np.exp(-height / 2.0) * rng.uniform(0.1, 1.0)
        sea = float(k % 3 == 0)
        out[k, :7] = (t, p, qv, p / (287.0 * t), sea * 0.9, sea * 0.1 * (k % 2), 0.3 * sea * (k % 4 == 0))
        sun = 0.0 if k % 4 == 3 else rng.uniform(0.05, 1.0)
        out[k, 7:7 + nj] = sun * 10.0 ** rng.uniform(-5.0, -0.5, nj)
        out[k, 7 + nj:7 + nj + nh] = 10.0 ** rng.uniform(-6.0, -2.0, nh) * (height < 5.0)
        gas = 10.0 ** rng.uniform(-12.0, -6.0, ns)
        for table, scale in ((CLEAN, 1.0), (DIRTY, float(k % 2 == 1 and height < 2.0))):
            for name, value in table.items():
                if scale:
                    gas[index[name]] = value * 10.0 ** rng.uniform(-0.4, 0.4)
        if height > 12.0:
            gas[index["O3"]] = rng.uniform(0.5, 8.0)
        for i, particle in enumerate(mech["particle"]):
            if particle:
                gas[i] = 10.0 ** rng.uniform(-3.0, 1.0)
        out[k, 7 + nj + nh:] = gas
    return out


def write(path, seconds, table):
    with open(path, "wb") as f:
        np.array([len(table), seconds], np.int32).tofile(f)
        table.tofile(f)


if __name__ == "__main__":
    mech = json.loads((ROOT / "woof/cmaq/data/cracmm2.json").read_text())
    write(sys.argv[1], 450, points(mech, 40, 20261228))
