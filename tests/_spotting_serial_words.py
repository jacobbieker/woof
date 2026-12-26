"""Serial against parallel firebrand kernels, for a child process.

Imports no conftest (it pins strict numerics); see
test_sfire_spotting_compact_history_parallel.py.
"""
from __future__ import annotations

import os
import sys

import numpy as np

import woof.backend

woof.backend.install()


def _floats(rng, shape):
    a = rng.uniform(-5, 5, shape).astype(np.float32)
    a.ravel()[::7] = -0.0
    a.ravel()[3::11] = np.nan
    return a


def _check(name, got, want):
    import cupy as cp
    g, w = cp.asnumpy(got), cp.asnumpy(want)
    assert g.dtype == w.dtype and g.tobytes() == w.tobytes(), name


def check_compact():
    import cupy as cp
    from woof.core import sfire_spotting as sp
    rng = np.random.default_rng(20261221)
    for capacity in (1, 7, 256, 257, 5000, 100000):
        for live in (0.0, 0.02, 0.5, 0.97, 1.0):
            ident = rng.integers(1, 1 << 30, (3, capacity)).astype(np.int32)
            dead = rng.uniform(size=capacity) >= live
            ident[0, dead] = rng.integers(-3, 1, int(dead.sum()))
            args = (_floats(rng, (3, capacity)), _floats(rng, (5, capacity)), ident, np.array([9, capacity, 0], np.int32))
            want = [cp.asarray(a) for a in args]
            got = [cp.asarray(a) for a in args]
            sp._launch("sfire_spotting_compact", 1, (*want, np.int32(capacity)))
            sp.compact_particles(*got, work=cp.asarray(rng.integers(-9, 9, capacity).astype(np.int32)))
            for name, g, w in zip(("coordinates", "properties", "identifiers", "control"), got, want):
                _check((capacity, live, name), g, w)


def check_history():
    import cupy as cp
    from woof.core import sfire_spotting as sp
    rng = np.random.default_rng(20261222)
    for (ny, nx), sr_x, sr_y, pad in (((4, 6), 2, 3, 0), ((37, 51), 5, 4, 2), ((138, 138), 5, 5, 2)):
        for kind in ("none", "burnt", "full", "ragged", "fraction", "infinite"):
            for crosswalk in (False, True):
                fy, fx, padded = ny * sr_y, nx * sr_x, (ny + 8, nx + 8)
                fine = dict(fire_area=rng.uniform(0, 1, (fy, fx + pad)).astype(np.float32),
                            fgip=rng.uniform(0.05, 2, (fy, fx + pad)).astype(np.float32),
                            fmc_g=rng.uniform(0, 0.4, (fy, fx + pad)).astype(np.float32),
                            nfuel_cat=rng.integers(1, 15, (fy, fx + pad)).astype(np.float32))
                if kind != "burnt":
                    fine["fire_area"][:, fx // 3:] = 0.0
                if kind == "infinite":  # -(fmc / -0) gives an infinite risk
                    fine["fgip"][::3, ::2] = -0.0
                hist = np.zeros(padded, np.float32)
                if kind != "none":
                    hits = rng.uniform(size=padded) < 0.3
                    hist[hits] = rng.integers(1, 9, int(hits.sum()))
                    if kind in ("ragged", "infinite"):
                        hist[::5, ::3] = -2.0
                        hist[1::5, ::3] = 0.75
                    if kind == "fraction":  # every count truncates to 0: the total is 0
                        hist[hits] = 0.75
                data = {key: _floats(rng, padded) for key in sp.COARSE_REAL_FIELDS}
                data.update(fs_count_landed_hist=hist, fs_landing_mask=rng.integers(0, 2, padded).astype(np.int32))
                want = {key: cp.asarray(value) for key, value in data.items()}
                got = {key: cp.asarray(value) for key, value in data.items()}
                views = {key: cp.asarray(value)[:, :fx] for key, value in fine.items()}
                keys = ("fire_area", "fgip", "fmc_g", "nfuel_cat")
                sp._launch("sfire_spotting_history", 1, (*[views[key] for key in keys],
                    *[want[key] for key in ("fs_fire_area", "fs_fuel_spotting_risk", "fs_count_landed_hist",
                                            "fs_landing_mask", "fs_frac_landed", "fs_spotting_lkhd")],
                    *map(np.int32, (nx, ny, sr_x, sr_y, crosswalk, *[views[key].strides[0] // 4 for key in keys]))))
                sp.landing_history(views, got, coarse_shape=(ny, nx), sr_x=sr_x, sr_y=sr_y, fuel_crosswalk=crosswalk)
                for key in want:
                    _check((ny, nx, kind, crosswalk, key), got[key], want[key])
                # the kernel reached the pass this case is for
                full = cp.asnumpy(want["fs_fuel_spotting_risk"]).tobytes() != data["fs_fuel_spotting_risk"].tobytes()
                assert full == (kind not in ("none", "burnt")), kind
                likelihood = cp.asnumpy(want["fs_spotting_lkhd"])
                if kind == "fraction":
                    assert np.isnan(cp.asnumpy(want["fs_frac_landed"])).any()
                if kind == "infinite" and ny > 4:
                    assert np.isnan(likelihood).any()


if __name__ == "__main__":
    assert os.environ["GPUWM_NUMERICS"] == sys.argv[2]
    {"compact": check_compact, "history": check_history}[sys.argv[1]]()
    print("WORDS-EQUAL")
