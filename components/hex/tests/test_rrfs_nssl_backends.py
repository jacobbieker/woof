"""RRFS's NSSL two-moment scheme gives CUDA's answer on every backend.

Forty-eight storm columns (rain, ice, snow, graupel and hail from none to 8 g/kg) take four 15 s steps.  The columns and
CUDA's strict answer are stored in data/rrfs_nssl_reference.npz.

THE BREAKAGE THIS PREVENTS.  The scheme's source keeps its module in a struct with a base; Metal's translator could not
read it, and an RRFS run with this scheme stopped at its first compile, after the start was prepared.

``WOOF_HEX_NUMERICS=strict python components/hex/tests/test_rrfs_nssl_backends.py OUT.npz`` writes the reference again on CUDA."""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import woof  # noqa: F401  (chooses the backend before anything imports cupy)

REFERENCE = Path(__file__).parent / "data" / "rrfs_nssl_reference.npz"
FIELDS = ("th", "qv", "qc", "qr", "qi", "qs", "qg", "qh", "nc", "nr", "ni", "ns", "ng", "nh", "nn", "vg", "vh")
OUTPUTS = ("state", "surface", "diagnostics", "refl1km", "rainprod", "evapprod")


def columns(nz=40, nc=48):
    height = (np.arange(nz) + 0.5) * 400.0
    temperature = np.maximum(300.0 - 0.0068 * height, 212.0)[:, None] + np.linspace(-1.0, 3.0, nc)
    p = 1.0e5 * np.exp(-height / 8000.0)[:, None] * np.ones(nc)
    exner = (p / 1.0e5) ** (287.04 / 1004.5)
    es = 611.2 * np.exp(17.67 * (temperature - 273.15) / (temperature - 29.65))
    load = np.linspace(0.0, 1.0, nc) * np.exp(-((height - 5000.0) / 3500.0) ** 2)[:, None]
    cold, warm = np.clip((273.15 - temperature) / 15.0, 0, 1), np.clip((temperature - 258.0) / 15.0, 0, 1)
    pick = np.arange(nc)
    f = {name: np.zeros((nz, nc)) for name in FIELDS}
    f["th"], f["qv"] = temperature / exner, np.linspace(0.6, 1.08, nc) * 0.622 * es / (p - es)
    f["qc"], f["nc"] = 2.0e-3 * load * warm, 3.0e8 * (load > 0.01) * warm
    f["qr"], f["nr"] = 4.0e-3 * load * warm, 4.0e3 * load * warm
    f["qi"], f["ni"] = 5.0e-4 * load * cold, 2.0e5 * load * cold
    f["qs"], f["ns"] = 2.0e-3 * load * cold * (pick % 2), 1.0e4 * load * cold * (pick % 2)
    f["qg"], f["ng"] = 8.0e-3 * load * (pick % 3 > 0), 2.0e3 * load * (pick % 3 > 0)
    f["qh"], f["nh"] = 5.0e-3 * load * (pick % 5 == 0), 50.0 * load * (pick % 5 == 0)
    f["nn"] = np.full((nz, nc), 6.0e8)
    f["vg"], f["vh"] = f["qg"] / 500.0, f["qh"] / 850.0
    lift = 12.0 * np.sin(np.pi * np.minimum(height, 12000.0) / 12000.0)[:, None] * np.linspace(-0.3, 1.0, nc)
    return {"state": np.stack([f[n] for n in FIELDS]).astype(np.float32),
            "environment": np.stack([p / (287.04 * temperature), p, exner, np.full_like(p, 400.0), lift]
                                    ).astype(np.float32)}


def run(inputs, steps=4):
    import cupy as cp
    from woof.hex.mpasphys.rrfs import mp_nssl2m as m
    from woof.hex.mpasphys.rrfs.nssl_math import source
    _, nz, nc = inputs["state"].shape
    arrays = {name: cp.asarray(np.ascontiguousarray(inputs[name])) for name in ("state", "environment")}
    arrays |= {name: cp.zeros(shape, cp.float32) for name, shape in dict(
        surface=(7, nc), diagnostics=(4, nz, nc), refl1km=(nc,), rainprod=(nz, nc), evapprod=(nz, nc)).items()}
    scheme = m.Nssl2Moment(shared_math_source=source(), corrections=m.CORRECTIONS)
    for step in range(steps):
        errors = scheme.run(arrays, nt=5 + step, nmicro=1, diagnose=1, dbz_due=1, reqc=1, reqi=1, reqs=1, dt=15.0)
        assert not cp.asnumpy(errors).any()
    return {name: cp.asnumpy(arrays[name]) for name in OUTPUTS}


@pytest.mark.parametrize("mode, allowed", [("strict", 2.0e-5), ("fast", 2.0e-3)])
def test_storm_columns_match_the_cuda_reference(mode, allowed, tmp_path):
    cp = pytest.importorskip("cupy")
    try:
        if cp.cuda.runtime.getDeviceCount() < 1:
            pytest.skip("no device")
    except Exception:  # noqa: BLE001 -- CuPy without a driver
        pytest.skip("no device")
    out = tmp_path / "answer.npz"      # numerics are chosen once per process, and conftest holds this one strict
    subprocess.run([sys.executable, __file__, str(out)], check=True,
                   env=dict(os.environ, WOOF_HEX_NUMERICS=mode, GPUWM_NUMERICS=mode))
    stored, got = np.load(REFERENCE), np.load(out)
    assert str(got["mode"]) == mode
    for name in OUTPUTS:
        want, have = stored[name].astype(np.float64), got[name].astype(np.float64)
        assert np.isfinite(have).all(), name
        # one scale per field and row of fields: a trace amount is judged against the storm's, not against itself
        axes = tuple(range(1, want.ndim)) if name in ("state", "surface", "diagnostics") else None
        scale = np.abs(want).max(axis=axes, keepdims=axes is not None)
        worst = np.max(np.abs(have - want) / np.maximum(scale, 1.0e-30))
        assert worst <= allowed, (name, worst)


if __name__ == "__main__":
    made = columns()
    answer = run(made)
    from woof.hex import numerics
    np.savez_compressed(sys.argv[1], mode=numerics._bind(), **{"in_" + k: v for k, v in made.items()}, **answer)
    for key, value in answer.items():
        print(key, value.shape, np.isfinite(value).all(), value.min(), value.max())
