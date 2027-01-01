"""RRFS NSSL two-moment (mp_nssl2m) on the device: the words of two calls over convective columns.

The strict unit is bitwise to native MPAS on CUDA; on Metal it is the same unit translated
(woof.backend.translate), and its words are CUDA's.  The digest was taken on CUDA (RTX 3070, sm_86)
and Metal (Apple M-series) gives the same.
"""
import hashlib

import numpy as np
import pytest

#: sha256 of every output word of the two calls below, strict numerics (CUDA and Metal alike)
STRICT_WORDS = {
    "nssl2m": "60eaa29e38d3ab2a9b145e6b60c4d491569ec48a67a5e456f1dba2292d7b2495",
    "nssl3m": "bde81f70086b56c3c1c134b7f1187e7317cf484c3f0d137b8c9d4cdfa06a5064",
}


def columns(moments, nc=24, nz=40):
    """Convective columns (cloud, rain, ice, snow, graupel and hail with their numbers) and their arrays."""
    from woof.hex.mpasphys.rrfs import mp_nssl2m as m
    rng = np.random.default_rng(7)
    z = np.linspace(0.0, 15000.0, nz + 1)
    zc, dz = 0.5 * (z[1:] + z[:-1]), np.diff(z)
    temperature = np.where(zc < 11000, 300.0 - 0.0065 * zc, 300.0 - 0.0065 * 11000)
    p = 100000.0 * np.exp(-zc / 8000.0)
    pi = (p / 1e5) ** (287.0 / 1004.0)
    rho = p / (287.0 * temperature)
    qvs = 0.622 * 611.2 * np.exp(17.67 * (temperature - 273.15) / (temperature - 29.65)) / p
    a = rng.uniform(0.2, 1.5, nc)

    def col(profile, scale):
        return (profile[:, None] * scale[None, :]).astype(np.float32)
    cloud = np.exp(-((zc - 3000) / 1500) ** 2)
    rain = np.exp(-((zc - 1500) / 1500) ** 2)
    ice = np.exp(-((zc - 9000) / 2000) ** 2)
    mid = np.exp(-((zc - 6000) / 2000) ** 2)
    ones = np.ones(nc)
    fields = {
        "th_p": col(temperature / pi, ones) + rng.normal(0, 0.3, (nz, nc)).astype(np.float32),
        "qv_p": col(qvs, rng.uniform(0.7, 1.05, nc)),
        "qc_p": col(1e-3 * cloud, a), "qr_p": col(5e-4 * rain, a), "qi_p": col(2e-4 * ice, a),
        "qs_p": col(4e-4 * ice, a), "qg_p": col(1e-3 * mid, a), "qh_p": col(3e-4 * mid, a),
        "nc_p": col(3e8 * cloud, a), "nr_p": col(3e3 * rain, a), "ni_p": col(1e5 * ice, a),
        "ns_p": col(1e4 * ice, a), "ng_p": col(1e3 * mid, a), "nh_p": col(30 * mid, a),
        "nccn_p": col(5e8 * np.ones(nz), ones), "volg_p": col(2e-6 * mid, a), "volh_p": col(4e-7 * mid, a),
        "zrw_p": col(1e-15 * rain, a), "zgw_p": col(1e-14 * mid, a), "zhw_p": col(1e-14 * mid, a),
        "rho_p": col(rho, ones), "pres_p": col(p, ones), "pi_p": col(pi, ones), "dz_p": col(dz, ones),
        "w_p": col(3 * mid, rng.uniform(-1, 3, nc)),
    }
    groups = dict(m.PREPARED_FIELDS)
    if moments == "nssl3m":
        groups["state"] += ("zrw_p", "zgw_p", "zhw_p")
    zeros = {"surface": (7, nc), "diagnostics": (4, nz, nc), "refl1km": (nc,), "rainprod": (nz, nc),
             "evapprod": (nz, nc)}
    return {n: np.zeros(zeros[n], np.float32) if n in zeros else np.stack([fields[k] for k in members])
            for n, members in groups.items()}


def run_words(moments):
    """Every output word of two calls (two microphysics substeps each), in a fixed order."""
    import cupy as cp
    from woof.hex.mpasphys.rrfs import mp_nssl2m as m
    from woof.hex.mpasphys.rrfs.nssl_math import source
    arrays = {k: cp.asarray(v) for k, v in columns(moments).items()}
    runtime = m.Nssl2Moment(shared_math_source=source(), moments=moments)
    runtime.initialize()
    words = []
    for step in (1, 2):
        errors = runtime.run(arrays, nt=step, nmicro=2, diagnose=1, dbz_due=1, reqc=1, reqi=1, reqs=1, dt=30.0)
        assert not cp.asnumpy(errors).any(), "the original NSSL reached STOP or wrf_error_fatal"
        words += [cp.asnumpy(arrays[k]) for k in sorted(arrays)]
    return words


@pytest.mark.parametrize("moments", sorted(STRICT_WORDS))
def test_strict_words_on_the_device(moments):
    from woof.hex import numerics
    if numerics.mode() != "strict":
        pytest.skip("the pinned words are the strict unit's")
    words = run_words(moments)
    assert all(np.isfinite(w).all() for w in words)
    digest = hashlib.sha256(b"".join(w.tobytes() for w in words)).hexdigest()
    assert digest == STRICT_WORDS[moments]
