"""RDA's global observation operators on the device (woof_rda.torch_model.device_obs).

THE BREAKAGES THESE PREVENT:
  - the device cost or cotangent drifting from the host's: all five families (raob, aircraft, surface, satellite
    winds, GNSS-RO) with Huber VarQC, in float64 on the CPU, equal ``GlobalObsOperator.eval_cost_and_cotangent`` to
    rounding, and in float32 to float32 rounding;
  - different QC: the surface gross check, the upper-air wind gross check and a mask set after construction give the
    host's accepted counts;
  - a nondeterministic adjoint: the cotangent is bitwise the same call after call (on the Metal GPU when present);
  - the float64 host path changing: the host operator's output is bitwise unchanged by building the device copy.
"""
from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from woof_rda.engines.global_4dvar.balanced_hybrid_b import fibonacci_sphere_nodes  # noqa: E402
from woof_rda.engines.global_4dvar.global_obs_ops import (  # noqa: E402
    GlobalObsOperator,
    GlobalObsSlot,
    GpsroObsSet,
    SatWindObsSet,
    SurfaceObsSet,
    UpperAirObsSet,
)
from woof_rda.torch_model.device_obs import DeviceObsOperator, metrics_to_host  # noqa: E402

N_CELLS, NZ = 500, 8
MPS = getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available()


def _phys(rng, scale=1.0):
    xyz, lat, lon = fibonacci_sphere_nodes(N_CELLS)
    lev = np.linspace(100000.0, 15000.0, NZ)[:, None]
    phys = {"u": 10.0 + 8.0 * np.cos(lat)[None] + scale * rng.normal(size=(NZ, N_CELLS)),
            "v": 3.0 * np.sin(lon)[None] + scale * rng.normal(size=(NZ, N_CELLS)),
            "T": 290.0 - 60.0 * (1.0 - lev / 1e5) + scale * rng.normal(size=(NZ, N_CELLS)),
            "qv": np.clip(1e-2 * (lev / 1e5) ** 3 + 1e-4 * scale * rng.normal(size=(NZ, N_CELLS)), 0.0, None),
            "p": np.repeat(lev, N_CELLS, axis=1) * (1.0 + 1e-3 * rng.normal(size=(NZ, N_CELLS))),
            "p_sfc": 100500.0 + 300.0 * rng.normal(size=N_CELLS),
            "z_mid": np.repeat(np.linspace(100.0, 13000.0, NZ)[:, None], N_CELLS, axis=1),
            "z_sfc": np.abs(200.0 * rng.normal(size=N_CELLS))}
    return xyz, phys


def _upper(rng, n, family, vars_=("u", "v", "T", "qv")):
    vn = np.array([vars_[i % len(vars_)] for i in range(n)])
    val = {"u": 12.0, "v": 1.0, "T": 250.0, "qv": 2e-3}
    obs = np.array([val[v] for v in vn]) + rng.normal(size=n) * np.array([{"qv": 1e-3}.get(v, 6.0) for v in vn])
    obs[:3] += 60.0 * (vn[:3] != "qv")                                   # gross winds and outliers for Huber
    sig = np.array([{"qv": 1e-3, "T": 1.0}.get(v, 2.5) for v in vn])
    cls = SatWindObsSet if family == "satwnd" else UpperAirObsSet
    kw = {} if family == "satwnd" else {"family": "global_" + family}
    return cls(lat_deg=rng.uniform(-80, 80, n), lon_deg=rng.uniform(0, 360, n), p_pa=rng.uniform(20000, 95000, n),
               var_name=vn, obs_val=obs, sigma=sig, **kw)


def _slot(rng):
    n_s = 60
    vn = np.array([("p_sfc", "T", "qv", "u", "v")[i % 5] for i in range(n_s)])
    base = {"p_sfc": 100400.0, "T": 288.0, "qv": 8e-3, "u": 5.0, "v": 0.0}
    sobs = np.array([base[v] for v in vn]) + rng.normal(size=n_s)
    sobs[0] += 5000.0                                                    # fails the surface gross check
    sfc = SurfaceObsSet(lat_deg=rng.uniform(-70, 70, n_s), lon_deg=rng.uniform(0, 360, n_s),
                        elev_m=np.abs(300.0 * rng.normal(size=n_s)), var_name=vn, obs_val=sobs,
                        sigma=np.array([{"p_sfc": 100.0, "qv": 1e-3}.get(v, 1.5) for v in vn]))
    ro = GpsroObsSet(lat_deg=rng.uniform(-80, 80, 40), lon_deg=rng.uniform(0, 360, 40), z_m=rng.uniform(500, 12000, 40),
                     obs_N=rng.uniform(80, 300, 40), sigma=np.full(40, 3.0))
    return GlobalObsSlot(step=0, raob=_upper(rng, 80, "raob"), aircraft=_upper(rng, 50, "aircraft", ("u", "v", "T")),
                         sfc=sfc, satwnd=_upper(rng, 40, "satwnd", ("u", "v")), gpsro=ro)


def _setup():
    rng = np.random.default_rng(11)
    xyz, bg = _phys(rng, 0.0)
    host = GlobalObsOperator(xyz, bg, _slot(rng), huber_delta=2.0)
    host.ops["global_raob"].qc_mask[5] = 0.0                            # a mask set after construction
    _, x = _phys(np.random.default_rng(12), 1.0)
    return host, x


def _dev_phys(x, device, dtype):
    return {k: torch.as_tensor(x[k], dtype=torch.float64).to(device=device, dtype=dtype)
            for k in ("u", "v", "T", "qv", "p", "p_sfc")}


def _compare(host, x, device, dtype, rtol):
    jo_h, m_h, cot_h = host.eval_cost_and_cotangent(x)
    dev = DeviceObsOperator(host, NZ, N_CELLS, device, dtype)
    jo_d, m_d, cot_d = dev.eval_cost_and_cotangent(_dev_phys(x, device, dtype))
    assert abs(float(jo_d) - jo_h) <= rtol * abs(jo_h)
    md = metrics_to_host(m_d)
    assert set(md) == set(m_h) == {"global_raob", "global_aircraft", "global_sfc", "global_satwnd", "global_gpsro"}
    for fam, m in m_h.items():
        assert md[fam]["n_obs"] == m["n_obs"] and md[fam]["n_accepted"] == m["n_accepted"], fam
        for k in ("jo", "rmse", "norm_rmse"):
            assert md[fam][k] == pytest.approx(m[k], rel=rtol, abs=1e-12), (fam, k)
    for k, want in cot_h.items():
        got = cot_d[k].cpu().double().numpy()
        assert got.shape == np.shape(want)
        np.testing.assert_allclose(got, want, rtol=rtol, atol=rtol * max(np.abs(want).max(), 1e-30), err_msg=k)
    return dev, m_h


def test_float64_on_cpu_equals_the_host_operator_and_its_masks():
    host, x = _setup()
    _, m = _compare(host, x, "cpu", torch.float64, 1e-10)
    assert m["global_sfc"]["n_accepted"] < m["global_sfc"]["n_obs"]          # the surface gross check
    assert m["global_raob"]["n_accepted"] < m["global_raob"]["n_obs"]        # wind gross check + the later mask


def test_float32_on_cpu_agrees_with_the_host_operator():
    host, x = _setup()
    _compare(host, x, "cpu", torch.float32, 2e-4)


def test_float64_host_path_is_unchanged_by_the_device_copy():
    host, x = _setup()
    jo1, _, c1 = host.eval_cost_and_cotangent(x)
    DeviceObsOperator(host, NZ, N_CELLS, "cpu", torch.float32)
    jo2, _, c2 = host.eval_cost_and_cotangent(x)
    assert jo1 == jo2 and all(np.array_equal(c1[k], c2[k]) and c2[k].dtype == np.float64 for k in c1)


@pytest.mark.skipif(not MPS, reason="needs the Metal GPU (torch MPS)")
def test_mps_float32_agrees_and_the_cotangent_is_deterministic():
    host, x = _setup()
    dev, _ = _compare(host, x, "mps", torch.float32, 2e-4)
    phys = _dev_phys(x, "mps", torch.float32)
    _, _, a = dev.eval_cost_and_cotangent(phys)
    _, _, b = dev.eval_cost_and_cotangent(phys)
    assert all(torch.equal(a[k].cpu(), b[k].cpu()) for k in a)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA card")
def test_cuda_float64_equals_the_host_operator():
    host, x = _setup()
    _compare(host, x, "cuda", torch.float64, 1e-10)
