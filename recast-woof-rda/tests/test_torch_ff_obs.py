"""RDA's global observation operators in emulated float64 (``device_obs`` with ``ff.FF64``, FU-S3b).

THE BREAKAGES THESE PREVENT:
  - a double-float cost or cotangent that is float32 in disguise: all five families with Huber VarQC equal the host
    float64 ``GlobalObsOperator`` to 1e-13 (Jo) and 1e-11 (cotangent), against float32's 1e-7 / 3e-5, on the CPU and
    on the Metal GPU, from double-float fields and from the model's float32 fields;
  - a double-float chain whose gradient is not the cost's: J(v) = v.v/2 + Jo(x_b + B v) with B and the operators in
    ff64 passes the centred Taylor test at ``CHAIN_TAYLOR_RTOL`` (1e-7; steepest descent 1e-9), where the float64
    host chain's own floor is 3e-12 / 2.5e-9 and float32's gate is 0.05;
  - a nondeterministic double-float adjoint: the cotangent is bitwise the same call after call.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from test_torch_device_b import LEVELS_HPA, SMALL, _host_b, _tables  # noqa: E402
from test_torch_device_obs import N_CELLS, NZ, _setup, _slot  # noqa: E402
from woof_rda.engines.global_4dvar.global_obs_ops import GlobalObsOperator  # noqa: E402
from woof_rda.torch_model.background_error import B_KEYS  # noqa: E402
from woof_rda.torch_model.device_b import DeviceLatLonBalancedB  # noqa: E402
from woof_rda.torch_model.device_obs import DeviceObsOperator, metrics_to_host  # noqa: E402
from woof_rda.torch_model.ff import FF, FF64, dot  # noqa: E402

MPS = getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available()
DEVICES = ["cpu"] + [pytest.param("mps", marks=pytest.mark.skipif(not MPS, reason="needs the Metal GPU (torch MPS)"))]
KEYS = ("u", "v", "T", "qv", "p", "p_sfc")
#: measured (CPU and Metal, 2026-12-20): best centred ratio 8e-12 (steepest descent) and 1.5e-8 (a random direction,
#: |g.d| ~ 1e-6 |J|); the float64 host chain: 3e-12 and 2.5e-9
CHAIN_TAYLOR_RTOL = 1e-7
CHAIN_TAYLOR_SD_RTOL = 1e-9


@pytest.mark.parametrize("dev", DEVICES)
def test_ff64_operator_equals_the_host_float64_operator(dev):
    host, x = _setup()
    jo_h, m_h, cot_h = host.eval_cost_and_cotangent(x)
    op = DeviceObsOperator(host, NZ, N_CELLS, dev, FF64)
    xf = {k: FF.from_float64(x[k], dev) for k in KEYS}
    x_exact = {**x, **{k: xf[k].numpy() for k in KEYS}}        # the values the pairs hold
    jo_h, m_h, cot_h = host.eval_cost_and_cotangent(x_exact)
    jo, m, cot = op.eval_cost_and_cotangent(xf)
    assert isinstance(jo, FF) and abs(float(jo) - jo_h) <= 1e-13 * abs(jo_h)
    md = metrics_to_host(m)
    for fam, mh in m_h.items():
        assert md[fam]["n_accepted"] == mh["n_accepted"] and md[fam]["n_obs"] == mh["n_obs"], fam
        for k in ("jo", "rmse", "norm_rmse"):
            assert md[fam][k] == pytest.approx(mh[k], rel=1e-12, abs=1e-14), (fam, k)
    for k, want in cot_h.items():
        got = cot[k].numpy()
        assert got.shape == np.shape(want)
        np.testing.assert_allclose(got, want, rtol=0, atol=1e-11 * max(np.abs(want).max(), 1e-30), err_msg=k)
    again = op.eval_cost_and_cotangent(xf)[2]
    assert all(torch.equal(again[k].hi, cot[k].hi) and torch.equal(again[k].lo, cot[k].lo) for k in cot)


@pytest.mark.parametrize("dev", DEVICES)
def test_ff64_operator_reads_the_models_float32_fields(dev):
    """The model hands over float32 fields; the operator reads them as exact double-floats (lo = 0)."""
    host, x = _setup()
    x32 = {k: torch.as_tensor(x[k]).to(torch.float32) for k in KEYS}
    jo_h, _, cot_h = host.eval_cost_and_cotangent({**x, **{k: x32[k].double().numpy() for k in KEYS}})
    jo, _, cot = DeviceObsOperator(host, NZ, N_CELLS, dev, FF64).eval_cost_and_cotangent(
        {k: t.to(dev) for k, t in x32.items()})
    assert abs(float(jo) - jo_h) <= 1e-13 * abs(jo_h)
    for k, want in cot_h.items():
        np.testing.assert_allclose(cot[k].numpy(), want, rtol=0, atol=1e-11 * max(np.abs(want).max(), 1e-30))


def _chain(dev):
    """J(v) = v.v / 2 + Jo(x_b + B v) on the B's lat-lon grid, B and the operators in ff64."""
    tables = _tables()
    nc, nz = tables.n_cells, LEVELS_HPA.size
    xyz = tables.mesh_xyz
    lat, lon = np.arcsin(xyz[:, 2]), np.arctan2(xyz[:, 1], xyz[:, 0])
    lev = (LEVELS_HPA * 100.0)[:, None]
    bg = {"u": 10.0 + 8.0 * np.cos(lat)[None] + 0 * lev, "v": 3.0 * np.sin(lon)[None] + 0 * lev,
          "T": 290.0 - 60.0 * (1.0 - lev / 1e5) + 0 * lat[None], "qv": 1e-2 * (lev / 1e5) ** 3 + 0 * lat[None],
          "p": np.repeat(lev, nc, axis=1), "p_sfc": 100500.0 + 0 * lat,
          "z_mid": np.repeat(np.linspace(100.0, 20000.0, nz)[:, None], nc, axis=1), "z_sfc": 0 * lat + 50.0}
    hostop = GlobalObsOperator(xyz, bg, _slot(np.random.default_rng(5)), huber_delta=2.0)
    B = DeviceLatLonBalancedB(_host_b(**SMALL), dev, FF64)
    op = DeviceObsOperator(hostop, nz, nc, dev, FF64)
    bgf = {k: FF.from_float64(bg[k], dev) for k in KEYS}

    def J(v, grad=False):
        dx = B.forward(v)
        phys = {**bgf, **{k: bgf[k] + dx[k] for k in B_KEYS}}
        jo, _, cot = op.eval_cost_and_cotangent(phys)
        j = 0.5 * dot(v, v) + jo
        return (j, v + B.adjoint({k: cot[k] for k in B_KEYS})) if grad else j

    return B, J


@pytest.mark.parametrize("dev", DEVICES)
def test_ff64_chain_passes_the_taylor_test_near_float64(dev):
    B, J = _chain(dev)
    n = B.total_size
    v0 = FF.from_float64(0.3 * np.random.default_rng(1).normal(size=n), dev)
    _, g0 = J(v0, True)
    gh = g0.numpy()
    for name, d, tol in (("steepest_descent", -gh, CHAIN_TAYLOR_SD_RTOL),
                         ("random", np.random.default_rng(2).normal(size=n), CHAIN_TAYLOR_RTOL)):
        dF = FF.from_float64(d / np.linalg.norm(d), dev)
        gd = float(dot(g0, dF))
        ratios = []
        for s in (1e-3, 1e-4, 1e-5):
            eps = s * math.sqrt(n)
            ratios.append(float(J(v0 + dF * eps) - J(v0 - dF * eps)) / (2.0 * eps * gd))
        best = min(ratios, key=lambda r: abs(r - 1.0))
        assert abs(best - 1.0) < tol, (name, ratios)
