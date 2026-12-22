"""The column route's rqvdynten/rthdynten against MPAS v8.4.2's formula (mpas_atm_time_integration.F:2767-2796)."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
pytestmark = pytest.mark.gpu

NLEV, NCOL, SOLVE = 7, 19, 15


def _case(monotonic=True):
    from woof.hex.cuda_backend import KernelCache

    rng = np.random.default_rng(4)

    def field(low, high, *lead):
        return rng.uniform(low, high, (*lead, NLEV, NCOL)).astype(np.float32)

    host = dict(before=field(0, 0.02, 3), after=field(-1e-4, 0.02, 3), source=field(-1e-6, 1e-6, 3),
                rho=field(0.3, 1.2), theta_m=field(280, 340), rate=field(-1e-3, 1e-3))
    driver = SimpleNamespace(config=SimpleNamespace(config_monotonic=monotonic),
                             regional_v841=SimpleNamespace(n_cells_solve=SOLVE), cache=KernelCache())
    return host, {name: cp.asarray(value) for name, value in host.items()}, driver


def _call(a, driver, source):
    from woof.hex.moisture_forcing_v841 import transport_rates

    return transport_rates(driver, outer=SimpleNamespace(scalars=a["before"], rho=a["rho"]), transported=a["after"],
                           source=source, theta_m=a["theta_m"], modified_theta_rate=a["rate"], dt=30.0)


@pytest.mark.parametrize("with_source", [False, True])
def test_the_rates_are_mpas_words(with_source):
    host, a, driver = _case()
    heating, vapour = _call(a, driver, a["source"] if with_source else None)
    one, dt = np.float32(1), np.float32(30)
    rv, rd = np.float32(461.6), np.float32(287)
    before = host["before"][0].copy()
    if with_source:  # the limiter leaves the physics source in scalars_1, so the rate is advection alone
        before[:, :SOLVE] += (dt * host["source"][0] / host["rho"])[:, :SOLVE]
    want = (host["after"][0] - before) / dt
    fac = one / (one + (rv / rd) * host["after"][0])
    local = host["theta_m"] * fac
    dry = fac * (host["rate"] - local * rv / rd * want)
    dry[:, SOLVE:] = host["rate"][:, SOLVE:]
    assert np.abs(want).max() > 0
    np.testing.assert_array_equal(cp.asnumpy(vapour), want)
    np.testing.assert_array_equal(cp.asnumpy(heating), dry)
    for name, value in a.items():  # nothing the step carries is touched
        np.testing.assert_array_equal(cp.asnumpy(value), host[name])


def test_without_the_limiter_the_zero_rate_stays():
    _host, a, driver = _case(monotonic=False)
    assert _call(a, driver, None) is None
