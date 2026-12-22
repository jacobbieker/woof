"""The column route's rqvdynten/rthdynten against MPAS v8.4.2's formula (mpas_atm_time_integration.F:2767-2796)."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
from woof import backend  # noqa: E402

try:
    _CARDS = 0 if backend.active() == "host" else cp.cuda.runtime.getDeviceCount()
except Exception:   # no driver or no visible card: these checks need one
    _CARDS = 0
if not _CARDS:
    pytest.skip("needs a CUDA card or Metal", allow_module_level=True)

pytestmark = pytest.mark.gpu

NLEV, NCOL, SOLVE = 7, 19, 15


@pytest.fixture(autouse=True)
def _default_mode(monkeypatch):
    from woof import wrf_exact

    monkeypatch.setattr(wrf_exact, "ENABLED", False)
    monkeypatch.delenv("WOOF_HEX_MPAS_LB1", raising=False)
    monkeypatch.delenv("WOOF_PHYSICS_EXACT", raising=False)


def _case(monotonic=True, regional=False):
    from woof.hex.cuda_backend import KernelCache

    rng = np.random.default_rng(4)

    def field(low, high, *lead):
        return rng.uniform(low, high, (*lead, NLEV, NCOL)).astype(np.float32)

    host = dict(before=field(0, 0.02, 3), after=field(-1e-4, 0.02, 3), source=field(-1e-6, 1e-6, 3),
                rho=field(0.3, 1.2), theta_m=field(280, 340), rate=field(-1e-3, 1e-3))
    zone = cp.asarray(np.where(np.arange(NCOL) % 5 == 0, 7, 0).astype(np.int32) * regional)
    driver = SimpleNamespace(config=SimpleNamespace(config_monotonic=monotonic), cache=KernelCache(),
                             regional_v841=SimpleNamespace(n_cells_solve=SOLVE, bdy_mask_cell=zone))
    return host, {name: cp.asarray(value) for name, value in host.items()}, driver


def _call(a, driver, source, flag=None):
    from woof.hex.moisture_forcing_v841 import transport_rates

    flag = cp.zeros(1, cp.int32) if flag is None else flag
    return transport_rates(driver, outer=SimpleNamespace(scalars=a["before"], rho=a["rho"]), transported=a["after"],
                           source=source, theta_m=a["theta_m"], modified_theta_rate=a["rate"], dt=30.0, flag=flag)


def _expected(host, with_source, kind=np.float32):
    one, dt = kind(1), kind(30)
    rv, rd = kind(np.float32(461.6)), kind(np.float32(287))
    ratio = kind(np.float32(461.6) / np.float32(287))
    h = {name: value.astype(kind) for name, value in host.items()}
    before = h["before"][0].copy()
    if with_source:  # the limiter leaves the physics source in scalars_1, so the rate is advection alone
        before[:, :SOLVE] += (dt * h["source"][0] / h["rho"])[:, :SOLVE]
    vapour = (h["after"][0] - before) / dt
    fac = one / (one + ratio * h["after"][0])
    heating = fac * (h["rate"] - h["theta_m"] * fac * rv / rd * vapour)
    heating[:, SOLVE:] = h["rate"][:, SOLVE:]
    return heating, vapour


@pytest.mark.parametrize("with_source", [False, True])
def test_the_rates_are_mpas_words(with_source):
    from woof.hex import numerics

    host, a, driver = _case()
    heating, vapour = map(cp.asnumpy, _call(a, driver, a["source"] if with_source else None))
    dry, want = _expected(host, with_source)
    assert np.abs(want).max() > 0
    np.testing.assert_array_equal(vapour, want)
    assert numerics.is_strict()  # the hex conftest's mode
    np.testing.assert_array_equal(heating, dry)
    for name, value in a.items():  # nothing the step carries is touched
        np.testing.assert_array_equal(cp.asnumpy(value), host[name])


def test_the_binary64_forward_has_the_same_formula():
    host, a, driver = _case()
    driver.cache = None  # its cache compiles no FP32 source
    got = _call({name: value.astype(cp.float64) for name, value in a.items()}, driver,
                a["source"].astype(cp.float64))
    for value, want in zip(got, _expected(host, True, np.float64)):
        assert value.dtype == cp.float64
        np.testing.assert_allclose(cp.asnumpy(value), want, rtol=1e-12)


@pytest.mark.parametrize("switch", ["wrf_exact", "run", "driver", "lb1"])
def test_the_boundary_zone_forces_no_convection(monkeypatch, switch):
    """Rings relaxed to the lateral boundary give zero in correct mode; every exact spelling keeps MPAS's words."""
    from woof import wrf_exact

    _host, a, driver = _case(regional=True)
    zone = cp.asnumpy(driver.regional_v841.bdy_mask_cell) > 0
    masked = [cp.asnumpy(v) for v in _call(a, driver, a["source"])]
    if switch == "wrf_exact":
        monkeypatch.setattr(wrf_exact, "ENABLED", True)
    elif switch == "run":
        monkeypatch.setenv("WOOF_PHYSICS_EXACT", "1")
    elif switch == "driver":
        driver.physics_mode_v841 = "exact"
    else:
        monkeypatch.setenv("WOOF_HEX_MPAS_LB1", "0")
    native = [cp.asnumpy(v) for v in _call(a, driver, a["source"])]
    for value, full in zip(masked, native):
        assert not value[:, zone].any() and full[:, zone].any()
        np.testing.assert_array_equal(value[:, ~zone], full[:, ~zone])


def test_a_rate_that_is_not_finite_sets_the_flag():
    _host, a, driver = _case()
    flag = cp.zeros(1, cp.int32)
    _call(a, driver, None, flag)
    assert int(flag[0]) == 0
    a["rate"][2, 3] = np.nan
    _call(a, driver, None, flag)
    assert int(flag[0]) == 1


def test_without_the_limiter_the_zero_rate_stays():
    _host, a, driver = _case(monotonic=False)
    assert _call(a, driver, None) is None
