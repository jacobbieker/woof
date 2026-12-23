"""Hex DFL filter sums on the card (woof.hex.dfi.DflFilter through the WRF route's dfi.cu row kernels).

Held against a NumPy statement of WRF's dfi_accumulate and dfi_array_reset: one REAL product-plus-sum per sample
and field word, one REAL coefficient sum per sample, the division, and MAX(0., .) on the scalars only.  Under
strict numerics (no contraction) the words are equal; fast numerics may fuse the product into the sum.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
import pickle
from types import SimpleNamespace

import numpy as np
import pytest

pytestmark = pytest.mark.gpu

cp = pytest.importorskip("cupy")

from woof.hex import dfi  # noqa: E402


@dataclass(slots=True)
class _State:
    rho: object
    rho_theta: object
    rho_u: object
    rho_w: object
    scalars: object
    time_seconds: float


@dataclass(slots=True)
class _Atmosphere:
    state: _State


def _runtime_or_skip():
    from woof.core import dfi_runtime
    try:
        dfi_runtime.load()
    except (FileNotFoundError, OSError) as error:
        pytest.skip(f"Rust DFI runtime not built: {error}")


def _trajectory(steps, rng):
    levels, cells, edges = 5, 37, 101
    base = dict(rho=rng.random((levels, cells)) + 0.5, rho_theta=300 * rng.random((levels, cells)),
                rho_u=rng.standard_normal((levels, edges)), rho_w=rng.standard_normal((levels + 1, cells)),
                scalars=1e-3 * rng.standard_normal((4, levels, cells)))
    states = []
    for k in range(steps + 1):
        wave = np.float32(np.sin(2 * np.pi * k / 7.0))
        states.append({name: (value * (1 + 0.1 * wave) + 0.01 * wave).astype(np.float32)
                       for name, value in base.items()})
    return states


def _reference(states, weights):
    acc = {name: np.zeros_like(value) for name, value in states[0].items()}
    total = np.float32(0)
    for k, sample in enumerate(states):
        w = np.float32(weights[k])
        for name, value in sample.items():
            acc[name] = (value * w).astype(np.float32) + acc[name]
        total = np.float32(total + w)
    out = {name: (value / total).astype(np.float32) for name, value in acc.items()}
    out["scalars"] = np.maximum(np.float32(0), out["scalars"])
    return out


@pytest.mark.parametrize("nfilter", [0, 2, 7])
def test_filtered_words_are_wrfs_sums(nfilter):
    _runtime_or_skip()
    from woof.numerics import is_strict
    steps, dt = 20, 30.0
    rng = np.random.default_rng(nfilter)
    states = _trajectory(steps, rng)
    leg = dfi.DflFilter(dfi.DfiOptions(dfi_opt=1, dfi_nfilter=nfilter, dfi_cutoff_seconds=300,
                                       dfi_fwdstop_seconds=int(steps * dt)), Path("."))
    leg.bind(dt=dt, steps=steps, cp=cp)
    for k, sample in enumerate(states):
        # a new atmosphere each step, as the dycore commits
        leg.sample(k, _Atmosphere(_State(**{n: cp.asarray(v) for n, v in sample.items()}, time_seconds=k * dt)))
    got = {name: cp.asnumpy(value) for name, value in leg.filtered().items()}
    expected = _reference(states, leg.host_weights)
    for name in dfi.STATE_FIELDS:
        if is_strict():
            np.testing.assert_array_equal(got[name].view(np.uint32), expected[name].view(np.uint32), err_msg=name)
        else:
            np.testing.assert_allclose(got[name], expected[name], rtol=2e-6, atol=1e-9, err_msg=name)
    assert (got["scalars"] >= 0).all() and (got["rho_u"] < 0).any()


def test_a_constant_state_filters_to_itself_and_short_sampling_refuses(tmp_path):
    _runtime_or_skip()
    steps, dt = 12, 60.0
    rng = np.random.default_rng(5)
    constant = {name: value for name, value in _trajectory(0, rng)[0].items()}
    constant["scalars"] = np.abs(constant["scalars"])
    leg = dfi.DflFilter(dfi.DfiOptions(dfi_opt=1, dfi_fwdstop_seconds=int(steps * dt)), tmp_path)
    leg.bind(dt=dt, steps=steps, cp=cp)
    atmosphere = _Atmosphere(_State(**{n: cp.asarray(v) for n, v in constant.items()}, time_seconds=0.0))
    leg.sample(0, atmosphere)
    with pytest.raises(RuntimeError, match="took 1 of its 13 samples"):
        leg.filtered()
    with pytest.raises(RuntimeError, match="sampled 1 states before step 3"):
        leg.sample(3, atmosphere)
    for k in range(1, steps + 1):
        leg.sample(k, atmosphere)
    got = leg.filtered()
    for name, value in constant.items():
        np.testing.assert_allclose(cp.asnumpy(got[name]), value, rtol=1e-6, err_msg=name)

    # finish: saved diagnostics rebuilt from the filtered state, written beside the leg's output
    seen = {}

    class _Dycore:
        atmosphere = _Atmosphere(_State(**{n: cp.asarray(v) for n, v in constant.items()}, time_seconds=720.0))
        regional_v841 = None

        def _rebuild_saved_diagnostics(self, candidate):
            seen["state"] = candidate.state
            return SimpleNamespace(**{name: candidate.state.rho + 1 for name in dfi.SAVED_FIELDS})

    leg.filtered = lambda: {n: cp.asarray(v) for n, v in constant.items()}
    path = leg.finish(_Dycore(), mesh=None, scalar_names=["qv", "qc", "qr", "qi"])
    payload = pickle.loads(path.read_bytes())
    assert payload["schema"] == dfi.SCHEMA and payload["valid_seconds"] == "360"
    np.testing.assert_array_equal(payload["fields"]["theta_m"], constant["rho"] + 1)
    np.testing.assert_array_equal(payload["fields"]["scalars"], constant["scalars"])
    assert seen["state"].time_seconds == 720.0
    assert _Dycore.atmosphere.state.rho is not seen["state"].rho  # the leg's own atmosphere is left as it was


def test_tdfi_backward_pass_filters_the_reversed_run_and_writes_it_reversed_back(tmp_path):
    """TDFI's backward filter: WRF's coefficients for the negative step, velocities reversed back at the end."""
    _runtime_or_skip()
    from woof.core.dfi_runtime import weights
    steps, dt = 12, 300.0
    rng = np.random.default_rng(11)
    states = _trajectory(steps, rng)
    options = dfi.DfiOptions(dfi_opt=3, dfi_bckstop_seconds=-int(steps * dt), dfi_cutoff_seconds=1800)
    leg = dfi.DflFilter(options, tmp_path, window_seconds=int(steps * dt), valid_seconds=-1800, backward=True,
                        name=dfi.BACKWARD_NAME)
    leg.bind(dt=dt, steps=steps, cp=cp)
    np.testing.assert_array_equal(leg.host_weights.view(np.uint32),
                                  weights(int(steps * dt), -dt, 1800, 7).view(np.uint32))
    for k, sample in enumerate(states):
        leg.sample(k, _Atmosphere(_State(**{n: cp.asarray(v) for n, v in sample.items()}, time_seconds=k * dt)))
    expected = _reference(states, leg.host_weights)

    class _Dycore:
        atmosphere = _Atmosphere(_State(**{n: cp.asarray(v) for n, v in states[-1].items()}, time_seconds=3600.0))
        regional_v841 = None

        def _rebuild_saved_diagnostics(self, candidate):
            return SimpleNamespace(**{name: candidate.state.rho_u[:1] * 0 + 1 for name in dfi.SAVED_FIELDS})

    path = leg.finish(_Dycore(), mesh=None, scalar_names=["qv", "qc", "qr", "qi"])
    payload = pickle.loads(path.read_bytes())
    assert path.name == dfi.BACKWARD_NAME and payload["valid_seconds"] == "-1800"
    for name in dfi.STATE_FIELDS:
        sign = -1 if name in dfi.REVERSED_STATE else 1
        np.testing.assert_allclose(payload["fields"][name], sign * expected[name], rtol=2e-6, atol=1e-9,
                                   err_msg=name)
    assert payload["filter"]["direction"] == "backward"
