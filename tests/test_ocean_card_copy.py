"""Coupled ocean on its own card: fields cross between the cards device to device.

woof.hex.ocean_coupled.copy_between_cards moves a field from the atmosphere's
card to the ocean's (and back) with a peer copy when the pair passed the
startup peer self-test (woof.hex.peer_self_test), and through the host
otherwise.  The route decision is checked with a stand-in runtime; the peer
copy itself (its stream order and bytes) on one CUDA card, the route forced.
"""

import numpy as np
import pytest

from woof.hex import ocean_coupled as oc


class _Runtime:
    class CUDARuntimeError(Exception):
        def __init__(self, status):
            self.status = status

    def __init__(self, can):
        self.can, self.disabled = can, []

    def deviceCanAccessPeer(self, src, dst):
        return self.can

    def deviceDisablePeerAccess(self, dst):
        self.disabled.append(dst)


class _Device:
    def __init__(self, i):
        self.i = i

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class _Cuda:
    def __init__(self, can):
        self.runtime = _Runtime(can)
        self.Device = _Device


class _Cp:
    def __init__(self, can):
        self.cuda = _Cuda(can)


@pytest.fixture(autouse=True)
def _fresh_routes(monkeypatch):
    monkeypatch.setattr(oc, "_CARD_ROUTES", {})


@pytest.mark.parametrize("can, verdict, route, disabled", [
    (0, None, "host", []),
    (1, "passed", "peer", []),
    (1, "wrong_data", "host", [1]),
    (1, "timeout", "host", [1]),
])
def test_card_route(monkeypatch, can, verdict, route, disabled):
    from woof.hex import peer_self_test
    calls = []

    def check_pairs(xp, pairs, **kw):
        calls.append(list(pairs))
        return [{"verdict": verdict}]
    monkeypatch.setattr(peer_self_test, "check_pairs", check_pairs)
    cp = _Cp(can)
    assert oc.card_route(cp, 0, 1) == route
    assert oc.card_route(cp, 0, 1) == route          # decided once
    assert calls == ([] if not can else [[(0, 1)]])
    assert cp.cuda.runtime.disabled == disabled


def test_peer_copy_words_and_order(monkeypatch):
    cp = pytest.importorskip("cupy")
    from woof import backend
    if backend.active() != "cuda":
        pytest.skip("needs a CUDA card")
    dev = int(cp.cuda.Device().id)
    rng = np.random.default_rng(3)
    host = rng.standard_normal((300, 70))
    host.reshape(-1)[:4] = [np.nan, -0.0, np.inf, 5e-324]
    for route in ("peer", "host"):
        oc._CARD_ROUTES[(dev, dev)] = route
        v = cp.asarray(host)
        out = oc.copy_between_cards(cp, v[:, ::2], dev, dev)
        v[...] = 0.0                                   # stream-ordered after the copy
        got = cp.asnumpy(out)
        assert got.flags.c_contiguous and got.dtype == host.dtype
        assert (got.view(np.uint64) == np.ascontiguousarray(host[:, ::2]).view(np.uint64)).all()
    out = oc.copy_between_cards(cp, host[:3], dev, dev)    # a host array takes the host route
    assert (cp.asnumpy(out).view(np.uint64) == host[:3].view(np.uint64)).all()   # (host[0, 0] is a NaN)
