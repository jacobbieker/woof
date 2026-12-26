# SPDX-License-Identifier: Apache-2.0
"""woof.globe.ocean_dyn exchange subset: importable, words match the captured oracle, books close."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

D = Path(__file__).resolve().parents[1] / "components/hex/tests/globe_exchange_oracle"


def _scenario():
    spec = importlib.util.spec_from_file_location("globe_exchange_capture", D / "capture.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.scenario()


@pytest.fixture(scope="module")
def now():
    return _scenario()


def test_importable_without_the_engine():
    import sys

    from woof.globe.ocean_dyn import COMPLETE, exchange

    assert COMPLETE is False
    assert not any(m.split(".")[0] == "arwen_global" for m in sys.modules)
    for name in ("Exchange", "build_weights", "coupling_books"):
        assert hasattr(exchange, name)
    for name in ("to_ocean_vector", "to_atmosphere_vector", "route_runoff"):
        assert hasattr(exchange.Exchange, name)


def test_words_match_capture(now):
    with np.load(D / "exchange_words.npz") as ref:
        assert sorted(ref.files) == sorted(now)
        for k in ref.files:
            a, b = ref[k], np.asarray(now[k])
            assert a.shape == b.shape, k
            if a.dtype.kind in "iub":
                assert np.array_equal(a, b), k
            else:
                np.testing.assert_allclose(b, a, rtol=1e-12, atol=1e-12 * max(1.0, float(np.abs(a).max())), err_msg=k)


def test_books_close_and_runoff_conserved(now):
    assert float(now["books_heat_gross_rel"]) < 1e-12
    assert float(now["books_water_gross_rel"]) < 1e-12
    owned = now["w_owned"].astype(bool)
    area = now["atm_area"]
    runoff = np.where(now["atm_sea"] == 0, 1.0e-5 * (1.0 + np.cos(np.radians(now["lon"]))), 0.0)
    assert np.isclose((now["runoff_routed"][owned] * area[owned]).sum(), (runoff[~owned] * area[~owned]).sum(),
                      rtol=1e-12)


def test_matches_gpuwm_global_when_installed(now):
    pytest.importorskip("arwen_global.ocean_dyn.exchange")
    import arwen_global.ocean_dyn.exchange as up

    from woof.globe.ocean_dyn import exchange as ours

    assert up.coupling_books.__code__.co_code == ours.coupling_books.__code__.co_code
