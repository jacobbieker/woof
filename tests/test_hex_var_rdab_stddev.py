"""woof.hex.var: a ``kind: rda`` covariance (RdaB) is refused unless every analysed variable has a stddev
(user 2026-12-19); RdaB would otherwise take 1.0 for the missing ones (1 kg/kg, 1 Pa).  The refusal comes
before RdaB is built, so this runs everywhere (no WOOF-RDA, no GPU)."""
from __future__ import annotations

import pytest

from woof.hex.var import bmatrix as bm
from woof.hex.var import door

VARIABLES = ("air_temperature", "water_vapor_mixing_ratio_wrt_moist_air", "eastward_wind", "northward_wind",
             "air_pressure_at_surface")
FULL = {"air_temperature": 1.0, "water_vapor_mixing_ratio_wrt_moist_air": 1e-3, "eastward_wind": 2.5,
        "northward_wind": 2.5, "air_pressure_at_surface": 100.0}


@pytest.fixture
def built(monkeypatch):
    calls = []

    def fake(init, variables, **kw):
        calls.append(dict(init=init, variables=variables, **kw))
        return "B"

    monkeypatch.setattr(bm, "RdaB", fake)
    return calls


@pytest.mark.parametrize("stddev, fragment", [
    (None, "needs stddev for every analysed variable (air_temperature, "),
    ({"air_temperature": 1.0}, "missing ['water_vapor_mixing_ratio_wrt_moist_air', 'eastward_wind'"),
    ({**FULL, "air_pressure_at_surface": None}, "missing ['air_pressure_at_surface']"),
    ([1.0, 2.0], "a mapping of variable to standard deviation"),
])
def test_rda_refuses_an_incomplete_stddev(tmp_path, built, stddev, fragment):
    cfg = {"kind": "rda", "init": "init.nc"} | ({} if stddev is None else {"stddev": stddev})
    with pytest.raises(door.VarConfigRefusal, match="kind rda needs stddev") as err:
        door.build_covariance(cfg, tmp_path, None, VARIABLES)
    assert fragment in str(err.value)
    assert not built


def test_rda_accepts_a_full_stddev(tmp_path, built):
    (tmp_path / "init.nc").write_bytes(b"x")
    extra = {"extra_variable_not_analysed": 7.0}
    assert door.build_covariance({"kind": "rda", "init": "init.nc", "stddev": FULL | extra}, tmp_path, None,
                                 VARIABLES) == "B"
    assert built[0]["stddev"] == FULL | extra
