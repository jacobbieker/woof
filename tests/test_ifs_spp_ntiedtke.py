"""ifs_spp's New Tiedtke labels (ENTRORG, RPRCON, RTAU; woof.ensemble.ifs_spp) on the forecast's driver.

New Tiedtke (cu_physics = 16) is the IFS-derived scheme, so the IFS's own parameters take the IFS SPP factors:
the organized entrainment 1.75e-3 (test parcel and ascent), the conversion coefficient 1.4e-3 and the CAPE
adjustment time.  Unperturbed, the kernels multiply by an exact 1: a run whose factors are all 1 is the plain run
word for word.  Perturbed, the convective rates move, repeat by seed and stay finite.
"""
from dataclasses import replace

import numpy as np
import pytest

from conftest import requires_gpu


def test_refusals():
    from woof.config import ConfigurationRefused, RunConfig, validate_ifs_gwd_config
    cfg = RunConfig(nx=8, ny=8, nz=30, dx=9000.0, dy=9000.0, ztop=20000.0, dt=45.0, run_seconds=3600.0)
    validate_ifs_gwd_config(replace(cfg, cu_physics=16, ifs_spp="ENTRORG,RPRCON,RTAU"))
    with pytest.raises(ConfigurationRefused, match="cu_physics = 16"):
        validate_ifs_gwd_config(replace(cfg, cu_physics=6, ifs_spp="RTAU"))


def test_factors_keep_the_law():
    from woof.ensemble import ifs_spp
    assert ifs_spp.NTIEDTKE == {"ENTRORG": "spp_entrorg", "RPRCON": "spp_rprcon", "RTAU": "spp_rtau"}
    from woof.core.ntiedtke import NT_SPP_FACTORS
    assert {v: k for k, v in ifs_spp.NTIEDTKE.items()} == NT_SPP_FACTORS


@requires_gpu
@pytest.mark.gpu
def test_the_factors_reach_the_scheme_and_ones_change_nothing(monkeypatch):
    import cupy as cp
    import test_suite_physics_fast_columns_gpu as harness
    from woof.ensemble import ifs_spp
    options = {"bl_pbl_physics": 1, "sf_sfclay_physics": 1, "sf_surface_physics": 2, "cu_physics": 16}
    plain = harness.run(options)
    spp = {**options, "ifs_spp": "ENTRORG,RPRCON,RTAU", "ifs_spp_seed": 11}
    one, again = harness.run(spp), harness.run(spp)
    assert np.array_equal(one["rate rtheta"], again["rate rtheta"])
    assert not np.array_equal(one["rate rtheta"], plain["rate rtheta"])
    assert all(np.all(np.isfinite(one[k])) for k in ("rate rtheta", "rate rqv"))
    real = ifs_spp.IfsSppFactors.factors
    monkeypatch.setattr(ifs_spp.IfsSppFactors, "factors",
                        lambda self, shape: {k: cp.ones_like(v) for k, v in real(self, shape).items()})
    ones = harness.run(spp)
    for name in plain:
        assert np.array_equal(ones[name], plain[name]), name
