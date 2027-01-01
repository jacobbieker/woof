"""IFS SPP in an ensemble (woof.ensemble.ifs_spp_members) and its spread knob (ifs_spp_scale).

Member m of a session draws ifs_spp_seed + m on every domain (member 0 is the single run of the same TOML, as
WRF-Solar EPS members are); a session without ifs_spp is untouched.  ifs_spp_scale multiplies every amplitude and
keeps the log-normal mean at 1; 1 is the IFS law word for word.
"""
from dataclasses import dataclass, replace

import numpy as np
import pytest

from woof.config import ConfigurationRefused, RunConfig, validate_ifs_gwd_config
from woof.ensemble import ifs_spp
from woof.ensemble.ifs_spp_members import bind_member_inputs, member_seed


@dataclass(frozen=True)
class _Domain:
    run: RunConfig


@dataclass(frozen=True)
class _Experiment:
    domains: tuple


@dataclass(frozen=True)
class _Inputs:
    experiment: _Experiment


def _inputs(**run):
    cfg = replace(RunConfig(nx=8, ny=8, nz=30, dx=9000.0, dy=9000.0, ztop=20000.0, dt=45.0, run_seconds=3600.0),
                  **run)
    return _Inputs(_Experiment((_Domain(cfg), _Domain(cfg))))


def test_members_draw_their_own_seeds():
    base = _inputs(cu_physics=16, ifs_spp="ENTRORG", ifs_spp_seed=41)
    assert bind_member_inputs(base, 0) is base
    third = bind_member_inputs(base, 3)
    assert [d.run.ifs_spp_seed for d in third.experiment.domains] == [44, 44]
    assert member_seed((1 << 64) - 1, 2) == 1
    plain = _inputs(cu_physics=16)
    assert bind_member_inputs(plain, 5) is plain


def test_scale_keeps_the_mean_and_one_is_the_ifs_law():
    psi = np.random.default_rng(1).standard_normal(1_000_000)
    assert np.array_equal(ifs_spp.factor("RTAU", psi, scale=1.0), ifs_spp.factor("RTAU", psi))
    for scale in (0.5, 2.0):
        f = ifs_spp.factor("ENTRORG", psi, scale=scale)
        assert abs(f.mean() - 1.0) < 5e-3
    assert np.array_equal(ifs_spp.factor("HSDT", psi, scale=0.0), np.ones_like(psi))
    validate_ifs_gwd_config(replace(_inputs().experiment.domains[0].run, cu_physics=16, ifs_spp="RTAU",
                                    ifs_spp_scale=2.0))
    with pytest.raises(ConfigurationRefused, match="ifs_spp_scale"):
        validate_ifs_gwd_config(replace(_inputs().experiment.domains[0].run, ifs_spp_scale=5.0))
