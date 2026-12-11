"""Partial-depth nest as an urban LES leaf (2026-12-11).

woof/core/partial_nest_run.py ("LES mixing") and
woof/verify/partial_nest_envelope.py (``build_urban_les``).  The gates:

* the band carries the LES closures (km_opt 2 with TKE, km_opt 3) under
  diff_opt 2 with no PBL scheme, and still refuses every other km_opt
  mixing by name;
* buildings that reach the band's top zone are refused by name;
* a 40 m root with a 10 m band, both over a block city with km_opt 2 and a
  surface heat flux, runs: finite, its TKE spun up below the interface, the
  interface quiet and the child's dry mass held.
"""

import dataclasses

import numpy as np
import pytest
from conftest import requires_gpu


def _skip_strict():
    from woof import wrf_exact
    if wrf_exact.ENABLED:
        pytest.skip("the partial-depth nest runs in the default build only (refused by name)")


def _cfg(**kw):
    from woof.config import RunConfig
    values = dict(nx=12, ny=12, nz=10, dx=10.0, dy=10.0, ztop=4000.0, dt=0.075,
                  run_seconds=0.0, hybrid_opt=2, nested=True, specified=False,
                  emdiv=0.0, damp_opt=0, km_opt=2, diff_opt=2, bl_pbl_physics=0)
    values.update(kw)
    return RunConfig(**values)


@requires_gpu
def test_the_band_carries_the_les_closures_and_refuses_other_mixing():
    _skip_strict()
    from woof.core.partial_nest import PartialNestRefused
    from woof.core.partial_nest_run import les_mixing, refuse_child
    from woof.core.state import DomainState
    tke = _cfg()
    state = DomainState(tke)
    assert state.tke is not None and les_mixing(tke)
    refuse_child(tke, state)
    smag = _cfg(km_opt=3)
    refuse_child(smag, DomainState(smag))
    for bad in (dict(diff_opt=1), dict(bl_pbl_physics=1), dict(km_opt=1, khdif=1.0, kvdif=1.0),
                dict(km_opt=5)):
        cfg = _cfg(**bad)
        assert not les_mixing(cfg)
        with pytest.raises(PartialNestRefused, match="km_opt mixing"):
            refuse_child(cfg, state)
    # TKE is the child's own only under km_opt 2; another closure's state
    # carrying it is still refused.
    with pytest.raises(PartialNestRefused, match="tke on the partial child"):
        refuse_child(smag, state)


@requires_gpu
def test_buildings_in_the_top_zone_are_refused_by_name():
    _skip_strict()
    from woof.core.partial_nest import PartialNestRefused
    from woof.core.partial_nest_run import refuse_obstacles_in_top_zone
    from woof.verify.partial_nest_envelope import build_urban_les
    nest, _ = build_urban_les()
    refuse_obstacles_in_top_zone(nest.child, nest.ccfg, nest.band)
    deep = dataclasses.replace(nest.band, relax_levels=nest.k - 4)
    with pytest.raises(PartialNestRefused, match="inside its top zone"):
        refuse_obstacles_in_top_zone(nest.child, nest.ccfg, deep)
    bare = dataclasses.replace(nest.ccfg, obstacle_opt=0)
    refuse_obstacles_in_top_zone(nest.child, bare, deep)


@requires_gpu
@pytest.mark.gpu
def test_an_urban_les_band_runs_with_tke_and_obstacles():
    _skip_strict()
    import cupy as cp
    from woof.core.partial_nest_run import run
    from woof.verify.partial_nest_envelope import URBAN_GEOMETRY, build_urban_les, dry_mass
    nest, _ = build_urban_les()
    child = nest.child
    assert child.tke is not None and child._obstacles is not None
    assert child._obstacles_receipt["solid_cells"] > 0
    m0 = dry_mass(child)
    seconds = 6.0
    run(nest, run_seconds=seconds, time_step=0, time_step_fract=URBAN_GEOMETRY["dt_fract"])
    assert nest.stats["child_steps"] == int(round(seconds / nest.ccfg.dt))
    for name in ("u", "v", "w", "thp", "php", "mup", "tke"):
        assert bool(cp.isfinite(getattr(child, name)).all()), name
    fr, k = nest.frame_width, nest.k
    w = cp.asnumpy(child.w)[:, fr:-fr, fr:-fr]
    tke = cp.asnumpy(child.tke)[:, fr:-fr, fr:-fr]
    # Turbulence spins up around the buildings, below the interface ...
    assert tke[:10].max() > 1e-3, tke[:10].max()
    assert np.abs(w[:10]).max() < 5.0
    # ... and the interface and the top zone stay quiet.
    zone = slice(k - nest.band.strip_width, k + 1)
    assert np.abs(w[zone]).max() < 0.1, np.abs(w[zone]).max()
    assert abs(dry_mass(child) - m0) / m0 < 1e-6
