"""Preflight counts what a partial-depth band allocates."""

import dataclasses
import math

import pytest
from conftest import requires_gpu
from test_partial_nest_restart import CASES, _run, _skip_strict, _tree


def _arrays(value, seen):
    """Device arrays reachable from one object's own attributes."""
    import cupy as cp
    if isinstance(value, cp.ndarray):
        base = value if value.base is None else value.base
        seen[id(base)] = base
    elif isinstance(value, dict):
        for v in value.values():
            _arrays(v, seen)
    elif isinstance(value, (tuple, list)):
        for v in value:
            _arrays(v, seen)
    elif type(value).__name__ in ("_Planes", "TopForcing", "FallThrough", "Interface"):
        for name, v in vars(value).items():
            if name != "nest":
                _arrays(v, seen)


def _bytes(value):
    seen = {}
    _arrays(value, seen)
    return sum(int(a.nbytes) for a in seen.values())


def _slots(state, prefix):
    return {n: v for n, v in state._scratch.items()
            if (n if isinstance(n, str) else n[0]).startswith(prefix)}


def _domains(nests, nz):
    """The bands as a configuration declares them: at the root's depth."""
    from woof.core.partial_nest_run import chain_experiment
    exp = chain_experiment(nests[0].pcfg, [(n.band, n.ccfg) for n in nests],
                           run_seconds=60.0, time_step=12)
    out = [exp.domains[0]]
    for dc, nest in zip(exp.domains[1:], nests):
        out.append(dataclasses.replace(dc, partial_nest=nest.band,
                                       run=dataclasses.replace(dc.run, nz=nz)))
    return out


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("name", ("chain", "one_way_map_factors", "moist_radiation",
                                  "falling", "falling_morrison", "falling_wsm6", "falling_mixed"))
def test_a_band_is_priced_at_what_it_allocates(name, tmp_path):
    _skip_strict()
    from woof.core.partial_nest_memory import coupling_shapes, extended_column_shapes
    build, _, interval, time_step, fract = CASES[name]
    nests = build(tmp_path)
    nz = nests[0].pcfg.nz
    _run(_tree(nests, name=name, seconds=interval, restart_s=0.0, time_step=time_step,
               fract=fract), tmp_path)
    domains = _domains(nests, nz)
    for n, nest in enumerate(nests):
        held = {k: v for k, v in vars(nest).items()
                if k not in ("parent", "child", "coord", "lateral", "regs", "extended")}
        got = (_bytes(held) + _bytes(_slots(nest.parent, "partial_nest_"))
               + _bytes(_slots(nest.child, "partial_nest_")))
        want = 4 * sum(math.prod(s) for s in coupling_shapes(
            domains[n + 1].run, nest.pcfg, nest.band, chained=n > 0).values())
        # A middle band's child is the next one's parent: its slots count twice in `got`.
        if n + 1 < len(nests):
            got -= _bytes({k: v for k, v in _slots(nest.child, "partial_nest_").items()
                           if "partial_nest_child_" not in str(k)
                           and "cstrip" not in str(k) and "theta" not in str(k)})
        if n:
            got -= _bytes({k: v for k, v in _slots(nest.parent, "partial_nest_").items()
                           if "partial_nest_child_" in str(k) or "cstrip" in str(k)
                           or "partial_nest_theta" in str(k)})
        print(name, n, "coupling", got, want)
        assert got <= want <= 1.25 * got
        if nest.extended is not None:
            work = sum(_bytes(_slots(s, "partial_ext_")) for s in
                       (nest.extended.state, nest.parent, nest.child))
            priced = 4 * sum(math.prod(s) for s in extended_column_shapes(
                domains[n + 1].run, nest.pcfg, nest.band).values())
            assert 0 < work <= priced


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("name", ("moist_radiation", "falling"))
def test_the_estimate_covers_the_pool(name, tmp_path):
    """Everything two domains hold after a run, against the persistent tier."""
    _skip_strict()
    import gc

    import cupy as cp
    from woof.core.preflight import estimate_domain
    build, _, interval, time_step, fract = CASES[name]
    pool = cp.get_default_memory_pool()
    gc.collect()
    pool.free_all_blocks()
    before = pool.used_bytes()
    nests = build(tmp_path)
    model = _tree(nests, name=name, seconds=interval, restart_s=0.0, time_step=time_step,
                  fract=fract)
    _run(model, tmp_path)
    gc.collect()
    used = pool.used_bytes() - before
    domains = _domains(nests, nests[0].pcfg.nz)
    root = estimate_domain(domains[0], p_top=0.0)
    band = estimate_domain(domains[1], parent=domains[0], p_top=0.0)
    full = estimate_domain(dataclasses.replace(domains[1], partial_nest=None),
                           parent=domains[0], p_top=0.0)
    print(name, "used", used, "root", root.resident_bytes, "band", band.resident_bytes,
          "as a full-depth nest", full.resident_bytes)
    assert band.resident_bytes > full.resident_bytes
    assert used <= root.resident_bytes + band.resident_bytes


def test_the_fallout_arrays_are_priced_with_the_key_only():
    from woof.config import RunConfig
    from woof.core.partial_nest import PartialNestBand
    from woof.core.partial_nest_memory import coupling_shapes
    run = RunConfig(nx=30, ny=30, nz=20, dx=1e3, dy=1e3, ztop=1e4, dt=6.0, run_seconds=60.0)
    band = PartialNestBand(k_top=10, parent_grid_ratio=3, parent_time_step_ratio=3,
                           i_parent_start=5, j_parent_start=5, nx=30, ny=30)
    wet = dataclasses.replace(run, moist=True, mp_physics=8)
    off = coupling_shapes(wet, wet, band)
    on = coupling_shapes(wet, wet, dataclasses.replace(band, carry_fallout=True))
    assert set(on) - set(off) == {"fallout_saved", "fallout_flux", "fallout_work"}
    assert on["fallout_saved"] == (7, 10, 10, 10) and on["fallout_flux"] == (7, 10, 10)
    assert off["theta_top"] == (10, 30, 30)
    for mp, count in ((10, 9), (28, 8), (38, 10)):
        scheme = dataclasses.replace(wet, mp_physics=mp)
        shapes = coupling_shapes(scheme, scheme, dataclasses.replace(band, carry_fallout=True))
        assert shapes["fallout_saved"][0] == shapes["fallout_flux"][0] == count, mp
    wsm6 = dataclasses.replace(wet, mp_physics=6)
    shapes = coupling_shapes(wsm6, wsm6, dataclasses.replace(band, carry_fallout=True))
    assert shapes["fallout_saved"][0] == 0 and shapes["fallout_flux"][0] == 4
    assert shapes["fallout_inline"] == (5, 30, 30)


def test_the_balances_arrays_are_priced_with_the_key_only():
    from woof.config import RunConfig
    from woof.core.partial_nest import PartialNestBand
    from woof.core.partial_nest_memory import coupling_shapes
    wet = RunConfig(nx=30, ny=30, nz=20, dx=1e3, dy=1e3, ztop=1e4, dt=6.0, run_seconds=60.0, moist=True, mp_physics=8)
    band = PartialNestBand(k_top=10, parent_grid_ratio=3, parent_time_step_ratio=3,
                           i_parent_start=5, j_parent_start=5, nx=30, ny=30)
    off = coupling_shapes(wet, wet, band)
    on = coupling_shapes(wet, wet, dataclasses.replace(band, balance_water=True))
    assert set(on) - set(off) == {"balance_sums", "balance_paid", "balance_work"}
    assert on["balance_sums"] == (24, 10, 10) and on["balance_work"] == (72, 31, 31)


def test_the_columns_rebuilt_arrays_are_priced_without_radiation():
    """``woof go`` makes the full-depth column for every band, and its rebuilt
    arrays are its own."""
    from types import SimpleNamespace as NS

    from woof.config import RunConfig
    from woof.core.partial_nest import PartialNestBand
    from woof.core.partial_nest_memory import band_shapes
    from woof.core.preflight import shared_dycore_state_symbols
    run = RunConfig(nx=30, ny=30, nz=20, dx=1e3, dy=1e3, ztop=1e4, dt=6.0, run_seconds=60.0,
                    moist=True, mp_physics=8)
    band = PartialNestBand(k_top=10, parent_grid_ratio=3, parent_time_step_ratio=3,
                           i_parent_start=5, j_parent_start=5, nx=30, ny=30)
    rebuilt = sorted(shared_dycore_state_symbols(run))[0]
    shapes = band_shapes(NS(partial_nest=band, run=run), NS(partial_nest=None, run=run),
                         lambda r: {rebuilt: (r.nz, r.ny, r.nx), "kept": (r.nz, r.ny, r.nx)})
    assert shapes["band/state/" + rebuilt] == (20, 30, 30)
    assert shapes["band/state/kept"] == (10, 30, 30)
    assert not any(name.startswith("band/radiation/") for name in shapes)
