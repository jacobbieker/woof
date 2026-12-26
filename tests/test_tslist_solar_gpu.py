"""WRF-Solar station output (process_time_series = 2) on the device.

WRF sets process_time_series = 2 when a tslist exists and solar_diagnostics
= 1 (share/module_check_a_mundo.F 4.7.1:2268-2278) and then samples 36 more
surface values each step (share/wrf_timeseries.F 4.7.1:487-545).  The text
layout is graded against gfortran's own formatted WRITE in
tools/tslist_bridge/tests (native_format.f90, both the 4.7.1 and the 4.8.1
format); this file pins the sampling: every plane's word at the station
reaches the writer unchanged, MISSING where WRF writes MISSING, and the
process_time_series = 1 row keeps its words.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from conftest import requires_gpu
import _numerics_child

pytestmark = [pytest.mark.gpu, requires_gpu]

NZ, NY, NX = 4, 6, 7
IJ = np.array([[1, 2], [5, 4], [0, 0]], dtype=np.int32)


class _Writer:
    def __init__(self):
        self.batches = []

    def write_batch(self, values, samples, solar=None):
        self.batches.append((values.copy(), None if solar is None else solar.copy()))

    def checkpoint(self):
        return ""

    def close(self):
        pass


def _sampler(cp, solar, writer):
    from woof.core.tslist_sampler import TslistSampler
    rng = np.random.default_rng(7)
    plane = lambda: cp.asarray(rng.standard_normal((NY, NX)).astype(np.float32))
    field = lambda *shape: cp.asarray(rng.standard_normal(shape).astype(np.float32))
    return TslistSampler(
        ij=IJ, surface=[plane() for _ in range(13)],
        moisture=[cp.abs(field(NZ, NY, NX)) * 1e-3 for _ in range(6)],
        u=field(NZ, NY, NX + 1), v=field(NZ, NY + 1, NX), w=field(NZ + 1, NY, NX),
        phb=cp.asarray(np.arange(NZ + 1, dtype=np.float32) * 9810.0),
        ph=field(NZ + 1, NY, NX), theta=field(NZ, NY, NX),
        pressure=cp.asarray(np.linspace(1e5, 6e4, NZ, dtype=np.float32)[:, None, None]
                            * np.ones((NZ, NY, NX), np.float32)),
        cosa=cp.ones((NY, NX), cp.float32), sina=cp.zeros((NY, NX), cp.float32),
        fnm=cp.full((NZ,), 0.5, cp.float32), fnp=cp.full((NZ,), 0.5, cp.float32),
        levels=2, buffer_size=2, unstagger=False, theta_m=False, writer=writer,
        solar=solar)


def _samples(sampler, writer, count=3):
    for step in range(count):
        sampler.sample(np.float32(step + 1) / np.float32(60))
    sampler.close()
    values = np.concatenate([v for v, _ in writer.batches])
    solar = (None if writer.batches[0][1] is None
             else np.concatenate([s for _, s in writer.batches]))
    return values, solar


def test_solar_planes_reach_the_writer_word_for_word():
    cp = pytest.importorskip("cupy")
    rng = np.random.default_rng(11)
    planes = [cp.asarray(rng.standard_normal((NY, NX)).astype(np.float32) * 300)
              for _ in range(36)]
    for missing in (31, 32, 33, 34, 35):
        planes[missing] = None
    planes[3][...] = np.float32(1.e-39)        # subnormal words pass untouched
    writer = _Writer()
    values, solar = _samples(_sampler(cp, planes, writer), writer)
    assert solar.shape == (3, len(IJ), 36)
    for column, plane in enumerate(planes):
        want = (np.full(len(IJ), -999.0, np.float32) if plane is None
                else cp.asnumpy(plane)[IJ[:, 1], IJ[:, 0]])
        for sample in range(3):
            np.testing.assert_array_equal(solar[sample, :, column].view(np.uint32),
                                          want.view(np.uint32), err_msg=str(column))
    # The process_time_series = 1 row is the same with and without them.
    plain = _Writer()
    alone, none = _samples(_sampler(cp, None, plain), plain)
    assert none is None
    np.testing.assert_array_equal(values.view(np.uint32), alone.view(np.uint32))


def _state(cp, *, swint_opt, ra_sw=4, farms=True):
    from woof.core.farms import FARMS_FIELDS
    from woof.core.state import DomainState
    from woof.core.solar_diagnostics import HISTORY
    # The diagnostics' slots as solar_diagnostics.update writes them, slot k
    # holding the word k; State.scratch is the real lookup.
    scratch = {slot: cp.full((NY, NX), k, cp.float32) for k, slot in enumerate(HISTORY)}
    lookup = SimpleNamespace(_scratch=scratch)

    fields = {name: cp.full((NY, NX), 100 + i, cp.float32)
              for i, name in enumerate(("swdown", "swddni", "swddif"))}
    if farms:
        fields.update({name: cp.full((NY, NX), 200 + i, cp.float32)
                       for i, name in enumerate(FARMS_FIELDS)})
    physics = SimpleNamespace(fields=fields,
                              surface_swdownc=cp.full((NY, NX), 300, cp.float32),
                              surface_swddnic=cp.full((NY, NX), 301, cp.float32))
    cfg = SimpleNamespace(nx=NX, ny=NY, swint_opt=swint_opt, ra_sw_physics=ra_sw,
                          ra_lw_physics=4, ra_physics=0)
    return SimpleNamespace(physics=physics, scratch=lambda shape, slot: DomainState.scratch(lookup, shape, slot)), cfg


def test_missing_rules_follow_wrf_timeseries():
    cp = pytest.importorskip("cupy")
    from woof.core.tslist import _solar_planes, SOLAR_DIAGNOSTIC_COLUMNS
    from woof.core.farms import FARMS_FIELDS
    from woof.core.solar_diagnostics import HISTORY
    state, cfg = _state(cp, swint_opt=0)
    planes = _solar_planes(state, cfg)
    assert len(planes) == 36 and len(SOLAR_DIAGNOSTIC_COLUMNS) == 26
    # The 26 diagnostics are the solar_diagnostics slots, in .TS order.
    names = [meta[0] for meta in HISTORY.values()]
    for column, name in enumerate(SOLAR_DIAGNOSTIC_COLUMNS):
        assert float(planes[column][0, 0]) == names.index(name), name
    # RRTMG: SWDOWNC/SWDDNIC sampled, the five FARMS fields MISSING.
    assert planes[29] is state.physics.surface_swdownc
    assert planes[30] is state.physics.surface_swddnic
    assert planes[31:] == [None] * 5
    assert [p is state.physics.fields[n] for p, n in
            zip(planes[26:29], ("swdown", "swddni", "swddif"))] == [True] * 3
    # FARMS (swint_opt = 2): the five *2 fields, SWDDIR2 not written.
    state, cfg = _state(cp, swint_opt=2)
    planes = _solar_planes(state, cfg)
    assert [p is state.physics.fields[n] for p, n in zip(
        planes[31:], [n for n in FARMS_FIELDS if n != "swddir2"])] == [True] * 5
    # Dudhia/GSFC: SWDDNI/SWDDIF are the driver's Ruiz-Arias split (the same
    # fields), SWDOWNC/SWDDNIC MISSING (wrf_timeseries.F 4.8.1:519-544).
    for ra_sw in (1, 2):
        state, cfg = _state(cp, swint_opt=0, ra_sw=ra_sw)
        planes = _solar_planes(state, cfg)
        assert [p is state.physics.fields[n] for p, n in
                zip(planes[26:29], ("swdown", "swddni", "swddif"))] == [True] * 3
        assert planes[29:] == [None] * 7
    # Dudhia under FARMS: its clear sky and FARMS fields, as under RRTMG.
    state, cfg = _state(cp, swint_opt=2, ra_sw=1)
    planes = _solar_planes(state, cfg)
    assert planes[29] is state.physics.surface_swdownc
    assert all(p is not None for p in planes[31:])
    # A shortwave that hands over no split at all is still refused by name.
    for ra_sw in (3, 99):
        state, cfg = _state(cp, swint_opt=0, ra_sw=ra_sw)
        with pytest.raises(ValueError, match="hands over no SWDDNI"):
            _solar_planes(state, cfg)


@pytest.mark.parametrize(*_numerics_child.MODES)
def test_solar_sampling_identity_holds_under_each_numerics(numerics, exact):
    """The word-for-word claims under fast, strict and WRF-exact numerics,
    each in its own child (tests/_numerics_child.py)."""
    _numerics_child.run(__file__, ["test_solar_planes_reach_the_writer_word_for_word"],
                        numerics, exact)
