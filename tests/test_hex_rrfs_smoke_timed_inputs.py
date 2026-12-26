"""RRFS smoke on the hex MPAS route: num_chem admission and the hourly fire input stream.

* With smoke, dust or anthropogenic aerosol on, ``num_chem`` must be the run's chemistry scalar count: the fork
  sizes its chemistry arrays by it (num_chem = 0 corrupts the native run's heap), so any other value is refused
  by name (driver_rrfs.chemistry_count_refusal).
* A recurring deck input stream other than surface/lbc_in (the fork's ``smoke_retro_input``, hourly
  ``smoke.init.retro.*`` files) is read on its own alarm before the step, as the MPAS core's time loop reads it:
  the first step, then the first step at or after each whole interval, from the file the template names for the
  latest filename_interval at or before the step's time, at the latest xtime at or before it (timed_inputs_v842).
"""
from __future__ import annotations

from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

netCDF4 = pytest.importorskip('netCDF4')

from woof.hex.mpasphys.forecast_v842 import Stream, read_streams
from woof.hex.mpasphys.pool_v842 import RegistryLayout
from woof.hex.mpasphys.rrfs.driver_rrfs import (chemistry_count_refusal, prepare_native_layout,
                                                 resolve_namelist)
from woof.hex.mpasphys.timed_inputs_v842 import TimedInputs, admission_refusal, timed_streams

ROW = 'mpasphys_rrfs_44c0849'
SOURCE = Path(__file__).resolve().parents[1] / 'woof/hex/data/mpasphys-framework-rrfs-44c0849'
NCELLS = 5
START = '2026-12-21_18:00:00'
DIMS = dict(nCells=NCELLS, nEdges=7, nVertices=4, maxEdges=6, maxEdges2=12, vertexDegree=3, nVertLevels=4,
            nlcat=21, nscat=16, nSoilLevels=9, nMonths=12, nOznLevels=59, nkwildfire=1)


def _layout(chemistry: str):
    text = "&physics\nconfig_physics_suite='hrrrv5'\n/\n" + chemistry
    config = resolve_namelist(text, default_backend='hex-cuda', table_key=ROW)
    return RegistryLayout(SOURCE, config, text, dict(DIMS))


SMOKE_DUST = "&chemistry\nconfig_smoke_scheme='on'\nconfig_dust_scheme='on'\n{}/\n"


# ------------------------------------------------------------------------------------------------ num_chem
def test_smoke_and_dust_with_num_chem_zero_are_refused_by_name():
    layout = _layout(SMOKE_DUST.format(''))
    refusal = chemistry_count_refusal(layout)
    assert refusal is not None
    assert 'num_chem = 0' in refusal and "config_smoke_scheme = 'on'" in refusal
    assert 'module_add_emiss_burn.F90:78' in refusal and 'Set num_chem = 3' in refusal
    with pytest.raises(ValueError, match='num_chem = 0'):
        prepare_native_layout(layout)


@pytest.mark.parametrize('chemistry,species', [
    (SMOKE_DUST.format('num_chem=3\n'), 3),
    ("&chemistry\nconfig_smoke_scheme='on'\nnum_chem=1\n/\n", 1),
    ("&chemistry\nconfig_dust_scheme='on'\nnum_chem=2\n/\n", 2),
    ('', 0),                                     # the default decks: chemistry off, num_chem 0
])
def test_num_chem_equal_to_the_chemistry_scalars_runs(chemistry, species):
    layout = _layout(chemistry)
    start, end = layout.indices[('state', 'chemistry_start')], layout.indices[('state', 'chemistry_end')]
    assert (end - start + 1 if start > 0 else 0) == species
    assert chemistry_count_refusal(layout) is None


def test_num_chem_above_the_chemistry_scalars_is_refused():
    refusal = chemistry_count_refusal(_layout(SMOKE_DUST.format('num_chem=4\n')))
    assert refusal is not None and 'num_chem = 4' in refusal and 'past the Registry' in refusal


# ------------------------------------------------------------------------------------------------ timed inputs
STREAMS = """<streams>
<immutable_stream name="input" type="input" filename_template="init.nc" input_interval="initial_only"/>
<immutable_stream name="lbc_in" type="input" filename_template="lbc.$Y-$M-$D_$h.$m.$s.nc"
                  filename_interval="input_interval" input_interval="1:00:00"/>
<stream name="surface" type="input" filename_template="sfc.nc" filename_interval="none" input_interval="none">
  <var name="sst"/>
</stream>
<immutable_stream name="smoke_retro_input" type="input" filename_template="{template}"
                  filename_interval="{filename_interval}" input_interval="1:00:00"/>
<immutable_stream name="dust_input" type="input" filename_template="dust.init.nc" input_interval="initial_only"/>
</streams>
"""


def _fire(path: Path, hours, *, frp, xtime=True):
    """A smoke.init.retro file: one record per entry of ``hours`` (or no xtime when ``xtime`` is False)."""
    with netCDF4.Dataset(path, 'w', format='NETCDF3_64BIT_DATA') as d:
        d.createDimension('Time', None)
        d.createDimension('nCells', NCELLS)
        d.createDimension('nkwildfire', 1)
        d.createDimension('StrLen', 64)
        if xtime:
            x = d.createVariable('xtime', 'S1', ('Time', 'StrLen'))
        e = d.createVariable('e_bb_in_smoke_fine', 'f4', ('Time', 'nCells', 'nkwildfire'))
        f = d.createVariable('frp_in', 'f4', ('Time', 'nCells'))
        g = d.createVariable('fre_in', 'f4', ('Time', 'nCells'))
        for record, (hour, power) in enumerate(zip(hours, frp)):
            if xtime:
                x[record] = netCDF4.stringtochar(np.array([f'2026-12-21_{hour:02d}:00:00'.ljust(64)], 'S64'))
            f[record] = np.arange(NCELLS, dtype=np.float32) * np.float32(power)
            e[record] = (np.arange(NCELLS, dtype=np.float32) * np.float32(power / 10))[:, None]
            g[record] = np.full(NCELLS, power * 3, np.float32)


class _Session:
    """The session's field/put contract on host words (session_v842.NativePhysicsSession)."""

    def __init__(self, layout):
        self.pools = {}
        for row in layout.fields:
            if row['name'] in ('e_bb_in', 'frp_in', 'fre_in'):
                shape = tuple(layout.dimensions[d] for d in row['dimensions'])
                self.pools[row['pool'], row['name']] = np.full(shape, -1, np.float32)
        self.puts = []

    def field(self, pool, name):
        return self.pools[pool, name]

    def put(self, pool, name, value):
        assert value.shape == self.pools[pool, name].shape and value.dtype == np.float32
        self.pools[pool, name] = np.array(value)
        self.puts.append((pool, name))


def _case(tmp_path, *, template='smoke.init.retro.$Y-$M-$D_$h.$m.$s.nc', filename_interval='input_interval',
          bind=None):
    layout = _layout(SMOKE_DUST.format('num_chem=3\n'))
    deck = tmp_path / 'streams.atmosphere'
    deck.write_text(STREAMS.format(template=template, filename_interval=filename_interval))
    streams = read_streams(deck, layout)
    if bind is not None:
        from woof.hex.mpasphys.forecast_v842 import bind_stream_inputs
        streams = bind_stream_inputs(streams, {'smoke_retro_input': bind})
    return layout, streams


def _frp(session):
    key = next(k for k in session.pools if k[1] == 'frp_in')
    return session.pools[key]


def _run(timed, session, *, dt, steps):
    seen = {}
    for step in range(1, steps + 1):
        timed.before_step(session, step, (step - 1) * Fraction(dt))
        seen[step] = _frp(session).copy()
    return seen


def test_only_recurring_streams_the_route_does_not_own_are_timed(tmp_path):
    _, streams = _case(tmp_path)
    assert [s.name for s in timed_streams(streams)] == ['smoke_retro_input']
    stream = next(s for s in streams if s.name == 'smoke_retro_input')
    assert set(stream.fields) == {'e_bb_in', 'frp_in', 'fre_in'}
    assert stream.filename_interval == '1:00:00'


def test_hourly_fire_files_are_read_at_the_first_step_of_each_hour(tmp_path):
    layout, streams = _case(tmp_path)
    for hour, power in ((18, 10.0), (19, 20.0), (20, 40.0)):
        _fire(tmp_path / f'smoke.init.retro.2026-12-21_{hour}.00.00.nc', [hour], frp=[power])
    timed = TimedInputs(streams, layout, start=START, roots=[tmp_path])
    # dt = 72 s (the S4 case): 50 steps an hour; 2.5 h.
    plan = timed.schedule((s, (s - 1) * Fraction(72)) for s in range(1, 126))
    assert [(step, Path(path).name) for _, step, _, path, _ in plan] == [
        (1, 'smoke.init.retro.2026-12-21_18.00.00.nc'), (51, 'smoke.init.retro.2026-12-21_19.00.00.nc'),
        (101, 'smoke.init.retro.2026-12-21_20.00.00.nc')]
    session = _Session(layout)
    seen = _run(timed, session, dt=72, steps=125)
    ramp = np.arange(NCELLS, dtype=np.float32)
    assert np.array_equal(seen[1], ramp * 10) and np.array_equal(seen[50], ramp * 10)
    # The 19 Z file's fire power is in the pool for step 51 (19:00), not before.
    assert np.array_equal(seen[51], ramp * 20) and np.array_equal(seen[100], ramp * 20)
    assert np.array_equal(seen[101], ramp * 40) and np.array_equal(seen[125], ramp * 40)
    emission = next(v for k, v in session.pools.items() if k[1] == 'e_bb_in')
    assert emission.shape == (1, 1, NCELLS) and np.array_equal(emission[0, 0], ramp * np.float32(4.0))
    fre = next(v for k, v in session.pools.items() if k[1] == 'fre_in')
    assert np.array_equal(fre, np.full(NCELLS, 120, np.float32))
    assert [(r.step, r.valid) for r in timed.reads] == [
        (1, '2026-12-21_18:00:00'), (51, '2026-12-21_19:00:00'), (101, '2026-12-21_20:00:00')]


def test_a_step_that_does_not_divide_the_hour_reads_at_the_first_step_past_it(tmp_path):
    """mpas_reset_clock_alarm: the next ring is a whole interval after the last multiple, not after the read."""
    layout, streams = _case(tmp_path)
    for hour in (18, 19, 20):
        _fire(tmp_path / f'smoke.init.retro.2026-12-21_{hour}.00.00.nc', [hour], frp=[hour])
    timed = TimedInputs(streams, layout, start=START, roots=[tmp_path])
    plan = timed.schedule((s, (s - 1) * Fraction(70)) for s in range(1, 110))
    # 70 s steps start at 3570 s (step 52) and 3640 s (step 53); the reset leaves the alarm at 3600 s, so the
    # next ring is the first step at or after 7200 s: 7210 s (step 104), not the first at or after
    # 3640 + 3600 = 7240 s (step 105, 7280 s).
    assert [step for _, step, *_ in plan] == [1, 53, 104]
    assert [Path(p).name[-11:-9] for *_, p, _ in plan] == ['18', '19', '20']


def test_the_bound_start_file_is_read_first_and_later_hours_from_its_directory(tmp_path):
    fires = tmp_path / 'fires'
    fires.mkdir()
    _fire(fires / 'my-start-fires.nc', [18], frp=[5.0])
    _fire(fires / 'smoke.init.retro.2026-12-21_19.00.00.nc', [19], frp=[7.0])
    layout, streams = _case(tmp_path, bind=fires / 'my-start-fires.nc')
    timed = TimedInputs(streams, layout, start=START, roots=[tmp_path])
    plan = timed.schedule((s, (s - 1) * Fraction(72)) for s in range(1, 60))
    assert [Path(p).name for *_, p, _ in plan] == ['my-start-fires.nc', 'smoke.init.retro.2026-12-21_19.00.00.nc']


def test_a_missing_hourly_file_is_refused_before_the_run(tmp_path):
    layout, streams = _case(tmp_path)
    _fire(tmp_path / 'smoke.init.retro.2026-12-21_18.00.00.nc', [18], frp=[1.0])
    timed = TimedInputs(streams, layout, start=START, roots=[tmp_path])
    with pytest.raises(FileNotFoundError, match=r'smoke\.init\.retro\.2026-12-21_19\.00\.00\.nc at 2026-12-21_19:00:00'):
        timed.schedule((s, (s - 1) * Fraction(72)) for s in range(1, 60))
    # A deck that names the hourly files only by template, with none present, is refused at its first read.
    empty = tmp_path / 'empty'
    empty.mkdir()
    with pytest.raises(FileNotFoundError, match='2026-12-21_18.00.00'):
        TimedInputs(streams, layout, start=START, roots=[empty]).schedule([(1, Fraction(0))])


def test_one_file_of_records_is_read_at_the_latest_xtime_at_or_before_the_step(tmp_path):
    layout, streams = _case(tmp_path, template='fires.nc', filename_interval='none')
    _fire(tmp_path / 'fires.nc', [18, 19, 20], frp=[1.0, 2.0, 3.0])
    timed = TimedInputs(streams, layout, start=START, roots=[tmp_path])
    session = _Session(layout)
    seen = _run(timed, session, dt=1800, steps=6)          # 18:00 .. 20:30
    ramp = np.arange(NCELLS, dtype=np.float32)
    assert [r.record for r in timed.reads] == [0, 1, 2]
    assert np.array_equal(seen[2], ramp) and np.array_equal(seen[3], ramp * 2) and np.array_equal(seen[6], ramp * 3)


def test_a_file_without_xtime_is_read_at_its_first_record(tmp_path):
    layout, streams = _case(tmp_path, template='fires.nc', filename_interval='none')
    _fire(tmp_path / 'fires.nc', [18, 19], frp=[4.0, 9.0], xtime=False)
    timed = TimedInputs(streams, layout, start=START, roots=[tmp_path])
    session = _Session(layout)
    _run(timed, session, dt=3600, steps=2)
    assert [r.record for r in timed.reads] == [0, 0]
    assert np.array_equal(_frp(session), np.arange(NCELLS, dtype=np.float32) * 4)


def test_records_all_after_now_fall_back_to_the_previous_file(tmp_path):
    """read_stream's LATEST_BEFORE retest one filename_interval earlier (mpas_stream_manager.F:3926-3933)."""
    layout, streams = _case(tmp_path)
    _fire(tmp_path / 'smoke.init.retro.2026-12-21_18.00.00.nc', [18], frp=[1.0])
    _fire(tmp_path / 'smoke.init.retro.2026-12-21_19.00.00.nc', [20], frp=[2.0])   # stamped an hour late
    timed = TimedInputs(streams, layout, start=START, roots=[tmp_path])
    plan = timed.schedule([(1, Fraction(0)), (2, Fraction(3600))])
    assert [Path(p).name[-11:-9] for *_, p, _ in plan] == ['18', '18']


def test_run_shapes_the_reads_are_not_wired_into_are_refused():
    assert admission_refusal(execution=None, resumed=False, moving=None) is None
    assert admission_refusal(execution=object(), resumed=False, moving=None) is not None
    assert admission_refusal(execution=None, resumed=True, moving=None) is not None
    assert admission_refusal(execution=None, resumed=False, moving=SimpleNamespace(fixed_mesh=True)) is None
    assert admission_refusal(execution=None, resumed=False, moving=SimpleNamespace(fixed_mesh=False)) is not None


def test_a_deck_without_timed_streams_builds_nothing(tmp_path):
    layout = _layout('')
    streams = (Stream('input', ('input',), 'init.nc', 'initial_only', 'none', ()),
               Stream('surface', ('input',), 'sfc.nc', '1:00:00', 'none', ('sst',)))
    assert not TimedInputs(streams, layout, start=START)
