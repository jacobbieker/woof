"""``--repeatable-moves``: the moves of a run are the same however long its members take to prepare (host only)."""
import copy
import json
from types import SimpleNamespace as NS

import pytest

from woof.hex import moving_repeatable, moving_run
from woof.hex import storm_tracker as st

START = [38., -105.]
CHECK, DURATION = 1800., 12 * 3600.
PLACEMENT = dict(interior_radius_km=520., core_margin_km=150., check_minutes=30., min_move_km=50., max_move_km=600.,
                 continuous_lead_minutes=120., follow='continuous')


class Clock:
    now = 0.

    def sleep(self, seconds):
        self.now += seconds


class Work:
    """A preparation or operator build that closes at a wall time."""

    def __init__(self, clock, at, close):
        self.clock, self.at, self.close, self.rc = clock, at, close, None

    def poll(self):
        if self.rc is None and self.clock.now >= self.at:
            self.rc = self.close()
        return self.rc


def storm(seconds):
    """East at 30 m/s, turning north-east after 5 h."""
    hours = seconds / 3600.
    return 38. + .55 * max(0., hours - 5.), -105. + 1.25 * hours


def controller(folder, monkeypatch, clock, prepare, *, lead=1, option=True, fail=(), hold=3600.):
    c = object.__new__(moving_run.Controller)
    c.st, c.duration, c.check, c.stitch, c.zone_transfer = st, DURATION, CHECK, False, False
    c.interior_km, c.track, c.prelaunched, c.plan, c.rotation_source = 520., None, None, None, None
    c.session = st.TrackSession(st.TrackerConfig.from_dict(dict(mode='object', initial_center_deg=START,
                                                                placement=PLACEMENT)))
    c.a = NS(anticipate_moves=2, anticipate_hours=36., reuse_km=40., max_preparing=2, hold_for_member_seconds=hold,
             zone_carry=False, start_member='start', rotate_template=None, casedir=str(folder), case='case.json',
             prep_threads=1, prep_tile_workers=1, geog=None, member_retirement_evidence=None)
    c.members_dir = folder / 'members'
    c.members_dir.mkdir(parents=True, exist_ok=True)
    c.state = dict(current='start', t=0., frames=[], segments=[{}], moves=[], events=[], pending_move=None,
                   members={'start': dict(status='ready', center_deg=START, grid='start.grid.nc')})
    c.procs, c.save, c.lines = {}, lambda: None, []
    c.log = c.lines.append
    c.event = lambda kind, **data: c.state['events'].append(dict(kind=kind, **data))
    centres = {}
    c.read_member = lambda name, status: dict(name=name, center_deg=centres[name], status=status,
                                              **dict.fromkeys(('grid', 'static', 'init'), str(c.members_dir / f'{name}-case.json')))

    def stop_child(proc):
        proc.rc = -15
    c.stop_child = stop_child

    def start_child(argv, *, stdout, env=None, cwd=None):
        argv = [str(a) for a in argv]
        if 'prepare-member' not in argv:
            return Work(clock, clock.now + 4., lambda: moving_run.Path(argv[-1]).write_text('op') and 0)
        name = argv[argv.index('--name') + 1]
        centres[name] = [float(argv[argv.index('--lat') + 1]), float(argv[argv.index('--lon') + 1])]
        row = c.members_dir / f'{name}-case.json'
        done = lambda: 1 if len(centres) in fail else (row.write_text(json.dumps(dict(center_deg=centres[name]))) and 0)
        return Work(clock, clock.now + prepare(len(centres)), done)
    monkeypatch.setattr(moving_run, 'start_child', start_child)
    monkeypatch.setattr(moving_run.time, 'monotonic', lambda: clock.now)
    monkeypatch.setattr(moving_run.time, 'time', lambda: 1.8e9 + clock.now)
    monkeypatch.setattr(moving_run.time, 'sleep', clock.sleep)

    def observe(seconds, history):
        lat, lon = storm(seconds)
        c.session.fixes.append(st.Fix(seconds=seconds, ok=True, lat=lat, lon=lon, steering_ms=[30., 0.]))
        return c.session.fixes[-1], 0.
    c.observe = observe
    c.repeatable = moving_repeatable.RepeatableMoves(c, dict(lead_checks=lead)) if option else None
    return c


def run(c, clock, control, start=0., stop=DURATION):
    """Every frame from ``start``, 20 s of wall time apart; the moves made."""
    control.mkdir(exist_ok=True)
    (control / 'await-verdict.json').write_text('{}')
    seconds = start
    while seconds <= stop:
        for _ in range(10):
            clock.sleep(2.)
            c.poll_background()
        verdict = c.on_frame(seconds, 'history.nc', control)
        target = verdict.get('target') or c.state.pop('start_over', {}).get('target')
        if target:
            c.state['moves'].append(dict(at=seconds, centre=c.state['members'][target]['center_deg']))
            c.state.update(current=target, pending_move=None)
            for name, member in c.state['members'].items():
                if name != target and member['status'] in ('ready', 'prepared'):
                    member['status'] = 'stale'
        seconds += CHECK
    return [(m['at'], tuple(m['centre'])) for m in c.state['moves']]


def moves(tmp_path, monkeypatch, label, prepare, **options):
    clock = Clock()
    c = controller(tmp_path / label, monkeypatch, clock, prepare, **options)
    return run(c, clock, tmp_path / label / 'control'), c, clock


SPEEDS = dict(quick=lambda n: 1., slow=lambda n: 700., uneven=lambda n: (900., 5., 260.)[n % 3])


@pytest.mark.parametrize('lead', [1, 2])
def test_moves_do_not_depend_on_preparation_time(tmp_path, monkeypatch, lead):
    made = {name: moves(tmp_path, monkeypatch, name, prepare, lead=lead) for name, prepare in SPEEDS.items()}
    assert len(made['quick'][0]) >= 3
    assert made['quick'][0] == made['slow'][0] == made['uneven'][0]
    held = {name: moving_run.summarize(dict(c.state, hours=12, t=0, fixes_source=''), 520.)['held_for_member_seconds']
            for name, (_, c, _) in made.items()}
    assert held['quick'] < held['slow'] and held['slow'] > 600.
    told = [line for line in made['slow'][1].lines if line.startswith('waiting at')]
    assert not [row for row in moving_run.moves_decided(made['slow'][1].state) if row['executed'] is False
                and not row['skipped'] and row['at_seconds'] not in {m['at'] for m in made['slow'][1].state['moves']}]
    assert told and len(told) == sum(e['kind'] == 'held-for-member' for e in made['slow'][1].state['events'])


def test_without_the_option_they_do(tmp_path, monkeypatch):
    """The behaviour the option is for; if this fails the option has become the only behaviour."""
    made = [moves(tmp_path, monkeypatch, name, prepare, option=False)[0] for name, prepare in SPEEDS.items()]
    assert not made[0] == made[1] == made[2]


def test_a_resumed_run_makes_the_same_moves(tmp_path, monkeypatch):
    whole, _, _ = moves(tmp_path, monkeypatch, 'whole', SPEEDS['slow'])
    for frames in (1, 2, 3, 4, 5, 7, 10):
        clock = Clock()
        label = f'cut{frames}'
        c = controller(tmp_path / label, monkeypatch, clock, SPEEDS['uneven'])
        sealed = frames * CHECK
        run(c, clock, tmp_path / label / 'control', stop=sealed)
        kept = copy.deepcopy({k: c.state[k] for k in ('current', 'moves')})
        run(c, clock, tmp_path / label / 'control', start=sealed + CHECK, stop=sealed + 2 * CHECK)
        # killed two frames after its seal: what rewind_tracking_to_carrier does
        c.forget_after(sealed)
        c.state.update(kept)
        assert run(c, clock, tmp_path / label / 'control', start=sealed + CHECK) == whole, frames


def test_a_member_that_fails_or_is_too_late_stops_the_run(tmp_path, monkeypatch):
    with pytest.raises(RuntimeError, match='its preparation failed'):
        moves(tmp_path, monkeypatch, 'failed', SPEEDS['quick'], fail=(1,))
    with pytest.raises(RuntimeError, match='still preparing after'):
        moves(tmp_path, monkeypatch, 'late', SPEEDS['slow'], hold=60.)


def test_a_failed_member_is_prepared_again_after_a_resume(tmp_path, monkeypatch):
    whole, _, _ = moves(tmp_path, monkeypatch, 'whole', SPEEDS['quick'])
    clock = Clock()
    fail = {1}
    c = controller(tmp_path / 'cut', monkeypatch, clock, SPEEDS['quick'], fail=fail)
    with pytest.raises(RuntimeError, match='its preparation failed'):
        run(c, clock, tmp_path / 'cut' / 'control')
    stopped = c.state['frames'][-1]['model_seconds']
    fail.clear()
    c.state['operator_failures'] = ['op:a--b']
    c.forget_after(stopped - CHECK)
    c.repeatable = moving_repeatable.RepeatableMoves(c, dict(lead_checks=1))
    assert not c.state['operator_failures']
    assert run(c, clock, tmp_path / 'cut' / 'control', start=stopped) == whole


def test_a_wait_cut_short_at_the_first_frame_is_repeated(tmp_path, monkeypatch):
    c = controller(tmp_path / 'a', monkeypatch, Clock(), SPEEDS['quick'])
    c.state['frames'] = [dict(model_seconds=0.)]
    c.rewind_tracking_to_carrier()
    assert c.state['frames'] == []
    for change in (dict(moves=[dict(start_over=True, at_seconds=0.)]), dict(boundary='seal.pkl')):
        c.state.update(dict(moves=[], boundary=None), **change)
        c.state['frames'] = [dict(model_seconds=0.)]
        c.rewind_tracking_to_carrier()
        assert len(c.state['frames']) == 1      # the frame is not shown again


@pytest.mark.parametrize('last_carrier', [False, True])
def test_a_lost_hand_over_keeps_what_the_carriers_frame_decided(tmp_path, monkeypatch, last_carrier):
    from woof.hex import moving_recovery
    c = controller(tmp_path / 'a', monkeypatch, Clock(), SPEEDS['quick'])
    plan = dict(centre=[38., -101.], at_seconds=3 * CHECK, source='start')
    c.state['members'].update({n: dict(status='stale', center_deg=[38., x], grid=f'{n}.grid.nc')
                               for n, x in (('b', -102.), ('d', -101.))})
    c.state['frames'] = [dict(model_seconds=k * CHECK, planned_move=plan) for k in range(5)]
    c.state['moves'] = [dict(at_seconds=2 * CHECK, source='start', target='b'),
                        dict(at_seconds=4 * CHECK, source='b', target='d')]
    c.state.update(t=4 * CHECK, current='d', boundary='lost')
    path = '/run/boundary.pkl' if last_carrier else '/run/control/seal-00003600.pkl'
    monkeypatch.setattr(moving_recovery, 'resident_receipt_only', lambda path: True)
    monkeypatch.setattr(moving_recovery, 'durable_carriers',
                        lambda state: [dict(path=path, time_seconds=2 * CHECK, member='start')])
    c.carrier_member = lambda: 'b'
    c.operator_path = lambda a, b: tmp_path / f'{a}--{b}.npz'
    (tmp_path / 'start--b.npz').write_text('op')
    here = tmp_path / 'there'
    here.write_text('x')
    c.state['members']['b'].update(dict.fromkeys(('grid', 'static', 'init'), str(here)))
    assert moving_recovery.recover_lost_resident(c)
    assert [f['model_seconds'] for f in c.state['frames']] == [0., CHECK, 2 * CHECK]
    if last_carrier:        # the move made there is made again
        assert (c.state['current'], c.state['operator'], c.state['source_grid']) == (
            'b', str(tmp_path / 'start--b.npz'), 'start.grid.nc')
        assert [m['target'] for m in c.state['moves']] == ['b']
    else:                   # the move planned there still lands
        assert c.state['current'] == 'start' and c.state['operator'] is None and not c.state['moves']
        assert c.state['frames'][-1]['planned_move'] == plan


def test_a_lost_hand_over_builds_a_retired_member_again(tmp_path, monkeypatch):
    clock = Clock()
    c = controller(tmp_path / 'a', monkeypatch, clock, SPEEDS['slow'])
    c.state['members']['b'] = dict(status='stale', center_deg=[38., -102.], grid=str(tmp_path / 'gone'),
                                   static=str(tmp_path / 'gone'), init=str(tmp_path / 'gone'))
    c.state.update(moves=[dict(at_seconds=2 * CHECK, source='start', target='b')], current='elsewhere')
    chosen = c.repeatable.recovered_at(dict(path='/run/boundary.pkl', time_seconds=2 * CHECK, member='start'))
    assert clock.now >= 700. and c.state['members'][chosen['current']]['center_deg'] == [38., -102.]
    assert c.state['moves'][0]['target'] == chosen['current'] and moving_run.Path(chosen['operator']).is_file()


def test_a_plan_without_a_fix_to_the_end_is_named(tmp_path, monkeypatch):
    c = controller(tmp_path / 'a', monkeypatch, Clock(), SPEEDS['quick'])
    c.state['frames'] = [dict(planned_move=dict(centre=[38., -101.], reason='r', source='start')), {}]
    decision = st.Decision(DURATION, False, tuple(START), DURATION, 0., 'no fix')
    c.repeatable.decide(decision, c.state['members']['start'], DURATION, NS(ok=False), c.state['frames'][-1])
    assert 'no fix' in c.state['frames'][-1]['move_wanted']['skipped']


def test_a_move_to_the_current_centre_is_not_made(tmp_path, monkeypatch):
    c = controller(tmp_path / 'a', monkeypatch, Clock(), SPEEDS['quick'])
    c.admits = lambda *a: True
    c.repeatable.centre_for = lambda *a, **k: list(START)
    c.storm_room = lambda *a: (0., 0.)
    c.state['frames'] = [{}]
    decision = st.Decision(CHECK, True, tuple(START), 2 * CHECK, 0., 'forced')
    decided, target = c.repeatable.decide(decision, c.state['members']['start'], CHECK, NS(ok=True), c.state['frames'][-1])
    assert target is None and not decided.move and c.state['frames'][-1]['planned_move'] is None


def test_settings_are_recorded_and_a_resume_keeps_them():
    ask = lambda on=None, lead=None, hold=1800.: NS(repeatable_moves=on, move_lead_checks=lead,
                                                    hold_for_member_seconds=hold, **choices)
    choices = dict(check_minutes=30., reuse_km=40., anticipate_moves=2, anticipate_hours=36.)
    settings = moving_repeatable.settings
    assert settings(ask()) is None and settings(ask(False)) is None
    assert settings(ask(True)) == dict(choices, lead_checks=1)
    assert settings(ask(True, 3)) == dict(choices, lead_checks=3)
    on, off = dict(repeatable_moves=dict(choices, lead_checks=2)), {}
    assert settings(ask(), on) == settings(ask(True, 2), on) == dict(choices, lead_checks=2)
    assert settings(ask(), off) is None and settings(ask(False), off) is None
    for arguments, state in ((ask(False), on), (ask(True, 1), on), (ask(None, 1), on), (ask(True), off)):
        with pytest.raises(SystemExit, match='was started with'):
            settings(arguments, state)
    with pytest.raises(SystemExit, match='--reuse-km 40'):
        settings(NS(**{**vars(ask()), 'reuse_km': 20.}), on)
    for arguments in (ask(None, 2), ask(True, 0), ask(True, hold=0.)):
        with pytest.raises(SystemExit):
            settings(arguments)
