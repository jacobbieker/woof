"""``woof hex moving run --repeatable-moves``: when and where the region moves depends on the forecast alone.

By default a move that can wait is put off while its member is being prepared, and lands on the nearest member that
happens to be ready, so two runs of one case can move at different frames.  Here a wanted move picks its member from the
placement policy's centre and the centres already asked for, and lands ``lead_checks`` checks later (at once when the
storm cannot wait a check).  The forecast waits there for the member; preparation never changes the choice.
"""
from __future__ import annotations

import time
from dataclasses import replace

EXACT_KM = 1e-6
CHOICES = ('check_minutes', 'reuse_km', 'anticipate_moves', 'anticipate_hours')     # the other options a move's member depends on


def settings(arguments, state=None):
    """The option of a new run (``state`` None), or a resumed run's recorded one; None when off.

    A resume that names nothing keeps what the run recorded; one that names something else is refused."""
    on = getattr(arguments, 'repeatable_moves', None)
    lead = getattr(arguments, 'move_lead_checks', None)
    if state is None:
        if not on:
            if lead is not None:
                raise SystemExit('--move-lead-checks needs --repeatable-moves')
            return None
        chosen = dict(lead_checks=1 if lead is None else int(lead))
        if chosen['lead_checks'] < 1:
            raise SystemExit('--move-lead-checks must be at least 1')
        chosen.update({key: getattr(arguments, key) for key in CHOICES})
    else:
        chosen = state.get('repeatable_moves')
        if (on is not None and bool(on) != (chosen is not None)) or (
                lead is not None and (chosen is None or int(lead) != chosen['lead_checks'])):
            recorded = ('without --repeatable-moves' if chosen is None else
                        f"with --repeatable-moves --move-lead-checks {chosen['lead_checks']}")
            raise SystemExit(f'resume must keep the run\'s move timing: it was started {recorded}')
        for key in CHOICES if chosen is not None else ():
            if getattr(arguments, key) != chosen[key]:
                raise SystemExit(f'resume must keep the run\'s move timing: it was started with '
                                 f'--{key.replace("_", "-")} {chosen[key]}')
    if chosen is not None and arguments.hold_for_member_seconds <= 0:
        raise SystemExit('--repeatable-moves waits for members: --hold-for-member-seconds must be above 0')
    return chosen


class RepeatableMoves:
    """The move planning of one run.  What it knows lives in the controller's state, so a resume replays it:
    ``asked`` (centres wanted so far, by model time) and each frame's ``planned_move``."""

    def __init__(self, controller, chosen):
        self.c, self.lead = controller, int(chosen['lead_checks'])
        state = controller.state
        state.setdefault('asked_centres', [])
        # what failed before a resume is prepared again
        state['operator_failures'] = []
        for member in state['members'].values():
            if member['status'] == 'failed':
                member['status'] = 'cancelled'

    def recovered_at(self, chosen):
        """State changes for continuing from a saved carrier.  Its frame is not shown again, so what was decided there
        stands: a periodic seal follows a verdict not to move, a segment's last carrier precedes the move made there."""
        c, seconds, source = self.c, chosen['time_seconds'], chosen['member']
        made = [m for m in c.state['moves'] if float(m['at_seconds']) == seconds and m['source'] == source]
        if not made or not chosen['path'].endswith('boundary.pkl'):
            return dict(current=source, operator=None, source_grid=None)
        target = made[-1]['target']
        from .moving_retention import artifacts_present
        member = c.state['members'][target]
        if not artifacts_present(member) or not c.operator_path(source, target).is_file():
            # retired since: build it again and wait for it
            c.state['current'] = source
            if not artifacts_present(member):
                member['status'] = 'retired'
            target = made[-1]['target'] = self.wait(dict(centre=member['center_deg']), seconds, dict(move_wanted={}))
        return dict(current=target, operator=str(c.operator_path(source, target)),
                    source_grid=c.state['members'][source]['grid'])

    def forget_after(self, seconds):
        state = self.c.state
        state['asked_centres'] = [row for row in state['asked_centres'] if row['at_seconds'] <= seconds]

    def centre_for(self, wanted, seconds, admit=None):
        """The centre that serves ``wanted``: the nearest one asked for within the reuse distance that ``admit``
        accepts, else its own lattice point, asked for from now on."""
        from .moving_run import great_circle_km
        c = self.c
        limit = min(c.a.reuse_km, c.session.policy.c.min_move_km)
        current = c.state['members'][c.state['current']]['center_deg']
        near = [(great_circle_km(row['centre'], wanted), index) for index, row in enumerate(c.state['asked_centres'])
                if great_circle_km(row['centre'], current) > EXACT_KM and (admit is None or admit(row['centre']))]
        near = [row for row in near if row[0] <= limit]
        if near:
            return list(c.state['asked_centres'][min(near)[1]]['centre'])
        centre = [float(v) for v in c.st.snap(wanted[0], wanted[1], c.session.config.placement.snap_deg)]
        c.state['asked_centres'].append(dict(centre=centre, at_seconds=float(seconds)))
        return centre

    def anticipate(self, chain, current, seconds):
        """Start the members of moves expected later."""
        from .moving_run import great_circle_km
        for row in chain:
            if great_circle_km(row['centre'], current['center_deg']) < self.c.session.policy.c.min_move_km:
                continue
            self.c.request_member(self.centre_for(row['centre'], seconds),
                                  f"anticipated at {seconds:.0f} s for {row['at_seconds']:.0f} s", order=row['order'],
                                  speculative=True)

    def previous_plan(self):
        frames = self.c.state['frames']       # the last one is the frame being decided
        plan = frames[-2].get('planned_move') if len(frames) > 1 else None
        return plan if plan is not None and plan['source'] == self.c.state['current'] else None

    def decide(self, decision, current, seconds, fix, frame):
        """(decision, target): the target once this frame's move lands, else no move here."""
        from .moving_run import great_circle_km
        c = self.c
        plan, held = self.previous_plan(), None
        if seconds >= c.duration - EXACT_KM or seconds < getattr(c, 'cycle_iau_until', 0) or not fix.ok:
            frame['planned_move'] = plan
            if plan is not None and seconds >= c.duration - EXACT_KM:
                frame['move_wanted'] = dict(centre=plan['centre'], reason=plan['reason'],
                                            skipped='no fix at the frames where it was due; the run ends at this frame')
            return replace(decision, move=False), None
        frame.pop('move_wanted', None)        # recorded below, at the frame the move lands
        admit = lambda centre: c.admits(centre, seconds, fix)
        elsewhere = lambda centre: great_circle_km(centre, current['center_deg']) > EXACT_KM
        forced = decision.move and c.storm_room(current, fix)[0] < c.session.policy.c.check_minutes
        if plan is not None and (forced or seconds >= plan['at_seconds'] - EXACT_KM):
            # it lands here, unless the storm has left what was planned
            if admit(plan['centre']):
                held = plan
            elif forced:
                held = dict(plan, centre=self.centre_for(decision.centre, seconds, admit), reason=decision.reason)
            else:
                c.event('planned-move-dropped', centre=plan['centre'], at_seconds=seconds,
                        why='the storm has left what the region there keeps safe')
            plan = None
        elif plan is None and forced:
            held = dict(centre=self.centre_for(decision.centre, seconds, admit), decided_at_seconds=seconds,
                        reason=decision.reason)
        if held is not None and not elsewhere(held['centre']):
            held = None
        if held is None and plan is None and decision.move:
            at = max(seconds + self.lead * c.check, c.landing_seconds(seconds))
            if at < c.duration - EXACT_KM:
                there = c.session.policy.decide(at, c.session.fixes, current['center_deg'])
                centre = there.centre if there.move else decision.centre
                centre = self.centre_for(centre, seconds, lambda x: c.admits(x, at, fix))
                if elsewhere(centre):
                    plan = dict(centre=centre, at_seconds=at, decided_at_seconds=seconds, reason=decision.reason,
                                source=c.state['current'])
                    c.event('move-planned', centre=centre, decided_at_seconds=seconds, at_seconds=at)
            else:
                frame['move_wanted'] = dict(centre=decision.centre, reason=decision.reason,
                                            skipped='the run ends before it can land')
        frame['planned_move'] = plan
        if plan is not None:
            c.request_member(plan['centre'], f"move planned at {plan['decided_at_seconds']:.0f} s for "
                                             f"{plan['at_seconds']:.0f} s")
        if held is None:
            return replace(decision, move=False, reason=decision.reason if plan is None else (
                f"{plan['reason']}; planned for {plan['at_seconds']:.0f} s")), None
        frame['move_wanted'] = dict(centre=held['centre'], reason=held['reason'],
                                    decided_at_seconds=held['decided_at_seconds'])
        return (replace(decision, move=True, centre=tuple(held['centre']), reason=held['reason']),
                self.wait(held, seconds, frame))

    def wait(self, held, seconds, frame):
        """The landing move's member, once it is ready."""
        c = self.c
        name = c.request_member(held['centre'], f"move due at {seconds:.0f} s")
        began, told, limit = time.monotonic(), False, c.a.hold_for_member_seconds
        while True:
            c.poll_background()
            member = c.state['members'].get(name) or {}
            pair = f"op:{c.state['current']}--{name}"
            waited = time.monotonic() - began
            if member.get('status') == 'ready':
                break
            failed = name is None or member.get('status') in ('failed', 'unstable') or (
                pair in c.state.get('operator_failures', []))
            if failed or waited >= limit:
                why = ('its preparation failed' if failed else
                       f'it is still {member.get("status")} after {waited:.0f} s (--hold-for-member-seconds {limit:.0f})')
                c.save()
                raise RuntimeError(f"--repeatable-moves: the move at {seconds:.0f} s needs member "
                                   f"{name or held['centre']}, and {why}. The run stops here rather than move at another "
                                   'time; --resume prepares it again and continues')
            if not told:
                told = True
                c.log(f'waiting at {seconds/3600:.2f} h for member {name} ({member.get("status")}); the forecast holds '
                      f'until it is ready, at most {limit:.0f} s')
            time.sleep(getattr(c, 'member_poll_seconds', 2.0))
        frame['move_wanted']['held_seconds'] = waited
        if told:
            c.event('held-for-member', name=name, seconds=waited, status='ready')      # the summary adds these up
        return name
