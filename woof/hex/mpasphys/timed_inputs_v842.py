"""Recurring deck input streams read on their own alarms, as the MPAS core's time loop reads them.

Every step, before ``atm_do_timestep``, the core reads each input stream whose input alarm rings, with
``whence=MPAS_STREAM_LATEST_BEFORE``, and resets that alarm (MPAS-Model-rrfs 44c0849 and MPAS-A v8.4.2
src/core_atmosphere/mpas_atm_core.F, the "Read external field updates" loop; RRFSx 44c0849 :813-840).  This route
already owns ``surface`` (the surface update service), ``lbc_in`` (the regional boundary) and the start streams
(``input``, ``restart``, ``da_state``, ``iau``, ``invariant``); this module reads the rest.  The one a fork deck uses
is the RRFS smoke fire input, ``smoke_retro_input`` (registry.chemistry.xml: ``smoke.init.retro.$Y-$M-$D_$h.$m.$s.nc``,
``filename_interval="input_interval"``, ``input_interval="1:00:00"``; e_bb_in, frp_in, fre_in), whose hourly files
change the fire emission every hour.

THE BREAKAGE THIS PREVENTS: the route read such a stream once, at the start (and only when --stream-input named
its file), and never again, so a run kept the first hour's fire power and emission for the whole forecast where
native took each hour's file at the top of the hour; and a deck that named the hourly files only by template read
none of them, so the run had no fires at all, with no message.

The schedule is the framework's own (src/framework/mpas_timekeeping.F, xml_stream_parser.c,
mpas_stream_manager.F):

* the input alarm is added at the clock's start with the stream's interval, so it first rings at the start
  (``prevRingTime = start - interval``) and then whenever ``now >= prevRingTime + interval``; a reset moves
  ``prevRingTime`` to the latest multiple of the interval at or before now (mpas_add_clock_alarm,
  mpas_in_ringing_envelope, mpas_reset_clock_alarm);
* the file is the template expanded at the stream's reference time (the clock start) plus the whole
  ``filename_interval`` steps that fit before now (mpas_build_stream_filename), or at now itself for
  ``filename_interval="none"``;
* the record is the latest ``xtime`` at or before now; a file with no ``xtime`` is read at its first record; a file
  whose records all lie after now is retried one ``filename_interval`` earlier (read_stream, :3909-4060);
* a variable the file does not carry keeps its value (MPAS_readStream's "not in input file" warning).

A file native would fail to open stops native with a critical error at that step; this route refuses before the
first step instead, naming the file.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from fractions import Fraction
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from .driver_v842 import interval_seconds

# Streams the route reads through its own machinery (see the module docstring).
HANDLED = frozenset({'input', 'restart', 'da_state', 'iau', 'invariant', 'surface', 'lbc_in'})
_TIME = '%Y-%m-%d_%H:%M:%S'


def _recurring(value: str | None) -> bool:
    value = (value or 'none').strip()
    return bool(value) and not any(word in value for word in ('initial_only', 'final_only', 'none'))


def timed_streams(streams: Iterable[Any]) -> tuple[Any, ...]:
    """The active input streams this module reads: recurring input interval, pool fields, not owned elsewhere.

    With --adaptive-timestep the files are found at each read instead of before the first step."""
    return tuple(s for s in streams or ()
                 if 'input' in (getattr(s, 'directions', None) or ()) and getattr(s, 'name', None) not in HANDLED
                 and _recurring(getattr(s, 'input_interval', 'none')) and getattr(s, 'fields', None))


def _seconds(value) -> Fraction:
    return value if isinstance(value, Fraction) else Fraction(str(value))


def _xtimes(dataset) -> list[datetime] | None:
    if 'xtime' not in dataset.variables:
        return None
    variable = dataset.variables['xtime']
    variable.set_auto_mask(False)
    raw = np.asarray(variable[:], dtype='S1')
    rows = raw.reshape(raw.shape[0], -1) if raw.ndim > 1 else raw.reshape(1, -1)
    return [datetime.strptime(row.tobytes().decode('ascii').strip(' \0')[:19], _TIME) for row in rows]


@dataclass
class TimedRead:
    """One read: the step and model time it ran at, and the file and record it took."""
    stream: str
    step: int
    valid: str
    path: str
    record: int
    record_time: str | None


class TimedInputStream:
    """One recurring input stream's alarm, file and record choice."""

    def __init__(self, stream, *, start: str, roots: Sequence[Path] = ()):
        self.stream = stream
        self.name = stream.name
        self.start = datetime.strptime(start, _TIME)
        try:
            self.interval = interval_seconds(stream.input_interval)
        except ValueError as error:
            raise ValueError(f'input stream {stream.name}: input_interval {stream.input_interval!r} is not a fixed '
                             f'interval this route can schedule ({error})') from None
        filename_interval = (getattr(stream, 'filename_interval', 'none') or 'none').strip()
        if filename_interval == 'output':
            raise ValueError(f"input stream {stream.name}: filename_interval='output' names no input file time")
        try:
            self.filename_interval = interval_seconds(filename_interval)
        except ValueError as error:
            raise ValueError(f'input stream {stream.name}: filename_interval {filename_interval!r} is not a fixed '
                             f'interval this route can schedule ({error})') from None
        self.template = stream.filename
        self.bound = Path(stream.input_file).resolve() if getattr(stream, 'input_file', None) else None
        found = [self.bound.parent] if self.bound is not None else []
        self.roots = tuple(dict.fromkeys([*found, *(Path(r) for r in roots)]))
        self.previous = -self.interval      # prevRingTime, seconds since the clock start
        self._datasets = {}

    # --- clock ---------------------------------------------------------------------------------------------
    def due(self, seconds: Fraction) -> bool:
        return seconds >= self.previous + self.interval

    def reset(self, seconds: Fraction) -> None:
        self.previous = seconds - (seconds - self.previous) % self.interval

    # --- files ---------------------------------------------------------------------------------------------
    def _expand(self, when: datetime) -> str:
        from .runtime_v842 import expand_input_filename
        return expand_input_filename(self.template, when.strftime(_TIME))

    def _file_time(self, seconds: Fraction) -> datetime:
        if self.filename_interval is None:
            offset = seconds
        else:
            offset = (seconds // self.filename_interval) * self.filename_interval
        return self.start + timedelta(seconds=float(offset))

    def _locate(self, when: datetime) -> Path | None:
        name = self._expand(when)
        if self.bound is not None and when == self.start:
            return self.bound
        if Path(name).is_absolute():
            return Path(name) if Path(name).is_file() else None
        return next((root / name for root in self.roots if (root / name).is_file()), None)

    def _times(self, path: Path):
        if path not in self._datasets:
            import netCDF4
            with netCDF4.Dataset(path) as dataset:
                self._datasets[path] = _xtimes(dataset)
        return self._datasets[path]

    def select(self, seconds: Fraction) -> tuple[Path, int, datetime | None]:
        """The file and record native reads at ``seconds`` past the start (LATEST_BEFORE)."""
        now = self.start + timedelta(seconds=float(seconds))
        when = self._file_time(seconds)
        path = self._locate(when)
        if path is None:
            raise FileNotFoundError(
                f"input stream {self.name} reads {self._expand(when)} at {now.strftime(_TIME)}, not found in "
                f"{', '.join(str(r) for r in self.roots) or 'no directory'}; native stops there ('attempted to read "
                f"non-existent file'). Put each file beside the deck or the init, or set the stream's input_interval "
                f'to "none"')
        times = self._times(path)
        if times is None:
            return path, 0, None
        before = [i for i, t in enumerate(times) if t <= now]
        if before:
            record = max(before, key=lambda i: times[i])
            return path, record, times[record]
        if self.filename_interval is not None:
            earlier = self._locate(self._file_time(seconds - self.filename_interval))
            if earlier is not None and (earlier_times := self._times(earlier)) is not None:
                before = [i for i, t in enumerate(earlier_times) if t <= now]
                if before:
                    record = max(before, key=lambda i: earlier_times[i])
                    return earlier, record, earlier_times[record]
        raise ValueError(f'input stream {self.name}: {path} holds no record at or before {now.strftime(_TIME)} '
                         f'(xtime {", ".join(t.strftime(_TIME) for t in times)}); native finds none either')


def _targets(layout, fields):
    """(row, component index or None, file variable) for every pool field a stream lists."""
    rows = {r['name']: r for r in layout.fields}
    components = {c: r for r in layout.fields for c in r['components']}
    for name in fields:
        row = rows.get(name)
        if row is not None and row['components']:
            for index, component in enumerate(row['components']):
                yield row, index, component
        elif row is not None:
            yield row, None, name
        elif name in components:
            row = components[name]
            yield row, row['components'].index(name), name


def _host(value) -> np.ndarray:
    return np.array(value.get() if hasattr(value, 'get') else value, copy=True)


class TimedInputs:
    """Every timed stream of a run, read into the session's pools before the step whose alarm rings."""

    def __init__(self, streams, layout, *, start: str, roots: Sequence[Path] = ()):
        self.layout = layout
        self.streams = tuple(TimedInputStream(s, start=start, roots=roots) for s in timed_streams(streams))
        self.reads: list[TimedRead] = []
        self.missing: dict[str, list[str]] = {}

    def __bool__(self) -> bool:
        return bool(self.streams)

    def schedule(self, times: Iterable[tuple[int, Fraction]]) -> list[tuple[str, int, str, str, int]]:
        """Every read a run with these step start times makes, without reading; refuses a file native lacks."""
        plan = []
        clocks = {s.name: s.previous for s in self.streams}
        for step, seconds in times:
            seconds = _seconds(seconds)
            for stream in self.streams:
                if seconds >= clocks[stream.name] + stream.interval:
                    path, record, _ = stream.select(seconds)
                    plan.append((stream.name, step, str(seconds), str(path), record))
                    clocks[stream.name] = seconds - (seconds - clocks[stream.name]) % stream.interval
        return plan

    def before_step(self, session, step: int, seconds) -> list[TimedRead]:
        """Read every stream whose alarm rings at ``seconds`` past the start; mpas_atm_core.F:813-840."""
        seconds = _seconds(seconds)
        done = []
        for stream in self.streams:
            if not stream.due(seconds):
                continue
            path, record, record_time = stream.select(seconds)
            self._read(session, stream, path, record)
            stream.reset(seconds)
            read = TimedRead(stream.name, int(step), (stream.start + timedelta(seconds=float(seconds))).strftime(_TIME),
                             str(path), int(record), None if record_time is None else record_time.strftime(_TIME))
            self.reads.append(read)
            done.append(read)
        return done

    def _read(self, session, stream, path, record) -> None:
        import netCDF4
        updates = {}
        with netCDF4.Dataset(path) as dataset:
            for row, index, variable in _targets(self.layout, stream.stream.fields):
                if variable not in dataset.variables:
                    missing = self.missing.setdefault(stream.name, [])
                    if variable not in missing:
                        missing.append(variable)
                    continue
                var = dataset.variables[variable]
                var.set_auto_mask(False)
                dims = list(var.dimensions)
                words = np.asarray(var[record] if dims and dims[0] == 'Time' else var[:])
                key = (row['pool'], row['name'])
                if key not in updates:
                    updates[key] = (row, _host(session.field(row['pool'], row['name'])))
                target = updates[key][1] if index is None else updates[key][1][index]
                value = np.ascontiguousarray(words.T).astype(target.dtype, copy=False)
                if value.shape != target.shape:
                    raise ValueError(f'input stream {stream.name}: {path} {variable} has extent {value.shape}, the '
                                     f"run's {row['pool']}.{row['name']} {target.shape}")
                target[...] = value
        for (pool, name), (_, words) in updates.items():
            session.put(pool, name, words)

    def receipt(self) -> dict:
        return dict(streams=[dict(name=s.name, template=s.template, input_interval=s.stream.input_interval,
                                  filename_interval=getattr(s.stream, 'filename_interval', 'none'),
                                  roots=[str(r) for r in s.roots]) for s in self.streams],
                    reads=[r.__dict__ for r in self.reads], missing_variables=self.missing)


def admission_refusal(*, execution, resumed, moving) -> str | None:
    """Run shapes the timed reads are not wired into yet, refused by name rather than read once."""
    if execution is not None:
        return ('recurring deck input streams (e.g. the RRFS smoke_retro_input fire files) are read on one process '
                'only; this run splits the mesh across ranks or rate classes')
    if resumed:
        return ('recurring deck input streams (e.g. the RRFS smoke_retro_input fire files) are not read on a '
                'resumed segment yet: its alarm phase is the restart\'s')
    if moving is not None and not getattr(moving, 'fixed_mesh', False):
        return ('recurring deck input streams (e.g. the RRFS smoke_retro_input fire files) hold cell words; a '
                'moving region changes its cells')
    return None
