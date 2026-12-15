"""The backgrounds WOOF-RDA starts from (fork; reconciliation plan item R3, user decision D3).

Upstream WOOF-RDA 1.2.4 starts the 4dvar engine from RRFS or HRRR and the fast engine from HRRR.  Both are CONUS
models, so outside the United States the start and boundaries come from a global model.  The engines themselves
never read the source's files: WOOF-HEX-A's regional door (``woof hex regional --source ...``) interpolates any
source onto the run's mesh, and RDA reads the ``init.nc`` and boundary files it writes (the mesh receipt).  The
background is a recipe and receipt label, checked here:

* ``rrfs``, ``hrrr``: upstream's backgrounds, unchanged (no new checks, so a CONUS run behaves as upstream's);
* ``ifs``, ``ifs-0p1``, ``gfs`` (fork): the 4dvar engine only (the fast engine's recipe starts from HRRR).  The
  mesh receipt records the source the regional door used (``background_source``, ``lbc_source``, read from the work
  directory's ``regional-plan.json``) and a fork background refuses a receipt built from another source.  Their
  sources post forecasts every 1-6 hours, not hourly analyses, so the cold start must be an init valid in the
  window (``check_cold_start_time``), and the hourly synoptic anchor must be an init of the same source valid at
  the analysis time (``check_anchor``).  By default (correct mode, no user-supplied background) the init is valid
  DEFAULT_SPINUP_HOURS before the window instead (``--spinup-hours H``, ``check_spinup_start_time``) and RDA runs
  the control forecast through the window itself; ``--spinup-hours 0`` keeps the cold start in the window.
* ``era5`` (fork, "RDA anywhere" item A6): ECMWF ERA5 through the regional door's ``era5`` row (the keyless Google
  ARCO store, 1940 on; ``era5-cds`` is the Copernicus route).  It has hourly analyses and no forecast hours, so
  every hour from the init to the end of the run must already be in the archive.
* ``auto`` (fork, item A6; opt-in, never a default): :func:`choose_auto` picks, for the run's date, the first
  source row of :data:`AUTO_RANKING` whose fetcher reaches that date (:data:`SOURCE_WINDOWS`) and whose background
  the recipe admits, and refuses by name when none does.  The run then needs a mesh receipt built from that very
  row (:func:`check_auto_receipt`).
"""
from __future__ import annotations

import datetime as dt
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

from .errors import RefusedInputError
from .physics_mode import PHYSICS_MODE_EXACT

UPSTREAM_BACKGROUNDS = ("rrfs", "hrrr")
FORK_BACKGROUNDS = ("ifs", "ifs-0p1", "gfs", "era5")
BACKGROUNDS = UPSTREAM_BACKGROUNDS + FORK_BACKGROUNDS
#: ``--background auto``: not a background of its own but a choice among the fork's by date (:func:`choose_auto`).
AUTO = "auto"

#: The WOOF-HEX-A source rows (woof/hex/data/init-sources.v1.json) each background admits.
SOURCE_ROWS: Dict[str, tuple] = {
    "rrfs": ("rrfs", "rrfs-gfs", "rrfs-ens"),
    "hrrr": ("hrrr", "hrrr-gfs"),
    "ifs": ("ifs", "ifs-gfs-top"),            # IFS below 50 hPa, GFS above
    "ifs-0p1": ("ifs-0p1",),
    "gfs": ("gfs", "gfs-gdex", "gfs-rrfs"),   # gfs-rrfs: GFS with every isobaric level (pgrb2 + pgrb2b)
    "era5": ("era5", "era5-cds"),             # era5: the keyless Google ARCO store; era5-cds: Copernicus CDS
}

#: The largest gap between a fork background's cold-start init and the window it starts (seconds).
COLD_START_TOLERANCE_S = 60.0

#: The spin-up a fork background gets when ``--spinup-hours`` is not given (hours before the window starts).
DEFAULT_SPINUP_HOURS = 12.0


def validate(background: Optional[str]) -> str:
    """The background's canonical spelling, or a refusal naming the bad one."""
    src = str(background or "").strip().lower()
    if src not in BACKGROUNDS:
        raise RefusedInputError(f"INVALID BACKGROUND '{background}': expected one of {list(BACKGROUNDS)}")
    return src


def is_fork(background: str) -> bool:
    return str(background).strip().lower() in FORK_BACKGROUNDS


def work_dir_sources(work_dir: Path) -> Dict[str, str]:
    """The start and boundary sources a WOOF-HEX-A regional work directory used (its ``regional-plan.json``);
    empty when the plan is missing or names none."""
    plan_p = Path(work_dir) / "regional-plan.json"
    if not plan_p.is_file():
        return {}
    try:
        plan = json.loads(plan_p.read_text(encoding="utf-8"))
    except Exception:
        return {}
    out: Dict[str, str] = {}
    src = (plan.get("source") or {}).get("id")
    if src:
        out["background_source"] = str(src)
        bsrc = (plan.get("boundary_source") or {}).get("id") or src
        out["lbc_source"] = str(bsrc)
    return out


def _family(source_row: str) -> Optional[str]:
    for bg, rows in SOURCE_ROWS.items():
        if source_row in rows:
            return bg
    return None


def check_mesh_receipt(background: str, rec: Mapping[str, Any], receipt_path: Path) -> Dict[str, Any]:
    """The receipt's recorded sources, refused for a fork background when they are missing or another source's.

    Upstream backgrounds get no new check (their receipts may predate the record)."""
    src = validate(background)
    recorded = {k: rec.get(k) for k in ("background_source", "lbc_source") if rec.get(k)}
    if not is_fork(src):
        return recorded
    if not recorded.get("background_source"):
        raise RefusedInputError(
            f"--background {src} needs a mesh receipt that records its source (background_source): rebuild "
            f"{Path(receipt_path).name} with `woof rda mesh-receipt` from the regional work directory")
    for key in ("background_source", "lbc_source"):
        row = recorded.get(key)
        if row is not None and _family(str(row)) != src:
            raise RefusedInputError(
                f"BACKGROUND MISMATCH: --background {src} but the mesh receipt's {key} is {row!r} "
                f"(admitted: {list(SOURCE_ROWS[src])})")
    return recorded


def default_spinup_hours(background: str, physics_mode: Optional[str]) -> float:
    """``--spinup-hours`` when it is not given: DEFAULT_SPINUP_HOURS for a fork background in correct mode; 0 (the
    cold start) for upstream's backgrounds and for ``--physics-mode exact``, which reproduces upstream's legs."""
    if is_fork(background) and str(physics_mode or "").strip().lower() != PHYSICS_MODE_EXACT:
        return DEFAULT_SPINUP_HOURS
    return 0.0


def check_cold_start_time(background: str, init_xtime: Optional[dt.datetime], window_start: dt.datetime,
                          window_end: dt.datetime, init_path: Path) -> None:
    """A fork background's cold start (the receipt's init used as the window's background) must be valid inside
    the window: its sources have no hourly analysis to fall back on."""
    if not is_fork(background):
        return
    if init_xtime is None:
        raise RefusedInputError(f"--background {background}: the cold-start init {Path(init_path).name} has no xtime")
    tol = dt.timedelta(seconds=COLD_START_TOLERANCE_S)
    if not (window_start - tol <= init_xtime <= window_end + tol):
        raise RefusedInputError(
            f"XTIME MISMATCH on cold start ({Path(init_path).name}): --background {background} init is valid at "
            f"{init_xtime.isoformat()}, outside the window {window_start.isoformat()} .. {window_end.isoformat()}; "
            f"build the init at the source lead valid in the window (woof hex regional --cycle ... --lead-hours ...)")


def check_spinup_start_time(background: str, init_xtime: Optional[dt.datetime], spinup_start: dt.datetime,
                            spinup_hours: float, init_path: Path, default: bool = False) -> None:
    """The spin-up leg (``--spinup-hours H``, DEFAULT_SPINUP_HOURS for a fork background) starts the hex model from
    the receipt's init at ``t_beg - H``: it is for a fork background only, and the init must be valid at that time.
    ``default`` (H was not given) names the opt-out in the refusal."""
    if not is_fork(background):
        raise RefusedInputError(
            f"--spinup-hours is for the fork's backgrounds {list(FORK_BACKGROUNDS)}, not --background {background}")
    if init_xtime is None:
        raise RefusedInputError(f"--background {background}: the spin-up init {Path(init_path).name} has no xtime")
    if abs((init_xtime - spinup_start).total_seconds()) > COLD_START_TOLERANCE_S:
        how = (f"--background {background} spins up {spinup_hours:g} h by default (--spinup-hours not given)"
               if default else f"--spinup-hours {spinup_hours:g}")
        raise RefusedInputError(
            f"XTIME MISMATCH on spin-up start ({Path(init_path).name}): {how}; the control run starts at "
            f"{spinup_start.isoformat()} (window start minus {spinup_hours:g} h) but the init is "
            f"valid at {init_xtime.isoformat()}; build the init at that time (woof hex regional --cycle C "
            f"--lead-hours L with C + L = {spinup_start.strftime('%Y-%m-%dT%H:%MZ')})"
            + (", or pass --spinup-hours 0 for a cold start in the window" if default else ""))


def check_anchor(background: str, anchor_xtime: Optional[dt.datetime], t0: dt.datetime, anchor_path: Path) -> None:
    """A fork background's hourly synoptic anchor must be an init valid at the analysis time."""
    if not is_fork(background):
        return
    if anchor_xtime is None or abs((anchor_xtime - t0).total_seconds()) > COLD_START_TOLERANCE_S:
        raise RefusedInputError(
            f"XTIME MISMATCH on --hourly-anchor-nc ({Path(anchor_path).name}): --background {background} needs an "
            f"init valid at the analysis time {t0.isoformat()}, got "
            f"{anchor_xtime.isoformat() if anchor_xtime else 'no xtime'}")


# ---------------------------------------------------------------------------------------------------------------
# --background auto (fork, "RDA anywhere" item A6)
# ---------------------------------------------------------------------------------------------------------------

UTC = dt.timezone.utc


@dataclass(frozen=True)
class SourceWindow:
    """The dates one regional-door source row's fetcher reaches (woof/hex/data/init-sources.v1.json)."""

    row: str
    background: str
    first: dt.datetime                 # the earliest source cycle (analysis hour) the row's URLs reach
    cycle_hours: Tuple[int, ...]       # the cycles the row's URLs reach (an analysis row: every hour)
    lag_hours: float                   # from a cycle (analysis hour) to the row's files being posted
    analyses_only: bool                # no forecast hours: the boundaries are the source's own later analyses
    max_lead_hours: Optional[float]    # the longest lead the row's cycles post (None: analyses only)
    receipt_rows: Tuple[str, ...]      # the regional-door rows a receipt may name for this choice (same data)
    basis: str


def _utc(y: int, m: int, d: int, h: int = 0) -> dt.datetime:
    return dt.datetime(y, m, d, h, tzinfo=UTC)


#: The windows ``--background auto`` chooses among, checked against the row's URLs on 2026-12-15.
SOURCE_WINDOWS: Dict[str, SourceWindow] = {w.row: w for w in (
    SourceWindow("ifs-0p1", "ifs-0p1", _utc(2026, 10, 20, 12), (0, 6, 12, 18), 575 / 60.0, False, 144.0,
                 ("ifs-0p1",),
                 "the row's own cycles block: first posted cycle 2026-10-20 06Z, which has no soil layers and is "
                 "refused, so 12Z; posting.lag_minutes 575"),
    SourceWindow("ifs-gfs-top", "ifs", _utc(2024, 2, 28, 12), (0, 12), 450 / 60.0, False, 144.0,
                 ("ifs-gfs-top",),
                 "the row reads ECMWF open data's ifs/0p25/oper layout (Google and AWS mirrors), whose first object "
                 "is the 2024-02-28 12Z run (earlier runs sit under 0p25/ or 0p4-beta/, which no row reads; probed "
                 "2026-12-15); a cycle before the 2024-12-02 18Z run has no surface geopotential and takes the "
                 "2024-12-03 00Z step-0 z (the row's terrain_donor, as the ifs row), and before the 2024-11-12 12Z "
                 "run its soil is st/stl2-4/swvl1-4 among the surface fields; its 06/18Z runs were under scda/ until "
                 "late 2024, which this row does not read, so 00/12Z; the GFS above 50 hPa and the sea ice reach "
                 "back to 2021; posting.lag_minutes 450"),
    SourceWindow("gfs", "gfs", _utc(2015, 1, 15, 0), (0, 6, 12, 18), 211 / 60.0, False, 384.0,
                 ("gfs", "gfs-gdex", "gfs-rrfs"),
                 "the row's mirrors: NOAA's AWS bucket from 2021-01-01, then NSF NCAR GDEX d084001 from 2015-01-15 "
                 "(whole files, about 48 h behind real time); posting.lag_minutes 211"),
    SourceWindow("era5", "era5", _utc(1940, 1, 1, 0), tuple(range(24)), 7 * 24.0, True, None,
                 ("era5", "era5-cds"),
                 "the Google ARCO ERA5 store (valid_time_start 1940-01-01); its preliminary ERA5T ended 6 days "
                 "before real time when read on 2026-12-15, so 7 days"),
)}

#: Before this, the gfs row's files come from NSF NCAR GDEX d084001, which keeps 3-hourly leads only: the regional
#: door then needs ``--boundary-interval-hours 3`` (its default hourly boundaries ask f001 and refuse).
GFS_AWS_FIRST = _utc(2021, 1, 1, 0)


def regional_args(row: str, init_valid: dt.datetime) -> Tuple[str, ...]:
    """Extra ``woof hex regional`` arguments the row needs at that date (empty for most)."""
    if row == "gfs" and init_valid < GFS_AWS_FIRST:
        return ("--boundary-interval-hours", "3")
    return ()


#: ``--background auto``'s preference, best first.  The 13-level ``ifs`` row is not on it: its ladder stops at
#: 50 hPa and some starts fail above it, which ``ifs-gfs-top`` (GFS above 50 hPa) does not.
AUTO_RANKING: Tuple[str, ...] = ("ifs-0p1", "ifs-gfs-top", "gfs", "era5")


def _floor_cycle(when: dt.datetime, hours: Sequence[int]) -> dt.datetime:
    """The latest cycle at or before ``when`` among the UTC ``hours``."""
    day = when.replace(minute=0, second=0, microsecond=0)
    for back in range(0, 48):
        c = day - dt.timedelta(hours=back)
        if c.hour in hours and c <= when:
            return c
    raise AssertionError("no cycle hour in two days")


def _iso(t: dt.datetime) -> str:
    return t.astimezone(UTC).strftime("%Y-%m-%dT%H:%MZ")


def window_refusal(w: SourceWindow, init_valid: dt.datetime, run_end: dt.datetime, now: dt.datetime) -> Optional[str]:
    """Why row ``w`` cannot start a run whose init is valid at ``init_valid`` and which needs boundaries to
    ``run_end``, judged at ``now``; None when it can."""
    if init_valid < w.first:
        return f"its archive starts at {_iso(w.first)}, after the init time {_iso(init_valid)}"
    posted = now - dt.timedelta(hours=w.lag_hours)
    if w.analyses_only:
        if run_end > posted:
            return (f"its analyses reach about {w.lag_hours / 24.0:g} days behind real time ({_iso(posted)}), "
                    f"and the run needs them to {_iso(run_end)}")
        return None
    cycle = _floor_cycle(min(init_valid, posted), w.cycle_hours)
    if cycle < w.first:
        return f"no cycle of it at or before the init time {_iso(init_valid)} is posted yet"
    lead = (run_end - cycle).total_seconds() / 3600.0
    if w.max_lead_hours is not None and lead > w.max_lead_hours:
        return (f"its newest posted cycle at or before the init, {_iso(cycle)}, would need a {lead:g} h lead to "
                f"{_iso(run_end)}; it posts {w.max_lead_hours:g} h")
    return None


@dataclass(frozen=True)
class AutoChoice:
    """What ``--background auto`` resolved to, for the run and its record."""

    background: str
    source_row: str
    init_valid: dt.datetime
    run_end: dt.datetime
    source_cycle: Optional[dt.datetime]
    passed_over: Tuple[Tuple[str, str], ...]   # (row, why) of every better-ranked row

    def as_record(self) -> Dict[str, Any]:
        return {"requested": AUTO, "background": self.background, "source_row": self.source_row,
                "receipt_rows": list(SOURCE_WINDOWS[self.source_row].receipt_rows),
                "init_valid": _iso(self.init_valid), "init_on_the_hour": self.init_valid.minute == 0,
                "run_end": _iso(self.run_end),
                "regional_args": list(regional_args(self.source_row, self.init_valid)),
                "source_cycle": _iso(self.source_cycle) if self.source_cycle else None,
                "passed_over": [{"source_row": r, "reason": why} for r, why in self.passed_over],
                "basis": SOURCE_WINDOWS[self.source_row].basis}


def auto_init_valid(t0: dt.datetime, *, window_minutes: float, spinup_hours: float) -> dt.datetime:
    """When the run's init must be valid: t0 for a cold start (any time in the window will do, t0 the latest),
    else the spin-up's start, ``spinup_hours`` before the window."""
    if spinup_hours <= 0:
        return t0
    return t0 - dt.timedelta(minutes=float(window_minutes)) - dt.timedelta(hours=float(spinup_hours))


def choose_auto(t0: dt.datetime, *, admitted: Sequence[str], window_minutes: float, spinup_hours: float,
                forecast_hours: float, now: Optional[dt.datetime] = None) -> AutoChoice:
    """``--background auto``: the first row of :data:`AUTO_RANKING` that reaches the run's dates and whose
    background the recipe admits (``admitted``); a refusal naming every row's reason when none does.  Every row on
    the ranking is global, so the area never rules one out; the recipe's admitted backgrounds (its region) can."""
    t0 = t0.astimezone(UTC) if t0.tzinfo else t0.replace(tzinfo=UTC)
    now = now or dt.datetime.now(UTC)
    now = now.astimezone(UTC) if now.tzinfo else now.replace(tzinfo=UTC)
    if t0 > now:
        raise RefusedInputError(f"NO BACKGROUND for --background auto at {_iso(t0)}: the analysis time is in the "
                                f"future ({_iso(now)} now), with no observations to assimilate")
    init_valid = auto_init_valid(t0, window_minutes=window_minutes, spinup_hours=spinup_hours)
    run_end = t0 + dt.timedelta(hours=max(0.0, float(forecast_hours)))
    allowed = {str(b).strip().lower() for b in admitted}
    passed: list = []
    for row in AUTO_RANKING:
        w = SOURCE_WINDOWS[row]
        why = (f"the recipe does not admit --background {w.background}" if w.background not in allowed
               else window_refusal(w, init_valid, run_end, now))
        if why is None:
            posted = now - dt.timedelta(hours=w.lag_hours)
            cycle = None if w.analyses_only else _floor_cycle(min(init_valid, posted), w.cycle_hours)
            return AutoChoice(w.background, row, init_valid, run_end, cycle, tuple(passed))
        passed.append((row, why))
    raise RefusedInputError(
        f"NO BACKGROUND for --background auto at {_iso(t0)} (init valid {_iso(init_valid)}, run to "
        f"{_iso(run_end)}): " + "; ".join(f"{r}: {why}" for r, why in passed))


def check_auto_receipt(choice: AutoChoice, receipt_path: Path) -> None:
    """``--background auto`` runs only on a mesh receipt built from the row it chose, or a row holding the same data
    (:attr:`SourceWindow.receipt_rows`: gfs-gdex for gfs, era5-cds for era5); another row of the same background
    (the 13-level ifs for ifs-gfs-top) would run, unasked, on a source the chooser ranked lower or ruled out."""
    try:
        rec = json.loads(Path(receipt_path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return  # the runner refuses a missing receipt by name
    except Exception as exc:
        raise RefusedInputError(f"--background auto: cannot read the mesh receipt {receipt_path}: {exc}") from exc
    row = rec.get("background_source")
    if row not in SOURCE_WINDOWS[choice.source_row].receipt_rows:
        raise RefusedInputError(
            f"BACKGROUND MISMATCH: --background auto chose {choice.source_row} for an init valid at "
            f"{_iso(choice.init_valid)}, but the mesh receipt {Path(receipt_path).name} was built from {row!r}; "
            f"rebuild it with `woof hex regional --source {choice.source_row} ...`, or pass --background "
            f"{_family(str(row)) or '<its background>'} to run on it")
