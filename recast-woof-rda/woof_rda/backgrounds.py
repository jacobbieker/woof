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
  the analysis time (``check_anchor``).  With ``--spinup-hours H`` (opt-in) the init is valid at the window start
  minus H instead (``check_spinup_start_time``) and RDA runs the control forecast through the window itself.
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

from .errors import RefusedInputError

UPSTREAM_BACKGROUNDS = ("rrfs", "hrrr")
FORK_BACKGROUNDS = ("ifs", "ifs-0p1", "gfs")
BACKGROUNDS = UPSTREAM_BACKGROUNDS + FORK_BACKGROUNDS

#: The WOOF-HEX-A source rows (woof/hex/data/init-sources.v1.json) each background admits.
SOURCE_ROWS: Dict[str, tuple] = {
    "rrfs": ("rrfs", "rrfs-gfs", "rrfs-ens"),
    "hrrr": ("hrrr", "hrrr-gfs"),
    "ifs": ("ifs", "ifs-gfs-top"),            # IFS below 50 hPa, GFS above
    "ifs-0p1": ("ifs-0p1",),
    "gfs": ("gfs", "gfs-gdex", "gfs-rrfs"),   # gfs-rrfs: GFS with every isobaric level (pgrb2 + pgrb2b)
}

#: The largest gap between a fork background's cold-start init and the window it starts (seconds).
COLD_START_TOLERANCE_S = 60.0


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
                            spinup_hours: float, init_path: Path) -> None:
    """The spin-up leg (fork, opt-in ``--spinup-hours H``) starts the hex model from the receipt's init at
    ``t_beg - H``: it is for a fork background only, and the init must be valid at that time."""
    if not is_fork(background):
        raise RefusedInputError(
            f"--spinup-hours is for the fork's backgrounds {list(FORK_BACKGROUNDS)}, not --background {background}")
    if init_xtime is None:
        raise RefusedInputError(f"--background {background}: the spin-up init {Path(init_path).name} has no xtime")
    if abs((init_xtime - spinup_start).total_seconds()) > COLD_START_TOLERANCE_S:
        raise RefusedInputError(
            f"XTIME MISMATCH on spin-up start ({Path(init_path).name}): --spinup-hours {spinup_hours:g} starts the "
            f"control run at {spinup_start.isoformat()} (window start minus {spinup_hours:g} h) but the init is "
            f"valid at {init_xtime.isoformat()}; build the init at that time (woof hex regional --cycle C "
            f"--lead-hours L with C + L = {spinup_start.strftime('%Y-%m-%dT%H:%MZ')})")


def check_anchor(background: str, anchor_xtime: Optional[dt.datetime], t0: dt.datetime, anchor_path: Path) -> None:
    """A fork background's hourly synoptic anchor must be an init valid at the analysis time."""
    if not is_fork(background):
        return
    if anchor_xtime is None or abs((anchor_xtime - t0).total_seconds()) > COLD_START_TOLERANCE_S:
        raise RefusedInputError(
            f"XTIME MISMATCH on --hourly-anchor-nc ({Path(anchor_path).name}): --background {background} needs an "
            f"init valid at the analysis time {t0.isoformat()}, got "
            f"{anchor_xtime.isoformat() if anchor_xtime else 'no xtime'}")
