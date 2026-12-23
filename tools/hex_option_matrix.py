"""Hex forecast smoke matrix: every generic-seam column option through a real
``woof hex forecast`` (hex parity plan item 1.3).

WHAT THIS IS.  ``tests/mpas_column_physics_cases.selections()`` is the menu of
WRF column options the R1 generic seam accepts (one option changed at a time
from the frozen default, with WRF's own pairing partners).  The column sweep
(tests/test_mpas_column_physics_gpu.py) runs each one for 3 steps on synthetic
columns.  This tool runs each one as a FORECAST on a staged hex case, through
the forecast door's own subprocess, and records per row:

- the outcome: ``ran``, ``refused`` (with the door's named reason; a missing
  per-cell input of the surface-input contract is ``refused (needs X)``),
  ``non-finite``, ``budget`` or ``error``;
- finiteness of every floating history field in every frame;
- the dry-mass and water budgets over the history window (below);
- the receipt's resolved physics: the seam, the sealed engine assignment and
  the per-scheme call counts;
- wall time.

THE CASE.  Nothing site-specific is in this file.  ``--case CASE.json`` names
the staged inputs:

    {"forecast_args": ["--mesh", "...", "--grid", "...", "--static", "...",
                       "--init", "...", "--lbc-dir", "...",
                       "--init-source", "...", "--start-time", "...",
                       "--dt", "row", "--experimental-dt"],
     "static": "<the static file, for areaCell and bdyMaskCell>",
     "suite": "arwen_mpas_column",
     "base_physics": {"config_gwdo_scheme": "off"},
     "env": {"WOOF_HEX_MESH_ROWS": "..."},
     "hours": 1,
     "row_args": {"<option>": ["--<forecast flag>", "<value>"]},
     "label": "a description without paths, for the results"}

``base_physics`` are ``--physics`` assignments every row carries (a row's own
assignment of the same engine key wins; a drag row drops a base
``config_gwdo_scheme``); :data:`HEX_PARTNERS` adds what the hex door needs
beside a selection; ``row_args`` adds door flags for one row.

BUDGETS.  On a limited-area case neither budget closes by itself: the lateral
boundaries carry mass and water in and out.  The tool therefore reports the
raw terms and grades each row AGAINST THE BASELINE ROW of the same backend
(the frozen default selection, ``microphysics.wsm6-mp6``), which shares the
dycore, the boundaries and the initial state:

- dry mass ``M = sum(areaCell * sum_k rho * dz)`` (MPAS's diagnosed ``rho``
  is the dry-air density); graded on ``dM/M0`` minus the baseline's.  Column
  physics on the R1 seam does not change dry mass, so a row whose relative
  change departs from the baseline's by more than ``DRY_TOL`` moved mass the
  dynamics did not;
- water ``W = sum(areaCell * sum_k rho * (qv+qc+qr+qi+qs+qg+qh) * dz)`` plus
  the accumulated precipitation ``sum(areaCell * (rainc + rainnc))`` (kg; MPAS
  ``rainnc`` already holds every frozen category), minus the surface
  evaporation, ``qfx`` summed over every step (:func:`door`); graded on the
  residual relative to ``W0`` minus the baseline's, at ``WATER_TOL``.

Both are also computed over interior cells only (``bdyMaskCell == 0``), and
when the static has a boundary zone the GRADE uses those: the zone's state is
relaxed toward the boundary stream, so what a scheme does to water there is
not its own budget.  Before 2026-12-23 the evaporation was the mean of the
first and last history frames' ``qfx``.  The first frame holds the cold
start's flux, so a row whose first step evaporated hard failed on water that
never left the ground (slab and Pleim-Xiu, 6.7 and 5.5 mm in an hour against
0.1 for Noah-MP).  A run without the column seam (the MPAS suites) still uses
the two frames, and ``evap_from`` says which.  The grade is a screen, and a
flagged row is read, not condemned.

Usage (pixi; mac Metal ``-e mlx``, pb CUDA ``-e default``)::

    python tools/hex_option_matrix.py plan
    python tools/hex_option_matrix.py run --case CASE.json --out DIR \\
        --backend cuda [--only NAME ...] [--components microphysics ...]
    python tools/hex_option_matrix.py publish RESULTS.json [...] -o EVIDENCE.json
    python tools/hex_option_matrix.py table EVIDENCE.json

``run`` writes ``DIR/results-<backend>.json`` after every row and skips rows
already recorded there (resumable); a results file of another case (its
arguments, duration, environment, physics, row flags or input files) is
refused rather than resumed.  ``publish`` refuses inputs that are not one
comparison (two files of one backend, different cases or durations, a row
run with different assignments).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
SCHEMA = "woof.hex-option-matrix/v1"

#: The selections the column sweep itself leaves out (the dycore owns
#: turbulence on hex: les/horiz-mixing, refused via dycore_owned).
SKIPPED_COMPONENTS = ("turbulence",)

#: The row every other row's budgets are graded against: the frozen default
#: selection (it changes nothing from MPAS_DEFAULT_PHYSICS).
BASELINE = "microphysics.wsm6-mp6"

#: Grading tolerances against the baseline (see the module docstring).
DRY_TOL = 1.0e-3
WATER_TOL = 5.0e-2

WATER_SPECIES = ("qv", "qc", "qr", "qi", "qs", "qg", "qh")

#: Hex-side partners: what the hex door needs beside a selection's own
#: assignment, each the remedy the door's or WOOF's refusal names (``None``
#: drops a key).  The column sweep runs with convection off; a hex run at the
#: case's spacing decides ``auto`` convection to Grell-Freitas, which WOOF
#: refuses without a PBL that writes KPBL, so those rows run convection off.
HEX_PARTNERS = {
    # MYNN always hands its subgrid cloud to radiation (icloud_bl=1).
    "pbl.mynn": {"config_radt_cld_scheme": "cld_fraction_mynn"},
    "surface_layer.mynn": {"config_radt_cld_scheme": "cld_fraction_mynn"},
    # GF reads KPBL: no PBL (or one that never writes it) runs without it.
    "pbl.keps": {"cu_physics": "0"},
    "pbl.off": {"cu_physics": "0"},
    "surface_layer.ideal-scm": {"cu_physics": "0"},
    "surface_layer.off": {"cu_physics": "0"},
    # The door decides GF as a convection request and validates the engine
    # mapping without cu_physics, so an explicit ishallow=1 (WRF's GF
    # partner) is refused there; hex's GF route seals ishallow=1 itself.
    "cumulus.grell-freitas": {"ishallow": None},
}

#: Exceptions the driver raises to refuse a combination by name (the run
#: never started integrating); anything else that stops it is an error.
_REFUSING = ("ConfigurationRefused", "ConfigurationRefusal",
             "PhysicsVerticalPreflightError", "MissingStaticInput")


def _cases():
    """tests/mpas_column_physics_cases, the selection menu's one home."""

    tests = str(REPO / "tests")
    if tests not in sys.path:
        sys.path.insert(0, tests)
    import mpas_column_physics_cases as cases  # noqa: PLC0415
    return cases


def _value(value) -> str:
    if isinstance(value, bool):
        return str(int(value))
    return str(value)


def overrides(physics: dict, base: dict) -> dict:
    """The ``--physics`` assignments turning ``base`` into ``physics``.

    ``base`` is the engine's MPAS_DEFAULT_PHYSICS, which the R1 suite
    ``arwen_mpas_column`` resolves to.  A radiation row drops ``ra_physics``
    for its own ``ra_lw_physics``/``ra_sw_physics`` pair, which the resolver
    takes in place of the suite's (it is how the door spells it too).
    """

    return {key: _value(value) for key, value in physics.items()
            if key not in base or base[key] != value}


def plan(components=None) -> list[dict]:
    """One row per selection: ``{"option", "physics", "overrides"}``."""

    cases = _cases()
    base = dict(cases.suite.MPAS_DEFAULT_PHYSICS)
    rows = []
    selections = dict(cases.selections(components))
    if components:
        # Every row is graded against the baseline: a component filter that leaves it out would publish rows
        # as supported with no budget screen.
        selections.setdefault(BASELINE, cases.selections()[BASELINE])
    for name, physics in selections.items():
        if name.split(".")[0] in SKIPPED_COMPONENTS:
            continue
        rows.append({"option": name, "physics": physics,
                     "overrides": overrides(physics, base),
                     "hex_partners": dict(HEX_PARTNERS.get(name, {}))})
    return rows


def physics_args(row: dict, base_physics: dict) -> list[str]:
    assigned = dict(base_physics)
    if "gwd_opt" in row["overrides"]:
        assigned.pop("config_gwdo_scheme", None)
    assigned.update(row["overrides"])
    for key, value in row.get("hex_partners", {}).items():
        if value is None:
            assigned.pop(key, None)
        else:
            assigned[key] = value
    out = []
    for key, value in assigned.items():
        out += ["--physics", f"{key}={value}"]
    return out


# ---------------------------------------------------------------------------
# reading a run
# ---------------------------------------------------------------------------
_NEEDS = re.compile(r"reads (.+?)(?: per cell|,| which|;|$)")


def classify_log(text: str, returncode: int) -> dict:
    """The door's verdict from its log: ran, or the named refusal/error."""

    if re.search(r"^DOOR .*status=passed", text, re.M) and returncode == 0:
        return {"outcome": "ran"}
    missing = [line.split("missing surface input:", 1)[1].strip()
               for line in text.splitlines()
               if "missing surface input:" in line]
    if missing:
        needs = []
        for problem in missing:
            match = _NEEDS.search(problem)
            needs.append(match.group(1).strip() if match else problem[:80])
        return {"outcome": "refused", "needs": needs,
                "reason": "; ".join(missing)[:1500]}
    # The regional admission's own status line names a refusal the
    # experimental lane then overrides; it is not the run's verdict.
    lines = [line for line in text.splitlines() if line.strip()
             and not line.startswith("{")
             and not line.startswith("REGIONAL class=")
             and "the hex model (preview)" not in line]
    stopped = [line for line in lines
               if "the forecast driver stopped with" in line]
    if stopped:
        # A multi-line reason (the vertical preflight lists its violations
        # on "  - " continuation lines) is the verdict, not its first line.
        at = len(lines) - 1 - lines[::-1].index(stopped[-1])
        more = []
        for line in lines[at + 1:]:
            if not line.startswith("  - "):
                break
            more.append(line.strip())
        reason = " ".join([stopped[-1].rstrip(), *more])[:1500]
        kind = reason.split("stopped with", 1)[1].split(":", 1)[0].strip()
        if kind in _REFUSING:
            return {"outcome": "refused", "reason": reason}
        if kind == "FloatingPointError" or re.search(
                r"non-finite|nonfinite|NaN|not finite", reason):
            return {"outcome": "non-finite", "reason": reason}
        return {"outcome": "error", "reason": reason}
    if any(line.startswith("Traceback") for line in lines):
        # The door itself crashed (no driver, no named refusal).
        return {"outcome": "error", "reason": "\n".join(lines[-3:])[-1500:]}
    door = [line for line in lines if line.startswith("woof hex: ")]
    if door and returncode:
        # The door named its refusal and stopped before the driver.
        return {"outcome": "refused", "reason": door[-1][:1500]}
    tail = "\n".join(lines[-6:])
    return {"outcome": "error", "reason": tail[-1500:]}


def _sum_column(area, rho, dz, mask=None):
    column = np.sum(rho * dz, axis=1, dtype=np.float64)
    if mask is not None:
        return float(np.sum(area[mask] * column[mask]))
    return float(np.sum(area * column))


def door(path: str, argv: list[str]) -> int:
    """``woof ARGV``, with the column seam's ``qfx`` kept at every step.

    ``path`` receives ``evap`` [kg m-2, one value a cell], the seconds it
    covers and the last step's ``qfx``.  Read on the host after each step, so
    it is the flux the step applied; a step run again after a rollback
    replaces its first attempt.  A run with no column seam writes nothing, nor
    does one split over several seams (one a card), whose steps would collide.
    """
    from woof.cli import main  # noqa: PLC0415
    from woof.core import mpas_column_batch, mpas_column_suite  # noqa: PLC0415

    steps: dict[int, tuple[float, np.ndarray]] = {}
    seams, split = [], []  # a mark for each seam in the order they first ran; whether two alternate

    def keep(cls):
        inner = cls.run_phase2

        def run_phase2(self, *args, **kwargs):
            step = int(self._step_index)
            result = inner(self, *args, **kwargs)
            qfx = self._driver.fields.get("qfx")
            if qfx is not None:
                # A rollback builds a new seam and the old one never runs again; one seam a card take turns.
                mark = vars(self).setdefault("_matrix_mark", object())
                if mark not in seams:
                    seams.append(mark)
                elif mark is not seams[-1]:
                    split.append(step)
                steps[step] = (float(self._dt), np.array(
                    self._cp.asnumpy(qfx), np.float64).reshape(-1))
            return result

        cls.run_phase2 = run_phase2

    for module in (mpas_column_batch, mpas_column_suite):
        for cls in list(vars(module).values()):
            if (isinstance(cls, type) and cls.__module__ == module.__name__
                    and "run_phase2" in vars(cls)):
                keep(cls)
    try:
        return int(main(argv) or 0)
    finally:
        if steps and not split:
            np.savez(path, evap=sum(dt * qfx for dt, qfx in steps.values()),
                     seconds=sum(dt for dt, _ in steps.values()),
                     qfx=steps[max(steps)][1])


def history_budgets(frames: list[Path], static: Path, hours: float,
                    fluxes: Path | None = None) -> dict:
    """Finiteness and the dry/water budget terms over the history window.

    ``fluxes`` is :func:`door`'s file; without one the evaporation is the
    mean of the first and last frames' ``qfx`` over the window."""

    import netCDF4  # noqa: PLC0415

    with netCDF4.Dataset(static) as ds:
        area = np.asarray(ds.variables["areaCell"][:], np.float64)
        radius = float(getattr(ds, "sphere_radius", 1.0))
        if radius == 1.0:
            area = area * 6371229.0 ** 2
        interior = (np.asarray(ds.variables["bdyMaskCell"][:]) == 0
                    if "bdyMaskCell" in ds.variables else None)
    nonfinite = []
    terms = []
    species_seen = None
    for path in frames:
        with netCDF4.Dataset(path) as ds:
            ds.set_auto_mask(False)
            for name, var in ds.variables.items():
                if var.dtype.kind != "f":
                    continue
                data = np.asarray(var[:])
                if not np.all(np.isfinite(data)):
                    nonfinite.append(f"{path.name}:{name}")
            zgrid = np.asarray(ds.variables["zgrid"][:], np.float64)
            dz = np.diff(zgrid, axis=1)
            rho = np.asarray(ds.variables["rho"][0], np.float64)
            species = [name for name in WATER_SPECIES if name in ds.variables]
            species_seen = species
            q = sum(np.asarray(ds.variables[name][0], np.float64)
                    for name in species)
            q_min = {name: float(np.min(ds.variables[name][0]))
                     for name in species}
            precip = sum(np.asarray(ds.variables[name][0], np.float64)
                         for name in ("rainc", "rainnc")
                         if name in ds.variables)
            qfx = (np.asarray(ds.variables["qfx"][0], np.float64)
                   if "qfx" in ds.variables else np.zeros_like(area))
        row = {"dry": _sum_column(area, rho, dz),
               "water_atm": _sum_column(area, rho * q, dz),
               "precip": float(np.sum(area * precip)),
               "qfx": float(np.sum(area * qfx)), "q_min": q_min}
        if interior is not None:
            row.update(
                dry_interior=_sum_column(area, rho, dz, interior),
                water_atm_interior=_sum_column(area, rho * q, dz, interior),
                precip_interior=float(np.sum(area[interior]
                                             * precip[interior])),
                qfx_interior=float(np.sum(area[interior] * qfx[interior])))
        terms.append(row)
    first, last = terms[0], terms[-1]
    seconds = hours * 3600.0
    evap = 0.5 * (first["qfx"] + last["qfx"]) * seconds
    evap_interior = (None if interior is None else
                     0.5 * (first["qfx_interior"] + last["qfx_interior"]) * seconds)
    evap_from = "first and last frame"
    if fluxes is not None and Path(fluxes).is_file():
        with np.load(fluxes) as kept:
            # A limited-area mesh's columns end with one padding cell, which history leaves out.
            total, end = (kept[name][:area.size] for name in ("evap", "qfx"))
            covered = float(kept["seconds"])
        if not np.all(np.isfinite(total)):
            nonfinite.append("qfx during the run")
        # Fluxes that miss a step, or that are not the ones history holds
        # (another cell order, or a suite whose surface is not the seam's),
        # are not used; the row then differs from its baseline and is ungraded.
        if abs(covered - seconds) <= 1.0 and np.array_equal(
                end.astype(np.float32), qfx.astype(np.float32), equal_nan=True):
            evap, evap_from = float(np.sum(area * total)), "every step"
            if interior is not None:
                evap_interior = float(np.sum(area[interior] * total[interior]))
    out = {
        "frames": [path.name for path in frames],
        "nonfinite": nonfinite[:20],
        "species": species_seen,
        "dry_mass_kg": [first["dry"], last["dry"]],
        "dry_rel_change": (last["dry"] - first["dry"]) / first["dry"],
        "water_atm_kg": [first["water_atm"], last["water_atm"]],
        "precip_kg": last["precip"] - first["precip"],
        "evap_estimate_kg": evap,
        "evap_from": evap_from,
        "water_residual_rel": (
            (last["water_atm"] - first["water_atm"])
            + (last["precip"] - first["precip"]) - evap) / first["water_atm"],
        "q_min_end": last["q_min"],
    }
    if "dry_interior" in first:
        out["dry_rel_change_interior"] = (
            (last["dry_interior"] - first["dry_interior"])
            / first["dry_interior"])
        out["water_residual_rel_interior"] = (
            (last["water_atm_interior"] - first["water_atm_interior"])
            + (last["precip_interior"] - first["precip_interior"])
            - evap_interior) / first["water_atm_interior"]
    return out


def _dig(tree, *path):
    for key in path:
        if not isinstance(tree, dict) or key not in tree:
            return None
        tree = tree[key]
    return tree


def receipt_physics(receipt: Path) -> dict:
    """The receipt's resolved physics: seam, sealed assignment, call counts."""

    data = json.loads(receipt.read_text())
    resolution = _dig(data, "physics", "resolution") or {}
    sealed = _dig(data, "driver_receipt", "forecast", "host_preparation",
                  "constructor", "sealed_host_contract_audit", "physics")
    return {
        "seam": resolution.get("seam"),
        "backend_row": resolution.get("backend_row"),
        "selectors": resolution.get("selectors"),
        "engine_physics": resolution.get("engine_physics"),
        "sealed_physics": sealed,
        "call_counts": _dig(data, "physics", "cadence",
                            "engine_call_counts_at_last_step"),
        "status": data.get("status"),
        "integration_seconds": _dig(data, "driver_receipt",
                                    "execution_seconds"),
    }


# ---------------------------------------------------------------------------
# running
# ---------------------------------------------------------------------------
def run_row(row: dict, case: dict, work: Path, backend: str) -> dict:
    hours = float(case.get("hours", 1))
    rdir = work / backend / row["option"]
    if rdir.exists():
        subprocess.run(["rm", "-rf", str(rdir)], check=True)
    rdir.mkdir(parents=True)
    out, scratch, log = rdir / "out", rdir / "scratch", rdir / "log"
    fluxes = rdir / "qfx.npz"
    argv = [sys.executable, "-c",
            "import sys; from tools.hex_option_matrix import door; sys.exit(door(sys.argv[1], sys.argv[2:]))",
            str(fluxes), "hex", "forecast",
            *case["forecast_args"], "--hours", f"{hours:g}",
            "--history-every-minutes", f"{int(hours * 60)}",
            "--out", str(out), "--scratch", str(scratch), "--no-products",
            f"--physics-suite={case.get('suite', 'arwen_mpas_column')}",
            *physics_args(row, case.get("base_physics", {})),
            *case.get("row_args", {}).get(row["option"], [])]
    env = dict(os.environ, **case.get("env", {}))
    env["PYTHONPATH"] = str(REPO)
    started = time.monotonic()
    with log.open("w") as handle:
        proc = subprocess.run(argv, cwd=REPO, env=env, stdout=handle,
                              stderr=subprocess.STDOUT)
    wall = time.monotonic() - started
    text = log.read_text(errors="replace")
    result = {"option": row["option"], "backend": backend,
              "overrides": row["overrides"],
              "physics_args": physics_args(row, case.get("base_physics", {})),
              "row_args": list(case.get("row_args", {}).get(row["option"], [])),
              "returncode": proc.returncode, "wall_seconds": round(wall, 1)}
    result.update(classify_log(text, proc.returncode))
    receipt = out / "forecast-receipt.json"
    if receipt.is_file():
        try:
            result["receipt"] = receipt_physics(receipt)
        except (OSError, ValueError) as error:
            result["receipt_error"] = str(error)
    if result["outcome"] == "ran":
        frames = sorted(out.glob("*history.*.nc"))
        try:
            result["budgets"] = history_budgets(
                frames, Path(case["static"]), hours, fluxes)
            if result["budgets"]["nonfinite"]:
                result["outcome"] = "non-finite"
        except Exception as error:  # noqa: BLE001 -- the row is the report
            result["outcome"] = "error"
            result["reason"] = f"budget read: {type(error).__name__}: {error}"
    if not case.get("keep_history"):
        _prune(out, scratch)
    return result


#: What a row keeps of its run: the door's receipt and traceback (the log
#: sits beside ``out``).  History frames, step receipts and the scratch tree
#: are tens of MB a row, and a host sweeping a hundred rows has no room.
_KEEP = ("forecast-receipt.json", "forecast-traceback.log")


def _prune(out: Path, scratch: Path) -> None:
    subprocess.run(["rm", "-rf", str(scratch)], check=False)
    if not out.is_dir():
        return
    for path in out.iterdir():
        if path.name in _KEEP:
            continue
        if path.is_dir():
            subprocess.run(["rm", "-rf", str(path)], check=False)
        else:
            path.unlink()


def grade(results: dict) -> dict:
    """Grade every ``ran`` row's budgets against the baseline row."""

    rows = results["rows"]
    base = rows.get(BASELINE)
    if not base or base.get("outcome") not in ("ran", "budget", "ungraded") or not base.get("budgets"):
        # No baseline budgets to screen against: a row that ran is not published as supported unscreened.
        why = (f"baseline {BASELINE} did not run" if not base else
               f"baseline {BASELINE} {base.get('outcome')}: {base.get('reason')}")
        for name, row in rows.items():
            if name != BASELINE and row.get("outcome") in ("ran", "budget", "ungraded") and row.get("budgets"):
                row.pop("graded", None)
                row["outcome"], row["reason"] = "ungraded", why
        return results
    b = base["budgets"]
    # Interior cells when the case has a boundary zone: the zone's state is
    # relaxed toward the boundary stream, so a scheme's water there is not
    # its own budget (Grell-3D rains in the zone and the stream refills it).
    dry_key, water_key = (
        ("dry_rel_change_interior", "water_residual_rel_interior")
        if "dry_rel_change_interior" in b else
        ("dry_rel_change", "water_residual_rel"))
    for row in rows.values():
        budgets = row.get("budgets")
        if not budgets or row.get("outcome") not in ("ran", "budget", "ungraded"):
            continue
        if row.get("outcome") == "ungraded":
            row.pop("reason", None)
        ours, theirs = (x.get("evap_from", "first and last frame") for x in (budgets, b))
        dry = budgets[dry_key] - b[dry_key]
        if ours != theirs:
            # Water cannot be compared; dry mass does not depend on evaporation.
            row.pop("graded", None)
            why = f"its evaporation is from {ours}, the baseline's from {theirs}: run both again"
            row["outcome"], row["reason"] = ("ungraded", why) if abs(dry) <= DRY_TOL else (
                "budget", f"dry mass {dry:+.3e} vs baseline; water not graded: {why}")
            continue
        water = budgets[water_key] - b[water_key]
        row["graded"] = {"dry_vs_baseline": dry, "water_vs_baseline": water,
                         "cells": "interior" if dry_key.endswith("interior")
                         else "all",
                         "dry_tol": DRY_TOL, "water_tol": WATER_TOL}
        bad = []
        if abs(dry) > DRY_TOL:
            bad.append(f"dry mass {dry:+.3e} vs baseline")
        if abs(water) > WATER_TOL:
            bad.append(f"water residual {water:+.3e} vs baseline")
        row["outcome"] = "budget" if bad else "ran"
        if bad:
            row["reason"] = "; ".join(bad)
    return results


def _save(path: Path, results: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(grade(results), indent=1, sort_keys=True,
                              default=str))
    tmp.replace(path)


def case_identity(case: dict) -> str:
    """What a results file's rows were run on: the case's arguments, duration, environment, physics and
    per-row flags, and the size and modification time of every file they name (a re-staged init at the same
    path is a different case).  A resumed ``--out`` must carry the same identity."""

    import hashlib

    named = {}
    static = case.get("static")
    if isinstance(static, str) and static and Path(static).is_file():
        stat = Path(static).stat()      # history_budgets reads it from the caller's directory
        named[f"static:{Path(static).resolve()}"] = [stat.st_size, stat.st_mtime_ns]
    for value in [*case.get("forecast_args", []),
                  *(arg for args in case.get("row_args", {}).values() for arg in args)]:
        if isinstance(value, str) and value.startswith("-") and "=" in value:
            value = value.split("=", 1)[1]      # --init=PATH names the same file as --init PATH
        if isinstance(value, str) and value and not value.startswith("-"):
            path = Path(value) if Path(value).is_absolute() else REPO / value
            if path.is_file():
                stat = path.stat()
                named[value] = [stat.st_size, stat.st_mtime_ns]
    keys = ("forecast_args", "static", "suite", "base_physics", "env", "hours", "row_args")
    text = json.dumps({"case": {key: case.get(key) for key in keys}, "files": named}, sort_keys=True,
                      default=str)
    return hashlib.sha256(text.encode()).hexdigest()


def run_key(row: dict, case: dict) -> list:
    """The effective forecast configuration of a row: equal keys are one run."""

    return [physics_args(row, case.get("base_physics", {})),
            list(case.get("row_args", {}).get(row["option"], []))]


def mesh_summary(grid: Path) -> dict:
    """The case mesh's spacing range and steepest per-cell spacing change, so a results file says whether
    its rows ran on a quasi-uniform or a variable-resolution mesh (tools/hex_varres.py)."""

    import netCDF4

    try:
        from tools import hex_varres
    except ImportError:  # run as a path from a checkout
        sys.path.insert(0, str(REPO / "tools"))
        import hex_varres

    with netCDF4.Dataset(str(grid)) as data:
        area = np.asarray(data["areaCell"][:], dtype=float)
        if area.max() < 1.0:
            area = area * hex_varres.EARTH_RADIUS_M ** 2
        index, valid = hex_varres.neighbour_table(data["cellsOnCell"][:] - 1, data["nEdgesOnCell"][:], area.size)
    h = np.sqrt(area / (np.sqrt(3.0) / 2.0)) / 1000.0
    gradient = hex_varres.spacing_gradient(h, index, valid)
    return {"cells": int(area.size), "spacing_km": [round(float(h.min()), 3), round(float(h.max()), 3)],
            "spacing_ratio": round(float(h.max() / h.min()), 2),
            "steepest_gradient_percent_per_cell": round(float(gradient.max() * 100.0), 2)}


def _case_grid(case: dict) -> Path | None:
    args = case.get("forecast_args") or []
    if "--grid" not in args:
        return None
    grid = Path(args[args.index("--grid") + 1])
    return grid if grid.is_absolute() else REPO / grid  # run_row runs the forecast with cwd=REPO


def command_run(args) -> int:
    case = json.loads(Path(args.case).read_text())
    work = Path(args.out).absolute()
    work.mkdir(parents=True, exist_ok=True)
    path = work / f"results-{args.backend}.json"
    identity = case_identity(case)
    if path.is_file():
        results = json.loads(path.read_text())
        if results.get("case_identity") != identity:
            raise SystemExit(
                f"{path} holds rows run on another case (its arguments, duration, environment, physics, "
                "row flags or input files differ, or it predates the case identity): resuming would skip "
                "them and grade new rows against its baseline.  Use a fresh --out")
    else:
        results = {"schema": SCHEMA, "backend": args.backend, "case": case.get("label", ""),
                   "hours": case.get("hours", 1), "case_identity": identity, "rows": {}}
    grid = _case_grid(case)
    if grid is not None and grid.is_file() and "mesh" not in results:
        results["mesh"] = mesh_summary(grid)
    rows = plan(args.components)
    # The baseline first: every other row is graded against it.
    rows.sort(key=lambda row: row["option"] != BASELINE)
    if args.only:
        rows = [row for row in rows
                if row["option"] in args.only or row["option"] == BASELINE]
    for row in rows:
        done = results["rows"].get(row["option"])
        if done and not args.rerun and done.get("outcome") != "error":
            continue
        # A row whose assignment equals one already run (the frozen
        # default's own options: noah-mp, ysu, revised-mm5 ...) IS that run.
        # Equal overrides are not enough: the base physics, the hex partners and the row's own flags
        # make the run.
        key = run_key(row, case)
        twin = next((other for other in results["rows"].values()
                     if [other.get("physics_args"), other.get("row_args")] == key
                     and "same_run_as" not in other
                     and other["option"] != row["option"]), None)
        if twin is not None:
            result = dict(twin, option=row["option"],
                          same_run_as=twin["option"])
        else:
            result = run_row(row, case, work, args.backend)
        results["rows"][row["option"]] = result
        _save(path, results)
        print(json.dumps({key: result.get(key) for key in
                          ("option", "outcome", "wall_seconds", "needs",
                           "reason")}, default=str)[:600], flush=True)
    _save(path, results)
    return 0


# ---------------------------------------------------------------------------
# the published evidence and its table
# ---------------------------------------------------------------------------
_PATH = re.compile(r"(?:/[\w.@+-]+){2,}")
#: Mesh rows and cull names carry the case's centre (q5.40.5069.n33.80w112.25, point-n33.80w112.25-...).
_SITE = re.compile(r"\b[\w.-]*[ns]\d+\.\d+[ew]\d+\.\d+[\w.-]*")


def _scrub(text: str | None) -> str | None:
    """A reason without the run's paths (they name scratch directories)."""

    if text is None:
        return None
    return _SITE.sub("<mesh>", _PATH.sub("<path>", text))


def _published_row(row: dict) -> dict:
    receipt = row.get("receipt") or {}
    budgets = row.get("budgets") or {}
    out = {"outcome": row.get("outcome"),
           "wall_seconds": row.get("wall_seconds")}
    for key in ("needs", "same_run_as"):
        if row.get(key):
            out[key] = row[key]
    if row.get("outcome") != "ran" and row.get("reason"):
        out["reason"] = _scrub(row["reason"])[:600]
    if receipt.get("seam"):
        out["seam"] = receipt["seam"]
        out["sealed_physics"] = receipt.get("sealed_physics")
        out["call_counts"] = receipt.get("call_counts")
    if budgets:
        out["budgets"] = {
            key: budgets[key] for key in (
                "dry_rel_change", "water_residual_rel", "precip_kg",
                "dry_rel_change_interior", "water_residual_rel_interior",
                "water_atm_kg", "evap_estimate_kg", "evap_from",
                "species", "q_min_end") if key in budgets}
    if row.get("graded"):
        out["graded"] = row["graded"]
    return out


def publish(loaded: list[dict]) -> dict:
    """Merge per-backend results into the committed evidence file.

    The inputs must be one comparison: one file per backend, the same case label and duration, and each row
    run with the same assignment (overrides, physics arguments and row flags) on every backend."""

    backends = [data.get("backend") for data in loaded]
    duplicated = sorted({b for b in backends if backends.count(b) > 1})
    if duplicated:
        raise ValueError(f"more than one results file for backend {', '.join(map(str, duplicated))}")
    for key in ("case", "hours"):
        values = {json.dumps(data.get(key)) for data in loaded}
        if len(values) > 1:
            raise ValueError(f"the results files are of different {key}s: {', '.join(sorted(values))}")
    names = sorted({name for data in loaded for name in data["rows"]})
    for name in names:
        held = [(data["backend"], data["rows"][name]) for data in loaded if name in data["rows"]]
        lacking = [backend for backend, row in held if "row_args" not in row]
        if lacking:
            raise ValueError(f"row {name} has no recorded row_args on {', '.join(lacking)} (a results file "
                             "written before rows recorded their flags): rerun it with a fresh --out")
        for field in ("overrides", "physics_args", "row_args"):
            values = {json.dumps(row.get(field), sort_keys=True) for _, row in held if field in row}
            if len(values) > 1:
                raise ValueError(f"row {name} ran with different {field} on "
                                 f"{', '.join(backend for backend, _ in held)}")
    rows = {}
    for name in names:
        first = next(data["rows"][name] for data in loaded
                     if name in data["rows"])
        rows[name] = {"overrides": first["overrides"], "backends": {
            data["backend"]: _published_row(data["rows"][name])
            for data in loaded if name in data["rows"]}}
    return {"schema": SCHEMA,
            "case": next((data.get("case") for data in loaded), ""),
            "hours": next((data.get("hours") for data in loaded), None),
            **({"mesh": mesh} if (mesh := next((data["mesh"] for data in loaded if data.get("mesh")), None))
               else {}),
            "baseline": BASELINE,
            "tolerances": {"dry": DRY_TOL, "water": WATER_TOL},
            "backends": [data["backend"] for data in loaded],
            "rows": rows}


def verdict(row: dict) -> str:
    """One option's matrix status across the backends that ran it."""

    outcomes = {b["outcome"] for b in row["backends"].values()}
    if outcomes == {"ran"}:
        return "supported"
    if outcomes == {"refused"}:
        first = next(iter(row["backends"].values()))
        if first.get("needs"):
            return "refused (needs " + ", ".join(first["needs"]) + ")"
        return "refused"
    bad = outcomes - {"ran", "refused"}
    return " / ".join(sorted(bad or outcomes))


def regression(name: str, evidence: dict, backend: str, row: dict) -> str | None:
    """Why ``row`` (this run's result on ``backend``) departs from the evidence recorded for that backend,
    or None.  The comparison is per backend: the cross-backend verdict of a row that ran on one backend and
    errored on the other would accept any result here."""

    recorded = (evidence.get("rows", {}).get(name) or {}).get("backends", {}).get(backend)
    outcome = row["outcome"]
    if outcome in ("non-finite", "budget", "error", "ungraded"):
        return f"{name}: {outcome}: {row.get('reason')}"
    if recorded is None:
        return f"{name}: no recorded {backend} outcome to hold it to (publish the {backend} results first)"
    if outcome != recorded.get("outcome"):
        return f"{name}: recorded {recorded.get('outcome')} on {backend}, now {outcome}: {row.get('reason')}"
    if outcome == "refused" and list(recorded.get("needs") or []) != list(row.get("needs") or []):
        return f"{name}: recorded needs {recorded.get('needs')} on {backend}, now needs {row.get('needs')}"
    return None


def _cell(row: dict | None) -> str:
    if row is None:
        return "not run"
    outcome = row.get("outcome")
    if outcome == "ran":
        return f"ran ({row.get('wall_seconds') or 0:.0f} s)"
    if outcome == "refused" and row.get("needs"):
        return "refused (needs " + ", ".join(row["needs"]) + ")"
    return outcome


def _notes(row: dict) -> str:
    bits = []
    for backend in row["backends"].values():
        if backend.get("graded"):
            graded = backend["graded"]
            bits.append(f"dM {graded['dry_vs_baseline']:+.1e} "
                        f"dW {graded['water_vs_baseline']:+.1e}")
            break
    for backend in row["backends"].values():
        if backend.get("same_run_as"):
            bits.append(f"same run as {backend['same_run_as']}")
            break
    for backend in row["backends"].values():
        if backend.get("reason") and not backend.get("needs"):
            bits.append(backend["reason"].replace("|", "/")
                        .replace("\n", " ")[:200])
            break
    return "; ".join(bits)


def table(evidence: dict) -> str:
    backends = evidence["backends"]
    lines = ["| option | --physics | status | " + " | ".join(backends)
             + " | notes |", "|---|---|---|" + "---|" * len(backends)
             + "---|"]
    counts = {}
    for name, row in evidence["rows"].items():
        over = " ".join(f"{k}={v}" for k, v in row["overrides"].items())
        status = verdict(row)
        key = status.split(" (")[0]
        counts[key] = counts.get(key, 0) + 1
        cells = [_cell(row["backends"].get(b)) for b in backends]
        lines.append(f"| {name} | {over or '(default)'} | {status} | "
                     + " | ".join(cells) + f" | {_notes(row)} |")
    lines.append("")
    lines.append("Counts: " + ", ".join(
        f"{key} {value}" for key, value in sorted(counts.items())))
    return "\n".join(lines)


def command_publish(args) -> int:
    loaded = [json.loads(Path(path).read_text()) for path in args.results]
    evidence = publish(loaded)
    Path(args.output).write_text(json.dumps(evidence, indent=1,
                                            sort_keys=True) + "\n")
    return 0


def command_table(args) -> int:
    print(table(json.loads(Path(args.evidence).read_text())))
    return 0


def command_plan(args) -> int:
    for row in plan(args.components):
        print(f"{row['option']}\t" + " ".join(
            f"{k}={v}" for k, v in row["overrides"].items()))
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--components", nargs="*")
    p.set_defaults(func=command_plan)
    p = sub.add_parser("run")
    p.add_argument("--case", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--backend", required=True,
                   help="the label the results file carries (cuda, metal)")
    p.add_argument("--components", nargs="*")
    p.add_argument("--only", nargs="*")
    p.add_argument("--rerun", action="store_true")
    p.set_defaults(func=command_run)
    p = sub.add_parser("publish")
    p.add_argument("results", nargs="+")
    p.add_argument("-o", "--output", required=True)
    p.set_defaults(func=command_publish)
    p = sub.add_parser("table")
    p.add_argument("evidence")
    p.set_defaults(func=command_table)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
