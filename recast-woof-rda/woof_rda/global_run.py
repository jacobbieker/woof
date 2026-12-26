"""``woof rda run --engine 4dvar --area global``: one global 4D-Var analysis on one device (fork; "RDA anywhere", A5).

The front door of the single-device global driver
(:mod:`woof_rda.engines.global_4dvar.native_15km_8gpu_4dvar` with ``--gpus <one id>``, #1204).  It adds no numerics:
it finds the inputs, checks they belong to the cycle, sizes the device, runs the driver as a subprocess and writes
``global_cycle_receipt.json``.

Inputs:

* the global mesh and its start: ``--hex-work-dir`` (a ``woof hex global ... --stage init`` work directory; its
  ``global-plan.json`` names the grid and the init) or ``--grid-nc`` with ``--init-nc``.  The init must be valid at
  ``--start`` (its ``xtime``): the window starts there;
* observations: ``--obs-dir`` holding the five ``global_*.npz`` files of
  :mod:`woof_rda.engines.global_4dvar.obs_ingest`, or ``--raw-dir`` holding GDAS ``*prepbufr*`` and ``*gpsro*``
  BUFR files, ingested into ``OUT_DIR/obs`` over ``T0 - 3 h .. T0 + 3 h`` (the GDAS cycle's span).  A window with
  no observation is refused by name.

Before the launch the device memory the window needs is estimated (:func:`estimate_device_gib`: the GFS v17 window
estimator's growth with cells, edges, levels and steps, scaled to the run measured on this backend) and the run is
refused (rc 5) with the mesh's size, the GiB needed and the GiB available when it does not fit.

The driver writes ``OUT_DIR/analysis.nc`` and ``receipt_native_15km_4dvar.json``; the front door adds the cycle
receipt (area, mesh, observation counts, J reduction, device, wall and peak memory).  There is no forecast leg.
"""
from __future__ import annotations

import datetime as dt
import json
import math
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .errors import InsufficientVramError, MissingDataError, RefusedInputError

DRIVER_MODULE = "woof_rda.engines.global_4dvar.native_15km_8gpu_4dvar"
RECEIPT_NAME = "global_cycle_receipt.json"
RECEIPT_SCHEMA = "woof-rda.global-cycle/1"
ANALYSIS_NAME = "analysis.nc"
DRIVER_RECEIPT_NAME = "receipt_native_15km_4dvar.json"
LOG_NAME = "global_4dvar.log"

#: The five observation files the driver reads (obs_ingest writes them).
OBS_FAMILIES = ("global_raob", "global_aircraft", "global_sfc", "global_satwnd", "global_gpsro")

#: ``--raw-dir`` is ingested over T0 - 3 h .. T0 + 3 h (one GDAS cycle's observations).
INGEST_HALF_SPAN_H = 3.0

#: The window and minimisation the 120 km gate of #1204 ran (30 min, 6 L-BFGS iterations).
DEFAULT_WINDOW_MINUTES = 30.0
DEFAULT_MAX_ITERS = 6

#: The driver places observations within 7.5 min of its window (``--true-obs-time``).
OBS_SLOT_MARGIN_MIN = 7.5

#: Peak device memory measured with the single-device driver: the 120 km mesh (x1.40962), 55 levels, a 30 min window
#: at dt 300 s (6 steps), GDAS 2026-12-12 00Z prepbufr + GPS-RO, 6 iterations (#1204).  CUDA is the card's
#: memory.used as nvidia-smi sampled it; Metal is MLX's peak in the process.
MEASURED = {
    "cuda": {"cells": 40962, "edges": 122880, "levels": 55, "n_steps": 6, "peak_gib": 17.5, "device": "RTX A6000"},
    "mlx": {"cells": 40962, "edges": 122880, "levels": 55, "n_steps": 6, "peak_gib": 13.0, "device": "M3 Max"},
}

#: Device memory kept free beyond the estimate (GiB): kernels' scratch, the allocator's slack.
FIT_MARGIN_GIB = 2.0


def _parse_t0(text: str) -> dt.datetime:
    try:
        t = dt.datetime.fromisoformat(str(text).replace("Z", "+00:00"))
    except ValueError as exc:
        raise RefusedInputError(f"INVALID UTC TIME '{text}': {exc}") from exc
    return (t if t.tzinfo else t.replace(tzinfo=dt.timezone.utc)).astimezone(dt.timezone.utc)


# --------------------------------------------------------------------------------------------------------- inputs
def resolve_mesh_inputs(hex_work_dir: Optional[Path], grid_nc: Optional[Path],
                        init_nc: Optional[Path]) -> Tuple[Path, Path, Dict[str, Any]]:
    """(grid, init, plan facts) from a ``woof hex global`` work directory or explicit paths (module docstring)."""
    plan: Dict[str, Any] = {}
    if hex_work_dir is not None:
        if grid_nc is not None or init_nc is not None:
            raise RefusedInputError("--hex-work-dir names the grid and the init: pass it or --grid-nc with --init-nc")
        plan_path = Path(hex_work_dir) / "global-plan.json"
        if not plan_path.is_file():
            raise MissingDataError(f"NO GLOBAL PLAN: {plan_path} not found; make the work directory with "
                                   "`woof hex global --row <row> --cycle <T0> --work-dir <dir> --stage init`")
        try:
            doc = json.loads(plan_path.read_text(encoding="utf-8"))
            grid_nc, init_nc = Path(doc["paths"]["grid"]), Path(doc["paths"]["init"])
        except (ValueError, KeyError, TypeError) as exc:
            raise RefusedInputError(f"UNREADABLE GLOBAL PLAN {plan_path}: {exc}") from exc
        mesh = doc.get("mesh") or {}
        plan = {"plan": str(plan_path), "row": (doc.get("row") or {}).get("id"), "mesh_id": mesh.get("id"),
                "nominal_dx_m": mesh.get("nominal_dx_m"), "source": doc.get("source"), "cycle": doc.get("cycle")}
    elif grid_nc is None or init_nc is None:
        raise MissingDataError("MISSING GLOBAL MESH: pass --hex-work-dir (a `woof hex global ... --stage init` work "
                               "directory) or both --grid-nc and --init-nc")
    for what, p in (("grid", grid_nc), ("init", init_nc)):
        if not Path(p).is_file():
            hint = (" (run the work directory's init stage: `woof hex global ... --stage init`)"
                    if what == "init" and hex_work_dir is not None else "")
            raise MissingDataError(f"MISSING GLOBAL {what.upper()}: {p} not found{hint}")
    return Path(grid_nc).resolve(), Path(init_nc).resolve(), plan


def read_xtime(init_nc: Path) -> Optional[dt.datetime]:
    """The init's first ``xtime`` (UTC), or None when it has none."""
    import netCDF4 as nc

    with nc.Dataset(str(init_nc), "r") as ds:
        if "xtime" not in ds.variables:
            return None
        raw = ds["xtime"][0]
        s = raw.tobytes().decode("ascii", errors="ignore") if hasattr(raw, "tobytes") else "".join(map(str, raw))
    try:
        return dt.datetime.strptime(s.split("\x00")[0].strip(), "%Y-%m-%d_%H:%M:%S").replace(tzinfo=dt.timezone.utc)
    except ValueError:
        return None


def mesh_facts(grid_nc: Path, init_nc: Path, plan: Mapping[str, Any]) -> Dict[str, Any]:
    """Cells, edges, levels and spacing of the global mesh (and whether it is global at all)."""
    import netCDF4 as nc
    import numpy as np

    with nc.Dataset(str(grid_nc), "r") as g:
        cells = len(g.dimensions["nCells"])
        edges = len(g.dimensions["nEdges"])
        dc = np.asarray(g.variables["dcEdge"][:], dtype=np.float64) if "dcEdge" in g.variables else None
        sphere = float(getattr(g, "sphere_radius", 0.0) or 0.0)
        on_sphere = str(getattr(g, "on_a_sphere", "YES")).strip().upper() == "YES"
        # a limited-area mesh on the sphere has boundary edges: one of their two cells is 0
        open_edges = (int((np.asarray(g.variables["cellsOnEdge"][:]) <= 0).any(axis=1).sum())
                      if "cellsOnEdge" in g.variables else 0)
    with nc.Dataset(str(init_nc), "r") as d:
        if "nVertLevels" not in d.dimensions:
            raise RefusedInputError(f"NOT AN MPAS INIT: {init_nc} has no nVertLevels dimension")
        levels = len(d.dimensions["nVertLevels"])
        init_cells = len(d.dimensions["nCells"]) if "nCells" in d.dimensions else cells
    if init_cells != cells:
        raise RefusedInputError(f"INIT AND GRID DIFFER: {init_nc} has {init_cells:,} cells, {grid_nc} {cells:,}")
    if not on_sphere or open_edges:
        why = "is not on a sphere" if not on_sphere else f"has {open_edges:,} boundary edges (a limited-area mesh)"
        raise RefusedInputError(f"NOT A GLOBAL MESH: {grid_nc} {why}; a regional mesh runs on the regional 4dvar "
                                "engine (--area box|circle|cap)")
    if plan.get("nominal_dx_m"):
        dx_km = float(plan["nominal_dx_m"]) / 1000.0
    elif dc is not None and dc.size:
        scale = sphere if sphere > 10.0 else 6371229.0       # unit-sphere grids store dcEdge in radians of arc
        dx_km = float(np.mean(dc)) * (1.0 if float(np.mean(dc)) > 10.0 else scale) / 1000.0
    else:
        dx_km = math.sqrt(4.0 * math.pi * 6371.0 ** 2 / cells)
    name = plan.get("mesh_id") or Path(grid_nc).name.split(".grid")[0]
    return {"name": str(name), "cells": int(cells), "edges": int(edges), "levels": int(levels),
            "dx_km": round(dx_km, 2), "grid_nc": str(grid_nc), "init_nc": str(init_nc)}


def default_dt_s(dx_km: float) -> float:
    """MPAS's 6 s per km of spacing, at most 300 s (the 120 km gate's step) and a multiple of 30 s."""
    return float(max(30.0, min(300.0, 30.0 * round(6.0 * float(dx_km) / 30.0))))


# ------------------------------------------------------------------------------------------------------- memory
def estimate_device_gib(cells: int, edges: int, levels: int, n_steps: int, backend: str) -> Dict[str, Any]:
    """Peak device memory (GiB) of one single-device window: the GFS v17 window estimator
    (:func:`~woof_rda.engines.global_4dvar.gfs17_window_adapter.estimate_gfs17_window_memory`) scaled so it gives
    the measured peak (:data:`MEASURED`) on the measured mesh.  The estimator's own figure describes a heavier
    tape than this driver keeps (about 2.4-3.2 times the measured peak there), so only its growth is used."""
    from .engines.global_4dvar.gfs17_window_adapter import estimate_gfs17_window_memory

    ref = MEASURED["mlx" if backend == "mlx" else "cuda"]

    def raw(c: int, e: int, l: int, s: int) -> float:
        return float(estimate_gfs17_window_memory(c, e, l, s, n_gpus=1)["peak_vram_per_gpu_gib"])

    scale = float(ref["peak_gib"]) / raw(ref["cells"], ref["edges"], ref["levels"], ref["n_steps"])
    need = raw(int(cells), int(edges), int(levels), int(n_steps)) * scale
    return {"need_gib": round(need, 2), "basis": (f"gfs17 window estimator x {scale:.3f}, anchored on "
                                                    f"{ref['cells']:,} cells / {ref['n_steps']} steps measured "
                                                    f"{ref['peak_gib']} GiB on {ref['device']}")}


def device_available(gpu: int, backend: str) -> Tuple[str, float]:
    """(device name, free GiB) of the one device the run takes."""
    from .doctor import query_nvidia_gpus

    gpus = query_nvidia_gpus()
    match = next((g for g in gpus if int(g["index"]) == int(gpu)), None)
    if match is None:
        where = "the Metal GPU (index 0)" if backend == "mlx" else "nvidia-smi"
        raise InsufficientVramError(f"GPU {gpu} NOT FOUND: not reported by {where}")
    return str(match["name"]), float(match["free_gib"])


def check_fits(mesh: Mapping[str, Any], n_steps: int, need: Mapping[str, Any], free_gib: float,
               cap_gib: Optional[float], device: str, backend: str) -> float:
    """Refuse by name (rc 5) when the window does not fit the device; returns the GiB available to it."""
    avail = float(free_gib) if cap_gib is None else min(float(free_gib), float(cap_gib))
    if float(need["need_gib"]) + FIT_MARGIN_GIB > avail:
        kind = "Metal" if backend == "mlx" else "CUDA"
        capped = f" (--max-vram-gib {float(cap_gib):g})" if cap_gib is not None and float(cap_gib) < free_gib else ""
        raise InsufficientVramError(
            f"GLOBAL MESH DOES NOT FIT the {kind} device {device}: {mesh['name']} ({int(mesh['cells']):,} cells, "
            f"{int(mesh['levels'])} levels, {n_steps} steps) needs about {float(need['need_gib']):.1f} GiB "
            f"+ {FIT_MARGIN_GIB:g} GiB margin, {avail:.1f} GiB available{capped}; take a coarser mesh "
            "(`woof hex global --row global-120km`), a shorter --window-minutes, or the multi-card driver on CUDA")
    return avail


DEFAULT_CAP_GIB = 60.0   # the driver's own default (upstream 1.2.7): below the tape arena's 64 GiB threshold


def resolve_default_cap(avail_gib: float) -> float:
    """The budget passed to the driver without --max-vram-gib: the driver's 60 GiB, or the floor of what the
    device has when that is smaller (a card with 64 GiB or more free no longer gets an arena-sized budget)."""
    return float(min(DEFAULT_CAP_GIB, math.floor(avail_gib)))


# ------------------------------------------------------------------------------------------------- observations
def ingest_raw(raw_dir: Path, out_dir: Path, t0: dt.datetime) -> Dict[str, Any]:
    """GDAS prepbufr / GPS-RO BUFR under ``raw_dir`` into the driver's npz files (obs_ingest)."""
    raw_dir = Path(raw_dir)
    if not raw_dir.is_dir():
        raise MissingDataError(f"MISSING --raw-dir {raw_dir}")
    found = sorted(p.name for p in raw_dir.iterdir() if "prepbufr" in p.name or "gpsro" in p.name)
    if not found:
        raise MissingDataError(f"NO GDAS FILES under --raw-dir {raw_dir}: expected *prepbufr* and/or *gpsro* BUFR "
                               "(e.g. gdas.tHHz.prepbufr.nr and gdas.tHHz.gpsro.tm00.bufr_d.nr)")
    from .engines.global_4dvar.obs_ingest import ingest_global_obs

    half = dt.timedelta(hours=INGEST_HALF_SPAN_H)
    fmt = "%Y-%m-%dT%H:%M:%SZ"
    manifest = ingest_global_obs(raw_dir, Path(out_dir), (t0 - half).strftime(fmt), (t0 + half).strftime(fmt),
                                 mesh_archive_bytes=0)
    return {"raw_dir": str(raw_dir), "files": found, "span_utc": [(t0 - half).strftime(fmt), (t0 + half).strftime(fmt)],
            "families": {k: v.get("obs_train") for k, v in (manifest.get("families") or {}).items()}}


def window_obs_counts(obs_dir: Path, t0: dt.datetime, window_minutes: float) -> Dict[str, int]:
    """Training rows per family the driver's window takes (``--true-obs-time``: within 7.5 min of the window);
    refuses by name when a family file is missing or the window holds no observation."""
    import numpy as np

    obs_dir = Path(obs_dir)
    missing = [f"{n}.npz" for n in OBS_FAMILIES if not (obs_dir / f"{n}.npz").is_file()]
    if missing:
        raise MissingDataError(f"MISSING GLOBAL OBSERVATIONS under --obs-dir {obs_dir}: {', '.join(missing)}; build "
                               "them from GDAS prepbufr/GPS-RO with --raw-dir (woof_rda.engines.global_4dvar.obs_ingest)")
    t0_ep = t0.timestamp()
    lo, hi = -OBS_SLOT_MARGIN_MIN, float(window_minutes) + OBS_SLOT_MARGIN_MIN
    counts: Dict[str, int] = {}
    for name in OBS_FAMILIES:
        with np.load(obs_dir / f"{name}.npz", allow_pickle=True) as z:
            ep = np.asarray(z["epoch"], dtype=np.float64)
            keep = np.ones(ep.shape, dtype=bool)
            if "split_withheld" in z.files:
                keep &= ~np.asarray(z["split_withheld"], dtype=bool)
        rel = (ep - t0_ep) / 60.0
        counts[name] = int((keep & np.isfinite(rel) & (rel >= lo) & (rel <= hi)).sum())
    if not any(counts.values()):
        raise MissingDataError(
            f"NO OBSERVATIONS for the global cycle at {t0:%Y-%m-%dT%H:%MZ}: none of {', '.join(OBS_FAMILIES)} under "
            f"{obs_dir} has a training row within {lo:g}..{hi:g} min of T0; ingest the GDAS cycle holding T0")
    return counts


# ------------------------------------------------------------------------------------------------------- launch
def driver_argv(*, grid_nc: Path, init_nc: Path, obs_dir: Path, out_dir: Path, t0: dt.datetime, gpu: int,
                dt_s: float, window_minutes: float, max_iters: int, max_vram_gib: float) -> List[str]:
    return [sys.executable, "-m", DRIVER_MODULE,
            "--grid-nc", str(grid_nc), "--init-nc", str(init_nc), "--obs-dir", str(obs_dir),
            "--out-dir", str(out_dir), "--out-name", ANALYSIS_NAME,
            "--start-time-iso", t0.strftime("%Y-%m-%dT%H:%M:%SZ"), "--gpus", str(int(gpu)),
            "--dt-s", f"{float(dt_s):g}", "--window-minutes", f"{float(window_minutes):g}", "--true-obs-time",
            "--max-iters", str(int(max_iters)), "--no-fd-check", "--max-vram-gib", f"{float(max_vram_gib):g}"]


def _cuda_process_mib(pid: int) -> Optional[float]:
    """This process's memory on the card (nvidia-smi compute-apps), MiB, or None when not listed."""
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid,used_memory",
                                       "--format=csv,noheader,nounits"], text=True, timeout=5.0)
    except Exception:
        return None
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 2 and parts[0] == str(pid):
            try:
                return float(parts[1])
            except ValueError:
                return None
    return None


def launch(argv: Sequence[str], log_path: Path, backend: str) -> Dict[str, Any]:
    """Run the driver, echoing and logging its output; on CUDA sample its own card memory once a second.

    The driver runs from the output directory: ``python -m`` puts the working directory first on ``sys.path``, so
    run from another checkout it would import that checkout's ``woof`` rather than the one this process uses."""
    t0 = time.perf_counter()
    peak = {"mib": 0.0, "samples": 0}
    stop = threading.Event()
    with open(log_path, "w", encoding="utf-8", errors="replace") as log:
        proc = subprocess.Popen(list(argv), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                                encoding="utf-8", errors="replace", cwd=str(Path(log_path).parent))

        def sample() -> None:
            while not stop.wait(1.0):
                mib = _cuda_process_mib(proc.pid)
                if mib is not None:
                    peak["samples"] += 1
                    peak["mib"] = max(peak["mib"], mib)

        thr = threading.Thread(target=sample, daemon=True) if backend == "cuda" else None
        if thr is not None:
            thr.start()
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                log.write(line)
                try:
                    sys.stdout.write(line)
                except UnicodeEncodeError:
                    sys.stdout.write(line.encode("ascii", "replace").decode("ascii"))
            rc = proc.wait()
        except BaseException:
            proc.kill()
            proc.wait()
            raise
        finally:
            stop.set()
            if thr is not None:
                thr.join(timeout=5.0)
    out: Dict[str, Any] = {"rc": int(rc), "wall_s": round(time.perf_counter() - t0, 2)}
    if backend == "cuda":
        out["process_peak_gib"] = round(peak["mib"] / 1024.0, 3) if peak["samples"] else None
    return out


def _tail(path: Path, n: int = 12) -> str:
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    return " | ".join(line.strip() for line in lines[-n:] if line.strip())


# ---------------------------------------------------------------------------------------------------------- run
def _refuse_flags(args: Any) -> None:
    """Flags of the regional engines that mean nothing to the global driver are refused by name."""
    from .physics_mode import DEFAULT_PHYSICS_MODE

    named = (("--background", args.background), ("--config", args.config),
             ("--expected-config-sha256", args.expected_config_sha256), ("--mesh-receipt", args.mesh_receipt),
             ("--aux-obs-dir", args.aux_obs_dir), ("--ctrl-dir", args.ctrl_dir), ("--bg-beg", args.bg_beg),
             ("--bg-end", args.bg_end), ("--restart-from", args.restart_from),
             ("--spinup-hours", args.spinup_hours is not None), ("--checkpoint-hours", args.checkpoint_hours),
             ("--hourly-anchor-nc", args.hourly_anchor_nc), ("--warm-start", args.warm_start),
             ("--gpus", args.gpus), ("--skip-ctrl", args.skip_ctrl), ("--cold-window-min", args.cold_window_min),
             ("--public-label", args.public_label), ("--checkpoint-mode", args.checkpoint_mode),
             ("--no-control-maps", args.no_control_maps), ("--center", args.center), ("--bounds", args.bounds),
             ("--profile", args.profile != "3km"), ("--keep-warm-states", args.keep_warm_states != 2))
    for flag, val in named:
        if val:
            hint = {"--gpus": ": use --gpu N (the global front door runs one device)",
                    "--background": ": the global start is the init of --hex-work-dir / --init-nc "
                                    "(`woof hex global --source ...`)",
                    "--center": ": --area global is the whole sphere", "--bounds": ": --area global is the whole sphere",
                    }.get(flag, "")
            raise RefusedInputError(f"UNSUPPORTED FLAG FOR --area global: {flag}{hint}")
    if args.physics_mode != DEFAULT_PHYSICS_MODE:
        raise RefusedInputError(f"UNSUPPORTED --physics-mode {args.physics_mode} FOR --area global: the global "
                                "4D-Var runs the gfs_v17 inner physics and no forecast leg")


def run(args: Any, area: Any) -> int:
    """``woof rda run --engine 4dvar --area global`` (module docstring)."""
    from .device import backend as device_backend

    _refuse_flags(args)
    if not args.start:
        raise RefusedInputError("MISSING REQUIRED ARGUMENT: --start (UTC ISO analysis time T0)")
    if args.out_dir is None:
        raise RefusedInputError("MISSING REQUIRED ARGUMENT: --out-dir")
    if args.obs_dir is not None and args.raw_dir is not None:
        raise RefusedInputError("GLOBAL OBSERVATIONS: pass one of --obs-dir or --raw-dir, not both")
    if args.obs_dir is None and args.raw_dir is None:
        raise MissingDataError("GLOBAL OBSERVATIONS: pass exactly one of --obs-dir (the global_*.npz files of "
                               "obs_ingest) or --raw-dir (GDAS *prepbufr* / *gpsro* BUFR files to ingest)")
    t0 = _parse_t0(args.start)
    window = float(args.window_minutes if args.window_minutes is not None else DEFAULT_WINDOW_MINUTES)
    max_iters = int(args.max_iters if args.max_iters is not None else DEFAULT_MAX_ITERS)
    if not (0.0 < window <= 360.0) or max_iters < 1:
        raise RefusedInputError("INVALID WINDOW: expected 0 < --window-minutes <= 360 and --max-iters >= 1")
    gpu = int(args.gpu)
    be = device_backend()
    if be not in ("cuda", "mlx"):
        raise RefusedInputError(f"NO GPU BACKEND: the global 4D-Var runs on a CUDA card or the Metal GPU, and this "
                                f"process selects woof backend '{be}' (WOOF_BACKEND)")
    if be == "mlx" and gpu != 0:
        raise RefusedInputError(f"REFUSED ON METAL: --gpu {gpu}; a Mac has one GPU, index 0")

    grid_nc, init_nc, plan = resolve_mesh_inputs(args.hex_work_dir, args.grid_nc, args.init_nc)
    mesh = mesh_facts(grid_nc, init_nc, plan)
    xt = read_xtime(init_nc)
    if xt is not None and xt != t0:
        raise RefusedInputError(f"INIT NOT VALID AT T0: {init_nc} is valid at {xt:%Y-%m-%dT%H:%MZ}, --start is "
                                f"{t0:%Y-%m-%dT%H:%MZ}; the global window starts at its init (build one with "
                                "`woof hex global --cycle <T0> --stage init`)")
    dt_s = float(args.dt_s) if args.dt_s is not None else default_dt_s(mesh["dx_km"])
    if dt_s <= 0.0:
        raise RefusedInputError("INVALID --dt-s: expected > 0")
    n_steps = int(round(window * 60.0 / dt_s))
    if n_steps < 1:
        raise RefusedInputError(f"INVALID WINDOW: --window-minutes {window:g} is shorter than one {dt_s:g} s step")

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    ingest = None
    if args.raw_dir is not None:
        obs_dir = out_dir / "obs"
        ingest = ingest_raw(Path(args.raw_dir), obs_dir, t0)
    else:
        obs_dir = Path(args.obs_dir).resolve()
    counts = window_obs_counts(obs_dir, t0, n_steps * dt_s / 60.0)   # the driver's window: whole steps

    need = estimate_device_gib(mesh["cells"], mesh["edges"], mesh["levels"], n_steps, be)
    name, free = device_available(gpu, be)
    avail = check_fits(mesh, n_steps, need, free, args.max_vram_gib, name, be)
    cap = float(args.max_vram_gib) if args.max_vram_gib is not None else resolve_default_cap(avail)
    print(f"[global] {mesh['name']} ({mesh['cells']:,} cells, {mesh['levels']} levels) window {window:g} min "
          f"({n_steps} x {dt_s:g} s), {max_iters} iterations on {name} ({be}): needs about {need['need_gib']:.1f} GiB, "
          f"{avail:.1f} GiB available; {sum(counts.values()):,} observations in the window", flush=True)

    argv = driver_argv(grid_nc=grid_nc, init_nc=init_nc, obs_dir=obs_dir, out_dir=out_dir, t0=t0, gpu=gpu,
                       dt_s=dt_s, window_minutes=window, max_iters=max_iters, max_vram_gib=cap)
    t_all = time.perf_counter()
    result = launch(argv, out_dir / LOG_NAME, be)
    drv_path = out_dir / DRIVER_RECEIPT_NAME
    if result["rc"] != 0 or not drv_path.is_file():
        raise RuntimeError(f"global 4D-Var driver failed (rc={result['rc']}); see {out_dir / LOG_NAME}: "
                           f"{_tail(out_dir / LOG_NAME)}")
    drv = json.loads(drv_path.read_text(encoding="utf-8"))
    receipt = build_receipt(area=area, t0=t0, mesh=mesh, plan=plan, window=window, dt_s=dt_s, n_steps=n_steps,
                            max_iters=max_iters, obs_dir=obs_dir, ingest=ingest, counts=counts, drv=drv,
                            backend=be, gpu=gpu, device=name, free_gib=free, cap_gib=cap, need=need,
                            launch_result=result, wall_s=round(time.perf_counter() - t_all, 2), out_dir=out_dir)
    (out_dir / RECEIPT_NAME).write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    c = receipt["cost"]
    print(f"[global] done: J {c['J_init']:,.1f} -> {c['J_final']:,.1f} (-{c['J_reduction_pct']:.1f}%), "
          f"{receipt['observations']['assimilated_scalars']:,} scalars, wall {result['wall_s']:.0f} s, "
          f"peak {receipt['memory']['peak_gib']} GiB; {out_dir / RECEIPT_NAME}", flush=True)
    return 0


def build_receipt(*, area: Any, t0: dt.datetime, mesh: Mapping[str, Any], plan: Mapping[str, Any], window: float,
                  dt_s: float, n_steps: int, max_iters: int, obs_dir: Path, ingest: Optional[Mapping[str, Any]],
                  counts: Mapping[str, int], drv: Mapping[str, Any], backend: str, gpu: int, device: str,
                  free_gib: float, cap_gib: float, need: Mapping[str, Any], launch_result: Mapping[str, Any],
                  wall_s: float, out_dir: Path) -> Dict[str, Any]:
    from . import __version__

    conv = drv.get("da_convergence") or {}
    part = drv.get("obs_partition") or {}
    vram = drv.get("vram_monitor") or {}
    if backend == "mlx":
        peak = vram.get("metal_peak_gib")
    else:
        peak = launch_result.get("process_peak_gib")
        if peak is None:
            peak = drv.get("peak_vram_gib_max")
    return {
        "schema": RECEIPT_SCHEMA,
        "engine": "global_4dvar",
        "woof_rda_version": __version__,
        "driver": f"{DRIVER_MODULE} --gpus {int(gpu)}",
        "area": area.as_receipt(),
        "start_utc": t0.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "mesh": {**dict(mesh), **({"hex_plan": dict(plan)} if plan else {})},
        "window": {"minutes": float(window), "dt_s": float(dt_s), "n_steps": int(n_steps), "max_iters": int(max_iters),
                   "iterations": conv.get("iters_completed")},
        "observations": {
            "dir": str(obs_dir),
            "ingested": dict(ingest) if ingest else None,
            "train_rows_in_window": dict(counts),
            "assimilated_scalars": int(part.get("total_assimilated_scalars")
                                       or sum(int((v or {}).get("assimilated_scalars", 0))
                                              for v in (part.get("by_family") or {}).values())),
            "assimilated_scalars_by_family": {k: int((v or {}).get("assimilated_scalars", 0))
                                              for k, v in (part.get("by_family") or {}).items()},
        },
        "cost": {"J_init": conv.get("J_init"), "J_final": conv.get("J_final"),
                 "J_reduction_pct": conv.get("cost_drop_pct"), "Jo_init": conv.get("Jo_init"),
                 "Jo_final": conv.get("Jo_final"), "Jo_reduction_pct": conv.get("jo_drop_pct")},
        "device": {"backend": backend, "gpu": int(gpu), "name": device, "free_gib_at_launch": round(float(free_gib), 2),
                   "max_vram_gib": float(cap_gib)},
        "memory": {"estimate_gib": need.get("need_gib"), "estimate_basis": need.get("basis"), "peak_gib": peak,
                   "peak_source": ("MLX peak in the driver process" if backend == "mlx"
                                   else "nvidia-smi compute-apps of the driver process, sampled each second"
                                   if launch_result.get("process_peak_gib") is not None
                                   else "nvidia-smi memory.used of the card"),
                   "card_peak_gib": None if backend == "mlx" else drv.get("peak_vram_gib_max"),
                   "process_peak_rss_gib": vram.get("process_peak_rss_gib")},
        "wall_s": float(wall_s),
        "driver_wall_s": drv.get("total_wall_s"),
        "analysis_nc": str(out_dir / ANALYSIS_NAME),
        "driver_receipt": str(out_dir / DRIVER_RECEIPT_NAME),
        "forecast": None,
    }


def coverage_row() -> Dict[str, Any]:
    """What ``woof rda coverage --area global`` says about the 4dvar engine (no data read)."""
    rows = []
    for label, cells, edges, dx_km in (("120 km x1.40962", 40962, 122880, 120.0),
                                       ("60 km x1.163842", 163842, 491520, 60.0),
                                       ("15 km x1.2621442", 2621442, 7864320, 15.0)):
        n_steps = int(round(DEFAULT_WINDOW_MINUTES * 60.0 / default_dt_s(dx_km)))
        for be in ("cuda", "mlx"):
            need = estimate_device_gib(cells, edges, 55, n_steps, be)
            rows.append({"mesh": label, "cells": cells, "backend": be, "n_steps": n_steps,
                         "need_gib": need["need_gib"]})
    return {
        "runs": True,
        "recipe": None,
        "reason": None,
        "driver": f"{DRIVER_MODULE} --gpus <one id> (single device: Metal or one CUDA card)",
        "needs": [
            "a global MPAS mesh and its init valid at --start: --hex-work-dir from `woof hex global --row global-120km "
            "--cycle <T0> --work-dir <dir> --stage init`, or --grid-nc with --init-nc",
            "GDAS observations: --raw-dir with gdas.tHHz.prepbufr.nr and gdas.tHHz.gpsro.tm00.bufr_d.nr (ingested over "
            "T0 +- 3 h), or --obs-dir with obs_ingest's global_raob/aircraft/sfc/satwnd/gpsro .npz",
            "device memory for the window (refused by name when it does not fit; 30 min window, 55 levels):",
        ],
        "memory_estimates": rows,
    }
