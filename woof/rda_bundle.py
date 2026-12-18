"""RDA on hex (RH1): ``woof rda run --engine 4dvar --area global`` with an analysis bundle in and out.

WOOF-RDA's global 4D-Var (``woof_rda.global_run``) analyses any global MPAS mesh given its grid and an init-form
state valid at the window's start (``--grid-nc``, ``--init-nc``), and writes ``OUT_DIR/analysis.nc``: that init with
the analysed theta, rho, qv and u.  This fork-side wrapper (WOOF-RDA itself is not changed) lets that run take and
give the hex analysis bundle (``woof.hex.analysis_bundle``), so RDA analyses a hex state, or a hex-var analysis, on
its own mesh and a hex forecast (``woof hex forecast --analysis``) or a hex var cycle starts from RDA's analysis:

    woof rda run --engine 4dvar --area global --bundle-in B --bundle-out O --raw-dir GDAS --out-dir W

* ``--bundle-in B``: an init-form bundle.  Its ``analysis.nc`` is RDA's ``--init-nc``, its carried grid (or
  ``--grid-nc``) RDA's grid, and ``--start`` defaults to its valid time (a different ``--start`` is refused).  An
  mpasout-form bundle is refused: it has no reference state, so RDA cannot start from it (``woof hex var
  --iau-window S --iau-background INIT`` writes the init-form twin).  ``--hex-work-dir`` and ``--init-nc`` with
  ``--bundle-in`` are refused.
* ``--bundle-out O``: after RDA's run, ``W/analysis.nc`` becomes bundle O (kind ``control``, recipe
  ``rda-global-4dvar``, form ``init``) on the same mesh: the input bundle's mesh id, static and physics, or, without
  ``--bundle-in``, ``--bundle-mesh-id`` (default the grid's stem), ``--bundle-static`` (default the grid) and
  ``--bundle-physics-suite``.  ``--bundle-iau-window S`` adds ``increment.nc`` (analysis minus the state RDA started
  from) so the forecast brings the analysis in by IAU.  ``--bundle-carry-mesh`` carries grid and static in O.

Every other argument goes to ``woof rda run`` unchanged.  The regional engines are refused with these flags: their
meshes are the ones RDA's own regional recipes build.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

#: The flags this wrapper takes out of ``woof rda run``'s command line.
FLAGS = ("--bundle-in", "--bundle-out", "--bundle-static", "--bundle-mesh-id", "--bundle-physics-suite",
         "--bundle-physics-mode", "--bundle-iau-window", "--bundle-carry-mesh")
RECIPE_ID = "rda-global-4dvar"
PRODUCER = "woof rda run --bundle-out"


class RdaBundleRefusal(ValueError):
    """A ``woof rda run --bundle-in/--bundle-out`` request this wrapper does not run."""


def wants_bundle(argv: Sequence[str]) -> bool:
    """True when ``woof rda ARGV`` is a ``run`` that names a bundle flag."""

    return bool(argv) and argv[0] == "run" and any(a.split("=", 1)[0] in FLAGS for a in argv[1:])


def _split(argv: Sequence[str]) -> tuple[argparse.Namespace, list[str]]:
    """This wrapper's flags, and the rest of ``woof rda run``'s command line unchanged."""

    ap = argparse.ArgumentParser(prog="woof rda run", add_help=False, allow_abbrev=False)
    ap.add_argument("--bundle-in", type=Path, default=None)
    ap.add_argument("--bundle-out", type=Path, default=None)
    ap.add_argument("--bundle-static", type=Path, default=None)
    ap.add_argument("--bundle-mesh-id", default=None)
    ap.add_argument("--bundle-physics-suite", default=None)
    ap.add_argument("--bundle-physics-mode", default=None)
    ap.add_argument("--bundle-iau-window", type=float, default=None)
    ap.add_argument("--bundle-carry-mesh", action="store_true")
    mine, rest = ap.parse_known_args(list(argv))
    return mine, rest


#: RDA's flags the wrapper reads or sets; an abbreviation of one is refused (argparse would take it)
WATCHED = ("--area", "--engine", "--grid-nc", "--hex-work-dir", "--init-nc", "--out-dir", "--start")


def _value(rest: Sequence[str], flag: str) -> str | None:
    """The value of ``flag`` in ``rest`` (``--flag V`` or ``--flag=V``); the last one wins, as argparse does."""

    found = None
    for i, a in enumerate(rest):
        if a == flag and i + 1 < len(rest):
            found = rest[i + 1]
        elif a.startswith(flag + "="):
            found = a.split("=", 1)[1]
    return found


def _iso(text: str) -> datetime:
    t = datetime.fromisoformat(text.strip().replace("Z", "+00:00"))
    return t.replace(tzinfo=timezone.utc) if t.tzinfo is None else t.astimezone(timezone.utc)


def plan(argv: Sequence[str]) -> dict[str, Any]:
    """Check the request and work out RDA's command line and the output bundle's facts (no files written)."""

    from woof.hex.analysis_bundle import load_bundle, mpas_time, sha256_file

    mine, rest = _split(argv[1:])
    for token in rest:
        name = token.split("=", 1)[0]
        if name.startswith("--") and name not in WATCHED and any(f.startswith(name) for f in WATCHED):
            raise RdaBundleRefusal(f"{name}: give {', '.join(f for f in WATCHED if f.startswith(name))} in full "
                                   "with the --bundle-* flags (the wrapper reads them by their full names)")
    if mine.bundle_in is None and mine.bundle_out is None:
        raise RdaBundleRefusal("the --bundle-* flags shape --bundle-in/--bundle-out: give one of them")
    if mine.bundle_out is None:
        for flag, value in (("--bundle-static", mine.bundle_static), ("--bundle-mesh-id", mine.bundle_mesh_id),
                            ("--bundle-physics-suite", mine.bundle_physics_suite),
                            ("--bundle-physics-mode", mine.bundle_physics_mode),
                            ("--bundle-iau-window", mine.bundle_iau_window), ("--bundle-carry-mesh",
                                                                               mine.bundle_carry_mesh or None)):
            if value is not None:
                raise RdaBundleRefusal(f"{flag} shapes the output bundle: give --bundle-out")
    engine, area = _value(rest, "--engine"), _value(rest, "--area")
    if engine != "4dvar" or (area or "").strip().lower() != "global":
        raise RdaBundleRefusal("--bundle-in/--bundle-out run with --engine 4dvar --area global only: the regional "
                               "engines analyse on the meshes their own recipes build")
    out_dir = _value(rest, "--out-dir")
    if out_dir is None:
        raise RdaBundleRefusal("MISSING REQUIRED ARGUMENT: --out-dir")
    if mine.bundle_iau_window is not None and not 0.0 < mine.bundle_iau_window < float("inf"):
        raise RdaBundleRefusal(f"--bundle-iau-window: {mine.bundle_iau_window} s is not a positive window")
    if mine.bundle_out is not None and mine.bundle_out.exists() and any(mine.bundle_out.iterdir()):
        raise RdaBundleRefusal(f"--bundle-out: {mine.bundle_out} exists and is not empty")

    facts: dict[str, Any] = {"bundle_in": None}
    rda = list(rest)
    if mine.bundle_in is not None:
        for flag in ("--hex-work-dir", "--init-nc"):
            if _value(rest, flag) is not None:
                raise RdaBundleRefusal(f"{flag} with --bundle-in: the bundle's analysis is the state RDA starts from")
        bundle = load_bundle(mine.bundle_in)
        if bundle.form != "init":
            raise RdaBundleRefusal(f"--bundle-in: {mine.bundle_in} is {bundle.form}-form; RDA starts from an init-form "
                                   "state (an mpasout file has no reference state).  `woof hex var --iau-window S "
                                   "--iau-background INIT` writes the init-form bundle")
        grid = _value(rest, "--grid-nc")
        grid = Path(grid) if grid is not None else bundle.carried_grid
        if grid is None:
            raise RdaBundleRefusal("--bundle-in carries no grid: give --grid-nc (the bundle's mesh)")
        if sha256_file(grid) != bundle.manifest["mesh"]["sha256"]:
            raise RdaBundleRefusal(f"--grid-nc {grid} is not the bundle's mesh {bundle.manifest['mesh']['id']}")
        valid = _iso(bundle.manifest["valid_time"])
        start = _value(rest, "--start")
        if start is None:
            rda += ["--start", valid.strftime("%Y-%m-%dT%H:%M:%SZ")]
        elif _iso(start) != valid:
            raise RdaBundleRefusal(f"--start {start}: the bundle is valid at {mpas_time(bundle.manifest['valid_time'])}"
                                   " and RDA's window starts at its state")
        if _value(rest, "--grid-nc") is None:
            rda += ["--grid-nc", str(grid)]
        rda += ["--init-nc", str(bundle.analysis)]
        static = mine.bundle_static or bundle.carried_static
        if static is not None and sha256_file(static) != bundle.manifest["static"]["sha256"]:
            raise RdaBundleRefusal(f"--bundle-static {static} is not the input bundle's static")
        facts.update(bundle_in=str(mine.bundle_in), grid=Path(grid), init=Path(bundle.analysis),
                     static=None if static is None else Path(static), mesh_id=bundle.manifest["mesh"]["id"],
                     static_builder=bundle.manifest["static"]["builder"],
                     physics_suite=bundle.manifest["physics"]["suite"],
                     physics_mode=bundle.manifest["physics"]["mode"],
                     cycles=int(bundle.manifest["analysis"]["cycles"]) + 1,
                     input_manifest_sha256=bundle.manifest_sha256)
        if mine.bundle_out is not None and static is None:
            raise RdaBundleRefusal("--bundle-in carries no static: give --bundle-static (the input bundle's static)")
        for flag, value in (("--bundle-mesh-id", mine.bundle_mesh_id),
                            ("--bundle-physics-suite", mine.bundle_physics_suite),
                            ("--bundle-physics-mode", mine.bundle_physics_mode)):
            if value is not None:
                raise RdaBundleRefusal(f"{flag} with --bundle-in: the output keeps the input bundle's")
    else:
        grid, init = _value(rest, "--grid-nc"), _value(rest, "--init-nc")
        if grid is None or init is None:
            raise RdaBundleRefusal("--bundle-out without --bundle-in needs --grid-nc and --init-nc (the mesh and the "
                                   "state RDA starts from)")
        facts.update(grid=Path(grid), init=Path(init), static=Path(mine.bundle_static or grid),
                     mesh_id=mine.bundle_mesh_id or Path(grid).name.split(".grid")[0].removesuffix(".nc"),
                     static_builder="given", physics_suite=mine.bundle_physics_suite or "gfs_v17",
                     physics_mode=mine.bundle_physics_mode or "correct", cycles=1, input_manifest_sha256=None)
    facts.update(out_dir=Path(out_dir), bundle_out=mine.bundle_out, iau_window_s=mine.bundle_iau_window,
                 carry_mesh=bool(mine.bundle_carry_mesh), rda_argv=["run", *rda])
    return facts


def write_bundle(facts: dict[str, Any]) -> Path:
    """RDA's ``OUT_DIR/analysis.nc`` as an analysis bundle on the input's mesh."""

    from woof.hex.analysis_bundle import make_bundle, sha256_file

    out_dir = Path(facts["out_dir"])
    analysis = out_dir / "analysis.nc"
    if not analysis.is_file():
        raise RdaBundleRefusal(f"RDA wrote no {analysis}")
    receipt_path = out_dir / "global_cycle_receipt.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8")) if receipt_path.is_file() else {}
    cost = receipt.get("cost") or {}
    window = receipt.get("window") if isinstance(receipt.get("window"), dict) else {}
    window_s = window.get("minutes")
    # the recipe: what RDA ran (its driver, version and window), not where
    recipe = {"engine": receipt.get("engine"), "driver": receipt.get("driver"),
              "woof_rda_version": receipt.get("woof_rda_version"),
              **{k: window.get(k) for k in ("minutes", "dt_s", "n_steps", "max_iters")}}
    recipe_sha256 = hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()
    notes = {"rda": {"engine": "4dvar", "area": "global", "recipe": recipe,
                     **{k: cost[k] for k in ("J_init", "J_final", "J_reduction_pct") if k in cost},
                     "receipt_sha256": sha256_file(receipt_path) if receipt_path.is_file() else None,
                     "input_bundle_manifest_sha256": facts.get("input_manifest_sha256")}}
    make_bundle(facts["bundle_out"], analysis=analysis, grid=facts["grid"], static=facts["static"],
                mesh_id=facts["mesh_id"], static_builder=facts["static_builder"],
                physics_suite=facts["physics_suite"], physics_mode=facts["physics_mode"], kind="control", members=1,
                recipe_id=RECIPE_ID, recipe_sha256=recipe_sha256,
                cycles=facts["cycles"], window=None if window_s is None else float(window_s) * 60.0,
                producer=PRODUCER, form="init",
                background=facts["init"] if facts["iau_window_s"] is not None else None,
                iau_window_s=facts["iau_window_s"], carry_mesh=facts["carry_mesh"], notes=notes)
    return Path(facts["bundle_out"])


def run(argv: Sequence[str], entry: Callable[[list[str]], Any]) -> int:
    """``woof rda ARGV`` (a ``run`` with bundle flags): plan, run RDA through ``entry``, write the bundle."""

    try:
        facts = plan(argv)
    except (RdaBundleRefusal, ValueError, OSError) as error:
        print(f"woof rda run: {error}", file=sys.stderr)
        return 2
    rc = entry(list(facts["rda_argv"]))
    rc = 0 if rc is None else int(rc)
    if rc != 0 or facts["bundle_out"] is None:
        return rc
    target = Path(facts["bundle_out"])
    existed = target.exists()
    try:
        out = write_bundle(facts)
    except Exception as error:
        # leave --bundle-out as it was (absent or empty), so a rerun is not refused as non-empty
        if target.is_dir():
            shutil.rmtree(target)
        if existed:
            target.mkdir(parents=True, exist_ok=True)
        if not isinstance(error, (RdaBundleRefusal, ValueError, OSError)):
            raise
        print(f"woof rda run: --bundle-out: {error}", file=sys.stderr)
        return 2
    print(f"woof rda run: analysis bundle {out}", file=sys.stderr)
    return 0
