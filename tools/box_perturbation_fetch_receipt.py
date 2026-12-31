#!/usr/bin/env python3
"""Fetch length of an idealized LES nest child under each inflow seeding.

A dry convective boundary layer: a periodic 300 m parent (dt 2 s) running YSU over
a surface 5 K warmer than the air, with an 8 m/s westerly, and a one-way
100 m LES child (no PBL scheme, 3-D TKE closure) entered from its west
face.  The child is integrated once per seeding arm -- none, the cell
perturbation (``inflow_perturbation``), and the box perturbation in its
``source`` and ``direct`` modes -- and each arm reports the child's
resolved ``var(w)`` at mid-boundary-layer height as a function of the
distance from the west face, averaged over the frames of the last
``--average-minutes``.  The fetch is read with the inflow fetch meter's
own ``D90`` rule (tools/inflow_fetch_meter.py), against the plateau of
the longest-fetch interior of the same arm, and also as the distance at
which ``var(w)`` first reaches half of the far-field value.

Usage::

    python tools/box_perturbation_fetch_receipt.py OUT_JSON \
        [--arms off cpm source direct] [--minutes 120]
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import time
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import numpy as np

PARENT_DX = 300.0
RATIO = 3
PARENT_NX, PARENT_NY = 64, 24
CHILD_NX, CHILD_NY = 150, 48
I_START, J_START = 6, 5
NZ, ZTOP = 40, 2000.0
U0 = 8.0
TSK = 305.0

ARMS = {
    "off": {},
    "cpm": {"inflow_perturbation": True},
    "source": {"box_perturbation": "source"},
    "direct": {"box_perturbation": "direct"},
}


def _meter():
    path = Path(__file__).resolve().parent / "inflow_fetch_meter.py"
    spec = importlib.util.spec_from_file_location("inflow_fetch_meter", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def experiment(arm: str, minutes: float):
    from woof.config import RunConfig, validate_run_config
    from woof.experiment import (DomainConfig, ExperimentConfig,
                                  ProjectionConfig, VerticalConfig)

    seconds = 60.0 * minutes
    parent = validate_run_config(RunConfig(
        nx=PARENT_NX, ny=PARENT_NY, nz=NZ, dx=PARENT_DX, dy=PARENT_DX,
        ztop=ZTOP, dt=2.0, run_seconds=seconds, time_step_sound=4,
        moist=True, mp_physics=0, bl_pbl_physics=1, sf_sfclay_physics=91,
        sf_surface_physics=0, km_opt=4, bldt=0.0, radt=0.0, cu_physics=0,
        output_interval_s=300.0, case="box_fetch_parent", grid_id=1))
    child = validate_run_config(replace(
        parent, nx=CHILD_NX, ny=CHILD_NY, dx=PARENT_DX / RATIO,
        dy=PARENT_DX / RATIO,
        dt=float(np.float32(2.0) / np.float32(3)), bl_pbl_physics=0, km_opt=2,
        diff_opt=2, isfflx=1, nested=True, specified=False,
        case="box_fetch_child", grid_id=2, **ARMS[arm]))
    domains = (
        DomainConfig(grid_id=1, parent_id=0, i_parent_start=1,
                     j_parent_start=1, parent_grid_ratio=1,
                     parent_time_step_ratio=1, history_interval_s=300.0,
                     run=parent, time_step=2),
        DomainConfig(grid_id=2, parent_id=1, i_parent_start=I_START,
                     j_parent_start=J_START, parent_grid_ratio=RATIO,
                     parent_time_step_ratio=3, history_interval_s=300.0,
                     run=child))
    return ExperimentConfig(
        name=f"box_fetch_{arm}", start_time=datetime(2026, 7, 1, 15),
        run_seconds=seconds, vertical=VerticalConfig((), 0.0, 1, 0.2),
        projection=ProjectionConfig("lambert", 45.0, -97.0, 30.0, 60.0, -97.0),
        restart_interval_s=0.0, domains=domains)


def _prepare(state, dc, grid, start_time):
    from woof.core.diagnostics import update_diagnostics
    from woof.core.physics import initialize_physics

    update_diagnostics(state, dc.run.hypsometric_opt)
    return initialize_physics(state, dc.run, landmask=1.0, tsk=TSK)


def run_arm(arm: str, minutes: float, average_minutes: float) -> dict:
    import woof  # noqa: F401  (selects the backend before cupy is imported)
    import cupy as cp

    from woof.core.grid import make_base_state, make_vertical_coord
    from woof.core.model import execute_experiment
    from woof.core.state import init_at_rest
    from woof.static.lambert import grids_from_projection_config
    from woof.verify.cases.cbl_dry import sounding
    from woof.verify.cases.nest_ideal_common import assemble_idealized_tree

    exp = experiment(arm, minutes)
    cfg = exp.root.run
    coord = make_vertical_coord(cfg.nz)
    base = make_base_state(coord, sounding, p_surf=cfg.p_surf, ztop=cfg.ztop)
    state = init_at_rest(cfg, coord, base)
    rng = np.random.default_rng(20261231)
    u = np.full(tuple(state.u.shape), U0) + 0.01 * rng.standard_normal(state.u.shape)
    u[:, :, -1] = u[:, :, 0]
    state.u[...] = cp.asarray(u, dtype=state.u.dtype)
    model = assemble_idealized_tree(
        exp, state, grids=grids_from_projection_config(exp),
        domain_preparer=_prepare)
    child = model.node(2)
    start_avg = 60.0 * (minutes - average_minutes)
    acc = {"n": 0, "var": None, "pblh": []}
    receipts = []

    def snapshot(_model, node, ticks):
        if node is not child:
            return
        seconds = float(child.clock.elapsed_seconds)
        if seconds < start_avg - 1e-6:
            return
        sample()

    def sample():
        parent = child.parent
        pblh = (parent.state.physics.fields or {}).get("pblh")
        j0, i0 = J_START - 1, I_START - 1
        z_i = float(cp.asnumpy(pblh[j0:j0 + CHILD_NY // RATIO,
                                    i0:i0 + CHILD_NX // RATIO]).mean())
        phb = cp.asnumpy(child.state.phb).astype(np.float64)
        phb = (phb.mean(axis=(1, 2)) if phb.ndim == 3 else phb) / 9.81
        z_half = 0.5 * (phb[:-1] + phb[1:]) - phb[0]
        k = int(np.argmin(np.abs(z_half - 0.5 * z_i)))
        w = cp.asnumpy(child.state.w).astype(np.float64)
        wk = 0.5 * (w[k] + w[k + 1])
        var = wk.var(axis=0)                      # over y, per x column
        acc["var"] = var if acc["var"] is None else acc["var"] + var
        acc["n"] += 1
        acc["pblh"].append(z_i)
        box = getattr(child.state, "_box_perturbation", None)
        if box is not None:
            receipts.append(box.receipt())

    began = time.time()
    execute_experiment(model, history_handler=snapshot)
    wall = time.time() - began
    if acc["n"] == 0:
        sample()
    digest = hashlib.sha256()
    for node in (model.root, child):
        for name in ("u", "v", "w", "thp", "php", "mup"):
            digest.update(np.ascontiguousarray(cp.asnumpy(getattr(node.state, name))).tobytes())
    var = acc["var"] / max(1, acc["n"])
    dx_km = PARENT_DX / RATIO / 1000.0
    dist = np.arange(CHILD_NX) * dx_km
    usable = dist <= dist[-1] - 5 * dx_km          # far-side boundary zone
    meter = _meter()
    d90 = meter._d90(var[usable], dist[usable])
    plateau = float(np.median(var[(dist > 0.6 * dist[-1]) & usable]))
    half = next((float(d) for d, v in zip(dist, var)
                 if v >= 0.5 * plateau), None)
    return {
        "arm": arm, "frames_averaged": acc["n"], "wall_s": round(wall, 1),
        "final_state_sha256": digest.hexdigest(),
        "parent_pblh_m": float(np.mean(acc["pblh"])) if acc["pblh"] else None,
        "far_field_var_w": plateau, "d50_km": half, "d90": d90,
        "var_w_by_km": [[round(float(d), 2), float(v)]
                        for d, v in zip(dist[::5], var[::5])],
        "box_receipt": receipts[-1] if receipts else None,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("out_json")
    parser.add_argument("--arms", nargs="+", default=list(ARMS), choices=list(ARMS))
    parser.add_argument("--minutes", type=float, default=120.0)
    parser.add_argument("--average-minutes", type=float, default=30.0)
    args = parser.parse_args(argv)
    out = Path(args.out_json)
    results = json.loads(out.read_text()) if out.exists() else {}
    for arm in args.arms:
        results[arm] = run_arm(arm, args.minutes, args.average_minutes)
        out.write_text(json.dumps(results, indent=1, default=str))
        row = results[arm]
        print(arm, "d50_km", row["d50_km"], "d90", row["d90"].get("d90_km"),
              "far var(w)", row["far_field_var_w"], "wall", row["wall_s"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
