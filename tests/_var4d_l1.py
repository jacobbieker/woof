"""The 4D.4 L1 gate's woof side (docs/dev/WRFDA-4DVAR-PLAN.md section 4), run as a child
process by tests/test_var_outer4d.py (``test_l1_two_outer_loops_against_wrfda``), on its ``_lane_backend``.

``python tests/_var4d_l1.py LANE_DIR WORK_DIR MAX_EXT_ITS`` runs
``analyse(var4d=..., max_ext_its=MAX_EXT_ITS)`` on the lane's files with P3a's window
(:mod:`tests._var4d_l1_case`) as both the nonlinear model and, through
:class:`~woof.da.var.window4d.WindowModel`, the TL/AD model, and prints ``RESULT
{json}``: woof's and WRFDA's ``minimize_cg`` lines per loop, and each loop's analysis
increment against WRFDA's (``wrfvar_output_01`` after loop 1 when it ran two,
``wrfvar_output`` at the end).

``LANE_DIR`` is ``tools/wrfda_oracle/run_4dvar.sh l1``'s run directory: ``namelist.input``,
``fg``, ``wrfbdy_d01``, ``be.dat``, ``ob01.ascii`` .. ``ob07.ascii``, ``wrfda.out`` (the
log) and the ``wrfvar_output*`` files; with ``ob01.lightning`` .. ``ob07.lightning`` (the lane rerun
through tools/wrfda_oracle/run_lightning.sh) lightning is assimilated too (tests/test_var_lightning.py).  A lane run with ``SEVIRI`` (4D.6.A2) also has
``scenes.npz`` and the radiance dump: woof then adds the scene's radiances with WRFDA's
``H(x_b)`` and K-matrix replayed (tests/_var_seviri_replay.py; one outer loop).

WRFPLUS's per-step states are not readable from this WRFDA build (``trajectory_io =
.false.`` is broken: tools/wrfda_oracle/run_4dvar.sh), so every trajectory here is woof's:
the window's binary64 run from the lane's binary32 first guess.  The slots
(``fg01`` .. ``fg07``) are that run's states every ``var4d_bin / time_step`` = 10 steps on
the first guess's other fields (PSFC, the base state, the grid); loop 2's rerun starts
from loop 1's analysis (its prognostics; the window's cold first step rediagnoses p, al
and alt) on the boundary tables loop 1 updated (``FirstGuess.lbc_increment``, which
``analyse`` has already added to the window's tables: the rerun and the TL share them).
Agreement is therefore tolerance-level: two models (woof's window, WRF + WRFPLUS)
from the same start, not WRF's trajectory under woof's DA.

``WOOF_L1_VAR4D_LBC=1`` runs WRFDA's ``var4d_lbc = .true.`` (``run_4dvar.sh`` with
``VAR4D_LBC=1``): the end-of-window boundary in the control about the lane's ``fg02``, and the
RESULT adds the end-of-window analysis against WRFDA's ``ana02`` and the updated boundary
(:func:`~woof.da.var.analysis.write_var4d_lbc`) against ``da_update_bc``'s
``wrfbdy_d01_updated``, each as the table increments over ``wrfbdy_d01``.  ``ana02`` is
WRFDA's as it runs (``WOOF_L1_LBC_END``, default ``wrfda``: ``fg02`` itself; ``Var4D``'s
docstring), so the boundary check is of the start analysis and ``da_update_bc``'s rule.

A lane run with ``ENS`` (hybrid 4D-Var: ``ensdim_alpha``, ``je_factor`` and
``alpha_corr_scale`` in ``namelist.input``, the members' ``ep/`` and WRFDA's
``be.vertloc.dat``) runs woof's hybrid with the same ensemble.
``WOOF_L1_HYBRID_INCREMENT`` is ``Var4D.hybrid_increment``: ``wrfda`` (the default here,
WRFDA's analysis without the ensemble increment, the parity setting) or ``add`` (woof's
default, the correction); the RESULT then adds ``hybrid`` (the ensemble and the setting).
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

import numpy as np

import woof  # noqa: F401  (installs the backend's cupy)
import cupy as cp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from tests._var4d_l1_case import GENERATION, build_window, prepare_case  # noqa: E402
from woof.da.var import fourd as f4  # noqa: E402
from woof.da.var import transfer4d as t4  # noqa: E402
from woof.da.var import window4d as w4  # noqa: E402
from woof.da.var.analysis import FirstGuess, WRF_FIELDS, analyse, read_first_guess  # noqa: E402
from woof.da.var.nlmodel4d import RADAR_FIELDS  # noqa: E402
from woof.da.var.outer4d import Trajectory  # noqa: E402

NSLOTS, SPS, VAR4D_BIN, TIME_STEP = 7, 10, 3600, 360
WINDOW = ("2008-02-05_12:00:00", "2008-02-05_18:00:00")
#: A slot file's prognostics -> the window's state names.
SLOT = {"U": "u", "V": "v", "W": "w", "PH": "php", "T": "thp", "MU": "mup", "P": "p_pert", "QVAPOR": "qv"}
_CG = re.compile(r"^\s*minimize_cg\s+(\d+)\s+(\d+)\s+(\S+)\s+(\S+)")


def _stamp(times: str, n: int) -> str:
    return f"{times[:11]}{12 + n:02d}{times[13:]}"


def slot_states(base: FirstGuess, states: dict, surface_pressure: bool = False, radar: dict | None = None) -> list:
    """``fg01`` .. ``fg07``: the window's states every SPS steps on ``base``'s other fields
    (``surface_pressure``: ``PSFC`` moved with the lowest level's ``P``, for the radiance lane;
    ``radar``: the forecast's hydrometeors and 2 m fields by step, as ``ForecastModel(hydrometeors=True)``'s slots)."""
    out = []
    for n in range(NSLOTS):
        st = states[n * SPS]
        fields = dict(base.fields)
        for k, w in SLOT.items():
            fields[k] = w4.from_window(cp.asnumpy(st[w]))
        if radar and n:
            fields = {k: v for k, v in fields.items() if k not in RADAR_FIELDS}
            fields.update({k: np.asarray(radar[n * SPS][w]).transpose().astype(np.float64)
                           for k, w in RADAR_FIELDS.items() if w in radar[n * SPS]})
        if surface_pressure:
            # The window carries no PSFC; a slot on base's PSFC keeps 12Z's surface pressure under a
            # moved column, and the radiances' columns (interfaces from p to PSFC) then fail woof's
            # monotonic-pressure screen. Move PSFC with the lowest level's pressure (WRF's PSFC is
            # extrapolated from the lowest levels, which move together to well under 1e-3).
            fields["PSFC"] = base.fields["PSFC"] + (fields["P"][..., 0] - base.fields["P"][..., 0])
        out.append(FirstGuess(path=base.path, fields=fields, attrs=dict(base.attrs), times=_stamp(base.times, n)))
    return out


def cg_lines(lines) -> list:
    out = []
    for ln in lines:
        m = _CG.match(ln)
        if m:
            out.append([int(m.group(1)), int(m.group(2)), float(m.group(3).replace("D", "e")),
                        float(m.group(4).replace("D", "e"))])
    return out


_FINAL = re.compile(r"^Final:\s+(\d+) iter, J=\s*(\S+), g=\s*(\S+)")
_JC = re.compile(r"^\s*Final value of Jc\s*=\s*(\S+)")


def final_lines(lines) -> list:
    """Each loop's ``Final: N iter, J=..., g=...``: ``[iterations, J, g]``."""
    out = []
    for ln in lines:
        m = _FINAL.match(ln)
        if m:
            out.append([int(m.group(1)), float(m.group(2).replace("D", "e")), float(m.group(3).replace("D", "e"))])
    return out


def jc_lines(lines) -> list:
    """Each loop's ``Final value of Jc`` (da_get_var_diagnostics; jcdfi_use or jcdfi_diag = 1)."""
    return [float(m.group(1)) for m in map(_JC.match, lines) if m]


def increment_agreement(fg: FirstGuess, got: dict, path: Path) -> dict:
    """woof's analysis increment ``got - fg`` against WRFDA's ``path - fg``, per field:
    the max relative difference (over WRFDA's max), the rms ratio and the correlation."""
    ref = read_first_guess(path, hydrometeors="QCLOUD" in got)
    out = {}
    for k in ("U", "V", "T", "QVAPOR", "MU", "PH", "PSFC", "QCLOUD", "QRAIN", "QICE", "QSNOW", "QGRAUP"):
        if k not in ref.fields or k not in got:
            continue
        dr = np.asarray(ref.fields[k], dtype=np.float64) - fg.fields[k]
        dw = np.asarray(got[k], dtype=np.float64) - fg.fields[k]
        scale = float(np.max(np.abs(dr)))
        if scale == 0.0:
            out[k] = {"wrfda_max": 0.0, "woof_max": float(np.max(np.abs(dw)))}
            continue
        corr = float(np.corrcoef(dr.ravel(), dw.ravel())[0, 1]) if np.std(dw) > 0 else 0.0
        out[k] = {"max_rel": float(np.max(np.abs(dw - dr))) / scale,
                  "rms_ratio": float(np.sqrt(np.mean(dw ** 2)) / np.sqrt(np.mean(dr ** 2))),
                  "corr": corr, "wrfda_max": scale}
    return out


def dot_check(model, rng) -> dict:
    """The real window's TL/AD with the boundary tables (lbc='wrfda'):
    ``sum_n <TL(g0)_n, f_n>`` against ``<g0, AD(f)>``, and how much the tables move slot 7."""
    win = model.window
    scale = {"u_2": 0.5, "v_2": 0.5, "w_2": 0.01, "t_2": 0.5, "mu_2": 50.0, "ph_2": 0.0, "p": 20.0, "qv": 1e-4}
    names = {"u_2": "u", "v_2": "v", "w_2": "w", "t_2": "thp", "mu_2": "mup", "ph_2": "php", "p": "p_pert",
             "qv": "qv"}
    hydro = model.hydro if model.hydro_adjoint else ()   # cloud_cv_options 2 or 3

    def rnd(s):
        return {k: s[k] * rng.standard_normal(tuple(win._start[w].shape)[::-1]) for k, w in names.items()}

    g0 = rnd(scale)
    g0.update({k: 1e-4 * rng.standard_normal(g0["qv"].shape) for k in hydro})
    fs = [rnd({k: 1.0 for k in scale}) for _ in range(NSLOTS)]
    ge = None
    if model.var4d_lbc:   # the end's TL state (WRFDA's g_ph = 0 there)
        ge = {k: v for k, v in rnd(scale).items() if k in ("u_2", "v_2", "t_2", "mu_2", "qv")}
        ge["ph_2"] = np.zeros_like(g0["ph_2"])
    gs = model.tl(g0, NSLOTS, g_end=ge) if ge is not None else model.tl(g0, NSLOTS)
    def dot(a, b):   # the same keys on both sides: a dropped field must not pass silently
        ka, kb = [k for k in t4.TL_KEYS if k in a], [k for k in t4.TL_KEYS if k in b]
        assert ka == kb, (ka, kb)
        return sum(float(np.sum(a[k] * b[k])) for k in ka)

    if hydro:   # without them, to see that they reach the slots
        plain = model.tl({k: v for k, v in g0.items() if k not in hydro}, NSLOTS)
        reach = {k: float(np.max(np.abs(gs[-1][k] - plain[-1][k]))) for k in ("t_2", "qv")}
    lhs = sum(dot(g, f) for g, f in zip(gs, fs))
    a0 = model.ad(fs)
    # the end's adjoint has no ph_2: WRFDA's g_ph is zero there (ge's is zero too)
    rhs = dot(g0, a0) + (dot({k: v for k, v in ge.items() if k != "ph_2"}, a0["end"]) if ge is not None else 0.0)
    rhs += sum(float(np.sum(g0[k] * a0[k])) for k in hydro)
    fixed = w4.WindowModel(win, SPS, lbc="fixed")
    gf = fixed.tl(g0, NSLOTS)
    moved = {k: float(np.max(np.abs(gs[-1][k] - gf[-1][k]))) / (float(np.max(np.abs(gs[-1][k]))) or 1.0)
             for k in ("u_2", "t_2", "mu_2")}
    return {"lhs": lhs, "rhs": rhs, "rel": abs(lhs - rhs) / abs(lhs), "lbc_moves_slot7": moved,
            **({"hydro_moves_slot7": reach} if hydro else {})}


def boundary_agreement(original: Path, ours: Path, theirs: Path) -> dict:
    """The updated boundary's first-record increments (``B``, ``BT``) over ``original``, woof's
    against WRFDA's, per core table (all four sides): max relative difference over WRFDA's max,
    the rms ratio and the correlation."""
    import netCDF4

    out = {}
    with netCDF4.Dataset(original) as o, netCDF4.Dataset(ours) as w, netCDF4.Dataset(theirs) as r:
        for base in ("U", "V", "T", "PH", "MU", "QVAPOR"):
            for kind in ("B", "BT"):
                dr, dw = [], []
                for side in ("XS", "XE", "YS", "YE"):
                    name = f"{base}_{kind}{side}"
                    x0 = np.asarray(o[name][0], np.float64)
                    dr.append((np.asarray(r[name][0], np.float64) - x0).ravel())
                    dw.append((np.asarray(w[name][0], np.float64) - x0).ravel())
                dr, dw = np.concatenate(dr), np.concatenate(dw)
                scale = float(np.max(np.abs(dr)))
                corr = float(np.corrcoef(dr, dw)[0, 1]) if np.std(dw) > 0 and np.std(dr) > 0 else 0.0
                out[f"{base}_{kind}"] = {"max_rel": float(np.max(np.abs(dw - dr))) / (scale or 1.0),
                                         "rms_ratio": float(np.sqrt(np.mean(dw ** 2)) / (np.sqrt(np.mean(dr ** 2))
                                                                                       or 1.0)),
                                         "corr": corr, "wrfda_max": scale}
    return out


def hybrid_inputs(lane: Path, fg: FirstGuess):
    """The lane's hybrid (``ensemble``, ``hybrid``, ``vertloc``) from its namelist, ``ep/`` and
    ``be.vertloc.dat``, or ``{}`` when the lane has no ensemble."""
    from woof.da.var import hybrid as hy

    nl = (lane / "namelist.input").read_text()

    def key(name, cast):
        m = re.search(rf"^\s*{name}\s*=\s*([^,\s]+)", nl, re.I | re.M)
        return cast(m.group(1).replace("d", "e").replace("D", "e")) if m else None

    ne = key("ensdim_alpha", int) or 0
    if ne <= 0:
        return {}
    shape = tuple(np.asarray(fg.fields["T"]).shape)
    hydro = (key("alpha_hydrometeors", str) or "").lower().strip(".")[:1] == "t"
    ens = hy.Ensemble.from_perturbations(hy.read_ep(lane / "ep", ne, shape=shape, hydrometeors=hydro))
    found = {"je_factor": key("je_factor", float), "alpha_corr_scale": key("alpha_corr_scale", float),
             "alpha_vertloc_opt": key("alpha_vertloc_opt", int)}
    cfg = hy.HybridConfig(alpha_hydrometeors=hydro, **{k: v for k, v in found.items() if v is not None})   # absent: WRFDA's defaults
    return {"ensemble": ens, "hybrid": cfg, "vertloc": hy.read_vertloc(lane / "be.vertloc.dat")}


def _policy(v: str):
    return int(v) if v.isdigit() else v


def main(lane: Path, work: Path, max_ext_its: int) -> dict:
    case = prepare_case(lane, work / "case")
    c = build_window(case, NSLOTS * SPS - SPS, checkpoint_every=1)
    win = c.window
    # halo_start "wrfplus", moisture "advect"; lbc "wrfda" (WOOF_L1_LBC=fixed: the
    # tables unperturbed, to measure what WRFDA's boundary perturbation is worth)
    # WOOF_L1_CHECKPOINT: the window's checkpoint policy (all, the default, or slot; the
    # gradient is the same to the word under either, window4d's module docstring)
    model = w4.WindowModel(win, SPS, lbc=os.environ.get("WOOF_L1_LBC", "wrfda"),
                           checkpoint=_policy(os.environ.get("WOOF_L1_CHECKPOINT", "all")))
    assert model.moisture == "advect"
    fg = read_first_guess(lane / "fg")
    states = {k: win._checkpoints[k] for k in range(0, win.nsteps, win.every)}
    states[win.nsteps] = win.forward(win._checkpoints[0])
    rad_lane = (lane / "scenes.npz").is_file()
    slots1 = slot_states(fg, states, rad_lane)
    analyses = {}

    def nl_model(it, state):
        analyses[it - 1] = dict(state.fields)
        x0 = {n: win._start[n].copy() for n in win.inputs}
        for k, w in SLOT.items():
            if w in x0 and k in state.fields:
                x0[w][...] = cp.asarray(w4.to_window(state.fields[k]))
        x0[model.halo][...] = x0["mup"]                      # WRFPLUS's start (halo_start "wrfplus")
        x0["muts"][...] = win._start["mub2d"] + x0["mup"]
        end = win.forward(x0)   # the slot states are checkpoints under either policy
        run = {**{k: win._checkpoints[k] for k in range(0, win.nsteps, win.every)}, win.nsteps: end}
        # the rerun is the window's own model: relinearise reruns it from x0 under the policy
        # (one more forward window per loop, the same deterministic run)
        return Trajectory(slots=slot_states(state, run, rad_lane), start=x0)

    # WOOF_L1_JCDFI: "use" or "diag" (WRFDA's jcdfi_use / jcdfi_diag = 1 alone), the
    # tutorial's jcdfi_penalty 1000 and the default filter (dfi_nfilter 7, 3600 s);
    # WOOF_L1_JCDFI_REGION: woof.da.var.jcdfi.REGIONS (default "wrfda")
    jmode = os.environ.get("WOOF_L1_JCDFI", "")
    jcdfi = None
    if jmode:
        from woof.da.var.jcdfi import JcDFI
        jcdfi = JcDFI(use=jmode == "use", diag=1, penalty=1000.0,
                      region=os.environ.get("WOOF_L1_JCDFI_REGION", "wrfda"))
    lines = []
    # WRFDA's lightning (run_lightning.sh on the lane): ob01.lightning .. ob07.lightning beside the ob files
    lightning = [lane / f"ob{n:02d}.lightning" for n in range(1, NSLOTS + 1)]
    lightning = lightning if all(p.is_file() for p in lightning) else None
    lbc = os.environ.get("WOOF_L1_VAR4D_LBC", "0") == "1"
    fg02 = read_first_guess(lane / "fg02") if lbc else None
    extra = {}
    if rad_lane:   # the 4D.6.A2 lane (run_4dvar.sh with SEVIRI): radiances, WRFDA's H(x_b)
        import _var_seviri_replay as sv
        from woof.da.var.oracle import read_dump

        # each outer loop's H(x_b) and K-matrix: woof_iv.bin (loop 1), woof_iv_02.bin .. (a build
        # that dumps every loop; 4D.6.R-c)
        dumps = [lane / "woof_iv.bin"] + [lane / f"woof_iv_{it:02d}.bin" for it in range(2, max_ext_its + 1)]
        missing = [p.name for p in dumps if not p.is_file()]
        if missing:
            raise SystemExit(f"{lane}: no {missing} (run the lane on a build that dumps every outer loop)")
        ops = [sv.ReplayCRTM(read_dump(p)) for p in dumps]
        extra = dict(radiances=sv.records(lane), crtm=ops if max_ext_its > 1 else ops[0],
                     radiance_qc=sv.qc_settings(lane), varbc=sv.varbc_from_lane(lane), report_fit=False)
    hyb = hybrid_inputs(lane, fg)
    how = os.environ.get("WOOF_L1_HYBRID_INCREMENT", "wrfda")
    # &wrfvar1 write_increments: WRFDA's next-loop boundary values from the static analysis
    wi = re.search(r"^\s*write_increments\s*=\s*\.?(t|f)", (lane / "namelist.input").read_text(), re.I | re.M)
    write_increments = bool(wi) and wi.group(1).lower() == "t"
    extra.update(hyb)
    r = analyse(lane / "be.dat", [lane / f"ob{n:02d}.ascii" for n in range(1, NSLOTS + 1)], fg, fgat=slots1,
                lightning=lightning,
                time_window=WINDOW, ntmax=[50] + [75] * (max_ext_its - 1), eps=0.01, max_ext_its=max_ext_its,
                check_rh=0, var4d=f4.Var4D(model=model, nl_model=nl_model, var4d_bin=VAR4D_BIN,
                                           time_step=TIME_STEP, lbc=lbc, lbc_first_guess=fg02,
                                           lbc_end_increment=os.environ.get("WOOF_L1_LBC_END", "wrfda"),
                                           jcdfi=jcdfi, hybrid_increment=how,
                                           write_increments=write_increments),
                write=lines.append, **extra)
    log = (lane / "wrfda.out").read_text(errors="replace").splitlines()
    out = {"woof_cg": cg_lines(lines), "wrfda_cg": cg_lines(log),
           "woof_iterations": [x.iterations for x in r.cg], "nobs": r.nobs, "lightning": r.lightning,
           "woof_final": [[x.j_final, x.g_final] for x in r.cg], "wrfda_final": final_lines(log),
           "woof_jc": [x.jc_final for x in r.cg], "wrfda_jc": jc_lines(log),
           "radiance_used": (r.radiance or {}).get("used"),
           "varbc": ({k: [(c.channel, c.pred_use.tolist(), c.param.tolist()) for c in inst.channels if c.npred > 0]
                      for k, inst in extra["varbc"].instruments.items()} if extra.get("varbc") else None),
           "varbc_loops": (r.radiance or {}).get("varbc_loops")}
    if hyb:
        out["hybrid"] = {"ne": hyb["ensemble"].ne, "je_factor": hyb["hybrid"].je_factor, "increment": how,
                         "write_increments": write_increments}
    final = {k: r.wrf[k] for k in WRF_FIELDS if k in r.wrf}
    out["increments"] = {"final": increment_agreement(fg, final, lane / "wrfvar_output")}
    if max_ext_its > 1 and 1 in analyses and (lane / "wrfvar_output_01").exists():
        out["increments"]["loop1"] = increment_agreement(fg, analyses[1], lane / "wrfvar_output_01")
    if lbc:
        from woof.da.var.analysis import write_var4d_lbc

        out["increments"]["ana02"] = increment_agreement(fg02, {k: r.lbc["wrf"][k] for k in WRF_FIELDS
                                                                if k in r.lbc["wrf"]}, lane / "ana02")
        try:   # the CG lines and increments are reported even when the files cannot be written
            paths = write_var4d_lbc(r, fg, work / "lbc", wrfbdy=lane / "wrfbdy_d01")
            out["boundary"] = boundary_agreement(lane / "wrfbdy_d01", paths["wrfbdy_d01"],
                                                 lane / "wrfbdy_d01_updated")
        except Exception as exc:  # noqa: BLE001
            out["boundary_error"] = f"{type(exc).__name__}: {exc}"
    out["dot"] = dot_check(model, np.random.default_rng(7))
    if jcdfi is not None:
        out["dot_jcdfi"] = dot_check_jcdfi(model, np.random.default_rng(8))
    return out


def dot_check_jcdfi(model, rng) -> dict:
    """The window's DFI accumulation and its adjoint (``tl_jcdfi`` / ``ad(jcdfi=)``) on the lane's
    coefficients: ``sum_n <TL(g0)_n, f_n> + <acc, a>`` against ``<g0, AD(f, a)>``."""
    from woof.da.var.jcdfi import jc_coefficients

    win = model.window
    names = {"u_2": "u", "v_2": "v", "w_2": "w", "t_2": "thp", "mu_2": "mup", "ph_2": "php", "p": "p_pert",
             "qv": "qv"}
    scale = {"u_2": 0.5, "v_2": 0.5, "w_2": 0.01, "t_2": 0.5, "mu_2": 50.0, "ph_2": 0.0, "p": 20.0, "qv": 1e-4}

    def rnd(s):
        return {k: s[k] * rng.standard_normal(tuple(win._start[w].shape)[::-1]) for k, w in names.items()}

    coef = jc_coefficients(VAR4D_BIN * (NSLOTS - 1), TIME_STEP)
    g0 = rnd(scale)
    fs = [rnd({k: 1.0 for k in scale}) for _ in range(NSLOTS)]
    gs, acc = model.tl_jcdfi(g0, NSLOTS, coef)
    aj = {k: rng.standard_normal(v.shape) for k, v in acc.items()}

    def dot(a, b, keys=t4.TL_KEYS):
        return sum(float(np.sum(a[k] * b[k])) for k in keys)

    lhs = sum(dot(g, f) for g, f in zip(gs, fs)) + dot(acc, aj, tuple(acc))
    rhs = dot(g0, model.ad(fs, jcdfi=(coef, aj)))
    return {"lhs": lhs, "rhs": rhs, "rel": abs(lhs - rhs) / abs(lhs)}


if __name__ == "__main__":
    res = main(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]))
    res["generation"] = GENERATION
    print("RESULT " + json.dumps(res))
