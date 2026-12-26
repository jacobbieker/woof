"""RDA's global L-BFGS (``engines.global_4dvar.solver.run_global_4dvar_lbfgs``) on device tensors.

The same algorithm, step for step: the soft gradient clip at 3x the 99.9th percentile of |g|, the two-loop recursion
with ``gamma = s.y / y.y`` scaling, the steepest-descent reset when the direction does not descend, the active-RMS step
cap (``init_step_scale`` on the first step, ``max_step_rms`` after), the box clip of the control, Armijo backtracking
(halving, ``max_line_search`` trials, a trial also taken when it only lowers J), one steepest-descent stall recovery
(alphas 1, 1/4, 1/16), and the curvature test ``s.y > 1e-12 |s| |y|`` before a pair enters the memory of ``lbfgs_m``.

The control, the gradient, the directions and the memory stay on the device in the precision's dtype; the host reads
only the scalars that steer the iteration (J, the slope, ``s.y``, the RMS of a step, the norms it prints), never a
vector. The adapter, the transform and the observation operators are the device ones (``device_b``, ``device_obs``,
``TorchWindow`` with a device precision); per-family metrics stay device tensors until the receipt reads them.

With the emulated float64 precision (``ff64``) the control, gradient, directions and memory are double-floats
(``ff.FF``): the two-loop's dot products and updates, the soft clip, the step caps' RMS, the box clip and J are all
double-float, read on the host as float64. The 99.9th percentile of the soft clip selects its order statistics by the
float32 high words (a stable sort) and reads their double-float values, as ``np.percentile`` does in float64.
"""
from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Mapping, Optional, Tuple

from . import ff as _ff
from .device_obs import metrics_to_host
from .ff import FF


def _clamp(x, lo=None, hi=None):
    import torch

    if isinstance(x, FF):
        return _ff.clamp(x, lo, hi)
    return torch.clamp(x, lo, hi)


def _soft_clip_grad(g, mult: float = 3.0):
    import torch

    if mult <= 0.0 or g.numel() == 0:
        return g
    if isinstance(g, FF):
        cap = mult * _percentile_999_ff(g.abs())
        if cap <= 1e-12:
            return g
        return g / (1.0 + (g / cap) ** 2).sqrt()
    cap = mult * _percentile_999(g.abs())
    if cap <= 1e-12:
        return g
    return g / torch.sqrt(1.0 + (g / cap) ** 2)


#: torch.quantile refuses inputs above 2**24 elements; larger controls take the same value from two order statistics of
#: one sort (kthvalue has no deterministic MPS kernel: it raises under torch.use_deterministic_algorithms).
QUANTILE_MAX = 1 << 24


def _percentile_999(a) -> float:
    """``np.percentile(a, 99.9)`` (linear interpolation between the order statistics either side)."""
    import torch

    if a.numel() <= QUANTILE_MAX:
        return float(torch.quantile(a, 0.999))
    flat = a.reshape(-1)
    pos = 0.999 * (flat.numel() - 1)
    lo = int(math.floor(pos))
    srt = torch.sort(flat).values
    v_lo = float(srt[lo])
    v_hi = float(srt[min(lo + 1, flat.numel() - 1)])
    return v_lo + (pos - lo) * (v_hi - v_lo)


def _percentile_999_ff(a: FF) -> float:
    """``np.percentile(a, 99.9)`` of a double-float vector: the two order statistics are chosen by the high words and
    read as double-floats (float64 on the host), then interpolated linearly."""
    import torch

    flat = a.reshape(-1)
    n = flat.numel()
    pos = 0.999 * (n - 1)
    lo = int(math.floor(pos))
    # a stable sort of the high words (kthvalue has no deterministic MPS kernel; torch.quantile sorts too)
    order = torch.sort(flat.hi, stable=True).indices
    idx = [int(order[lo]), int(order[min(lo + 1, n - 1)])]
    v_lo, v_hi = (float(flat[i]) for i in idx)
    return v_lo + (pos - lo) * (v_hi - v_lo)


def _dot(a, b) -> float:
    return float((a * b).sum())


def _lbfgs_two_loop(g, s_hist, y_hist, rho_hist, p_diag=None):
    """``d = -H g``; the scalars of the recursion stay 0-d device tensors (no host read)."""
    import torch

    q = g.clone()
    m = len(s_hist)
    alphas = [None] * m
    for i in range(m - 1, -1, -1):
        a = rho_hist[i] * (s_hist[i] * q).sum()
        alphas[i] = a
        q = q - a * y_hist[i]
    if m > 0:
        y_p = y_hist[-1] if p_diag is None else p_diag * y_hist[-1]
        gamma_k = (s_hist[-1] * y_hist[-1]).sum() / _clamp((y_hist[-1] * y_p).sum(), 1e-30)
    else:
        gamma_k = 1.0
    r = (gamma_k * p_diag) * q if p_diag is not None else gamma_k * q
    for i in range(m):
        beta = rho_hist[i] * (y_hist[i] * r).sum()
        r = r + s_hist[i] * (alphas[i] - beta)
    return -r


def _active_rms(arr, eps: float = 1e-12) -> float:
    import torch

    if arr.numel() == 0:
        return 0.0
    if isinstance(arr, FF):
        return _active_rms_ff(arr, eps)
    a = arr.abs()
    peak = float(a.max())
    if peak <= eps:
        return 0.0
    keep = a > 1e-6 * peak
    n = int(keep.sum())
    if n == 0:
        return float(torch.sqrt((arr * arr).mean()))
    return math.sqrt(float(torch.where(keep, arr * arr, torch.zeros_like(arr)).sum()) / n)


def _active_rms_ff(arr: FF, eps: float) -> float:
    import torch

    a = arr.abs()
    i = int(torch.argmax(a.hi))
    peak = float(a.reshape(-1)[i])                     # the largest |hi| is the largest value
    if peak <= eps:
        return 0.0
    keep = a > 1e-6 * peak
    n = int(keep.sum())
    sq = arr * arr
    if n == 0:
        return math.sqrt(float(sq.sum()) / arr.numel())
    return math.sqrt(float(_ff.where(keep, sq, 0.0).sum()) / n)


def _norm(a) -> float:
    return math.sqrt(_dot(a, a))


def run_device_4dvar_lbfgs(adapter: Any, xform: Any, obs_ops_by_step: Mapping[int, Any], n_steps: int, *,
                           max_iters: int = 8, lbfgs_m: int = 6, max_step_rms: float = 0.45,
                           init_step_scale: float = 0.07, box_clip: float = 6.0, grad_soft_clip_mult: float = 3.0,
                           armijo_c1: float = 1e-4, max_line_search: int = 4, p_diag: Optional[Any] = None,
                           tag: str = "woof_gda_4dvar") -> Tuple[Dict[str, Any], Dict[str, Any], Any, Dict[str, Any]]:
    """``run_global_4dvar_lbfgs`` with the control on the device (``xform.device`` / ``xform.dtype``)."""
    import torch

    t0_wall = time.perf_counter()
    obs_steps = sorted(int(s) for s in obs_ops_by_step.keys())
    if _ff.is_ff(xform.dtype):
        v = FF.zeros((int(xform.total_size),), xform.device)
    else:
        v = torch.zeros(int(xform.total_size), device=xform.device, dtype=xform.dtype)
    prof = {"n_fwd_evals": 0, "n_ad_evals": 0, "n_reused_fwd_passes": 0, "n_lbfgs_resets": 0,
            "fwd_s": 0.0, "ad_s": 0.0, "obs_s": 0.0}

    def _eval_forward(v_vec):
        x0_prog, dx_phys = xform.forward_prog_state(v_vec)
        prof["n_fwd_evals"] += 1
        tf = time.perf_counter()
        slots = adapter.forward_slots(x0_prog, n_steps, obs_steps)
        prof["fwd_s"] += time.perf_counter() - tf
        to = time.perf_counter()
        jo = None
        cot_by_step: Dict[int, Any] = {}
        fam: Dict[str, Dict[str, Any]] = {}
        for s in obs_steps:
            j, met, cot = obs_ops_by_step[s].eval_cost_and_cotangent(adapter.slot_to_phys(slots[s]))
            jo = j if jo is None else jo + j
            cot_by_step[s] = adapter.phys_cot_to_slot(cot, slots[s])
            for name, md in met.items():
                a = fam.setdefault(name, {"jo": 0.0, "n_obs": 0, "n_accepted": 0.0, "sq_sum": 0.0})
                a["jo"] = a["jo"] + md["jo"]
                a["n_obs"] += int(md["n_obs"])
                a["n_accepted"] = a["n_accepted"] + md["n_accepted"]
                a["sq_sum"] = a["sq_sum"] + md["rmse"] ** 2 * _clamp(md["n_accepted"], 1.0)
        jo_t = jo if jo is not None else v_vec.new_zeros(())
        jb_t = 0.5 * (v_vec * v_vec).sum()
        J = float(jb_t) + float(jo_t)                    # the reads that steer the search, summed in float64
        prof["obs_s"] += time.perf_counter() - to
        return {"J": J, "Jb_t": jb_t, "Jo_t": jo_t, "x0_prog": x0_prog, "dx_phys": dx_phys,
                "cot_by_step": cot_by_step, "fam": fam}

    def _fam_summary(fam) -> Dict[str, Dict[str, Any]]:
        out = {}
        for name, d in fam.items():
            n_acc = int(round(float(d["n_accepted"])))
            out[name] = {"jo": float(d["jo"]), "n_obs": d["n_obs"], "n_accepted": n_acc,
                         "rmse": math.sqrt(float(d["sq_sum"]) / max(n_acc, 1))}
        return out

    def _eval_gradient(v_vec, pack):
        prof["n_ad_evals"] += 1
        ta = time.perf_counter()
        g_x0 = adapter.adjoint_slots(pack["cot_by_step"])
        prof["ad_s"] += time.perf_counter() - ta
        return v_vec + xform.adjoint_from_prog_cot(g_x0)

    cur = _eval_forward(v)
    g = _eval_gradient(v, cur)
    j_init = cur["J"]
    fam_init = _fam_summary(cur["fam"])
    stop_reason = "all steps done"
    s_hist: List[Any] = []
    y_hist: List[Any] = []
    rho_hist: List[float] = []

    def _jb_jo(p):
        return float(p["Jb_t"]), float(p["Jo_t"])

    jb, jo = _jb_jo(cur)
    gnorm = _norm(g)
    print(f"[L-BFGS {tag}] iter=0 J={cur['J']:.2f} Jb={jb:.2f} Jo={jo:.2f} |g|={gnorm:.3e} "
          f"fwd={prof['fwd_s']:.1f}s ad={prof['ad_s']:.1f}s", flush=True)
    history: List[Dict[str, Any]] = [{"iter": 0, "J": cur["J"], "Jb": jb, "Jo": jo, "gnorm": gnorm, "alpha": 0.0,
                                      "step_rms": 0.0}]
    for it in range(1, int(max_iters) + 1):
        if gnorm <= 1e-12:
            break
        g_eff = _soft_clip_grad(g, mult=grad_soft_clip_mult)
        d = _lbfgs_two_loop(g_eff, s_hist, y_hist, rho_hist, p_diag=p_diag)
        slope = _dot(g, d)
        if slope >= 0.0:
            s_hist.clear()
            y_hist.clear()
            rho_hist.clear()
            prof["n_lbfgs_resets"] += 1
            d = -(p_diag * g_eff) if p_diag is not None else -g_eff
            slope = _dot(g, d)
            if slope >= 0.0:
                d = -g
                slope = _dot(g, d)
        rms_d = _active_rms(d)
        cap_rms = init_step_scale if (it == 1 and len(s_hist) == 0) else max_step_rms
        if rms_d > cap_rms and rms_d > 0.0:
            scale = cap_rms / rms_d
            d = d * scale
            slope *= scale
        alpha = 1.0
        accepted = False
        best = None
        for _ls in range(int(max_line_search)):
            v_try = _clamp(v + alpha * d, -float(box_clip), float(box_clip))
            trial = _eval_forward(v_try)
            if not math.isfinite(trial["J"]):
                print(f"[L-BFGS {tag}] iter={it} ls={_ls} alpha={alpha:.3f} trial_rejected (non-finite J), "
                      f"halving alpha", flush=True)
                alpha *= 0.5
                continue
            if abs(alpha * slope) > 1e-30:
                dj = trial["J"] - cur["J"]
                ratio = f"{dj / (alpha * slope):.4f}" if dj != 0.0 else "not judged"
                print(f"[L-BFGS {tag}] iter={it} ls={_ls} alpha={alpha:.3f} dJ={dj:.3e} pred_dJ={alpha * slope:.3e} "
                      f"fd_over_ad={ratio}", flush=True)
            if trial["J"] <= cur["J"] + armijo_c1 * alpha * slope or trial["J"] < cur["J"]:
                best = (v_try, trial, alpha)
                accepted = True
                break
            alpha *= 0.5
        if not accepted and len(s_hist) > 0:
            s_hist.clear()
            y_hist.clear()
            rho_hist.clear()
            prof["n_lbfgs_resets"] += 1
            d_sd = -g
            rms_sd = _active_rms(d_sd)
            if rms_sd > init_step_scale and rms_sd > 0.0:
                d_sd = d_sd * (init_step_scale / rms_sd)
            for alpha_sd in (1.0, 0.25, 0.0625):
                v_try = _clamp(v + alpha_sd * d_sd, -float(box_clip), float(box_clip))
                try:
                    trial = _eval_forward(v_try)
                except Exception as exc:
                    print(f"[L-BFGS {tag}] iter={it} recovery alpha={alpha_sd} rejected ({type(exc).__name__})", flush=True)
                    continue
                if trial["J"] < cur["J"]:
                    best = (v_try, trial, alpha_sd)
                    accepted = True
                    break
        if not accepted or best is None:
            stop_reason = f"no shorter step lowered the cost at step {it}"
            break
        v_new, nxt, alpha_used = best
        s_vec = v_new - v
        prof["n_reused_fwd_passes"] += 1
        g_new = _eval_gradient(v_new, nxt)
        y_vec = g_new - g
        sy_t = (s_vec * y_vec).sum()
        if float(sy_t) > 1e-12 * _norm(s_vec) * _norm(y_vec):
            s_hist.append(s_vec)
            y_hist.append(y_vec)
            rho_hist.append(1.0 / sy_t)
            if len(s_hist) > int(lbfgs_m):
                s_hist.pop(0)
                y_hist.pop(0)
                rho_hist.pop(0)
        v, cur, g = v_new, nxt, g_new
        jb, jo = _jb_jo(cur)
        gnorm = _norm(g)
        step_rms = _active_rms(s_vec)
        print(f"[L-BFGS {tag}] iter={it} J={cur['J']:.2f} Jb={jb:.2f} Jo={jo:.2f} |g|={gnorm:.3e} "
              f"alpha={alpha_used:.3f} step_rms={step_rms:.3f} fwd_tot={prof['fwd_s']:.1f}s "
              f"ad_tot={prof['ad_s']:.1f}s", flush=True)
        history.append({"iter": it, "J": cur["J"], "Jb": jb, "Jo": jo, "gnorm": gnorm, "alpha": float(alpha_used),
                        "step_rms": step_rms})
    jb, jo = _jb_jo(cur)
    receipt = {"tag": tag, "n_steps": int(n_steps), "obs_steps": obs_steps, "iters_completed": len(history) - 1,
               "stop_reason": stop_reason, "degraded": len(history) - 1 < min(3, int(max_iters)),
               "J_init": float(j_init), "J_final": float(cur["J"]), "Jb_final": jb, "Jo_final": jo,
               "cost_drop_pct": float(100.0 * (j_init - cur["J"]) / max(abs(j_init), 1e-30)),
               "obs_init": fam_init, "obs_final": _fam_summary(cur["fam"]), "history": history, "profile": prof,
               "wall_seconds": round(time.perf_counter() - t0_wall, 4), "arithmetic": str(xform.dtype)}
    return cur["x0_prog"], cur["dx_phys"], v, receipt


__all__ = ["run_device_4dvar_lbfgs", "metrics_to_host"]
