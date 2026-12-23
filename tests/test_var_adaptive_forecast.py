"""4D-Var's adaptive window on a real forecast (``ForecastModel(adaptive_step=True)``'s pieces, #1562).

A small idealised forecast (a ridge under a sheared flow, WRF's specified boundaries, cold start) in which the
adaptive clock (:class:`woof.da.var.nlmodel4d.AdaptiveSteps`) chooses every step from the CFL that
``dycore.step`` measured, then the window on those steps. The parts have their own tests with made-up CFLs and
made-up steps (test_var_nlmodel4d, test_grad_wrfplus_spec_step, test_var_window4d); this one joins them, which
only the WRFDA lanes, run by hand, did before."""

import pytest

from _grad_backends import BACKENDS
from test_grad_wrfplus_spec_step import _run


@pytest.mark.parametrize("backend", [b for b in BACKENDS if b.values[0] not in ("mlx", "mlx64")])  # the window is binary64
def test_adaptive_forecast_and_its_window(backend, tmp_path):
    """- The CFL chooses unequal steps and every slot is a step's end.
    - The binary32 window on those steps has the forecast's words.
    - A rerun from a perturbed start repeats the steps, though its own CFLs differ.
    - The binary64 window: <TL dx, f> over the slots == <dx, AD f>, and the TL is the derivative of the
      nonlinear run at the window's end with the steps held."""
    out = _run(backend, """
import types
from woof.core.clock import DomainClock, DomainTicks
from woof.da.var import nlmodel4d as N, window4d as w4, transfer4d as t4

SLOT, NSLOTS = 36, 4
T = SLOT * (NSLOTS - 1)
cfg, s0 = build(0, times=(0.0, float(T)), use_adaptive_time_step=True, starting_time_step=6, max_time_step=15,
                min_time_step=3, target_cfl=0.5, target_hcfl=0.45, radt=0.0, cudt_minutes=0.0, run_seconds=float(T))

@dataclasses.dataclass
class Domain:
    run: object
    grid_id: int = 1
    parent_time_step_ratio: int = 1

def forecast(steps, state):
    clock = DomainClock(DomainTicks(1, 0, 1, 600, np.float32(6), 100 * T, None, None, None, None, None, None, None,
                                    lbc_interval_ticks=100 * T), 100, 100 * T)
    steps.driver(Domain(cfg), cfg, state, clock)
    k, own = 0, []
    while not steps.finished:
        c = steps.next(k)
        clock.prepare_step()
        D.step(state, c)
        own.append([float(x) for x in D.take_wrf_cfl(1)] if steps._read is not None else None)
        clock.advance()
        k += 1
        steps.done(k)
    return own

steps = N.AdaptiveSteps(SLOT, NSLOTS)
forecast(steps, s0)
dts, first = [float(c.dt) for c in steps.configs], list(steps.slot_steps)
out["dts"], out["slots"], out["cfls"] = dts, first, [list(c) for c in steps.cfls]

_, s = build(0, times=(0.0, float(T)))
y1, y0 = W.Window(s, cfg, len(dts), dtype=np.float32, configs=steps.configs).forward(), M.run_state(s0, cfg, np.float32)
out["words"] = {n: int((y1[n] != y0[n]).sum()) for n in ("u", "v", "w", "thp", "mup", "php", "p")}

_, s = build(0, times=(0.0, float(T)))
s.u += cp.float32(3.0)
steps.replay()
own = forecast(steps, s)
out["repeats"] = [float(c.dt) for c in steps.configs] == dts and list(steps.slot_steps) == first
out["own"] = own

_, s = build(0, times=(0.0, float(T)))
win = W.Window(s, cfg, len(dts), configs=steps.configs)
model = w4.WindowModel(win, None, slot_steps=first)
rng = np.random.default_rng(3)
names = dict(u_2="u", v_2="v", w_2="w", t_2="thp", mu_2="mup", p="p", ph_2="php", qv=None)
def state():
    g = {}
    for k, n in names.items():
        a = np.asarray(cp.asnumpy(win._start[n if n else "thp"])).astype(np.float64).T
        g[k] = np.zeros(a.shape) if k in ("ph_2", "qv") else 1e-3 * np.abs(a).max() * rng.standard_normal(a.shape)
    return g
g0, f = state(), [state() for _ in range(NSLOTS)]
for x in f:   # WRFDA's start has no PH perturbation, the later slots have
    x["ph_2"] = rng.standard_normal(x["ph_2"].shape)
gs, a = model.tl(g0, NSLOTS), model.ad(f)
l = sum(float(np.vdot(g[k], x[k])) for g, x in zip(gs, f) for k in t4.TL_KEYS)
r = sum(float(np.vdot(g0[k], a[k])) for k in t4.TL_KEYS)
out["dot"], out["lhs"] = abs(l - r) / max(abs(l), abs(r)), l
out["later"] = l - sum(float(np.vdot(gs[0][k], f[0][k])) for k in t4.TL_KEYS)

base = {n: win._start[n].copy() for n in win.inputs}
dx = {n: cp.asarray(rng.standard_normal(base[n].shape)) * scale(base, n) for n in win.inputs}
x, d = win.forward(base), win.tl(dx)[len(dts)]
out["fd"] = []
for eps in (1e-1, 1e-3, 1e-5):
    y = win.forward({n: base[n] + eps * dx[n] for n in win.inputs})
    out["fd"].append(K.norm([y[n] - x[n] - eps * d[n] for n in win.inputs]) / (eps * K.norm([d[n] for n in win.inputs])))
""", tmp_path)
    assert len(set(out["dts"])) > 1 and sum(out["dts"]) == pytest.approx(108.0)
    ends = [sum(out["dts"][:k]) for k in out["slots"]]
    assert ends == pytest.approx([0.0, 36.0, 72.0, 108.0])
    # shortened by the CFL that was read before it, not by a slot's end (which halves the last two steps)
    cut = [k for k in range(1, len(out["dts"])) if out["dts"][k] < out["dts"][k - 1]
           and (out["cfls"][k][0] > 0.5 or out["cfls"][k][1] > 0.45) and not {k + 1, k + 2} & set(out["slots"])]
    assert cut, (out["dts"], out["cfls"])
    ends = [sum(out["dts"][:k]) for k in out["slots"]]
    assert ends == pytest.approx([0.0, 36.0, 72.0, 108.0])
    # shortened by the CFL, not only by a slot's end
    assert any(b < a and k + 1 not in out["slots"] for k, (a, b) in enumerate(zip(out["dts"], out["dts"][1:]), 1))
    assert sum(out["words"].values()) == 0, out["words"]
    assert out["repeats"] and len(out["own"]) == len(out["dts"])
    assert out["own"][:-1] != out["cfls"][1:]   # read after each step, the clock's before it
    assert out["dot"] < 1e-12 and abs(out["later"]) > 1e-6 * abs(out["lhs"])
    assert min(out["fd"]) < 1e-5 and out["fd"][0] < 0.5, out["fd"]
