"""The 4D.6.A1 gate (docs/dev/WRFDA-4DVAR-PLAN.md, "4D.6.A1"): a 4D-Var OSSE
whose trajectory is a full-physics, moist, terrain-following, specified,
Lambert forecast, run as a child process by
tests/test_var_window_fullphys.py.

``python tests/_var4d_fullphys.py LANE_DIR WORK_DIR`` takes the WRFDA 4D-Var
tutorial case (2008-02-05 12Z, 90x60x41, Lambert, ``time_step`` 360 s; the L0
lane's run directory, ``tools/wrfda_oracle/run_4dvar.sh l0``) and swaps its
namelist to a convective forecast's options (:data:`OPTIONS`): Thompson
microphysics (qv, qc, qr, qi, qs, qg), the MYNN PBL and surface layer, no
cumulus, ``diff_opt 2`` / ``km_opt 4``, ``diff_6th_opt 2`` with
``diff_6th_slopeopt``, ``zadvect_implicit``.  woof's nonlinear forecast with
that physics is the window's trajectory (``Window(physics="wrfplus")``,
``Window.forward(trajectory=...)``), as WRFDA 4.8.1 linearises about
WRFPLUS's nonlinear run with ``mp_physics_ad``, PBL / cumulus 98 and no
radiation or surface layer in the TL and AD.

The OSSE: the control is ``theta'`` at the window start (``SIGMA_B`` K per
unit); the observations are ``theta`` at :data:`NOBS` points in each of
:data:`NSLOTS` slots, from the same forecast started from the background
plus a 2 K warm bubble.  Two outer loops, each rerunning the full-physics
forecast from the analysis.

Prints ``RESULT {json}``: the window's dot products (every input and the
boundary tables; WindowModel's WRFDA-named transfer), the gradient's Taylor
test, each loop's J and the nonlinear J after each loop, the TL against
finite differences of the window's own nonlinear step (the simplified
physics) and of the full-physics forecast, and the step's wall time.
"""

from __future__ import annotations

import json
import re
import sys
import time
import types
from pathlib import Path

import numpy as np

import woof  # noqa: F401  (installs the backend's cupy)
import cupy as cp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tests._var4d_l0_case import GENERATION, _first_interval, forecast, prepare_case, xland_of  # noqa: E402
from woof.da.var import transfer4d as t4  # noqa: E402
from woof.da.var import window4d as w4  # noqa: E402
from woof.da.var.cost import VarCost, check_gradient  # noqa: E402
from woof.da.var.outer4d import Trajectory, outer_loops  # noqa: E402
from woof.grad.wrfplus import _checks as K  # noqa: E402
from woof.grad.wrfplus import model as M  # noqa: E402
from woof.grad.wrfplus import window as W  # noqa: E402

#: The namelist the forecast runs: (group, key, value).
OPTIONS = (("physics", "mp_physics", 8), ("physics", "bl_pbl_physics", 5),
           ("physics", "sf_sfclay_physics", 5), ("physics", "cu_physics", 0),
           ("physics", "mp_zero_out", 2),
           ("dynamics", "diff_opt", 2), ("dynamics", "km_opt", 4),
           ("dynamics", "diff_6th_opt", 2), ("dynamics", "diff_6th_slopeopt", 1),
           ("dynamics", "diff_6th_factor", 0.12), ("dynamics", "zadvect_implicit", 1))
SPS, NSLOTS = 3, 3
NSTEPS = SPS * (NSLOTS - 1)
SIGMA_B, SIGMA_O, NOBS = 0.5, 0.2, 60


def case_namelist(text: str) -> str:
    """The lane's namelist with :data:`OPTIONS` (each key's old line dropped,
    the new one first in its group)."""
    keys = {k for _, k, _ in OPTIONS}
    out = []
    for line in text.splitlines():
        m = re.match(r"\s*(\w+)\s*=", line)
        if m and m.group(1).lower() in keys:
            continue
        out.append(line)
        g = line.strip().lower()
        for group, k, v in OPTIONS:
            if g == "&" + group:
                out.append(f" {k} = {v},")
    return "\n".join(out) + "\n"


class Forecast:
    """woof's full-physics forecast of the prepared case and the window built
    on its first run."""

    def __init__(self, case_dir: Path, work: Path):
        from woof.ingest.lateral_bc import attach_lateral_boundaries
        from woof.ingest.wrfinput import restore_domain_state
        from woof.wrfinput_door import resolve_wrfinput_run
        from woof.wrfinput_forecast import prepare_wrf_run

        run = resolve_wrfinput_run(Path(case_dir), scheme_selectors={"mu_relax_generation": GENERATION,
                                                                       "diffusion_generation": GENERATION})
        self.inputs = prepare_wrf_run(run, Path(work), run_seconds=21600)
        self.cfg = self.inputs.experiment.root.run
        self.wstate = restore_domain_state(self.inputs.domains[0].restored, self.cfg)
        attach_lateral_boundaries(self.wstate, _first_interval(self.inputs.boundaries))
        self.win = None
        self.seconds = []

    def run(self, dtheta=None) -> list:
        """The forecast from the start plus ``dtheta`` (the window's
        ``(k, j, i)`` theta), every state as a window trajectory entry."""
        states = []

        def on_step(k, state):
            if k == 0:
                if dtheta is not None:
                    state.thp[...] += cp.asarray(dtheta, dtype=state.thp.dtype)
                if self.win is None:
                    self.wstate.physics = types.SimpleNamespace(
                        fields={"xland": cp.asarray(xland_of(state)).copy()})
                    self.win = W.Window(self.wstate, self.cfg, NSTEPS, dtype=np.float64, physics="wrfplus")
            x = self.win.trajectory_state(state, self.cfg)
            if k == 0:   # WRFPLUS's start: the mu halo is the edge row
                x[M.HALO][...] = x["mup"]
            states.append(x)

        forecast(self.inputs, NSTEPS, on_step)
        return states


def main(lane: Path, work: Path) -> dict:
    import netCDF4

    case = prepare_case(lane, work / "case")
    (case / "namelist.input").write_text(case_namelist((case / "namelist.input").read_text()))
    # the first guess's physics attributes follow the namelist (woof's door
    # refuses a wrfinput whose producing namelist disagrees); its moist
    # fields are WSM3's, and Thompson's ice and numbers start at zero
    with netCDF4.Dataset(case / "wrfinput_d01", "a") as d:
        for _, k, v in OPTIONS:
            if k.upper() in d.ncattrs() and isinstance(v, int):
                d.setncattr(k.upper(), np.int32(v))
        q = d.variables["QCLOUD"]
        for name, units in (("QICE", "kg kg-1"), ("QSNOW", "kg kg-1"), ("QGRAUP", "kg kg-1"),
                            ("QNICE", "  kg(-1)"), ("QNRAIN", "  kg(-1)")):
            if name not in d.variables:
                v = d.createVariable(name, q.dtype, q.dimensions)
                v.setncatts({a: q.getncattr(a) for a in q.ncattrs()})
                v.units, v.description = units, name
                v[:] = 0
    fc = Forecast(case, work / "prepared")
    background = fc.run()
    win = fc.win
    nz, ny, nx = win._start["thp"].shape
    species = [n for n in M.WRFPLUS_SPECIES if n in win.inputs]

    rng = np.random.default_rng(11)
    kk, jj, ii = np.meshgrid(np.arange(nz), np.arange(ny), np.arange(nx), indexing="ij")
    bubble = 2.0 * np.exp(-(((ii - nx / 2) / 6.0) ** 2 + ((jj - ny / 2) / 6.0) ** 2 + ((kk - 6) / 4.0) ** 2))
    idx = np.sort(rng.choice(nx * ny * nz, size=NOBS, replace=False))

    def theta(states, n):   # the window's (k, j, i), flattened
        return cp.asnumpy(states[n * SPS]["thp"]).ravel()

    truth = fc.run(bubble)
    y_obs = np.concatenate([theta(truth, n)[idx] for n in range(NSLOTS)])

    def jo_nl(states):
        d = y_obs - np.concatenate([theta(states, n)[idx] for n in range(NSLOTS)])
        return 0.5 * float(np.sum((d / SIGMA_O) ** 2)), d

    win.forward(trajectory=background)
    model = w4.WindowModel(win, SPS)
    shapes = {k: tuple(win._start[w].shape)[::-1] for k, w in
              (("u_2", "u"), ("v_2", "v"), ("w_2", "w"), ("ph_2", "php"), ("t_2", "thp"), ("qv", "qv"),
               ("p", "p_pert"), ("mu_2", "mup"))}

    # the window's dot product on the full-physics trajectory: every input
    # (each species) and the boundary tables, and the step's time
    def rnd(names, seed):
        r = np.random.default_rng(seed)
        out = {}
        for n in names:
            a = win._start[n]
            out[n] = cp.asarray(r.standard_normal(a.shape)) * (1e-3 * float(cp.abs(a).max()) + 1e-12)
        return out

    names = win.inputs + win.params
    p, q = rnd(names, 1), rnd(win.inputs, 2)
    def sync():
        try:
            cp.cuda.Device().synchronize()
        except AttributeError:   # the host facade runs synchronously
            pass

    sync()
    t0 = time.perf_counter()
    r = win.tl(p)[win.nsteps]
    sync()
    t_tl = (time.perf_counter() - t0) / win.nsteps
    t0 = time.perf_counter()
    a = win.ad(q)
    sync()
    t_ad = (time.perf_counter() - t0) / win.nsteps
    lhs = sum(float(cp.sum(r[n] * q[n])) for n in win.inputs)
    rhs = sum(float(cp.sum(p[n] * a[n])) for n in names)
    window_dot = {"lhs": lhs, "rhs": rhs, "rel": abs(lhs - rhs) / abs(lhs)}
    print("WINDOW_DOT " + json.dumps(dict(window_dot, tl_s=t_tl, ad_s=t_ad)), flush=True)

    class U:
        precision = "reference"
        dtype = np.float64
        cv_mz = (nz, 0, 0, 0, 0)
        cv_size = nx * ny * nz

        def apply(self, cv):
            return {"xa": {"t": SIGMA_B * np.asarray(cv, dtype=np.float64).reshape(nz, ny, nx)}}

        def adjoint(self, xa):
            return {"cv": SIGMA_B * np.asarray(xa["t"], dtype=np.float64).ravel()}

    U.nx, U.ny, U.nz = nx, ny, nz

    class PointTerm:
        def __init__(self, d):
            self.m = idx.size
            self.d = np.asarray(d, dtype=np.float64)
            self.err = np.full(self.d.size, SIGMA_O)
            self.mask = np.ones(self.d.size, bool)

        def jo_split(self):
            return [("sound", [("t", np.arange(self.d.size))])]

        def tl(self, x):
            g0 = {k: np.zeros(s) for k, s in shapes.items()}
            g0["t_2"] = w4.from_window(x["t"])
            gs = model.tl(g0, NSLOTS)
            return np.concatenate([w4.to_window(g["t_2"]).ravel()[idx] for g in gs])

        def ad(self, y):
            y = np.asarray(y, dtype=np.float64)
            forcings = []
            for n in range(NSLOTS):
                f = {k: np.zeros(s) for k, s in shapes.items()}
                flat = np.zeros(nx * ny * nz)
                np.add.at(flat, idx, y[n * self.m:(n + 1) * self.m])
                f["t_2"] = w4.from_window(flat.reshape(nz, ny, nx))
                forcings.append(f)
            return {"t": w4.to_window(model.ad(forcings)["t_2"])}

    taylor, dots = [], []

    def setup(it, trajectory):
        dth, states = trajectory.slots   # outer_loops relinearises the model from loop 2
        _, d = jo_nl(states)
        cost = VarCost(U(), PointTerm(d))
        taylor.append(check_gradient(cost, rng.uniform(-0.5, 0.5, cost.cv_size), pdx=1e-6, itertest=6))
        g0 = {k: rng.standard_normal(s) for k, s in shapes.items()}
        fs = [{k: rng.standard_normal(s) for k, s in shapes.items()} for _ in range(NSLOTS)]
        lhs = sum(float(np.sum(g[k] * f[k])) for g, f in zip(model.tl(g0, NSLOTS), fs) for k in t4.TL_KEYS)
        ad = model.ad(fs)
        rhs = sum(float(np.sum(g0[k] * ad[k])) for k in t4.TL_KEYS)
        dots.append((lhs, rhs))
        return cost, dth

    def update(it, dth, xhat):
        return dth + SIGMA_B * np.asarray(xhat).reshape(nz, ny, nx)

    def nl_model(it, dth):
        states = fc.run(dth)
        return Trajectory(slots=(dth, states), states=states)

    zero = np.zeros((nz, ny, nx))
    results, cvt, final, _ = outer_loops(setup, update, Trajectory(slots=(zero, background), states=background),
                                         max_ext_its=2, nl_model=nl_model, model=model, ntmax=40, eps=1e-3)
    jo_b, _ = jo_nl(background)
    cv1, cvt = np.asarray(results[0].xhat), np.asarray(cvt)
    jo_1, _ = jo_nl(fc.run(update(1, zero, cv1)))
    jo_2, _ = jo_nl(fc.run(final))
    j_nl = [jo_b, 0.5 * float(cv1 @ cv1) + jo_1, 0.5 * float(cvt @ cvt) + jo_2]

    # TL against finite differences: of the full-physics forecast about the
    # background (the TL's simplified physics against the forecast's own), and
    # of the window's own nonlinear run (its step; the derivative it is)
    dt = rng.standard_normal((nz, ny, nx)) * (bubble > 0.05)
    win.forward(trajectory=background)
    tl = [w4.to_window(g["t_2"]) for g in model.tl({**{k: np.zeros(s) for k, s in shapes.items()},
                                                     "t_2": w4.from_window(dt)}, NSLOTS)]
    eps = 1e-2
    pert = fc.run(eps * dt)
    # relative to the full-physics response itself: below 1 is a better
    # prediction than none (zero)
    fd = [(theta(pert, n) - theta(background, n)) / eps for n in range(1, NSLOTS)]
    fd_full = [float(np.linalg.norm(fd[n - 1] - tl[n].ravel()) / np.linalg.norm(fd[n - 1]))
               for n in range(1, NSLOTS)]
    x0 = {n: background[0][n] for n in win.inputs}
    dx = {n: cp.zeros_like(x0[n]) for n in win.inputs}
    dx["thp"] = cp.asarray(dt)
    win.forward(x0)
    tl_end = win.tl(dx)[win.nsteps]
    base_end = win.forward(x0)
    fd_own = []
    for e in (1e-2, 1e-4, 1e-6):
        end = win.forward({n: x0[n] + e * dx[n] for n in win.inputs})
        num = sum(float(cp.sum(((end[n] - base_end[n]) / e - tl_end[n]) ** 2)) for n in ("u", "v", "thp", "qv"))
        den = sum(float(cp.sum(tl_end[n] ** 2)) for n in ("u", "v", "thp", "qv"))
        fd_own.append([e, (num / den) ** 0.5])
    return dict(species=species, shape=[nz, ny, nx], options={k: v for _, k, v in OPTIONS},
                window_dot=window_dot, dots=dots, taylor=[[t["digits"], t["best"]] for t in taylor],
                j=[[r.j[0], r.j_final, r.iterations] for r in results], j_nl=j_nl,
                fd_full=fd_full, fd_own=fd_own, seconds_tl_step=t_tl, seconds_ad_step=t_ad)


if __name__ == "__main__":
    res = main(Path(sys.argv[1]), Path(sys.argv[2]))
    print("RESULT " + json.dumps(res))
