"""Hex 3D-Var: MPAS-JEDI's incremental 3D-Var (OOPS ``Variational`` with ``DRPCG``) on the hex mesh.

One outer loop, as OOPS 1.13.0 runs it for ``cost type: 3D-Var`` with ``algorithm: DRPCG``
(``CostFunction::evaluate``, ``CostJo``, ``CostJbTotal``, ``DRMinimizer::doMinimize``,
``DRPCGMinimizer::solve``):

1. the nonlinear cost at the current state x: ``Jo = 0.5 (H(x) - y)^T R^-1 (H(x) - y)`` per obs
   space (:class:`~woof.hex.var.obs.HexObsTerm` about x; R diagonal, R^-1 = 1 / (err * err)) and,
   after the first loop, ``Jb = 0.5 (x - xb)^T B^-1 (x - xb)`` with SABER's GMRESR B^-1 (what
   MPAS-JEDI prints as the nonlinear Jb; it does not enter the minimisation);
2. ``rhs = -(H^T R^-1 (H(x) - y) + gradJb)``, then DRPCG (:func:`woof.da.var.minimise.minimise_drpcg`)
   with B (:class:`~woof.hex.var.bmatrix.HexB`) and ``H^T R^-1 H`` linearised about x, from the
   quadratic Jb ``costJ0Jb`` the previous loops left;
3. ``gradJb += dxh``, ``costJ0Jb += 0.5 dx.dxh + sum over earlier loops of dx.dxh_j``, and x is
   updated by MPAS-JEDI's ``add_incr`` (:func:`add_increment_state`).

After the last loop the nonlinear cost is evaluated once more at the analysis.

:func:`add_increment_state` is ``mpas_state_mod`` ``add_incr`` on a JEDI state (unlike
:func:`.varchange.add_increment`, which starts from MPAS fields): the humidity cut, the linearised
hydrostatic balance about the state's own T, qv, ps and p, then T, sh, winds and ps incremented as
they are (T is not re-derived from theta), sh made non-negative, qv = q_to_w(sh), pressure_p =
p - pressure_base and the edge wind incremented with ``uv_cell_to_edges``.  It also carries the
MPAS fields the analysis file holds.

Ported from OOPS 1.13.0 (Apache-2.0) and MPAS-JEDI 4.0.1 (Apache-2.0); see
``licenses/LICENSE-JCSDA-OOPS-UFO-IODA-Apache-2.0.txt`` and ``licenses/LICENSE-MPAS-JEDI-Apache-2.0.txt``.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

from woof.da.var.minimise import DRPCGResult, minimise_drpcg

from . import varchange as vc
from .bmatrix import HexB, Packer
from .fulltl import check_linearisation
from .geometry import HexVarGeometry
from .obs import HexObsTerm, ObsSpaceConfig
from .psichi import uv_cell_to_edges

#: the MPAS fields the analysis carries (MPAS-JEDI's ``analysis`` stream, minus hydrometeors)
ANALYSIS_FIELDS = ("theta", "rho", "qv", "u", "pressure_p", "surface_pressure", "uReconstructZonal",
                   "uReconstructMeridional")
#: MPAS fields a background must provide
BACKGROUND_FIELDS = ("theta", "qv", "pressure_p", "pressure_base", "rho", "surface_pressure", "uReconstructZonal",
                     "uReconstructMeridional", "u")


class ThreeDVarRefusal(ValueError):
    """A 3D-Var set-up this driver does not run."""


def state_from_background(fields: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """MPAS fields -> the JEDI state (analysis and model-thermodynamic variables, the 10 m winds
    when present) plus the MPAS fields the update rewrites (``mpas:`` prefixed)."""

    from .geovals import state_from_mpas

    missing = [n for n in BACKGROUND_FIELDS if n not in fields]
    if missing:
        raise ThreeDVarRefusal(f"the background lacks {missing}")
    state = state_from_mpas(fields)
    for name in ("u", "pressure_base", "pressure_p", *vc.HYDROMETEORS):
        if name in fields:
            state["mpas:" + name] = np.asarray(fields[name], dtype=np.float64)
    return state


def add_increment_state(geom: HexVarGeometry, state: Mapping[str, np.ndarray], dx: Mapping[str, np.ndarray], *,
                        mode: str = "correct") -> dict[str, np.ndarray]:
    """MPAS-JEDI ``add_incr`` on a JEDI state (see the module docstring); returns the new state."""

    vc._mode(mode)
    if geom.zgrid is None:
        raise ThreeDVarRefusal("add_incr integrates hydrostatically and needs the geometry's zgrid")
    s = {k: np.asarray(v, dtype=np.float64) for k, v in state.items()}
    t, p = s[vc.T], s[vc.P]

    def get(name: str) -> np.ndarray:
        if name in dx:
            return np.asarray(dx[name], dtype=np.float64)
        return np.zeros(t.shape[0]) if name in vc.SURFACE else np.zeros_like(t)

    dt, dps, du, dv = get(vc.T), get(vc.PS), get(vc.UZ), get(vc.UM)
    dsh = get(vc.SH).copy()
    cut = np.zeros(t.shape, dtype=bool)
    cut[:, vc.SH_CUT_LEVEL:] = True
    dsh[cut & (p <= vc.SH_CUT_PRESSURE)] = 0.0
    dqv = vc.q_to_w_tl(dsh, s[vc.SH])
    balance = vc.HydrostaticBalance(geom.zgrid, t, s[vc.QV], s[vc.PS], p)
    dp, drho, dth = balance.tl(dt, dqv, dps)
    out = dict(s)
    out[vc.P] = p + dp
    out[vc.RHO] = s[vc.RHO] + drho
    out[vc.TH] = s[vc.TH] + dth
    out[vc.T] = t + dt
    out[vc.SH] = np.maximum(0.0, s[vc.SH] + dsh)
    out[vc.PS] = s[vc.PS] + dps
    out[vc.UZ] = s[vc.UZ] + du
    out[vc.UM] = s[vc.UM] + dv
    out[vc.QV] = vc.q_to_w(out[vc.SH])
    if mode == "exact":
        for name in vc.HYDROMETEORS:
            if "mpas:" + name in s:
                out["mpas:" + name] = np.maximum(0.0, s["mpas:" + name])
    if "mpas:pressure_base" in s:
        out["mpas:pressure_p"] = out[vc.P] - s["mpas:pressure_base"]
    elif "mpas:pressure_p" in s:
        raise ThreeDVarRefusal("the state carries pressure_p without pressure_base, so it cannot be updated")
    if "mpas:u" in s:
        out["mpas:u"] = s["mpas:u"] + uv_cell_to_edges(geom, du, dv)
    return out


def analysis_fields(state: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """The MPAS fields of a state (what :func:`.increment_io.write_analysis` writes)."""

    out = {"theta": state[vc.TH], "rho": state[vc.RHO], "qv": state[vc.QV], "surface_pressure": state[vc.PS],
           "uReconstructZonal": state[vc.UZ], "uReconstructMeridional": state[vc.UM]}
    for name in ("u", "pressure_p", *vc.HYDROMETEORS):
        if "mpas:" + name in state:
            out[name] = state["mpas:" + name]
    return out


@dataclass
class Evaluation:
    """The nonlinear cost at one state: Jo and nobs per obs space, Jb (GMRESR B^-1) and J."""

    jo: dict[str, float]
    nobs: dict[str, int]
    jb: float
    j: float


@dataclass
class OuterLoop:
    evaluation: Evaluation
    j0jb: float
    solve: DRPCGResult
    dx: dict[str, np.ndarray]


@dataclass
class ThreeDVarResult:
    loops: list[OuterLoop] = field(default_factory=list)
    final: Evaluation | None = None
    state: dict[str, np.ndarray] | None = None
    qc: list | None = None   # each obs space's final QC state (None without filters)

    def increments(self) -> list[dict[str, np.ndarray]]:
        return [lp.dx for lp in self.loops]


def _b_parts(B):
    """B and the covariances it wraps (TimeDuplicatedB's B, HybridB's components)."""
    out = [B]
    if hasattr(B, "B"):
        out += _b_parts(B.B)
    for c in getattr(B, "components", ()):
        out += _b_parts(c[1] if isinstance(c, tuple) else c)
    return out


class HexThreeDVar:
    """Incremental 3D-Var on a hex (MPAS) mesh with a :class:`~woof.hex.var.bmatrix.HexB`.

    ``spaces`` are the obs spaces (:class:`~woof.hex.var.obs.ObsSpaceConfig`); ``mode`` is the
    UFO/varchange mode (``exact`` for MPAS-JEDI word parity, ``correct`` by default).  An obs
    space's ``filters`` run at every nonlinear evaluation (outer loop k is UFO's iteration k, the
    final evaluation iteration ``len(ninner)``) on QC flags and errors kept over the loops; without
    filters every observation with a value, an error and an H(x) enters Jo.  ``linearisation`` is
    ``"ufo"`` (UFO's linear operators, MPAS-JEDI's) or ``"full"`` (opt-in, :mod:`.fulltl`).
    """

    def __init__(self, geom: HexVarGeometry, background: Mapping[str, np.ndarray], B: HexB,
                 spaces: Sequence[ObsSpaceConfig], *, mode: str = "correct",
                 variables: Sequence[str] = vc.ANALYSIS_VARIABLES, linearisation: str = "ufo") -> None:
        self.geom = geom
        self.linearisation = check_linearisation(linearisation)
        self.xb = state_from_background(background) if "theta" in background else dict(background)
        self.B = B
        self.spaces = list(spaces)
        self.mode = mode
        self.variables = tuple(variables)
        if tuple(B.variables) != self.variables:
            raise ThreeDVarRefusal(f"B covers {B.variables}, the analysis variables are {self.variables}")
        for b in _b_parts(B):
            if getattr(b, "mode", mode) != mode:
                raise ThreeDVarRefusal(f"the run's mode is {mode!r} but its {type(b).__name__} is mode={b.mode!r}: "
                                       f"build the B with mode={mode!r}")
        n, nlev = geom.n_cells, geom.n_levels
        like = {v: np.zeros(n if vc.is_surface(v) else (n, nlev)) for v in self.variables}
        self.packer = Packer(like, self.variables)
        self._qc: list | None = None

    # -----------------------------------------------------------------------------------------
    def _obs(self, state: Mapping[str, np.ndarray], iteration: int = 0) -> tuple[HexObsTerm, np.ndarray, np.ndarray]:
        # the obs spaces' QC states persist over the outer loops, as ``oops::Observer``'s do
        term = HexObsTerm(self.geom, self._about(state, iteration), self.spaces, mode=self.mode,
                          analysis_variables=self.variables, qc=self._qc, iteration=iteration,
                          linearisation=self.linearisation)
        self._qc = term.qc_states
        invvar = np.where(term.mask, 1.0 / (term.err * term.err), 0.0)
        ydep = np.where(term.mask, -term.d, 0.0)  # H(x) - y
        return term, invvar, ydep

    def _about(self, state: Mapping[str, np.ndarray], iteration: int):
        """What outer loop ``iteration``'s obs term is built about: the state (FGAT: a trajectory)."""

        return state

    def _add_increment(self, state: Mapping[str, np.ndarray], dx: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        return add_increment_state(self.geom, state, dx, mode=self.mode)

    def _jb_nonlinear(self, state: Mapping[str, np.ndarray]) -> float:
        dx_fg = {v: state[v] - self.xb[v] for v in self.variables}
        g = self.B.inverse_multiply(dx_fg)
        return 0.5 * float(np.dot(self.packer.pack(dx_fg), self.packer.pack(g)))

    def evaluate(self, state: Mapping[str, np.ndarray], *, first: bool = False,
                 term: tuple | None = None) -> Evaluation:
        # Without ``term`` this runs the obs filters again as iteration 0 on the carried QC state, so
        # an iteration-0 ``inflate error`` would compound: pass the term ``run`` built instead.
        t, invvar, ydep = term or self._obs(state)
        jo, nobs = {}, {}
        for k, s, a, b in zip(t.names, t.spaces, t.offsets[:-1], t.offsets[1:]):
            if s.huber:
                jo[k] = s.jo_nonlinear()
            else:
                g = ydep[a:b] * invvar[a:b]
                jo[k] = 0.5 * float(np.dot(ydep[a:b], g))
            nobs[k] = int(t.mask[a:b].sum())
        jb = 0.0 if first else self._jb_nonlinear(state)
        return Evaluation(jo, nobs, jb, jb + sum(jo.values()))

    def _outer_loop_done(self, k: int, loop: OuterLoop, after: Evaluation, log: Callable[[str], None] | None) -> None:
        """Called when outer loop ``k`` (from 1) has its nonlinear cost ``after``."""

    def run(self, ninner: Sequence[int] = (10, 10), *, tolerance: float | Sequence[float] = 1.0e-10,
            log: Callable[[str], None] | None = None) -> ThreeDVarResult:
        if np.ndim(tolerance) and len(tolerance) != len(ninner):
            raise ThreeDVarRefusal(f"{len(ninner)} outer loops, {len(tolerance)} tolerances")
        pk = self.packer
        res = ThreeDVarResult()
        state = dict(self.xb)
        self._qc = None
        grad_jb = np.zeros(pk.size)
        cost_j0jb = 0.0
        dxh_prev: list[np.ndarray] = []

        def B(v: np.ndarray) -> np.ndarray:
            return pk.pack(self.B.multiply(pk.unpack(v)))

        for k, n_in in enumerate(ninner):
            obs = self._obs(state, k)
            term, invvar, ydep = obs
            ev = self.evaluate(state, first=(k == 0), term=obs)
            if k:
                self._outer_loop_done(k, res.loops[-1], ev, log)
            grad_fg = ydep * invvar
            rhs = -(pk.pack(term.ad(grad_fg)) + grad_jb)

            def HtRinvH(v: np.ndarray, term=term, invvar=invvar) -> np.ndarray:
                return pk.pack(term.ad(term.tl(pk.unpack(v)) * invvar))

            tol = tolerance[k] if np.ndim(tolerance) else tolerance
            # the quadratic model's Jo at dx = 0 (with Huber VarQC, the reweighted one)
            jojc = sum(ev.jo.values()) if not any(s.huber for s in term.spaces) else \
                0.5 * float(np.dot(ydep, ydep * invvar))
            r = minimise_drpcg(B, HtRinvH, rhs, grad_jb, cost_j0jb, jojc, maxiter=int(n_in), tolerance=float(tol))
            if log is not None:
                log(f"outer loop {k + 1}: J = {ev.j!r} (Jb = {ev.jb!r}, Jo = {jojc!r}); quadratic J "
                    + " ".join(repr(float(c)) for c in r.cost))
            grad_jb = grad_jb + r.dxh
            cost_j0jb += 0.5 * float(np.dot(r.dx, r.dxh))
            for prev in dxh_prev:
                cost_j0jb += float(np.dot(r.dx, prev))
            dxh_prev.append(r.dxh)
            dx = pk.unpack(r.dx)
            res.loops.append(OuterLoop(ev, cost_j0jb, r, dx))
            state = self._add_increment(state, dx)
        res.final = self.evaluate(state, term=self._obs(state, len(ninner)))
        if res.loops:
            self._outer_loop_done(len(res.loops), res.loops[-1], res.final, log)
        res.state = state
        res.qc = self._qc
        if log is not None:
            f = res.final
            log(f"final: J = {f.j!r} (Jb = {f.jb!r}, Jo = {sum(f.jo.values())!r})")
        return res
