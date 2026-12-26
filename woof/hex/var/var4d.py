"""Hex 4D-Var: strong-constraint incremental 4D-Var through hex's dry dynamical core (opt-in).

The control is the analysis increment at the window's start.  Each outer loop runs the core from the current
start state over the slots (:meth:`~woof.hex.var.window.HexWindowModel.run`), compares every observation with
its slot's state, and minimises the quadratic cost whose linear operator is that run's tangent linear and
adjoint (:class:`~woof.hex.var.fourd.HexFourDObsTerm`); ``add_incr`` then updates the start state, and the
last evaluation is a last run.  B, DRPCG, the Jb bookkeeping, filters and VarQC are
:class:`~woof.hex.var.threedvar.HexThreeDVar`'s.

H(x) reads each slot through the core's own prognostics (equation of state, reconstructed cell winds, the
physics interface's ground pressure), at the window's start too, so J is one function of the start state and
its gradient is the adjoint's.  ``linearisation="full"`` (:mod:`.fulltl`) makes the inner loops' operator the
derivative of that J; the default keeps UFO's held linear operators, as every other cost type does.

Operators that read 2 m, 10 m or skin fields (scaled 10 m winds, ``RdaSurface`` with them) are refused: the core
does not forecast those.  Limits: CUDA, closed meshes, dry dynamics and transport (no physics in the window's forecast, so its slots
are not the forecast's), no digital filter or model-error term.  MPAS-JEDI has no tangent-linear MPAS, so
there is no external reference: ``mode="exact"`` is refused, and dot products, gradient checks and twin
experiments are the gates.
"""
from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence

import numpy as np

from . import geovals as gvm
from . import varchange as vc
from .fourd import FourDRefusal, HexFourDObsTerm
from .filters import ObsFilters
from .fulltl import HELD
from .geometry import HexVarGeometry
from .threedvar import HexThreeDVar, analysis_fields, state_from_background
from .ufo import make_operator

#: GeoVaLs of fields the core does not forecast: every slot would hold the window start's (the land mask may stay)
UNFORECAST = (HELD | {gvm.FACT10}) - {gvm.XLAND}


class OuterLoopRaisedJ(UserWarning):
    """An outer loop of 4D-Var ended with a higher nonlinear cost than it started with."""


def outer_change(loop, after) -> tuple[float, float]:
    """(predicted, actual) change of J over one outer loop: its quadratic model's, and the nonlinear cost's."""

    return float(loop.solve.cost[-1]) - float(loop.solve.cost[0]), after.j - loop.evaluation.j


class HexVar4D(HexThreeDVar):
    """4D-Var over ``model``'s window (a :class:`~woof.hex.var.window.HexWindowModel`).

    ``background`` holds the MPAS fields at the window's start: a 3D-Var background and ``w``."""

    def __init__(self, geom: HexVarGeometry, background: Mapping[str, np.ndarray], B, spaces, *, model,
                 mode: str = "correct", variables: Sequence[str] = vc.ANALYSIS_VARIABLES, **kwargs) -> None:
        if mode != "correct":
            raise FourDRefusal(f"mode {mode!r}: MPAS-JEDI has no tangent-linear MPAS to be exact to")
        if "theta" not in background or "w" not in background:
            raise FourDRefusal("4D-Var starts its forecast from the background's MPAS fields, w included")
        state = state_from_background(background)
        for sp in spaces:
            reads = set(ObsFilters(sp.filters or (), tuple(sp.simulated)).geovars())
            for config in filter(None, (sp.operator, sp.linear_operator)):
                op = make_operator(config, sp.simulated, mode=mode)
                reads |= set(op.geovars) | (set(op.optional_geovars) & set(state))
            if reads & UNFORECAST:
                raise FourDRefusal(f"obs space {sp.obs.name!r}: its operators or filters read {sorted(reads & UNFORECAST)}, "
                                   f"which the window's core does not forecast: later slots would see the start's values")
        super().__init__(geom, state, B, spaces, mode=mode, variables=variables, **kwargs)
        self.model = model
        self.fields = dict(background)
        #: the last run (its ``states`` are the slots' states)
        self.trajectory = None

    def _outer_loop_done(self, k, loop, after, log) -> None:
        predicted, actual = outer_change(loop, after)
        n0, n1 = sum(loop.evaluation.nobs.values()), sum(after.nobs.values())
        counts = "" if n0 == n1 else f" (QC changed the observations used from {n0} to {n1})"
        if log is not None:
            log(f"outer loop {k}: J changed by {actual!r}, predicted {predicted!r}{counts}")
        if actual > 0.0:
            warnings.warn(f"outer loop {k} raised J by {actual:.6g} where its inner loop predicted {predicted:.6g}"
                          f"{counts}: the forecast does not answer to the increment as its tangent linear does. The "
                          "core's monotonic limiter does this to grid-scale humidity increments (docs/var.md: J and "
                          "the monotonic limiter)",
                          OuterLoopRaisedJ, stacklevel=3)

    def _obs(self, state, iteration: int = 0):
        run = self.model.run({**self.fields, **analysis_fields(state)}, state)
        self.trajectory = run
        term = HexFourDObsTerm(self.geom, self.model.slots, run.states, self.spaces, model=run, start=run.start,
                               at_slots=run.at_slots, slot_variables=run.variables, mode=self.mode,
                               analysis_variables=self.variables, qc=self._qc, iteration=iteration,
                               linearisation=self.linearisation)
        self._qc = term.qc_states
        invvar = np.where(term.mask, 1.0 / (term.err * term.err), 0.0)
        ydep = np.where(term.mask, -term.d, 0.0)  # H(x) - y
        return term, invvar, ydep


__all__ = ["HexVar4D", "OuterLoopRaisedJ", "outer_change"]
