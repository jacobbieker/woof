"""FGAT on hex: MPAS-JEDI's 3D-FGAT and 4DFGAT (the identity-linear-model 4D-Var), lane L-id.

Both compare each observation with the background trajectory at its own time ("first guess at the
appropriate time") and differ in where the increment lives.  Ported from OOPS 1.13.0
(Apache-2.0): ``assimilation/CostFctFGAT.h``, ``assimilation/CostFct4DVar.h``,
``generic/IdentityLinearModel.h``, ``base/GetValues.h`` and ``base/GetValueTLADs.h``.

* **Time slots.**  The trajectory holds a state every model step ``tstep`` from the window start
  to its end.  ``GetValues`` gives an observation at time t to the slot k whose sub-window
  ``(t_k - tstep/2, t_k + tstep/2]``, clipped to the window ``(begin, end]``, holds it (nearest
  neighbour in time; ``tstep/2`` in whole seconds, as ``util::Duration``).  An observation in no
  sub-window gets no GeoVaLs, so no H(x).
* **H(x)** is the nonlinear operator on GeoVaLs taken from each observation's slot state; the
  linear operator is linearised about those GeoVaLs.
* **3D-FGAT** (``CostFctFGAT``): the increment is valid at the window midpoint, which must be a
  slot.  Its linear GetValues is one interpolation of all observations, the linear
  ``Model2GeoVars`` taken about the midpoint state.  After the first outer loop's linearisation
  the background and first guess become the midpoint state, so B, Jb and the analysis are at the
  midpoint.  Later outer loops, and the final evaluation, are 3D-Var at the midpoint (OOPS: "3D-FGAT
  can not run multiple outer loops"; it falls back to 3D-Var).
* **4DFGAT** (``CostFct4DVar``, ``linear model: Identity``): the increment is valid at the window
  start and the identity linear model carries it unchanged to every slot; each slot's linear
  ``Model2GeoVars`` is taken about that slot's state.  Every outer loop and the final evaluation
  start from a new nonlinear trajectory of the updated window-start state.  MPAS-JEDI runs MPAS
  for it; here a ``runner`` callable gives it.  Without one, the trajectory after the first loop
  is each slot background with every outer loop's increment added by ``add_incr`` (the identity
  linear model's nonlinear counterpart, a woof choice that MPAS-JEDI does not offer; the first
  loop is exact either way).

``linearisation="full"`` (opt-in, :mod:`.fulltl`) replaces these held linear operators, in both kinds,
by the derivative of each observation's nonlinear H(x) about its own slot's state.  The loops keep
OOPS's order (3D-FGAT is 3D-Var at the midpoint after the first).

Nothing here changes 3D-Var: :class:`~woof.hex.var.threedvar.HexThreeDVar` builds its obs term
about one state as before.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from .fulltl import FullLinearGetValues
from .geometry import HexVarGeometry
from .geovals import LinearGetValues, get_values
from .interp import MISSING, BarycentricInterpolator
from .ioda import ObsSpace, _seconds
from .threedvar import HexThreeDVar, ThreeDVarRefusal, add_increment_state, state_from_background

KINDS = ("3dfgat", "4dfgat")


class FgatRefusal(ThreeDVarRefusal):
    """An FGAT set-up this driver does not run."""


@dataclass(frozen=True)
class Slots:
    """The window ``(begin, end]`` (seconds since 1970) and the model step ``tstep`` (seconds)."""

    begin: int
    end: int
    tstep: int

    @classmethod
    def make(cls, begin, end, tstep: float) -> Slots:
        def sec(t) -> int:
            return int(t) if isinstance(t, (int, np.integer)) else _seconds(t)

        b, e = sec(begin), sec(end)
        if float(tstep) != int(tstep) or int(tstep) <= 0:
            raise FgatRefusal(f"tstep {tstep!r}: a positive whole number of seconds")
        if e <= b:
            raise FgatRefusal("the window's end must come after its begin")
        if (e - b) % int(tstep):
            raise FgatRefusal(f"the window ({e - b} s) is not a whole number of {int(tstep)} s steps")
        return cls(b, e, int(tstep))

    @property
    def times(self) -> np.ndarray:
        """Each slot's valid time: the window start, then every step to the end."""

        return np.arange(self.begin, self.end + 1, self.tstep, dtype=np.int64)

    @property
    def n(self) -> int:
        return int(self.times.size)

    @property
    def midpoint(self) -> int:
        """The midpoint slot's index (3D-FGAT); refuses if the midpoint is not a slot time."""

        mid2 = self.begin + self.end
        if mid2 % 2 or ((mid2 // 2) - self.begin) % self.tstep:
            raise FgatRefusal("3D-FGAT needs a model step at the window midpoint")
        return int(((mid2 // 2) - self.begin) // self.tstep)

    def slot_of(self, times: np.ndarray) -> np.ndarray:
        """Each time's slot index, -1 for none (``TimeWindow::createSubWindow`` then
        ``createTimeMask``: ``lo < t <= hi`` with the sub-window clipped to the window)."""

        t = np.asarray(times, dtype=np.int64)
        half = self.tstep // 2
        out = np.full(t.shape, -1, dtype=np.int64)
        for k, tk in enumerate(self.times):
            lo, hi = max(tk - half, self.begin), min(tk + half, self.end)
            out[(out < 0) & (t > lo) & (t <= hi)] = k
        return out


def _rows(interp: BarycentricInterpolator, rows: np.ndarray) -> BarycentricInterpolator:
    return BarycentricInterpolator(index=interp.index[rows], weight=interp.weight[rows], valid=interp.valid[rows],
                                   n_cells=interp.n_cells)


class SlotLinearGetValues:
    """Linear GetValues of 4DFGAT: each slot's locations through that slot's linear
    ``Model2GeoVars`` (the identity model gives every slot the same increment); ``make`` is that
    change's class."""

    def __init__(self, geom: HexVarGeometry, states: Sequence[Mapping[str, np.ndarray]],
                 interp: BarycentricInterpolator, names, slot: np.ndarray, make=LinearGetValues) -> None:
        self.n = interp.n_locs
        self.parts = []
        for k, state in enumerate(states):
            rows = np.flatnonzero(slot == k)
            if rows.size:
                self.parts.append((rows, make(geom, state, _rows(interp, rows), names)))
        self.empty = make(geom, states[0], _rows(interp, np.zeros(0, dtype=np.int64)), names)

    def tl(self, dx: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        out = {g: np.full((self.n, v.shape[1]), MISSING) for g, v in self.empty.tl(dx).items()}
        for rows, lgv in self.parts:
            for g, v in lgv.tl(dx).items():
                out[g][rows] = v
        return out

    def ad(self, dgv: Mapping[str, np.ndarray], keys) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for rows, lgv in reversed(self.parts):   # OOPS's adjoint runs the slots backwards in time
            for k, v in lgv.ad({g: np.asarray(a)[rows] for g, a in dgv.items()}, keys).items():
                out[k] = out[k] + v if k in out else v
        return out


class Trajectory:
    """The states an FGAT obs term is built about: one per slot, and where its linear GetValues
    is taken (``linear``: a slot index for 3D-FGAT, None for per-slot 4DFGAT)."""

    def __init__(self, slots: Slots, states: Sequence[Mapping[str, np.ndarray]], linear: int | None) -> None:
        if len(states) != slots.n:
            raise FgatRefusal(f"{slots.n} slots ({slots.tstep} s steps), {len(states)} trajectory states")
        self.slots = slots
        self.states = list(states)
        self.linear = linear

    def locate(self, obs: ObsSpace, interp: BarycentricInterpolator) -> tuple[np.ndarray, BarycentricInterpolator]:
        """Each location's slot and the interpolator with slot-less locations made invalid."""

        if obs.times is None:
            raise FgatRefusal(f"obs space {obs.name!r} has no times (read it with ioda.read_obs_space)")
        slot = self.slots.slot_of(obs.times)
        return slot, BarycentricInterpolator(index=interp.index, weight=interp.weight,
                                             valid=interp.valid & (slot >= 0), n_cells=interp.n_cells)

    def get_values(self, geom: HexVarGeometry, interp: BarycentricInterpolator, names, slot: np.ndarray):
        out: dict[str, np.ndarray] = {}
        for k, state in enumerate(self.states):
            rows = np.flatnonzero(slot == k)
            gv = get_values(geom, state, _rows(interp, rows), names)
            for g, v in gv.items():
                if g not in out:
                    out[g] = np.full((interp.n_locs, v.shape[1]), MISSING)
                out[g][rows] = v
        return out

    def linear_get_values(self, geom: HexVarGeometry, interp: BarycentricInterpolator, names, slot: np.ndarray):
        if self.linear is not None:
            return LinearGetValues(geom, self.states[self.linear], interp, names)
        return SlotLinearGetValues(geom, self.states, interp, names, slot)

    def full_linear_get_values(self, geom: HexVarGeometry, interp: BarycentricInterpolator, names, slot: np.ndarray):
        """The full linear form (:mod:`.fulltl`): about each location's own slot, in 3D-FGAT too."""

        return SlotLinearGetValues(geom, self.states, interp, names, slot, FullLinearGetValues)


Runner = Callable[[Mapping[str, np.ndarray], int], Sequence[Mapping[str, np.ndarray]]]


class HexFGAT(HexThreeDVar):
    """3D-FGAT or 4DFGAT on a hex mesh (see the module docstring).

    ``trajectory`` is the background trajectory, one state (MPAS fields or a JEDI state) per slot
    of ``slots``.  For 4DFGAT, ``runner(state, k)`` returns the trajectory from the window-start
    ``state`` for outer loop ``k`` (``k == len(ninner)`` is the final evaluation); without it the
    later trajectories are the slot backgrounds plus the increments (``add_incr``).
    ``background`` is the state B, Jb and the analysis are about (3D-FGAT: at the midpoint,
    4DFGAT: at the window start); by default the trajectory's state there.  It may carry MPAS
    fields a trajectory state lacks (the edge winds ``add_incr`` updates).

    ``evaluate(state)`` without a ``term`` builds the obs term as the first outer loop does
    (about the background trajectory); ``run()`` passes each loop's own term."""

    def __init__(self, geom: HexVarGeometry, trajectory: Sequence[Mapping[str, np.ndarray]], B, spaces, *,
                 slots: Slots, kind: str = "3dfgat", runner: Runner | None = None,
                 background: Mapping[str, np.ndarray] | None = None, mode: str = "correct", **kwargs) -> None:
        if kind not in KINDS:
            raise FgatRefusal(f"kind {kind!r} (one of {KINDS})")
        if len(trajectory) != slots.n:
            raise FgatRefusal(f"{slots.n} slots ({slots.tstep} s steps), {len(trajectory)} trajectory states")
        if kind == "3dfgat" and runner is not None:
            raise FgatRefusal("3D-FGAT runs the model once, for the first outer loop: it takes no runner")
        states = [state_from_background(s) if "theta" in s else dict(s) for s in trajectory]
        self.kind, self.slots, self.runner = kind, slots, runner
        self.trajectory = states
        anchor = background if background is not None else (
            states[slots.midpoint] if kind == "3dfgat" else states[0])
        super().__init__(geom, anchor, B, spaces, mode=mode, **kwargs)
        self._current = states

    def _about(self, state, iteration: int):
        if self.kind == "3dfgat":
            if iteration == 0:
                return Trajectory(self.slots, self.trajectory, self.slots.midpoint)
            return state
        if iteration == 0:
            self._current = self.trajectory
        elif self.runner is not None:
            self._current = list(self.runner(state, iteration))
            self._current = [state_from_background(s) if "theta" in s else dict(s) for s in self._current]
        return Trajectory(self.slots, self._current, None)

    def _add_increment(self, state, dx):
        if self.kind == "4dfgat" and self.runner is None:
            self._current = [add_increment_state(self.geom, s, dx, mode=self.mode) for s in self._current]
        return super()._add_increment(state, dx)
