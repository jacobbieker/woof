"""4DEnVar on hex: MPAS-JEDI's ``cost type: 4D-Ens-Var`` (OOPS ``CostFct4DEnsVar``).

The window is cut into sub-windows of length ``subwindow``; slot k is valid at
``begin + k * subwindow`` and holds the observations in ``(t_k - subwindow/2, t_k + subwindow/2]``,
clipped to the window (the first slot starts at the window's start, the last ends at its end):
:class:`~woof.hex.var.fgat.Slots` with ``tstep = subwindow``.  There is no model:

* the background is one state per slot (``background: states``), and so is the analysis;
* the increment is 4D, one dx per slot (keys ``<variable>@<slot>``,
  :func:`~woof.hex.var.varchange.join_slots`); B is a 4D covariance on it (:class:`~.ensemble.EnsembleB`
  or :class:`~.ensemble.RdaEnsembleB` with per-slot members), Jb is ``CostJb4D``'s
  ``0.5 (x - xb)^T B^-1 (x - xb)`` over the slots, and inner products sum over the slots;
* each observation's H(x) is taken about its slot's state, and its linear GetValues about that
  slot's state sees that slot's dx only (:class:`SlotIncrementGetValues`);
* each outer loop adds each slot's dx to that slot's state with ``add_incr``.

Everything else (DRPCG, the outer loops, QC over the loops) is :class:`~.threedvar.HexThreeDVar`'s.

Ported from OOPS 1.13.0 (``assimilation/CostFct4DEnsVar.h``, ``assimilation/CostJb4D.h``,
``base/Localization.h``), Apache-2.0; see ``licenses/LICENSE-JCSDA-OOPS-UFO-IODA-Apache-2.0.txt``.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from . import varchange as vc
from .fgat import FgatRefusal, Slots, Trajectory, _rows
from .fulltl import FullLinearGetValues
from .geometry import HexVarGeometry
from .geovals import LinearGetValues
from .interp import MISSING, BarycentricInterpolator
from .threedvar import HexThreeDVar, add_increment_state, state_from_background


class EnVarRefusal(FgatRefusal):
    """A 4DEnVar set-up this driver does not run."""


class SlotIncrementGetValues:
    """Linear GetValues of 4DEnVar: each slot's locations through that slot's linear
    ``Model2GeoVars``, applied to that slot's dx of a 4D increment."""

    def __init__(self, geom: HexVarGeometry, states: Sequence[Mapping[str, np.ndarray]],
                 interp: BarycentricInterpolator, names, slot: np.ndarray, make=LinearGetValues) -> None:
        self.n = interp.n_locs
        self.parts = []
        for k, state in enumerate(states):
            rows = np.flatnonzero(slot == k)
            if rows.size:
                self.parts.append((k, rows, make(geom, state, _rows(interp, rows), names)))
        self.empty = make(geom, states[0], _rows(interp, np.zeros(0, dtype=np.int64)), names)

    def tl(self, dx: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        out = {g: np.full((self.n, v.shape[1]), MISSING) for g, v in self.empty.tl({}).items()}
        for k, rows, lgv in self.parts:
            for g, v in lgv.tl(vc.slot_of(dx, k)).items():
                out[g][rows] = v
        return out

    def ad(self, dgv: Mapping[str, np.ndarray], keys) -> dict[str, np.ndarray]:
        keys = tuple(keys)
        out: dict[str, np.ndarray] = {}
        for k, rows, lgv in reversed(self.parts):
            mine = tuple(vc.base_name(key) for key in keys if key == vc.slot_key(vc.base_name(key), k))
            for name, v in lgv.ad({g: np.asarray(a)[rows] for g, a in dgv.items()}, mine).items():
                key = vc.slot_key(name, k)
                out[key] = out[key] + v if key in out else v
        return out


class EnVarTrajectory(Trajectory):
    """The per-slot states of a 4DEnVar obs term; its linear GetValues is per slot and per dx."""

    def __init__(self, slots: Slots, states: Sequence[Mapping[str, np.ndarray]]) -> None:
        super().__init__(slots, states, None)

    def linear_get_values(self, geom: HexVarGeometry, interp: BarycentricInterpolator, names, slot: np.ndarray):
        return SlotIncrementGetValues(geom, self.states, interp, names, slot)

    def full_linear_get_values(self, geom: HexVarGeometry, interp: BarycentricInterpolator, names, slot: np.ndarray):
        return SlotIncrementGetValues(geom, self.states, interp, names, slot, FullLinearGetValues)


class HexEnVar4D(HexThreeDVar):
    """4DEnVar on a hex mesh (see the module docstring).

    ``backgrounds`` are the slot backgrounds (MPAS fields or JEDI states), one per slot of
    ``slots`` (``Slots.make(begin, end, subwindow)``); ``B`` a 4D covariance whose ``variables``
    are ``varchange.slot_keys(variables, slots.n)``.  States, increments and ``run().state`` are
    4D dicts; :meth:`slot_states` splits one."""

    def __init__(self, geom: HexVarGeometry, backgrounds: Sequence[Mapping[str, np.ndarray]], B, spaces, *,
                 slots: Slots, mode: str = "correct", variables: Sequence[str] = vc.ANALYSIS_VARIABLES,
                 linearisation: str = "ufo") -> None:
        if len(backgrounds) != slots.n:
            raise EnVarRefusal(f"{slots.n} slots ({slots.tstep} s sub-windows), {len(backgrounds)} backgrounds")
        if slots.n < 2:
            raise EnVarRefusal("4DEnVar needs at least 2 slots (one slot is 3DEnVar)")
        self.slots = slots
        self.base_variables = tuple(variables)
        states = [state_from_background(s) if "theta" in s else dict(s) for s in backgrounds]
        super().__init__(geom, vc.join_slots(states), B, spaces, mode=mode,
                         variables=vc.slot_keys(self.base_variables, slots.n), linearisation=linearisation)

    def slot_states(self, state: Mapping[str, np.ndarray]) -> list[dict[str, np.ndarray]]:
        """A 4D state (or increment) -> its per-slot dicts."""
        return vc.split_slots(state, self.slots.n)

    def _about(self, state, iteration: int):
        return EnVarTrajectory(self.slots, self.slot_states(state))

    def _add_increment(self, state, dx):
        return vc.join_slots([add_increment_state(self.geom, s, d, mode=self.mode)
                              for s, d in zip(self.slot_states(state), self.slot_states(dx))])


__all__ = ["EnVarRefusal", "EnVarTrajectory", "HexEnVar4D", "SlotIncrementGetValues"]
