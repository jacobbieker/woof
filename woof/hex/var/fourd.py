"""The 4D-Var observation term on hex: ``H'_k M'_k`` at every time slot (opt-in; nothing here changes 3D-Var).

:class:`HexFourDObsTerm` is the hex twin of :class:`woof.da.var.fourd.FourDObsTerm` (WRFDA's
``da_transform_vtoy`` with ``var4d``) and OOPS's ``CostFct4DVar``.  The increment ``dx`` lives at the
window's start, in the analysis variables::

    g_0 = start.tl(dx)                      analysis variables -> the model's
    g_k = model.tl(g_0, nslots)[k]          the tangent-linear model, slot 0 is the window's start
    dx_k = at_slots[k].tl(g_k)              the model's variables -> the observed ones, about slot k's state
    y_k = H'_k dx_k                         slot k's observations, about slot k's GeoVaLs

and :meth:`~HexFourDObsTerm.ad` runs the adjoints in reverse, slot ``k``'s forcing entering the adjoint
model at slot ``k``'s time.  Each observation sees its own slot's increment
(:class:`~woof.hex.var.envar.SlotIncrementGetValues`).

The model is a :class:`HexTLModel`; :class:`IdentityModel` (WRFPLUS's ``enable_identity``, MPAS-JEDI's
``linear model: Identity``) carries ``dx`` unchanged to every slot and needs no transfers.  With it the
term is :class:`~woof.hex.var.fgat.HexFGAT`'s 4DFGAT term, which MPAS-JEDI's ``4dfgat`` ctest gates.
MPAS-JEDI has no tangent-linear MPAS (its ``model_propagate_tl`` is empty), so any other model has no
external oracle here; its dot product is the gate.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Protocol

import numpy as np

from woof.da.var.fourd import IdentityModel

from . import varchange as vc
from .envar import EnVarTrajectory
from .fgat import FgatRefusal, Slots
from .geometry import HexVarGeometry
from .obs import HexObsTerm, ObsSpaceConfig

Fields = Mapping[str, np.ndarray]


class FourDRefusal(FgatRefusal):
    """A 4D-Var set-up this term or its driver does not run."""


class HexTLModel(Protocol):
    """A tangent-linear model over the window's slots, and its adjoint.

    ``tl(g0, nslots)`` gives the perturbation at each slot time, slot 0 (the window's start) first.
    ``ad(forcings)`` adds ``forcings[k]`` at slot ``k``'s time while it runs from the last slot back to
    the start, and returns the adjoint of ``g0``.  A forcing may be empty ({}): zero."""

    def tl(self, g0: Fields, nslots: int) -> Sequence[Fields]: ...

    def ad(self, forcings: Sequence[Fields]) -> Fields: ...


class Transfer(Protocol):
    """A linear change of variables and its adjoint, about one state."""

    def tl(self, dx: Fields) -> Fields: ...

    def ad(self, a: Fields) -> Fields: ...


class HexFourDObsTerm:
    """:class:`woof.da.var.cost.ObsTerm` over a window's slots on hex (see the module docstring).

    ``states`` is the nonlinear trajectory, one JEDI state per slot of ``slots``: H(x) and each slot's
    linear operators are taken about it.  ``start`` and ``at_slots`` are the :class:`Transfer` objects
    into and out of the model's variables (both None: the model carries the analysis variables).
    ``slot_variables`` names exactly what ``at_slots`` returns, by default the analysis variables (what a
    model without transfers must return); a model that
    carries pressure adds ``air_pressure``, which the GNSS-RO operator (and every operator under ``linearisation="full"``) then reads.
    ``qc``, ``iteration`` and ``linearisation`` are :class:`~woof.hex.var.obs.HexObsTerm`'s."""

    def __init__(self, geom: HexVarGeometry, slots: Slots, states: Sequence[Fields],
                 spaces: Sequence[ObsSpaceConfig], *, model: HexTLModel | None = None,
                 start: Transfer | None = None, at_slots: Sequence[Transfer] | None = None,
                 mode: str = "correct", analysis_variables: Sequence[str] = vc.ANALYSIS_VARIABLES,
                 slot_variables: Sequence[str] | None = None, qc=None, iteration: int = 0,
                 linearisation: str = "ufo") -> None:
        if (start is None) != (at_slots is None):
            raise FourDRefusal("give both transfers (start and at_slots) or neither")
        if at_slots is not None and len(at_slots) != slots.n:
            raise FourDRefusal(f"{slots.n} slots, {len(at_slots)} slot transfers")
        if slot_variables is not None and at_slots is None:
            raise FourDRefusal("slot_variables names what the slot transfers return: it needs them")
        self.model = model if model is not None else IdentityModel()
        self.start, self.at_slots = start, None if at_slots is None else list(at_slots)
        self.keys = tuple(analysis_variables)
        self.slot_variables = tuple(slot_variables) if slot_variables is not None else self.keys
        if linearisation == "full":
            from .fulltl import HELD

            unread = sorted((HELD | {vc.QV}) & set(self.slot_variables))
            if unread:
                raise FourDRefusal(f"linearisation full holds or derives {unread}, so a model's increment of them would be lost")
        self.nslots = slots.n
        self.obs = HexObsTerm(geom, EnVarTrajectory(slots, states), spaces, mode=mode, qc=qc, iteration=iteration,
                              analysis_variables=vc.slot_keys(self.slot_variables, slots.n),
                              linearisation=linearisation)
        n, nlev = geom.n_cells, geom.n_levels
        self._shape = {k: (n,) if vc.is_surface(k) else (n, nlev) for k in self.keys}
        #: the slots that hold a location: the others need no transfer
        self.observed = sorted({int(k) for c in spaces for k in np.unique(slots.slot_of(c.obs.times)) if k >= 0})

    # the innovations, errors and groups are the slotted term's
    d = property(lambda self: self.obs.d)
    err = property(lambda self: self.obs.err)
    err_obs = property(lambda self: self.obs.err_obs)
    mask = property(lambda self: self.obs.mask)
    hofx = property(lambda self: self.obs.hofx)
    spaces = property(lambda self: self.obs.spaces)
    offsets = property(lambda self: self.obs.offsets)
    names = property(lambda self: self.obs.names)
    mode = property(lambda self: self.obs.mode)
    qc_states = property(lambda self: self.obs.qc_states)

    def jo_nonlinear(self) -> dict[str, float]:
        return self.obs.jo_nonlinear()

    def jo_split(self) -> list:
        return self.obs.jo_split()

    def _full(self, dx: Fields) -> dict[str, np.ndarray]:
        return {k: np.array(dx[k], dtype=np.float64) if k in dx else np.zeros(s) for k, s in self._shape.items()}

    def slot_increments(self, dx: Fields) -> list[Fields]:
        """Each slot's increment of the observed variables ({} where no location is)."""

        x = self._full(dx)
        gs = self.model.tl(x if self.start is None else self.start.tl(x), self.nslots)
        if len(gs) != self.nslots:
            raise FourDRefusal(f"{type(self.model).__name__}.tl gave {len(gs)} slots, not {self.nslots}")
        out = [{} if k not in self.observed else gs[k] if self.at_slots is None else self.at_slots[k].tl(gs[k])
               for k in range(self.nslots)]
        for k in self.observed:   # an extra field would enter tl but not ad, a missing one count as zero
            if set(out[k]) != set(self.slot_variables):
                raise FourDRefusal(f"slot {k}'s increment has {sorted(out[k])}, not the slot variables "
                                   f"{sorted(self.slot_variables)}")
        return out

    def tl(self, x: Fields) -> np.ndarray:
        return self.obs.tl(vc.join_slots(self.slot_increments(x)))

    def ad(self, y) -> dict[str, np.ndarray]:
        parts = vc.split_slots(self.obs.ad(y), self.nslots)
        forcings = [{} if k not in self.observed else parts[k] if self.at_slots is None
                    else self.at_slots[k].ad(parts[k]) for k in range(self.nslots)]
        a0 = self.model.ad(forcings) if self.observed else {}
        return self._full(a0 if self.start is None or not a0 else self.start.ad(a0))


__all__ = ["FourDRefusal", "HexFourDObsTerm", "HexTLModel", "IdentityModel", "Transfer"]
