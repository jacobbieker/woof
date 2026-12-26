"""WRFDA's 4DEnVar (``use_4denvar = .true.``): the hybrid's ensemble binned by time slot.

WRFDA 4.8.1 with ``ensdim_alpha > 0``, ``num_fgat_time > 1``,
``use_4denvar`` and ``var4d = .false.``:

* the ensemble perturbations come one set per slot: ``ep01/`` .. ``epNN/``
  (``da_setup_flow_predictors.inc`` 68-77), member ``n`` of slot ``it`` at
  ``ep%v1(:,:,:,(it-1)*ne+n)``, each scaled by ``1/sqrt(ne-1)``;
* one alpha control variable (``ne`` fields, the 3DEnVar's ``U_a``) for
  the whole window;
* ``da_transform_vtoy`` (non-``var4d`` branch, 166-221) runs the static
  ``U`` once (``xa_static``), then for each slot ``nobwin`` from last to
  first: ``xa_ens = sum_n alpha_n o ep(nobwin)_n``
  (``da_transform_vpatox`` with ``nobwin``,
  ``da_calc_flow_dependence_xa.inc`` 27-28), ``xa = xa_static + xa_ens``
  (``da_add_xa``), ``da_transform_xtoxa`` and ``H'`` over that slot's
  observations only (``iv%info%n1:n2 = plocal(nobwin-1)+1:plocal(nobwin)``),
  linearised about ``fg`` (the analysis time's background, as FGAT);
* ``da_transform_vtoy_adj`` (non-``var4d`` branch, 210-260) is the reverse
  slot by slot: each slot's ``H'^T`` into a zeroed ``xa``,
  ``da_transform_xtoxa_adj``, ``da_transform_vpatox_adj`` with that slot's
  ``ep``, ``da_transform_vtox_adj`` (static and alpha) into a zeroed
  ``cv_local``, and ``cv = cv + cv_local``, slots last to first;
* with ``alpha_hydrometeors`` each slot's ``xa_ens`` has the hydrometeors too;
* the analysis (``da_solve.inc`` 1004-1029) is the static increment plus
  the ensemble increment of the analysis time's slot (``ifgat_ana``,
  ``da_get_time_slots``), then ``da_transform_xtoxa``.

The innovations are FGAT's (:mod:`woof.da.var.fgat`): each slot's against
its own first guess.  No tangent-linear model: the ensemble carries the time
dimension.  One outer loop (FGAT's).  Every tier: ``reference`` (NumPy
binary64); ``oracle`` (binary64 on CUDA, Metal's soft binary64) and
``production`` (binary32) run the slot loop with
:class:`~woof.da.var.hybrid.HybridDeviceU`'s kernels (3DEnVar's), each
slot's ``H'`` the device form of its conventional term
(:class:`~woof.da.var.obsop_device.DeviceObsTerm`); the oracle tier gives
the reference tier's words on CUDA and on Metal.

WRFDA 4.8.1's ``var/da`` is 4.7.1's (identical sources but an unused
``da_residual.inc``); line numbers are 4.8.1's.

Derived from WRFDA 4.8.1 (``var/da/da_minimisation/da_transform_vtoy.inc``,
``da_transform_vtoy_adj.inc``, ``var/da/da_vtox_transforms/da_transform_vpatox.inc``,
``da_calc_flow_dependence_xa.inc``, ``da_add_xa.inc``,
``var/da/da_setup_structures/da_setup_flow_predictors.inc``,
``var/da/da_main/da_solve.inc``, ``var/da/da_tools/da_get_time_slots.inc``),
public domain; see ``licenses/LICENSE-WRF-public-domain.txt``.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .cost import VarCost

__all__ = ["FourDEnVarCost", "SlotObsTerm", "check_ensembles", "envar_cost"]


class SlotObsTerm:
    """Per-slot observation terms end to end: slot 1's flat ``y``, then slot 2's, ...

    ``terms`` are :class:`~woof.da.var.cost.ObsTerm` objects, one per slot;
    :meth:`from_fgat` builds them from FGAT's innovations as one
    :class:`~woof.da.var.obsop_wrfda.FlatObsTerm` per slot, every slot's
    ``H'`` linearised about the same ``xb`` (WRFDA's ``grid%xb``, the
    analysis time's first guess).  :meth:`jo_split` joins the slots' groups
    in ``iv`` order (:func:`~woof.da.var.fourd.slot_jo_groups`).  ``tl`` and
    ``ad`` are per slot (:meth:`tl_slot`, :meth:`ad_slot`): the slots see
    different increments, so :class:`FourDEnVarCost` drives them.
    """

    def __init__(self, terms: Sequence, radiance=None):
        from .fourd import slot_jo_groups

        self.terms = list(terms)
        if not self.terms:
            raise ValueError("4DEnVar needs at least one time slot")
        self.nslots = len(self.terms)
        self.offsets = np.concatenate([[0], np.cumsum([np.size(t.d) for t in self.terms])]).astype(np.int64)
        #: the conventional slots' share of ``y``; the radiances follow
        self.nconv = int(self.offsets[-1])
        #: The radiances (:func:`~woof.da.var.radiance.radiance_term_slots`'s term, each batch about its
        #: slot's first guess and tagged with its slot), after the conventional slots in ``y``.
        self.radiance = radiance
        if radiance is not None and any(not 0 <= b.slot < self.nslots for b in radiance.batches):
            raise ValueError(f"a radiance batch is in a slot outside 0..{self.nslots - 1} (0-based)")
        parts = self.terms + ([] if radiance is None else [radiance])
        self.size = self.nconv + (0 if radiance is None else int(radiance.m))
        cat = (lambda name, dt: np.concatenate([np.asarray(getattr(t, name)) for t in parts]).astype(dt))
        self.d = cat("d", np.float64)
        self.err = cat("err", np.float64)
        self.mask = cat("mask", bool)
        self._groups = slot_jo_groups(self.terms, self.offsets)
        if radiance is not None:   # da_jo_and_grady_rad: per sensor, pixels n = 1 .. num_rad (slot order)
            for kind, variables in radiance.jo_split():
                self._groups.append((kind, [(var, self.nconv + np.asarray(idx, dtype=np.int64))
                                            for var, idx in variables]))

    # VarBC's block of the control vector (cv(size_jb+size_je+1 : ...+size_jp)), with radiances
    @property
    def control_size(self) -> int:
        return 0 if self.radiance is None else int(self.radiance.control_size)

    def jp(self, v) -> float:
        return self.radiance.jp(v)

    def jp_grad(self, v):
        return self.radiance.jp_grad(v)

    @classmethod
    def from_fgat(cls, iv, xb: dict, *, libm: str = "correctly-rounded", lightning=None,
                  radiance=None, radar=None, with_hydro: bool = False) -> "SlotObsTerm":
        """FGAT's innovations (``plocal`` set) split by slot: WRFDA's ``iv%info%n1:n2`` per ``nobwin``.

        ``lightning``: FGAT's lightning innovations
        (:func:`~woof.da.var.lightning_wrfda.innovations_fgat`, ``plocal``
        set); slot ``n``'s lightning joins slot ``n``'s term after the
        conventional types (``da_transform_xtoy(_adj)``'s order), its
        ``H'`` about ``xb`` with ``xa%w`` zero, as in FGAT.

        ``radar``: FGAT's radar innovations (:func:`~woof.da.var.radar_wrfda.innovations_fgat`, ``plocal`` set),
        slot by slot in the same way; ``with_hydro``: the control has hydrometeors, which they read.

        ``radiance``: FGAT's radiance term (:func:`~woof.da.var.radiance.radiance_term_slots`,
        VarBC attached or not): each batch's ``H'`` (its slot's K-matrix) reads
        its own slot's increment, as ``da_transform_vtoy.inc`` 207-210 sets
        ``iv%instid%info%n1:n2`` per ``nobwin``; VarBC's ``da_varbc_tl`` runs
        once after the slot loop (231)."""
        from . import fgat as fm
        from .fourd import _SlotTerm
        from .obsop_wrfda import FlatObsTerm

        if iv.plocal is None:
            raise ValueError("4DEnVar needs FGAT's slotted innovations (plocal is None)")
        nslots = len(next(iter(iv.plocal.values()))) - 1
        kte = int(np.shape(xb["t"])[2])
        terms = [FlatObsTerm(fm.concat([fm.slot(iv, n)], kte=kte), xb, libm=libm) for n in range(nslots)]
        if lightning is not None:
            from .lightning_wrfda import LightningTerm

            if lightning.plocal is None or len(lightning.plocal["lightning"]) - 1 != nslots:
                raise ValueError(f"4DEnVar lightning needs {nslots} slots (plocal)")
            terms = [_SlotTerm([t, LightningTerm(fm.slot(lightning, n), xb)]) for n, t in enumerate(terms)]
        if radar is not None:
            from .radar_wrfda import RadarTerm

            if radar.plocal is None or len(radar.plocal["radar"]) - 1 != nslots:
                raise ValueError(f"4DEnVar radar needs {nslots} slots (plocal)")
            terms = [_SlotTerm([*getattr(t, "parts", [t]), RadarTerm(fm.slot(radar, n), xb, with_hydro=with_hydro)])
                     for n, t in enumerate(terms)]
        return cls(terms, radiance=radiance)

    def jo_split(self):
        return self._groups

    def on_device(self, tier: str) -> "SlotObsTerm":
        """The slots' terms in their device form (:func:`~woof.da.var.cost._on_device`; the same words);
        a slot's lightning and radar stay on the host (binary64), as in 3D-Var's device tiers."""
        from .cost import _on_device
        from .fourd import _SlotTerm

        def dev(t):
            return _SlotTerm([_on_device(p, tier) for p in t.parts]) if isinstance(t, _SlotTerm) else _on_device(t, tier)

        return SlotObsTerm([dev(t) for t in self.terms], radiance=self.radiance)   # radiances: host binary64

    def tl_slot(self, n: int, xa: dict, dtype=np.float64) -> np.ndarray:
        return np.asarray(_host(self.terms[n].tl(xa)), dtype=dtype).ravel()

    def tl_radiance(self, xs: Sequence[dict], varbc=None) -> np.ndarray:
        """The radiances' ``y``: each batch's ``H'`` on its slot's increment ``xs[slot]``, then VarBC's block."""
        xs = [{k: _host(x[k]) for k in ("t", "q", "psfc")} for x in xs]
        return np.asarray(self.radiance.tl_slots(xs, None if varbc is None else _host(varbc)), dtype=np.float64)

    def ad_radiance(self, y) -> tuple:
        """The adjoint of :meth:`tl_radiance` from the whole ``y``: per slot ``{"t", "q"[, "psfc"]}``, VarBC's."""
        return self.radiance.ad_slots(np.asarray(_host(y[self.nconv:self.size]), dtype=np.float64), self.nslots)

    def ad_slot(self, n: int, y) -> dict:
        """Slot ``n``'s ``H'^T`` of its part of ``y`` (host binary64, or an array the slot's term takes)."""
        y = y[self.offsets[n]:self.offsets[n + 1]]
        return self.terms[n].ad(y if not isinstance(y, np.ndarray) else np.asarray(y, dtype=np.float64))

    def tl(self, x):
        raise TypeError("SlotObsTerm: each slot sees its own increment; use FourDEnVarCost")

    ad = tl


def check_ensembles(ensembles: Sequence, nslots: int, shape: tuple | None = None) -> int:
    """One :class:`~woof.da.var.hybrid.Ensemble` per slot, all with the same
    member count (and on ``shape``); returns ``ne``."""
    ensembles = list(ensembles)
    if len(ensembles) != nslots:
        raise ValueError(f"4DEnVar: {len(ensembles)} ensembles for {nslots} time slots (one per slot, WRFDA's "
                         "ep01 .. epNN)")
    ne = {e.ne for e in ensembles}
    if len(ne) != 1:
        raise ValueError(f"4DEnVar: the slots' ensembles have different sizes {sorted(ne)} (WRFDA's ensdim_alpha "
                         "is one number)")
    if shape is not None:
        for n, e in enumerate(ensembles, start=1):
            if e.shape != tuple(shape):
                raise ValueError(f"4DEnVar: slot {n}'s ensemble is on {e.shape}, the first guess on {tuple(shape)}")
    return ne.pop()


class FourDEnVarCost(VarCost):
    """:class:`~woof.da.var.cost.VarCost` whose ``H' U`` is 4DEnVar's slot loop.

    ``u`` is the window's :class:`~woof.da.var.hybrid.HybridReferenceU`
    (reference tier) or :class:`~woof.da.var.hybrid.HybridDeviceU`
    (``oracle``, ``production``; its own ``ep`` unused), ``ensembles`` the
    slots' perturbations, ``term`` the :class:`SlotObsTerm`.  ``Jb``,
    ``Je``, ``Jo`` and the minimiser are 3DEnVar's.  On a device tier the
    slot loop's ``U``, ``U^T`` and ``H'`` run on the device and ``y`` and
    ``g`` cross to the host per slot, as :class:`~woof.da.var.cost.VarCost`'s
    host terms do.
    """

    def __init__(self, u, ensembles: Sequence, term: SlotObsTerm, *, jb_factor: float, je_factor: float,
                 reference_u=None):
        check_ensembles(ensembles, term.nslots, (u.nx, u.ny, u.nz))
        tier = getattr(u, "precision", "reference")
        if tier != "reference":
            if reference_u is None:
                raise ValueError("a device tier's 4DEnVar cost needs reference_u (the analysis's host U)")
            term = term.on_device(tier)
        self.reference_u = u if tier == "reference" else reference_u
        super().__init__(u, [term], tier=tier, jb_factor=jb_factor, je_factor=je_factor)
        self.term = term
        self.host_ensembles = [e.mapped(lambda a: np.asarray(_host(a), dtype=np.float64)) for e in ensembles]
        self.ensembles = (self.host_ensembles if tier == "reference"
                          else [u.device_ep(e) for e in self.host_ensembles])

    def slot_xa(self, cv, n: int) -> dict:
        """The increment at slot ``n`` (0-based): static plus that slot's ensemble part, through ``xtoxa``.

        Host binary64 on every tier (the analysis, as 3D-Var's device tiers
        take ``xa`` from the reference ``U`` of the solution)."""
        u = self.reference_u
        static, vp, _ = u.split(_host(cv))
        return u.combine(static, vp, self.host_ensembles[n])[0]

    def _combine(self, static, vp, n: int) -> dict:
        if self.tier == "reference":
            return self.u.combine(static, vp, self.ensembles[n])[0]
        return self.u.combine(static, vp, self.ensembles[n])

    def vtoy(self, cv) -> list:
        static, vp, _ = self.u.split(cv[:self.cv_u])
        y = np.zeros(self.term.size, dtype=self.dtype)
        o = self.term.offsets
        rad = self.term.radiance is not None
        xs = [None] * self.term.nslots
        for n in range(self.term.nslots - 1, -1, -1):  # da_transform_vtoy.inc: nobwin = num_subtwindow, 1, -1
            xa = self._combine(static, vp, n)
            y[o[n]:o[n + 1]] = self.term.tl_slot(n, xa, self.dtype)
            if rad:   # only what the radiances read
                xs[n] = {k: xa[k] for k in ("t", "q", "psfc")}
        if rad:   # each slot's da_transform_xtoy_crtm on its xa; da_varbc_tl after the loop (231)
            v = cv[self.cv_u:] if self.cv_size > self.cv_u else None
            y[self.term.nconv:] = self.term.tl_radiance(xs, v).astype(self.dtype)
        return [y]

    def vtoy_adj(self, gs: Sequence):
        (g,) = gs
        g = np.asarray(_host(g), dtype=self.dtype)
        rad, vgrad = self.term.ad_radiance(g) if self.term.radiance is not None else (None, None)
        if self.tier != "reference":
            g = self._to_device(g)
        cv = self.ops.zeros(self.cv_u)
        for n in range(self.term.nslots - 1, -1, -1):  # da_transform_vtoy_adj.inc: last slot to first
            xa = self._fields(self.term.ad_slot(n, g))
            if rad is not None:   # da_transform_xtoy_crtm_adj in the slot's xtoy_adj
                r = self._fields(rad[n])
                for k in rad[n]:
                    self.ops.add_into(xa[k].reshape(-1), r[k].reshape(-1))
            cv = cv + self.u.adjoint({k: xa[k] for k in self.xa_keys}, ep=self.ensembles[n])["cv"]
        if self.cv_size == self.cv_u:
            return cv
        vgrad = np.zeros(self.cv_size - self.cv_u) if vgrad is None else vgrad
        return self.ops.asarray(np.concatenate([np.asarray(_host(cv), dtype=self.dtype),
                                                np.asarray(vgrad, dtype=self.dtype)]))


def _host(a):
    return a.get() if hasattr(a, "get") else np.asarray(a)


def envar_cost(b, xb: dict, obs, ensembles: Sequence, config, *, vertloc=None,
               tier: str = "reference", lightning=None, radiance=None, radar=None) -> FourDEnVarCost:
    """4DEnVar's cost.  ``obs`` is FGAT's innovations (then ``xb`` also needs
    the observation operators' keys, :func:`~woof.da.var.analysis.wrftoxb`'s
    ``xb``) or a :class:`SlotObsTerm`; ``xb`` as
    :func:`~woof.da.var.hybrid.hybrid_cost`'s; ``ensembles`` one per slot;
    ``tier`` ``reference``, ``oracle`` or ``production``; ``lightning`` FGAT's
    lightning innovations, ``radar`` its radar innovations, ``radiance`` its radiance term
    (:meth:`SlotObsTerm.from_fgat`)."""
    from . import hybrid as hy

    config.check()
    if isinstance(obs, SlotObsTerm):
        if lightning is not None or radiance is not None or radar is not None:
            raise ValueError("lightning, radar and radiances go in with FGAT's innovations; a built SlotObsTerm already "
                             "has its terms")
        term = obs
    else:
        term = SlotObsTerm.from_fgat(obs, xb, lightning=lightning, radiance=radiance, radar=radar,
                                     with_hydro=bool(b.hydro_keys))
    nx, ny = (int(n) for n in np.shape(xb["grid_box_area"]))
    ensembles = [config.ensemble(e) for e in ensembles]
    ne = check_ensembles(ensembles, term.nslots, (nx, ny, int(b.kz)))
    jb_factor = hy.jb_factor_for(ne, config.je_factor)
    alpha = hy.setup_alpha(ne, jy=ny, kz=int(b.kz), ds=float(xb["ds"]), config=config, rf_passes=b.rf_passes,
                           znw=xb.get("znw"), ptop=xb.get("ptop"), vertloc=vertloc)
    keys = ("grid_box_area", "coefx", "coefy", "qs", "q", "psac", "dnw", "rho", "p", "t", "c1h", "c2h")
    xbu = {k: xb[k] for k in keys}
    ru = hy.HybridReferenceU(b, alpha, ensembles[0], xbu, jb_factor)
    u = ru if tier == "reference" else hy.HybridDeviceU(b, alpha, ensembles[0], xbu, jb_factor, tier)
    return FourDEnVarCost(u, ensembles, term, jb_factor=jb_factor, je_factor=config.je_factor, reference_u=ru)
