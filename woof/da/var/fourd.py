"""WRFDA 4D-Var's observation term: ``H'`` at every time slot through a
tangent-linear model (EXPERIMENTAL; docs/dev/WRFDA-4DVAR-PLAN.md, PR 4D.2).

WRFDA 4.7.1 with ``var4d = .true.`` (``da_transform_vtoy``'s ``var4d``
branch) maps the analysis increment at the window's start to every slot::

    xa_0 --da_transfer_xatowrftl--> g_0 --TL model--> g_1 .. g_N
    for each slot n, last to first:
        da_read_basicstates (slot n's first guess)
        xa_n = da_transfer_wrftltoxa(g_n)   (about slot n's state)
        da_transform_xtoxa: xa_n%rho from xa_n%p, xa_n%t (p is the model's)
        y_n  = H'_n xa_n                     (slot n's observations, about slot n's xb)

and the adjoint (``da_transform_vtoy_adj``) the reverse: each slot's
``H'_n^T``, ``xtoxa_adj``'s ``rho`` part and ``da_transfer_wrftltoxa_adj``
give that slot's adjoint forcing; the adjoint model runs them back to the
start, and ``da_transfer_xatowrftl_adj`` gives ``xa_0``'s gradient.

:class:`FourDObsTerm` is that composition as a
:class:`~woof.da.var.cost.ObsTerm`; the model is pluggable
(:class:`TLModel`).  :class:`IdentityModel` is WRFPLUS's
``enable_identity``: every slot's perturbation is the initial one, the
adjoint sums the forcings.  That this is what ``enable_identity`` does,
and that the TL round trip matches WRFDA's, are not yet checked against
WRFDA: the 4D.0 identity lane (L-id) is the gate for both.
:class:`woof.da.var.window4d.WindowModel` is P3a's dry ``Window`` as the
model (PR 4D.3).

**The boundary at the window's end** (``var4d_lbc = .true.``, WRFDA
4.8.1; ``lbc_end=``).  The control vector grows a second part, ``Jl``'s,
the size of ``Jb``'s (``da_setup_cv.inc:84-92``): ``x6a = U_end v_l``, the
same ``U`` about the end-of-window first guess ``fg02``
(``da_transform_vtoy.inc:54-75``), is the end's analysis increment, which
``da_transfer_xatowrftl_lbc`` transfers (:func:`xa_to_tl_lbc`) and the
model couples into the boundary tables' tendencies; ``Jl = 0.5 v_l^T v_l``
(``da_calculate_j.inc:214-220``, no ``jb_factor``), its gradient ``v_l``
(``da_calculate_gradj.inc:217``).  :class:`FourDObsTerm` carries ``v_l`` as
a block of its own after ``U``'s (``VarCost``'s ``control_size``), so the
control vector is WRFDA's ``[jb | jl]``.

The observations and innovations are FGAT's (:mod:`woof.da.var.fgat`):
one file and one first guess per slot, ``plocal`` slot boundaries,
each slot's innovations against its own first guess.  ``y`` is the slots'
flat vectors one after the other; :meth:`FourDObsTerm.jo_split` gives
``da_jo_and_grady``'s groups over all slots (each type's reports in
``iv`` order, which is slot order).

Derived from WRFDA 4.7.1 (``var/da/da_minimisation/da_transform_vtoy.inc``,
``da_transform_vtoy_adj.inc``, ``var/da/da_vtox_transforms/da_transform_xtoxa.inc``,
``da_transform_xtoxa_adj.inc``, ``var/da/da_physics/da_pt_to_rho_lin.inc``,
``da_pt_to_rho_adj.inc``), public domain; see
``licenses/LICENSE-WRF-public-domain.txt``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from . import transfer4d as t4
from .be_dat import HYDRO_KEYS
from .cost import XA_KEYS

__all__ = ["FourDObsTerm", "IdentityModel", "TLModel", "Var4D", "check_var4d_bins", "pt_to_rho_lin",
           "pt_to_rho_adj", "slot_jo_groups", "xa_to_tl_lbc", "xa_to_tl_lbc_adj", "LBC_END_INCREMENTS"]


class TLModel(Protocol):
    """A tangent-linear model over the window's slots and its adjoint.

    ``tl(g0, nslots) -> [g_1, ..., g_N]``
        the perturbation at each slot time (slot 1 is the window's start,
        so ``g_1`` is ``g0``'s state at time zero), keys
        :data:`~woof.da.var.transfer4d.TL_KEYS`.
    ``ad(forcings) -> a_g0``
        the adjoint: ``forcings[n]`` is added at slot ``n``'s time while
        the adjoint runs from the last slot back to the start.

    Under ``var4d_lbc`` ``tl`` also takes ``g_end`` (the end-of-window TL
    state the boundary runs toward) and ``ad``'s result carries its
    adjoint under ``"end"``; a model without boundaries (the identity)
    ignores ``g_end`` and returns no ``"end"`` (a zero adjoint).

    For ``Jc`` (``Var4D.jcdfi``, :mod:`woof.da.var.jcdfi`) a model also has
    ``tl_jcdfi(g0, nslots, coef, g_end=None) -> (slots, acc)`` (WRFPLUS's ``jcdfi_tl``:
    ``acc[x] = sum_k coef[k] g_x(k)`` over every time step, ``x`` in ``u_2,
    v_2, t_2, p``) and ``ad(forcings, jcdfi=(coef, a))``, which adds
    ``coef[k] a[x]`` at every step (``jcdfi_add_forcing``).
    """

    def tl(self, g0: dict, nslots: int, g_end: dict | None = None) -> list: ...

    def ad(self, forcings: Sequence) -> dict: ...


class IdentityModel:
    """WRFPLUS's ``enable_identity``: ``M = I`` between every pair of slots."""

    def tl(self, g0: dict, nslots: int, g_end: dict | None = None) -> list:
        # g_end: the identity has no boundary, so the end's perturbation moves nothing
        return [{k: np.array(v, dtype=np.float64) for k, v in g0.items()} for _ in range(nslots)]

    def tl_jcdfi(self, g0: dict, nslots: int, coef, g_end: dict | None = None) -> tuple:
        """:meth:`tl` and WRFPLUS's ``jcdfi_tl`` accumulation: under
        ``enable_identity`` every state is ``g0``, so ``acc = sum(coef) g0``."""
        total = float(np.sum(np.asarray(coef, dtype=np.float64)))
        acc = {k: total * np.asarray(g0[k], dtype=np.float64) for k in ("u_2", "v_2", "t_2", "p")}
        return self.tl(g0, nslots), acc

    def ad(self, forcings: Sequence, jcdfi=None) -> dict:
        out: dict = {}
        for f in reversed(list(forcings)):  # the adjoint runs from the last slot to the first
            for k, v in f.items():
                out[k] = np.array(v, dtype=np.float64) if k not in out else out[k] + v
        if jcdfi is not None:
            coef, a = jcdfi
            total = float(np.sum(np.asarray(coef, dtype=np.float64)))
            for k, v in a.items():
                out[k] = total * v if k not in out else out[k] + total * v
        return out

    def relinearise(self, trajectory) -> None:
        """An outer loop's new trajectory: the identity has no base state, so nothing changes."""


@dataclass
class Var4D:
    """The 4D-Var options :func:`~woof.da.var.analysis.analyse` takes (``var4d=``).

    ``model`` is a :class:`TLModel` (the identity by default); ``press`` and
    ``ph`` are :func:`~woof.da.var.transfer4d.xa_to_tl`'s word-exact
    defaults or their opt-in corrections.

    ``var4d_bin`` and ``time_step`` (whole seconds) are WRFDA's namelist
    entries; given, :func:`check_var4d_bins` refuses what WRFDA refuses (a
    bin that does not divide the window, a time step that does not divide
    the bin) and a slot count that is not ``window / var4d_bin + 1``.
    ``None`` leaves the bin as the slots' spacing and the time step unchecked.

    Outer loops (``max_ext_its > 1``, :mod:`woof.da.var.outer4d`) need
    ``nl_model``: ``nl_model(it, state) -> Trajectory``, the nonlinear run
    over the window from ``state`` (the analysis after loop ``it - 1``, a
    :class:`~woof.da.var.analysis.FirstGuess`), WRFDA's ``da_nl_model(it)``.
    ``model`` is relinearised about each new run (``model.relinearise``).
    ``base_rtol``: compare a :class:`~woof.da.var.window4d.WindowModel`'s
    base at each slot with that run's slot states in every outer loop after
    the first (``WindowModel.check_base``), refusing a mismatch.

    ``lbc`` is WRFDA's ``var4d_lbc``: the boundary at the window's end in
    the control (module docstring), about ``lbc_first_guess``, WRFDA's
    ``fg02`` (a WRF file or :class:`~woof.da.var.analysis.FirstGuess` valid
    at the window's end).  A :class:`~woof.da.var.window4d.WindowModel`
    must perturb its tables (``lbc="wrfda"``); the identity has none, so
    the end's control then only adds ``Jl``.  ``lbc_end_increment`` is what
    the end-of-window analysis (``VarResult.lbc["wrf"]``, WRFDA's ``ana02``)
    adds to ``fg02``:

    - ``"total"`` (default, a correction): ``U_end`` of every loop's end
      control (``cvt``), the end the boundary tables carry after the loops;
    - ``"last"``: of the last loop's ``xhat`` only, the ``x6a`` that
      ``da_solve.inc:1137-1150`` computes (with one loop the same as
      ``"total"``);
    - ``"wrfda"``: nothing, ``ana02`` is ``fg02``, as WRFDA 4.7.1 and 4.8.1
      write it: ``da_solve.inc:1146`` restores ``grid%xa`` (the start's
      increment) over that ``x6a`` before ``da_transfer_xatoanalysis``, and
      ``da_update_firstguess`` (``.inc:136-142``) then stops on ``fg02``'s
      date, which is not ``start_date``, after copying ``fg02`` to
      ``ana02`` and before writing a field.  ``da_update_bc`` then runs the
      boundary's tendency to ``fg02``.

    ``jcdfi``: a :class:`~woof.da.var.jcdfi.JcDFI` (WRFDA's ``jcdfi_use``,
    ``jcdfi_diag``, ``jcdfi_penalty`` and the DFI filter), or ``None`` (no
    ``Jc`` at all).  It needs ``time_step`` and a model with ``tl_jcdfi``.

    ``hybrid_increment``: what the analysis of hybrid 4D-Var (``analyse``'s
    ``ensemble``/``hybrid`` with ``var4d``, WRFDA's ``var4d`` with
    ``ensdim_alpha > 0``) holds.  The minimisation is WRFDA's either way:
    the TL model starts from the static plus the ensemble increment
    (``da_transform_vtoy.inc:45-50``).

    - ``"add"`` (default, a correction): the analysis is the background
      plus both increments, the increment the observations were fitted
      with; each outer loop's nonlinear rerun starts from it.
    - ``"wrfda"``: the static increment only, as WRFDA 4.7.1 and 4.8.1 write
      it: ``da_solve.inc:1030-1033``'s var4d branch calls
      ``da_transform_vpatox`` (``xa_ens``) but not ``da_add_xa``, so the
      ensemble increment never reaches ``wrfvar_output`` nor the next outer
      loop's start, while ``Je`` keeps the alphas in ``cvt``.  Word-exact
      mode, the parity gates' setting.

    ``write_increments``: WRFDA's namelist switch (``&wrfvar1``, default
    ``.false.``), read only by hybrid 4D-Var with ``hybrid_increment =
    "wrfda"`` and more than one outer loop.  With it, WRFDA's
    ``da_transfer_xatoanalysis`` (lines 24-27) runs ``da_transfer_xatowrftl``
    on the written (static-only) analysis before ``da_transfer_xatowrf``
    adds the TL tables, and its ``da_transfer_wrftl_lbc_t0``
    (``da_transfer_xatowrftl.inc:282``) rewrites the value tables from it:
    the next loop's boundary values carry the static increment while its
    tendencies carry the last TL call's hybrid one.  ``True`` reproduces
    that; otherwise (and in ``"add"``) values and tendencies come from the
    hybrid increment, as WRFDA without ``write_increments``.
    """

    model: TLModel = field(default_factory=IdentityModel)
    press: str = "wrfda"
    ph: str = "zero"
    nl_model: Callable | None = None
    var4d_bin: int | None = None
    time_step: int | None = None
    base_rtol: float | None = None
    lbc: bool = False
    lbc_first_guess: object = None
    lbc_end_increment: str = "total"
    jcdfi: object = None
    hybrid_increment: str = "add"
    write_increments: bool = False


#: ``Var4D.hybrid_increment``: the static plus the ensemble increment (a correction), or the static only
#: (what WRFDA writes).
HYBRID_INCREMENTS = ("add", "wrfda")

#: ``Var4D.lbc_end_increment``: every loop's end increment, the last loop's, or none (what WRFDA writes).
LBC_END_INCREMENTS = ("total", "last", "wrfda")


def xa_to_tl_lbc(xa: dict, xb: dict, grid: dict) -> dict:
    """``da_transfer_xatowrftl_lbc.inc:63-266``: the end of the window's
    increment ``x6a`` to its TL state about the end state (``fg02``'s
    ``(xb, grid)``): :func:`~woof.da.var.transfer4d.xa_to_tl`'s ``g_qv``,
    ``g_mu``, ``g_p`` (``dn``, WRFDA's), ``g_t`` and the A- to C-grid winds,
    ``g_ph = 0`` (the hydrostatic ``g_ph`` is commented out there) and no
    ``w``.  Keys ``u_2 v_2 t_2 mu_2 qv ph_2``."""
    g = t4.xa_to_tl({k: xa[k] for k in ("u", "v", "t", "q", "psfc")}, xb, grid, press="wrfda", ph="zero")
    return {k: g[k] for k in ("u_2", "v_2", "t_2", "mu_2", "qv", "ph_2")}


def xa_to_tl_lbc_adj(a: dict, xb: dict, grid: dict) -> dict:
    """The adjoint of :func:`xa_to_tl_lbc` (``da_transfer_xatowrftl_adj_lbc.inc``):
    ``x6a``'s gradient (``u v t q psfc``) from the end's TL adjoint (missing keys
    zero; ``ph_2``'s is dropped, as WRFDA zeroes ``a_ph_2``)."""
    a = {k: a[k] for k in ("u_2", "v_2", "t_2", "mu_2", "qv") if k in a}
    out = t4.xa_to_tl_adj(a, xb, grid, press="wrfda", ph="zero")
    return {k: out[k] for k in ("u", "v", "t", "q", "psfc")}


def _whole_seconds(name: str, value) -> int:
    v = float(value)
    if not np.isfinite(v) or v != int(v):
        raise ValueError(f"{name} = {value!r}: WRFDA reads it as a whole number of seconds")
    return int(v)


def check_var4d_bins(time_window_min: str, time_window_max: str, nslots: int, *, var4d_bin=None,
                     time_step=None) -> dict:
    """``da_solve``'s 4D-Var window checks (WRFDA 4.7.1 ``da_solve.inc`` lines 109-149).

    The window is in whole minutes, as ``da_get_julian_time`` reads it.  A
    ``var4d_bin`` below ``time_step`` becomes ``time_step`` (WRFDA's
    ``nl_set_var4d_bin``).  Refused, with WRFDA's remedies: ``time_step``
    zero, a bin that does not divide the window, a bin the time step does
    not divide; and (woof's own) ``nslots`` slots where WRFDA would make
    ``num_fgat_time = window / var4d_bin + 1``.  ``var4d_bin=None`` is the
    slots' spacing.  Returns ``var4d_bin``, ``num_fgat_time`` and
    ``steps_per_bin`` (``None`` without ``time_step``).
    """
    from .obs_wrfda import _date_minutes

    window_s = round((_date_minutes(time_window_max) - _date_minutes(time_window_min)) * 60.0)
    if window_s <= 0:
        raise ValueError(f"4D-Var: the window {time_window_min[:19]} to {time_window_max[:19]} is empty")
    if time_step is not None:
        time_step = _whole_seconds("time_step", time_step)
        if time_step <= 0:
            raise ValueError('4D-Var: "time_step" must be set to a non-zero value (WRFDA: For 4DVAR, in the '
                             '&domains namelist, "time_step" must be set to a non-zero value)')
    if var4d_bin is None:
        if nslots < 2 or window_s % (nslots - 1):
            raise ValueError(f"4D-Var: {nslots} slots do not split the {window_s} s window into whole-second "
                             "bins; give var4d_bin")
        var4d_bin = window_s // (nslots - 1)
    var4d_bin = _whole_seconds("var4d_bin", var4d_bin)
    if var4d_bin <= 0:
        raise ValueError(f"var4d_bin = {var4d_bin}: must be positive")
    if time_step is not None and var4d_bin < time_step:
        var4d_bin = time_step   # WRFDA: if (var4d_bin < time_step) call nl_set_var4d_bin(1, time_step)
    if round(window_s / var4d_bin) * var4d_bin != window_s:
        raise ValueError(f"4DVAR assimilation window must be evenly divisible by var4d_bin! var4d_bin = "
                         f"{var4d_bin}, time_window_max - time_window_min = {window_s} s ({time_window_min[:19]} "
                         f"to {time_window_max[:19]}). Change var4d_bin, time_window_max, or time_window_min "
                         "and rerun")
    if time_step is not None and var4d_bin // time_step * time_step != var4d_bin:
        raise ValueError(f"var4d_bin must be evenly divisible by time_step! var4d_bin = {var4d_bin}, time_step = "
                         f"{time_step}. Change var4d_bin or time_step and rerun")
    num = round(window_s / var4d_bin) + 1
    if num != nslots:
        raise ValueError(f"4D-Var: var4d_bin = {var4d_bin} s over the {window_s} s window makes {num} slots "
                         f"(num_fgat_time), but {nslots} were given (one observation file and one first guess "
                         "per slot)")
    return {"var4d_bin": var4d_bin, "num_fgat_time": num,
            "steps_per_bin": None if time_step is None else var4d_bin // time_step}


def pt_to_rho_lin(xa: dict, xb: dict) -> np.ndarray:
    """``da_pt_to_rho_lin``: ``rho' = rho_b (p'/p_b - t'/t_b)``."""
    return xb["rho"] * (xa["p"] / xb["p"] - xa["t"] / xb["t"])


def pt_to_rho_adj(a: dict, xb: dict) -> dict:
    """``da_pt_to_rho_adj``: ``rho``'s gradient into ``p`` and ``t`` (``rho`` consumed)."""
    out = dict(a)
    temp = a["rho"] * xb["rho"]
    out["p"] = a["p"] + temp / xb["p"]
    out["t"] = a["t"] - temp / xb["t"]
    out["rho"] = np.zeros_like(temp)
    return out


class _SlotTerm:
    """One slot's terms as one: ``y`` concatenated, ``ad`` summed in list order (WRFDA's
    ``da_transform_xtoy_adj`` runs lightning after the conventional types)."""

    def __init__(self, terms):
        self.parts = list(terms)
        self.offsets = np.concatenate([[0], np.cumsum([np.size(p.d) for p in self.parts])]).astype(np.int64)
        self.size = int(self.offsets[-1])
        self.d = np.concatenate([np.asarray(p.d, np.float64) for p in self.parts])
        self.err = np.concatenate([np.asarray(p.err, np.float64) for p in self.parts])
        self.mask = np.concatenate([np.asarray(p.mask, bool) for p in self.parts])

    def jo_split(self):
        out = []
        for o, p in zip(self.offsets, self.parts):
            out += [(kind, [(v, o + np.asarray(i, dtype=np.int64)) for v, i in vs]) for kind, vs in p.jo_split()]
        return out

    def tl(self, x):
        return np.concatenate([_host64(p.tl(x)) for p in self.parts])

    def ad(self, y):
        out = {}
        for k, p in enumerate(self.parts):
            a = p.ad(y[self.offsets[k]:self.offsets[k + 1]])
            for key, v in a.items():
                out[key] = _host64(v) if key not in out else out[key] + _host64(v)
        return out


def _host64(v):
    v = v.get() if hasattr(v, "get") else v
    return np.asarray(v, dtype=np.float64)


def device_obs_default() -> bool:
    """Whether :class:`FourDObsTerm` runs the slots' conventional ``H'`` and ``H'^T`` on the device.

    Yes on a CUDA device or on Metal (the device term gives the host term's
    words); no on the host backend, without a device, or with
    ``WOOF_VAR4D_OBS=host``."""
    import os

    if os.environ.get("WOOF_VAR4D_OBS", "").strip().lower() == "host":
        return False
    from woof import backend

    try:
        name = backend.requested()
    except backend.BackendUnavailable:
        return False
    if name == "mlx":   # an explicit WOOF_BACKEND=mlx without MLX keeps the host term
        import importlib.util

        return importlib.util.find_spec("mlx") is not None
    if name != "cuda":
        return False
    try:
        import cupy as cp

        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:   # no driver, no CuPy, no device: the host term
        return False


class _DeviceSlot:
    """A slot's :class:`~woof.da.var.obsop_wrfda.FlatObsTerm` with its ``tl``/``ad`` on the device
    (:class:`~woof.da.var.obsop_device.DeviceObsTerm`, the oracle tier: binary64, the host term's
    words); host binary64 in and out, as the flat term."""

    _KEYS = ("u", "v", "t", "q", "psfc", "p", "rho")

    def __init__(self, flat):
        from .obsop_device import DeviceObsTerm

        self.flat = flat
        self.dev = DeviceObsTerm(flat, "oracle")
        self.d, self.err, self.mask, self.size = flat.d, flat.err, flat.mask, flat.size

    def jo_split(self):
        return self.flat.jo_split()

    def tl(self, x):
        import cupy as cp

        xd = {k: cp.asarray(np.ascontiguousarray(_host64(x[k]))) for k in self._KEYS if k in x}
        return _host64(self.dev.tl(xd))

    def ad(self, y):
        import cupy as cp

        g = self.dev.ad(cp.asarray(np.ascontiguousarray(_host64(y))))
        return {k: _host64(v) for k, v in g.items()}


def slot_jo_groups(terms: Sequence, offsets) -> list:
    """``da_jo_and_grady``'s groups over per-slot flat terms laid end to end
    (slot ``n``'s ``y`` at ``offsets[n]``): per type, each variable's indices
    over every slot in slot order, which is ``iv``'s report order.  Types in
    ``jo%total``'s order and each type's variables in ``JO_FIELDS``'
    order, as ``da_jo_and_grady`` sums them whichever slot a variable first
    appears in; types and variables WRFDA does not list (synthetic terms)
    follow, as first seen."""
    from . import innov_wrfda as iw

    per = {}
    for n, t in enumerate(terms):
        for kind, variables in t.jo_split():
            d = per.setdefault(kind, {})
            for var, idx in variables:
                d.setdefault(var, []).append(offsets[n] + np.asarray(idx, dtype=np.int64))
    rank = {k: i for i, k in enumerate(iw.JO_ORDER)}
    kinds = sorted(per, key=lambda k: (rank.get(k, len(rank)), list(per).index(k)))
    out = []
    for kind in kinds:
        known = iw.JO_FIELDS.get(kind, ())
        order = [v for v in known if v in per[kind]] + [v for v in per[kind] if v not in known]
        out.append((kind, [(var, np.concatenate(per[kind][var])) for var in order]))
    return out


class FourDObsTerm:
    """``H' M`` over the window's slots as a :class:`~woof.da.var.cost.ObsTerm`.

    ``iv`` is FGAT's innovation vector (``plocal`` set, one slot per first
    guess); ``slots`` the ``(xb, grid)`` pairs of
    :func:`~woof.da.var.analysis.wrftoxb` for ``fg01`` .. ``fgNN``;
    ``start`` the pair the increment is transferred about (the analysis
    first guess, at the window's start).  ``x`` is ``u v t q psfc`` at the
    start (``p`` and ``rho`` are not read: WRFDA's transfer recomputes
    ``p`` and the TL model carries it); :meth:`ad` returns zero for them.

    ``radiance`` (optional) is :func:`~woof.da.var.radiance.radiance_term_slots`'s
    term, each batch about its slot's first guess: its ``y`` follows the
    conventional slots', each batch's ``H'`` reads the TL state at its own
    slot (``RadianceTerm.tl_slots``, WRFDA's per-slot ``da_transform_xtoy_crtm``)
    and VarBC's block (``x["varbc"]``, one set of coefficients for the
    window) is applied once after the slot loop (``da_transform_vtoy.inc:231``).

    The constructor runs :func:`~woof.da.var.transfer4d.check_supported` on
    the read states; :func:`~woof.da.var.analysis.analyse` refuses what it
    can from the headers first (``analysis._var4d_refusals`` lists where
    each refusal lives).

    ``lbc_end`` (``var4d_lbc``): ``(xb, grid, u)``, the end-of-window first
    guess's pair and the ``U`` about it (``u.apply`` / ``u.adjoint``, a
    :class:`~woof.da.var.cost.ReferenceU`); the term then has a control block
    of ``u.cv_size`` (``Jl``'s, module docstring), read from ``x["var4d_lbc"]``
    and returned under that key by :meth:`ad`.

    ``cloud_cv_options`` 2 or 3: ``x`` also has the hydrometeors
    (:data:`~woof.da.var.be_dat.HYDRO_KEYS`), which start the TL model's.

    ``radar``: FGAT's radar innovations (:func:`~woof.da.var.radar_wrfda.innovations_fgat`), after each
    slot's other observations: ``H'`` about the slot's own first guess, on the TL model's ``w`` and,
    with ``cloud_cv_options``, the hydrometeors the model carries.

    ``device_obs`` (default :func:`device_obs_default`: a CUDA device or
    Metal) runs each slot's conventional ``H'`` and ``H'^T`` on the device
    (:class:`~woof.da.var.obsop_device.DeviceObsTerm` in binary64, the host
    stencil's words); ``False`` keeps them on the host.
    """


    def __init__(self, iv, slots: Sequence, start: tuple, *, model: TLModel | None = None, press: str = "wrfda",
                 ph: str = "zero", libm: str = "correctly-rounded", lightning=None, radar=None,
                 lbc_end: tuple | None = None, jcdfi=None, jc_coef=None, radiance=None,
                 device_obs: bool | None = None, cloud_cv_options: int = 0):
        from . import fgat as fm
        from .obsop_wrfda import FlatObsTerm

        if iv.plocal is None:
            raise ValueError("FourDObsTerm needs FGAT's slotted innovations (plocal is None)")
        self.nslots = len(next(iter(iv.plocal.values()))) - 1
        if len(slots) != self.nslots:
            raise ValueError(f"{self.nslots} observation slots but {len(slots)} first guesses")
        self.slots = list(slots)
        self.start = start
        self.model = model if model is not None else IdentityModel()
        self.press, self.ph = press, ph
        xb0, grid0 = start
        t4.check_supported(xb0, grid0, press=press, ph=ph, cloud_cv_options=cloud_cv_options)
        self.cloud_cv_options = cloud_cv_options
        self.hydro_keys = HYDRO_KEYS if cloud_cv_options else ()
        if hasattr(self.model, "hydro_adjoint"):
            self.model.hydro_adjoint = bool(cloud_cv_options)
        #: the slots' states carry the hydrometeors only for radar, the one type that reads them
        self.slot_cloud = cloud_cv_options if radar is not None else 0
        if hasattr(self.model, "hydro_slots"):
            self.model.hydro_slots = bool(self.slot_cloud)
        for xb, grid in self.slots:
            t4.check_supported(xb, grid)
            if xb["t"].shape != xb0["t"].shape:
                raise ValueError(f"a slot is on {xb['t'].shape}, the start on {xb0['t'].shape}")
        kte = xb0["t"].shape[2]
        self.terms = [FlatObsTerm(fm.concat([fm.slot(iv, n)], kte=kte), self.slots[n][0], libm=libm)
                      for n in range(self.nslots)]
        if device_obs is None:
            device_obs = device_obs_default()
        if device_obs:   # the host stencil's serial scatter as the device's ordered gather: the same words
            self.terms = [_DeviceSlot(t) if t.term.xtoxa is None else t for t in self.terms]
        if lightning is not None:   # WRFDA's lightning (obNN.lightning): each slot's H' about its own xb, xa%w live
            from .lightning_wrfda import LightningTerm

            if len(lightning.plocal["lightning"]) - 1 != self.nslots:
                raise ValueError(f"{self.nslots} slots but {len(lightning.plocal['lightning']) - 1} lightning slots")
            self.terms = [_SlotTerm([t, LightningTerm(fm.slot(lightning, n), self.slots[n][0], with_w=True)])
                          for n, t in enumerate(self.terms)]
        if radar is not None:   # WRFDA's radar (obNN.radar): each slot's H' about its own xb, xa%w live
            from .radar_wrfda import RadarTerm

            n = 1 if radar.plocal is None else len(radar.plocal["radar"]) - 1
            if n != self.nslots:
                raise ValueError(f"{self.nslots} slots but {n} radar slots")
            self.terms = [_SlotTerm([*getattr(t, "parts", [t]),
                                     RadarTerm(fm.slot(radar, n), self.slots[n][0], with_w=True,
                                               with_hydro=bool(cloud_cv_options))])
                          for n, t in enumerate(self.terms)]
        self.offsets = np.concatenate([[0], np.cumsum([t.size for t in self.terms])]).astype(np.int64)
        #: The radiances (:func:`~woof.da.var.radiance.radiance_term_slots`'s term,
        #: each batch about its slot's first guess), after the conventional slots in ``y``.
        self.radiance = radiance
        if radiance is not None and any(not 0 <= b.slot < self.nslots for b in radiance.batches):
            raise ValueError(f"a radiance batch is in a slot outside 1..{self.nslots}")
        self.nconv = int(self.offsets[-1])
        self.size = self.nconv + (0 if radiance is None else int(radiance.m))
        parts = list(self.terms) + ([] if radiance is None else [radiance])
        cat = (lambda name, dt: np.concatenate([np.asarray(getattr(t, name)) for t in parts]).astype(dt)
               if parts else np.zeros(0, dt))
        self.d = cat("d", np.float64)
        self.err = cat("err", np.float64)
        self.mask = cat("mask", bool)
        #: the observations' share of ``y`` (the ``Jc`` entries follow)
        self.obs_size = self.size
        self._groups = slot_jo_groups(self.terms, self.offsets)
        if self.radiance is not None:   # da_jo_and_grady_rad: per sensor, pixels n = 1 .. num_rad (slot order)
            for kind, variables in self.radiance.jo_split():
                self._groups.append((kind, [(var, self.nconv + np.asarray(idx, dtype=np.int64))
                                            for var, idx in variables]))
        self.lbc_end = lbc_end
        if lbc_end is not None and radiance is not None and radiance.control_size:
            raise NotImplementedError("4D-Var with var4d_lbc and VarBC on the radiances is not ported: both are "
                                      "a control block of the 4D term (Jl and Jp); run one or the other")
        if lbc_end is not None:
            xbe, gride, ue = lbc_end
            t4.check_supported(xbe, gride)
            if xbe["t"].shape != xb0["t"].shape:
                raise ValueError(f"the end-of-window first guess is on {xbe['t'].shape}, the start on "
                                 f"{xb0['t'].shape}")
        self.jcdfi = None
        if jcdfi is not None and jcdfi.active:
            self._setup_jcdfi(jcdfi, jc_coef)

    # ------------------------------------------------ the control block: Jl's (var4d_lbc) or VarBC's (Jp)

    @property
    def control_key(self) -> str:
        return "var4d_lbc" if self.lbc_end is not None else "varbc"

    @property
    def control_term(self) -> str:
        return "jl" if self.lbc_end is not None else "jp"

    @property
    def control_size(self) -> int:
        """``Jl``'s block (``be%cv%size_jl``): ``U``'s size under ``var4d_lbc``; else VarBC's, with radiances."""
        if self.lbc_end is not None:
            return int(self.lbc_end[2].cv_size)
        return 0 if self.radiance is None else int(self.radiance.control_size)

    def jp(self, v) -> float:
        """``j % jl = 0.5 * da_dot_cv(cv_xhat_jl, cv_xhat_jl)`` (da_calculate_j.inc:220), or VarBC's ``Jp``."""
        if self.lbc_end is None:
            return self.radiance.jp(v)
        v = np.asarray(v, dtype=np.float64)
        return 0.5 * float(np.dot(v, v))

    def jp_grad(self, v):
        """``grad_jl = cv(jl_start:jl_end)`` (da_calculate_gradj.inc:217), or VarBC's."""
        if self.lbc_end is None:
            return self.radiance.jp_grad(v)
        return np.array(v, dtype=np.float64)

    def end_increment(self, v) -> dict:
        """``x6a``: the end of the window's increment from ``Jl``'s control ``v``
        (``da_transform_vtox`` about ``fg02``)."""
        return self.lbc_end[2].apply(np.asarray(v, dtype=np.float64))["xa"]

    def end_tl(self, v) -> dict:
        """The end's TL state from ``Jl``'s control ``v``: :func:`xa_to_tl_lbc` of :meth:`end_increment`."""
        xbe, gride, _ = self.lbc_end
        return xa_to_tl_lbc(self.end_increment(v), xbe, gride)

    def _setup_jcdfi(self, jcdfi, coef) -> None:
        """``Jc``'s entries after the observations: ``sqrt(penalty w)`` per
        point with positive weight (:func:`woof.da.var.jcdfi.jc_weights`),
        zero innovation, unit error; Jo group ``"jcdfi"``."""
        from . import jcdfi as jm

        if coef is None:
            raise ValueError("jcdfi: the filter's coefficients (jc_coef) are needed")
        if not callable(getattr(self.model, "tl_jcdfi", None)):
            raise TypeError(f"jcdfi: {type(self.model).__name__} has no tl_jcdfi (the TL model's DFI accumulation)")
        xb0, _ = self.start
        nx, ny, nz = xb0["t"].shape
        shapes = {"u_2": (nx + 1, ny, nz), "v_2": (nx, ny + 1, nz), "t_2": (nx, ny, nz), "p": (nx, ny, nz)}
        weights = jm.jc_weights(xb0, shapes, region=jcdfi.region)
        self.jcdfi = jcdfi
        self.jc_coef = np.asarray(coef, dtype=np.float64)
        self.jc_shapes = shapes
        self._jc = {}
        off = self.size
        group = []
        for name in jm.JC_FIELDS:
            w = weights[name].ravel()
            idx = np.flatnonzero(w > 0.0)
            self._jc[name] = (off, idx, np.sqrt(jcdfi.penalty * w[idx]))
            group.append(({"u_2": "u", "v_2": "v", "t_2": "t", "p": "p"}[name],
                          np.arange(off, off + idx.size, dtype=np.int64)))
            off += idx.size
        n = off - self.size
        self.size = off
        self.d = np.concatenate([self.d, np.zeros(n)])
        self.err = np.concatenate([self.err, np.ones(n)])
        self.mask = np.concatenate([self.mask, np.ones(n, dtype=bool)])
        self._groups = self._groups + [("jcdfi", group)]
        #: ``Jc`` joins ``J`` and its gradient (``jcdfi_use``); otherwise it is only reported
        self.jc_use = bool(jcdfi.use)

    def _jc_adjoint(self, y) -> tuple:
        """``(coef, a)`` for the model's ``ad(jcdfi=)``: da_transform_vtoy_adj.inc:60-86's
        ``Jc`` part of ``y``, which ``jcdfi_add_forcing`` adds at every step."""
        aj = {}
        for name, (off, idx, s) in self._jc.items():
            a = np.zeros(int(np.prod(self.jc_shapes[name])))
            a[idx] = s * y[off:off + idx.size]
            aj[name] = a.reshape(self.jc_shapes[name])
        return self.jc_coef, aj

    def jo_split(self):
        return self._groups

    def tl(self, x: dict):
        xb0, grid0 = self.start
        x0 = {k: _host64(x[k]) for k in ("u", "v", "t", "q", "psfc") + self.hydro_keys}
        g0 = t4.xa_to_tl(x0, xb0, grid0, press=self.press, ph=self.ph, cloud_cv_options=self.cloud_cv_options)
        kw = {}
        if self.lbc_end is not None:
            v = x.get(self.control_key)
            v = np.zeros(self.control_size) if v is None else _host64(v)
            kw["g_end"] = self.end_tl(v)
        out = np.zeros(self.size, dtype=np.float64)
        if self.jcdfi is not None:
            gs, acc = self.model.tl_jcdfi(g0, self.nslots, self.jc_coef, **kw)
            for name, (off, idx, s) in self._jc.items():
                out[off:off + idx.size] = s * np.asarray(acc[name], dtype=np.float64).ravel()[idx]
        else:
            gs = self.model.tl(g0, self.nslots, **kw)
        xas = [None] * self.nslots
        for n in range(self.nslots - 1, -1, -1):  # WRFDA's slot loop, last to first
            xb, grid = self.slots[n]
            xa = t4.tl_to_xa(gs[n], xb, grid, cloud_cv_options=self.slot_cloud)
            xa["rho"] = pt_to_rho_lin(xa, xb)
            out[self.offsets[n]:self.offsets[n + 1]] = self.terms[n].tl(xa)
            if self.radiance is not None:   # only the radiance term reads the slots' states
                xas[n] = xa
        if self.radiance is not None:
            # da_transform_xtoy_crtm in each slot's pass, about that slot's xa;
            # da_varbc_tl once after the loop (da_transform_vtoy.inc:231)
            v = x.get("varbc")
            out[self.nconv:self.obs_size] = self.radiance.tl_slots(xas, None if v is None else _host64(v))
        return out

    def ad(self, y) -> dict:
        y = _host64(y)
        forcings = [None] * self.nslots
        rad, vgrad = (None, None)
        if self.radiance is not None:   # the radiances sit between the conventional slots and Jc's entries
            rad, vgrad = self.radiance.ad_slots(y[self.nconv:self.obs_size], self.nslots)
        for n in range(self.nslots):  # da_transform_vtoy_adj: first to last
            xb, grid = self.slots[n]
            a = self.terms[n].ad(y[self.offsets[n]:self.offsets[n + 1]])
            nx, ny, nz = xb["t"].shape
            a = {k: _host64(a[k]) if k in a else np.zeros((nx, ny) if k == "psfc" else (nx, ny, nz))
                 for k in ("u", "v", "t", "q", "psfc", "p", "rho") + tuple(k for k in ("w",) + HYDRO_KEYS if k in a)}
            if rad is not None:   # da_transform_xtoy_crtm_adj in the slot's xtoy_adj
                for k in rad[n]:   # t, q (and psfc with the surface-pressure Jacobian)
                    a[k] = a[k] + rad[n][k]
            a = pt_to_rho_adj(a, xb)
            del a["rho"]
            forcings[n] = t4.tl_to_xa_adj(a, xb, grid, cloud_cv_options=self.slot_cloud)
        if self.jcdfi is not None and self.jc_use:   # da_transform_vtoy_adj.inc:60-86, then jcdfi_add_forcing
            a0 = dict(self.model.ad(forcings, jcdfi=self._jc_adjoint(y)))
        else:
            a0 = dict(self.model.ad(forcings))
        a_end = a0.pop("end", None)
        xb0, grid0 = self.start
        ax = t4.xa_to_tl_adj(a0, xb0, grid0, press=self.press, ph=self.ph, cloud_cv_options=self.cloud_cv_options)
        nx, ny, nz = xb0["t"].shape
        out = {k: ax[k] for k in ("u", "v", "t", "q", "psfc")}
        out["p"] = np.zeros((nx, ny, nz))
        out["rho"] = np.zeros((nx, ny, nz))
        assert set(out) == set(XA_KEYS)
        for k in self.hydro_keys:   # a species the model does not carry moves nothing
            out[k] = ax[k] if k in ax else np.zeros((nx, ny, nz))
        if self.lbc_end is not None:   # da_transform_vtoy_adj.inc:180-200
            xbe, gride, ue = self.lbc_end
            if a_end is None:   # a model without boundaries: the end moves nothing
                out[self.control_key] = np.zeros(self.control_size)
            else:
                a6 = xa_to_tl_lbc_adj(a_end, xbe, gride)
                a6["p"] = np.zeros((nx, ny, nz))
                a6["rho"] = np.zeros((nx, ny, nz))
                # the end's hydrometeors have no boundary table (da_transfer_xatowrftl_lbc has only g_qv)
                a6.update({k: np.zeros((nx, ny, nz)) for k in self.hydro_keys})
                out[self.control_key] = np.asarray(ue.adjoint(a6)["cv"], dtype=np.float64)
        if vgrad is not None:
            out["varbc"] = vgrad
        return out
