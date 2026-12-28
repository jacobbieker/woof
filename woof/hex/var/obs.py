"""The observation term of a hex variational analysis: IODA obs spaces, GeoVaLs and UFO operators.

:class:`HexObsTerm` implements :class:`woof.da.var.cost.ObsTerm` over one or more obs spaces, the
way ``oops::Observers`` / ``ufo::ObsOperator`` / ``ufo::LinearObsOperator`` do in MPAS-JEDI
4.0.1:

* H(x) is the nonlinear operator on the background's GeoVaLs (:func:`~woof.hex.var.geovals.get_values`);
* ``tl`` is ``LinearGetValues`` (the linear ``Model2GeoVars`` then the interpolation) followed by the
  linear operator about the background's GeoVaLs, ``ad`` its adjoint.  The linear operator may be
  another operator than the nonlinear one (``linear obs operator``; ``SfcCorrected`` needs it);
* the vector ``y`` is every obs space's ``ioda::ObsVector`` (location-major,
  ``index = location * nvars + variable``) one after another;
* ``mask`` is "ObsValue, ObsError and H(x) present and the location interpolated", ``d`` the
  innovation ObsValue - H(x) and ``err`` ``ObsError`` (zero and one where masked out).  Without
  ``filters`` no QC runs (H2a's ctests are ``hofx3d`` and filter-free), so ``mask`` is what ``Jo``
  sums over.
* with ``filters`` (an obs space's ``obs filters``, :mod:`.filters`, H2c) the UFO filters run
  about this state at the given outer-loop ``iteration`` on the obs space's
  :class:`~.filters.QCState` (kept across loops by the caller); ``mask`` then also needs the QC
  flag to pass and ``err`` is the filters' effective error;
* with ``varqc`` (opt-in: ``{huber: delta}``, ``{andersson_jarvinen: {...}}`` or ``{student_t: {nu}}``)
  ``err`` is the reweighted error about this state and :meth:`HexObsTerm.jo_nonlinear` the robust
  Jo (:mod:`.filters`);
* ``linearisation="full"`` (opt-in, :mod:`.fulltl`) minimises with the derivative of the nonlinear
  operator about each observation's own state; an obs space's ``linear_operator`` is then not used.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from . import varchange as vc
from .geometry import HexVarGeometry
from .geovals import GeoVaLsRefusal, LinearGetValues, get_values
from .interp import MISSING, BarycentricInterpolator
from .ioda import ObsSpace
from .filters import FilterData, ObsFilters, QCState, huber_error, huber_rho, varqc_options
from .fulltl import FullLinearGetValues, check_linearisation, full_operator
from .ufo import Operator, OperatorRefusal, make_operator


@dataclass
class ObsSpaceConfig:
    """One ``observers`` entry: the obs space, its simulated variables and operator blocks."""

    obs: ObsSpace
    simulated: Sequence[str]
    operator: Mapping
    linear_operator: Mapping | None = None
    filters: Sequence[Mapping] = ()
    varqc: Mapping | None = None


class _Space:
    def __init__(self, geom, state, cfg: ObsSpaceConfig, mode: str, qc: QCState | None = None,
                 iteration: int = 0, linearisation: str = "ufo"):
        full = check_linearisation(linearisation) == "full"
        self.name = cfg.obs.name
        self.obs = cfg.obs
        self.simulated = tuple(cfg.simulated)
        self.nl: Operator = make_operator(cfg.operator, self.simulated, mode=mode)
        self.lin: Operator = (full_operator(self.nl) if full
                              else make_operator(cfg.linear_operator, self.simulated, mode=mode)
                              if cfg.linear_operator else self.nl)
        if not self.lin.has_linear:
            raise OperatorRefusal(f"{self.name}: {type(self.lin).__name__} has no linear operator in UFO; "
                                  "give a linear obs operator (MPAS-JEDI uses Identity)")
        lat, lon = cfg.obs.get_f64("MetaData", "latitude"), cfg.obs.get_f64("MetaData", "longitude")
        self.interp = BarycentricInterpolator.build(geom, lat, lon, mode=mode)
        traj = None if isinstance(state, Mapping) else state    # FGAT: a fgat.Trajectory
        if traj is not None:
            slot, self.interp = traj.locate(cfg.obs, self.interp)
        self.filters = ObsFilters(cfg.filters or (), self.simulated)
        parsed = varqc_options(cfg.varqc)
        self.huber = parsed.delta if parsed is not None and parsed.family == "huber" else None
        self.varqc = None if parsed is None or parsed.is_gaussian else parsed   # the robust norm in use
        names = tuple(dict.fromkeys((*self.nl.geovars, *self.lin.geovars, *sorted(self.filters.geovars()))))
        self.geovals = (get_values(geom, state, self.interp, names) if traj is None
                        else traj.get_values(geom, self.interp, names, slot))
        for g in dict.fromkeys((*self.nl.optional_geovars, *self.lin.optional_geovars)):
            try:                                              # trajectory-only: skipped when the state lacks it
                self.geovals.update(get_values(geom, state, self.interp, (g,)) if traj is None
                                    else traj.get_values(geom, self.interp, (g,), slot))
            except GeoVaLsRefusal:
                pass
        self.qc = None
        if self.filters:
            self.qc = qc if qc is not None else QCState.initial(cfg.obs, self.simulated)
            data = FilterData(cfg.obs, self.simulated, self.qc, mode)
            self.filters.pre(data, iteration)
            data.geovals = self.geovals
            self.filters.prior(data, iteration)
        self.hofx = self.nl.simulate(self.geovals, cfg.obs)
        self.lin.set_trajectory(self.geovals, cfg.obs)
        if full:
            self.lgv = (FullLinearGetValues(geom, state, self.interp, self.lin.linear_geovars) if traj is None
                        else traj.full_linear_get_values(geom, self.interp, self.lin.linear_geovars, slot))
        else:
            self.lgv = (LinearGetValues(geom, state, self.interp, self.lin.linear_geovars) if traj is None
                        else traj.linear_get_values(geom, self.interp, self.lin.linear_geovars, slot))
        n = cfg.obs.n_locs
        nv = len(self.simulated)
        yo = np.stack([cfg.obs.get_f64("ObsValue", v) for v in self.simulated], axis=1).reshape(n, nv)
        err = np.stack([cfg.obs.get_f64("ObsError", v) if cfg.obs.has("ObsError", v) else np.full(n, MISSING)
                        for v in self.simulated], axis=1).reshape(n, nv)
        # the linear operator about this trajectory may lack a row the nonlinear one has (e.g. a
        # linear VertInterp under a nonlinear Identity): such a row is masked out of Jo
        lin_ok = self.lin.tl(self.lgv.tl({})).reshape(n, nv) != MISSING
        if self.filters:
            hx = np.asarray(self.hofx, dtype=np.float64).reshape(n, nv)
            data.hofx = np.where(np.isfinite(hx) & self.interp.valid[:, None], hx, MISSING)
            self.filters.post(data, iteration)
            err = self.qc.error_f64()
        ok = ((yo != MISSING) & (err != MISSING) & (self.hofx != MISSING) & np.isfinite(yo) & np.isfinite(err)
              & np.isfinite(self.hofx) & (err > 0) & lin_ok & self.interp.valid[:, None])
        if self.filters:
            ok &= self.qc.flags == 0
        self.yo, self.mask = yo.ravel(), ok.ravel()
        self.d = np.where(self.mask, yo.ravel() - self.hofx.ravel(), 0.0)
        self.err_obs = np.where(self.mask, err.ravel(), 1.0)
        self.err = (huber_error(self.err_obs, self.d, self.huber) if self.huber
                    else self.varqc.error(self.err_obs, self.d) if self.varqc else self.err_obs)
        self.size = n * nv

    def jo_nonlinear(self) -> float:
        """Jo about this state: 0.5 sum z^2, or the robust norm with ``varqc``."""

        z = np.where(self.mask, self.d / self.err_obs, 0.0)
        if self.huber:
            return float(np.sum(np.where(self.mask, huber_rho(z, self.huber), 0.0)))
        if self.varqc:
            return float(np.sum(np.where(self.mask, self.varqc.rho(z), 0.0)))
        return 0.5 * float(np.dot(z, z))

    def tl(self, x):
        dy = self.lin.tl(self.lgv.tl(x)).ravel()
        return np.where(self.mask, dy, 0.0)

    def ad(self, y, keys):
        dy = np.where(self.mask, np.asarray(y, dtype=np.float64), 0.0).reshape(-1, len(self.simulated))
        return self.lgv.ad(self.lin.ad(dy), keys)


def space_keys(spaces) -> list[str]:
    """One key per obs space: its name, or ``name[i]`` (i its position) when the name repeats."""
    names = [s.name for s in spaces]
    return [n if names.count(n) == 1 else f"{n}[{i}]" for i, n in enumerate(names)]


class HexObsTerm:
    """:class:`woof.da.var.cost.ObsTerm` over hex obs spaces (binary64 NumPy).

    ``x`` is an analysis increment (JEDI names, (nCells, nlev) bottom-up or (nCells,), keys from
    ``analysis_variables``); a variable the increment lacks is zero.

    The term is standalone until H3: :class:`woof.da.var.cost.VarCost` still keeps only WRFDA's
    ``XA_KEYS`` on its adjoint path, so a hex U (JEDI-named cell fields) and the solver's field
    contract arrive together with the hex 3D-Var driver."""

    def __init__(self, geom: HexVarGeometry, state: Mapping[str, np.ndarray], spaces: Sequence[ObsSpaceConfig], *,
                 mode: str = "correct", analysis_variables: Sequence[str] = vc.ANALYSIS_VARIABLES,
                 qc: Sequence[QCState | None] | None = None, iteration: int = 0, linearisation: str = "ufo"):
        self.mode = mode
        self.keys = tuple(analysis_variables)
        qc = list(qc) if qc is not None else [None] * len(spaces)
        if len(qc) != len(spaces):
            raise ValueError(f"{len(spaces)} obs spaces, {len(qc)} QC states")
        self.spaces = [_Space(geom, state, c, mode, q, iteration, linearisation) for c, q in zip(spaces, qc)]
        self.offsets = np.cumsum([0] + [s.size for s in self.spaces])
        self.d = np.concatenate([s.d for s in self.spaces]) if self.spaces else np.zeros(0)
        self.err = np.concatenate([s.err for s in self.spaces]) if self.spaces else np.zeros(0)
        self.err_obs = np.concatenate([s.err_obs for s in self.spaces]) if self.spaces else np.zeros(0)
        self.names = space_keys(self.spaces)
        self.mask = np.concatenate([s.mask for s in self.spaces]) if self.spaces else np.zeros(0, dtype=bool)
        self._shapes = {"cell": geom.n_cells, "level": geom.n_levels}

    @property
    def qc_states(self) -> list[QCState | None]:
        """Each obs space's QC state (None without filters), to carry into the next loop."""

        return [s.qc for s in self.spaces]

    def jo_nonlinear(self) -> dict[str, float]:
        """Jo per obs space, keyed by :attr:`names` (a repeated space name gets ``name[i]``)."""
        return {k: s.jo_nonlinear() for k, s in zip(self.names, self.spaces)}

    @property
    def hofx(self) -> np.ndarray:
        return np.concatenate([s.hofx.ravel() for s in self.spaces])

    def tl(self, x: Mapping[str, np.ndarray]) -> np.ndarray:
        x = {k: np.asarray(v, dtype=np.float64) for k, v in x.items()}
        return np.concatenate([s.tl(x) for s in self.spaces]) if self.spaces else np.zeros(0)

    def ad(self, y) -> dict[str, np.ndarray]:
        y = np.asarray(y, dtype=np.float64)
        n, nlev = self._shapes["cell"], self._shapes["level"]
        out = {k: np.zeros(n if vc.is_surface(k) else (n, nlev)) for k in self.keys}
        for s, a, b in zip(self.spaces, self.offsets[:-1], self.offsets[1:]):
            for k, v in s.ad(y[a:b], self.keys).items():
                out[k] = out[k] + v
        return out

    def jo_split(self) -> list:
        groups = []
        for s, a in zip(self.spaces, self.offsets[:-1]):
            nv = len(s.simulated)
            groups.append((s.name, [(v, a + np.arange(j, s.size, nv)) for j, v in enumerate(s.simulated)]))
        return groups
