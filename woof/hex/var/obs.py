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
  innovation ObsValue - H(x) and ``err`` ``ObsError`` (zero and one where masked out).  No QC filter
  runs (H2a's ctests are ``hofx3d`` and filter-free), so ``mask`` is what ``Jo`` sums over.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from . import varchange as vc
from .geometry import HexVarGeometry
from .geovals import LinearGetValues, get_values
from .interp import MISSING, BarycentricInterpolator
from .ioda import ObsSpace
from .ufo import Operator, OperatorRefusal, make_operator


@dataclass
class ObsSpaceConfig:
    """One ``observers`` entry: the obs space, its simulated variables and operator blocks."""

    obs: ObsSpace
    simulated: Sequence[str]
    operator: Mapping
    linear_operator: Mapping | None = None


class _Space:
    def __init__(self, geom, state, cfg: ObsSpaceConfig, mode: str):
        self.name = cfg.obs.name
        self.obs = cfg.obs
        self.simulated = tuple(cfg.simulated)
        self.nl: Operator = make_operator(cfg.operator, self.simulated, mode=mode)
        self.lin: Operator = (make_operator(cfg.linear_operator, self.simulated, mode=mode)
                              if cfg.linear_operator else self.nl)
        if not self.lin.has_linear:
            raise OperatorRefusal(f"{self.name}: {type(self.lin).__name__} has no linear operator in UFO; "
                                  "give a linear obs operator (MPAS-JEDI uses Identity)")
        lat, lon = cfg.obs.get_f64("MetaData", "latitude"), cfg.obs.get_f64("MetaData", "longitude")
        self.interp = BarycentricInterpolator.build(geom, lat, lon, mode=mode)
        names = tuple(dict.fromkeys((*self.nl.geovars, *self.lin.geovars)))
        self.geovals = get_values(geom, state, self.interp, names)
        self.hofx = self.nl.simulate(self.geovals, cfg.obs)
        self.lin.set_trajectory(self.geovals, cfg.obs)
        self.lgv = LinearGetValues(geom, state, self.interp, self.lin.linear_geovars)
        n = cfg.obs.n_locs
        nv = len(self.simulated)
        yo = np.stack([cfg.obs.get_f64("ObsValue", v) for v in self.simulated], axis=1).reshape(n, nv)
        err = np.stack([cfg.obs.get_f64("ObsError", v) if cfg.obs.has("ObsError", v) else np.full(n, MISSING)
                        for v in self.simulated], axis=1).reshape(n, nv)
        # the linear operator about this trajectory may lack a row the nonlinear one has (e.g. a
        # linear VertInterp under a nonlinear Identity): such a row is masked out of Jo
        lin_ok = self.lin.tl(self.lgv.tl({})).reshape(n, nv) != MISSING
        ok = ((yo != MISSING) & (err != MISSING) & (self.hofx != MISSING) & np.isfinite(yo) & np.isfinite(err)
              & np.isfinite(self.hofx) & (err > 0) & lin_ok & self.interp.valid[:, None])
        self.yo, self.mask = yo.ravel(), ok.ravel()
        self.d = np.where(self.mask, yo.ravel() - self.hofx.ravel(), 0.0)
        self.err = np.where(self.mask, err.ravel(), 1.0)
        self.size = n * nv

    def tl(self, x):
        dy = self.lin.tl(self.lgv.tl(x)).ravel()
        return np.where(self.mask, dy, 0.0)

    def ad(self, y, keys):
        dy = np.where(self.mask, np.asarray(y, dtype=np.float64), 0.0).reshape(-1, len(self.simulated))
        return self.lgv.ad(self.lin.ad(dy), keys)


class HexObsTerm:
    """:class:`woof.da.var.cost.ObsTerm` over hex obs spaces (binary64 NumPy).

    ``x`` is an analysis increment (JEDI names, (nCells, nlev) bottom-up or (nCells,), keys from
    ``analysis_variables``); a variable the increment lacks is zero.

    The term is standalone until H3: :class:`woof.da.var.cost.VarCost` still keeps only WRFDA's
    ``XA_KEYS`` on its adjoint path, so a hex U (JEDI-named cell fields) and the solver's field
    contract arrive together with the hex 3D-Var driver."""

    def __init__(self, geom: HexVarGeometry, state: Mapping[str, np.ndarray], spaces: Sequence[ObsSpaceConfig], *,
                 mode: str = "correct", analysis_variables: Sequence[str] = vc.ANALYSIS_VARIABLES):
        self.mode = mode
        self.keys = tuple(analysis_variables)
        self.spaces = [_Space(geom, state, c, mode) for c in spaces]
        self.offsets = np.cumsum([0] + [s.size for s in self.spaces])
        self.d = np.concatenate([s.d for s in self.spaces]) if self.spaces else np.zeros(0)
        self.err = np.concatenate([s.err for s in self.spaces]) if self.spaces else np.zeros(0)
        self.mask = np.concatenate([s.mask for s in self.spaces]) if self.spaces else np.zeros(0, dtype=bool)
        self._shapes = {"cell": geom.n_cells, "level": geom.n_levels}

    @property
    def hofx(self) -> np.ndarray:
        return np.concatenate([s.hofx.ravel() for s in self.spaces])

    def tl(self, x: Mapping[str, np.ndarray]) -> np.ndarray:
        x = {k: np.asarray(v, dtype=np.float64) for k, v in x.items()}
        return np.concatenate([s.tl(x) for s in self.spaces]) if self.spaces else np.zeros(0)

    def ad(self, y) -> dict[str, np.ndarray]:
        y = np.asarray(y, dtype=np.float64)
        n, nlev = self._shapes["cell"], self._shapes["level"]
        out = {k: np.zeros(n if k in vc.SURFACE else (n, nlev)) for k in self.keys}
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
