"""WRFDA's innovation/QC path and operators on hex columns (H2b).

WRFDA's observation chain (:mod:`woof.da.var.obs_wrfda` reading ``obs_gts`` ASCII,
:mod:`woof.da.var.innov_wrfda` for ``da_get_innov_vector`` with its ``check_max_iv`` and per-type QC,
:mod:`woof.da.var.obsop_wrfda` for H' and H'^T) works on the *column at each report*: the horizontal
weights are applied first, then the vertical position (``da_to_zk``) and the vertical interpolation.  A
hex mesh differs only in the horizontal step, so this module supplies the column through a provider and
reuses the WRFDA code unchanged:

* :class:`HexColumnProvider` is the ``proj`` argument of ``read_obs_ascii`` (``llxy``, ``ffdduv``, the
  domain bounds).  ``llxy`` records the report's latitude and longitude and hands the reader a *virtual
  tile* position: report ``r`` sits at WRFDA's 1-based ``(i, j) = (2r + 1, 1)`` with ``dx = dy = 0``.
  Winds are earth-relative (a hex mesh has no map rotation).
* :meth:`HexColumnProvider.tile` puts the barycentric column of a hex cell field (OOPS'
  ``UnstructuredInterpolator``, :mod:`woof.hex.var.interp`) at all four corners of the report's virtual 2x2
  block, so WRFDA's bilinear ``dym*(dxm*f + dx*f1) + dy*(...)`` with ``dx = dy = 0`` returns the column word
  for word.  The WRF route's own code therefore runs on hex columns, and a hex column copied from a WRF
  column gives the WRF route's words.  The ``2r`` spacing keeps the adjoint scatter's waves independent.
* :class:`HexWrfdaObsTerm` is the observation term: first guess on the virtual tile, ``innovations``,
  :class:`~woof.da.var.obsop_wrfda.FlatObsTerm`.  ``tl`` gathers the hex increment to the tile, ``ad``
  scatters back through the barycentric adjoint.  Reports with no interior stencil (outside the mesh, or
  on a limited-area mesh touching ``bdyMaskCell != 0``) get ``qc = -88`` and drop out of ``Jo`` and of
  H' and H'^T.

The x-space of WRFDA's H' (``u v t q psfc p rho``) comes from the hex increment (JEDI names
``eastward_wind``, ``northward_wind``, ``air_temperature``, ``water_vapor_mixing_ratio_wrt_moist_air``,
``air_pressure_at_surface``).  Pressure comes from ``air_pressure`` in the increment, or from the hex
hydrostatic balance (:class:`~woof.hex.var.varchange.AnalysisToModel`) given as ``balance``; the density
increment is ``da_transform_xtoxa``'s ``rho_b (p'/p_b - T'/T_b)``.

The derived first-guess fields (``rho = p / (R T (1 + 0.608 q))``, refractivity, precipitable water) follow
``da_setup_firstguess`` on the hex cells, then are interpolated like the rest.  The tile costs
``2 * nreports`` columns per field, so it suits up to a few 1e5 reports.

Everything is binary64 NumPy.  Derived from WRFDA 4.7.1 (public domain) and the H2a interpolation.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from woof.da.var import innov_wrfda as iw
from woof.da.var import obs_wrfda as ow
from woof.da.var import obsop_wrfda as oo

from . import varchange as vc
from .geometry import HexVarGeometry
from .interp import BarycentricInterpolator

GAS_CONSTANT = 287.0
#: the tile has these indices: report r at i = 2r + 1 (1-based), j = 1
_BIG = 2 ** 62


class HexColumnsRefusal(ValueError):
    """A state or request the WRFDA-on-hex path does not support."""


def _need(state: Mapping[str, np.ndarray], name: str, why: str) -> np.ndarray:
    if name not in state:
        raise HexColumnsRefusal(f"the state has no {name!r} (needed for {why})")
    return np.asarray(state[name], dtype=np.float64)


def derived_fields(p: np.ndarray, t: np.ndarray, q: np.ndarray, hf: np.ndarray) -> dict[str, np.ndarray]:
    """The first-guess fields WRFDA derives from ``p, t, q`` (and ``hf``, ``kz+1`` levels on the last axis).

    Works on any leading shape, so the WRF-route tests build theirs with the same expressions."""

    rho = p / (GAS_CONSTANT * t * (1.0 + 0.608 * q))
    ref = 0.776 * p / t * (1.0 + oo.COEFF * q / (t * (0.622 + 0.378 * q)))
    tpw = np.zeros(p.shape[:-1])
    for k in range(p.shape[-1]):
        tpw = tpw + (hf[..., k + 1] - hf[..., k]) * q[..., k] * rho[..., k]
    return {"rho": rho, "ref": ref, "reflog": np.log(ref), "tpw": 0.1 * tpw}


class HexColumnProvider:
    """``proj`` for :func:`woof.da.var.obs_wrfda.read_obs_ascii` on a hex mesh, and the column gatherer."""

    def __init__(self, geom: HexVarGeometry, *, mode: str = "correct", libm: str = "correctly-rounded"):
        self.geom = geom
        self.mode = mode
        self.libm = libm
        self.ide, self.jde = _BIG, 2
        self.lat: list[float] = []
        self.lon: list[float] = []
        self._interp: BarycentricInterpolator | None = None
        self._interp_n = -1

    # ------------------------------------------------------------------ the reader's proj
    def llxy(self, lat: float, lon: float) -> tuple[float, float]:
        n = len(self.lat)
        self.lat.append(float(lat))
        self.lon.append(float(lon))
        return float(2 * n + 1), 1.0

    def ffdduv(self, speed: float, direction: float, lon: float) -> tuple[float, float]:
        """``da_ffdduv`` without a map rotation: earth-relative u, v from speed and direction."""

        cm = ow._libm(self.libm)
        aearth = direction / (180.0 / ow.PI)
        return -speed * cm.sin(aearth), -speed * cm.cos(aearth)

    def read_obs_ascii(self, path, **kw) -> ow.WrfdaObs:
        """:func:`woof.da.var.obs_wrfda.read_obs_ascii` with this provider as the projection."""

        return ow.read_obs_ascii(path, self, **kw)

    def adopt(self, obs: ow.WrfdaObs) -> ow.WrfdaObs:
        """Place already-built reports (``info`` with ``lat`` and ``lon``) on the virtual tile, in place."""

        for t in obs.types.values():
            n = t.nlocal
            lat, lon = np.asarray(t.info["lat"], dtype=np.float64), np.asarray(t.info["lon"], dtype=np.float64)
            first = len(self.lat)
            self.lat += lat.tolist()
            self.lon += lon.tolist()
            t.info["i"] = 2 * (first + np.arange(n, dtype=np.int64)) + 1
            t.info["j"] = np.ones(n, dtype=np.int64)
            t.info["dx"], t.info["dy"] = np.zeros(n), np.zeros(n)
            t.info["dxm"], t.info["dym"] = np.ones(n), np.ones(n)
        return obs

    # ------------------------------------------------------------------ the stencils
    @property
    def n_records(self) -> int:
        return len(self.lat)

    @property
    def interp(self) -> BarycentricInterpolator:
        if self._interp is None or self._interp_n != self.n_records:
            if self.n_records == 0:
                raise HexColumnsRefusal("no report was located")
            self._interp = BarycentricInterpolator.build(self.geom, self.lat, self.lon, mode=self.mode)
            self._interp_n = self.n_records
        return self._interp

    def set_interpolator(self, interp: BarycentricInterpolator) -> None:
        """Use a given stencil set (one per located report), e.g. a pre-built or hand-set one."""

        if interp.n_locs != self.n_records:
            raise HexColumnsRefusal(f"{interp.n_locs} stencils for {self.n_records} located reports")
        self._interp, self._interp_n = interp, self.n_records

    @property
    def valid(self) -> np.ndarray:
        return self.interp.valid

    def _donor(self) -> np.ndarray:
        v = self.valid
        rows = np.where(v, np.arange(v.size), v.size)
        first = int(np.argmax(v)) if v.any() else 0
        return np.where(v, rows, first)

    def tile(self, field: np.ndarray) -> np.ndarray:
        """Cell field (nCells[, nlev]) -> virtual tile (2n, 2[, nlev]): the column at every corner of report r's block.

        A report with no stencil gets the first valid report's column (it is masked out afterwards)."""

        f = np.asarray(field, dtype=np.float64)
        col = self.interp.apply(f)
        col = col[self._donor()]
        n = self.n_records
        out = np.empty((2 * n, 2) + col.shape[1:])
        for a in (0, 1):
            for b in (0, 1):
                out[a::2, b] = col
        return out

    def untile(self, g: np.ndarray) -> np.ndarray:
        """Adjoint of :meth:`tile`: virtual tile -> cell field (reports with no stencil contribute nothing)."""

        g = np.asarray(g, dtype=np.float64)
        col = g[0::2, 0] + g[0::2, 1]
        col = col + g[1::2, 0]
        col = col + g[1::2, 1]
        return self.interp.apply_ad(np.where(self.valid.reshape((-1,) + (1,) * (col.ndim - 1)), col, 0.0))

    # ------------------------------------------------------------------ first guess
    def first_guess_cells(self, state: Mapping[str, np.ndarray], *, ptop: float | None = None,
                          need: Sequence[str] = ()) -> dict[str, np.ndarray]:
        """Hex cell fields in WRFDA's ``xb`` layout (``(nCells, nlev)`` bottom-up).

        ``need`` names the obs types, so only what they use is required: the surface types the roughness
        (``surface_roughness_length``), ``satem`` the ``landmask`` (WRF convention, 1 land / 0 water) and ``ptop``."""

        g = self.geom
        if g.zgrid is None:
            raise HexColumnsRefusal("the geometry has no zgrid")
        p, t, q = (_need(state, k, "the first guess") for k in (vc.P, vc.T, vc.SH))
        zg = np.asarray(g.zgrid, dtype=np.float64)
        xb = {"u": _need(state, vc.UZ, "u"), "v": _need(state, vc.UM, "v"), "t": t, "q": q, "p": p,
              "h": g.zmid, "hf": zg}
        xb.update(derived_fields(p, t, q, zg))
        xb["psfc"] = _need(state, vc.PS, "psfc")
        xb["terr"] = zg[:, 0]
        if any(n in iw.SURFACE_TYPES for n in need):
            xb["rough"] = _need(state, "surface_roughness_length", "the surface types' Monin-Obukhov correction")
        else:
            xb["rough"] = np.zeros(g.n_cells)
        if "satem" in need:
            xb["landmask"] = _need(state, "landmask", "satem's land-mask rule")
            if ptop is None:
                raise HexColumnsRefusal("satem needs ptop (the model top pressure)")
        else:
            xb["landmask"] = np.zeros(g.n_cells)
        xb["ptop"] = 0.0 if ptop is None else float(ptop)
        return xb

    def first_guess(self, state: Mapping[str, np.ndarray], **kw) -> dict:
        """:meth:`first_guess_cells` on the virtual tile: WRFDA's ``xb`` for ``innovations``."""

        cells = self.first_guess_cells(state, **kw)
        return {k: (v if k == "ptop" else self.tile(v)) for k, v in cells.items()}


class HexWrfdaObsTerm:
    """WRFDA's innovation/QC and H', H'^T on hex columns, as a :class:`woof.da.var.cost.ObsTerm`.

    ``obs`` holds reports read through ``provider`` (:meth:`HexColumnProvider.read_obs_ascii` or
    :meth:`~HexColumnProvider.adopt`).  ``x`` of :meth:`tl` and the result of :meth:`ad` are hex analysis
    increments (JEDI names, ``(nCells, nlev)`` bottom-up, ``air_pressure_at_surface`` ``(nCells,)``).
    ``balance`` (an :class:`~woof.hex.var.varchange.AnalysisToModel`) supplies the pressure increment from
    ``T, SH, PS``; without it ``x`` must hold ``air_pressure``.
    """

    KEYS = (vc.UZ, vc.UM, vc.T, vc.SH, vc.PS)

    def __init__(self, provider: HexColumnProvider, obs: ow.WrfdaObs, state: Mapping[str, np.ndarray], *,
                 options: iw.Options | None = None, balance=None, ptop: float | None = None,
                 libm: str | None = None, use=None):
        self.provider = provider
        self.balance = balance
        libm = libm or provider.libm
        names = list(use) if use is not None else [n for n in obs.types if n in iw.IMPLEMENTED and n != "pseudo"]
        missing = [n for n in names if n not in obs.types]
        if missing:
            raise HexColumnsRefusal(f"no {missing} reports in the observations")
        if "pseudo" in names:
            raise HexColumnsRefusal("pseudo observations are placed on a WRF tile; not ported to hex")
        self.xb_cells = provider.first_guess_cells(state, ptop=ptop, need=names)
        self.xb = {k: (v if k == "ptop" else provider.tile(v)) for k, v in self.xb_cells.items()}
        iv = iw.innovations(obs, self.xb, libm=libm, options=options, use=names)
        self.valid = provider.valid
        self._mask_invalid(iv, names)
        self.iv = iv
        self.term = oo.FlatObsTerm(iv, self.xb, libm=libm)
        self._valid_flat = np.concatenate([self._level_valid(iv.types[n]) for n, _, _, _ in self.term.slots]
                                          ) if self.term.slots else np.zeros(0, dtype=bool)
        self.d, self.err = self.term.d, self.term.err
        self.mask = self.term.mask & self._valid_flat
        self.size = self.term.size

    # ------------------------------------------------------------------ QC for reports with no stencil
    def _level_valid(self, t) -> np.ndarray:
        rec = (np.asarray(t.info["i"], dtype=np.int64) - 1) // 2
        return np.repeat(self.valid[rec], np.asarray(t.info["levels"], dtype=np.int64))

    def _mask_invalid(self, iv, names) -> None:
        for n in names:
            t = iv.types[n]
            if t.nlocal == 0:
                continue
            bad = ~self._level_valid(t)
            for f in t.fields.values():
                f.qc[bad] = ow.MISSING_DATA
                f.inv[bad] = 0.0

    # ------------------------------------------------------------------ operator
    def _pressure_increment(self, x: Mapping[str, np.ndarray]) -> np.ndarray:
        if self.balance is not None:
            if vc.P in x:
                raise HexColumnsRefusal("the increment holds air_pressure but a hydrostatic balance was given: one path only")
            return self.balance.tl(x)["pressure_p"]
        if vc.P in x:
            return np.asarray(x[vc.P], dtype=np.float64)
        raise HexColumnsRefusal("the increment has no air_pressure and no hydrostatic balance was given")

    def _cell_x(self, x: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        xb = self.xb_cells
        shape = xb["t"].shape

        def get(name, like):
            return np.asarray(x[name], dtype=np.float64) if name in x else np.zeros(like)

        out = {"u": get(vc.UZ, shape), "v": get(vc.UM, shape), "t": get(vc.T, shape), "q": get(vc.SH, shape),
               "psfc": get(vc.PS, shape[:1])}
        out["p"] = self._pressure_increment(x)
        out["rho"] = xb["rho"] * (out["p"] / xb["p"] - out["t"] / xb["t"])
        return out

    def tl(self, x: Mapping[str, np.ndarray]) -> np.ndarray:
        cx = self._cell_x(x)
        y = self.term.tl({k: self.provider.tile(v) for k, v in cx.items()})
        return np.where(self._valid_flat, y, 0.0)

    def ad(self, y) -> dict[str, np.ndarray]:
        y = np.where(self._valid_flat, np.asarray(y, dtype=np.float64), 0.0)
        g = self.term.ad(y)
        c = {k: self.provider.untile(g[k]) for k in ("u", "v", "t", "q", "psfc", "p", "rho")}
        xb = self.xb_cells
        temp = c["rho"] * xb["rho"]
        gp = c["p"] + temp / xb["p"]
        gt = c["t"] - temp / xb["t"]
        out = {vc.UZ: c["u"], vc.UM: c["v"], vc.T: gt, vc.SH: c["q"], vc.PS: c["psfc"]}
        if self.balance is not None:
            for k, v in self.balance.ad({"pressure_p": gp}).items():
                out[k] = out[k] + v if k in out else v
        else:
            out[vc.P] = gp
        return out

    def jo_split(self):
        return self.term.jo_split()
