"""WRFDA 4D-Var's weak digital-filter constraint ``Jc`` (``jcdfi_use``;
EXPERIMENTAL; docs/dev/WRFDA-4DVAR-PLAN.md section 4D.6.A6).

WRFDA 4.8.1 / WRFPLUS 4.8.1 with ``var4d = .true.``:

- ``init_4dvar`` (``var/da/da_4dvar/da_4dvar_io.inc:56``) calls
  ``jcdfi_init_coef`` (``wrftladj/jcdfi.F:1``) when ``jcdfi_use`` or
  ``jcdfi_diag == 1``: WRF's digital-filter weights ``h`` over the run
  (``optfil_driver``, ``share/dfi.F:775``: ``dfcoef`` with ``dfi_nfilter``
  and ``dfi_cutoff_seconds`` from ``&dfi_control``, mirrored about the
  middle step), then ``c = -h`` with ``c(nstep2) += 1``;
- the TL model (``frame/module_integrate.F:323`` and ``:481``,
  ``jcdfi_tl``) accumulates ``jcdfi_x = sum_n c(n+1) g_x(n)`` over every
  time step ``n = 0 .. N`` of the window for ``x`` in ``u_2, v_2, t_2`` and
  ``p``: the TL state at the middle of the window minus its filtered value;
- ``da_calculate_j`` (``da_minimisation/da_calculate_j.inc:123-152``) sums,
  for ``iter > 0``,
  ``Jc = 0.5 jcdfi_penalty sum w (jcdfi_u^2 + jcdfi_v^2 + (g/3)^2 jcdfi_t^2
  + (1/300)^2 jcdfi_p^2)`` with ``w = grid_box_area / whole_area * (-dnw(k))``,
  and adds it to ``J`` only with ``jcdfi_use`` (line 368; ``jcdfi_diag``
  alone reports it);
- ``da_transform_vtoy_adj`` (``:53-86``) turns the accumulations into
  ``penalty * w * scale * jcdfi_x`` (signed for the caller's residual
  convention) and the AD model (``module_integrate.F:382``, ``:499``,
  ``jcdfi_add_forcing``) adds ``c(n+1)`` times that to the adjoint state at
  every step.  With ``jcdf_flag = .false.`` it zeroes the forcing:
  ``da_calculate_gradj`` passes ``.false.`` whenever it is given the
  residual (the start and the final gradient) unless ``test_gradient``, so
  ``Jc`` enters only the CG's Hessian-vector products.

woof carries ``Jc`` as extra observation-space entries of
:class:`~woof.da.var.fourd.FourDObsTerm`: ``y = sqrt(penalty w scale)
jcdfi_x`` with zero innovation and unit error, so ``0.5 |re|^2`` is ``Jc``
and the existing ``H'^T`` path gives the adjoint forcing with WRFDA's sign in
both of ``da_calculate_gradj``'s branches.  Its Jo group is ``"jcdfi"``,
which :class:`~woof.da.var.cost.VarCost` reports as ``Jc`` and keeps out of
``Jo``.

The 4.8.1 namelist (``Registry/registry.var:550-552``) is ``jcdfi_use``,
``jcdfi_diag`` and ``jcdfi_penalty`` (default 10; the 4D-Var tutorial's
namelist sets 1000), with the filter from ``&dfi_control``'s
``dfi_nfilter`` (default 7, Dolph) and ``dfi_cutoff_seconds`` (default
3600).  WRFDA 3.x's ``jcdfi_tauc``, ``jcdfi_gama`` and
``jcdfi_error_wind/t/q/mu`` are not in 4.7.1 or 4.8.1.

Derived from WRFDA/WRFPLUS 4.8.1 (``wrftladj/jcdfi.F``, ``share/dfi.F``,
``frame/module_integrate.F``, ``var/da/da_minimisation/da_calculate_j.inc``,
``da_transform_vtoy_adj.inc``, ``da_calculate_gradj.inc``), public domain;
see ``licenses/LICENSE-WRF-public-domain.txt``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

__all__ = ["JcDFI", "JC_FIELDS", "JC_SCALE", "dfcoef", "hcoeff", "jc_coefficients", "jc_weights"]

#: The accumulated TL fields (WRFDA's names) and their weight in ``Jc``
#: (``da_calculate_j.inc:135-142``: ``(9.81/3.0)**2`` on t, ``(1.0/300.)**2`` on p).
JC_FIELDS = ("u_2", "v_2", "t_2", "p")
JC_SCALE = {"u_2": 1.0, "v_2": 1.0, "t_2": (9.81 / 3.0) ** 2, "p": (1.0 / 300.0) ** 2}

#: ``dfi_nfilter`` values ported (``dfcoef``): 0 uniform, 1 Lanczos, 2 Hamming,
#: 3 Blackman, 4 Kaiser, 5 Potter, 6 Dolph window, 7 Dolph.  8 (``rhofil``)
#: writes ``2 * nsteps + 1`` weights into an ``nsteps + 1`` array in WRF
#: (``dfcoef``'s ``CALL RHOFIL(..., NSTEPS*2, 2, H, NSTEPS)``), so it is refused.
NFILTERS = (0, 1, 2, 3, 4, 5, 6, 7)

#: ``region``: the points ``Jc`` sums over.  ``"wrfda"``: WRFDA's serial
#: build sums over the memory dimensions (the domain plus a 3-point halo),
#: where ``grid_box_area``'s halo holds the edge values
#: (``da_transfer_wrftoxb.inc:747``, ``set_physical_bc2d`` 't') and the TL
#: fields' halos the edge copies (``set_physical_bc3d``); that is each
#: field's edge rows weighted 4 times (3 on u's east and v's north faces,
#: whose third copy falls on zero area).  ``"domain"``: every point once.
REGIONS = ("wrfda", "domain")


@dataclass
class JcDFI:
    """WRFDA 4.8.1's ``jcdfi_*`` namelist (``&perturbation``) and the DFI
    filter (``&dfi_control``) it uses.

    ``use``: ``Jc`` in ``J`` and its gradient (``jcdfi_use``).  ``diag``:
    ``jcdfi_diag``; 1 computes and reports ``Jc`` (the "Final value of Jc"
    line) even without ``use``; WRFDA refuses ``use`` with ``diag != 1``
    (``share/module_check_a_mundo.F:2831``).  ``penalty``:
    ``jcdfi_penalty``.  ``nfilter`` and ``cutoff_seconds``:
    ``dfi_nfilter`` and ``dfi_cutoff_seconds``.  ``region``: see
    :data:`REGIONS` (``"wrfda"`` by default).
    """

    use: bool = False
    diag: int = 1
    penalty: float = 10.0
    nfilter: int = 7
    cutoff_seconds: float = 3600.0
    region: str = "wrfda"

    def __post_init__(self):
        self.use = bool(self.use)
        self.diag = int(self.diag)
        self.penalty = float(self.penalty)
        if self.use and self.diag != 1:
            raise ValueError("--- ERROR: If jcdfi_use = 1, then jcdfi_diag must also = 1 (WRFDA "
                             "module_check_a_mundo); change jcdfi_diag")
        if not math.isfinite(self.penalty) or self.penalty < 0.0:
            raise ValueError(f"jcdfi_penalty = {self.penalty!r}: must be finite and >= 0")
        if int(self.nfilter) != self.nfilter or int(self.nfilter) not in NFILTERS:
            if self.nfilter == 8:
                raise NotImplementedError("dfi_nfilter = 8 (rhofil): WRF writes 2*nsteps+1 weights into an "
                                          "nsteps+1 array there; use 0-7")
            raise ValueError(f"dfi_nfilter = {self.nfilter!r}: WRF's filters are 0-8 (woof ports 0-7)")
        self.nfilter = int(self.nfilter)
        self.cutoff_seconds = float(self.cutoff_seconds)
        if not self.cutoff_seconds > 0.0:
            raise ValueError(f"dfi_cutoff_seconds = {self.cutoff_seconds!r}: must be positive")
        if self.region not in REGIONS:
            raise ValueError(f"region must be one of {REGIONS}, not {self.region!r}")

    @property
    def active(self) -> bool:
        """Whether the TL accumulates (``jcdfi_use .or. jcdfi_diag == 1``)."""
        return self.use or self.diag == 1


# ------------------------------------------------------------------ the filter


def _normlz(hh: np.ndarray) -> None:
    s = hh[0]
    for n in range(1, hh.size):
        s = s + 2 * hh[n]
    hh /= s


def _window(nfilt: int, m: int) -> np.ndarray:
    """``dfcoef``'s windows (``share/dfi.F:1151-1460``) as ``hh(0:m)``."""
    pi = 4 * math.atan(1.0)
    hh = np.zeros(m + 1)
    for n in range(m + 1):
        if nfilt == 0:                      # UNIFORM
            w = 1.0
        elif nfilt == 1:                    # LANCZOS_ (WRFPLUS's name), power 1
            w = 1.0 if n == 0 else math.sin(n * pi / (m + 1)) / (n * pi / (m + 1))
        elif nfilt == 2:                    # HAMMING, alpha 0.54
            w = 1.0 if n == 0 else 0.54 + (1 - 0.54) * math.cos(n * pi / m)
        elif nfilt == 3:                    # BLACKMAN
            w = 1.0 if n == 0 else 0.42 + 0.50 * math.cos(n * pi / m) + 0.08 * math.cos(2 * n * pi / m)
        elif nfilt == 4:                    # KAISER, alpha 1
            w = _bessi0(1.0 * math.sqrt(1.0 - (n / m) ** 2)) / _bessi0(1.0)
        elif nfilt == 5:                    # POTTER2
            d = (0.35577019, 0.2436983, 0.07211497, 0.00630165)
            ck = 0.5 if n == m else 1.0
            arg = pi * float(n) / float(m) / 2.0
            s = d[0]
            for ip in range(1, 4):
                s = s + 2.0 * d[ip] * math.cos(arg * float(ip))
            w = ck * s
        else:                               # 6: DOLPHWIN
            return _dolphwin(m)
        hh[n] = w
    return hh


def _bessi0(x: float) -> float:
    """``BESSI0`` (Numerical Recipes)."""
    if abs(x) < 3.75:
        y = (x / 3.75) ** 2
        return 1.0 + y * (3.5156230 + y * (3.0899424 + y * (1.2067492 + y * (0.2659732 + y * (0.360768e-1
                                                                                              + y * 0.45813e-2)))))
    ax = abs(x)
    y = 3.75 / ax
    return (math.exp(ax) / math.sqrt(ax)) * (0.39894228 + y * (0.1328592e-1 + y * (0.225319e-2 + y * (
        -0.157565e-2 + y * (0.916281e-2 + y * (-0.2057706e-1 + y * (0.2635537e-1 + y * (-0.1647633e-1
                                                                                         + y * 0.392377e-2))))))))


def _cheby_last(n: int, x: float) -> float:
    """``cheby``'s ``T(n)``."""
    t0, t1 = 1.0, x
    if n < 1:
        return t0
    for _ in range(2, n + 1):
        t0, t1 = t1, 2 * x * t1 - t0
    return t1


def _dolph_sum(m: int, x0: float, base: float, factor: float) -> np.ndarray:
    pi = 4 * math.atan(1.0)
    n = 2 * m + 1
    nm1 = n - 1
    w = np.zeros(m + 1)
    for nt in range(m + 1):
        s = base
        for i in range(1, m + 1):
            term1 = _cheby_last(nm1, x0 * math.cos(i * pi / n))
            term2 = math.cos(2 * nt * pi * i / n)
            s = s + factor * 2 * term1 * term2
        w[nt] = s / n
    return w


def _dolph_rr(x0: float, n: int) -> float:
    """``rr = cosh((n - 1) acosh(x0))``, the Dolph ripple ratio (``dolph``,
    ``dolphwin``).  It overflows binary64 when the cut-off period is short
    against the window (``dfi_cutoff_seconds`` near twice the time step over
    many steps); WRF's single-precision run would carry ``Inf`` on, so woof
    refuses the setting by name."""
    try:
        return 0.5 * ((x0 + math.sqrt(x0 ** 2 - 1)) ** float(n - 1) + (x0 - math.sqrt(x0 ** 2 - 1)) ** float(n - 1))
    except OverflowError:
        raise ValueError(f"Jc's Dolph filter overflows (x0 = {x0:.6g} over {n} points): dfi_cutoff_seconds "
                         "is too short for this window and time step") from None


def _dolphwin(m: int) -> np.ndarray:
    """``dolphwin`` (``share/dfi.F:1379``): the Dolph-Chebyshev window, ``thetas = 2 pi / m``."""
    pi = 4 * math.atan(1.0)
    n = 2 * m + 1
    x0 = 1 / math.cos(2 * pi / m / 2)
    rr = _dolph_rr(x0, n)
    return _dolph_sum(m, x0, rr, 1.0)


def _dolph(deltat: float, taus: float, m: int) -> np.ndarray:
    """``dolph`` (``share/dfi.F:1439``): ``window(0:m) = w2(0:m)``, the
    Dolph weights from the far end to the middle (not normalised)."""
    pi = 4 * math.atan(1.0)
    n = 2 * m + 1
    thetas = 2 * pi * abs(deltat / taus)
    x0 = 1 / math.cos(thetas / 2)
    rr = _dolph_rr(x0, n)
    w = _dolph_sum(m, x0, 1.0, 1 / rr)
    return w[::-1].copy()


def dfcoef(nsteps: int, dt: float, tauc: float, nfilt: int) -> np.ndarray:
    """``dfcoef`` (``share/dfi.F:1018``): ``h(1:nsteps+1)`` as a 0-based
    array, the weights from the far end (``h(1)``) to the middle
    (``h(nsteps+1)``)."""
    if nfilt not in NFILTERS:
        raise ValueError(f"dfi_nfilter = {nfilt}: woof ports {NFILTERS}")
    if nfilt == 7:
        return _dolph(dt, tauc, nsteps)
    pi = 4 * math.atan(1.0)
    deltat = abs(dt)
    hh = _window(nfilt, nsteps)
    omegac = 2.0 * pi / tauc
    for n in range(nsteps + 1):
        x = (omegac * deltat / pi) if n == 0 else math.sin(n * omegac * deltat) / (n * pi)
        hh[n] = x * hh[n]
    _normlz(hh)
    return hh[::-1].copy()


def hcoeff(run_seconds: float, dt: float, nfilter: int = 7, cutoff_seconds: float = 3600.0) -> tuple[np.ndarray, int, int]:
    """``optfil_driver`` (``share/dfi.F:775``): the DFI weights over a run of
    ``run_seconds`` at time step ``dt``, one per state ``0 .. N``
    (``N = run_seconds / dt``)."""
    timestep = abs(float(dt))
    rundfi = abs(int(run_seconds))
    npts = int(1.0 + rundfi / timestep)
    nstep2 = math.ceil((1.0 + rundfi / timestep) / 2.0)
    if nstep2 < 2:
        # dfcoef(0, ...): filters 4-6 divide by the order (WRF's own run would too)
        raise ValueError(f"Jc's filter needs a window of at least two time steps ({run_seconds} s at {dt} s)")
    h = np.zeros(2 * nstep2 + 1)
    h[:nstep2] = dfcoef(nstep2 - 1, dt, float(cutoff_seconds), nfilter)
    if npts % 2:
        for i in range(1, nstep2):
            h[2 * nstep2 - i - 1] = h[i - 1]
    else:
        for i in range(1, nstep2 + 1):
            h[2 * nstep2 - i] = h[i - 1]
    return h, nstep2, npts


def jc_coefficients(run_seconds: float, dt: float, nfilter: int = 7, cutoff_seconds: float = 3600.0) -> np.ndarray:
    """``jcdfi_init_coef`` (``wrftladj/jcdfi.F:1``): ``c = -h``,
    ``c(nstep2) += 1``; ``c[n]`` weights the TL state after ``n`` steps
    (``jcdfi_tl``'s ``hcoeff(itimestep+1)``), ``n = 0 .. N``.  So
    ``sum_n c[n] x_n`` is the middle state minus the filtered one."""
    npts = int(1.0 + abs(int(run_seconds)) / abs(float(dt)))
    if float(npts - 1) * abs(float(dt)) != abs(float(run_seconds)):
        raise ValueError(f"the window ({run_seconds} s) is not a whole number of {dt} s time steps")
    h, nstep2, npts = hcoeff(run_seconds, dt, nfilter, cutoff_seconds)
    c = -h
    c[nstep2 - 1] = 1.0 + c[nstep2 - 1]
    return c[:npts].copy()


# ------------------------------------------------------------------ the weights


def _multiplicity(n: int, last_halo: int) -> np.ndarray:
    m = np.ones(n)
    m[0] += 3
    m[-1] += last_halo
    return m


def jc_weights(xb: dict, shapes: dict, *, region: str = "wrfda") -> dict:
    """``Jc``'s weight per point, ``penalty`` aside: ``grid_box_area /
    whole_area * (-dnw(k)) * JC_SCALE`` on each field's own grid (Fortran
    ``(i, j, k)``; ``shapes`` from the TL state: u ``(nx+1, ny, nz)``, v
    ``(nx, ny+1, nz)``, t and p ``(nx, ny, nz)``).  ``whole_area`` is the
    mass points' total (``its:ite, jts:jte``).  A staggered face beyond the
    last mass point takes the edge's area (``set_physical_bc2d``'s copy).
    ``region="wrfda"`` adds the halo copies (:data:`REGIONS`)."""
    if region not in REGIONS:
        raise ValueError(f"region must be one of {REGIONS}, not {region!r}")
    area = np.asarray(xb["grid_box_area"], dtype=np.float64)
    nx, ny = area.shape
    whole = float(np.sum(area))
    dnw = np.asarray(xb["dnw"], dtype=np.float64)
    out = {}
    for name in JC_FIELDS:
        sx, sy, nz = shapes[name]
        a = area[np.minimum(np.arange(sx), nx - 1)][:, np.minimum(np.arange(sy), ny - 1)]
        if region == "wrfda":
            # x halo: 3 copies at each end (u's east face: its third lands on
            # the zero area at ime); y halo likewise (v's north face).  The
            # copies run over the field's own interior j (i) range, and only
            # where the area's own copy reaches (not u's east face for y, nor
            # v's north face for x): the corners are zero.
            mx = _multiplicity(sx, 2 if sx == nx + 1 else 3)
            my = _multiplicity(sy, 2 if sy == ny + 1 else 3)
            mult = (mx[:, None] - 1.0) * (np.arange(sy) < ny)[None, :] \
                + (my[None, :] - 1.0) * (np.arange(sx) < nx)[:, None] + 1.0
            a = a * mult
        if dnw.size < nz:
            raise ValueError(f"dnw has {dnw.size} levels, {name} {nz}")
        out[name] = (a / whole)[:, :, None] * (-dnw[:nz])[None, None, :] * JC_SCALE[name]
    return out
