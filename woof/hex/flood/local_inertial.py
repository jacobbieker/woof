"""Local-inertial 2-D floodplain routing on a regular raster (opt-in): a woof reference implementation.

Written from the published equations only.  No LISFLOOD-FP or other GPL source was read, searched or ported.

* Bates, P. D., Horritt, M. S. and Fewtrell, T. J. (2010), A simple inertial formulation of the shallow water
  equations for efficient two-dimensional flood inundation modelling, J. Hydrol. 387, 33-45: the momentum
  update with semi-implicit friction, eq. (11) (p. 35), built from eqs. (9) and (10) there; the storage-cell
  continuity update, eq. (3) (p. 34), that the paper reuses with the new fluxes; and the adaptive time step,
  eq. (14) (p. 36), ``dt_max = a dx / sqrt(g h_t)`` with ``a`` in 0.2-0.7.  Eq. (12) (p. 35) is the Courant
  condition ``Cr = V dt / dx < 1`` that eq. (14) turns into a time step (eq. (13), ``V = sqrt(g h)``).  Checked
  against the published text of the 2010 paper.
* de Almeida, G. A. M., Bates, P., Freer, J. E. and Souvignet, M. (2012), Improving the stability of a simple
  formulation of the shallow water equations for 2-D flood modeling, Water Resour. Res. 48, W05528: the
  q-centred theta weighting of the old flux (correction CI1).  The form used is the one that paper's q-centred
  scheme gives (theta q + (1 - theta)/2 (q_minus + q_plus) in the momentum numerator); its equation number and
  page were not verified against the paper text, so none is quoted here.
* Hunter, N. M., Horritt, M. S., Bates, P. D., Wilson, M. D. and Werner, M. G. F. (2005), An adaptive time step
  solution for raster-based storage cell modelling of floodplain inundation, Adv. Water Resour. 28, 975-991:
  the source of the adaptive-step approach.  Its own time step is for the diffusive storage-cell model and is
  not used here; the inertial step is Bates 2010 eq. (14).

Scheme
------
Cell depths ``h`` sit at cell centres; unit-width fluxes ``qx`` (m2 s-1, positive towards +x) on the
``nx + 1`` faces of each row and ``qy`` (positive towards +y) on the ``ny + 1`` faces of each column.  Row 0 is
the south (low y) edge, column 0 the west (low x) edge.  On a face between cells ``a`` (low side) and ``b``:

* water surface ``eta = z + h``; flow depth ``h_flow = max(eta_a, eta_b) - max(z_a, z_b)`` (Bates 2010);
* the face is dry (``q = 0``) unless ``h_flow > h_dry``; ``h_dry`` is a parameter (default 1e-3 m: the papers
  give no single value this module relies on);
* eq. (11) (Bates 2010, p. 35):
  ``q_new = (q - g h_flow dt (eta_b - eta_a)/dx) / (1 + g dt n^2 |q| / h_flow^(7/3))``, with
  ``h^(7/3)`` evaluated as ``(h*h)*cbrt(h)`` in binary64 (woof's correctly rounded cbrt, CORE-MATH, MIT) and
  rounded once to the run's precision; Manning ``n`` on an interior face is the mean of its two cells'.

Continuity (Bates 2010 eq. (3), p. 34, with ``Q = q`` times the face width), per active cell:
``h += dt * ((qx_w - qx_e)/dx + (qy_s - qy_n)/dy + source)``, the new fluxes on the
right, ``source`` a per-cell rate in m s-1 (rain or runoff, positive into the cell).

Time step, Bates 2010 eq. (14), p. 36 (it applies the Courant condition, eq. (12), p. 35):
``dt_sub = alpha * min(dx, dy) / sqrt(g * h_max)``, ``h_max`` the deepest active cell at
the start of the substep; ``alpha`` in ``(0, 0.7]`` (the paper recommends 0.2-0.7).  A :meth:`LocalInertial.step`
of ``dt`` runs substeps until ``dt`` is reached exactly: the last substep is the remainder.  A dry domain takes
one substep of the whole ``dt`` (eq. (14) sets no limit without water, so that first substep is not CFL-limited;
it only fills cells from the source).  More than ``max_substeps`` substeps stops the step at ``dt`` and sets a flag
(:meth:`LocalInertial.diagnostics`).

Where the code reads the paper's symbols: eq. (11) and eq. (14) write the depth as ``h_t`` and the friction
friction factor as ``q_t``; here ``h_t`` in eq. (11) is ``h_flow`` (the flow depth the paper defines for eq. (2),
p. 34), the friction factor is ``|q|`` (the paper's ``q_t`` carries a sign), ``h_t`` in eq. (14) is the deepest
active cell, and ``dx`` there is ``min(dx, dy)``.

Boundaries: every edge face is closed (``q = 0``) by default, as is every face next to a masked cell.
``boundaries={"east": 1e-3, ...}`` makes the named raster edges (``west``, ``east``, ``south``, ``north``) free
outflow: eq. (11) with the water-surface slope set to the given normal-depth slope (falling outward), ``h_flow``
the edge cell's depth, flow outward only.

Modes
-----
``mode="exact"``: Bates 2010 as published, theta = 1, no depth limiter (a depth may go negative).
``mode="correct"`` (the default) adds:

* CI1: de Almeida et al. (2012) q-centred weighting, ``theta q + (1 - theta)/2 (q_minus + q_plus)`` for the old
  flux in eq. (11)'s numerator, ``q_minus``/``q_plus`` the neighbouring faces along the flux direction; theta
  default 0.7 (that paper's value); the friction term keeps ``|q|`` of the face itself.
* CI2: outflow limited to the cell's water: each cell's outgoing fluxes in a substep are scaled by
  ``min(1, (h + dt*source) / (dt * outflow per unit area))`` (the face's upwind cell), and the new depth is
  floored at 0 (a rounding-level clip).  Depth never goes negative; the fluxes stay antisymmetric, so mass is
  conserved to rounding.  A sink (negative source) larger than the cell's water is clipped, and the clipped
  volume is not counted.
* CI3: none.  The papers justify no further change to the published scheme here.

Both modes conserve mass to rounding (closed-basin budget, tests/test_hex_flood_local_inertial_parity.py), apart
from the clipped sinks of CI2 and the negative depths exact mode allows.

Precision, reference and devices
--------------------------------
``dtype="float32"`` or ``"float64"``.  :class:`HostReference` is the NumPy reference, written in the kernel's
operation order: in both modes and both precisions, the device kernel (CUDA, Metal, and the host lane) gives its
words for depth, fluxes and running maximum.  Every operation is one IEEE rounding (no contraction, subnormals
kept); max reductions are exact and order-free; the outflow and :meth:`LocalInertial.volume` sums run in a fixed
order, so every result is deterministic (no atomics).  On Metal ``double`` is woof's soft binary64.

GPU residency: one :meth:`LocalInertial.step` is one launch of a single block.  The max-depth reduction, eq. (14)
and the substep count are decided on the device; no host read happens inside ``step()``.  One block is the
cost: the scheme is sized for test rasters and coupling tiles, not a whole-domain multi-block run.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

PAPERS = ("Bates, Horritt and Fewtrell 2010, J. Hydrol. 387, 33-45",
          "de Almeida, Bates, Freer and Souvignet 2012, WRR 48, W05528",
          "Hunter et al. 2005, Adv. Water Resour. 28, 975-991")
CORRECTIONS = ("CI1", "CI2")
EDGES = ("west", "east", "south", "north")
GRAVITY = 9.81
THETA_DEFAULT = 0.7
H_DRY_DEFAULT = 1e-3
ALPHA_MAX = 0.7
THREADS = 256
#: one rounding after every operation on every backend: no contraction, no flush, binary64 soft-float on
#: Metal in either numerics mode (the identity marker, woof.backend.metal.loader.f64_mode)
OPTIONS = ("-std=c++17", "--fmad=false", "--ftz=false", "--prec-div=true", "--prec-sqrt=true",
           "-DGPUWM_PREPARATION_IDENTITY=1")
MODULE_KEY = "woof.hex.flood.local_inertial"

CLOSED, OPEN, FREE_LOW, FREE_HIGH = 0, 1, -1, 2
_DTYPES = {"float32": np.float32, "float64": np.float64}
_HERE = Path(__file__).parent


def source(dtype="float32") -> str:
    """The compiled text for one precision: woof's correctly rounded cbrt, the precision, the kernels."""
    real, suffix = ("float", "f32") if np.dtype(dtype) == np.float32 else ("double", "f64")
    cbrt = (_HERE.parent.parent / "core" / "kernels" / "cr_cbrt_flt64.cuh").read_text(encoding="utf-8")
    return (cbrt + f"\n#define LI_REAL {real}\n#define LI_NAME(x) x##_{suffix}\n"
            + (_HERE / "local_inertial.cu").read_text(encoding="utf-8"))


_MODULES: dict = {}


def _module(dtype):
    import cupy as cp
    from woof import backend
    suffix = "f32" if np.dtype(dtype) == np.float32 else "f64"
    key = (cp.cuda.Device().id, suffix)
    if key not in _MODULES:
        text = source(dtype)
        module_key = f"{MODULE_KEY}[{suffix}]"
        if backend.active() == "cuda":
            from woof.core.ieee_module import compile_module
            module = compile_module(text, OPTIONS, module_key)
        else:
            from woof.certify.kernel_manifest import record_module
            module = cp.RawModule(code=text, options=OPTIONS)
            record_module(module_key, source=text, options=OPTIONS, module=module)
        _MODULES[key] = {name: module.get_function(f"{name}_{suffix}") for name in ("li_step", "li_volume")}
    return _MODULES[key]


def prepare(dem, *, dx, dy, manning_n, mask=None, mode="correct", alpha=ALPHA_MAX, theta=None,
            h_dry=H_DRY_DEFAULT, boundaries=None, dtype="float32", max_substeps=1_000_000):
    """Validate the inputs and build the host arrays both the kernel and :class:`HostReference` use.

    Returns a dict: ``hdr`` (int32), ``par`` (dtype), ``z``, ``active`` (int32, (ny, nx)), ``kind_x``/``kind_y``
    (int32 face kinds), ``n2_x``/``n2_y`` (face n^2), ``slope_x``/``slope_y`` (free-edge slopes)."""
    if dtype not in _DTYPES:
        raise ValueError(f"local inertial: dtype must be 'float32' or 'float64', not {dtype!r}")
    real = _DTYPES[dtype]
    if mode not in ("correct", "exact"):
        raise ValueError(f"local inertial: mode must be 'correct' or 'exact', not {mode!r}")
    if mode == "exact":
        if theta not in (None, 1, 1.0):
            raise ValueError("local inertial: exact mode is Bates 2010 as published, theta = 1 (theta is CI1)")
        theta = 1.0
    elif theta is None:
        theta = THETA_DEFAULT
    if not 0.0 < float(theta) <= 1.0:
        raise ValueError(f"local inertial: theta must be in (0, 1], not {theta}")
    if not 0.0 < float(alpha) <= ALPHA_MAX:
        raise ValueError(f"local inertial: alpha must be in (0, {ALPHA_MAX}] (Bates 2010: 0.2-0.7), not {alpha}")
    if not (float(dx) > 0 and float(dy) > 0):
        raise ValueError("local inertial: dx and dy must be positive")
    if not float(h_dry) >= 0:
        raise ValueError("local inertial: h_dry must be >= 0")
    if int(max_substeps) < 1:
        raise ValueError("local inertial: max_substeps must be >= 1")
    z = np.asarray(dem, dtype=np.float64)
    if z.ndim != 2 or min(z.shape) < 1:
        raise ValueError(f"local inertial: dem must be a 2-D (ny, nx) raster, not shape {z.shape}")
    ny, nx = z.shape
    active = np.ones(z.shape, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    if active.shape != z.shape:
        raise ValueError(f"local inertial: mask must be {z.shape}, not {active.shape}")
    if not np.all(np.isfinite(z[active])):
        raise ValueError("local inertial: dem is not finite on active cells")
    n = np.broadcast_to(np.asarray(manning_n, dtype=np.float64), z.shape)
    if not (np.all(np.isfinite(n[active])) and np.all(n[active] >= 0)):
        raise ValueError("local inertial: manning_n must be finite and >= 0 on active cells")
    boundaries = dict(boundaries or {})
    unknown = sorted(set(boundaries) - set(EDGES))
    if unknown:
        raise ValueError(f"local inertial: unknown boundary edges {unknown} (edges: {', '.join(EDGES)})")
    for edge, slope in boundaries.items():
        if not float(slope) > 0:
            raise ValueError(f"local inertial: the {edge} free-outflow slope must be positive, not {slope}")
    zr = np.where(active, z, 0.0).astype(real)
    nr = np.where(active, n, 0.0).astype(real)
    half = real(0.5)
    kind_x = np.zeros((ny, nx + 1), dtype=np.int32)
    kind_x[:, 1:nx][active[:, :-1] & active[:, 1:]] = OPEN
    kind_y = np.zeros((ny + 1, nx), dtype=np.int32)
    kind_y[1:ny, :][active[:-1, :] & active[1:, :]] = OPEN
    n2_x = np.zeros((ny, nx + 1), dtype=real)
    nf = (nr[:, :-1] + nr[:, 1:]) * half
    n2_x[:, 1:nx] = nf * nf
    n2_y = np.zeros((ny + 1, nx), dtype=real)
    nf = (nr[:-1, :] + nr[1:, :]) * half
    n2_y[1:ny, :] = nf * nf
    slope_x = np.zeros((ny, nx + 1), dtype=real)
    slope_y = np.zeros((ny + 1, nx), dtype=real)
    for edge, slope in boundaries.items():
        s = real(slope)
        if edge in ("west", "east"):
            col, cell, kind = (0, 0, FREE_LOW) if edge == "west" else (nx, nx - 1, FREE_HIGH)
            on = active[:, cell]
            kind_x[on, col] = kind
            n2_x[on, col] = nr[on, cell] * nr[on, cell]
            slope_x[on, col] = s
        else:
            row, cell, kind = (0, 0, FREE_LOW) if edge == "south" else (ny, ny - 1, FREE_HIGH)
            on = active[cell, :]
            kind_y[row, on] = kind
            n2_y[row, on] = nr[cell, on] * nr[cell, on]
            slope_y[row, on] = s
    theta_r = real(theta)
    par = np.array([real(GRAVITY), real(dx), real(dy), real(alpha) * real(min(float(dx), float(dy))),
                    real(h_dry), theta_r, (real(1) - theta_r) * half], dtype=real)
    hdr = np.array([nx, ny, 1 if mode == "correct" else 0, int(max_substeps)], dtype=np.int32)
    return {"hdr": hdr, "par": par, "z": zr, "active": active.astype(np.int32), "kind_x": kind_x,
            "kind_y": kind_y, "n2_x": n2_x, "n2_y": n2_y, "slope_x": slope_x, "slope_y": slope_y,
            "dtype": real, "mode": mode, "theta": float(theta)}


def _h73(h_flow, real):
    from woof.core.cr_cbrt import cbrt
    hd = h_flow.astype(np.float64)
    return ((hd * hd) * cbrt(hd)).astype(real)


class HostReference:
    """The NumPy reference: the kernel's operations in its order, one IEEE rounding each.

    Same constructor arguments as :class:`LocalInertial`; state, sources and results are host arrays."""

    def __init__(self, dem, *, initial_depth=None, **kwargs):
        self.p = prepare(dem, **kwargs)
        real = self.p["dtype"]
        ny, nx = self.p["z"].shape
        self.h = np.zeros((ny, nx), dtype=real) if initial_depth is None else \
            np.where(self.p["active"] == 1, np.asarray(initial_depth, dtype=real), real(0)).astype(real)
        self.qx = np.zeros((ny, nx + 1), dtype=real)
        self.qy = np.zeros((ny + 1, nx), dtype=real)
        self.h_max = self.h.copy()
        self.outflow = 0.0
        self.substeps = 0

    def _face(self, dts, za, zb, ha, hb, q, qm, qp, n2, d, kind):
        p, real = self.p, self.p["dtype"]
        g, h_dry, theta, w = p["par"][0], p["par"][4], p["par"][5], p["par"][6]
        eta_a = za + ha
        eta_b = zb + hb
        h_flow = np.where(eta_a > eta_b, eta_a, eta_b) - np.where(za > zb, za, zb)
        wet = (kind == OPEN) & (h_flow > h_dry)
        out = np.zeros(q.shape, dtype=real)
        hf, qw = h_flow[wet], q[wet]
        slope = (eta_b[wet] - eta_a[wet]) / d
        qc = theta * qw + w * (qm[wet] + qp[wet]) if p["mode"] == "correct" else qw
        num = qc - ((g * hf) * dts) * slope
        den = real(1) + ((g * dts) * n2[wet]) * np.abs(qw) / _h73(hf, real)
        out[wet] = num / den
        return out

    def _free(self, dts, h, q, n2, slope):
        p, real = self.p, self.p["dtype"]
        g, h_dry = p["par"][0], p["par"][4]
        out = np.zeros(q.shape, dtype=real)
        wet = h > h_dry
        hw, qw = h[wet], q[wet]
        num = qw + ((g * hw) * dts) * slope[wet]
        den = real(1) + ((g * dts) * n2[wet]) * np.abs(qw) / _h73(hw, real)
        out[wet] = num / den
        return out

    def step(self, source, dt_seconds):
        """Advance ``dt_seconds`` with the kernel's substeps; ``source`` (ny, nx) m s-1."""
        p, real = self.p, self.p["dtype"]
        g, dx, dy, alpha_dmin = p["par"][0], p["par"][1], p["par"][2], p["par"][3]
        correct = p["mode"] == "correct"
        act = p["active"] == 1
        z, kx, ky = p["z"], p["kind_x"], p["kind_y"]
        ny, nx = z.shape
        src = np.where(act, np.asarray(source, dtype=real), real(0)).astype(real)
        rem = real(dt_seconds)
        count, self.flag = 0, 0
        max_substeps = int(p["hdr"][3])
        while True:
            h_top = real(0)
            if act.any():
                h_top = max(h_top, real(self.h[act].max()))
            dts, last = rem, True
            if h_top > 0:
                dt_cfl = alpha_dmin / np.sqrt(g * h_top)
                if dt_cfl < rem:
                    dts, last = dt_cfl, False
            count += 1
            if not last and count >= max_substeps:
                dts, last, self.flag = rem, True, 1
            rem = rem - dts
            h, qx, qy = self.h, self.qx, self.qy
            # phase 2: momentum
            qx_new = np.zeros_like(qx)
            qx_new[:, 1:nx] = self._face(dts, z[:, :-1], z[:, 1:], h[:, :-1], h[:, 1:], qx[:, 1:nx], qx[:, :nx - 1],
                                         qx[:, 2:], p["n2_x"][:, 1:nx], dx, kx[:, 1:nx])
            qy_new = np.zeros_like(qy)
            qy_new[1:ny, :] = self._face(dts, z[:-1, :], z[1:, :], h[:-1, :], h[1:, :], qy[1:ny, :], qy[:ny - 1, :],
                                         qy[2:, :], p["n2_y"][1:ny, :], dy, ky[1:ny, :])
            for col, cell, kind in ((0, 0, FREE_LOW), (nx, nx - 1, FREE_HIGH)):
                on = kx[:, col] == kind
                if on.any():
                    out = qx[on, col] if kind == FREE_HIGH else -qx[on, col]
                    o = self._free(dts, h[on, cell], out, p["n2_x"][on, col], p["slope_x"][on, col])
                    qx_new[on, col] = o if kind == FREE_HIGH else -o
            for row, cell, kind in ((0, 0, FREE_LOW), (ny, ny - 1, FREE_HIGH)):
                on = ky[row, :] == kind
                if on.any():
                    out = qy[row, on] if kind == FREE_HIGH else -qy[row, on]
                    o = self._free(dts, h[cell, on], out, p["n2_y"][row, on], p["slope_y"][row, on])
                    qy_new[row, on] = o if kind == FREE_HIGH else -o
            if correct:
                # phase 3 (CI2)
                zero = real(0)
                qw, qe, qs, qn = qx_new[:, :nx], qx_new[:, 1:], qy_new[:ny, :], qy_new[1:, :]
                out_x = np.where(qw < zero, -qw, zero) + np.where(qe > zero, qe, zero)
                out_y = np.where(qs < zero, -qs, zero) + np.where(qn > zero, qn, zero)
                out_depth = dts * (out_x / dx + out_y / dy)
                avail = h + dts * src
                fac = np.ones((ny, nx), dtype=real)
                limit = act & (out_depth > avail)
                fac[limit] = np.where(avail[limit] > zero, avail[limit] / out_depth[limit], zero)
                # phase 4: scale by the upwind cell
                fx = np.ones_like(qx_new)
                inner = qx_new[:, 1:nx]
                fx[:, 1:nx] = np.where(inner > zero, fac[:, :-1], fac[:, 1:])
                fx[:, 0], fx[:, nx] = fac[:, 0], fac[:, nx - 1]
                fy = np.ones_like(qy_new)
                inner = qy_new[1:ny, :]
                fy[1:ny, :] = np.where(inner > zero, fac[:-1, :], fac[1:, :])
                fy[0, :], fy[ny, :] = fac[0, :], fac[ny - 1, :]
                qx_new = np.where(kx != CLOSED, qx_new * fx, qx_new)
                qy_new = np.where(ky != CLOSED, qy_new * fy, qy_new)
            self.qx, self.qy = qx_new, qy_new
            # phase 5: continuity
            dh = (qx_new[:, :nx] - qx_new[:, 1:]) / dx + (qy_new[:ny, :] - qy_new[1:, :]) / dy + src
            hn = h + dts * dh
            if correct:
                hn = np.where(hn > real(0), hn, real(0))
            self.h = np.where(act, hn, h).astype(real)
            self.h_max = np.where(act & (self.h > self.h_max), self.h, self.h_max).astype(real)
            out = (np.sum(np.where(kx == FREE_HIGH, qx_new, 0).astype(np.float64))
                   - np.sum(np.where(kx == FREE_LOW, qx_new, 0).astype(np.float64))) * float(dy) \
                + (np.sum(np.where(ky == FREE_HIGH, qy_new, 0).astype(np.float64))
                   - np.sum(np.where(ky == FREE_LOW, qy_new, 0).astype(np.float64))) * float(dx)
            self.outflow += out * float(dts)
            if last:
                break
        self.substeps = count

    def volume(self):
        """Water volume over active cells, m3 (float64; not the device's summation order)."""
        p = self.p
        return float(np.sum(self.h[p["active"] == 1].astype(np.float64))) * float(p["par"][1]) * float(p["par"][2])


class LocalInertial:
    """Local-inertial 2-D floodplain routing on the device, state resident between steps.

    Args:
        dem: Bed elevation z, (ny, nx), m.  Row 0 is the south edge, column 0 the west edge.
        dx, dy: Cell sizes, m.
        manning_n: Manning n, s m^-1/3: a scalar or (ny, nx).
        mask: Active cells, boolean (ny, nx); ``None`` is all active.  Masked cells hold no water and every face
            next to one is closed.
        mode: ``"correct"`` (default, CI1 and CI2) or ``"exact"`` (Bates 2010 as published).
        alpha: Bates 2010 eq. (14)'s coefficient ``a``, in (0, 0.7].
        theta: CI1's weight; ``None`` is 0.7 in correct mode and 1 in exact mode (which accepts only 1).
        h_dry: Faces with ``h_flow <= h_dry`` (m) carry no flow.
        boundaries: ``{edge: slope}`` for free-outflow edges (``west``, ``east``, ``south``, ``north``); the rest
            are closed.
        dtype: ``"float32"`` (default) or ``"float64"``; every state array and the source use it.
        initial_depth: Optional (ny, nx) starting depth, m (zero on masked cells).
        max_substeps: Substeps per :meth:`step` before the step is stopped and flagged.
    """

    def __init__(self, dem, *, dx, dy, manning_n, mask=None, mode="correct", alpha=ALPHA_MAX, theta=None,
                 h_dry=H_DRY_DEFAULT, boundaries=None, dtype="float32", initial_depth=None, max_substeps=1_000_000):
        import cupy as cp
        p = prepare(dem, dx=dx, dy=dy, manning_n=manning_n, mask=mask, mode=mode, alpha=alpha, theta=theta,
                    h_dry=h_dry, boundaries=boundaries, dtype=dtype, max_substeps=max_substeps)
        real = p["dtype"]
        self.mode, self.dtype, self.theta = mode, np.dtype(real), p["theta"]
        self.ny, self.nx = p["z"].shape
        ny, nx = self.ny, self.nx
        h0 = np.zeros((ny, nx), dtype=real) if initial_depth is None else \
            np.where(p["active"] == 1, np.asarray(initial_depth, dtype=real), real(0)).astype(real)
        dev = {key: cp.asarray(np.ascontiguousarray(p[key]))
               for key in ("hdr", "par", "z", "active", "kind_x", "kind_y", "n2_x", "n2_y", "slope_x", "slope_y")}
        self._p = dev
        self._h = cp.asarray(h0)
        self._qx = cp.zeros((ny, nx + 1), dtype=real)
        self._qy = cp.zeros((ny + 1, nx), dtype=real)
        self._qx_new = cp.zeros((ny, nx + 1), dtype=real)
        self._qy_new = cp.zeros((ny + 1, nx), dtype=real)
        self._fac = cp.ones((ny, nx), dtype=real)
        self._h_max = cp.asarray(h0)
        self._stats = cp.zeros((1,), dtype=cp.float64)
        self._counts = cp.zeros((2,), dtype=cp.int32)
        self._volume = cp.zeros((1,), dtype=cp.float64)
        self._zero = cp.zeros((ny, nx), dtype=real)
        kernels = _module(real)
        self._step_kernel, self._volume_kernel = kernels["li_step"], kernels["li_volume"]

    def step(self, source_m_per_s_device, dt_seconds):
        """Advance ``dt_seconds`` with internal eq. (14) substeps, all on the device (no host read).

        ``source_m_per_s_device``: a device (ny, nx) rate in m s-1 (positive adds water), constant over the step;
        ``None`` is zero.  Ignored on masked cells."""
        import cupy as cp
        dt = float(dt_seconds)
        if not dt > 0:
            raise ValueError("local inertial: dt_seconds must be positive")
        if source_m_per_s_device is None:
            src = self._zero
        else:
            src = cp.ascontiguousarray(cp.asarray(source_m_per_s_device, dtype=self.dtype))
            if src.shape != (self.ny, self.nx):
                raise ValueError(f"local inertial: source must be {(self.ny, self.nx)}, not {src.shape}")
        p = self._p
        self._step_kernel((1,), (THREADS,), (
            p["hdr"], p["par"], p["z"], p["active"], p["kind_x"], p["kind_y"], p["n2_x"], p["n2_y"],
            p["slope_x"], p["slope_y"], src, self._h, self._qx, self._qy, self._qx_new, self._qy_new, self._fac,
            self._h_max, self._stats, self._counts, self.dtype.type(dt)))

    @property
    def depth(self):
        """Water depth, (ny, nx) device array, m (a copy)."""
        return self._h.copy()

    @property
    def qx(self):
        """Unit-width flux on x faces, (ny, nx + 1) device array, m2 s-1, positive towards +x (a copy)."""
        return self._qx.copy()

    @property
    def qy(self):
        """Unit-width flux on y faces, (ny + 1, nx) device array, m2 s-1, positive towards +y (a copy)."""
        return self._qy.copy()

    @property
    def max_depth(self):
        """Running maximum depth since construction, (ny, nx) device array, m (a copy)."""
        return self._h_max.copy()

    def volume(self):
        """Water volume over active cells, a device float64 0-d array, m3 (fixed summation order)."""
        p = self._p
        self._volume_kernel((1,), (THREADS,), (p["hdr"], p["par"], p["active"], self._h, self._volume))
        return self._volume[0].copy()

    def outflow_volume(self):
        """Volume that has left through free-outflow edges since construction, device float64 0-d array, m3."""
        return self._stats[0].copy()

    def diagnostics(self):
        """The last step's substep count and the max-substeps flag, read to the host (tests only)."""
        counts = self._counts.get()
        return {"substeps": int(counts[0]), "substep_limit_hit": int(counts[1])}

    def to_host(self):
        """``(depth, qx, qy, max_depth)`` as host arrays (tests only)."""
        return self._h.get(), self._qx.get(), self._qy.get(), self._h_max.get()
