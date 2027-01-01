"""The anelastic pressure-Poisson solver and projection (woof's own).

On the C-grid of a domain periodic in x and y with ``nz`` layers of
thickness ``dz[k]`` (mass levels ``k``, w levels ``k`` and ``k + 1`` around
them; ``dzw[k]`` the distance between the mass levels ``k - 1`` and ``k``):

    L pi = div(rho0 grad pi)
         = rho[k] (d2pi/dx2 + d2pi/dy2)
           + (rhow[k+1] (pi[k+1] - pi[k]) / dzw[k+1]
              - rhow[k] (pi[k] - pi[k-1]) / dzw[k]) / dz[k]

with the second differences of the 3-point stencil and no flux through the
bottom and the top (w = 0 there).  ``rho`` is the base state's density at
the mass levels, ``rhow`` at the w levels.  The horizontal operator is
diagonal in the discrete Fourier modes of the periodic grid, with the
stencil's own eigenvalues ``(2 cos(2 pi m / n) - 2) / dx^2``, so a DFT in x
and y and one tridiagonal solve in z per mode invert L exactly (to
rounding): the projection leaves ``div(rho0 u)`` at rounding.

The DFTs are dense matrix products (cos and sin tables), the tridiagonal
solves a Thomas sweep over the levels vectorised across the modes: every
operation is an array expression, so CUDA and Metal (the CuPy facade) run
the same device code.  float32 throughout; the mean of pi (the one mode
the Neumann columns leave free) is set to zero.

References: Ogura and Phillips (1962); Lipps and Hemler (1982) for the
anelastic system; Schmidt and Schumann (1989) and the PALM model's
FFT-tridiagonal pressure solver (Maronga et al. 2015, described in the
paper, not ported) for the method.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class AnelasticPoisson:
    """A prepared solver for one grid (device tables)."""

    nx: int
    ny: int
    nz: int
    dx: float
    dy: float
    dz: object          # (nz,) device float32
    dzw: object         # (nz + 1,) device float32, [0] and [nz] unused
    rho: object         # (nz,)
    rhow: object        # (nz + 1,)
    cx: object          # (nx, nx) cos table
    sx: object
    cy: object          # (ny, ny)
    sy: object
    lam: object         # (ny, nx) horizontal eigenvalues
    lower: object       # (nz,) a_k  (coefficient of pi[k-1])
    upper: object       # (nz,) c_k  (coefficient of pi[k+1])

    @classmethod
    def build(cls, nx, ny, dx, dy, z_w, rho, rhow, *, xp=None):
        """``z_w`` the ``nz + 1`` w-level heights (m), ``rho`` the ``nz``
        mass-level and ``rhow`` the ``nz + 1`` w-level base densities."""
        if xp is None:
            import cupy as xp
        z_w = np.asarray(z_w, np.float64)
        nz = z_w.size - 1
        dz = np.diff(z_w)
        zm = 0.5 * (z_w[1:] + z_w[:-1])
        dzw = np.zeros(nz + 1)
        dzw[1:nz] = np.diff(zm)
        dzw[0] = dzw[nz] = 1.0
        rho = np.asarray(rho, np.float64)
        rhow = np.asarray(rhow, np.float64)
        lower = np.zeros(nz)
        upper = np.zeros(nz)
        lower[1:] = rhow[1:nz] / (dz[1:] * dzw[1:nz])
        upper[:-1] = rhow[1:nz] / (dz[:-1] * dzw[1:nz])
        i = np.arange(nx)
        j = np.arange(ny)
        ax = 2.0 * np.pi * np.outer(i, i) / nx
        ay = 2.0 * np.pi * np.outer(j, j) / ny
        lam = ((2.0 * np.cos(2.0 * np.pi * j / ny) - 2.0)[:, None] / dy ** 2
               + (2.0 * np.cos(2.0 * np.pi * i / nx) - 2.0)[None, :] / dx ** 2)
        f = lambda a: xp.asarray(np.ascontiguousarray(a, np.float32))
        return cls(nx=nx, ny=ny, nz=nz, dx=float(dx), dy=float(dy), dz=f(dz),
                   dzw=f(dzw), rho=f(rho), rhow=f(rhow), cx=f(np.cos(ax)),
                   sx=f(np.sin(ax)), cy=f(np.cos(ay)), sy=f(np.sin(ay)),
                   lam=f(lam), lower=f(lower), upper=f(upper))

    # ---- transforms ---------------------------------------------------------
    def forward(self, p):
        """(re, im) of the 2-D DFT of every level of ``p`` (nz, ny, nx)."""
        r1 = p @ self.cx.T
        i1 = -(p @ self.sx.T)
        re = self.cy @ r1 + self.sy @ i1
        im = self.cy @ i1 - self.sy @ r1
        return re, im

    def inverse(self, re, im):
        """The real field whose DFT is (re, im)."""
        r1 = self.cy @ re - self.sy @ im
        i1 = self.cy @ im + self.sy @ re
        out = r1 @ self.cx.T - i1 @ self.sx.T
        return out * np.float32(1.0 / (self.nx * self.ny))

    # ---- the operator and its inverse ----------------------------------------
    def apply(self, pi):
        """L pi (nz, ny, nx), in physical space."""
        import cupy as cp
        dx2, dy2 = np.float32(self.dx ** 2), np.float32(self.dy ** 2)
        lap = ((cp.roll(pi, -1, 2) - 2 * pi + cp.roll(pi, 1, 2)) / dx2
               + (cp.roll(pi, -1, 1) - 2 * pi + cp.roll(pi, 1, 1)) / dy2)
        out = self.rho[:, None, None] * lap
        vert = cp.zeros_like(pi)
        vert[:-1] += self.upper[:-1, None, None] * (pi[1:] - pi[:-1])
        vert[1:] -= self.lower[1:, None, None] * (pi[1:] - pi[:-1])
        return out + vert

    def solve(self, rhs):
        """pi with L pi = rhs and mean(pi) = 0 (rhs's mean is dropped)."""
        import cupy as cp
        re, im = self.forward(rhs)
        lam = self.lam
        nz = self.nz
        a, c = self.lower, self.upper
        diag = lambda k: self.rho[k] * lam - a[k] - c[k]
        # Thomas sweep down the levels, every mode at once (re and im share
        # the matrix).  The (0, 0) mode's columns are singular (Neumann):
        # its first row is replaced by pi = 0 (the gauge).
        zero = (cp.arange(lam.size).reshape(lam.shape) == 0)
        cprime = []
        dre, dim = [], []
        b = diag(0)
        b = cp.where(zero, cp.float32(1.0), b)
        cc = cp.where(zero, cp.float32(0.0), c[0] * cp.ones_like(lam))
        r_re = cp.where(zero, cp.float32(0.0), re[0])
        r_im = cp.where(zero, cp.float32(0.0), im[0])
        cprime.append(cc / b)
        dre.append(r_re / b)
        dim.append(r_im / b)
        for k in range(1, nz):
            b = diag(k) - a[k] * cprime[k - 1]
            cprime.append(c[k] / b)
            dre.append((re[k] - a[k] * dre[k - 1]) / b)
            dim.append((im[k] - a[k] * dim[k - 1]) / b)
        for k in range(nz - 2, -1, -1):
            dre[k] = dre[k] - cprime[k] * dre[k + 1]
            dim[k] = dim[k] - cprime[k] * dim[k + 1]
        pi = self.inverse(cp.stack(dre), cp.stack(dim))
        return pi - pi.mean()

    # ---- divergence, gradient and the projection ------------------------------
    def divergence(self, u, v, w):
        """div(rho0 u) at the mass points: ``u`` (nz, ny, nx) on the west
        faces (periodic), ``v`` (nz, ny, nx) on the south faces, ``w``
        (nz + 1, ny, nx) on the w levels (0 at the bottom and top)."""
        import cupy as cp
        horiz = ((cp.roll(u, -1, 2) - u) / np.float32(self.dx)
                 + (cp.roll(v, -1, 1) - v) / np.float32(self.dy))
        flux = self.rhow[:, None, None] * w
        return (self.rho[:, None, None] * horiz
                + (flux[1:] - flux[:-1]) / self.dz[:, None, None])

    def project(self, u, v, w, dt):
        """Remove the divergent part in place: solve
        L pi = div(rho0 u*) / dt, then u = u* - dt grad pi.  Returns pi."""
        import cupy as cp
        dt = np.float32(dt)
        pi = self.solve(self.divergence(u, v, w) / dt)
        u -= dt * (pi - cp.roll(pi, 1, 2)) / np.float32(self.dx)
        v -= dt * (pi - cp.roll(pi, 1, 1)) / np.float32(self.dy)
        w[1:-1] -= dt * (pi[1:] - pi[:-1]) / self.dzw[1:-1, None, None]
        return pi


class MaskedProjection:
    """The projection with solid cells (resolved obstacles): every face of a
    solid cell is a wall, so the flux through it is zero before and after
    the projection, and the walls do not leak.

    The masked operator ``L_m pi = div(rho0 M grad pi)`` (``M`` zero on the
    walls) is solved on the fluid cells by preconditioned conjugate
    gradients; a solid cell's row is ``d pi`` (``d`` the operator's largest
    diagonal), so the matrix stays symmetric and the solid pi stays 0.  The
    preconditioner is the unmasked solver (:class:`AnelasticPoisson`, the
    DFT-tridiagonal inverse of L), which is exact away from the walls.  The
    fluid cells' constant (the Neumann null space) is removed from every
    residual.  Array expressions only (CUDA and Metal alike).
    """

    def __init__(self, poisson: AnelasticPoisson, solid, *, tol=1e-6, max_iter=200):
        import cupy as cp
        self.p = poisson
        self.solid = cp.asarray(solid).astype(bool)
        self.fluid = ~self.solid
        nf = float(self.fluid.sum())
        if nf == 0:
            raise ValueError("every cell is solid")
        self.n_fluid = nf
        s = self.solid
        # Open faces: u at i (between i-1 and i), v at j, w at levels 1..nz-1.
        self.open_u = ~(s | cp.roll(s, 1, 2))
        self.open_v = ~(s | cp.roll(s, 1, 1))
        self.open_w = cp.zeros((s.shape[0] + 1,) + s.shape[1:], bool)
        self.open_w[1:-1] = ~(s[1:] | s[:-1])
        p = poisson
        self.diag = float(cp.asnumpy(
            p.rho * (2.0 / p.dx ** 2 + 2.0 / p.dy ** 2) + p.lower + p.upper).max())
        self.tol = float(tol)
        self.max_iter = int(max_iter)
        self.iterations = 0

    def mask(self, u, v, w):
        """Zero the flux through every wall (in place)."""
        u *= self.open_u
        v *= self.open_v
        w *= self.open_w

    def _grad(self, pi):
        import cupy as cp
        p = self.p
        gu = (pi - cp.roll(pi, 1, 2)) / np.float32(p.dx) * self.open_u
        gv = (pi - cp.roll(pi, 1, 1)) / np.float32(p.dy) * self.open_v
        gw = cp.zeros_like(self.open_w, dtype=cp.float32)
        gw[1:-1] = (pi[1:] - pi[:-1]) / p.dzw[1:-1, None, None] * self.open_w[1:-1]
        return gu, gv, gw

    def apply(self, pi):
        """-L_m pi on the fluid cells, d pi on the solid ones (SPD)."""
        import cupy as cp
        gu, gv, gw = self._grad(pi)
        out = -self.p.divergence(gu, gv, gw)
        return cp.where(self.solid, np.float32(self.diag) * pi, out)

    def _deflate(self, r):
        import cupy as cp
        mean = cp.sum(cp.where(self.fluid, r, 0.0)) / np.float32(self.n_fluid)
        return cp.where(self.fluid, r - mean, 0.0)

    def _precondition(self, r):
        import cupy as cp
        z = -self.p.solve(self._deflate(r))
        return cp.where(self.solid, r / np.float32(self.diag), self._deflate(z))

    def solve(self, rhs):
        """pi with L_m pi = rhs on the fluid cells (pi = 0 in the solids,
        mean 0 over the fluid)."""
        import cupy as cp
        b = self._deflate(-rhs)
        x = cp.zeros_like(b)
        r = b.copy()
        norm_b = float(cp.sqrt(cp.sum(b * b)))
        self.iterations = 0
        if norm_b == 0.0:
            return x
        z = self._precondition(r)
        d = z.copy()
        rz = cp.sum(r * z)
        for it in range(self.max_iter):
            ad = self.apply(d)
            alpha = rz / cp.sum(d * ad)
            x += alpha * d
            r -= alpha * ad
            r = cp.where(self.solid, r, self._deflate(r))
            self.iterations = it + 1
            if float(cp.sqrt(cp.sum(r * r))) <= self.tol * norm_b:
                break
            z = self._precondition(r)
            rz_new = cp.sum(r * z)
            d = z + (rz_new / rz) * d
            rz = rz_new
        self.residual = float(cp.sqrt(cp.sum(r * r))) / norm_b
        return x

    def project(self, u, v, w, dt):
        """The walls closed, then u = u* - dt M grad pi with
        div(rho0 u) = 0 on the fluid cells.  Returns pi."""
        import cupy as cp
        self.mask(u, v, w)
        dt = np.float32(dt)
        rhs = cp.where(self.fluid, self.p.divergence(u, v, w) / dt, 0.0)
        pi = self.solve(rhs)
        gu, gv, gw = self._grad(pi)
        u -= dt * gu
        v -= dt * gv
        w -= dt * gw
        return pi


__all__ = ["AnelasticPoisson", "MaskedProjection"]
