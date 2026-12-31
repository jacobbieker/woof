"""Sub-grid diffusion closed at resolved obstacles (``obstacle_diffusion_opt = 1``).

``obstacle_opt = 1`` or ``2`` (:mod:`woof.core.obstacles`) blocks the
momentum faces of solid cells, so advection through a facade or roof
vanishes with its velocity.  The LES closure's down-gradient fluxes do not:
WRF's scalar operators (``horizontal_diffusion_s``, ``vertical_diffusion_s``
under ``diff_opt = 2``, ``km_opt = 2`` or ``3``, ``bl_pbl_physics = 0``)
know nothing of the walls, so theta, moisture, TKE and chem still diffuse
between a solid cell and the open air beside, above or below it.
``obstacle_diffusion_opt = 1`` closes those faces: every sub-grid scalar flux
through a face of a solid cell is zero, horizontal and vertical.  This is
woof's own option, beyond WRF parity, and never a default.

* Horizontal: ``wrf_smag_flux_s`` writes each u- and v-face flux of a row
  before ``wrf_smag_hd_s`` takes their divergence; the listed faces (a solid
  cell on either side, by the operator's own index wrap or clamp) are set to
  zero between the two launches.  The divergence's metric terms average
  those face fluxes too, so they see the closed faces as well.
* Vertical: ``wrf_smag_vd_s_walls`` is ``wrf_smag_vd_s`` with the w-level
  flux zero where the cell above or below is solid (the roofs, and every
  face inside a building).

A face with no solid cell beside it keeps the operator's own expression, so
a domain with no solid cell steps the words of the option off; the closure
uses the solid mask of ``obstacle_solid_fraction``, the same cells that
block momentum.  The multi-row launches (``WOOF_SMAG_MULTI``,
``WOOF_SMAG_VD_MULTI``) give the per-row words, and the closure takes the
per-row launches.  Not closed: the surface fluxes at the ground (a solid
column's ground flux enters its own solid cell, which now exchanges with
nothing), the sixth-order filter (``diff_6th_opt``, a numerical filter, not
the closure) and advection's residual through the porous faces' relaxed
velocity.  The kernels are ``kernels/obstacle_diffusion.cu``.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

_BLOCK = 128


@dataclass
class ObstacleDiffusion:
    """One domain's closed faces: flat indices into the u-face (nz, ny,
    nx+1) and v-face (nz, ny+1, nx) flux workspaces, and the solid mask
    (nz, ny, nx) the vertical kernel reads."""

    x_faces: np.ndarray
    y_faces: np.ndarray
    solid: np.ndarray
    receipt: dict = field(default_factory=dict)
    device: tuple | None = None

    def upload(self) -> "ObstacleDiffusion":
        import cupy as cp
        self.device = (cp.asarray(self.x_faces), cp.asarray(self.y_faces),
                       cp.asarray(self.solid))
        return self


def _neighbours(n: int, periodic: bool) -> tuple[np.ndarray, np.ndarray]:
    """The two cells beside each of an axis's n + 1 faces, wrapped on a
    periodic axis and clamped on an open one (smag2d.cu wrf_ix/wrf_iy)."""
    faces = np.arange(n + 1)
    if periodic:
        return (faces - 1) % n, faces % n
    return np.clip(faces - 1, 0, n - 1), np.clip(faces, 0, n - 1)


def build(solid, *, periodic_x: bool, periodic_y: bool) -> ObstacleDiffusion:
    """The closed faces of a (nz, ny, nx) solid mask (True = solid)."""
    solid = np.asarray(solid, bool)
    nz, ny, nx = solid.shape
    west, east = _neighbours(nx, periodic_x)
    south, north = _neighbours(ny, periodic_y)
    closed_x = solid[:, :, west] | solid[:, :, east]
    closed_y = solid[:, south, :] | solid[:, north, :]
    x_faces = np.flatnonzero(closed_x).astype(np.int32)
    y_faces = np.flatnonzero(closed_y).astype(np.int32)
    roofs = int((solid[:-1] & ~solid[1:]).sum())
    receipt = dict(solid_cells=int(solid.sum()), closed_u_faces=int(x_faces.size),
                   closed_v_faces=int(y_faces.size), roof_faces=roofs)
    return ObstacleDiffusion(x_faces=x_faces, y_faces=y_faces,
                             solid=solid.astype(np.uint8), receipt=receipt)


def on(cfg) -> bool:
    return bool(getattr(cfg, "obstacle_diffusion_opt", 0))


def walls(state, cfg) -> ObstacleDiffusion | None:
    """The domain's closed faces, attaching the obstacles first if this is
    the first reader; ``None`` when the option is off or nothing is solid."""
    if not on(cfg):
        return None
    if getattr(state, "_obstacles", False) is False:
        from woof.core import obstacles
        obstacles.attach(state, cfg)
    return getattr(state, "_obstacle_diffusion", None)


def _kernel(name: str):
    from woof.core.kernels import get_kernel
    return get_kernel("obstacle_diffusion", name)


def close_horizontal(closed: ObstacleDiffusion, flux_x, flux_y) -> None:
    """Zero the closed u- and v-face fluxes of one scalar row."""
    x_dev, y_dev, _ = closed.device
    kernel = _kernel("obstacle_zero_faces")
    for flux, faces in ((flux_x, x_dev), (flux_y, y_dev)):
        count = int(faces.size)
        if count:
            kernel(((count + _BLOCK - 1) // _BLOCK,), (_BLOCK,),
                   (flux, faces, np.int32(count)))


def vertical_kernel():
    """``wrf_smag_vd_s_walls``: ``wrf_smag_vd_s``'s arguments with the solid
    mask after ``khv``."""
    return _kernel("wrf_smag_vd_s_walls")
