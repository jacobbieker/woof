"""Chem rows kept out of resolved buildings (``obstacle_opt = 2``, opt-in).

``obstacle_opt = 1`` (:mod:`woof.core.obstacles`) blocks the momentum faces
of solid cells but masks no scalar: sub-grid diffusion still carries
tracer across a facade, and a surface emission under a building's
footprint is put inside it.  ``obstacle_opt = 2`` is ``1`` plus this: at
the end of every chem step (after transport and every chem process) each
solid cell's chem mass goes back to the open air beside it and the solid
cell is left at zero.  This is woof's own option, beyond WRF parity, and is
never a default.

Where the mass goes.  A solid cell with open face neighbours (west, east,
south, north, above, below) shares its mass among them, all with the same
mixing-ratio increment: ``dq = q_s m_s / sum(m_r)``, with ``m`` each cell's
dry-air mass, which is the mass the chem ledger counts
(``kernels/chem_ledger.cu``).  A solid cell with no open neighbour (inside
a block) sends its mass to the first open cell above it in its column,
which is the roof air.  A building that reaches the model top has no such
cell and is refused when the walls are built.

The arithmetic is float64 and a fixed-order gather (each receiving cell
sums its donors in the same order every step), so it is deterministic and
conserves mass to the float32 rounding of the receiving fields.  The chem
driver files that rounding in the ledger's ``transport`` bucket.

Only chem rows are masked: theta, moisture and TKE are not (documented
limitation, as for ``obstacle_opt = 1``).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

#: Open-neighbour offsets ``(dk, dj, di)``, in the gather's fixed order.
NEIGHBOURS = ((0, 0, -1), (0, 0, 1), (0, -1, 0), (0, 1, 0), (1, 0, 0),
              (-1, 0, 0))
SCALAR_OPTION = 2


@dataclass
class ScalarWalls:
    """Host and device index lists of one domain's solid-cell return.

    ``donor`` holds the solid cells (flat ``(k*ny + j)*nx + i``);
    ``recv`` (donors, 6) their receiving open cells, ``-1`` where a slot is
    unused; ``receiver`` the distinct receiving cells and ``inbound``
    (receivers, K) the donor slots each one sums, ``len(donor)`` (a zero
    donor) where unused.
    """

    donor: np.ndarray
    recv: np.ndarray
    receiver: np.ndarray
    inbound: np.ndarray
    receipt: dict = field(default_factory=dict)
    device: tuple | None = None

    @property
    def count(self) -> int:
        return int(self.donor.size)

    def upload(self) -> "ScalarWalls":
        import cupy as cp
        recv = np.where(self.recv < 0, 0, self.recv)
        self.device = (cp.asarray(self.donor), cp.asarray(recv),
                       cp.asarray(self.recv >= 0),
                       cp.asarray(self.receiver), cp.asarray(self.inbound))
        return self


def build(solid: np.ndarray, *, periodic_x: bool, periodic_y: bool
          ) -> ScalarWalls:
    """The return lists for a (nz, ny, nx) solid mask (True = solid)."""
    solid = np.asarray(solid, bool)
    nz, ny, nx = solid.shape
    ks, js, is_ = np.nonzero(solid)
    donors = ((ks * ny + js) * nx + is_).astype(np.int64)
    recv = np.full((donors.size, len(NEIGHBOURS)), -1, np.int64)
    for slot, (dk, dj, di) in enumerate(NEIGHBOURS):
        k, j, i = ks + dk, js + dj, is_ + di
        ok = (k >= 0) & (k < nz)
        if periodic_y:
            j = j % ny
        else:
            ok &= (j >= 0) & (j < ny)
        if periodic_x:
            i = i % nx
        else:
            ok &= (i >= 0) & (i < nx)
        kc, jc, ic = (np.clip(k, 0, nz - 1), np.clip(j, 0, ny - 1),
                      np.clip(i, 0, nx - 1))
        ok &= ~solid[kc, jc, ic]
        recv[ok, slot] = ((kc * ny + jc) * nx + ic)[ok]
    enclosed = np.flatnonzero((recv < 0).all(axis=1))
    roof = 0
    for d in enclosed:
        k, j, i = ks[d], js[d], is_[d]
        above = np.flatnonzero(~solid[k + 1:, j, i])
        if above.size == 0:
            raise ValueError(
                f"obstacle_opt = 2: the building in column (j={j}, i={i}) "
                "reaches the model top, so the chem inside it has no open "
                "cell to return to; raise ztop above the tallest building")
        recv[d, 4] = ((k + 1 + above[0]) * ny + j) * nx + i
        roof += 1
    slots, donor_of = np.nonzero(recv.T >= 0)
    targets = recv.T[slots, donor_of]
    order = np.lexsort((donor_of, targets))
    targets, donor_of = targets[order], donor_of[order]
    receiver, first, counts = np.unique(targets, return_index=True,
                                        return_counts=True)
    width = int(counts.max()) if counts.size else 1
    inbound = np.full((receiver.size, width), donors.size, np.int64)
    for r, (start, n) in enumerate(zip(first, counts)):
        inbound[r, :n] = donor_of[start:start + n]
    receipt = dict(option=SCALAR_OPTION, solid_cells=int(donors.size),
                   receiving_cells=int(receiver.size),
                   enclosed_to_roof=int(roof), max_inbound=width)
    return ScalarWalls(donor=donors, recv=recv, receiver=receiver,
                       inbound=inbound, receipt=receipt)


def attach(state, cfg, solid, *, periodic_x: bool, periodic_y: bool):
    """Build and keep ``state._obstacle_scalars`` (None when off or empty)."""
    if int(getattr(cfg, "obstacle_opt", 0)) != SCALAR_OPTION:
        state._obstacle_scalars = None
        return None
    walls = build(solid > 0, periodic_x=periodic_x, periodic_y=periodic_y)
    state._obstacle_scalars = walls.upload() if walls.count else None
    return walls


def cell_mass(state, cells):
    """Dry-air mass of the flat mass-grid ``cells`` (float64, any shape), up
    to the constant ``dx dy / g``: the chem ledger's weight
    ``(c1h (mub + mup) + c2h) |dnw| / msft^2`` (``kernels/chem_ledger.cu``),
    evaluated at those cells only."""
    import cupy as cp
    nz, ny, nx = state.p.shape
    k = cells // (ny * nx)
    ji = cells - k * (ny * nx)
    mu = (state.mub2d.reshape(-1)[ji].astype(cp.float64)
          + state.mup.reshape(-1)[ji].astype(cp.float64))
    w = (state.c1h.astype(cp.float64)[k] * mu
         + state.c2h.astype(cp.float64)[k])
    w = w * cp.abs(state.dnw.astype(cp.float64))[k]
    if state.has_msf:
        m = state.msft.reshape(-1)[ji].astype(cp.float64)
        w = w / (m * m)
    return w


def apply(state, fields) -> None:
    """Return every solid cell's chem to the open air (see module doc)."""
    import cupy as cp
    walls = getattr(state, "_obstacle_scalars", None)
    if walls is None or not fields:
        return
    donor, recv, used, receiver, inbound = walls.device
    share = (cell_mass(state, recv) * used).sum(axis=1)
    weight = cell_mass(state, donor) / share
    pad = cp.zeros(1, cp.float64)
    for q in fields:
        if not q.flags.c_contiguous:
            raise ValueError("obstacle_opt = 2 needs C-contiguous chem fields")
        flat = q.reshape(-1)
        dq = cp.concatenate((flat[donor].astype(cp.float64) * weight, pad))
        flat[receiver] = (flat[receiver].astype(cp.float64)
                          + dq[inbound].sum(axis=1)).astype(flat.dtype)
        flat[donor] = 0
