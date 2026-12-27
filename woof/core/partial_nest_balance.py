"""Water balance at the top of a two-way partial-depth band (``balance_water``).

The band and its parent each move water through the interface: the parent's
transport takes it from, or gives it to, the parent's cells below, which the
feedback then overwrites with the band's, whose own top face moved another
amount.  The difference was made or lost.  Here the parent's first level above
the interface is given what the band's face moved in place of what its own did
(Berger and Colella 1989, J. Comput. Phys. 82, 64-84: refluxing), per species,
numbers with their masses, over the columns the feedback writes:

* :meth:`Balance.measure` forms the parent's own face flux ahead of the last
  RK stage, with the parent's transport kernels on the levels around the face,
  the limiter included;
* :meth:`Balance.add` sums the band's face flux over its steps;
* :meth:`Balance.settle` corrects the level at the feedback.  A cell that
  cannot pay stops at zero and owes the rest, which later steps take first.
  The debt is in the band's checkpoint (:data:`DEBT`).

Heat, momentum and dry mass are not balanced.  Positive fluxes go down.
"""

from __future__ import annotations

from types import SimpleNamespace

import cupy as cp
import numpy as np

from woof.core.constants import G, RVOVRD
from woof.core.partial_nest import PartialNestRefused
from woof.core.state import DTYPE

#: The parent state's attribute that holds its bands' balances.
ATTR = "_band_balances"
#: The band state's scratch slot of the unpaid water: Pa kg/kg on the parent's cells (numbers: Pa /kg).
DEBT = "band_water_debt"
#: Levels each side of the face whose fluxes and limiter the face's own flux reads.
REACH = 4


def why_not(band, pcfg, siblings=()) -> str | None:
    """Why this band's water cannot be balanced, or ``None``."""
    if not (int(band.feedback) and "t" in tuple(band.feedback_fields)):
        return "the band feeds no water back"
    if not getattr(pcfg, "moist", False):
        return "the parent carries no water"
    for key in ("moist_adv_opt", "scalar_adv_opt"):
        if int(getattr(pcfg, key, 1)) not in (0, 1):
            return (f"the parent moves its water with {key} = {int(getattr(pcfg, key))}, and the balance "
                    "supports 0 and 1")
    if int(getattr(pcfg, "zadvect_implicit", 0) or 0):
        return "the parent moves its water with zadvect_implicit, which the balance does not support"
    from woof.core.partial_nest_fall import _shares_columns
    if any(_shares_columns(band, other) for other in siblings):
        return "another band of the same parent lies over the same columns"
    return None


def default_choice(band, pcfg, ccfg, siblings=()):
    """``(on, note)`` for a band that does not set the key: on in correct mode where it is supported."""
    from woof import correct_mode
    from woof.quirk_corrections import CORRECTIONS
    corrected = any(getattr(ccfg, c.key) == c.corrected for c in CORRECTIONS if c.route == "wrf")
    if (correct_mode.STRICT or correct_mode.exact_run() or not corrected or not int(band.feedback)
            or "t" not in tuple(band.feedback_fields) or not getattr(pcfg, "moist", False)):
        return False, None
    why = why_not(band, pcfg, siblings)
    if why is None:
        return True, None
    return False, (f"balance_water is off: {why}. Water that the wind carries through the top of this "
                   "partial-depth band is then made or lost there.")


def refuse(band, pcfg, siblings=()) -> None:
    why = why_not(band, pcfg, siblings)
    if why is not None:
        raise PartialNestRefused(f"balance_water = true: {why}")


def keep_checkpoint_setting(dc, was, restart):
    """``dc`` with the ``balance_water`` of its checkpoint's band table ``was``: a checkpoint
    without the key ran without the balance.  A configuration that sets the other value is refused."""
    from dataclasses import replace
    band, kept = dc.partial_nest, bool(was.get("balance_water", False))
    if kept == bool(band.balance_water):
        return dc
    said = f"domain grid_id = {dc.grid_id}: {restart} was written with balance_water = {str(kept).lower()}"
    if band.balance_set:
        raise PartialNestRefused(
            f"{said} and this configuration sets balance_water = {str(bool(band.balance_water)).lower()}; "
            "set the checkpoint's value, leave the key out, or start a new forecast")
    from woof.explain import warn
    warn(f"{said} and the resumed run keeps it.")
    changed = replace(band, balance_water=kept)
    object.__setattr__(changed, "fallout_set", band.fallout_set)
    return replace(dc, partial_nest=changed)


class Balance:
    """One band's interface water (module docstring)."""

    def __init__(self, nest):
        from woof.core.nest_interp import feedback_parent_bounds
        band = nest.band
        refuse(band, nest.pcfg)
        r = int(band.parent_grid_ratio)
        i_lo, i_hi, j_lo, j_hi = feedback_parent_bounds(nest.regs[""], spec_zone=nest.ccfg.spec_zone)
        j0, i0 = int(band.j_parent_start) - 1, int(band.i_parent_start) - 1
        self.nest, self.ratio = nest, r
        self.window = (slice(j_lo, j_hi + 1), slice(i_lo, i_hi + 1))
        self.fine = (slice((j_lo - j0) * r, (j_hi + 1 - j0) * r), slice((i_lo - i0) * r, (i_hi + 1 - i0) * r))
        shape = (len(nest.species), j_hi + 1 - j_lo, i_hi + 1 - i_lo)
        #: Pa kg/kg moved down through the face in one parent step, on the parent's cells.
        self.by_parent, self.by_band = cp.zeros(shape, dtype=DTYPE), cp.zeros(shape, dtype=DTYPE)
        nest.child.scratch(shape, DEBT)[...] = 0
        nz, k = int(nest.pcfg.nz), nest.k
        self.levels = slice(max(0, k - REACH), min(nz, k + REACH))
        self.measured = False

    def forget(self) -> None:
        """Drop a step's sums (a restored run begins at a step's start)."""
        self.measured = False
        self.by_band[...] = 0

    def measure(self, cfg, ru, rv, ww, dt, physics=None, fixed=None) -> None:
        """The parent's face flux over its step, from the arguments of its last scalar stage."""
        from woof.core.advection import scalar_horizontal_order, vertical_orders
        from woof.core.kernels import get_kernel
        from woof.core.moist import _mut2d, launch_pd_fluxes, pd_west_symmetric, transport_option
        p, at = self.nest.parent, self.levels
        ny, nx = p.mup.shape
        n, face = at.stop - at.start, self.nest.k - at.start
        column = SimpleNamespace(**{name: getattr(p, name)[at] for name in ("c1h", "c2h", "rdnw", "fnm", "fnp")})
        work = p.scratch(((n + 1) * 8, ny + 1, nx + 1), "partial_nest_balance").reshape(-1)
        room, start = {}, 0
        for name, shape in {"fxl": (n, ny, nx + 1), "fxc": (n, ny, nx + 1), "fyl": (n, ny + 1, nx),
                            "fyc": (n, ny + 1, nx), "fzl": (n + 1, ny, nx), "fzc": (n + 1, ny, nx),
                            "q0": (n, ny, nx), "scale": (n, ny, nx)}.items():
            size = int(np.prod(shape))
            room[name], start = work[start:start + size].reshape(shape), start + size
        fluxes = tuple(room[name] for name in ("fxl", "fxc", "fyl", "fyc", "fzl", "fzc"))
        mu0, mu = p.mub2d + p.mup0, p.mub2d + p.mup
        bounded = bool(cfg.specified or cfg.nested)
        open_x, open_y = bool(cfg.open_x or bounded), bool(cfg.open_y or bounded)
        edge = (p.msft if p.has_msf else cp.ones((ny, nx), dtype=DTYPE))
        dt = float(dt)
        for m, name in enumerate(self.nest.species):
            limited = transport_option(p, cfg, name) == 1
            q, q0 = getattr(p, name)[at], getattr(p, name + "0")[at]
            if limited:
                sources = [s[at] for s in (fixed.get(name) if fixed is not None else None,
                                           physics.scalar_for(name) if physics is not None else None) if s is not None]
                if sources:                       # the limiter's time-t scalar holds the step's sources (moist._pd_fold_sources)
                    mass = column.c1h[:, None, None] * mu0[None] + column.c2h[:, None, None]
                    room["q0"][...] = q0 + sum(DTYPE(dt) * s for s in sources) / mass
                    q0 = room["q0"]
            q, q0 = cp.ascontiguousarray(q), cp.ascontiguousarray(q0)
            launch_pd_fluxes(q, q0, ru[at], rv[at], ww[at.start:at.stop + 1], mu, column, cfg.dx, cfg.dy, dt, *fluxes,
                             msft=edge, has_msf=p.has_msf, open_x=open_x, open_y=open_y,
                             west_symmetric=pd_west_symmetric(cfg), vorder=vertical_orders(cfg)[0],
                             horder=scalar_horizontal_order(cfg))
            low, more = room["fzl"][face][self.window], room["fzc"][face][self.window]
            if limited:
                get_kernel("pd_advection", "pd_scale_field")(
                    ((nx + 31) // 32, (ny + 7) // 8, n), (32, 8, 1),
                    (q0, _mut2d(mu0, ny, nx), *fluxes, column.c1h, column.c2h, column.rdnw, edge,
                     DTYPE(1.0 / cfg.dx), DTYPE(1.0 / cfg.dy), DTYPE(dt), room["scale"], np.int32(n), np.int32(ny),
                     np.int32(nx), np.int32(p.has_msf), np.int32(open_x), np.int32(open_y)))
                scale = room["scale"]
                more = more * cp.where(more > 0, scale[face][self.window], scale[face - 1][self.window])
            self.by_parent[m] = DTYPE(dt) * edge[self.window] * (low + more)
        self.by_band[...] = 0                       # a new parent step: the band's follow
        self.measured = True

    def add(self, m, name, flux, dt) -> None:
        """One band step's face flux of species ``m`` (its map factor in), as the parent's cells
        count it.  Called ahead of the band's update, which gives away no more than its last
        level holds (nest_top_scalar_apply's clamp)."""
        c, r = self.nest.child, self.ratio
        top, at = self.nest.k - 1, self.fine
        mass = (c.c1h[top] * (c.mub2d[at] + c.mup[at]) + c.c2h[top]) * cp.abs(c.dnw[top])
        moved = cp.maximum(DTYPE(float(dt)) * flux[at], -getattr(c, name)[top][at] * mass)
        if c.has_msf:
            moved = moved / (c.msft[at] * c.msft[at])
        ny, nx = self.by_band.shape[1:]
        moved = moved.reshape(ny, r, nx, r).sum(axis=(1, 3)) * DTYPE(1.0 / (r * r))
        if c.has_msf:
            msft = self.nest.parent.msft[self.window]
            moved = moved * msft * msft
        self.by_band[m] += moved

    def settle(self) -> None:
        """Correct the parent's first level above the interface."""
        if not self.measured:
            return
        p, k = self.nest.parent, self.nest.k
        debt = self.debt()
        mass = ((p.c1h[k] * (p.mub2d + p.mup) + p.c2h[k]) * cp.abs(p.dnw[k]))[self.window]
        at = (k,) + self.window
        for m, name in enumerate(self.nest.species):
            field = getattr(p, name)
            now = field[at]
            owed = now * mass + (self.by_parent[m] - self.by_band[m]) + debt[m]
            new = cp.maximum(owed, DTYPE(0.0)) / mass
            debt[m] = cp.minimum(owed, DTYPE(0.0))
            if name == "qv" and getattr(p, "use_theta_m", 0):       # theta itself does not change
                base = p.thb[at] if p.thb.ndim == 3 else p.thb[k]
                ratio = (DTYPE(1.0) + DTYPE(RVOVRD) * new) / (DTYPE(1.0) + DTYPE(RVOVRD) * now)
                p.thp[at] = (p.thp[at] + base) * ratio - base
            field[at] = new
        self.forget()

    def debt(self):
        return self.nest.child.scratch(self.by_band.shape, DEBT)

    def debt_kg(self) -> dict:
        """The unpaid water over the band, kg per species (numbers: count), positive."""
        cfg, p = self.nest.pcfg, self.nest.parent
        area = float(cfg.dx) * float(cfg.dy) / float(G)
        owed = -self.debt().astype(cp.float64)
        if p.has_msf:
            owed = owed / (p.msft * p.msft)[self.window]
        return {name: float(total) * area for name, total in zip(self.nest.species, cp.asnumpy(owed.sum(axis=(1, 2))))}


def measure(state, cfg, ru, rv, ww, dt, physics=None, fixed=None) -> None:
    """The dynamics' call ahead of the last scalar stage of a band's parent."""
    for balance in getattr(state, ATTR, ()):
        balance.measure(cfg, ru, rv, ww, dt, physics, fixed)


def attach(nest) -> Balance:
    balance = Balance(nest)
    setattr(nest.parent, ATTR, getattr(nest.parent, ATTR, ()) + (balance,))
    return balance
