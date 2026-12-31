"""Box perturbation of theta inside the faces of an LES nest child.

A one-way LES child is driven through its lateral boundary by smooth
parent fields and has to grow its own turbulence while the inflow is
carried across it.  This module adds random theta forcing in boxes just
inside each selected face (DeLeon et al. 2018, Ma & Senocak 2023), the
method ERF ships as its box perturbation.  ERF is BSD-3-Clause; this is
a new implementation of the published method and of ERF's choices noted
below, not a copy of its source (see PROVENANCE.md and NOTICE).

The method, per selected face:

* Boxes of ``h`` x ``h`` x ``v`` cells (along the face, into the domain,
  vertical) fill ``layers`` rows inward from ``offset`` cells inside the
  face and stack from the ground to the perturbed depth.  West and east
  strips span the full face; south and north strips stop at the west and
  east strips, so no corner cell is forced twice (as ERF).  An along-face
  remainder smaller than one box is left unforced, split evenly between
  the two ends.
* At each refresh the box's mean wind ``Um = |(mean u, mean v)|`` sets
  its amplitude by Ma & Senocak (2023) Eq. 8,
  ``dtheta = Ri * Um**2 / (g * beta * H)`` with ``beta = 1 / theta_ref``
  and ``H`` the box height.  With ``intensity > 0`` (the pseudo-gravity
  option) ``g`` is replaced by the ``g'`` that makes
  ``dtheta = intensity * theta_ref``, which trips the flow mechanically
  with the same amplitude whatever the wind or box size.
* Each cell draws ``r`` uniform in [-1, 1) from a counter-based Philox
  stream keyed on (seed, grid_id, face, refresh count).  The cell's rate
  is ``r * dtheta / T`` (K/s), with ``T = lref / Um_face`` the time the
  face-mean wind takes to cross one box diagonal ``lref`` and a
  hash-keyed +/-10 % spread (ERF's).  The face's rates are made
  zero-mean, so the forcing adds no net heat.  The face holds these
  rates for ``T`` seconds of child model time, then refreshes.
* ``source`` adds the rates to the theta tendency on every RK stage (in
  the tendency's own coupled units, beside the physics tendencies);
  ``direct`` adds ``rate * dt`` to theta at the start of every child
  step.  Either way a box receives ``dtheta`` per refresh.

``faces = "inflow"`` re-reads each face's mean normal wind over the
perturbed depth at every refresh and holds a face at zero while its wind
leaves the domain.

OFF is absolute: ``box_perturbation = "off"`` (the default) builds no
object, the coupler and the dycore test one attribute and run nothing
else, and the trajectory is byte-identical to a build without this
module.

A resumed run rebuilds this object and refreshes every face at its first
step, so a run continued from a checkpoint is not bitwise the unbroken
run once this option is on.
"""

from __future__ import annotations

import math

import numpy as np

from woof.core import constants as c

MODES = ("off", "source", "direct")
FACES = ("west", "east", "south", "north")
#: Stable face -> RNG key codes.  Never renumber.
FACE_CODES = {"west": 0, "east": 1, "south": 2, "north": 3}
#: Refresh-interval spread, +/- this fraction (ERF's 10 %).
INTERVAL_SPREAD = 0.1
#: Automatic box sizing: height = depth * this, horizontal = 2 x height.
AUTO_HEIGHT_FRACTION = 1.0 / 8.0
AUTO_ASPECT = 2.0
#: Draw stream for the interval spread, separate from the cell draws.
_INTERVAL_STREAM = 1
#: A calm face (zero box-mean wind) is re-read after this many seconds.
CALM_RETRY_SECONDS = 60.0
_CELL_STREAM = 0


def _refused(message: str):
    from woof.config import ConfigurationRefused

    return ConfigurationRefused(message)


def parse_faces(spec: str) -> tuple[str, ...] | str:
    """``"all"`` -> the four faces, ``"inflow"`` -> ``"inflow"``, else the listed faces."""
    if spec == "all":
        return FACES
    if spec == "inflow":
        return "inflow"
    names = tuple(part.strip() for part in str(spec).split(","))
    if not names or any(name not in FACES for name in names) \
            or len(set(names)) != len(names):
        raise _refused(
            "box_perturbation_faces must be 'all', 'inflow' or a comma list "
            f"of distinct faces from {', '.join(FACES)}; got {spec!r}.")
    return tuple(face for face in FACES if face in names)


def per_face(values, name: str, default: int | None = None) -> dict[str, int]:
    """One value for every face, or four in (west, east, south, north) order."""
    values = tuple(values)
    if not values and default is not None:
        values = (default,)
    if len(values) not in (1, 4) or any(
            type(v) is not int for v in values):
        raise _refused(
            f"{name} must be one integer or four (west, east, south, north); "
            f"got {values!r}.")
    if len(values) == 1:
        values = values * 4
    return dict(zip(FACES, values))


def _finite(value, name: str, *, positive: bool) -> float:
    if type(value) is bool or not isinstance(value, (int, float)) \
            or not math.isfinite(value) or (value <= 0 if positive else value < 0):
        raise _refused(
            f"{name} must be a finite number {'> 0' if positive else '>= 0'}; "
            f"got {value!r}.")
    return float(value)


def validate(cfg) -> None:
    """Schema checks for every ``box_perturbation*`` key, on or off."""
    mode = cfg.box_perturbation
    if mode not in MODES:
        raise _refused(
            f"box_perturbation must be one of {MODES}; got {mode!r}.")
    seed = cfg.box_perturbation_seed
    if type(seed) is not int or seed < 0:
        raise _refused(
            f"box_perturbation_seed must be a non-negative integer; got {seed!r}.")
    parse_faces(cfg.box_perturbation_faces)
    layers = per_face(cfg.box_perturbation_layers, "box_perturbation_layers")
    if min(layers.values()) < 1:
        raise _refused(f"box_perturbation_layers must be >= 1; got {layers}.")
    offsets = per_face(cfg.box_perturbation_offset, "box_perturbation_offset",
                       default=int(getattr(cfg, "relax_zone", 4)))
    spec_zone = int(getattr(cfg, "spec_zone", 1))
    if mode != "off" and min(offsets.values()) < spec_zone:
        raise _refused(
            f"box_perturbation_offset must keep the boxes off the specified "
            f"rim (>= spec_zone = {spec_zone}); got {offsets}.")
    cells = tuple(cfg.box_perturbation_box_cells)
    if cells and (len(cells) != 2 or any(type(v) is not int or v < 1
                                        for v in cells)):
        raise _refused(
            "box_perturbation_box_cells must be () (sized from the depth) or "
            f"two positive integers (horizontal, vertical); got {cells!r}.")
    _finite(cfg.box_perturbation_depth, "box_perturbation_depth", positive=False)
    _finite(cfg.box_perturbation_richardson, "box_perturbation_richardson",
            positive=True)
    _finite(cfg.box_perturbation_theta_ref, "box_perturbation_theta_ref",
            positive=True)
    _finite(cfg.box_perturbation_intensity, "box_perturbation_intensity",
            positive=False)
    if mode == "off":
        return
    if not cfg.nested:
        raise _refused(
            "box_perturbation forces the faces of a nest child and requires "
            "nested = true; this domain is not a nest child.")
    if cfg.inflow_perturbation:
        raise _refused(
            "box_perturbation and inflow_perturbation both seed this child's "
            "inflow; choose one.")


def parent_pbl_refusal(depth_m: float, parent_bl_pbl_physics: int | None) -> str | None:
    """None when the depth is set or the parent diagnoses a PBLH, else the refusal."""
    if float(depth_m) > 0.0:
        return None
    if parent_bl_pbl_physics is not None and int(parent_bl_pbl_physics) != 0:
        return None
    return ("box_perturbation_depth = 0 reads the perturbed depth from the "
            "parent's PBLH and therefore requires a parent running a PBL "
            "scheme; set box_perturbation_depth (m) or give the parent "
            "bl_pbl_physics != 0")


def draw_cells(seed: int, grid_id: int, face: str, count: int,
               shape: tuple[int, ...]) -> np.ndarray:
    """Uniform [-1, 1) float64 cell draws for one face refresh."""
    sequence = np.random.SeedSequence(entropy=(
        int(seed), int(grid_id), FACE_CODES[face], int(count), _CELL_STREAM))
    return np.random.Generator(np.random.Philox(sequence)).uniform(
        -1.0, 1.0, size=shape)


def interval_factor(seed: int, grid_id: int, face: str, count: int) -> float:
    """The refresh's 1 +/- INTERVAL_SPREAD factor, keyed like the cell draws."""
    sequence = np.random.SeedSequence(entropy=(
        int(seed), int(grid_id), FACE_CODES[face], int(count), _INTERVAL_STREAM))
    r = np.random.Generator(np.random.Philox(sequence)).uniform(0.0, 1.0)
    return 1.0 - INTERVAL_SPREAD + 2.0 * INTERVAL_SPREAD * float(r)


def box_amplitude(um: np.ndarray, box_height_m: float, *, richardson: float,
                  theta_ref: float, intensity: float) -> np.ndarray:
    """Ma & Senocak (2023) Eq. 8 per box, in K (0 where the box is calm)."""
    um = np.asarray(um, dtype=np.float64)
    if intensity > 0.0:
        return np.where(um > 0.0, intensity * theta_ref, 0.0)
    beta = 1.0 / theta_ref
    return richardson * um * um / (c.G * beta * box_height_m)


def strip_layout(faces, nx: int, ny: int, layers: dict, offsets: dict,
                 h: int) -> dict[str, tuple[int, int, int, int, int]]:
    """Each face's strip ``(y0, y1, x0, x1, n_along)`` in mass cells.

    ``n_along`` boxes of ``h`` cells along the face, centred; ``layers``
    boxes of ``h`` cells deep.  West/east span the face, south/north stop
    at the west/east strips present.
    """
    out = {}
    depth = {face: layers[face] * h for face in FACES}
    w_end = offsets["west"] + depth["west"] if "west" in faces else None
    e_start = nx - offsets["east"] - depth["east"] if "east" in faces else None
    for face in faces:
        if face in ("west", "east"):
            a0 = offsets["south"] if "south" in faces else offsets[face]
            a1 = ny - (offsets["north"] if "north" in faces else offsets[face])
            if face == "west":
                x0, x1 = offsets["west"], offsets["west"] + depth["west"]
            else:
                x0, x1 = nx - offsets["east"] - depth["east"], nx - offsets["east"]
        else:
            a0 = w_end if w_end is not None else offsets[face]
            a1 = e_start if e_start is not None else nx - offsets[face]
            if face == "south":
                y0, y1 = offsets["south"], offsets["south"] + depth["south"]
            else:
                y0, y1 = ny - offsets["north"] - depth["north"], ny - offsets["north"]
        n_along = max(0, (a1 - a0) // h)
        pad = ((a1 - a0) - n_along * h) // 2
        a0, a1 = a0 + pad, a0 + pad + n_along * h
        if face in ("west", "east"):
            y0, y1 = a0, a1
        else:
            x0, x1 = a0, a1
        if min(x0, y0) < 0 or x1 > nx or y1 > ny or x1 <= x0 or y1 <= y0 \
                or n_along < 1:
            raise ValueError(
                f"box_perturbation {face} strip does not fit the {nx} x {ny} "
                f"child: offset {offsets[face]}, {layers[face]} layers of "
                f"{h}-cell boxes")
        out[face] = (y0, y1, x0, x1, n_along)
    return out


def box_means(field: np.ndarray, face: str, h: int, v: int) -> np.ndarray:
    """Box means of a strip ``(nzb*v, ny_s, nx_s)``, shaped (nzb, n_along, layers).

    The along-face axis comes first after the vertical; the into-domain
    axis counts layers from the face inward.
    """
    nzv, ny_s, nx_s = field.shape
    blocks = field.reshape(nzv // v, v, ny_s // h, h, nx_s // h, h)
    means = blocks.mean(axis=(1, 3, 5), dtype=np.float64)
    if face in ("west", "east"):
        out = means                         # (nzb, along=y, into=x)
        return out if face == "west" else out[:, :, ::-1]
    out = means.transpose(0, 2, 1)          # (nzb, along=x, into=y)
    return out if face == "south" else out[:, :, ::-1]


def expand_boxes(values: np.ndarray, face: str, h: int, v: int) -> np.ndarray:
    """Inverse layout of :func:`box_means`: per-box values onto the strip's cells."""
    if face in ("east", "north"):
        values = values[:, :, ::-1]
    if face in ("south", "north"):
        values = values.transpose(0, 2, 1)
    return np.repeat(np.repeat(np.repeat(values, v, axis=0), h, axis=1), h, axis=2)


class BoxPerturbation:
    """Per-child perturbation state; attached to the child state by the coupler."""

    def __init__(self, child_node):
        cfg = child_node.cfg
        run = cfg.run
        self.grid_id = int(cfg.grid_id)
        self.mode = str(run.box_perturbation)
        self.seed = int(run.box_perturbation_seed)
        selection = parse_faces(run.box_perturbation_faces)
        self.inflow_only = selection == "inflow"
        self.faces = FACES if self.inflow_only else selection
        self.layers = per_face(run.box_perturbation_layers, "box_perturbation_layers")
        self.offsets = per_face(run.box_perturbation_offset, "box_perturbation_offset",
                                default=int(run.relax_zone))
        self.box_cells = tuple(run.box_perturbation_box_cells)
        self.depth_cfg = float(run.box_perturbation_depth)
        self.richardson = float(run.box_perturbation_richardson)
        self.theta_ref = float(run.box_perturbation_theta_ref)
        self.intensity = float(run.box_perturbation_intensity)
        self.nz, self.ny, self.nx = int(run.nz), int(run.ny), int(run.nx)
        self.dx, self.dy = float(run.dx), float(run.dy)
        ratio = int(cfg.parent_grid_ratio)
        self._footprint = (
            int(cfg.j_parent_start) - 1, int(cfg.i_parent_start) - 1,
            max(1, self.ny // ratio), max(1, self.nx // ratio))
        #: Perturbed depth (m), set by the coupler at each force.
        self.depth_m: float | None = self.depth_cfg if self.depth_cfg > 0 else None
        self._z_full: np.ndarray | None = None
        self._auto_cells: tuple[int, int] | None = None
        #: Per face: refresh count, next refresh time (s), held geometry.
        self.count = {face: 0 for face in self.faces}
        self.next_time = {face: -math.inf for face in self.faces}
        self.held: dict[str, tuple] = {}
        self.rate = None                     # (nz, ny, nx) K/s on the card
        self.receipt_rows: dict[str, dict] = {}

    # -- geometry -------------------------------------------------------

    def _full_heights(self, state) -> np.ndarray:
        """Domain-mean base-state full-level height AGL (m), cached."""
        if self._z_full is None:
            phb = state.phb
            mean = phb.mean(axis=(1, 2), dtype=np.float64) \
                if getattr(phb, "ndim", 1) == 3 else phb
            full = np.asarray(_host(mean), dtype=np.float64) / c.G
            self._z_full = full - full[0]
        return self._z_full

    def geometry(self, state):
        """``(n_levels, h, v)`` for the present depth, or None when nothing fits."""
        if self.depth_m is None or not self.depth_m > 0.0:
            return None
        z_full = self._full_heights(state)
        z_half = 0.5 * (z_full[:-1] + z_full[1:])
        n_levels = 0
        for z in z_half:
            if z >= self.depth_m:
                break
            n_levels += 1
        if n_levels == 0:
            return None
        if self.box_cells:
            h, v = self.box_cells
        elif self._auto_cells is not None:
            h, v = self._auto_cells
        else:
            v = max(1, int(round(n_levels * AUTO_HEIGHT_FRACTION)))
            height = z_full[v] - z_full[0]
            h = max(1, int(round(AUTO_ASPECT * height / self.dx)))
            # Latched: the strips keep one shape for the run, so faces
            # refreshed at different depths never overlap at a corner.
            self._auto_cells = (int(h), int(v))
        v = min(v, n_levels)
        n_levels = (n_levels // v) * v
        return n_levels, int(h), int(v)

    # -- the coupler's call ---------------------------------------------

    def at_force(self, node, parent_source=None) -> None:
        """Latch the depth from the parent and attach to the child state."""
        if getattr(node.state, "_streamed_domain", None) is not None:
            raise RuntimeError(
                f"box_perturbation on d{self.grid_id:02d}: a streamed or split "
                "child steps in windows this option does not force.  Run the "
                "child resident, or set box_perturbation = 'off'.")
        if self.depth_cfg <= 0.0:
            self.depth_m = self._parent_pblh(node.parent, parent_source)
        node.state._box_perturbation = self

    def _parent_pblh(self, parent, source=None) -> float:
        j0, i0, nj, ni = self._footprint
        window = slice(j0, j0 + nj), slice(i0, i0 + ni)
        if source is None:
            pblh = (getattr(parent.state.physics, "fields", None) or {}).get("pblh")
            values = None if pblh is None else pblh[window]
        else:
            values = source.device("fields/pblh", window)
        if values is None:
            raise RuntimeError(
                "box_perturbation_depth = 0 reads the parent's PBLH and the "
                "parent physics driver does not carry one")
        return float(_host(values).mean(dtype=np.float64))

    # -- the dycore's calls ---------------------------------------------

    def before_step(self, state, cfg) -> None:
        """Refresh due faces; in ``direct`` mode add this step's increment."""
        t = float(state.elapsed_seconds)
        due = [face for face in self.faces if t >= self.next_time[face]]
        if due:
            self._refresh(state, t, due)
        if self.mode == "direct" and self.rate is not None:
            state.thp += self._carried(state) * state.thp.dtype.type(cfg.dt)

    def fold(self, state, cfg, base):
        """``source`` mode: the step's physics tendencies with the box rates beside them."""
        if self.mode != "source" or self.rate is None:
            return base
        import cupy as cp
        from woof.da.iau import IauStepTendencies, _couple

        slow, _ = _couple(cp, state, cfg, {"thp": self._carried(state)})
        return IauStepTendencies(base, slow, {})

    def _carried(self, state):
        if getattr(state, "use_theta_m", 0) and state.qv is not None:
            from woof.core.theta_m_physics import moist_theta_rate
            return moist_theta_rate(state, self.rate, None)
        return self.rate

    # -- refresh --------------------------------------------------------

    def _refresh(self, state, t: float, due) -> None:
        import cupy as cp

        geometry = self.geometry(state)
        if self.rate is None:
            if geometry is None:
                return
            self.rate = cp.zeros((self.nz, self.ny, self.nx), dtype=state.thp.dtype)
        if geometry is None:
            for face in due:
                self._clear(face)
                self.next_time[face] = -math.inf
            return
        n_levels, h, v = geometry
        layout = strip_layout(self.faces, self.nx, self.ny, self.layers,
                              self.offsets, h)
        z_full = self._full_heights(state)
        for face in due:
            self._clear(face)
            y0, y1, x0, x1, n_along = layout[face]
            u = _host(state.u[:n_levels, y0:y1, x0:x1 + 1]).astype(np.float64)
            vv = _host(state.v[:n_levels, y0:y1 + 1, x0:x1]).astype(np.float64)
            uc = 0.5 * (u[:, :, :-1] + u[:, :, 1:])
            vc = 0.5 * (vv[:, :-1, :] + vv[:, 1:, :])
            ub, vb = box_means(uc, face, h, v), box_means(vc, face, h, v)
            um = np.hypot(ub, vb)
            normal = {"west": uc.mean(), "east": -uc.mean(),
                      "south": vc.mean(), "north": -vc.mean()}[face]
            um_face = float(um.mean())
            count = self.count[face]
            self.count[face] = count + 1
            if um_face <= 0.0:
                # Calm: nothing to trip; look again after CALM_RETRY_SECONDS.
                self.next_time[face] = t + CALM_RETRY_SECONDS
                continue
            lref = math.hypot(h * self.dx, h * self.dy)
            interval = lref / um_face * interval_factor(
                self.seed, self.grid_id, face, count)
            self.next_time[face] = t + interval
            active = not self.inflow_only or normal > 0.0
            heights = z_full[v::v][: n_levels // v] - z_full[0:n_levels:v]
            amplitude = box_amplitude(
                um, 1.0, richardson=self.richardson, theta_ref=self.theta_ref,
                intensity=self.intensity)
            if self.intensity <= 0.0:
                amplitude = amplitude / heights[:, None, None]
            row = {"refreshes": count + 1, "interval_s": interval,
                   "um_face_ms": um_face, "inward_ms": float(normal),
                   "active": bool(active), "levels": n_levels,
                   "box_cells": (h, v), "dtheta_max_k": float(amplitude.max())}
            self.receipt_rows[face] = row
            if not active:
                continue
            cells = expand_boxes(amplitude / interval, face, h, v)
            cells = cells * draw_cells(self.seed, self.grid_id, face, count,
                                       cells.shape)
            cells -= cells.mean()
            self.held[face] = (slice(0, n_levels), slice(y0, y1), slice(x0, x1))
            self.rate[self.held[face]] = cp.asarray(
                cells.astype(np.dtype(self.rate.dtype)))

    def _clear(self, face) -> None:
        region = self.held.pop(face, None)
        if region is not None and self.rate is not None:
            self.rate[region] = 0

    def receipt(self) -> dict:
        return {"mode": self.mode, "grid_id": self.grid_id, "seed": self.seed,
                "depth_m": self.depth_m,
                "faces": {face: dict(row) for face, row in self.receipt_rows.items()}}


def _host(array) -> np.ndarray:
    if isinstance(array, np.ndarray):
        return array
    get = getattr(array, "get", None)
    if callable(get):
        return np.asarray(get())
    import cupy as cp
    return cp.asnumpy(array)


def build_box_perturbation(child_node):
    """The coupler's entry: None unless the child turns the option on."""
    run = child_node.cfg.run
    if getattr(run, "box_perturbation", "off") == "off":
        return None
    parent = child_node.parent
    refusal = parent_pbl_refusal(
        run.box_perturbation_depth,
        None if parent is None else parent.cfg.run.bl_pbl_physics)
    if refusal is not None:
        raise ValueError(refusal)
    return BoxPerturbation(child_node)


__all__ = [
    "AUTO_ASPECT", "AUTO_HEIGHT_FRACTION", "BoxPerturbation", "FACES",
    "FACE_CODES", "INTERVAL_SPREAD", "MODES", "box_amplitude", "box_means",
    "build_box_perturbation", "draw_cells", "expand_boxes", "interval_factor",
    "parent_pbl_refusal", "parse_faces", "per_face", "strip_layout", "validate",
]
