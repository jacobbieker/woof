"""State transfer between two mesh epochs of a ``[hex_amr]`` run (hex AMR C4).

The remap itself is the moving run's (:func:`woof.hex.moving_state.remap_atmosphere`: conservative overlap in
physical height, thermodynamic balance projection, W recovery).  An epoch change adds two things to it, both given
by an :class:`EpochCarry`:

* **exact carry**: a cell the patch did not touch keeps its polygon and its vertical coordinate, so its columns are
  the old epoch's words, and so are both faces' mass fluxes and the saved diagnostics.  Without it the whole-domain
  remap sends every far-field face through the cell-vector reconstruction, which smooths the globe at each adapt.
* **the zone's velocity**: the free faces (no carried cell on either side) are corrected so that the zone's mass-flux
  divergence is the overlap of the old one (``velocity="cell"``: the least-change potential of
  :func:`woof.hex.moving_zone_state._project_zone_divergence`), or so that its divergence and its vorticity both are
  (``velocity="psichi"``: :func:`woof.hex.mpas_ocean.moving.psichi_velocity` on the mass flux).

Nothing here is imported unless a caller passes an :class:`EpochCarry`; the moving run's remap is unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Any, Mapping
import zipfile

import numpy as np

VELOCITIES = ("cell", "psichi")
#: the carry's arrays inside an operator archive
PREFIX = "epoch_carry_"
#: saved diagnostics whose carried columns are the old epoch's words
SAVED_CELLS = ("theta_m", "exner", "density_perturbation", "rho_theta_perturbation", "pressure_perturbation",
               "vertical_velocity")


@dataclass
class EpochCarry:
    """What an epoch change leaves alone, from :class:`woof.hex.moving_zone.ZoneMap`, and how the rest gets its wind."""

    cell_target: np.ndarray
    cell_source: np.ndarray
    edge_target: np.ndarray
    edge_source: np.ndarray
    edge_sign: np.ndarray
    velocity: str = "cell"

    def __post_init__(self) -> None:
        if self.velocity not in VELOCITIES:
            raise ValueError(f"velocity must be one of {list(VELOCITIES)}, got {self.velocity!r}")

    @classmethod
    def of(cls, zone: Any, velocity: str = "cell") -> "EpochCarry":
        """``zone`` must be built with both epochs' inits, so a column whose terrain smoothing changed is remapped."""

        return cls(zone.carried_target, zone.carried_source, zone.edge_target, zone.edge_source,
                   np.asarray(zone.edge_sign, dtype=np.float32), velocity)

    # ------------------------------------------------------------------ the operator file
    FIELDS = ("cell_target", "cell_source", "edge_target", "edge_source", "edge_sign")

    def append(self, operator: Any) -> None:
        """Add this carry to an operator archive (:meth:`woof.hex.moving_remap.ConservativeMap.save`)."""

        with zipfile.ZipFile(operator, "a", zipfile.ZIP_DEFLATED) as archive:
            for name in self.FIELDS:
                with archive.open(f"{PREFIX}{name}.npy", "w") as stream:
                    np.lib.format.write_array(stream, np.asarray(getattr(self, name)), allow_pickle=False)
            with archive.open(f"{PREFIX}velocity.npy", "w") as stream:
                np.lib.format.write_array(stream, np.asarray(self.velocity), allow_pickle=False)

    @classmethod
    def load(cls, operator: Any) -> "EpochCarry | None":
        """The carry an operator archive holds; None for a moving run's operator."""

        with np.load(operator, allow_pickle=False) as archive:
            if f"{PREFIX}velocity" not in archive.files:
                return None
            return cls(*(archive[f"{PREFIX}{name}"] for name in cls.FIELDS), str(archive[f"{PREFIX}velocity"]))

    # ------------------------------------------------------------------ cells and faces
    def held(self, n_cells: int) -> tuple[np.ndarray, np.ndarray]:
        """The carried cells as a mask over the new epoch's cells, and their old cells in the mask's order."""

        mask, donor = np.zeros(n_cells, dtype=bool), np.zeros(n_cells, dtype=np.int64)
        mask[self.cell_target], donor[self.cell_target] = True, self.cell_source
        return mask, donor[mask]

    def cells(self, target: np.ndarray, source: np.ndarray) -> np.ndarray:
        """Overwrite the carried columns of ``target`` (cells last) with ``source``'s words; a copy if read-only."""

        out = target if target.flags.writeable else target.copy()
        out[..., self.cell_target] = source[..., self.cell_source]
        return out

    def check_columns(self, source_zgrid, target_zgrid, tolerance_m: float = 1.0e-3) -> float:
        """The largest height change of a carried column; more than ``tolerance_m`` is refused."""

        if not len(self.cell_target):
            return 0.0
        shift = float(np.abs(np.asarray(source_zgrid, dtype=np.float64)[:, self.cell_source]
                             - np.asarray(target_zgrid, dtype=np.float64)[:, self.cell_target]).max())
        if shift > tolerance_m:
            raise ValueError(f"a carried column's vertical coordinate moved by {shift:.3g} m between the epochs; its "
                             "words are not the same air.  Build the zone map with both epochs' inits")
        return shift

    def faces(self, rho_u: np.ndarray, old_rho_u: np.ndarray, cell_weights: Any, source: Mapping[str, Any],
              target: Mapping[str, Any]) -> tuple[np.ndarray, dict[str, Any]]:
        """The new epoch's mass flux: carried faces exact, free faces corrected (see the module text).

        ``cell_weights``: the horizontal overlap (target x source cells); ``source`` and ``target`` mesh arrays
        (0-based ids).
        """

        from .moving_state import mass_flux_divergence

        rho_u = np.array(rho_u, dtype=np.float32)
        rho_u[:, self.edge_target] = old_rho_u[:, self.edge_source] * self.edge_sign
        carried = np.zeros(rho_u.shape[1], dtype=bool)
        carried[self.edge_target] = True
        zone = np.ones(len(target["areaCell"]), dtype=bool)
        zone[self.cell_target] = False
        receipt: dict[str, Any] = dict(velocity=self.velocity, carried_faces=int(carried.sum()),
                                       free_faces=int((~carried).sum()), carried_cells=int((~zone).sum()),
                                       zone_cells=int(zone.sum()))
        if carried.all():
            return rho_u, receipt
        zone_cells = np.flatnonzero(zone)
        area = np.asarray(target["areaCell"], dtype=np.float64)
        row = np.asarray(cell_weights.sum(axis=1)).ravel()
        expected = (cell_weights @ mass_flux_divergence(old_rho_u, source).T).T / row
        before = mass_flux_divergence(rho_u, target)

        def rms(value):
            return float(np.sqrt((value[:, zone] ** 2 * area[zone]).sum() / (area[zone].sum() * len(value))))

        receipt["divergence_difference_rms_before"] = rms(before - expected)
        if self.velocity == "cell":
            from .moving_zone_state import _project_zone_divergence

            correction, projection = _project_zone_divergence(rho_u, before, expected[:, zone_cells], zone_cells,
                                                              ~carried, target, area)
            edges = projection.pop("edges")
            rho_u[:, edges] = (rho_u[:, edges].astype(np.float64) + correction).astype(np.float32)
            receipt["projection"] = projection
        else:
            from .mpas_ocean.moving import psichi_velocity

            nl = rho_u.shape[0]
            corrected, detail = psichi_velocity(
                source, old_rho_u.T, np.full(len(source["areaCell"]), nl), target, rho_u.T,
                np.full(len(area), nl), cell_weights, fixed=carried, one_based=False)
            free = ~carried
            rho_u[:, free] = corrected.T[:, free].astype(np.float32)
            receipt["psichi"] = detail
        receipt["divergence_difference_rms"] = rms(mass_flux_divergence(rho_u, target) - expected)
        return rho_u, receipt

    # ------------------------------------------------------------------ the saved diagnostics
    def saved(self, saved: Any, old: Mapping[str, np.ndarray], cells_on_edge: np.ndarray) -> Any:
        """The time-level-one diagnostics with the carried columns' and inner faces' old words."""

        from .driver import DrySavedDiagnostics

        fields = {name: self.cells(np.asarray(getattr(saved, name)), old[name]) for name in SAVED_CELLS}
        carried = np.zeros(fields["exner"].shape[-1], dtype=bool)
        carried[self.cell_target] = True
        ends = np.asarray(cells_on_edge, dtype=np.int64)[self.edge_target]
        inner = carried[ends[:, 0]] & carried[ends[:, 1]]
        normal = np.array(saved.normal_velocity)
        normal[:, self.edge_target[inner]] = old["normal_velocity"][:, self.edge_source[inner]] * self.edge_sign[inner]
        return DrySavedDiagnostics(normal_velocity=normal, **fields)


#: the words one epoch hands the next: the prognostic state and the time-level-one diagnostics
STATE_WORDS = ("rho", "rho_theta", "rho_u", "rho_w", "scalars", "theta_m", "exner", "density_perturbation",
               "rho_theta_perturbation", "pressure_perturbation", "normal_velocity", "vertical_velocity")


def state_hash(words: Mapping[str, Any]) -> str:
    """``sha256:`` over :data:`STATE_WORDS`: each array's name, type, shape and bytes in C order."""

    digest = hashlib.sha256()
    for name in STATE_WORDS:
        value = np.ascontiguousarray(words[name])
        digest.update(f"{name}:{value.dtype.str}:{value.shape};".encode())
        digest.update(memoryview(value).cast("B"))
    return f"sha256:{digest.hexdigest()}"


def budgets(old: Mapping[str, np.ndarray], state: Any, names, source_area, target_area, dzw) -> dict[str, dict]:
    """Global dry mass, theta mass and tracer mass before and after, in FP64 on each epoch's own areas."""

    dzw = np.asarray(dzw, dtype=np.float64)

    def total(rho, factor, area):
        value = np.asarray(rho, dtype=np.float64)
        value = value if factor is None else value * factor
        return float(dzw @ (value @ np.asarray(area, dtype=np.float64)))

    rows = {"dry_mass": (total(old["rho"], None, source_area), total(state.rho, None, target_area)),
            "theta_mass": (total(old["rho_theta"], None, source_area), total(state.rho_theta, None, target_area))}
    for i, name in enumerate(names):
        rows[name] = (total(old["rho"], old["scalars"][i], source_area), total(state.rho, state.scalars[i], target_area))
    return {name: dict(before=a, after=b, relative=(b - a) / a if a else b) for name, (a, b) in rows.items()}
