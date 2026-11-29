"""Opt-in per-site PV power on hex's columns, and the solar history fields.

NOT WRF.  WRF has no photovoltaic conversion; this is the WRF-like core's
``[output] solar_sites`` window (:mod:`woof.core.solar_sites_diag`) on the
engine's generic column seam, given as ``--physics`` overrides hex owns:

* ``solar_sites=FILE`` -- a PV-system CSV (:func:`woof.solarfarm.read_sites`:
  name, lat, lon, dc_kw and the optional system columns).  Each site goes
  to the column whose cell centre is nearest (:mod:`woof.windfarm.cells`,
  the rule the wind farms use; a site outside the mesh or in a limited-area
  mesh's boundary columns is refused by name).  Every committed step, the
  site's column of the driver's own float32 SWDOWN, SWDDNI, SWDDIF, T2,
  U10, V10, ALBEDO and SNOWNC (and SWDOWNC/SWDDNIC when the run carries
  them) is copied into a device buffer by
  :class:`woof.core.solar_sites_diag.SolarSitesDiagnostic`, unchanged: the
  seam's driver IS the WRF-like core's ``PhysicsDriver``, its fields ride a
  ``(1, ncol)`` grid, so a site's ``(j, i)`` is ``(0, column)``.  At each
  history frame the window comes to the host, :func:`woof.solarfarm.
  simulate` converts it, and :func:`woof.core.solar_sites_diag.
  write_solar_sidecar` writes ``solar_d01_<valid time>.nc`` -- the same
  schema the WRF route writes (``grid_j`` is 0 and ``grid_i`` the
  physics column).
* ``solar_history=1`` -- the history frame also publishes the surface
  direct beam ``swddir``, the radiation cosine ``coszr`` and, when the
  shortwave computes it, the clear-sky ``swdownc``
  (:data:`SOLAR_HISTORY_SOURCES`).  Off by default: it adds output bytes.

Both need the engine's generic seam (``seam == "engine"``), whose phase one
is the ``PhysicsDriver.compute`` the WRF-like core steps; the frozen batch
and the column-suite seam carry no such driver and are refused by name.
``swint_opt=1`` (WRF's every-step shortwave, :mod:`woof.core.swint`) is an
engine setting and moves a selection onto that seam by itself.

WHEN A STEP IS SAMPLED.  In phase two of every step (a ``phase2_observers``
hook, after phase one ran radiation, swint, the surface layer and the land
surface), as the WRF-like core samples at its dycore epilogue.  A step the
backend aborts is dropped (:meth:`HexSolarSites.discard`).  The window
closes at every history capture; a resumed run starts a fresh one, as on
the WRF-like core.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

#: The ``--physics`` keys hex owns for solar output: recorded in the
#: resolution's overrides and never handed to the engine (RunConfig has no
#: such field; the WRF route names the sites in ``[output]``).
SOLAR_KEYS = ("solar_sites", "solar_history")

#: History name -> the seam export leaves it is read from, in order of
#: preference (``solar_history=1``).  ``fields/`` is the driver's surface
#: inventory, ``diag/`` its held radiation diagnostics.  ``swdownc`` is the
#: clear-sky bottom downward shortwave RRTMG and RTE+RRTMGP fill
#: (``swdnbc``, WRF's SWDNBC, the word WRF's SWDOWNC holds); a shortwave
#: that computes none leaves it absent, never zero-filled.  The clear-sky
#: direct beam (SWDDNIC) is computed by no shortwave on this engine.
SOLAR_HISTORY_SOURCES = {
    "swddir": ("fields/swddir",),
    "coszr": ("diag/radiation_coszen",),
    "swdownc": ("fields/swdnbc",),
}


def solar_value(key: str, value: Any) -> tuple[Any, tuple[str, str] | None]:
    """``(recorded value, None)`` or ``(value, (reason, remedy))`` for one
    solar key of a ``--physics`` mapping."""
    text = str(value).strip()
    if key == "solar_history":
        if text in ("0", "1"):
            return int(text), None
        return value, ("solar_history is 0 (off) or 1 (publish swddir, coszr "
                       "and the clear-sky GHI)", "solar_history=1")
    if not text:
        return value, ("solar_sites names a PV-system CSV",
                       "solar_sites=/abs/sites.csv")
    if text.casefold() == "off":
        return "off", None
    if not Path(text).expanduser().is_file():
        return value, (f"solar_sites names {text!r}, which is not a file",
                       "solar_sites=/abs/sites.csv (name, lat, lon, dc_kw, ...: "
                       "woof.solarfarm.read_sites)")
    return text, None


def requested(overrides) -> dict[str, Any]:
    """The solar keys a resolution recorded that ask for something."""
    values = dict(overrides or {})
    out = {}
    if str(values.get("solar_sites", "off")).strip().casefold() != "off":
        out["solar_sites"] = values["solar_sites"]
    if int(values.get("solar_history", 0) or 0):
        out["solar_history"] = 1
    return out


def refuse_unwired(host, mode: str) -> None:
    """Refuse a launch mode that never reaches :func:`attach` when the run
    asks for solar sites or solar history, rather than run without them
    under their name."""
    asked = sorted((host or {}).get("solar") or {})
    if asked:
        raise NotImplementedError(
            f"--physics {', '.join(asked)} with {mode}: that path does not "
            "attach the solar-site window or the solar history yet; run the "
            "forecast on one card without local time stepping")


def mpas_route_refusal(keys) -> str | None:
    """The refusal of a solar key on the MPAS suite route, or None."""
    from woof.explain import layered

    named = sorted({str(key).strip() for key in keys} & set(SOLAR_KEYS))
    if not named:
        return None
    return layered(
        f"{', '.join(named)} on the MPAS suite route (--physics-backend "
        "mpasphys): the solar sites and solar history read the WRF-like "
        "core's PhysicsDriver fields, which this route does not run.\n"
        "  remedy: run WOOF's physics (drop --physics-backend mpasphys) with "
        "--physics swint_opt=1 and RTE+RRTMGP or RRTMG shortwave",
        "MPAS-A v8.4.2's Registry has no PV or per-site output.")


# ---------------------------------------------------------------------------
# the window


class HexSolarSites:
    """The WRF-like core's solar-site window, on hex's physics columns.

    Construct through :func:`attach`.  ``request`` is a
    :class:`woof.io.history_selection.SolarSitesRequest`; ``placement`` the
    :class:`woof.windfarm.cells.CellPlacement` of the seam's columns.
    """

    def __init__(self, request, placement, *, xp=None, device_id=None,
                 grid_id: int = 1):
        from woof.core.solar_sites_diag import MAX_SITES, SolarSitesDiagnostic, SolarSitesError
        from woof.windfarm.cells import nearest_cells, place_on_cells

        systems = tuple(request.systems)
        if len(systems) > MAX_SITES:
            raise SolarSitesError(
                f"--physics solar_sites lists {len(systems)} sites; the limit "
                f"is {MAX_SITES}")
        lat = [s.lat for s in systems]
        lon = [s.lon for s in systems]
        columns = place_on_cells(placement, lat, lon, [s.id for s in systems],
                                 what="solar sites")
        _, distance = nearest_cells(placement, lat, lon)
        self.rows = tuple(
            (s.id, float(s.lat), float(s.lon), 0, int(c),
             float(placement.latitude_deg[c]), float(placement.longitude_deg[c]),
             float(d))
            for s, c, d in zip(systems, columns, distance))
        self.n_columns = placement.n_columns
        self.grid_id = int(grid_id)
        self.diagnostic = SolarSitesDiagnostic(
            request, self.rows, xp=np if xp is None else xp,
            device_id=device_id, grid_id=self.grid_id)
        self._pending = False
        self.files: dict[str, str] = {}

    # -- the per-step fold --------------------------------------------------

    def observe(self, seam) -> None:
        """Record one step's columns (a ``phase2_observers`` hook)."""
        ncol = int(seam._ncol)
        if ncol != self.n_columns:
            raise RuntimeError(
                f"the seam carries {ncol} columns and the solar sites were "
                f"placed on {self.n_columns}")
        if self._pending:
            # A step observed and neither committed nor aborted: the seam
            # was stepped again (a rollback that rebuilt it), so the stale
            # sample goes.
            self.discard()
        self.diagnostic.on_step(SimpleNamespace(physics=seam._driver), seam._dt)
        self._pending = True

    def commit(self) -> None:
        """The observed step stands (the backend committed it)."""
        self._pending = False

    def discard(self) -> None:
        """Drop the observed step (the backend rolled it back)."""
        if not self._pending:
            return
        diag = self.diagnostic
        _, dt = diag.series.steps.pop()
        diag.window_s -= dt
        diag.window_steps -= 1
        self._pending = False

    # -- the frame --------------------------------------------------------------

    def close(self, *, valid_time: str, output_dir) -> Path | None:
        """Convert and write the window that ends at ``valid_time``
        (``YYYY-MM-DD_HH:MM:SS``), and restart it; ``None`` when no step is
        in it (the start frame, the first frame after a resume)."""
        from datetime import datetime

        when = datetime.strptime(str(valid_time), "%Y-%m-%d_%H:%M:%S")
        path = self.diagnostic.close_interval(
            None, valid_time=when, output_dir=output_dir, grid_id=self.grid_id)
        if path is not None:
            self.files[str(valid_time)] = str(path)
        return path


def hook(seam, sites) -> None:
    """Hand ``seam`` the window's observer (once per seam: the backend builds
    a fresh seam on a resume and on a rollback)."""
    observers = tuple(getattr(seam, "phase2_observers", ()))
    if sites.observe not in observers:
        seam.phase2_observers = observers + (sites.observe,)


def placement_of(mesh, *, is_regional: bool, donor_cell=None):
    """The :class:`woof.windfarm.cells.CellPlacement` of the physics columns:
    the mesh's cells, plus a limited-area mesh's padded garbage column (never
    interior)."""
    from woof.hex.drivers.run_cuda_v841_full_physics_x4 import _mesh_value
    from woof.hex.wind_farm import interior_columns
    from woof.windfarm.cells import CellPlacement

    lat = np.degrees(np.asarray(_mesh_value(mesh, "latCell"), dtype=np.float64).reshape(-1))
    lon = np.degrees(np.asarray(_mesh_value(mesh, "lonCell"), dtype=np.float64).reshape(-1))
    area = np.asarray(_mesh_value(mesh, "areaCell"), dtype=np.float64).reshape(-1)
    if is_regional:
        from woof.hex.cuda_regional_forecast_v841 import pad_regional_physics_column
        lat, lon, area = (pad_regional_physics_column(a, donor_cell=donor_cell)
                          for a in (lat, lon, area))
    return CellPlacement(latitude_deg=lat, longitude_deg=lon, area_m2=area,
                         interior=interior_columns(mesh, is_regional=is_regional))


def attach(backend, host, *, sites_file, history: bool) -> HexSolarSites | None:
    """Attach what ``--physics solar_sites`` / ``solar_history`` ask for to a
    generic-seam backend.  Returns the window, or ``None`` (history only)."""
    from woof.io.history_selection import parse_solar_sites

    seam = getattr(backend, "_seam", None)
    if seam is None or getattr(seam, "_driver", None) is None:
        raise ValueError(
            "--physics solar_sites/solar_history need the engine's generic "
            "column seam (its PhysicsDriver fields); this backend has none")
    backend.solar_history = bool(history)
    if sites_file in (None, "", "off"):
        return None
    request = parse_solar_sites({"solar_sites": str(sites_file)},
                                source="--physics solar_sites")
    mesh = host["prepared"].mesh
    placement = placement_of(
        mesh, is_regional=host.get("regional") is not None,
        donor_cell=getattr(mesh, "attrs", {}).get("regional_garbage_donor_cell"))
    import cupy as cp

    sites = HexSolarSites(request, placement, xp=cp,
                          device_id=int(cp.cuda.Device().id))
    backend.solar_sites = sites
    hook(seam, sites)
    return sites


__all__ = ["HexSolarSites", "SOLAR_HISTORY_SOURCES", "SOLAR_KEYS", "attach",
           "hook", "mpas_route_refusal", "placement_of", "refuse_unwired",
           "requested", "solar_value"]
