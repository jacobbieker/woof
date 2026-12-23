"""``--physics solar_sites`` / ``solar_history`` on the MPAS-A v8.4.2 suite route.

NOT MPAS and NOT WRF: neither has photovoltaic output.  These are the keys the WOOF column route takes
(woof.hex.solar_sites), read from this route's own surface words:

* ``solar_sites=FILE`` -- a PV-system CSV (:func:`woof.solarfarm.read_sites`).  Every completed step, each site's
  nearest cell is sampled, and every history frame writes ``solar_d01_<valid time>.nc``: the WRF-like core's window
  (:class:`woof.core.solar_sites_diag.SolarSitesDiagnostic`), placement and sidecar, unchanged.  What differs is
  where the samples come from (:data:`SOURCES`): the pools' ``swdnb``, ``swddni``, ``swddif``, ``t2m``, ``u10``,
  ``v10``, ``sfc_albedo``, ``snownc`` and the clear-sky ``swdnbc``, as the step left them.
* ``solar_history=1`` -- the default ``output`` stream also carries :data:`HISTORY` (all of them MPAS Registry
  fields the shortwave already computes).  A run that names its own streams file lists the fields there itself.

The shortwave words are the last radiation call's, held between calls; WRF's ``swint_opt`` 1 and 2
(woof.hex.mpasphys.swint_v842, FARMS) rewrite them every step.  A scheme without snow (Kessler) carries no
``snownc``: its snowfall is zero.

The window is a pure reader: no field the step reads changes, so the keys stay out of the checkpoint's physics
identity.  The checkpoint carries the open window and the panels' snow, so a resumed run writes the straight run's
files; a resume with other sites, or from a checkpoint written without them, starts a fresh window.
Refused by name: a same-host rank or LTS class, a moving region (its cells move under the
sites), a shortwave without a direct/diffuse split, and the RRFS table's own driver.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from types import SimpleNamespace
from typing import Any, Mapping

import numpy as np

from ..solar_sites import SOLAR_KEYS as KEYS

HISTORY_PACKAGE = "solar_history"
#: The fields ``solar_history=1`` adds to the output stream: GHI, direct horizontal, DNI, diffuse, the radiation
#: cosine and the clear-sky GHI.
HISTORY = ("swdnb", "swddir", "swddni", "swddif", "coszr", "swdnbc")
#: PhysicsDriver ``fields`` name (what woof.core.solar_sites_diag.surface_sources reads) -> diag_physics field.
SOURCES = {"swdown": "swdnb", "t2": "t2m", "u10": "u10", "v10": "v10", "albedo": "sfc_albedo", "swdownc": "swdnbc"}
#: The streams whose frames close a window, in order of preference: MPAS's history, else its diagnostics.
FRAME_STREAMS = ("output", "diagnostics")


@dataclass(frozen=True)
class SolarConfig:
    """The resolved keys: the site table (None: no window) and whether the history carries the solar fields."""

    sites: str | None = None
    history: bool = False

    def receipt(self) -> dict[str, Any]:
        return {"solar_sites": self.sites or "off", "solar_history": int(self.history)}


def is_key(key: str) -> bool:
    return key.strip().casefold() in KEYS


def resolve(given: Mapping[str, str]) -> SolarConfig | None:
    """The ``--physics`` solar keys (KEY -> the text after ``=``), judged as the WOOF column route judges them;
    None when nothing is asked for."""
    from ..solar_sites import requested, solar_value
    values = {}
    for key, text in given.items():
        key = key.strip().casefold()
        value, problem = solar_value(key, str(text).strip().strip("\"'"))
        if problem is not None:
            reason, remedy = problem
            raise ValueError(f"--physics {key}={text}: {reason} (e.g. {remedy})")
        values[key] = value
    asked = requested(values)
    if not asked:
        return None
    return SolarConfig(sites=asked.get("solar_sites"), history=bool(asked.get("solar_history")))


def configure(config, given: Mapping[str, str]):
    """``config`` (a DriverConfig) with what the keys ask for; refused where the shortwave has no such words."""
    solar = resolve(given)
    if solar is None:
        return config
    named = ", ".join(sorted(k for k, v in solar.receipt().items() if v not in ("off", 0)))
    from ..mpasphys.adaptive_v842 import TABLE_KEY
    table = getattr(config, "table_key", TABLE_KEY)
    if table != TABLE_KEY:
        raise ValueError(f"--physics {named} on the {table} physics table: the solar output reads MPAS-A v8.4.2's own "
                         "surface words; run an MPAS v8.4.2 suite or WOOF's column physics")
    if config.selectors.get("radiation_sw") != "rrtmg_sw":
        raise ValueError(f"--physics {named} needs the RRTMG shortwave (config_radt_sw_scheme='rrtmg_sw'), the one that "
                         "computes the direct and diffuse surface beams; this run has "
                         f"radiation_sw={config.selectors.get('radiation_sw')!r}")
    return replace(config, solar_output=solar)


def packages(config: Any) -> set[str]:
    solar = getattr(config, "solar_output", None)
    return {HISTORY_PACKAGE} if solar is not None and solar.history else set()


def extend_registry(root, active: set[str]) -> None:
    """List :data:`HISTORY` in the default ``output`` stream of a parsed Registry when solar_history is on."""
    import xml.etree.ElementTree as ET
    if HISTORY_PACKAGE not in active:
        return
    stream = root.find("./streams/stream[@name='output']")
    for name in HISTORY:
        if stream is not None and stream.find(f"./var[@name='{name}']") is None:
            ET.SubElement(stream, "var", {"name": name, "packages": HISTORY_PACKAGE})


def config_sites(config: Any) -> bool:
    """Whether the run keeps the site window."""
    solar = getattr(config, "solar_output", None)
    return solar is not None and solar.sites is not None


def runtime_refusal(config: Any, *, diagnostics: Any, moving: Any, execution: Any) -> str | None:
    """Why this run cannot keep the site window, as a sentence; None when it can (or asks for none)."""
    if not config_sites(config):
        return None
    from ..mpasphys.features_v842 import splits_mesh
    lead = "--physics solar_sites on the MPAS suite route"
    if splits_mesh(execution):
        return f"{lead} with a same-host rank or LTS class: the window samples one card's whole mesh"
    if moving is not None and not getattr(moving, "fixed_mesh", False):
        return f"{lead} with a moving region: the sites are placed on the cells once, at the start"
    if diagnostics is None:
        return f"{lead} without the route's output diagnostics: nothing would sample the steps"
    return None


class SolarSitesModule:
    """Samples the site cells after every step and writes the sidecar at each history frame.

    ``owner`` is the route's ResidentOutputDiagnostics (its pools, dycore and stream writer).  Its ``accumulates``
    flag keeps the per-step update from being skipped on steps no stream is due.
    """

    accumulates = True

    def __init__(self, owner, config: SolarConfig):
        self.owner, self.config = owner, config
        self._due = False
        self._when = None

    def setup(self):
        from woof.io.history_selection import parse_solar_sites
        from woof.windfarm.cells import CellPlacement

        from ..solar_sites import HexSolarSites
        owner = self.owner
        streams = owner.writer.streams
        self.stream = next((name for name in FRAME_STREAMS if name in streams
                            and "output" in streams[name].options["type"].split(";")), None)
        if self.stream is None:
            raise ValueError("--physics solar_sites writes its sidecar at the history frames; this run's streams name "
                             f"neither of {', '.join(FRAME_STREAMS)} as an output stream")
        cp = owner.cp
        layout = owner.session.layout
        self.nc = nc = int(layout.dimensions["nCellsSolve"])

        def host(name):
            value = owner.authority("mesh", name)
            return np.asarray(value if cp is np else cp.asnumpy(value)).reshape(-1)[:nc]

        interior = np.ones(nc, dtype=np.bool_)
        if layout.configs.get("config_apply_lbcs", False):
            interior = host("bdyMaskCell") == 0
        placement = CellPlacement(latitude_deg=np.degrees(host("latCell").astype(np.float64)),
                                  longitude_deg=np.degrees(host("lonCell").astype(np.float64)),
                                  area_m2=host("areaCell").astype(np.float64), interior=interior)
        self.sites = HexSolarSites(parse_solar_sites({"solar_sites": self.config.sites},
                                                     source="--physics solar_sites"),
                                   placement, xp=cp, device_id=None if cp is np else int(cp.cuda.Device().id))
        owner.session.solar_sites = self        # the checkpoint's reader (moving_v842)
        self.carried = None
        if str(getattr(owner.session.config, "service_backends", {}).get("farms_sw", "off")) != "off":
            self.sites.diagnostic.irradiance_source = "FARMS every step"    # it rewrites swdnb here
        self._snowless = None
        self._has_snow = any(row["pool"] == "diag_physics" and row["pool_name"] == "snownc" for row in layout.fields)

    # -- the per-step sample -----------------------------------------------------------------------------------
    def begin(self, step, when):
        """The step the next :meth:`update` samples and its valid time."""
        self._due = int(step) > 0
        self._when = when

    def _row(self, name):
        """One diag_physics field as the (1, nCells) row the window's (0, column) sites index."""
        return self.owner.authority("diag_physics", name)[:self.nc].reshape(1, self.nc)

    def _physics(self):
        """The names woof.core.solar_sites_diag reads off a PhysicsDriver, on this step's pool words."""
        if self._has_snow:
            snow = self._row("snownc")
        else:
            if self._snowless is None:
                self._snowless = self.owner.cp.zeros((1, self.nc), dtype=np.float32)
            snow = self._snowless
        fields = {name: self._row(source) for name, source in SOURCES.items()}
        dni, dif = self._row("swddni"), self._row("swddif")
        services = getattr(self.owner.session.config, "service_backends", {})
        on = lambda name: str(services.get(name, "off")) != "off"
        # The WRF-like core's marks of its swint_opt: the fit's own beams under 1, the FARMS fields under 2.
        swint = True if on("swint_sw") else None
        if swint:
            fields.update(swddni=dni, swddif=dif)
        if on("farms_sw"):
            fields.update(swdown2=fields["swdown"], swddni2=dni, swddif2=dif)
        return SimpleNamespace(radiation_active=True, swint=swint, fields=fields, surface_dni=dni, surface_dif=dif,
                               microphysics=SimpleNamespace(snownc=snow))

    def update(self):
        if not self._due:
            return
        self._due = False
        self.sites.observe(SimpleNamespace(_ncol=self.nc, _driver=self._physics(),
                                           _dt=float(self.owner.dycore.config.config_dt)))
        self.sites.commit()

    # -- the checkpoint ----------------------------------------------------------------------------------------
    def restart_state(self) -> dict[str, Any]:
        return {"sites": [row[:5] for row in self.sites.rows], **self.sites.diagnostic.restart_state()}

    def restore(self, carried: Mapping[str, Any] | None) -> None:
        """Continue the checkpoint's window when it holds these sites (:attr:`carried` says so in the receipt)."""
        self.carried = carried is not None and carried["sites"] == [row[:5] for row in self.sites.rows]
        if self.carried:
            self.sites.diagnostic.restore(carried)

    # -- the frame ---------------------------------------------------------------------------------------------
    def compute(self):
        """Close and write the window when the frame being written is a history frame."""
        if self.owner.writer.alarms.due(self.stream, self._when):
            self.sites.close(valid_time=self._when.strftime("%Y-%m-%d_%H:%M:%S"), output_dir=self.owner.writer.output)

    def receipt(self) -> dict[str, Any]:
        return {"sites": len(self.sites.rows), "stream": self.stream, "files": dict(self.sites.files),
                **({} if self.carried is None else {"window_from_checkpoint": self.carried})}
