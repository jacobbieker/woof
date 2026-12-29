"""CMAQ's gas chemistry and in-line photolysis on the hex mesh: a chemistry config's ``cmaq`` block.

``--chemistry-config FILE`` whose ``gpuwm-hex.chemistry/v1`` document carries a ``cmaq`` block runs the CRACMM2
mechanism of EPA's MPAS-CMAQ on every hex column (woof.cmaq.gas, woof.cmaq.photolysis; both graded word for word
against the Fortran).  Every mechanism species is an appended hex scalar named in lower case: gases in ppmv,
particle species in ug per kg of dry air, moved by the hex monotonic transport.  After a step's microphysics (or
every ``chemistry_interval`` seconds) the photolysis rates are found for the middle of the step and the solver
advances each point, in the source's order (PHOT, then CHEM).

Not here yet: emission, deposition, aerosol dynamics (the surface rates on particles are zero and aerosol does not
dim the light), cloud chemistry, convective cloud and boundary-layer mixing of the rows, lateral boundaries, and MPAS-CMAQ's ozone from the driving
model above 300 hPa (a uniform ``initial`` leaves the stratosphere's ozone wrong; it is the O3 row that dims the light).
As in the source, a layer's rates take the light at its upper face.

Keys: ``mechanism`` ("cracmm2"), ``total_ozone`` (Dobson units, or the path of CMAQ's OMI table),
``chemistry_interval`` (s, 0 = every step), ``initial`` (species -> ppmv, or the unit particles are carried in; the rest start at
1e-30), ``land_use`` ("modis" or "usgs", the land surface's categories), ``columns`` (species with a burden in the
history).  Four keys choose the source's behaviour over the corrected one; ``physics-mode exact`` turns all four:

* ``keep_clock``: after a failed solver step go on from where it stopped (false: the source starts the whole step
  again from what it had reached);
* ``corrected_light``: cloud tables read at the particle's size, 10 mbar model top, start time with its minutes
  (woof/cmaq/kernels/phot.cu; false: as the source does);
* ``lowest_layer_light``: the lowest model layer's gas, cloud and aerosol dim the light at the ground (false: the
  source's two-stream solution stops at that layer's upper face, so fog in it does nothing);
* ``particles_per_mass``: false carries the particle species in ug m-3, as the source hands them to MPAS.
"""
from __future__ import annotations

from datetime import datetime, timedelta
import hashlib
import json
import math
from pathlib import Path
import re
from types import SimpleNamespace

import numpy as np

MODE = "cmaq"
SCHEMA = "gpuwm-hex.chemistry/v1"
FIXES = ("keep_clock", "corrected_light", "lowest_layer_light", "particles_per_mass")
KEYS = frozenset(("mechanism", "total_ozone", "chemistry_interval", "initial", "land_use", "columns", *FIXES))
COLUMNS = ("O3", "NO2", "CO", "SO2", "HCHO")
FLOOR = 1.0e-30  # CMIN, hrinit.F
MWAIR = 28.9628  # g mol-1, CONST.EXT
#: MPAS pools of the fields the suite's chemistry names do not hold (woof.hex.mpasphys.chemistry_v842).
SUITE_FIELDS = (("cldfra", "diag_physics", "cldfrac"), ("xice", "sfc_input", "xice"), ("snowc", "sfc_input", "snowc"),
                ("landusef", "sfc_input", "landusef"))
_UNITS = {}
_PER_MASS = {}  # config path -> what the run's physics mode chose, for the history's units


def _number(value, what):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError(f"cmaq {what} must be a finite nonnegative number, got {value!r}")
    return float(value)


def load(path, raw):
    """(mechanism, rows, settings) of a config at ``path``, refusing what this route cannot run."""
    from woof.cmaq import gas
    block = raw["cmaq"]
    if not isinstance(block, dict):
        raise ValueError("cmaq must be an object")
    unknown = sorted(set(block) - KEYS)
    if unknown:
        raise ValueError(f"cmaq keys {unknown} are not carried; carried: {sorted(KEYS)}")
    if raw.get("inputs"):
        raise ValueError("cmaq starts from its initial key; an inputs block is not remapped onto CMAQ rows yet")
    if "total_ozone" not in block:
        raise ValueError("cmaq needs total_ozone: Dobson units, or the path of CMAQ's OMI table")
    mech = gas.mechanism(block.get("mechanism", "cracmm2"))
    per_mass = block.get("particles_per_mass", _PER_MASS.get(str(path), True))
    rows = [SimpleNamespace(name=n.lower(), species=n, phase="aerosol" if p else "gas", molar_mass=float(m),
                            units="ppmv" if not p else "ug kg-1" if per_mass else "ug m-3")
            for n, p, m in zip(mech.species, mech.particle, mech.molar_mass)]
    if any(not re.fullmatch(r"[a-z][a-z0-9_]*", r.name) for r in rows) or len({r.name for r in rows}) != len(rows):
        raise ValueError(f"{mech.name}: species names do not make hex scalar names")
    ozone = block["total_ozone"]
    settings = {"digest": None}
    if isinstance(ozone, str):
        ozone = (Path(path).parent / ozone).resolve()
        settings["digest"] = hashlib.sha256(ozone.read_bytes()).hexdigest()
        settings["ozone"] = str(ozone)
    else:
        settings["ozone"] = _number(ozone, "total_ozone")
        if not 50.0 <= settings["ozone"] <= 700.0:
            raise ValueError(f"cmaq total_ozone = {ozone!r} Dobson units is not an ozone column")
    settings["interval"] = _number(block.get("chemistry_interval", 0.0), "chemistry_interval")
    settings["land_use"] = block.get("land_use", "modis")
    if settings["land_use"] not in ("modis", "usgs"):
        raise ValueError(f"cmaq land_use is modis or usgs, not {settings['land_use']!r}")
    for key in FIXES:
        if not isinstance(block.get(key, True), bool):
            raise ValueError(f"cmaq {key} is true or false")
        settings[key] = block.get(key)
    initial, columns = block.get("initial", {}), block.get("columns", list(COLUMNS))
    if not isinstance(initial, dict) or not isinstance(columns, list):
        raise ValueError("cmaq initial is an object and columns a list")
    missing = sorted((set(initial) | set(columns)) - set(mech.species))
    if missing:
        raise ValueError(f"cmaq names {missing}, not species of {mech.name}")
    settings["initial"] = {k: _number(v, f"initial {k}") for k, v in initial.items()}
    settings["columns"] = tuple(columns)
    return mech, rows, settings


def declare(path, raw):
    _mech, rows, settings = load(path, raw)
    _UNITS.update({r.name: r.units for r in rows})
    _UNITS.update({name: units for name, units, _ in _products(rows, settings)})
    return rows


def _products(rows, settings):
    at = {r.species: i for i, r in enumerate(rows)}
    return [(s.lower() + "_column", "mol m-2" if rows[at[s]].phase == "gas" else "ug m-2", at[s])
            for s in settings["columns"]]


def history_units(name):
    return _UNITS.get(name)


def history_metadata(path, raw, digest):
    mech, rows, settings = load(path, raw)
    return json.dumps({"schema": SCHEMA, "mode": MODE, "config_sha256": digest, "mechanism": mech.name,
                       "rows": [{"name": r.name, "species": r.species, "units": r.units} for r in rows],
                       "solver": "CMAQ Euler backward iterative (woof.cmaq.gas)",
                       "photolysis": "CMAQ in-line (woof.cmaq.photolysis)", "total_ozone": settings["ozone"],
                       "total_ozone_sha256": settings["digest"]}, sort_keys=True)


def product_slugs(receipt):
    return tuple("var:wrf_" + name for name in receipt["products"])


class HexCmaqChemistry:
    """CMAQ's PHOT and CHEM on hex columns (see the module docstring)."""

    def __init__(self, path, raw, digest, *, nlev, ncells, offset, start_time, dt, physics_mode=None):
        from woof.cmaq import photolysis
        self.path, self.raw, self.digest = Path(path), raw, digest
        self.mech, self.rows, self.settings = load(path, raw)
        self.nlev, self.ncells, self.offset = int(nlev), int(ncells), int(offset)
        self.start_time, self.dt = start_time, float(dt)
        interval = self.settings["interval"] or self.dt
        if interval < self.dt or not float(interval / self.dt).is_integer():
            raise ValueError("cmaq chemistry_interval must be zero or a whole number of model steps")
        if not interval.is_integer():
            raise ValueError(f"CMAQ steps whole seconds: set cmaq chemistry_interval to a whole number of seconds "
                             f"that is a multiple of the model step ({self.dt} s)")
        exact = str(physics_mode or "").strip().lower() == "exact"
        self.fixes = {k: (not exact) if self.settings[k] is None else self.settings[k] for k in FIXES}
        _PER_MASS[str(path)] = self.fixes["particles_per_mass"]
        self.rows = declare(path, raw)
        ozone = self.settings["ozone"]
        self.ozone = photolysis.TotalOzone(ozone) if isinstance(ozone, str) else ozone
        self.seam = self.lat = self.lon = self.driver = self.pending = self.provider_receipt = None
        self.held_cloud = None
        self.accumulated, self.steps = 0.0, 0
        self.day_started = None  # the first photolysis time of the day, whose ozone maps the source keeps

    def bind_seam(self, seam):
        """The WRF column driver, whose radiation keeps the cloud fraction."""
        self.seam = seam

    def set_geometry(self, lat_deg, lon_deg):
        import cupy as cp
        lon = np.asarray(lon_deg, np.float32).reshape(self.ncells)
        self.lat = cp.asarray(np.asarray(lat_deg, np.float32).reshape(self.ncells))
        self.lon = cp.asarray(np.where(lon > 180.0, lon - np.float32(360.0), lon).astype(np.float32))

    def columns(self, prepared, phase):
        zero = None
        out = {"temperature": prepared.t_p, "pressure": prepared.pres_p, "rho_dry": prepared.rho_dry,
               "z_interface": prepared.z_p, "qv": prepared.qv_p, "qc": prepared.qc_p}
        for name in ("qr", "qi", "qs", "qg"):
            value = getattr(prepared, name + "_p", None)
            if value is None:
                zero = prepared.qv_p * np.float32(0.0) if zero is None else zero
                value = zero
            out[name] = value
        return out

    def _surface(self, fields, elevation):
        """Land use, snow, sea ice, skin temperature and the open-sea mask per column."""
        import cupy as cp
        nc = self.ncells

        def flat(name, kind=cp.float32):
            value = None if fields is None else fields.get(name)
            return None if value is None else cp.ascontiguousarray(cp.asarray(value).reshape(-1)[:nc].astype(kind))
        out = {"seaice": flat("xice"), "skin": flat("tsk"), "snow": flat("snowc")}
        if out["snow"] is None and flat("snowh") is not None:
            out["snow"] = (flat("snowh") > 0).astype(cp.float32)
        use = None if fields is None else fields.get("landusef")
        out["landuse"] = (flat("ivgtyp", cp.int32) if use is None else
                          cp.ascontiguousarray(cp.asarray(use).reshape(-1, use.shape[-1])[:, :nc].astype(cp.float32)))
        land = flat("xland")
        missing = [k for k, v in (("ivgtyp", out["landuse"]), ("snowc", out["snow"]), ("xland", land),
                                  ("xice or tsk", out["skin"] if out["seaice"] is None else out["seaice"])) if v is None]
        if missing:
            raise ValueError(f"CMAQ's photolysis reads {missing}, which this column physics does not publish; "
                             "run a land-surface scheme")
        if use is None:
            top = 21 if self.settings["land_use"] == "modis" else 24
            if bool(((out["landuse"] < 1) | (out["landuse"] > top)).any()):
                raise ValueError(f"the land surface has categories outside {self.settings['land_use']}'s 1 to {top}: "
                                 "cmaq land_use names the data set, and CMAQ has no albedo for urban local climate zones")
        # mpas_atmchem_interface.F90: open sea is water no higher than 20 m
        out["open"] = ((elevation <= np.float32(20.0)) & (land >= np.float32(1.5))).astype(cp.float32)
        return out

    def _cloud(self, fields, c):
        """The radiation's cloud fraction, or where it publishes none WRF's (icloud = 1) from the step's own water."""
        import cupy as cp
        given = None if fields is None else fields.get("cldfra")
        if given is None and self.seam is not None:
            driver = self.seam._driver
            given = getattr(driver, "cldfra", None)
            if given is not None and self.held_cloud is not None:
                calls, held = self.held_cloud  # a resumed run's driver has no cloud before its next radiation call
                if driver.call_counts["radiation"] == calls:
                    given = held
                else:
                    self.held_cloud = None
        if given is not None:
            return cp.ascontiguousarray(cp.asarray(given).reshape(self.nlev, -1)[:, :self.ncells].astype(cp.float32))
        from woof.core.rrtmgp import cal_cldfra1
        flip = lambda a: cp.ascontiguousarray(a.T)  # noqa: E731
        return flip(cal_cldfra1(*(flip(c[k]) for k in ("qv", "qc", "qi", "qs", "temperature", "pressure"))))

    def step(self, scalars, columns, *, dt, elapsed_seconds, physics_fields=None, microphysics=None):
        """Photolysis and gas chemistry on the post-step columns, [level, cell]."""
        self.pending = {"accumulated": self.accumulated, "day_started": self.day_started}
        self.accumulated += float(dt)
        interval = self.settings["interval"] or self.dt
        if self.accumulated + 1e-9 * interval < interval:
            return
        seconds, self.accumulated = int(round(self.accumulated)), 0.0
        self.solve(scalars, columns, seconds=seconds, fields=physics_fields,
                   now=self.start_time + timedelta(seconds=round(float(elapsed_seconds)) - seconds))

    def solve(self, scalars, columns, *, seconds, now, fields):
        """One coupling step of ``seconds`` from ``now``."""
        import cupy as cp
        from woof.cmaq import gas, photolysis
        if self.lat is None:
            raise RuntimeError("cmaq needs the cells' latitudes and longitudes (attach)")
        nz, nc = self.nlev, self.ncells
        c = {k: cp.ascontiguousarray(v[:, :nc].astype(cp.float32)) for k, v in columns.items()}
        z = c["z_interface"]
        rho = c["rho_dry"]
        top = z[1:] - z[:1]
        middle = cp.concatenate([top[:1] * np.float32(0.5), (top[1:] + top[:-1]) * np.float32(0.5)])
        surface = self._surface(fields, z[0])
        block = scalars[self.offset:self.offset + len(self.rows)]
        if block.shape[:2] != (len(self.rows), nz) or block.shape[2] < nc:
            raise ValueError("cmaq rows and hex columns differ in shape")
        exact_width = block.shape[2] == nc
        rows = [block[i] if exact_width else cp.ascontiguousarray(block[i, :, :nc]) for i in range(len(self.rows))]
        per_mass = [i for i, r in enumerate(self.rows) if r.phase == "aerosol" and self.fixes["particles_per_mass"]]
        for i in per_mass:
            rows[i] = rows[i] * rho
        corrected = self.fixes["corrected_light"]
        light = photolysis.sky(start=self.start_time, now=now, seconds=seconds, lat=self.lat, lon=self.lon,
                               landuse=surface["landuse"], snow=surface["snow"], seaice=surface["seaice"],
                               skin=surface["skin"], scheme=self.settings["land_use"], corrected=corrected)
        when = now + timedelta(seconds=seconds // 2)
        if self.day_started is None or self.day_started.date() != when.date():
            self.day_started = when
        ozone = photolysis.total_ozone(self.ozone, when, self.lat, self.lon, None if corrected else self.day_started)
        at = self.mech.species.index
        rates, _ground = photolysis.rates(
            self.mech.folder, light, now=now, height=cp.ascontiguousarray(z[0]), column_ozone=ozone,
            temperature=c["temperature"], density=rho, zmid=middle, ztop=cp.ascontiguousarray(top), ozone=rows[at("O3")],
            no2=rows[at("NO2")], cloud=self._cloud(fields, c), corrected=corrected,
            lowest_layer=self.fixes["lowest_layer_light"], **{k: c[k] for k in ("qc", "qi", "qr", "qs", "qg")})
        ice = surface["seaice"] if surface["seaice"] is not None else light["seaice"]
        gas.step(self.mech, rows, temperature=c["temperature"], pressure=c["pressure"], qv=c["qv"], density=rho,
                 water=surface["open"], ice=ice, photolysis=rates, seconds=seconds, keep_clock=self.fixes["keep_clock"],
                 surface=cp.zeros((len(self.mech.surface), nz, nc), cp.float32))
        for i in range(len(rows)) if not exact_width else per_mass:
            block[i, :, :nc] = rows[i] / rho if i in per_mass else rows[i]

    def commit(self):
        self.pending = None
        self.steps += 1

    def abort(self):
        if self.pending is not None:
            self.accumulated, self.day_started = self.pending["accumulated"], self.pending["day_started"]
        self.pending = None

    def products(self, scalars, columns):
        import cupy as cp
        nc, z = self.ncells, columns["z_interface"]
        layer = (columns["rho_dry"] * (z[1:] - z[:-1]))[:, :nc].astype(cp.float64)
        out = {}
        for name, _units, i in _products(self.rows, self.settings):
            row = scalars[self.offset + i, :, :nc].astype(cp.float64)
            if self.rows[i].phase == "gas":
                row = row * (1.0e-3 / MWAIR)  # ppmv -> mol per kg of air
            elif not self.fixes["particles_per_mass"]:
                row = row / columns["rho_dry"][:, :nc]
            out[name] = cp.sum(row * layer, axis=0).astype(cp.float32)
        return out

    def receipt(self):
        return {"schema": SCHEMA, "mode": MODE, "config": str(self.path), "config_sha256": self.digest,
                "mechanism": self.mech.name, "total_ozone": self.settings["ozone"],
                "total_ozone_sha256": self.settings["digest"], **self.fixes,
                "rows": [{"name": r.name, "species": r.species, "units": r.units} for r in self.rows],
                "products": [name for name, _, _ in _products(self.rows, self.settings)], "committed_steps": self.steps,
                "not_included": ["emission", "deposition", "aerosol", "cloud chemistry", "boundary-layer mixing",
                                 "upper-level ozone from the driving model"]}

    def restart_payload(self):
        import cupy as cp
        cloud = None if self.seam is None else self._cloud_words()
        return {"cloud": None if cloud is None else [cloud[0], cp.asnumpy(cloud[1])],
                "mode": MODE, "config_sha256": self.digest, "steps": self.steps, "accumulated": self.accumulated,
                "total_ozone_sha256": self.settings["digest"], "fixes": dict(self.fixes),
                "day_started": None if self.day_started is None else self.day_started.isoformat()}

    def _cloud_words(self):
        """(radiation calls so far, the cloud fraction the last one left), or None."""
        driver = self.seam._driver
        if getattr(driver, "cldfra", None) is None:
            return None
        calls = int(driver.call_counts["radiation"])
        return self.held_cloud if self.held_cloud is not None and self.held_cloud[0] == calls else (calls, driver.cldfra)

    def restore_payload(self, payload):
        import cupy as cp
        if payload is None or payload.get("mode") != MODE or payload.get("config_sha256") != self.digest:
            raise ValueError("chemistry restart config identity differs")
        if payload.get("total_ozone_sha256") != self.settings["digest"] or payload.get("fixes") != self.fixes:
            raise ValueError("chemistry restart identity differs: the ozone table or the physics mode changed")
        self.steps, self.accumulated = int(payload["steps"]), float(payload["accumulated"])
        cloud, day = payload["cloud"], payload["day_started"]
        self.held_cloud = None if cloud is None else (int(cloud[0]), cp.asarray(cloud[1]))
        self.day_started = None if day is None else datetime.fromisoformat(day)


def build_column_backend(row, config, *, constructor, prep_geometry, kernel_cache, gwdo_static=None,
                         gwdo_kernel_cache=None, checkout=None, cell_area_m2=None, rollback_snapshot=True):
    from . import chem_backend
    path, raw, digest, species_row = config

    def runtime(seam):
        made = HexCmaqChemistry(
            path, raw, digest, nlev=constructor.n_levels, ncells=constructor.n_columns,
            offset=len(species_row.species) - len(declare(path, raw)), start_time=seam._start_time,
            dt=float(seam._cfg.dt), physics_mode=getattr(constructor, "physics_mode", None))
        made.species_row = species_row
        return made

    return chem_backend.build(runtime, constructor=constructor, prep_geometry=prep_geometry,
                              kernel_cache=kernel_cache, gwdo_static=gwdo_static,
                              gwdo_kernel_cache=gwdo_kernel_cache, checkout=checkout,
                              rollback_snapshot=rollback_snapshot)


def attach(backend, host, driver):
    """Bind the committed atmosphere and the cell centres; at the first step fill the rows."""
    runtime = backend.chemistry
    if host.get("regional") is not None:
        raise ValueError("cmaq on a regional mesh needs chemistry lateral boundaries, which the hex route does not "
                         "drive for its rows yet")
    arrays = host["prepared"].mesh.arrays
    runtime.set_geometry(*(np.degrees(np.asarray(arrays[k], dtype=np.float64))[:runtime.ncells]
                           for k in ("latCell", "lonCell")))
    runtime.driver = driver
    if runtime.steps == 0:
        seed(runtime, driver.atmosphere.state.scalars)


def seed(runtime, scalars):
    """Uniform rows from the block's ``initial``, the solver's floor elsewhere."""
    rows = scalars[runtime.offset:runtime.offset + len(runtime.rows)]
    if bool((rows != 0).any()):
        raise ValueError("cmaq rows carry mass before the first step; initial composition comes from the initial key")
    for i, r in enumerate(runtime.rows):
        rows[i] = np.float32(max(runtime.settings["initial"].get(r.species, FLOOR), FLOOR))
