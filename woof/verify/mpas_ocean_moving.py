"""An ocean-only moving high-resolution region (plan M1b): MPAS-Ocean v8.4.2 running on a family of
members whose fine region moves, carried across each move by :func:`woof.hex.mpas_ocean.moving.move_pools`.

Woof-original verification; nothing here changes a default numeric result or exact mode.

* **Members** (:func:`member_meshes`): a frame (a uniform mesh at the background spacing) and a template
  (a fine cap about the first centre on the same background); each member is stitched from them
  (:func:`woof.hex.moving_zone.build_insert_member`, as ``woof hex moving`` builds its members): the
  template's fine region rigidly rotated onto the member's centre, the frame's generators kept beyond
  a seam, so two members share every far-field cell word for word.  Meshes come from ``rw_mpas_mesh``
  (never committed); the template is built with :data:`TEMPLATE_WORDS` and the seam repaired to
  :data:`SEAM_QUALITY_FLOOR`, so the v8.4.2 preset del4 is stable on every member (:func:`del4_stiffness`).
* **Geometry** (:func:`member_init`): every member's init file from one
  :class:`woof.hex.mpas_ocean.moving.GeometryMaster` (bathymetry and vertical grid) and one analysis.
* **The run** (:class:`MovingOcean`): ``ocn_forward_mode_run``'s steps on the current member; a move
  reads the next member's init file, writes the carried state into its pools, and starts it as from
  an init file (the barotropic split and the diagnostics from the carried state).  The clock goes on.
* **Checkpoint and resume** (plan M2, :meth:`MovingOcean.checkpoint`, :meth:`MovingOcean.resume`): the
  member, every pool word, the clock and the move receipts on the host; a resumed run is the straight run bit
  for bit, before or after a move.
* **The analysers**: maximum speed, ssh moments, kinetic energy, the conservation receipts of every
  move, and the fast part of a window of probes (G-M3); an eddy's centre and energies (G-M4,
  :func:`eddy_centre`, :func:`surface_ape`) -- numpy only.
"""
from __future__ import annotations

import json
import math
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Sequence

import numpy as np

#: MPAS-A's sphere (rw_mpas_mesh writes unit-sphere grids; the init scales them to it)
RADIUS = 6371229.0


# ---------------------------------------------------------------- members


#: the template's generator words: geometry 2's finishing relaxation (no obtuse triangle) on version 1's stepped
#: field, so the spacing profile and the cell count stay version 1's (12,570 against 12,574 cells for 240/60 km,
#: cap 1600 km, transition 1200 km).  Version 1 alone leaves near-cocircular quads (dvEdge/dcEdge 0.044); the
#: del4 operator's curl term goes as 1/dvEdge, so its stiffest mode there is 12x a well-shaped mesh's and the
#: 60 km preset (3.24e12 m^4/s, scaleWithMesh, 30 min) blew up on day 2 (dt nu4 lambda_max 6.2 > 2).
TEMPLATE_WORDS = ("--geometry", "2", "--field", "steps")
#: the seam annulus's near-cocircular quad floor (dvEdge/dcEdge); ``build_insert_member``'s default 0.04 left
#: dt nu4 lambda_max at 1.2 on the seam.  0.1 converges in at most 6 surgery rounds on every centre tried.
SEAM_QUALITY_FLOOR = 0.1


def _tool() -> str:
    from woof.hex import engines
    return str(engines.resolve(engines.MESH))


def _cap(centre, *, background_km, fine_km, radius_km, transition_km) -> dict:
    return {"background_km": float(background_km),
            "regions": [{"shape": {"kind": "cap", "center_deg": [float(centre[0]), float(centre[1])],
                                   "radius_km": float(radius_km)},
                         "spacing_km": float(fine_km), "transition_km": float(transition_km)}]}


def _centres(path) -> np.ndarray:
    from woof import netcdf_bridge
    with netcdf_bridge.open_dataset(path) as ds:
        return np.stack([np.asarray(ds.variables[k][:], np.float64) for k in ("xCell", "yCell", "zCell")], -1)


def member_meshes(out_dir, centres: Sequence[tuple[float, float]], *, background_km: float, fine_km: float,
                  radius_km: float, transition_km: float, seam_rows: int = 6) -> list[Path]:
    """One grid per centre (degrees), stitched from a frame and a template in ``out_dir`` (kept when
    present).  Returns the grids' paths in the order of ``centres``."""
    from woof.hex.moving_zone import build_insert_member, spec_anchor, unit_from_deg, write_centres

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tool = _tool()
    frame = out_dir / "frame.grid.nc"
    if not frame.exists():
        subprocess.run([tool, "--background-km", str(background_km), "--out", str(frame), "--clobber"], check=True,
                       capture_output=True)
    template = out_dir / "template.grid.nc"
    template_spec = _cap(centres[0], background_km=background_km, fine_km=fine_km, radius_km=radius_km,
                         transition_km=transition_km)
    if not template.exists():
        spec = out_dir / "template.spec.json"
        spec.write_text(json.dumps(template_spec), encoding="utf-8")
        subprocess.run([tool, "--spec", str(spec), "--out", str(template), "--clobber", *TEMPLATE_WORDS],
                       check=True, capture_output=True)
    elif _geometry(template) != 2:
        raise ValueError(f"{template} was built without {' '.join(TEMPLATE_WORDS)} (its quads make the preset del4 "
                         f"unstable); remove {out_dir}'s template and members and build again")
    inner = float(radius_km) + float(transition_km)
    paths = []
    for i, centre in enumerate(centres):
        grid = out_dir / f"member{i:03d}.grid.nc"
        paths.append(grid)
        if grid.exists():
            continue
        spec = _cap(centre, background_km=background_km, fine_km=fine_km, radius_km=radius_km,
                    transition_km=transition_km)
        result = build_insert_member(_centres(frame), _centres(template), spec_anchor(template_spec),
                                     unit_from_deg(float(centre[0]), float(centre[1])), spec,
                                     inner_radius_km=inner, outer_radius_km=inner + seam_rows * background_km,
                                     fixed_spacing_km=background_km, quality_floor=SEAM_QUALITY_FLOOR)
        request = out_dir / f"member{i:03d}.centres.nc"
        write_centres(request, result, template, spec=spec)
        subprocess.run([tool, "--from-centres", str(request), "--out", str(grid), "--clobber"], check=True,
                       capture_output=True)
    return paths


def _geometry(grid) -> int:
    """The generator geometry recorded in a grid's receipt (1 when none is)."""
    from woof import netcdf_bridge
    with netcdf_bridge.open_dataset(grid) as ds:
        text = ds.getncattr("rw_mesh_receipt_json") if "rw_mesh_receipt_json" in ds.ncattrs() else "{}"
    receipt = json.loads(text)
    return int((receipt.get("finishing") or {}).get("geometry", 1))


def uniform_mesh(out_dir, spacing_km: float) -> Path:
    """A uniform grid (the reference of G-M4), kept when present."""
    out = Path(out_dir) / f"uniform{spacing_km:g}.grid.nc"
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([_tool(), "--background-km", str(spacing_km), "--out", str(out), "--clobber"], check=True,
                       capture_output=True)
    return out


def member_init(grid, out_path, *, master, analysis, start: str) -> Path:
    """The member's init file from the geometry master (kept when present)."""
    from woof.hex.mpas_ocean import global_init_v842 as gi

    out_path = Path(out_path)
    if not out_path.exists():
        observed = None
        if master.reference is not None:
            from woof.hex.mpas_ocean import moving as mv
            observed = mv.overlap_depths(master.reference, grid_cells(grid))
        gi.build_init_file(mesh_path=grid, bathymetry=master.bathymetry, analysis=analysis, out_path=out_path,
                           start_time=start, options=master.options, bottom_depth_observed=observed)
    return out_path


def grid_cells(grid):
    """A grid file's cells as :class:`woof.hex.moving_remap.SphericalCells` on :data:`RADIUS` (polygon areas)."""
    from woof import netcdf_bridge
    from woof.hex.hydro_remap import mesh_cells
    with netcdf_bridge.open_dataset(grid) as ds:
        arrays = {k: np.asarray(ds.variables[k][:]) for k in ("latCell", "lonCell", "latVertex", "lonVertex",
                                                                "nEdgesOnCell", "verticesOnCell")}
    arrays["verticesOnCell"] = arrays["verticesOnCell"].astype(np.int64) - 1
    return mesh_cells(SimpleNamespace(arrays=arrays, n_cells=len(arrays["latCell"]), attrs={}), radius_m=RADIUS)


# ---------------------------------------------------------------- the run


#: the namelist records of the moving region's eddy gates (G-M3, G-M4; user decision 2026-12-20): a Laplacian
#: momentum viscosity of 5000 m^2/s.  Inviscid (the v8.4.2 registry defaults: del2 and del4 off), the hexagonal
#: C-grid's spurious vorticity mode -- the part of the edges no cell vector holds -- grows to some 28% of an
#: eddy's kinetic energy within 16 days (37% at mid depth).  That mode belongs to one mesh: no remap can carry
#: it to another, so an undamped eddy lost 15-20% of its energy per move although every stage of the move is
#: lossless between identical members.  Damped, the mode holds about 1% and a move keeps 99%.  (The gates
#: chose del2 when the family's meshes had near-cocircular quads on which the 60 km preset del4 was unstable;
#: :data:`TEMPLATE_WORDS` and :data:`SEAM_QUALITY_FLOOR` have since made it stable.)
EDDY_GATE_HMIX = "&hmix_del2\n    config_use_mom_del2 = .true.\n    config_mom_del2 = 5000.0\n/\n"


def namelist_config(text: str = "", *, start: str, dt: str = "00:30:00", btr_dt: str = "00:01:00") -> dict:
    """v8.4.2's Registry defaults, then ``text`` (namelist records), with the start and the steps."""
    import tempfile

    from woof.hex.mpas_ocean import stream_io_v842 as sio
    body = (f"&time_management\n    config_start_time = '{start}'\n/\n"
            f"&time_integration\n    config_dt = '{dt}'\n/\n"
            f"&split_explicit_ts\n    config_btr_dt = '{btr_dt}'\n/\n") + text
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "namelist.ocean"
        path.write_text(body, encoding="utf-8")
        return sio.read_namelist(path)


@dataclass
class MovingOcean:
    """The ocean on one member at a time.  ``config``: :func:`namelist_config`'s; ``inits``: the members'
    init files (the same start time); ``member``: where it starts; ``reconcile``: ``'ocean'`` (the volume
    the band's new geometry holds differently spread over the whole ocean) or ``'band'`` (M1a); each move's
    receipt has the global mean ssh's total shift so far (``ssh_cumulative_shift_m``), with a warning
    beyond ``ssh_drift_warn_m``; ``master``: the members' geometry master, summarised in every receipt
    (``geometry_master``: its ``min_pbc_fraction`` and where the cell depths came from); ``velocity_remap``:
    ``'psichi'`` (each level's vorticity and divergence carried, the default) or ``'cell'`` (the cells'
    vectors, M1a; :func:`woof.hex.mpas_ocean.moving.move_pools`)."""

    config: dict
    inits: Sequence[Path]
    member: int = 0
    ssh_band_threshold_m: float | None = None
    reconcile: str = "ocean"
    ssh_drift_warn_m: float | None = 1.0e-2
    master: Any = None
    velocity_remap: str = "psichi"  # woof.hex.mpas_ocean.moving.MOVING_VELOCITY_REMAP
    receipts: list = field(default_factory=list)
    _maps: dict = field(default_factory=dict)

    def __post_init__(self):
        from woof.hex.mpas_ocean import moving as mv
        mv.check_carried(self.config)
        self.pools, self.configs, self.clock = self._start(self.member, None)

    def _host(self, member: int):
        from woof.hex.mpas_ocean import stream_io_v842 as sio
        return sio.read_input(self.inits[member], config=self.config, precision="r8")

    def _start(self, member: int, carried: Callable | None):
        from woof.hex.mpas_ocean import mesh_init_v842, stream_io_v842 as sio, vmix_v842
        host, geometry = self._host(member)
        start_text = host["diagnostics"]["simulationStartTime"]
        configs = {**self.config, **geometry, "diagnostics:simulationStartTime": start_text,
                   "package:thicknessFilterActive": bool(self.config["config_use_freq_filtered_thickness"]),
                   vmix_v842.DEFAULT_REAL_8: True}
        if carried is not None:
            carried(host)
            configs["config_start_time"] = self.clock.time_stamp
            host["diagnostics"]["xtime"] = self.clock.time_stamp
        pools = sio.device_pools(host)
        clock = mesh_init_v842.forward_mode_init(pools=pools, configs=configs)
        pools["diagnostics"]["xtime"] = clock.time_stamp
        if carried is not None:
            clock.start = self.clock.start
        return pools, configs, clock

    def advance(self, n_steps: int, every: int | None = None, observe: Callable | None = None) -> None:
        """``n_steps`` steps; ``observe(self)`` after every ``every`` steps."""
        from woof.hex.mpas_ocean import forward_v842
        for i in range(n_steps):
            forward_v842.advance(pools=self.pools, configs=self.configs, clock=self.clock, n_steps=1)
            if observe is not None and every and (i + 1) % every == 0:
                observe(self)

    def ocean_map(self, src: int, dst: int):
        from woof.hex.moving_remap import ConservativeMap
        from woof.hex.mpas_ocean import moving as mv
        key = (src, dst)
        if key not in self._maps:
            grids = [Path(str(self.inits[i]).replace(".init.nc", ".grid.nc")) for i in (src, dst)]
            cm = ConservativeMap.build(grid_cells(grids[0]), grid_cells(grids[1]))
            cols = mv.pool_columns(self.pools) if src == self.member else mv.pool_columns(self._host(src)[0])
            self._maps[key] = mv.ocean_map(cm.overlap, cols.area)
        return self._maps[key]

    def checkpoint(self) -> dict:
        """The run on the host (picklable): the member, every pool word, the clock and the move receipts."""
        from woof.hex.coupled.hex_atmosphere import ocean_snapshot
        snap = ocean_snapshot(SimpleNamespace(pools=self.pools, clock=self.clock, windows=0,
                                              _o2x_vector=np.zeros(0)))
        return {"member": int(self.member), "pools": snap["pools"], "clock": snap["clock"],
                "receipts": [dict(r) for r in self.receipts], "velocity_remap": self.velocity_remap}

    @classmethod
    def resume(cls, config: dict, inits: Sequence[Path], saved: dict, **kwargs) -> "MovingOcean":
        """A run from :meth:`checkpoint`: started on the saved member's init, then every pool word and the clock
        put back (the diagnostics and the barotropic split are the saved ones, not diagnosed again)."""
        from woof.hex.mpas_ocean import moving as mv
        run = cls(config, inits, member=int(saved["member"]), **kwargs)
        if saved.get("velocity_remap", run.velocity_remap) != run.velocity_remap:
            raise mv.MoveRefusal(f"resume: the run moved with velocity_remap {saved['velocity_remap']!r}, "
                                 f"not {run.velocity_remap!r}")
        for pool, fields in saved["pools"].items():
            live = run.pools[pool]
            for name, value in fields.items():
                cur = live.get(name)
                if isinstance(value, np.ndarray) and cur is not None and not isinstance(cur, (str, int, float)):
                    if tuple(cur.shape) != value.shape or np.dtype(cur.dtype) != value.dtype:
                        raise mv.MoveRefusal(f"resume: {pool}/{name} is {value.shape} {value.dtype}")
                    if isinstance(cur, np.ndarray):
                        cur[...] = value
                    else:
                        import cupy as cp
                        cur[...] = cp.asarray(value)
                else:
                    live[name] = value
        start, now, step, calendar = saved["clock"]
        if (int(run.clock.step), str(run.clock.calendar)) != (step, calendar):
            raise mv.MoveRefusal("resume: the clock's step or calendar differs")
        run.clock.start, run.clock.now = int(start), int(now)
        if saved["receipts"]:
            # a member started at a move runs with config_start_time the move's (``_start``)
            run.configs["config_start_time"] = saved["receipts"][-1]["time"]
        run.pools["diagnostics"]["xtime"] = run.clock.time_stamp
        run.receipts = [dict(r) for r in saved["receipts"]]
        return run

    def move_to(self, member: int) -> dict:
        """Carry the state onto ``member`` and continue there; returns the move's receipt."""
        from woof.hex.mpas_ocean import moving as mv
        mapping = self.ocean_map(self.member, member)
        receipt = {}

        def carried(host):
            receipt.update(mv.move_pools(self.pools, host, mapping, ssh_band_threshold_m=self.ssh_band_threshold_m,
                                         reconcile=self.reconcile, velocity_remap=self.velocity_remap))

        self.pools, self.configs, clock = self._start(member, carried)
        clock.now = self.clock.now
        self.clock = clock
        receipt["from"], receipt["to"], receipt["time"] = self.member, member, self.clock.time_stamp
        self.member = member
        self.receipts.append(receipt)
        receipt["ssh_cumulative_shift_m"] = mv.ssh_drift_check(self.receipts, warn_m=self.ssh_drift_warn_m)
        if self.master is not None:
            receipt["geometry_master"] = self.master.summary()
        return receipt


# ---------------------------------------------------------------- idealised cases (G-M2, G-M3)


def idealised_master(kind: str, *, n_levels: int = 10, max_depth: float = 5000.0, step_deg: float = 0.25,
                     relief_centre_deg=(22.0, -45.0), min_pbc_fraction: float = 0.1, block: int = 4,
                     reference_grid=None):
    """A :class:`woof.hex.mpas_ocean.moving.GeometryMaster` on an idealised global raster: ``'flat'``
    (3750 m everywhere, mid-level) or ``'relief'`` (4000 m less a 2500 m Gaussian seamount of 4 degrees at
    ``relief_centre_deg``, plus a 500 m ``sin(3 lat) cos(2 lon)`` undulation).  ``reference_grid``: an MPAS
    grid whose cells become the master's :class:`~woof.hex.mpas_ocean.moving.ReferenceDepths`, making it the
    moving region's master (:func:`~woof.hex.mpas_ocean.moving.moving_master`, M1c), whose
    ``min_pbc_fraction`` is always 0 (``min_pbc_fraction`` here is then refused unless left at 0.1)."""
    from woof.hex.mpas_ocean import global_init_v842 as gi, moving as mv

    lat = np.arange(-90.0 + step_deg / 2, 90.0, step_deg)
    lon = np.arange(-180.0 + step_deg / 2, 180.0, step_deg)
    la, lo = np.meshgrid(np.radians(lat), np.radians(lon), indexing="ij")
    if kind == "flat":
        depth = np.full(la.shape, 3750.0)
    elif kind == "relief":
        c0 = np.radians(np.asarray(relief_centre_deg, np.float64))
        d2 = (la - c0[0]) ** 2 + ((lo - c0[1]) * np.cos(c0[0])) ** 2
        depth = 4000.0 - 2500.0 * np.exp(-d2 / np.radians(4.0) ** 2) + 500.0 * np.sin(3 * la) * np.cos(2 * lo)
    else:
        raise ValueError(f"kind={kind!r}: 'flat' or 'relief'")
    bathy = gi.Bathymetry(lat=lat, lon=lon, elevation=-depth, source=f"idealised {kind}")
    opts = gi.InitOptions(vertical_grid="uniform", n_levels=n_levels, max_depth=max_depth, smooth_topography=False,
                          min_pbc_fraction=min_pbc_fraction, bathymetry_block=block)
    if reference_grid is not None:
        if min_pbc_fraction != 0.1:
            raise ValueError("a moving master's min_pbc_fraction is moving.MOVING_MIN_PBC_FRACTION")
        reference = mv.ReferenceDepths.from_grid(reference_grid, bathy, block=block, radius_m=RADIUS)
        return mv.moving_master(bathy, opts, reference=reference)
    return mv.GeometryMaster(bathymetry=bathy, options=opts)


def idealised_analysis(*, stratified: bool, eddy_centre_deg=None, eddy_radius_km: float = 300.0,
                       eddy_amplitude_K: float = 4.0, eddy_depth_m: float = 600.0):
    """A resting analysis on a 1-degree grid: potential temperature ``2 + 23 exp(-z/800)`` (stratified) or
    10 degC (homogeneous), salinity 35; ``eddy_centre_deg`` adds a warm Gaussian anomaly
    ``A exp(-r^2/R^2 - z/D)`` (a feature that adjusts into a warm-core eddy)."""
    from woof.hex.mpas_ocean import global_init_v842 as gi

    alat = np.arange(-90.0, 90.1, 1.0)
    alon = np.arange(-180.0, 180.1, 1.0)
    z = np.linspace(0.0, 6000.0, 121)
    t1 = (2.0 + 23.0 * np.exp(-z / 800.0)) if stratified else np.full(z.shape, 10.0)
    shape = (z.size, alat.size, alon.size)
    temp = np.broadcast_to(t1[:, None, None], shape).astype(np.float64).copy()
    if eddy_centre_deg is not None:
        la, lo = np.meshgrid(np.radians(alat), np.radians(alon), indexing="ij")
        c = np.radians(np.asarray(eddy_centre_deg, np.float64))
        cosd = np.clip(np.sin(la) * np.sin(c[0]) + np.cos(la) * np.cos(c[0]) * np.cos(lo - c[1]), -1.0, 1.0)
        r = RADIUS * np.arccos(cosd)
        bump = eddy_amplitude_K * np.exp(-(r / (eddy_radius_km * 1e3)) ** 2)
        temp += bump[None] * np.exp(-z / eddy_depth_m)[:, None, None]
    return gi.Analysis(lat=alat, lon=alon, depth=z, temperature=temp.astype(np.float32),
                       salinity=np.full(shape, 35.0, np.float32), temperature_kind="potential", source="idealised")


def random_walk(start_deg, n_moves: int, *, step_deg: float = 1.5, seed: int = 2026) -> list[tuple[float, float]]:
    """``n_moves + 1`` centres: ``start_deg`` then uniform steps of up to ``step_deg`` in lat and lon."""
    rng = np.random.default_rng(seed)
    out = [tuple(map(float, start_deg))]
    for _ in range(n_moves):
        out.append((out[-1][0] + rng.uniform(-step_deg, step_deg), out[-1][1] + rng.uniform(-step_deg, step_deg)))
    return out


def family(out_dir, centres, *, master, analysis, start: str, tag: str, **mesh) -> list[Path]:
    """The members' init files (``memberNNN.<tag>.init.nc`` beside their grids, each with a
    ``memberNNN.<tag>.grid.nc`` link so :meth:`MovingOcean.ocean_map` finds its grid)."""
    grids = member_meshes(out_dir, centres, **mesh)
    inits = []
    for g in grids:
        init = member_init(g, Path(str(g).replace(".grid.nc", f".{tag}.init.nc")), master=master,
                           analysis=analysis, start=start)
        link = Path(str(init).replace(".init.nc", ".grid.nc"))
        if not link.exists():
            link.symlink_to(g.resolve())
        inits.append(init)
    return inits


# ---------------------------------------------------------------- analysers (numpy only)


def snapshot(run: MovingOcean) -> dict:
    """The current state on the host: per cell ``ssh``, ``lat``, ``lon``, ``area``; per edge and level the
    ``normalVelocity`` (wet levels only nonzero); the cells' layer thicknesses and tracers."""
    from woof.hex.mpas_ocean import moving as mv
    st, m = run.pools["state"], run.pools["mesh"]
    n, ne = int(m["nCells"]), int(m["nEdges"])
    h = lambda v: mv._host_array(v)  # noqa: E731
    return {"member": run.member, "seconds": int(run.clock.now - run.clock.start),
            "ssh": np.asarray(h(st["ssh"])[:n], np.float64), "lat": np.asarray(h(m["latCell"])[:n], np.float64),
            "lon": np.asarray(h(m["lonCell"])[:n], np.float64), "area": np.asarray(h(m["areaCell"])[:n], np.float64),
            "normalVelocity": np.asarray(h(st["normalVelocity"])[:ne], np.float64),
            "layerThickness": np.asarray(h(st["layerThickness"])[:n], np.float64),
            "maxLevelCell": np.asarray(h(m["maxLevelCell"])[:n], np.int64),
            "bottomDepth": np.asarray(h(m["bottomDepth"])[:n], np.float64),
            "cellsOnEdge": np.asarray(h(m["cellsOnEdge"])[:ne], np.int64) - 1,
            "dcEdge": np.asarray(h(m["dcEdge"])[:ne], np.float64),
            "dvEdge": np.asarray(h(m["dvEdge"])[:ne], np.float64)}


def kinetic_energy(snap: dict) -> float:
    """The total kinetic energy per unit density (m^5 s^-2): ``sum_e 0.5 dc dv h_e u^2`` over wet levels."""
    coe = snap["cellsOnEdge"]
    n = snap["ssh"].shape[0]
    ok = np.all((coe >= 0) & (coe < n), axis=1)
    a, b = np.where(ok, coe[:, 0], 0), np.where(ok, coe[:, 1], 0)
    he = 0.5 * (snap["layerThickness"][a] + snap["layerThickness"][b])
    w = (0.5 * snap["dcEdge"] * snap["dvEdge"] * ok)[:, None]
    return float(np.sum(np.where(wet_edges(snap), w * he * snap["normalVelocity"] ** 2, 0.0)))


def ssh_stats(snap: dict) -> dict:
    a = snap["area"]
    mean = float(np.sum(a * snap["ssh"]) / np.sum(a))
    return {"mean": mean, "rms": float(math.sqrt(np.sum(a * (snap["ssh"] - mean) ** 2) / np.sum(a))),
            "max_abs": float(np.max(np.abs(snap["ssh"])))}


def wet_edges(snap: dict) -> np.ndarray:
    """``(nEdges, nl)``: the levels wet on both of an edge's cells (MPAS keeps a fill value below them)."""
    coe = snap["cellsOnEdge"]
    n = snap["ssh"].shape[0]
    ok = np.all((coe >= 0) & (coe < n), axis=1)
    a, b = np.where(ok, coe[:, 0], 0), np.where(ok, coe[:, 1], 0)
    top = np.minimum(snap["maxLevelCell"][a], snap["maxLevelCell"][b])
    return ok[:, None] & (np.arange(snap["normalVelocity"].shape[1])[None, :] < top[:, None])


def max_speed(snap: dict) -> float:
    """The largest ``|normalVelocity|`` over wet edge levels."""
    u = np.where(wet_edges(snap), np.abs(snap["normalVelocity"]), 0.0)
    return float(np.max(u)) if u.size else 0.0


def del4_stiffness(grid, *, mom_del4: float = 3.24e12, dt_s: float = 1800.0, scale_with_mesh: bool = True,
                   radius: float = RADIUS) -> dict:
    """The stiffest mode of v8.4.2's biharmonic momentum mixing on a grid file.

    Args: the grid, ``config_mom_del4`` (m^4/s), the step (s), ``config_hmix_scaleWithMesh``.
    Needs: the grid's meshDensity (scaled as ``ocn_init_routines_compute_mesh_scaling``).
    Returns: ``dt_nu4_lambda`` (dt mom_del4 |lambda_max| of ``meshScalingDel4 * L L``, L the edge Laplacian
    ``grad div - curl vort``; an explicit step is unstable above 2), the dvEdge/dcEdge and meshScalingDel4 of
    the edge the mode peaks on, and the grid's smallest dvEdge/dcEdge.
    """
    import scipy.sparse as sp
    from scipy.sparse.linalg import eigs

    from woof import netcdf_bridge
    with netcdf_bridge.open_dataset(grid) as ds:
        g = {k: np.asarray(ds.variables[k][:]) for k in ("cellsOnEdge", "verticesOnEdge", "dvEdge", "dcEdge",
                                                        "areaCell", "areaTriangle", "meshDensity")}
    coe, voe = g["cellsOnEdge"].astype(np.int64) - 1, g["verticesOnEdge"].astype(np.int64) - 1
    dv, dc = g["dvEdge"] * radius, g["dcEdge"] * radius
    ac, at = g["areaCell"] * radius ** 2, g["areaTriangle"] * radius ** 2
    ne, e = len(dv), np.arange(len(dv))
    both = np.r_[e, e]
    div = sp.csr_matrix((np.r_[dv, -dv], (np.r_[coe[:, 0], coe[:, 1]], both)), (len(ac), ne))
    grad = sp.csr_matrix((np.r_[-1 / dc, 1 / dc], (both, np.r_[coe[:, 0], coe[:, 1]])), (ne, len(ac)))
    vort = sp.csr_matrix((np.r_[dc, -dc], (np.r_[voe[:, 0], voe[:, 1]], both)), (len(at), ne))
    curl = sp.csr_matrix((np.r_[-1 / dv, 1 / dv], (both, np.r_[voe[:, 0], voe[:, 1]])), (ne, len(at)))
    lap = grad @ sp.diags(1 / ac) @ div + curl @ sp.diags(1 / at) @ vort
    md = g["meshDensity"]
    scale = (1.0 / ((0.5 * (md[coe[:, 0]] + md[coe[:, 1]]) / md.max()) ** 0.75) if scale_with_mesh
             else np.ones(ne))
    value, vector = eigs(sp.diags(scale) @ (lap @ lap), k=1, which="LM")
    peak = int(np.argmax(np.abs(vector[:, 0])))
    q = dv / dc
    return {"dt_nu4_lambda": float(dt_s * mom_del4 * abs(value[0])), "peak_dv_over_dc": float(q[peak]),
            "peak_scaling": float(scale[peak]), "min_dv_over_dc": float(q.min())}


def _xyz(lat, lon) -> np.ndarray:
    lat, lon = np.asarray(lat, np.float64), np.asarray(lon, np.float64)
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], -1)


def disc_points(centre_deg, radius_km: float, spacing_km: float) -> np.ndarray:
    """Fixed probe points (radians, ``(n, 2)`` lat, lon) on a local grid of ``spacing_km`` within
    ``radius_km`` of ``centre_deg``: G-M3 follows the ssh at them across moves."""
    c = np.radians(np.asarray(centre_deg, np.float64))
    k = int(radius_km // spacing_km)
    dy, dx = np.meshgrid(np.arange(-k, k + 1), np.arange(-k, k + 1), indexing="ij")
    dy, dx = dy.ravel() * spacing_km * 1e3, dx.ravel() * spacing_km * 1e3
    keep = dx * dx + dy * dy <= (radius_km * 1e3) ** 2
    lat = c[0] + dy[keep] / RADIUS
    lon = c[1] + dx[keep] / (RADIUS * np.cos(lat))
    return np.stack([lat, lon], -1)


def probe_ssh(snap: dict, points) -> np.ndarray:
    """The ssh of the cell holding each point (an MPAS cell is its centre's Voronoi region: the nearest)."""
    from scipy.spatial import cKDTree
    tree = cKDTree(_xyz(snap["lat"], snap["lon"]))
    _, idx = tree.query(_xyz(points[:, 0], points[:, 1]))
    return snap["ssh"][idx]


def region_edges(snap: dict, centre_deg, radius_km: float) -> np.ndarray:
    """Edges whose two cells' centres both lie within ``radius_km`` of ``centre_deg``."""
    c = _xyz(*np.radians(np.asarray(centre_deg, np.float64)))
    d = RADIUS * np.arccos(np.clip(_xyz(snap["lat"], snap["lon"]) @ c, -1.0, 1.0))
    inside = d <= radius_km * 1e3
    coe = snap["cellsOnEdge"]
    n = inside.shape[0]
    ok = np.all((coe >= 0) & (coe < n), axis=1)
    return ok & inside[np.where(ok, coe[:, 0], 0)] & inside[np.where(ok, coe[:, 1], 0)]


def kinetic_energy_parts(snap: dict, edges=None) -> dict:
    """``total`` and ``barotropic`` kinetic energy (m^5 s^-2 per unit density, ``dcEdge dvEdge / 2`` per edge)
    over ``edges`` (a mask; None: all); the barotropic part from the thickness-weighted column mean."""
    coe = snap["cellsOnEdge"]
    n = snap["ssh"].shape[0]
    ok = np.all((coe >= 0) & (coe < n), axis=1)
    if edges is not None:
        ok = ok & edges
    a, b = np.where(ok, coe[:, 0], 0), np.where(ok, coe[:, 1], 0)
    wet = wet_edges(snap) & ok[:, None]
    he = np.where(wet, 0.5 * (snap["layerThickness"][a] + snap["layerThickness"][b]), 0.0)
    u = np.where(wet, snap["normalVelocity"], 0.0)
    w = 0.5 * snap["dcEdge"] * snap["dvEdge"] * ok
    big_h = he.sum(1)
    ubt = np.where(big_h > 0, (he * u).sum(1) / np.where(big_h > 0, big_h, 1.0), 0.0)
    return {"total": float(np.sum(w[:, None] * he * u * u)), "barotropic": float(np.sum(w * big_h * ubt * ubt))}


def resolved(run: MovingOcean, snap: dict) -> dict:
    """``snap`` with its ``normalVelocity`` replaced by the part the cells' vectors carry (edges from
    :func:`~woof.hex.mpas_ocean.moving.cell_vectors` and back): what a move can carry.  On hexagons the
    edges hold a third more freedom than the cells' vectors -- a grid-scale mode no other mesh can
    represent, which a move projects out; G-M3 judges the feature by its resolved part."""
    from woof.hex.mpas_ocean import moving as mv
    state, _ = mv.pool_state(run.pools)
    cols = mv.pool_columns(run.pools)
    e = mv.edge_velocity(mv.pool_mesh(run.pools), state.velocity, cols.max_level)
    return dict(snap, normalVelocity=np.asarray(e[:snap["normalVelocity"].shape[0]], np.float64))


def eddy_centre(snap: dict, guess_deg, radius_km: float) -> tuple[float, float]:
    """A warm-core eddy's centre (degrees): the centroid on the sphere of the ssh above its median within
    ``radius_km`` of ``guess_deg``, weighted by that excess and the cell area (G-M4's tracker)."""
    c = _xyz(*np.radians(np.asarray(guess_deg, np.float64)))
    xyz = _xyz(snap["lat"], snap["lon"])
    inside = RADIUS * np.arccos(np.clip(xyz @ c, -1.0, 1.0)) <= radius_km * 1e3
    ssh = snap["ssh"][inside]
    w = np.maximum(ssh - np.median(ssh), 0.0) * snap["area"][inside]
    p = (w[:, None] * xyz[inside]).sum(0)
    p /= np.linalg.norm(p)
    return float(np.degrees(np.arcsin(p[2]))), float(np.degrees(np.arctan2(p[1], p[0])))


def distance_km(a_deg, b_deg) -> float:
    """Great-circle distance (km) between two (lat, lon) points in degrees."""
    a, b = (_xyz(*np.radians(np.asarray(x, np.float64))) for x in (a_deg, b_deg))
    return float(RADIUS * np.arccos(np.clip(a @ b, -1.0, 1.0)) / 1e3)


def surface_ape(snap: dict, centre_deg, radius_km: float, g: float = 9.80616) -> float:
    """The eddy's surface available potential energy per unit density (m^5 s^-2): ``g/2 sum A (ssh - m)^2``
    over the cells within ``radius_km`` of ``centre_deg``, ``m`` the area mean of the ssh in a ring of
    ``radius_km`` to ``1.5 radius_km`` (the eddy's surroundings)."""
    c = _xyz(*np.radians(np.asarray(centre_deg, np.float64)))
    d = RADIUS * np.arccos(np.clip(_xyz(snap["lat"], snap["lon"]) @ c, -1.0, 1.0)) / 1e3
    inside, ring = d <= radius_km, (d > radius_km) & (d <= 1.5 * radius_km)
    a = snap["area"]
    m = float(np.sum(a[ring] * snap["ssh"][ring]) / np.sum(a[ring]))
    return float(0.5 * g * np.sum(a[inside] * (snap["ssh"][inside] - m) ** 2))


def window_residual(times, series, order: int = 2) -> np.ndarray:
    """``series`` (time first) less its least-squares polynomial of ``order`` in time over the window: what
    varies faster than the window resolves (G-M3 judges each move on the moved state's own samples, so a
    probe that falls in another cell after the move makes no step)."""
    t = np.asarray(times, np.float64)
    x = np.asarray(series, np.float64)
    tt = (t - t.mean()) / max(np.ptp(t), 1.0)
    basis = np.stack([tt ** p for p in range(order + 1)], -1)
    coef, *_ = np.linalg.lstsq(basis, x.reshape(x.shape[0], -1), rcond=None)
    return (x.reshape(x.shape[0], -1) - basis @ coef).reshape(x.shape)


__all__ = ["RADIUS", "MovingOcean", "disc_points", "distance_km", "eddy_centre", "family", "grid_cells",
           "idealised_analysis", "surface_ape",
           "idealised_master", "kinetic_energy", "kinetic_energy_parts", "max_speed", "member_init", "member_meshes",
           "namelist_config", "probe_ssh", "random_walk", "region_edges", "resolved", "snapshot", "ssh_stats",
           "uniform_mesh", "wet_edges", "window_residual"]
