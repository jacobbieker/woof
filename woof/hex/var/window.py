"""A 4D-Var window over hex's dry dynamical core: its trajectory, tangent linear and adjoint (opt-in).

:class:`HexWindowModel` runs the forecast's v8.4.1 dynamical core and scalar transport (binary32, no
physics) from the window's start over the time slots, on the background's own mesh, levels and base state.
:meth:`HexWindowModel.run` returns a :class:`WindowTrajectory`, which is the 4D-Var model about that run:

* ``states``: each slot's JEDI state, for H(x) and the observation operators;
* ``tl`` / ``ad``: the :class:`~woof.hex.var.fourd.HexTLModel` of the run's increments, from the compiled
  binary64 reverse of the core (:mod:`woof.hex.ad.compiled`), in the core's prognostic variables;
* ``start``: analysis increment -> prognostic increment at the window's start, the linear part of
  ``add_incr`` (humidity cut, hydrostatic balance, cell to edge winds) then the prognostic variables;
* ``at_slots``: prognostic increment -> the slot's analysis variables and air pressure.

:class:`PrognosticMaps` holds both changes of variables, nonlinear, linear and adjoint, in binary64 NumPy:
``rho_zz = rho / zz``, ``rtheta = rho_zz theta (1 + (Rv/Rd) qv)``, ``ru`` and ``rw`` as MPAS's
``atm_init_coupled_diagnostics`` couples them (``w`` is held, so ``rw`` follows the density and the terrain
term the wind), ``p`` from the equation of state, the cell winds from ``mpas_reconstruct`` and the surface
pressure as the physics interface extrapolates it.

The tangent linear follows the branch the run took at each limiter and is about the binary32 trajectory.
MPAS-JEDI has no tangent-linear MPAS, so nothing external checks this model: dot products, finite differences
and twin experiments do.  CUDA (Metal opt-in, experimental: ``WOOF_VAR4D_METAL=1``), closed (global) meshes only.  Every step's start state is kept in host
memory for the adjoint.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from . import varchange as vc
from .fgat import Slots
from .fourd import FourDRefusal
from .fulltl import HELD   # state fields the core does not make: the background's, held through the window
from .geometry import HexVarGeometry
from .psichi import reconstruct, reconstruct_ad, uv_cell_to_edges, uv_cell_to_edges_ad

Fields = Mapping[str, np.ndarray]
PROGNOSTIC = ("rho", "rho_theta", "rho_u", "rho_w", "scalars")
SCALARS = ("qv", "qc", "qr", "qi", "qs", "qg")
#: what a slot's transfer gives the observation operators
SLOT_VARIABLES = (*vc.ANALYSIS_VARIABLES, vc.P)
RVORD = vc.RV / vc.RGAS
GAMMA = vc.CP / (vc.CP - vc.RGAS)
#: the dynamical core's settings: MPAS v8.4.1's defaults, but no horizontal mixing (as the compiled reverse is measured)
DYNAMICS = dict(
    config_time_integration_order=2, config_number_of_sub_steps=4, config_dynamics_split_steps=3,
    config_split_dynamics_transport=True, config_scalar_advection=True, config_monotonic=True,
    config_positive_definite=False, config_scalar_adv_order=3, config_scalar_vadv_order=3,
    config_coef_3rd_order=0.25, config_apvm_upwinding=0.5, config_divergence_damping=True, config_smdiv=0.1,
    config_xnutr=0.2, config_zd=22000.0, config_terrain_following=True)


# ---------------------------------------------------------------------------------------------
# changes of variables
# ---------------------------------------------------------------------------------------------
class PrognosticMaps:
    """MPAS fields (nCells|nEdges, nVertLevels) <-> the core's prognostics (levels first)."""

    def __init__(self, geom: HexVarGeometry, vertical, terrain, signs: np.ndarray) -> None:
        def f64(a):
            return np.asarray(a, dtype=np.float64)

        self.geom = geom
        self.zz = f64(vertical.zz)                                     # (nlev, nCells)
        self.nlev, self.n_cells = self.zz.shape
        self.fzm, self.fzp = f64(vertical.fzm), f64(vertical.fzp)
        self.zz_w = np.zeros((self.nlev + 1, self.n_cells))
        self.zz_w[1:-1] = self.fzm[1:, None] * self.zz[1:] + self.fzp[1:, None] * self.zz[:-1]
        self.c1, self.c2 = geom["cellsOnEdge"].T
        eoc, counts = geom["edgesOnCell"], geom["nEdgesOnCell"]
        # the edge slots of every cell, cell by cell: the adjoint's additions keep this order
        self.cell, slot = np.nonzero(np.arange(eoc.shape[1])[None, :] < counts[:, None])
        self.edge = eoc[self.cell, slot]
        s = f64(signs)[self.cell, slot]
        self.zb = f64(terrain.zb_cell)[1:-1][:, self.cell, slot] * s   # (nlev - 1, slots)
        self.zb3 = f64(terrain.zb3_cell)[1:-1][:, self.cell, slot] * s
        z = geom.zgrid
        d1, d2 = z[:, 1] - z[:, 0], z[:, 2] - z[:, 1]
        self.ps1 = 0.5 * vc.GRAVITY * d1 * (1.0 + 0.5 * d1 / (d1 + d2))
        self.ps2 = -0.5 * vc.GRAVITY * d1 * 0.5 * d1 / (d1 + d2)

    def _faces(self, a: np.ndarray) -> np.ndarray:
        """Layer -> interior interfaces (nlev - 1, n)."""
        return self.fzm[1:, None] * a[1:] + self.fzp[1:, None] * a[:-1]

    def _faces_ad(self, y: np.ndarray) -> np.ndarray:
        out = np.zeros((self.nlev, y.shape[1]))
        out[1:] += self.fzm[1:, None] * y
        out[:-1] += self.fzp[1:, None] * y
        return out

    def _to_cells(self, v: np.ndarray) -> np.ndarray:
        """Sum of the edge-slot values of each cell, in slot order."""
        out = np.zeros((self.n_cells, v.shape[0]))
        np.add.at(out, self.cell, v.T)
        return out.T

    # ---- MPAS fields -> prognostics -----------------------------------------------------------
    def prognostics(self, f: Fields) -> dict[str, np.ndarray]:
        rho, th, qv, u, w = (np.asarray(f[k], dtype=np.float64).T for k in ("rho", "theta", "qv", "u", "w"))
        rz = rho / self.zz
        ru = 0.5 * u * (rz[:, self.c1] + rz[:, self.c2])
        rw = np.zeros((self.nlev + 1, self.n_cells))
        flux = self._faces(ru)[:, self.edge]
        zz_w = self.zz_w[1:-1]
        rw[1:-1] = w[1:-1] * self._faces(rz) * zz_w \
            - self._to_cells((self.zb + np.copysign(1.0, flux) * self.zb3) * flux) * zz_w
        q = [np.maximum(0.0, np.asarray(f[n], dtype=np.float64).T) if n in f else np.zeros_like(rz) for n in SCALARS]
        return {"rho": rz, "rho_theta": rz * th * (1.0 + RVORD * qv), "rho_u": ru, "rho_w": rw,
                "scalars": np.stack(q)}

    def _about_fields(self, f: Fields) -> dict[str, np.ndarray]:
        g = {k: np.asarray(f[k], dtype=np.float64).T for k in ("rho", "theta", "qv", "u", "w")}
        rz = g["rho"] / self.zz
        half = 0.5 * (rz[:, self.c1] + rz[:, self.c2])
        flux = self._faces(half * g["u"])[:, self.edge]
        return {**g, "rz": rz, "half": half, "m": 1.0 + RVORD * g["qv"],
                "slope": self.zb + np.copysign(1.0, flux) * self.zb3}

    def prognostics_tl(self, a: Fields, d: Fields) -> dict[str, np.ndarray]:
        """``a`` from :meth:`_about_fields`; ``d``: rho, theta, qv, u increments, levels first."""
        drz = d["rho"] / self.zz
        dru = d["u"] * a["half"] + 0.5 * a["u"] * (drz[:, self.c1] + drz[:, self.c2])
        drw = np.zeros((self.nlev + 1, self.n_cells))
        zz_w = self.zz_w[1:-1]
        drw[1:-1] = a["w"][1:-1] * self._faces(drz) * zz_w \
            - self._to_cells(a["slope"] * self._faces(dru)[:, self.edge]) * zz_w
        ds = np.zeros((len(SCALARS), self.nlev, self.n_cells))
        ds[0] = d["qv"]
        return {"rho": drz, "rho_u": dru, "rho_w": drw, "scalars": ds,
                "rho_theta": drz * a["theta"] * a["m"] + a["rz"] * d["theta"] * a["m"]
                + a["rz"] * a["theta"] * RVORD * d["qv"]}

    def prognostics_ad(self, a: Fields, y: Fields) -> dict[str, np.ndarray]:
        n_edges = self.geom.n_edges
        zz_w = self.zz_w[1:-1]
        yw = y["rho_w"][1:-1] * zz_w
        on_edges = np.zeros((n_edges, self.nlev - 1))
        np.add.at(on_edges, self.edge, (a["slope"] * yw[:, self.cell]).T)
        yru = y["rho_u"] - self._faces_ad(on_edges.T)
        yrz = y["rho"] + y["rho_theta"] * a["theta"] * a["m"] + self._faces_ad(a["w"][1:-1] * yw)
        yrz = yrz + self._edges_to_cells(0.5 * a["u"] * yru)
        return {"rho": yrz / self.zz, "theta": y["rho_theta"] * a["rz"] * a["m"], "u": yru * a["half"],
                "qv": y["scalars"][0] + y["rho_theta"] * a["rz"] * a["theta"] * RVORD}

    def _edges_to_cells(self, v: np.ndarray) -> np.ndarray:
        out = np.zeros((self.n_cells, v.shape[0]))
        np.add.at(out, np.stack([self.c1, self.c2], axis=1).reshape(-1), np.repeat(v.T, 2, axis=0))
        return out.T

    # ---- prognostics -> a slot's state ---------------------------------------------------------
    def fields(self, g: Fields) -> dict[str, np.ndarray]:
        """The MPAS fields (levels last) of the prognostics, ``w`` apart."""
        g = {k: np.asarray(g[k], dtype=np.float64) for k in PROGNOSTIC}
        rz, qv = g["rho"], g["scalars"][0]
        p = vc.P0 * (self.zz * vc.RGAS * g["rho_theta"] / vc.P0) ** GAMMA
        rho_m = rz[:2] * self.zz[:2] * (1.0 + qv[:2])
        u = (g["rho_u"] / (0.5 * (rz[:, self.c1] + rz[:, self.c2]))).T
        zonal, merid = reconstruct(self.geom, u)
        return {"rho": (rz * self.zz).T, "theta": (g["rho_theta"] / rz / (1.0 + RVORD * qv)).T, "qv": qv.T.copy(),
                "pressure": p.T, "surface_pressure": p[0] + self.ps1 * rho_m[0] + self.ps2 * rho_m[1], "u": u,
                "uReconstructZonal": zonal, "uReconstructMeridional": merid}

    def state(self, g: Fields, held: Fields) -> dict[str, np.ndarray]:
        """The JEDI state of the prognostics, with the background's ``held`` fields."""
        f = self.fields(g)
        return {**held, vc.P: f["pressure"], vc.TH: f["theta"], vc.QV: f["qv"], vc.RHO: f["rho"],
                vc.T: vc.theta_to_temp(f["theta"], f["pressure"]), vc.SH: vc.w_to_q(f["qv"]),
                vc.PS: f["surface_pressure"], vc.UZ: f["uReconstructZonal"], vc.UM: f["uReconstructMeridional"]}


class StartTransfer:
    """Analysis increment -> prognostic increment at the window's start: the linear part of ``add_incr``
    about ``state``, then :meth:`PrognosticMaps.prognostics_tl` about ``fields``."""

    def __init__(self, maps: PrognosticMaps, state: Fields, fields: Fields) -> None:
        self.maps, self.geom = maps, maps.geom
        self.sh = np.asarray(state[vc.SH], dtype=np.float64)
        p = np.asarray(state[vc.P], dtype=np.float64)
        self.balance = vc.HydrostaticBalance(self.geom.zgrid, state[vc.T], state[vc.QV], state[vc.PS], p)
        self.cut = np.zeros(p.shape, dtype=bool)
        self.cut[:, vc.SH_CUT_LEVEL:] = p[:, vc.SH_CUT_LEVEL:] <= vc.SH_CUT_PRESSURE
        #: add_incr leaves zero humidity here, after its balance has used the increment
        self.clip = self.sh < 0.0
        self.about = maps._about_fields(fields)

    def tl(self, dx: Fields) -> dict[str, np.ndarray]:
        def get(v):
            return np.asarray(dx[v], dtype=np.float64) if v in dx else \
                np.zeros(self.sh.shape[0] if v in vc.SURFACE else self.sh.shape)

        dqv = vc.q_to_w_tl(np.where(self.cut, 0.0, get(vc.SH)), self.sh)
        _dp, drho, dth = self.balance.tl(get(vc.T), dqv, get(vc.PS))
        du = uv_cell_to_edges(self.geom, get(vc.UZ), get(vc.UM))
        return self.maps.prognostics_tl(self.about, {"rho": drho.T, "theta": dth.T, "u": du.T,
                                                    "qv": np.where(self.clip, 0.0, dqv).T})

    def ad(self, y: Fields) -> dict[str, np.ndarray]:
        a = self.maps.prognostics_ad(self.about, y)
        dt, dqv, dps = self.balance.ad(np.zeros_like(self.sh), a["rho"].T, a["theta"].T)
        dsh = np.where(self.cut, 0.0, vc.q_to_w_ad(dqv + np.where(self.clip, 0.0, a["qv"].T), self.sh))
        uz, um = uv_cell_to_edges_ad(self.geom, a["u"].T)
        return {vc.T: dt, vc.SH: dsh, vc.UZ: uz, vc.UM: um, vc.PS: dps}


class SlotTransfer:
    """Prognostic increment -> the slot's analysis variables and air pressure, about its prognostics."""

    def __init__(self, maps: PrognosticMaps, g: Fields) -> None:
        g = {k: np.asarray(g[k], dtype=np.float64) for k in PROGNOSTIC}
        self.m = maps
        self.rz, self.rth, self.qv = g["rho"], g["rho_theta"], g["scalars"][0]
        p = vc.P0 * (maps.zz * vc.RGAS * self.rth / vc.P0) ** GAMMA
        self.p_rth = GAMMA * p / self.rth
        self.mq = 1.0 + RVORD * self.qv
        # T = p / (Rd rho (1 + (Rv/Rd) qv)), the equation of state the core's pressure solves
        self.t = p / (vc.RGAS * self.rz * maps.zz * self.mq)
        self.p = p
        self.half = 0.5 * (self.rz[:, maps.c1] + self.rz[:, maps.c2])
        self.u = g["rho_u"] / self.half
        self.z2 = maps.zz[:2]

    def tl(self, d: Fields) -> dict[str, np.ndarray]:
        m = self.m
        drz, drth, dqv = d["rho"], d["rho_theta"], d["scalars"][0]
        dp = self.p_rth * drth
        dt = self.t * (dp / self.p - drz / self.rz - RVORD * dqv / self.mq)
        drm = self.z2 * (drz[:2] * (1.0 + self.qv[:2]) + self.rz[:2] * dqv[:2])
        du = (d["rho_u"] - self.u * 0.5 * (drz[:, m.c1] + drz[:, m.c2])) / self.half
        zonal, merid = reconstruct(m.geom, du.T)
        return {vc.T: dt.T, vc.SH: (dqv / (1.0 + self.qv) ** 2).T, vc.UZ: zonal, vc.UM: merid,
                vc.PS: dp[0] + m.ps1 * drm[0] + m.ps2 * drm[1], vc.P: dp.T}

    def ad(self, y: Fields) -> dict[str, np.ndarray]:
        m = self.m
        yt = np.asarray(y[vc.T], dtype=np.float64).T * self.t
        yps = np.asarray(y[vc.PS], dtype=np.float64)
        yp = np.array(y[vc.P], dtype=np.float64).T + yt / self.p
        yp[0] = yp[0] + yps
        yu = reconstruct_ad(m.geom, y[vc.UZ], y[vc.UM]).T / self.half
        yrz = -yt / self.rz - m._edges_to_cells(0.5 * self.u * yu)
        yqv = np.asarray(y[vc.SH], dtype=np.float64).T / (1.0 + self.qv) ** 2 - yt * RVORD / self.mq
        yrm = np.stack([m.ps1 * yps, m.ps2 * yps]) * self.z2
        yrz[:2] += yrm * (1.0 + self.qv[:2])
        yqv[:2] += yrm * self.rz[:2]
        ys = np.zeros((len(SCALARS), *yqv.shape))
        ys[0] = yqv
        return {"rho": yrz, "rho_theta": yp * self.p_rth, "rho_u": yu,
                "rho_w": np.zeros((m.nlev + 1, m.n_cells)), "scalars": ys}


# ---------------------------------------------------------------------------------------------
# the model
# ---------------------------------------------------------------------------------------------
def _reference_winds(files, nlev: int):
    """The perturbation Coriolis force's ``u_init`` and ``v_init`` from the first of ``files`` with them, or zeros
    (what real-data initial states hold)."""

    from netCDF4 import Dataset

    from ..dynamics_v841 import V841ReferenceWindProfiles, load_v841_reference_wind_profiles

    for path in files:
        with Dataset(path) as ds:
            found = {"u_init", "v_init"} <= set(ds.variables)
        if found:
            return load_v841_reference_wind_profiles(path, n_vert_levels=nlev)
    return V841ReferenceWindProfiles(u_init=np.zeros(nlev, dtype=np.float32), v_init=np.zeros(nlev, dtype=np.float32))


def refuse_backend() -> None:
    """CUDA runs the window model; Metal only when ``WOOF_VAR4D_METAL=1`` asks for it (its binary64 is in software)."""
    from woof import backend
    from woof.da.var.window4d import METAL_ENV, metal_opt_in

    name = backend.active()
    if name == "cuda" or (name == "mlx" and metal_opt_in()):
        return
    raise FourDRefusal(f"the window model's binary64 reverse runs on CUDA only, not on {name}"
                       + (f" ({METAL_ENV}=1 opts in; experimental)" if name == "mlx" else ""))


class HexWindowModel:
    """The dry dynamical core over ``slots`` (see the module docstring).

    ``grid_file`` carries the mesh and the vertical grid (an init or invariant file), ``reference_file``
    the base state ``rho_base`` and ``theta_base`` (the background).  ``dt`` (seconds) divides the slot
    spacing; ``config`` overrides :data:`DYNAMICS`."""

    def __init__(self, geom: HexVarGeometry, grid_file: str | Path, reference_file: str | Path, slots: Slots, *,
                 dt: float, config: Mapping[str, object] | None = None) -> None:
        if geom.is_regional:
            raise FourDRefusal("the window model runs closed (global) meshes only")
        if geom.zgrid is None or geom.n_levels < 3:
            raise FourDRefusal("the window model needs a vertical grid (zgrid) of three levels or more")
        per = slots.tstep / float(dt) if float(dt) > 0 else 0.0
        if per < 1 or per != int(per):
            raise FourDRefusal(f"the slot spacing {slots.tstep} s is not a whole number of {dt} s steps")
        refuse_backend()
        from ..acoustic import edge_signs_on_cells
        from ..ad.compiled import engine
        from ..config_v841 import V841DryDycoreConfig
        from ..cuda_driver import CudaDryDycoreDriver
        from ..driver import DryReferenceState, TerrainMetrics, load_mpas_initial_state, load_mpas_vertical_grid
        from ..mesh import Mesh
        from ..rust_geometry import derived_geometry
        from ..state import PrognosticState

        self.geom, self.slots, self.dt = geom, slots, float(dt)
        self.steps_per_slot = int(per)
        mesh = Mesh.from_netcdf(grid_file)
        if (mesh.n_cells, mesh.n_edges) != (geom.n_cells, geom.n_edges):
            raise FourDRefusal(f"{Path(grid_file).name} has {mesh.n_cells} cells, the geometry {geom.n_cells}")
        for k, v in derived_geometry(mesh).items():
            mesh.arrays.setdefault(k, v)
        for k in ("defc_a", "defc_b"):
            mesh.arrays.setdefault(k, np.zeros((mesh.n_cells, mesh.max_edges), dtype=np.float32))
        #: the core's settings, for a receipt
        self.settings = settings = {**DYNAMICS, **dict(config or {})}
        unknown = sorted(set(settings) - set(V841DryDycoreConfig.__dataclass_fields__))
        if unknown or "config_dt" in settings:
            raise FourDRefusal(f"{unknown or ['config_dt']}: not a setting of the window's dynamical core")
        try:
            core = V841DryDycoreConfig(config_dt=self.dt, **settings)
            native = load_mpas_vertical_grid(grid_file, mesh, config_coef_3rd_order=float(settings["config_coef_3rd_order"]))
        except TypeError as error:
            raise FourDRefusal(f"the window's dynamical core: {error}") from error
        state, ref = load_mpas_initial_state(reference_file, mesh, native.vertical_grid,
                                             terrain_metrics=native.terrain_metrics, scalar_names=SCALARS,
                                             cold_start=True)
        self.maps = PrognosticMaps(geom, native.vertical_grid, native.terrain_metrics, edge_signs_on_cells(mesh))
        if self.maps.nlev != geom.n_levels:
            raise FourDRefusal(f"{Path(grid_file).name} has {self.maps.nlev} levels, the geometry {geom.n_levels}")

        def f32(a):
            return np.ascontiguousarray(a, dtype=np.float32)

        def all_f32(obj):
            values = {k: getattr(obj, k) for k in obj.__dataclass_fields__}
            return type(obj)(**{k: f32(v) if isinstance(v, np.ndarray) else v for k, v in values.items()})

        #: the reference file's own start, as the forecast loads it
        self.loaded = {k: np.asarray(getattr(state, k)) for k in PROGNOSTIC}
        self._engine = engine
        self._cache = engine.ObservingKernelCache()
        self.reference_winds = _reference_winds((reference_file, grid_file), self.maps.nlev)
        self.dycore = CudaDryDycoreDriver.from_host(
            mesh, PrognosticState(time_seconds=0.0, **{k: f32(v) for k, v in self.loaded.items()}),
            all_f32(native.vertical_grid),
            DryReferenceState(**{k: f32(getattr(ref, k)) for k in
                                 ("rho_base", "rho_theta_base", "pressure_base", "exner_base")}),
            core,
            terrain_metrics=TerrainMetrics(zb_cell=f32(native.terrain_metrics.zb_cell),
                                           zb3_cell=f32(native.terrain_metrics.zb3_cell)),
            kernel_cache=self._cache, reference_wind_profiles=self.reference_winds)

    def _snapshot(self, g: Fields) -> dict[str, np.ndarray]:
        return {**{k: np.ascontiguousarray(g[k], dtype=np.float32) for k in PROGNOSTIC}, "_time_seconds": np.zeros(1)}

    def run(self, fields: Fields, state: Fields | None = None) -> WindowTrajectory:
        """The trajectory from MPAS ``fields`` (rho, theta, qv, u, w and the hydrometeors present) at the
        window's start; ``state`` is the JEDI state they belong to (the increment's change of variables is
        about it, and its 10 m, 2 m and skin fields are held), by default the fields' own."""
        missing = [k for k in ("rho", "theta", "qv", "u", "w") if k not in fields]
        if missing:
            raise FourDRefusal(f"the window's start lacks {missing}")
        e, d = self._engine, self.dycore
        g0 = self.maps.prognostics(fields)
        steps = [self._snapshot(g0)]
        e.restore_dycore_state(d, steps[0], rebuild_saved=True)
        steps[0] = e.snapshot_dycore_state(d)
        for k in range((self.slots.n - 1) * self.steps_per_slot):
            d.atmosphere = d.step_device().atmosphere
            steps.append(e.snapshot_dycore_state(d))
            if not all(np.isfinite(steps[-1][n]).all() for n in PROGNOSTIC):
                raise FourDRefusal(f"the window's forecast is not finite after step {k + 1} (dt {self.dt} s)")
        return WindowTrajectory(self, fields, state, steps)


class WindowTrajectory:
    """One run of the window and its tangent linear and adjoint."""

    variables = SLOT_VARIABLES

    def __init__(self, model: HexWindowModel, fields: Fields, state: Fields | None,
                 steps: Sequence[Mapping[str, np.ndarray]]) -> None:
        self.model, self.steps = model, list(steps)
        maps, n = model.maps, model.slots.n
        self.nslots = n
        at = [self.steps[k * model.steps_per_slot] for k in range(n)]
        held = {k: np.asarray(state[k], dtype=np.float64) for k in HELD if state is not None and k in state}
        self.states = [maps.state(g, held) for g in at]
        self.start = StartTransfer(maps, self.states[0] if state is None else state, fields)
        self.at_slots = [SlotTransfer(maps, g) for g in at]

    def _run_tl(self, g0: Fields) -> list[dict[str, np.ndarray]]:
        m, e = self.model, self.model._engine
        cp, d = e.cp, m.dycore
        out = [{k: np.array(g0[k], dtype=np.float64) for k in PROGNOSTIC}]
        with e.NativeCompiledAdjointEngine(registry=None, use_fast_gather=False, precision="f64") as eng:
            e.restore_dycore_state(d, self.steps[0])
            for k, a in e.dycore_state_arrays(d).items():
                eng.set_tl(a, cp.asarray(out[0][k]))
            with e.observing(d, m._cache, eng):
                eng.tl_active = True
                d.atmosphere.saved = d._rebuild_saved_diagnostics()
                for _ in range(1, self.nslots):
                    for _ in range(m.steps_per_slot):
                        d.atmosphere = d.step_device().atmosphere
                    views = {k: (eng.tl_view(a), a.shape) for k, a in e.dycore_state_arrays(d).items()}
                    out.append({k: np.zeros(shape) if v is None else cp.asnumpy(v).astype(np.float64)
                                for k, (v, shape) in views.items()})
                eng.tl_active = False
            self._handled(eng.unhandled_kernels)
        return out

    @staticmethod
    def _handled(kernels) -> None:
        if kernels:
            raise FourDRefusal(f"the compiled reverse has no rule for {sorted(set(kernels))}")

    def tl(self, g0: Fields, nslots: int) -> list[dict[str, np.ndarray]]:
        if nslots != self.nslots:
            raise FourDRefusal(f"this trajectory has {self.nslots} slots, not {nslots}")
        return self._run_tl(g0)

    def ad(self, forcings: Sequence[Fields]) -> dict[str, np.ndarray]:
        if len(forcings) != self.nslots:
            raise FourDRefusal(f"this trajectory has {self.nslots} slots, not {len(forcings)}")
        m, e = self.model, self.model._engine
        per = m.steps_per_slot
        a = {k: np.zeros(self.steps[0][k].shape) for k in PROGNOSTIC}
        live = [k for k, f in enumerate(forcings) if f]
        from ..ad.compiled.tape import LEAST_TAPE_BYTES, tape_budget_from_free
        budget = tape_budget_from_free()   # past it a step's snapshots go to the host and back

        def back(s, a, budget):
            first = s == 1
            return e.run_dycore_uncheckpointed_adjoint(
                m.dycore, m._cache, self.steps[s - 1], 1, a, registry=None, use_fast_gather=True,
                rebuild_saved_on_entry=first, return_saved_grads=not first, precision="f64", max_vram_bytes=budget)

        for s in range(live[-1] * per if live else 0, -1, -1):
            if s % per == 0 and forcings[s // per]:
                for k in PROGNOSTIC:
                    a[k] = a[k] + np.asarray(forcings[s // per][k], dtype=np.float64)
            if s:   # back over the step that made state s
                done = None
                try:
                    done = back(s, a, budget)
                except (MemoryError, RuntimeError) as error:   # the reverse wraps the pool's error
                    if budget <= LEAST_TAPE_BYTES or not any(
                            name in repr(error) for name in ("OutOfMemoryError", "cudaErrorMemoryAllocation")):
                        raise
                if done is None:   # outside the handler, so the failed attempt's arrays are gone
                    e.cp.get_default_memory_pool().free_all_blocks()
                    budget = LEAST_TAPE_BYTES
                    done = back(s, a, budget)
                a, info = done
                self._handled(info["unhandled_kernels"])
                if info["n_nan"]:
                    raise FourDRefusal(f"the adjoint of step {s} is not finite")
        return {k: a[k] for k in PROGNOSTIC}


__all__ = ["DYNAMICS", "HexWindowModel", "PrognosticMaps", "SLOT_VARIABLES", "SlotTransfer", "StartTransfer",
           "WindowTrajectory"]
