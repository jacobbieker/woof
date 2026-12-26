# WOOF-OPTIN: noahmp-v5
"""A Noah-MP glue case from an MPAS init file: the pools init_lsm_noahmp and driver_lsm_noahmp read, on chosen cells,
with seeded atmospheric forcing (UCAR's Noah-MP terms, ../LICENSE).

    python glue_case.py INIT.nc CAPTURE_DIR [--cells 64] [--steps 3] [--seed 0] [--option iopt_x=v ...] [--tree T]
                        [--correct OB6 --correct RP11 --correct RP12]
    python replay.py nmp_glue_oracle CAPTURE_DIR

runs the port (woof_noahmp_v5.noahmp_v842: init, then ``--steps`` land-surface steps) with
WOOF_NOAHMP_V5_CAPTURE=CAPTURE_DIR, so replay.py grades every call against MPAS's own glue.  The surface state
(soil, snow, ice, land use, the mesh) is the init file's; the atmosphere and the fluxes MPAS's other schemes would
leave in diag_physics are drawn from fixed ranges.  ``--cells`` picks land, glacier, sea-ice, snow, urban and open-water
cells in proportion, by a fixed rule, so a case is reproducible from the file alone.  ``--tree`` runs another tree's
translation (woof_noahmp_v5.column.HEADERS, e.g. rrfs-1d6e370e), graded by the glue oracle built from that tree.
``--correct`` compiles a correct-mode finding's text (column.TEXT_CORRECTIONS, e.g. OB6, RP11, RP12); its words then leave
MPAS's own where that finding acts, so such a capture is compared with the exact one, not replayed.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

#: MPAS v8.4.2's Registry defaults for the 23 options (Registry_noahmp.xml)
DEFAULT_OPTIONS = dict(dveg=4, crs=1, btr=1, runsrf=3, runsub=3, sfc=1, frz=1, inf=1, rad=3, alb=1, snf=1, tksno=1,
                       tbot=2, stc=1, gla=1, rsf=1, soil=1, pedo=1, crop=0, irr=0, irrm=0, infdv=1, tdrn=0)


def choose_cells(d, count: int) -> np.ndarray:
    """``count`` cell indices: a quarter glacier, a quarter snow or sea ice, the rest land then open water."""
    xland = np.asarray(d.variables["xland"][0])
    xice = np.asarray(d.variables["xice"][0])
    snow = np.asarray(d.variables["snow"][0])
    ivgtyp = np.asarray(d.variables["ivgtyp"][:])
    land = np.flatnonzero(xland < 1.5)
    groups = [land[ivgtyp[land] == 15], land[(snow[land] > 0) & (ivgtyp[land] != 15)], np.flatnonzero(xice > 0),
              land[ivgtyp[land] == 13], land[(snow[land] == 0) & (ivgtyp[land] != 15)],
              np.flatnonzero((xland > 1.5) & (xice == 0))]
    shares = [count // 4, count // 8, count // 8, count // 16, count // 2 - count // 16]
    shares.append(count - sum(shares))
    picked = []
    for group, share in zip(groups, shares):
        picked += list(group[np.linspace(0, len(group) - 1, min(share, len(group))).astype(int)]) if len(group) else []
    rest = np.setdiff1d(np.arange(xland.size), picked)
    picked += list(rest[:count - len(picked)])
    return np.sort(np.unique(picked))[:count]


class Case:
    """The pools of one case, in MPAS's Fortran dimension order (fields (k, cell), lower bounds 1)."""

    def __init__(self, path, cells, seed=0, urban=False, tree="mpas-v842", rain_scale=1.0):
        self.tree = tree
        import netCDF4
        self.d = netCDF4.Dataset(path)
        self.cells = np.asarray(cells)
        self.n = self.cells.size
        self.nz = self.d.dimensions["nVertLevels"].size
        self.rng = np.random.default_rng(seed)
        self.host = {}
        self.urban = urban
        self.rain_scale = rain_scale

    def _file(self, name):
        v = self.d.variables.get(name)
        if v is None:
            return None
        a = np.asarray(v[:])
        if v.dimensions[0] == "Time":
            a = a[0]
        a = a[self.cells]
        if name == "ivgtyp" and self.urban:
            # x1.2562 (480 km) has no urban cell: every eighth snow-free, ice-free land cell becomes one
            # (MODIS's urban category 13), so the urban branches run
            xland = np.asarray(self.d.variables["xland"][0])[self.cells]
            plain = np.flatnonzero((xland < 1.5) & (a != 15))
            a = a.copy()
            a[plain[::8]] = 13
        return np.asfortranarray(a if a.ndim == 1 else a.T)

    def _drawn(self, field, rank):
        n, nz, rng = self.n, self.nz, self.rng
        f = np.float32
        if rank >= 2:
            sizes = {"tsnoxy": 3, "snicexy": 3, "snliqxy": 3, "zsnsoxy": 7}
            if field in sizes:
                return np.zeros((sizes[field], n), f)
            if field == "theta_m":
                return f(285) + rng.uniform(0, 15, (nz, n)).astype(f)
            if field == "exner":
                return rng.uniform(0.95, 1.0, (nz, n)).astype(f)
            if field == "pressure_base":
                return np.linspace(1e5, 1e4, nz, dtype=f)[:, None] * np.ones((1, n), f)
            if field == "pressure_p":
                return rng.uniform(-300, 300, (nz, n)).astype(f)
            if field in ("uReconstructZonal", "uReconstructMeridional"):
                return rng.uniform(-12, 12, (nz, n)).astype(f)
            if field == "scalars":
                return self._file("qv")[None]
            raise KeyError(field)
        wet = rng.uniform(0, 1, n)
        drawn = dict(coszr=rng.uniform(0, 1, n), glw=rng.uniform(180, 420, n), gsw=rng.uniform(0, 900, n),
                     sfc_albedo=rng.uniform(0.08, 0.8, n), swddir=rng.uniform(0, 600, n), swddif=rng.uniform(0, 250, n),
                     sr=rng.uniform(0, 1, n), raincv=rng.uniform(0, 1.5, n) * (wet > .8),
                     rainncv=rng.uniform(0, 3, n) * (wet > .6), snowncv=rng.uniform(0, 1, n) * (wet > .85),
                     graupelncv=rng.uniform(0, .2, n) * (wet > .95), sfc_emiss=rng.uniform(.9, 1, n),
                     qsfc=rng.uniform(.001, .02, n), z0=rng.uniform(.01, 1, n), znt=rng.uniform(.01, 1, n),
                     lai=rng.uniform(0, 5, n))
        drawn["raincv"] = drawn["raincv"] * self.rain_scale
        drawn["rainncv"] = drawn["rainncv"] * self.rain_scale
        if field in drawn:
            return drawn[field].astype(f)
        return np.zeros(n, np.int32 if field == "isnowxy" else f)

    def get(self, pool, field):
        """The pool field (the init file's where it has it, drawn otherwise), held so writes persist."""
        from woof_noahmp_v5 import noahmp_v842
        key = (pool, field)
        if key not in self.host:
            row = next(r for r in noahmp_v842.glue_table(self.tree)["pools"].values()
                       if r["pool"] == pool and r["field"] == field)
            a = None if pool in ("diag_physics", "diag_physics_noahmp", "output_noahmp", "diag", "state") \
                else self._file(field)
            if a is None:
                a = self._drawn(field, row["rank"] + (1 if row["component"] else 0))
            self.host[key] = np.asfortranarray(a.astype(np.int32 if row["kind"] == "i" else np.float32))
        return self.host[key]


def run(path, capture, *, cells=64, steps=3, seed=0, options=None, dt=300.0, urban=False, tree="mpas-v842",
        rain_scale=1.0, corrections=()):
    """The port on the case, capturing every call to ``capture``; returns the stop words of the last step."""
    os.environ["WOOF_NOAHMP_V5_CAPTURE"] = str(capture)
    import woof  # noqa: F401  (installs the array backend before cupy)
    import cupy as cp
    from woof_noahmp_v5 import noahmp_v842 as port
    d0 = __import__("netCDF4").Dataset(path)
    case = Case(path, choose_cells(d0, cells), seed, urban=urban, tree=tree, rain_scale=rain_scale)
    opts = dict(DEFAULT_OPTIONS, **(options or {}))
    configs = {f"config_noahmp_iopt_{k}": v for k, v in opts.items()}
    configs.update(config_do_restart=False, config_urban_physics=bool(urban), config_microp_scheme="mp_thompson",
                   config_convection_scheme="cu_ntiedtke", __index_qv=1)
    dims = dict(nCellsSolve=case.n, nVertLevels=case.nz, nSoilLevels=4, nSnowLevels=3,
                nSoilComps=case.d.dimensions["nSoilComps"].size if "nSoilComps" in case.d.dimensions else 0)
    mminlu = b"".join(x for x in case.d.variables["mminlu"][:].tolist() if x).decode().strip()
    calendar = dict(year=2026, month=12, day=20, curr_julday=np.float32(353.0))
    state = port.init_lsm_noahmp(case.get, configs, dims=dims, llanduse=mminlu, dt=np.float32(dt),
                                 calendar=calendar, xice_threshold=np.float32(0.02), cp=cp, tree=tree,
                                 corrections=tuple(corrections))
    fields = port._pool_fields(case.get, configs, entries=("lsm_noahmp_frommpas", "lsm_noahmp_tompas"), tree=tree)
    device = {k: cp.asarray(v) for k, v in fields.items()}
    stops = None
    for step in range(1, steps + 1):
        values = port._glue_values(configs, xice_threshold=0.02,
                                   calendar=dict(calendar, curr_julday=np.float32(353.0 + step * dt / 86400.0)),
                                   itimestep=step, dt=dt, index_qv=1, nsoilcomps=dims["nSoilComps"])
        hydro = None
        if tree in port.HYDRO_TREES:
            # the routing's ponded head for this step (mm; zero on about half the cells), and fresh output planes
            rng = np.random.default_rng(seed + 1000 + step)
            head = np.where(rng.uniform(size=case.n) < 0.5, 0.0, rng.uniform(0.0, 40.0, case.n)).astype(np.float32)
            hydro = {"sfcheadrt": cp.asarray(head)}
            hydro.update({name: cp.zeros(case.n, cp.float32) for name in port.HYDRO_OUT})
        stops = port.driver_lsm_noahmp(state, device, values, hydro=hydro)
        # the next step's atmosphere and fluxes, as MPAS's other schemes would leave them
        for ident, a in device.items():
            row = port.glue_table(tree)["pools"][ident]
            if row["pool"] in ("diag", "state") or row["field"] in ("coszr", "glw", "gsw", "swddir", "swddif", "sr",
                                                                    "raincv", "rainncv", "snowncv", "graupelncv"):
                fresh = case._drawn(row["field"], a.ndim + (1 if row["component"] else 0))
                a[...] = cp.asarray(fresh[0] if row["component"] else fresh)
    return None if stops is None else cp.asnumpy(stops)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("init", type=Path)
    ap.add_argument("capture", type=Path)
    ap.add_argument("--cells", type=int, default=64)
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--option", action="append", default=[])
    ap.add_argument("--urban", action="store_true", help="config_urban_physics = true (sf_urban_physics = 1)")
    ap.add_argument("--tree", default="mpas-v842", help="the translation (woof_noahmp_v5.column.HEADERS)")
    ap.add_argument("--wrf-hydro", action="store_true",
                    help="the -DWRF_HYDRO translation, with a drawn ponded head (sfcheadrt) each step")
    ap.add_argument("--rain-scale", type=float, default=1.0,
                    help="scale the drawn convective and grid-scale rain (heavy inflow: 10 saturates iopt_runsrf = 8)")
    ap.add_argument("--correct", action="append", default=[],
                    help="a correct-mode finding to compile (woof_noahmp_v5.column.TEXT_CORRECTIONS: OB6, RP11, RP12)")
    a = ap.parse_args(argv)
    options = {k.replace("iopt_", ""): int(v) for k, v in (o.split("=") for o in a.option)}
    stops = run(a.init, a.capture, cells=a.cells, steps=a.steps, seed=a.seed, options=options,
                urban=a.urban, tree="mpas-v842-wrf-hydro" if a.wrf_hydro else a.tree, rain_scale=a.rain_scale,
                corrections=a.correct)
    print(f"{a.capture}: stops {int(stops.max()) if stops is not None else 0}")


if __name__ == "__main__":
    main()
