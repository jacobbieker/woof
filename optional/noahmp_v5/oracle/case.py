# WOOF-OPTIN: noahmp-v5
"""Noah-MP v5.0 grading cases: land columns of an MPAS mesh, forced step by step (UCAR's Noah-MP terms).

    python case.py ORACLE_DIR HARNESS INIT.nc OUT_DIR [--steps N] [--options k=v,...] [--dt S]

Builds a NoahmpIO state from the mesh's land cells (vegetation and soil classes, soil state, snow, skin and deep
soil temperature: what MPAS's noahmp_init copies), runs the Fortran oracle's NoahmpInitMain, then for each step
sets the forcing (lowest-level air from the init file, a solar cycle from the cell's position and the clock, rain
and snow on a fixed pattern) and runs one NoahmpDriverMain in the oracle and in the translated column, comparing
every NoahmpIO word.  Exit 1 on the first difference.
"""
from __future__ import annotations

import argparse
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dump  # noqa: E402

M = dump.Member
#: MPAS's Registry defaults (Registry_noahmp.xml)
DEFAULT_OPTIONS = dict(iopt_dveg=4, iopt_crs=1, iopt_btr=1, iopt_runsrf=3, iopt_runsub=3, iopt_sfc=1, iopt_frz=1,
                       iopt_inf=1, iopt_rad=3, iopt_alb=1, iopt_snf=1, iopt_tksno=1, iopt_tbot=2, iopt_stc=1,
                       iopt_gla=1, iopt_rsf=4, iopt_soil=1, iopt_pedo=1, iopt_crop=0, iopt_irr=0, iopt_irrm=0,
                       iopt_infdv=1, iopt_tdrn=0)


def f32(x):
    return np.asarray(x, dtype=np.float32)


def i32(x):
    return np.asarray(x, dtype=np.int32)


def columns(init: Path, limit: int | None):
    import netCDF4
    d = netCDF4.Dataset(init)
    v = d.variables
    xland = np.asarray(v["xland"][0])
    land = np.flatnonzero(xland < 1.5)
    if limit:
        land = land[:: max(1, len(land) // limit)][:limit]
    col = {k: np.asarray(v[k][0])[land] for k in ("xland", "xice", "tmn", "skintemp", "snow", "snowh", "vegfra")}
    col.update({k: np.asarray(v[k][0])[land] for k in ("tslb", "smois", "sh2o", "dzs")})
    col.update({k: np.asarray(v[k][:])[land] for k in ("ivgtyp", "isltyp", "shdmax", "shdmin", "latCell",
                                                         "lonCell", "areaCell", "soilcl1", "soilcl2", "soilcl3",
                                                         "soilcl4", "soilcomp")})
    # a few warm vegetated columns become urban (MODIS class 13): the mesh is too coarse to have any
    urban = np.flatnonzero((col["ivgtyp"] != 15) & (np.asarray(v["skintemp"][0])[land] > 285.0))[::9][:12]
    col["ivgtyp"] = col["ivgtyp"].copy()
    col["ivgtyp"][urban] = 13
    theta = np.asarray(v["theta"][0])[land, 0]
    qv = np.asarray(v["qv"][0])[land, 0]
    rho = np.asarray(v["rho"][0])[land, 0]
    zgrid = np.asarray(v["zgrid"][:])[land, :2]
    mminlu = b"".join(np.asarray(v["mminlu"][:]).tolist()).decode().strip()
    d.close()
    # air at the lowest level: p from rho and theta (p = rho R theta_m (p/p0)^kappa)
    rd, cp, p0 = 287.0, 1004.5, 1.0e5
    kappa = rd / cp
    thm = theta * (1.0 + 1.61 * qv)
    p = (rho * rd * thm / p0 ** kappa) ** (1.0 / (1.0 - kappa))
    col["t_air"] = theta * (p / p0) ** kappa
    col["qv_air"] = qv
    col["p_air"] = p
    col["dz_air"] = zgrid[:, 1] - zgrid[:, 0]
    return land, col, mminlu


def overlay(col, mminlu, options, dt):
    n = len(col["xland"])
    nsoil, nsnow = 4, 3
    S = {}

    def put(name, kind, value, lb=None):
        value = np.asarray(value)
        S[name] = M(name, kind, lb or [1] * value.ndim, value)

    for k, val in (("its", 1), ("ite", n), ("kts", 1), ("kte", 2), ("nsoil", nsoil), ("nsnow", nsnow)):
        put(k, 0, i32(val))
    for k, val in options.items():
        put(k, 0, i32(val))
    S["llanduse"] = M("llanduse", 4, [], mminlu.ljust(256).encode())
    put("restart_flag", 3, i32(0))
    put("fndsnowh", 3, i32(1))
    put("dtbl", 1, f32(dt))
    put("soiltstep", 1, f32(0.0))
    put("sf_urban_physics", 0, i32(0))
    put("xice_threshold", 1, f32(0.5))
    put("dzs", 1, f32(col["dzs"][0]))
    for k, src in (("xland", "xland"), ("xice", "xice"), ("tmn", "tmn"), ("tsk", "skintemp"), ("snow", "snow"),
                   ("snowh", "snowh"), ("vegfra", "vegfra"), ("gvfmax", "shdmax"), ("xlat", "latCell"),
                   ("xlong", "lonCell"), ("areaxy", "areaCell")):
        put(k, 1, f32(col[src]))
    put("vegfra", 1, f32(col["vegfra"]))
    for k in ("tslb", "smois", "sh2o"):
        put(k, 1, f32(col[k]))
    put("ivgtyp", 0, i32(col["ivgtyp"]))
    put("isltyp", 0, i32(col["isltyp"]))
    # MPAS's noahmp_init copies these for iopt_soil > 1 (soil classes per layer, sand/clay/organic fractions)
    for k in ("soilcl1", "soilcl2", "soilcl3", "soilcl4"):
        put(k, 1, f32(col[k]))
    put("soilcomp", 1, f32(col["soilcomp"]))
    return S


def force(S, col, step, dt, start_hour=0.0, start_julian=354.0, rain_scale=1.0):
    n = len(col["xland"])
    S["itimestep"] = M("itimestep", 0, [], i32(step))
    hours = start_hour + (step - 1) * dt / 3600.0
    julian = start_julian + hours / 24.0
    S["julian"] = M("julian", 1, [], f32(julian))
    S["yr"] = M("yr", 0, [], i32(2026))
    S["month"] = M("month", 0, [], i32(12))
    S["day"] = M("day", 0, [], i32(int(julian) - 334 + 1))
    lat, lon = col["latCell"], col["lonCell"]
    decl = -23.44 * math.pi / 180 * math.cos(2 * math.pi * (julian + 10) / 365.0)
    hour_angle = (hours / 24.0 % 1.0) * 2 * math.pi + lon - math.pi
    cosz = np.sin(lat) * math.sin(decl) + np.cos(lat) * math.cos(decl) * np.cos(hour_angle)
    S["coszen"] = M("coszen", 1, [1], f32(cosz))
    S["swdown"] = M("swdown", 1, [1], f32(np.maximum(cosz, 0.0) * 950.0))
    S["glw"] = M("glw", 1, [1], f32(260.0 + 0.4 * (col["t_air"] - 250.0)))
    phase = (np.arange(n) * 7 + step * 3) % 11
    rain = np.where(phase < 3, 0.5 + 0.25 * phase, 0.0) * dt / 3600.0 * rain_scale      # mm per step
    cold = col["t_air"] < 273.15
    S["rainbl"] = M("rainbl", 1, [1], f32(rain))
    S["sr"] = M("sr", 1, [1], f32(np.where(cold, 1.0, 0.0)))
    for k in ("mp_rainc", "mp_shcv", "mp_graup", "mp_hail"):
        S[k] = M(k, 1, [1], f32(np.zeros(n)))
    S["mp_rainnc"] = M("mp_rainnc", 1, [1], f32(rain))
    S["mp_snow"] = M("mp_snow", 1, [1], f32(np.where(cold, rain, 0.0)))
    wiggle = 1.0 + 0.002 * math.sin(step)
    two = lambda x, y: np.stack([np.broadcast_to(x, (n,)), np.broadcast_to(y, (n,))], axis=1)  # noqa: E731
    p_top = col["p_air"] - 1.2 * 9.81 * col["dz_air"]
    t = col["t_air"] * wiggle
    for k, val in (("t_phy", two(t, t - 0.6)), ("qv_curr", two(col["qv_air"], col["qv_air"] * 0.95)),
                   ("p8w", two(col["p_air"], p_top)), ("dz8w", two(col["dz_air"], col["dz_air"] * 1.1)),
                   ("u_phy", two(4.0 + 3.0 * np.cos(lon), 5.0 + 3.0 * np.cos(lon))),
                   ("v_phy", two(2.0 * np.sin(lat), 2.5 * np.sin(lat)))):
        S[k] = M(k, 1, [1, 1], f32(val))
    return S


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("oracle_dir", type=Path)
    ap.add_argument("harness", type=Path)
    ap.add_argument("init", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--columns", type=int, default=0)
    ap.add_argument("--dt", type=float, default=600.0)
    ap.add_argument("--options", default="")
    ap.add_argument("--rain-scale", type=float, default=1.0,
                    help="scale the forcing's rain (heavy inflow: 10 drives iopt_runsrf = 8 past saturation)")
    a = ap.parse_args(argv)
    options = dict(DEFAULT_OPTIONS)
    for item in filter(None, a.options.split(",")):
        k, v = item.split("=")
        options[k if k.startswith("iopt_") else "iopt_" + k] = int(v)
    a.out.mkdir(parents=True, exist_ok=True)
    land, col, mminlu = columns(a.init, a.columns or None)
    S = overlay(col, mminlu, options, a.dt)
    dump.write(a.out / "overlay.dump", S)
    oracle = (a.oracle_dir / "nmp_oracle").resolve()
    run = lambda *args: subprocess.run([str(x) for x in args], cwd=a.oracle_dir, check=True)  # noqa: E731
    run(oracle, "init", (a.out / "overlay.dump").resolve(), (a.out / "state0.dump").resolve())
    state = dump.read(a.out / "state0.dump")
    total = zero_total = 0
    for step in range(1, a.steps + 1):
        force(state, col, step, a.dt, rain_scale=a.rain_scale)
        dump.write(a.out / f"in{step}.dump", state)
        run(oracle, "step", (a.out / f"in{step}.dump").resolve(), (a.out / f"fortran{step}.dump").resolve())
        h = subprocess.run([str(a.harness), str(a.out / f"in{step}.dump"), str(a.out / f"cuda{step}.dump")])
        fortran = dump.read(a.out / f"fortran{step}.dump")
        port = dump.read(a.out / f"cuda{step}.dump")
        result = dump.compare(fortran, port)
        zeros = dump.zero_signs(fortran, port)
        words = sum(np.asarray(m.value).size for m in fortran.values() if m.kind != 4)
        total += words
        zero_total += sum(zeros.values())
        print(f"step {step}: {len(result)} members differ of {len(fortran)}; {words} words; "
              f"{sum(zeros.values())} words differ only in the sign of zero {zeros}; harness exit {h.returncode}")
        if h.returncode:
            return 1
        for name, info in list(result.items())[:40]:
            print(f"   {name}: {info}")
        if result:
            return 1
        state = fortran
    print(f"all {a.steps} steps identical: {total} words ({zero_total} differ only in the sign of zero), "
          f"{len(land)} land columns, options {options}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
