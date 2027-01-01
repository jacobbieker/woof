"""SCM inputs and namelists for the IFS vertical-diffusion oracle (tools/ifs_vdf_oracle/run_cases.sh).

    python -I tools/ifs_vdf_oracle/cases.py <scm_openifs/48r1 dir> <out dir>

Every case uses the IFS flux boundary condition (NAM1C LSFCFLX = T: sensible and latent heat flux from
the input file, W m-2, positive downward).  Writes <out>/cases.txt: name, scm_in, namelist, levels, length.

* BOMEX, TWPICE, DYCOMS: the package's inputs and namelists (48r1), LSFCFLX switched on.  TWPICE's file
  has zero fluxes, so its copy gets -20 / -120 W m-2 (an ocean pair).
* Constructed from BOMEX's file layout (no large-scale advection, geostrophic wind, radiation and the
  rest of the physics as the package has them):
  STABLE (GABLS1-like: 265 K to 100 m then 10 K/km, 8 m/s, 73N, land, surface cooling 20 W m-2), L91;
  DRYCBL (dry convective: 250/30 W m-2 up, 800 m mixed layer, land, 50 m subgrid orography), L91;
  MOISTCBL (cumulus-topped: 120/400 W m-2 up, moist 600 m layer, land, 150 m orography), L137;
  WINDY (near neutral, 20 m/s over the sea, 5/60 W m-2 up), L91;
  NIGHT (stable, 10 m/s, land, 200 m orography, cooling 30 W m-2), L137.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import netCDF4
import numpy as np

RD, RCPD, G = 287.0597, 1004.709, 9.80665


def ab(ver: Path, nlev: int):
    txt = (ver / "scm-ancillary" / f"vtable_L{nlev}").read_text()
    a_txt, b_txt = txt.split("DVBH(0)=")
    num = re.compile(r"[-+]?\d+\.\d*(?:[eE][-+]?\d+)?|[-+]?\d+\.")
    a = np.array([float(x) for x in num.findall(a_txt.split("DVALH(0)=")[1])])
    b = np.array([float(x) for x in num.findall(b_txt)])
    assert a.size == b.size == nlev + 1, (a.size, b.size)
    return a, b


def column(a, b, ps, theta_of_z, q_of_z):
    ph = a + b * ps
    pf = 0.5 * (ph[:-1] + ph[1:])
    z = 44330.8 * (1 - (pf / 101325.0) ** 0.190263)
    for _ in range(6):
        th = theta_of_z(z)
        q = q_of_z(z)
        t = th * (pf / 1e5) ** (RD / RCPD)
        tv = t * (1 + 0.608 * q)
        zh = np.zeros(ph.size)
        for k in range(ph.size - 2, -1, -1):
            lo = ph[k] if ph[k] > 0 else 1.0
            zh[k] = zh[k + 1] + RD * tv[k] / G * np.log(ph[k + 1] / lo)
        zn = 0.5 * (zh[:-1] + zh[1:])
        zn[0] = zh[1] + RD * tv[0] / G * np.log(2.0)
        z = zn
    return t, q, z


def piecewise(z, z0, v0, lapse):
    return np.where(z < z0, v0, v0 + lapse * (z - z0))


CONSTRUCTED = {
    # name: levels, lat, lsm, z0m, z0h, sdor, ps, tskin, shf, lhf, ug, vg, theta(z), q(z)
    "STABLE": (91, 73.0, 1.0, 0.1, 0.01, 0.0, 100000.0, 263.5, 20.0, 0.0, 8.0, 0.0,
               lambda z: piecewise(z, 100.0, 265.0, 0.01), lambda z: np.full_like(z, 5e-4) * np.exp(-z / 4000)),
    "DRYCBL": (91, 36.0, 1.0, 0.05, 0.005, 50.0, 97000.0, 306.0, -250.0, -30.0, 3.0, 0.0,
               lambda z: piecewise(z, 800.0, 300.0, 0.006), lambda z: np.where(z < 800, 4e-3, 4e-3 * np.exp(-(z - 800) / 1500))),
    "MOISTCBL": (137, 36.6, 1.0, 0.15, 0.015, 150.0, 97000.0, 303.0, -120.0, -400.0, 5.0, -2.0,
                 lambda z: piecewise(z, 600.0, 301.0, 0.004), lambda z: np.maximum(np.where(z < 600, 0.015, 0.015 - 4e-6 * (z - 600)), 2e-5 * np.exp(-z / 8000))),
    "WINDY": (91, 55.0, 0.0, 0.0002, 0.00002, 0.0, 100500.0, 283.0, -5.0, -60.0, 20.0, 0.0,
              lambda z: piecewise(z, 300.0, 283.0, 0.004), lambda z: np.where(z < 300, 6e-3, 6e-3 * np.exp(-(z - 300) / 2500))),
    "NIGHT": (137, 47.0, 1.0, 0.3, 0.03, 200.0, 96000.0, 278.0, 30.0, 5.0, 10.0, 2.0,
              lambda z: piecewise(z, 50.0, 280.0, 0.007), lambda z: np.where(z < 50, 4e-3, 4e-3 * np.exp(-(z - 50) / 3000))),
}


def set_flags(text: str, **flags) -> str:
    for k, v in flags.items():
        text, n = re.subn(rf"(?m)^(\s*{k}\s*=\s*)[^,!]*,", rf"\g<1>{v},", text)
        assert n == 1, k
    return text


def constructed(ver: Path, out: Path, name: str, spec) -> Path:
    nlev, lat, lsm, z0m, z0h, sdor, ps, tskin, shf, lhf, ug, vg, th, qf = spec
    a, b = ab(ver, nlev)
    t, q, z = column(a, b, ps, th, qf)
    src = netCDF4.Dataset(ver / "scm-cases" / "BOMEX" / "scm_in.BOMEX_137.nc")
    # above 200 hPa: BOMEX's temperatures (in log p) and a dry stratosphere
    a137, b137 = ab(ver, 137)
    ph137 = a137 + b137 * float(src["ps"][0])
    lp137 = np.log(0.5 * (ph137[:-1] + ph137[1:]))
    pf = 0.5 * ((a + b * ps)[:-1] + (a + b * ps)[1:])
    upper = pf < 20000.0
    t = np.where(upper, np.interp(np.log(pf), lp137, np.asarray(src["t"][0], np.float64)), t)
    q = np.where(upper, np.minimum(q, 3e-6), q)
    path = out / f"scm_in.{name}_{nlev}.nc"
    dst = netCDF4.Dataset(path, "w", format=src.file_format)
    sizes = {"nlev": nlev, "nlevp1": nlev + 1}
    for d in src.dimensions.values():
        dst.createDimension(d.name, None if d.isunlimited() else sizes.get(d.name, d.size))
    ntime = src.dimensions["time"].size
    for v in src.variables.values():
        w = dst.createVariable(v.name, v.dtype, v.dimensions)
        w.setncatts({k: v.getncattr(k) for k in v.ncattrs()})
        shape = tuple(ntime if d == "time" else dst.dimensions[d].size for d in v.dimensions)
        if v.name in ("nlev", "nlevp1"):
            w[:] = np.arange(1, shape[0] + 1)
            continue
        if "nlev" in v.dimensions or "nlevp1" in v.dimensions:
            prof = {"t": t, "q": q, "u": np.full(nlev, ug), "v": np.full(nlev, vg), "ug": np.full(nlev, ug),
                    "vg": np.full(nlev, vg)}.get(v.name)
            w[:] = np.zeros(shape) if prof is None else np.broadcast_to(prof, shape)
            continue
        val = src.variables[v.name][:]
        rep = {"lat": lat, "ps": ps, "lsm": lsm, "mom_rough": z0m, "heat_rough": z0h, "sdor": sdor,
               "t_skin": tskin, "open_sst": tskin, "sfc_sens_flx": shf, "sfc_lat_flx": lhf}
        if v.name in rep:
            val = np.full(shape, rep[v.name])
        elif v.name == "t_soil":
            val = np.full(shape, tskin)
        elif v.name in ("high_veg_cover", "low_veg_cover") and lsm > 0:
            val = np.full(shape, 0.3 if v.name == "low_veg_cover" else 0.2)
        elif v.name in ("high_veg_type", "low_veg_type") and lsm > 0:
            val = np.full(shape, 3.0 if v.name == "high_veg_type" else 2.0)
        elif v.name == "q_soil" and lsm > 0:
            val = np.full(shape, 0.25)
        w[:] = val
    dst.createVariable("sdfor", "f4", ("time",))[:] = np.full(ntime, sdor)
    dst.close()
    src.close()
    return path


def main(ver: str, out: str) -> None:
    ver_p, out_p = Path(ver), Path(out)
    out_p.mkdir(parents=True, exist_ok=True)
    rows = []
    for case in ("BOMEX", "TWPICE", "DYCOMS"):
        nam = (ver_p / "scm-cases" / case / f"namelist.{case}").read_text()
        nam = set_flags(nam, LSFCFLX="True")
        (out_p / f"namelist.{case}").write_text(nam)
        sin = ver_p / "scm-cases" / case / f"scm_in.{case}_137.nc"
        if case == "TWPICE":
            tmp = out_p / sin.name
            tmp.write_bytes(sin.read_bytes())
            with netCDF4.Dataset(tmp, "a") as d:
                d["sfc_sens_flx"][:] = -20.0
                d["sfc_lat_flx"][:] = -120.0
            sin = tmp
        rows.append(f"{case} {sin} {out_p / f'namelist.{case}'} 137 h6")
    base = (ver_p / "scm-cases" / "BOMEX" / "namelist.BOMEX").read_text()
    for name, spec in CONSTRUCTED.items():
        nam = set_flags(base, LSFCFLX="True", LVERVEL="False", LWADV="False", LTADV="False",
                        LQADV="False", LUVADV="False", LUGVG="True")
        nam = re.sub(r"CSIMID\s*=\s*'[^']*'", f"CSIMID = '{name}'", nam)
        (out_p / f"namelist.{name}").write_text(nam)
        path = constructed(ver_p, out_p, name, spec)
        rows.append(f"{name} {path} {out_p / f'namelist.{name}'} {spec[0]} h6")
    (out_p / "cases.txt").write_text("\n".join(rows) + "\n")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
