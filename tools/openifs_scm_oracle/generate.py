"""Write the OpenIFS SCM oracle fixtures tests/data/openifs_scm_oracle/ from run_cases.sh's output.

Per case (BOMEX, TWPICE) one .npz of binary64 arrays, shape (record, level) or (record,), at the
SCM output records RECORDS (record k is written at 450 k seconds, after k + 1 physics calls), and
one manifest.json naming every array, its source variable, units, the oracle's provenance and the
sha256 of each .npz.  The .npz files are written byte-reproducibly (fixed zip times, sorted names),
so a rebuild on the same toolchain reproduces the recorded sha256.

  <work>/env/.pixi/envs/default/bin/python -I tools/openifs_scm_oracle/generate.py <work-dir>
"""
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

import netCDF4
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "tests" / "data" / "openifs_scm_oracle"
CASES = {"BOMEX": "bomex", "TWPICE": "twpice"}
RECORDS = [0, 1, 48]  # the first two records and 6 h

# progvar.nc: the column state.
STATE = {
    "pressure_f": "Pa", "pressure_h": "Pa", "height_f": "m", "t": "K", "q": "kg kg-1",
    "u": "m s-1", "v": "m s-1", "ql": "kg kg-1", "qi": "kg kg-1", "cloud_fraction": "1",
}
# diagvar2.nc extra_col_NN: IFS's LBUD23 budget (callpar.F90), each slot the time integral since the
# start of TSPHY * the process's tendency (K, kg kg-1, m s-1; flux slots kg m-2).
BUDGET = {
    1: ("budget_forcing_u", "m s-1", "tendency before physics (SCM prescribed forcing and relaxation)"),
    2: ("budget_forcing_v", "m s-1", "as slot 1"),
    3: ("budget_forcing_t", "K", "as slot 1"),
    4: ("budget_forcing_q", "kg kg-1", "as slot 1"),
    5: ("budget_radiation_t", "K", "radiation (heating at every step from the full-radiation fluxes)"),
    6: ("budget_vdif_u", "m s-1", "vertical diffusion with orographic blocking and turbulent form drag (vdfouter)"),
    7: ("budget_vdif_v", "m s-1", "as slot 6"),
    8: ("budget_vdif_t", "K", "as slot 6"),
    9: ("budget_vdif_q", "kg kg-1", "as slot 6"),
    10: ("budget_gwd_u", "m s-1", "subgrid orographic gravity-wave drag plus non-orographic GWD (WMS)"),
    11: ("budget_gwd_v", "m s-1", "as slot 10"),
    12: ("budget_gwd_t", "K", "non-orographic GWD heating plus orographic GW dissipation heating"),
    13: ("budget_convection_u", "m s-1", "convection (cumulus momentum transport)"),
    14: ("budget_convection_v", "m s-1", "as slot 13"),
    15: ("budget_convection_t", "K", "convection"),
    16: ("budget_convection_q", "kg kg-1", "convection"),
    17: ("budget_convection_rain_flux", "kg m-2", "convective rain flux at full levels"),
    18: ("budget_convection_snow_flux", "kg m-2", "convective snow flux at full levels"),
    19: ("budget_cloud_t", "K", "cloud scheme with saturation adjustments"),
    20: ("budget_cloud_q", "kg kg-1", "cloud scheme with saturation adjustments, methane oxidation and the negative-humidity fix"),
    21: ("budget_cloud_ql", "kg kg-1", "cloud scheme with saturation adjustment, plus vertical diffusion of liquid"),
    22: ("budget_cloud_qi", "kg kg-1", "cloud scheme with saturation adjustment, plus vertical diffusion of ice"),
    23: ("budget_cloud_rain_flux", "kg m-2", "large-scale rain flux at full levels"),
    24: ("budget_cloud_snow_flux", "kg m-2", "large-scale snow flux at full levels"),
}
# diagvar.nc: instantaneous physics tendencies (per second), half-level fluxes and surface values.
DIAG = {
    "tend_temp_p": "K s-1", "tend_wat_vap_p": "kg kg-1 s-1", "tend_u_wind_p": "m s-2",
    "tend_v_wind_p": "m s-2", "tend_cld_liq_p": "kg kg-1 s-1", "tend_cld_ice_p": "kg kg-1 s-1",
    "sw_rad_flux": "W m-2", "lw_rad_flux": "W m-2", "turb_flx_s": "W m-2", "turb_flx_wv": "kg m-2 s-1",
    "turb_flx_u": "N m-2", "turb_flx_v": "N m-2", "conv_flx_s": "W m-2", "conv_flx_wv": "kg m-2 s-1",
    "gwd_flx_u": "N m-2", "gwd_flx_v": "N m-2",
    "sfc_sen_flx": "W m-2", "sfc_lat_flx": "W m-2", "u_sfc_strss": "N m-2", "v_sfc_strss": "N m-2",
    "conv_rain": "kg m-2 s-1", "stra_rain": "kg m-2 s-1", "pbl_height": "m",
    "top_lwrad": "W m-2", "top_swrad": "W m-2", "sfc_swrad": "W m-2", "sfc_lwrad": "W m-2",
}


def npz_bytes(arrays):
    """A .npz with fixed zip times and sorted members: the same arrays give the same bytes."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name in sorted(arrays):
            member = io.BytesIO()
            np.lib.format.write_array(member, np.ascontiguousarray(arrays[name]), allow_pickle=False)
            info = zipfile.ZipInfo(name + ".npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            z.writestr(info, member.getvalue(), compresslevel=9)
    return buf.getvalue()


def take(var):
    a = np.asarray(var[:], dtype=np.float64)
    assert var.dtype == np.float64, "build.sh's binary64 writer patch is missing"
    return np.ascontiguousarray(a[RECORDS])


def main(work):
    rundir = Path(work).resolve() / "expt" / "scm_openifs" / "48r1" / "scm-projects" / "ref48r1"
    files, shas = {}, {}
    for case, stem in CASES.items():
        out = rundir / f"scmout_{case}_oracle_450s"
        prog = netCDF4.Dataset(out / "progvar.nc").variables
        diag = netCDF4.Dataset(out / "diagvar.nc").variables
        diag2 = netCDF4.Dataset(out / "diagvar2.nc").variables
        arrays = {"time_s": take(prog["time"])}
        arrays.update({name: take(prog[name]) for name in STATE})
        arrays.update({label: take(diag2[f"extra_col_{slot:02d}"]) for slot, (label, _, _) in BUDGET.items()})
        arrays.update({name: take(diag[name]) for name in DIAG})
        assert all(np.all(np.isfinite(a)) for a in arrays.values())
        blob = npz_bytes(arrays)
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / f"{stem}.npz").write_bytes(blob)
        files[case] = f"{stem}.npz"
        shas[f"{stem}.npz"] = hashlib.sha256(blob).hexdigest()
    manifest = {
        "oracle": "OpenIFS CY48R1.1 single-column model, MASTER_scm.DP (ecmwf-ifs/openifs tag "
                  "openifs-48r1.1_20261116, commit 91bac08fda7c75d984332f480a5f3babf5d47299, Apache-2.0); "
                  "netCDF writer patched to binary64, physics untouched; gfortran 13.4 -O2 (Bit), x86-64 "
                  "baseline, glibc libm, OpenMP 1 thread (tools/openifs_scm_oracle/build.sh)",
        "cases_source": {"url": "https://openifs.ecmwf.int/data/scm/48r1/scm_openifs_48r1.tar.gz",
                         "sha256": "e87502d6050509d8b88ce5c26c7490ead75ad118ca824ee18a04bc330ebe7ebd",
                         "redistributed": False},
        "run": {"timestep_s": 450.0, "duration": "h6", "levels": 137,
                "namelists": "the package's namelist.<CASE> unchanged (all physics on, LBUD23 budgets)",
                "records": RECORDS,
                "record_note": "record k is written at time_s = 450 k, after k + 1 physics calls (the budget slots at record 0 hold one call)"},
        "cases": files,
        "sha256": shas,
        "state": {name: {"source": f"progvar.nc:{name}", "units": u} for name, u in STATE.items()},
        "budget": {label: {"source": f"diagvar2.nc:extra_col_{slot:02d}", "units": u, "process": p,
                           "accumulated": "time integral since the start of TSPHY * tendency"}
                   for slot, (label, u, p) in BUDGET.items()},
        "diagnostics": {name: {"source": f"diagvar.nc:{name}", "units": u} for name, u in DIAG.items()},
        "levels": "index 0 is the model top (IFS ordering); *_h and flux arrays are on 138 half levels",
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    print(OUT)


if __name__ == "__main__":
    main(sys.argv[1])
