"""Record the ecRad 1.8.0 oracle fixtures (tests/data/ecrad_oracle) from the standalone driver.

Usage (after build.sh)::

    <scm-work>/env/.pixi/envs/default/bin/python -I tools/ecrad_oracle/generate.py <scm-work> <work-dir>

Columns: the six OpenIFS SCM states of tests/data/openifs_scm_oracle (BOMEX and TWPICE, records 0, 1
and 48; IFS L137), each in five cloud variants -- the SCM's own clouds, clear, a liquid layer, an ice
layer, and mixed (liquid, ice and a mixed-phase layer on top of the SCM's clouds).  Everything ecRad
needs that the SCM states do not carry (half-level temperature, ozone, well-mixed gases, effective radii,
overlap, inhomogeneity, surface, sun, seeds) is formed here and recorded as an input word.

Configurations, all with RRTMG-IFS gas optics unless named, SOCRATES liquid and Fu-IFS ice optics,
exponential-random overlap, aerosols off, binary64 output:

* ``mcica`` -- McICA longwave and shortwave (the IFS operational solver);
* ``tripleclouds`` -- Tripleclouds longwave and shortwave;
* ``spartacus`` -- SPARTACUS with 3D effects (recorded, not ported);
* ``ecckd_tripleclouds`` -- ecCKD gas optics with general cloud optics, Tripleclouds (recorded, not ported).

The gas and cloud optics ecRad saves before its solvers run (``radiative_properties.nc``) are the same
words for ``mcica`` and ``tripleclouds`` (checked here) and are kept in full for the ``FULL_OPTICS`` states
(ten columns), with a sha256 per column for every column.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import netCDF4
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SCM = ROOT / "tests" / "data" / "openifs_scm_oracle"
OUT = ROOT / "tests" / "data" / "ecrad_oracle"
TAG, COMMIT = "1.8.0", "16cdc96755b0c303b7fe8b76b647ee772314e4b6"

CASES = (("BOMEX", "bomex.npz"), ("TWPICE", "twpice.npz"))
VARIANTS = ("scm", "clear", "liquid", "ice", "mixed")
#: SCM states (case, record index) whose gas and cloud optics are kept in full.
FULL_OPTICS = (0, 5)
COS_SZA = (0.0, 0.08, 0.35, 0.62, 0.87, 1.0)
SOLAR_IRRADIANCE = 1361.0
WELL_MIXED = {"co2_vmr": 415.0e-6, "ch4_vmr": 1.9e-6, "n2o_vmr": 3.3e-7, "o2_vmr": 0.20946,
              "cfc11_vmr": 2.2e-10, "cfc12_vmr": 4.9e-10, "hcfc22_vmr": 2.5e-10, "ccl4_vmr": 7.8e-11}

COMMON = dict(
    do_sw=True, do_lw=True, do_sw_direct=True, do_clear=True, directory_name=None,
    liquid_model_name="SOCRATES", ice_model_name="Fu-IFS", overlap_scheme_name="Exp-Ran",
    cloud_fraction_threshold=1.0e-6, do_lw_aerosol_scattering=False, do_lw_cloud_scattering=True,
    cloud_inhom_decorr_scaling=0.5, use_beta_overlap=False, use_vectorizable_generator=False,
    do_save_radiative_properties=True, do_3d_effects=False, sw_entrapment_name="Explicit",
    iverbose=1, iverbosesetup=1, use_aerosols=False, do_save_spectral_flux=False,
    do_save_gpoint_flux=False, do_lw_derivatives=True, gas_model_name="RRTMG-IFS",
    use_general_cloud_optics=False, do_surface_sw_spectral_flux=False, do_fu_lw_ice_optics_bug=False,
    do_sw_delta_scaling_with_gases=False, do_canopy_fluxes_lw=False, do_canopy_fluxes_sw=False,
    do_nearest_spectral_sw_albedo=True, do_nearest_spectral_lw_emiss=True,
    do_weighted_surface_mapping=False,
)
SURFACE_MAP = ("sw_albedo_wavelength_bound(1:5) = 0.25e-6, 0.44e-6, 0.69e-6, 1.19e-6, 2.38e-6,\n"
               "i_sw_albedo_index(1:6) = 1,2,3,4,5,6,\n"
               "lw_emiss_wavelength_bound(1:2) = 8.0e-6, 13.0e-6,\n"
               "i_lw_emiss_index(1:3) = 1,2,1,\n")
CONFIGS = {
    "mcica": dict(sw_solver_name="McICA", lw_solver_name="McICA"),
    "tripleclouds": dict(sw_solver_name="Tripleclouds", lw_solver_name="Tripleclouds"),
    "spartacus": dict(sw_solver_name="SPARTACUS", lw_solver_name="SPARTACUS", do_3d_effects=True),
    "ecckd_tripleclouds": dict(sw_solver_name="Tripleclouds", lw_solver_name="Tripleclouds",
                               gas_model_name="ECCKD", use_general_cloud_optics=True,
                               do_cloud_aerosol_per_sw_g_point=True, do_cloud_aerosol_per_lw_g_point=True,
                               do_nearest_spectral_lw_emiss=False),
}
PORTED = ("mcica", "tripleclouds")
DRIVER = dict(do_parallel=False, nblocksize=1000, iverbose=1, istartcol=0, iendcol=0, nrepeat=1,
              do_save_net_fluxes=False, do_write_double_precision=True)
INPUT_ATTRS = {
    "pressure_hl": "Pa", "temperature_hl": "K", "q": "kg kg-1", "o3_mmr": "kg kg-1",
    "cloud_fraction": "1", "q_liquid": "kg kg-1 (grid-box mean)", "q_ice": "kg kg-1 (grid-box mean)",
    "re_liquid": "m", "re_ice": "m", "overlap_param": "1 (between adjacent full levels)",
    "fractional_std": "1", "inv_cloud_effective_size": "m-1", "skin_temperature": "K",
    "cos_solar_zenith_angle": "1", "sw_albedo": "1 (6 bands)", "sw_albedo_direct": "1 (6 bands)",
    "lw_emissivity": "1 (2 bands)", "iseed": "McICA seed",
}


def _nml_value(v):
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, str):
        return f'"{v}"'
    return repr(v)


def _namelist(cfg: dict, data_dir: Path) -> str:
    rad = {**COMMON, **cfg, "directory_name": str(data_dir)}
    lines = ["&radiation_driver"] + [f"{k} = {_nml_value(v)}," for k, v in DRIVER.items()] + ["/", "&radiation"]
    lines += [f"{k} = {_nml_value(v)}," for k, v in rad.items()]
    return "\n".join(lines) + "\n" + SURFACE_MAP + "/\n"


def _half_level_temperature(t, pf, ph):
    """Full-level temperature interpolated to half levels linearly in ln p (top: the top full level;
    surface: extrapolated from the lowest two full levels)."""
    lpf = np.log(pf)
    lph = np.concatenate(([-np.inf], np.log(ph[1:])))  # the top half level (0 Pa) is never used
    th = np.empty(ph.size)
    th[0] = t[0]
    w = (lph[1:-1] - lpf[:-1]) / (lpf[1:] - lpf[:-1])
    th[1:-1] = t[:-1] + (t[1:] - t[:-1]) * w
    th[-1] = t[-1] + (t[-1] - t[-2]) * (lph[-1] - lpf[-1]) / (lpf[-1] - lpf[-2])
    return th


def _ozone(pf):
    return 8.0e-6 * np.exp(-np.log(pf / 1000.0) ** 2 / (2.0 * 1.2 ** 2)) + 3.0e-8


def columns():
    """Every input column, in order state-major (6 states x 5 variants)."""
    cols = []
    for case, name in CASES:
        with np.load(SCM / name, allow_pickle=False) as d:
            s = {k: d[k] for k in ("t", "q", "ql", "qi", "cloud_fraction", "pressure_f", "pressure_h",
                                   "height_f")}
        for r in range(s["t"].shape[0]):
            base = {k: v[r].astype(np.float64) for k, v in s.items()}
            for variant in VARIANTS:
                cols.append((case, r, variant, base))
    return cols


def column_inputs(idx, case, r, variant, b):
    pf, ph, t = b["pressure_f"], b["pressure_h"], b["t"]
    nlev = pf.size
    cf = np.zeros(nlev)
    ql = np.zeros(nlev)
    qi = np.zeros(nlev)
    liq = (pf > 85000.0) & (pf < 95000.0)
    ice = (pf > 20000.0) & (pf < 35000.0)
    mix = (pf > 50000.0) & (pf < 60000.0)
    if variant == "scm":
        cf, ql, qi = b["cloud_fraction"].copy(), b["ql"].copy(), b["qi"].copy()
    elif variant == "liquid":
        cf[liq], ql[liq] = 0.7, 2.5e-4
    elif variant == "ice":
        cf[ice], qi[ice] = 0.5, 3.0e-5
    elif variant == "mixed":
        cf[liq], ql[liq] = 0.7, 2.5e-4
        cf[ice], qi[ice] = 0.5, 3.0e-5
        cf[mix], ql[mix], qi[mix] = 0.9, 1.0e-4, 5.0e-5
        cf = np.maximum(cf, b["cloud_fraction"])
        ql = ql + b["ql"]
        qi = qi + b["qi"]
    cf = np.clip(cf, 0.0, 1.0)
    ql = np.maximum(ql, 0.0)
    qi = np.maximum(qi, 0.0)
    th = _half_level_temperature(t, pf, ph)
    z = b["height_f"]
    a = (0.06, 0.2, 0.55)[idx % 3]
    albedo = a * (0.8 + 0.08 * np.arange(6))
    emiss = np.array([0.98, 0.96]) - 0.01 * (idx % 3)
    return {
        "pressure_hl": ph, "temperature_hl": th, "q": np.maximum(b["q"], 0.0), "o3_mmr": _ozone(pf),
        "cloud_fraction": cf, "q_liquid": ql, "q_ice": qi,
        "re_liquid": np.full(nlev, 6.0e-6 + 2.0e-6 * (idx % 6)),
        "re_ice": np.full(nlev, 20.0e-6 + 15.0e-6 * (idx % 5)),
        "overlap_param": np.exp(-(z[:-1] - z[1:]) / 2000.0),
        "fractional_std": np.full(nlev, 0.75 + 0.1 * (idx % 4)),
        "inv_cloud_effective_size": np.where(cf > 0.0, 1.0 / 2000.0, 0.0),
        "skin_temperature": np.float64(th[-1] + 0.5),
        "cos_solar_zenith_angle": np.float64(COS_SZA[(idx * 7) % 6]),
        "sw_albedo": albedo, "sw_albedo_direct": 0.9 * albedo, "lw_emissivity": emiss,
        "iseed": np.float64(idx * 7919 + 1),
    }


def stack(cols):
    ins = [column_inputs(i, *c) for i, c in enumerate(cols)]
    return {k: np.stack([c[k] for c in ins]) for k in ins[0]}


def write_input(path: Path, inp: dict):
    ncol, nlev = inp["q"].shape
    with netCDF4.Dataset(path, "w") as f:
        f.createDimension("column", ncol)
        f.createDimension("level", nlev)
        f.createDimension("half_level", nlev + 1)
        f.createDimension("level_interface", nlev - 1)
        f.createDimension("sw_albedo_band", 6)
        f.createDimension("lw_emissivity_band", 2)
        dims = {1: ("column",), 137: ("column", "level"), 138: ("column", "half_level"),
                136: ("column", "level_interface")}
        for k, v in inp.items():
            if k in ("sw_albedo", "sw_albedo_direct"):
                d = ("column", "sw_albedo_band")
            elif k == "lw_emissivity":
                d = ("column", "lw_emissivity_band")
            else:
                d = dims[1 if v.ndim == 1 else v.shape[1]]
            f.createVariable(k, "f8", d)[:] = v
        f.createVariable("solar_irradiance", "f8", ())[...] = SOLAR_IRRADIANCE
        for k, v in WELL_MIXED.items():
            f.createVariable(k, "f8", ())[...] = v


def _read(path: Path, skip=()):
    out = {}
    with netCDF4.Dataset(path) as f:
        for k, v in f.variables.items():
            if k in skip:
                continue
            a = np.asarray(v[:])
            if a.dtype.kind == "f":
                assert a.dtype == np.float64, (path, k, a.dtype)
            out[k] = np.ascontiguousarray(a)
    return out


def run(work: Path, ecrad: Path, env_lib: Path, inp_nc: Path, name: str):
    d = work / "runs" / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.nam").write_text(_namelist(CONFIGS[name], ecrad.parents[1] / "data"))
    envv = {**os.environ, "LD_LIBRARY_PATH": str(env_lib), "OMP_NUM_THREADS": "1"}
    log = subprocess.run([str(ecrad), "config.nam", str(inp_nc), "output.nc"], cwd=d, env=envv,
                         capture_output=True, text=True)
    (d / "log.txt").write_text(log.stdout + log.stderr)
    if log.returncode != 0 or not (d / "output.nc").exists():
        sys.exit(f"ecrad {name} failed:\n{log.stdout[-3000:]}\n{log.stderr[-3000:]}")
    return d


def _sha(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def main(scm_work: str, work: str):
    scm_work, work = Path(scm_work).resolve(), Path(work).resolve()
    ecrad = work / "ecrad" / "bin" / "ecrad"
    env_lib = scm_work / "env" / ".pixi" / "envs" / "default" / "lib"
    head = subprocess.run(["git", "-C", str(ecrad.parents[1]), "rev-parse", "HEAD"], capture_output=True,
                          text=True, check=True).stdout.strip()
    assert head == COMMIT, head
    cols = columns()
    inp = stack(cols)
    work.mkdir(parents=True, exist_ok=True)
    inp_nc = work / "input.nc"
    write_input(inp_nc, inp)
    OUT.mkdir(parents=True, exist_ok=True)
    arrays = {"inputs.npz": {**{f"in_{k}": v for k, v in inp.items()},
                             "in_solar_irradiance": np.array([SOLAR_IRRADIANCE]),
                             **{f"in_{k}": np.array([v]) for k, v in WELL_MIXED.items()}}}
    echo = set(_read(inp_nc)) | {"solar_irradiance"}
    optics = {}
    for name in CONFIGS:
        d = run(work, ecrad, env_lib, inp_nc, name)
        arrays[f"{name}.npz"] = {f"out_{k}": v for k, v in _read(d / "output.nc", skip=echo).items()}
        if name in PORTED:
            optics[name] = _read(d / "radiative_properties.nc")
    a, b = optics["mcica"], optics["tripleclouds"]
    assert a.keys() == b.keys() and all(np.array_equal(a[k].view(np.uint8), b[k].view(np.uint8)) for k in a)
    ncol = inp["q"].shape[0]
    keep = np.array([s * len(VARIANTS) + v for s in FULL_OPTICS for v in range(len(VARIANTS))])
    prop_sha, full = {}, {"columns": keep}
    for k, v in a.items():
        if k in inp and v.shape == inp[k].shape and np.array_equal(v.view(np.uint64), inp[k].view(np.uint64)):
            continue  # an echo of the input
        assert v.ndim >= 2 and v.shape[0] == ncol, (k, v.shape)
        prop_sha[k] = [_sha(v[c]) for c in range(ncol)]
        full[f"opt_{k}"] = v[keep]
    arrays["optics.npz"] = full
    sha = {}
    for fname, arrs in arrays.items():
        np.savez_compressed(OUT / fname, **arrs)
        sha[fname] = hashlib.sha256((OUT / fname).read_bytes()).hexdigest()
    manifest = {
        "oracle": (f"ecRad {TAG} (github.com/ecmwf-ifs/ecrad, commit {COMMIT}, Apache-2.0, ECMWF; "
                   "ifsrrtm and RADRRTM/RADSRTM: AER RRTMG, BSD-3) standalone driver bin/ecrad, unmodified; "
                   "gfortran 13.4 -O2, x86-64 baseline, OpenMP off, glibc libm (tools/ecrad_oracle/build.sh)"),
        "layout": "arrays are (column, ...); level index 0 is the model top; optics arrays are (column, level, "
                  "g-point or band) as ecRad saves them (radiative_properties.nc, transposed)",
        "columns": [{"case": c, "record": r, "variant": v} for c, r, v, _ in cols],
        "variants": {
            "scm": "the SCM state's own cloud fraction, liquid and ice",
            "clear": "no cloud",
            "liquid": "cloud fraction 0.7, liquid 2.5e-4 kg/kg between 850 and 950 hPa",
            "ice": "cloud fraction 0.5, ice 3e-5 kg/kg between 200 and 350 hPa",
            "mixed": "liquid and ice layers, plus 0.9 / 1e-4 / 5e-5 between 500 and 600 hPa, over the SCM's clouds",
        },
        "input_units": INPUT_ATTRS,
        "well_mixed_vmr": WELL_MIXED,
        "solar_irradiance": SOLAR_IRRADIANCE,
        "configs": {k: {**COMMON, **v, "directory_name": "<ecrad>/data"} for k, v in CONFIGS.items()},
        "surface_mapping": SURFACE_MAP.strip().splitlines(),
        "driver": DRIVER,
        "ported": list(PORTED),
        "optics": {"identical_for": list(PORTED), "full_columns": keep.tolist(),
                   "sha256_per_column": prop_sha},
        "sha256": sha,
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    for k, v in sha.items():
        print(k, (OUT / k).stat().st_size, v)


if __name__ == "__main__":
    main(*sys.argv[1:3])
