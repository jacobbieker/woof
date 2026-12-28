"""Write ``woof/data/icechunk_names.json``: the ERA5-style names of the Icechunk history store.

The convention is planetary-datasets' (``planetary_datasets/common/naming.py``, ARCO-ERA5's
names): a variable is named for what it is, in lower snake case, a single-level field's
height leading (``2m_temperature``, ``10m_u_component_of_wind``), a field on model levels
named for the quantity alone, its levels a dimension.  This script runs that module's own
rules over every WRF history field woof can write, so a woof store is named the way
planetary-datasets names the woof stores it holds (``store_names.json``,
``bkr/dmi/*_woof.icechunk``), and then lays ERA5's own names over the fields ERA5 has
(:data:`ERA5`).  Clashes are settled by that repository's rule: every clashing variable
keeps its snake-cased source name.  A field's conversion to ERA5's units (a terrain height
stored where ERA5 stores geopotential) is that module's ``unit_conversion``, applied by the
writer as CF ``scale_factor``/``add_offset`` attributes over the unchanged native values.

planetary-datasets is only read::

    python tools/icechunk_names.py --planetary-datasets ~/Development/planetary-datasets

The table is committed and reviewed; ``tests/test_icechunk_names.py`` checks it covers the
history schema, so a new WRF field fails there until it is named here.
"""

from __future__ import annotations

import argparse
import collections
import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "woof" / "data" / "icechunk_names.json"
SCHEMA = "woof.icechunk-names/v1"
#: planetary-datasets' woof stores, whose fixed names the WRF route reproduces.
PRECEDENT_STORE = "bkr/dmi/uk_woof.icechunk"

#: WRF fields ERA5 (or the convention's single-level height style) has a name for.
ERA5 = {
    "T2": "2m_temperature",
    "TH2": "2m_potential_temperature",
    "Q2": "2m_water_vapor_mixing_ratio",
    "U10": "10m_u_component_of_wind",
    "V10": "10m_v_component_of_wind",
    "WSPD10": "10m_wind_speed",
    "WSPD80": "80m_wind_speed",
    "PSFC": "surface_pressure",
    "TSK": "skin_temperature",
    "SST": "sea_surface_temperature",
    "PBLH": "boundary_layer_height",
    "UST": "friction_velocity",
    "ZNT": "forecast_surface_roughness",
    "ALBEDO": "surface_albedo",
    "CLDFRA": "fraction_of_cloud_cover",
    "LANDMASK": "land_sea_mask",
    "SNOW": "snow_water_equivalent",
    "SNOWH": "snow_depth",
    "U": "u_component_of_wind",
    "V": "v_component_of_wind",
    "W": "geometric_vertical_velocity",
    # WRF's T is theta - 300 K, not air temperature.
    "T": "perturbation_potential_temperature",
    "XLAT": "latitude",
    "XLONG": "longitude",
    "XLAT_U": "latitude_u",
    "XLONG_U": "longitude_u",
    "XLAT_V": "latitude_v",
    "XLONG_V": "longitude_v",
    # The description ("minutes since <start>") changes with every run.
    "XTIME": "xtime",
    "AFWA_MSLP": "mean_sea_level_pressure",
    "AFWA_TOTPRECIP": "total_precipitation",
    "AFWA_PWAT": "total_column_water_vapour",
    "AFWA_CAPE": "convective_available_potential_energy",
    "AFWA_CAPE_MU": "most_unstable_convective_available_potential_energy",
    "AFWA_CIN": "convective_inhibition",
    "AFWA_CIN_MU": "most_unstable_convective_inhibition",
    "AFWA_VIS": "visibility",
    "COMPOSITE_REFL_10CM": "composite_reflectivity",
}

#: Native WRF dimensions, renamed as planetary-datasets renames them (``store_dims.json``).
WRF_DIMENSIONS = (
    "west_east", "south_north", "west_east_stag", "south_north_stag",
    "bottom_top", "bottom_top_stag", "soil_layers_stag",
)

#: Hex (MPAS-named) history arrays: a name, or ``@WRF`` for the WRF field it is.
HEX = {
    "u_zonal": "u_component_of_wind",
    "v_meridional": "v_component_of_wind",
    "normal_u": "normal_component_of_wind",
    "w": "geometric_vertical_velocity",
    "rho": "dry_air_density",
    "theta": "potential_temperature",
    "pressure": "air_pressure",
    "surface_pressure": "surface_pressure",
    "psfc": "@PSFC",
    "t2": "@T2",
    "q2": "@Q2",
    "u10": "@U10",
    "v10": "@V10",
    "tsk": "@TSK",
    "sst": "@SST",
    "sstsk": "sea_surface_skin_temperature",
    "tmn": "@TMN",
    "smois": "@SMOIS",
    "tslb": "@TSLB",
    "hfx": "@HFX",
    "qfx": "@QFX",
    "lh": "@LH",
    "pblh": "@PBLH",
    "swdown": "@SWDOWN",
    "glw": "@GLW",
    "olr": "@OLR",
    "swddni": "@SWDDNI",
    "swddif": "@SWDDIF",
    "coszr": "@COSZEN",
    "swddir": "@SWDDIR",
    "swdownc": "@SWDOWNC",
    "xice": "sea_ice_cover",
    "snow": "@SNOW",
    "snowh": "@SNOWH",
    "ust": "@UST",
    "znt": "@ZNT",
    "snowc": "@SNOWC",
    "lai": "@LAI",
    "canwat": "@CANWAT",
    "grdflx": "@GRDFLX",
    "sfcrunoff": "@SFROFF",
    "udrunoff": "@UDROFF",
    "power": "@POWER",
    "thrust": "@THRUST",
    "rainc": "@RAINC",
    "tke": "@TKE",
    "refl10cm": "@REFL_10CM",
    "refl10cm_max": "@COMPOSITE_REFL_10CM",
    "cuprec": "convective_precipitation_rate",
    "dusfcg": "eastward_gravity_wave_surface_stress",
    "dvsfcg": "northward_gravity_wave_surface_stress",
    "dtaux3d": "eastward_wind_tendency_due_to_gravity_wave_drag",
    "dtauy3d": "northward_wind_tendency_due_to_gravity_wave_drag",
    "rubldiff": "eastward_wind_tendency_due_to_boundary_layer_mixing",
    "rvbldiff": "northward_wind_tendency_due_to_boundary_layer_mixing",
    "zgrid": "height_of_model_half_levels",
    "ter": "@HGT",
}
#: MPAS-A's own history names (a native ``history.*.nc``), which never share a frame with
#: the hex frame's names above they would clash with (``t2m`` is MPAS's ``t2``).
MPAS = {
    "t2m": "@T2",
    "th2m": "@TH2",
    "skintemp": "@TSK",
    "uReconstructZonal": "u_component_of_wind",
    "uReconstructMeridional": "v_component_of_wind",
    "u": "normal_component_of_wind",
    "relhum": "relative_humidity",
    "precipw": "total_column_water_vapour",
    "hpbl": "@PBLH",
    "mslp": "mean_sea_level_pressure",
    "xland": "@XLAND",
    "vegfra": "@VEGFRA",
    "sh2o": "@SH2O",
    "i_rainnc": "@I_RAINNC",
    "i_rainc": "@I_RAINC",
    "kpbl": "@KPBL",
    "gsw": "@GSW",
    "divergence": "divergence",
    "vorticity": "vorticity",
    "ke": "kinetic_energy",
}
#: Fields woof's wrfout writes outside the history schema, named as planetary-datasets did.
WRF_EXTRA = {"ITIMESTEP": "itimestep"}
#: WRF-Chem table diagnostics (woof/data/chem/diagnostics), in their native units.  The
#: 3-D PM fields are ug m-3 on model levels, so they do not take CAMS' single-level
#: kg m-3 ``particulate_matter_2.5um`` / ``particulate_matter_10um`` names.
CHEM = {"PM2_5_DRY": "dry_particulate_matter_2.5um_concentration",
        "PM10": "dry_particulate_matter_10um_concentration",
        "DUST_SFC": "near_surface_dust_concentration",
        "SMOKE_SFC": "near_surface_smoke_concentration",
        "SMOKE_COLUMN": "total_column_smoke"}

#: Units the hex history writes (woof.hex.drivers.run_cuda_v841_full_physics_x4); the
#: static terrain carries none, and is metres.
HEX_UNITS = {"ter": "m", "zgrid": "m", "theta": "K", "pressure": "Pa", "t2": "K"}

#: CF standard names a renamed field gains (WRF's winds are grid-relative).
STANDARD_NAMES = {
    "wrf": {"U": "x_wind", "V": "y_wind", "U10": "x_wind", "V10": "y_wind",
            "W": "upward_air_velocity", "HGT": "surface_geopotential",
            "AFWA_MSLP": "air_pressure_at_mean_sea_level"},
    "hex": {"u_zonal": "eastward_wind", "v_meridional": "northward_wind",
            "u10": "eastward_wind", "v10": "northward_wind",
            "uReconstructZonal": "eastward_wind", "uReconstructMeridional": "northward_wind",
            "w": "upward_air_velocity", "ter": "surface_geopotential"},
}


def _naming(path: Path):
    """planetary-datasets' naming module, imported from its file without writing there."""
    sys.dont_write_bytecode = True
    source = path / "planetary_datasets" / "common" / "naming.py"
    spec = importlib.util.spec_from_file_location("_pd_naming", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _wrf_fields() -> dict[str, tuple[str, str]]:
    from woof.io.wrf_output_schema import HISTORY_FIELDS_BY_NETCDF_NAME, REGISTRY_VAR_META

    fields = {k: (str(d or ""), str(u or "")) for k, (d, u) in REGISTRY_VAR_META.items()}
    for name, field in HISTORY_FIELDS_BY_NETCDF_NAME.items():
        fields[name] = (field.description or "", field.units or "")
    return fields


def _hex_species() -> dict[str, str]:
    """Hex scalar and accumulator name -> its WRF history name."""
    from woof.hex import species_row

    out = {}
    for row in species_row._ROWS.values():
        names = row.history_names() if callable(row.history_names) else row.history_names
        for name in names:
            out[name] = row.declaration(name).history_name
        accumulators = (row.surface_accumulators() if callable(row.surface_accumulators)
                        else row.surface_accumulators)
        for accumulator in accumulators:
            out[accumulator.name] = accumulator.history_name
    return out


def _settle_clashes(proposals: dict[str, str], N, precedent: dict[str, str]) -> dict[str, str]:
    """planetary-datasets' rule: every variable of a clash keeps its snake-cased name.

    Except the one planetary-datasets' woof stores already give that name (``HGT`` keeps
    ``geopotential_at_surface`` over ``TOPO``): those stores never held the other.
    """
    for round_ in range(2):
        taken = collections.defaultdict(list)
        for old, new in proposals.items():
            taken[new].append(old)
        clashes = {new: olds for new, olds in taken.items() if len(olds) > 1}
        if not clashes:
            break
        for new, olds in clashes.items():
            for old in olds:
                if round_ == 0 and precedent.get(old) == new:
                    continue
                proposals[old] = N.snake(old) if round_ == 0 else old
    return proposals


def build(pd_root: Path) -> dict:
    N = _naming(pd_root)
    precedent = json.loads((pd_root / "planetary_datasets" / "naming" / "store_names.json")
                           .read_text())[PRECEDENT_STORE]
    fields = _wrf_fields()
    wrf: dict[str, str] = {}
    rules: dict[str, str] = {}
    for name, (description, units) in sorted(fields.items()):
        attrs = {"units": units}
        if description:
            attrs["long_name"] = attrs["description"] = description
        new, rule = N.propose(name, attrs, [])
        height = N.geopotential_rename(new, units)
        if height:
            new, rule = height, rule + "+geopotential"
        if name in ERA5:
            new, rule = ERA5[name], "era5"
        wrf[name], rules[name] = new, rule
    # A clash among the ERA5 names is a mistake here, not something to settle.
    era5 = collections.Counter(ERA5.values())
    assert all(n == 1 for n in era5.values()), era5
    for name, new in list(wrf.items()):
        if name not in ERA5 and new in era5:
            wrf[name] = N.snake(name)
    wrf = _settle_clashes(wrf, N, precedent)
    wrf.update(WRF_EXTRA)
    assert not set(CHEM.values()) & set(wrf.values()), "a chem name clashes"
    wrf.update(CHEM)
    differ = {k: (v, wrf[k]) for k, v in precedent.items() if k in wrf and wrf[k] != v}
    for name, (theirs, ours) in sorted(differ.items()):
        print(f"  {name}: planetary-datasets {theirs}, here {ours} ({rules.get(name)})")

    species = _hex_species()
    hex_names: dict[str, str] = {}
    hex_units: dict[str, str] = dict(HEX_UNITS)
    for name, target in {**{k: "@" + v for k, v in species.items()}, **HEX}.items():
        if target.startswith("@"):
            wrf_name = target[1:]
            if wrf_name not in wrf:
                continue
            hex_names[name] = wrf[wrf_name]
            hex_units.setdefault(name, fields.get(wrf_name, ("", ""))[1])
        else:
            hex_names[name] = target
    hex_names = _settle_clashes(hex_names, N, {})
    for name, target in MPAS.items():
        if target.startswith("@"):
            if target[1:] not in wrf:
                continue
            hex_units.setdefault(name, fields.get(target[1:], ("", ""))[1])
            target = wrf[target[1:]]
        hex_names.setdefault(name, target)

    def conversions(names, units_of):
        out = {}
        for old, new in names.items():
            units = units_of(old)
            if not units:
                continue
            converted = N.unit_conversion(new, units)
            if converted:
                out[old] = {"scale_factor": float(converted[0]), "add_offset": float(converted[1]),
                            "units": converted[2], "from_units": units}
        return out

    routes = {
        "wrf": {
            "dimensions": {d: N.COORDINATE_RENAMES[d] for d in WRF_DIMENSIONS},
            "variables": {k: v for k, v in sorted(wrf.items()) if k != v},
            # Fields of the schema whose name already reads as planetary-datasets names it.
            "kept": sorted(k for k, v in wrf.items() if k == v),
            "conversions": conversions(wrf, lambda k: fields.get(k, ("", ""))[1]),
            "standard_names": STANDARD_NAMES["wrf"],
        },
        "hex": {
            "dimensions": {},
            "variables": dict(sorted(hex_names.items())),
            "conversions": conversions(hex_names, lambda k: hex_units.get(k, "")),
            "standard_names": STANDARD_NAMES["hex"],
        },
    }
    return {
        "schema": SCHEMA,
        "convention": "ARCO-ERA5 names as planetary-datasets gives them "
                      "(planetary_datasets/common/naming.py); tools/icechunk_names.py",
        "source_name_attribute": N.SOURCE_NAME_ATTR,
        "routes": routes,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--planetary-datasets", type=Path, required=True,
                        help="a planetary-datasets checkout (only read)")
    parser.add_argument("--out", type=Path, default=TABLE)
    args = parser.parse_args(argv)
    table = build(args.planetary_datasets.expanduser())
    args.out.write_text(json.dumps(table, indent=1, sort_keys=False) + "\n", encoding="utf-8")
    routes = table["routes"]
    print(f"{args.out}: wrf {len(routes['wrf']['variables'])} renamed, "
          f"hex {len(routes['hex']['variables'])} renamed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
