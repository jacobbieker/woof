"""Scale-aware ocean settings per mesh (plan S2): E3SM's per-mesh table, and a fit to any MPAS mesh.

Two sources of settings, both opt-in (nothing here changes a run unless its namelist takes the output):

- :func:`preset`: E3SM v3.2.0's own per-mesh rows (``namelist_defaults_mpaso.xml``, ``ocn_grid="..."``),
  extracted verbatim into ``data/e3sm-grid-presets.v1.json`` by
  ``tools/mpas_ocean_presets/extract_e3sm_presets.py``: the time steps, del2/del4 viscosity, mesh scaling,
  the GM/Redi closures and tapers, background mixing and the land-ice fluxes of each E3SM mesh
  (oRRS18to6v3, EC30to60E2r2, SOwISC12to30E3r3, ...). A row that also depends on the forcing mode
  (``ocn_forcing``) is not part of a preset; :func:`preset` lists it.
- :func:`fit`: settings for a mesh E3SM has no row for (a woof var-res mesh). WOOF's rule, read off E3SM's
  RRS and QU rows (not an E3SM routine): mesh scaling on (del2 ~ dx, del4 ~ dx^3 away from the finest
  cells), ``config_mom_del4`` at the finest cells ``1.5e10 * (dx_min / 10 km)^3`` m^4/s (oRRS30to10v3
  1.5e10, oRRS18to6v3 3.2e9, oRRS15to5 1.9e9, oQU120 2.6e13, oQU240 2.0e14 all lie on it to 4 %;
  the EC meshes sit lower, 1.2e11 at 30 km), and ``config_dt`` / ``config_btr_dt`` from
  :func:`.geography.cfl_report` (E3SM's 30 s per km and the binding CFLs).

Both are written for a lane: ``v842`` (the v8.4.2 forward mode, ``woof hex ocean run``: a namelist; options
v8.4.2 does not have are dropped and listed) or ``e3sm`` (the E3SM v3.2.0 lane: a config mapping). Options
the lane's port does not carry (inventory status ``M``) are listed as such: a run that takes them is
refused by name there.
"""
from __future__ import annotations

import json
import math
from functools import lru_cache
from importlib.resources import files
from typing import Any, Mapping

LANES = ("v842", "e3sm")
SCHEMA = "woof-hex.mpas-ocean-presets/v1"
#: WOOF's del4 rule (see the module docstring): m^4/s at a 10 km finest cell, times (dx_min / 10 km)^3
DEL4_AT_10KM = 1.5e10
DEL4_REFERENCE_KM = 10.0


class PresetRefusal(ValueError):
    """An unknown preset or lane, or a mesh a fit cannot read."""


@lru_cache(maxsize=None)
def table() -> dict:
    data = json.loads(files("woof.hex.mpas_ocean").joinpath("data", "e3sm-grid-presets.v1.json").read_text(
        encoding="utf-8"))
    if data.get("schema") != SCHEMA:
        raise PresetRefusal(f"e3sm-grid-presets.v1.json: schema {data.get('schema')!r}, expected {SCHEMA}")
    return data


def names() -> list[str]:
    """E3SM's meshes with a row of their own."""
    return list(table()["grids"])


@lru_cache(maxsize=None)
def _inventory(lane: str) -> dict[str, dict]:
    name = {"v842": "registry-options.json", "e3sm": "registry-options-e3sm.json"}[lane]
    data = json.loads(files("woof.hex.mpas_ocean").joinpath("data", name).read_text(encoding="utf-8"))
    return {o["name"]: o for o in data["options"]}


@lru_cache(maxsize=None)
def _records() -> dict[str, str]:
    data = json.loads(files("woof.hex.mpas_ocean").joinpath("data", "registry-stream.json").read_text(
        encoding="utf-8"))
    return {o["name"]: o["record"] for o in data["options"]}


def _lane(lane: str) -> str:
    if lane not in LANES:
        raise PresetRefusal(f"lane {lane!r}: one of {LANES}")
    return lane


def for_lane(options: Mapping[str, Any], lane: str, *, source: str) -> dict:
    """``options`` checked against a lane's inventory: ``{"options", "dropped", "not_carried", "source"}``.
    ``dropped``: options the lane's model does not have; ``not_carried``: options it has but its port refuses
    (inventory status ``M``)."""
    inv = _inventory(_lane(lane))
    kept, dropped, missing = {}, [], []
    for key, value in options.items():
        if key not in inv:
            dropped.append(key)
            continue
        kept[key] = value
        if inv[key]["status"] == "M":
            missing.append(key)
    return {"lane": lane, "source": source, "options": kept, "dropped": sorted(dropped),
            "not_carried": sorted(missing)}


def preset(name: str, lane: str = "e3sm") -> dict:
    """E3SM's row for mesh ``name`` (:func:`names`) over E3SM's own defaults for the same options (so a lane's
    differing default, e.g. v8.4.2's config_cvmix_background_diffusion 1e-5 against E3SM's 0, does not stand in
    for E3SM's), for ``lane`` (:func:`for_lane`); ``conditional`` lists the rows that also depend on the forcing
    mode (not applied)."""
    grids = table()["grids"]
    if name not in grids:
        raise PresetRefusal(f"no E3SM row for mesh {name!r}: one of {', '.join(grids)} (or fit a mesh)")
    out = for_lane({**table()["defaults"], **grids[name]}, lane, source=f"E3SM {table()['source']['tag']} namelist_defaults_mpaso.xml "
                                             f"ocn_grid={name!r}")
    out["conditional"] = table()["conditional"].get(name, [])
    return out


def _clock(seconds: float) -> str:
    """Whole seconds as MPAS's ``DD_HH:MM:SS`` interval."""
    s = int(math.floor(seconds))
    d, s = divmod(s, 86400)
    h, s = divmod(s, 3600)
    m, s = divmod(s, 60)
    return f"{d:04d}_{h:02d}:{m:02d}:{s:02d}"


def fit_options(report: Mapping[str, Any]) -> dict:
    """WOOF's settings from a :func:`.geography.cfl_report`: mesh scaling, del4 at the finest cells and the
    suggested steps (whole seconds, rounded down)."""
    dx = float(report["dx_min_km"])
    dt = float(report["suggest"]["config_dt_s"])
    btr = float(report["suggest"]["config_btr_dt_s"])
    if not (dx > 0 and dt >= 1 and math.isfinite(btr) and btr >= 1):
        raise PresetRefusal(f"fit: dx_min {dx} km, dt {dt} s, btr_dt {btr} s do not make whole-second steps")
    return {
        "config_hmix_scaleWithMesh": True,
        "config_use_mom_del4": True,
        "config_mom_del4": float(f"{DEL4_AT_10KM * (dx / DEL4_REFERENCE_KM) ** 3:.3g}"),
        "config_use_mom_del2": False,
        "config_dt": _clock(dt),
        "config_btr_dt": _clock(btr),
    }


def fit(mesh_path, lane: str = "v842", *, depth_m: float | None = None, **cfl_options) -> dict:
    """:func:`fit_options` for an MPAS mesh or init file (:func:`.geography.cfl_from_file`), for ``lane``."""
    from woof.hex.mpas_ocean import geography
    report = geography.cfl_from_file(mesh_path, depth_m=depth_m, **cfl_options)
    out = for_lane(fit_options(report), lane, source=f"woof fit of {mesh_path} (dx_min {report['dx_min_km']:.4g} "
                                                    f"km, depth_max {report['depth_max_m']:.4g} m)")
    out["cfl"] = report
    return out


def _literal(value) -> str:
    if isinstance(value, bool):
        return ".true." if value else ".false."
    if isinstance(value, str):
        return f"'{value}'"
    if isinstance(value, float):
        return repr(value)
    return str(value)


def namelist_text(result: Mapping[str, Any]) -> str:
    """A ``v842`` result as namelist records (MPAS's records for each option), with what was dropped."""
    if result["lane"] != "v842":
        raise PresetRefusal("a namelist is the v842 lane's form; the e3sm lane takes the options as a mapping")
    records = _records()
    grouped: dict[str, list[str]] = {}
    for key, value in result["options"].items():
        grouped.setdefault(records[key], []).append(f"    {key} = {_literal(value)}")
    lines = [f"! {result['source']}"]
    if result["dropped"]:
        lines.append(f"! not in MPAS-Ocean v8.4.2 (dropped): {', '.join(result['dropped'])}")
    if result["not_carried"]:
        lines.append(f"! in v8.4.2 but not carried by woof's port (a run refuses them): "
                     f"{', '.join(result['not_carried'])}")
    for record, rows in grouped.items():
        lines += [f"&{record}", *rows, "/"]
    return "\n".join(lines) + "\n"


__all__ = ["DEL4_AT_10KM", "DEL4_REFERENCE_KM", "LANES", "PresetRefusal", "fit", "fit_options", "for_lane",
           "namelist_text", "names", "preset", "table"]
