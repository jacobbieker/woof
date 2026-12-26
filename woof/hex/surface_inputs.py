"""Per-cell surface and static inputs for the generic column seam (plan 1.2).

THE GAP THIS CLOSES.  The R1 generic seam (``woof.core.mpas_column_suite.
run_mpas_column_physics``) takes any WRF column selection that WOOF's own
validators accept, and hands the seam's ``surface`` mapping straight to
``woof.core.physics.initialize_physics``.  The hex forecast filled that mapping
with the dozen fields every land surface reads (landmask, xland, vegfra, tsk,
tmn, xice, snow, ivgtyp, isltyp, soil) and nothing else, so a scheme that reads
more -- CLM lake's mask and bathymetry, the slab's thermal inertia, PX's
category fractions, an urban fraction -- either fell to a WRF fallback branch
the run never chose or stopped inside ``initialize_physics``.

THE CONTRACT.
* :data:`CONTRACT` declares, per WRF column scheme, the ``initialize_physics``
  keywords the scheme reads beyond that dozen, and where hex stages each one.
* :func:`required_inputs` evaluates the contract on a selection's resolved
  ``RunConfig`` (the engine plan's ``config``), so a scheme's own defaults
  (``use_lakedepth = 1``) decide what is read, exactly as on WRF.
* The hex static builder (:mod:`woof.hex.surface_statics`, ``woof hex
  surface-statics``) produces the staged inputs on the mesh into a sidecar file,
  ``<mesh>.surface_statics.nc``; :func:`bind` reads that file for a run and
  returns the keyword mapping the sealed constructor carries (its arrays enter
  the constructor digest) and the receipt.
* An input the selection reads and the run does not supply is REFUSED by name;
  nothing here defaults one.  An input supplied for a selection that reads none
  is refused too (accepted and never read).
* A selection that reads no extra input binds an EMPTY mapping, and the sealed
  constructor, its identity and every number the seam computes are then exactly
  what they were before this module existed.

:func:`match_statics_source` is the orographic statics matcher: a mesh file
that carries a SUPERSET of the fields a selection reads serves it (topo_wind
beside a drag), reading only the fields named.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from typing import Any

import numpy as np

from .errors import ConfigurationRefusal

#: The schema the sidecar file carries (``woof hex surface-statics``).
SCHEMA = "woof-hex.surface-statics.v1"
#: The sidecar's file name beside the mesh, as ``<mesh>.ugwp_oro_data.nc`` is.
FILE_SUFFIX = ".surface_statics.nc"


@dataclass(frozen=True)
class SurfaceInput:
    """One ``initialize_physics`` keyword a scheme reads, and its hex source.

    ``kind`` is ``"cell"`` (one value per cell, float32 or int32 as
    ``dtype`` says), ``"categories"`` (one plane per land-use category, one
    value per cell in each: ``[nLandCat, nCells]``, geogrid's LANDUSEF layout)
    ``"flag"`` (one integer the sidecar records as a global attribute, WRF's
    geogrid/real flags) or ``"derived"`` (a per-cell value the contract states
    itself, never read from the file, with ``source`` saying why it is that
    value).  ``variable`` is the sidecar's name
    for it (WRF's own upper-case name).  ``staged`` says whether the hex static
    builder produces it today; a required input that is not staged is refused
    with ``needs`` as the remedy.
    """

    keyword: str
    variable: str
    kind: str
    dtype: str
    staged: bool
    source: str
    needs: str = ""
    #: The only values the input may hold: a lake mask is 0 or 1, and a
    #: geogrid flag the builder stages is 1 (0 would select a WRF fallback
    #: branch the sidecar did not build for).  ``None``: any finite value.
    allowed: tuple[int, ...] | None = None
    #: The closed range a ``cell`` input's values must lie in (a fraction is
    #: in [0, 1]); ``None``: any finite value.
    bounds: tuple[float, float] | None = None
    #: A ``derived`` input's value: ``derive(cfg, context)`` with the run's
    #: own per-cell ``ivgtyp``/``latitude_deg`` and ``start_time``; ``None``
    #: derives zeros.
    derive: Callable[[Any, Mapping[str, Any]], np.ndarray] | None = None
    #: A ``derived`` input that is not one value per cell: 1 is a stack
    #: ``[..., nCells]`` of per-cell planes (aer_opt = 2's remapped records), 2 a
    #: free-length vector that indexes the stack.
    frames: int = 0


@dataclass(frozen=True)
class SchemeInputs:
    """A WRF column scheme and the per-cell inputs it reads when active."""

    scheme: str
    selector: str
    active: Callable[[Any], bool]
    inputs: Callable[[Any], tuple[SurfaceInput, ...]]


def _value(cfg, key, default=0):
    value = getattr(cfg, key, default)
    return default if value is None else value


# ---------------------------------------------------------------------------
# CLM lake (sf_lake_physics = 1), the contract's first staged user
# ---------------------------------------------------------------------------
_LAKEMASK = SurfaceInput(
    "lakemask", "LAKEMASK", "cell", "float32", True,
    "WRF real.exe's rule on the mesh: a cell whose dominant category in the "
    "with-lakes MODIS land use is ISLAKE (21), a water cell of the run's own "
    "static (woof hex surface-statics)", allowed=(0, 1))
_LAKEFLAG = SurfaceInput(
    "lake_mask_flag", "LAKEFLAG", "flag", "int32", True,
    "1: the mask comes from geography (WRF's LAKEFLAG); 0 would select "
    "lakeini's ISWATER-and-elevation fallback, which hex does not stage",
    allowed=(1,))
_LAKE_DEPTH = SurfaceInput(
    "lake_depth", "LAKE_DEPTH", "cell", "float32", True,
    "WPS lake_depth bathymetry (GEOGRID.TBL LAKE_DEPTH: average_gcell(1.0)+"
    "search(5), masked over land, fill 10 m) aggregated onto each Voronoi cell "
    "(woof hex surface-statics --geog-root)")
_LAKE_DEPTH_FLAG = SurfaceInput(
    "lake_depth_flag", "LAKE_DEPTH_FLAG", "flag", "int32", True,
    "1: LAKE_DEPTH was built from the bathymetry dataset (geogrid's "
    "FLAG_LAKE_DEPTH); 0 would discard the staged bathymetry",
    allowed=(1,))


def _lake_inputs(cfg) -> tuple[SurfaceInput, ...]:
    inputs = (_LAKEMASK, _LAKEFLAG)
    if int(_value(cfg, "use_lakedepth", 1)) == 1:
        # use_lakedepth = 0 is WRF's declared lakedepth_default everywhere: a
        # namelist choice, so the bathymetry is then not read at all.
        inputs += (_LAKE_DEPTH, _LAKE_DEPTH_FLAG)
    return inputs


# ---------------------------------------------------------------------------
# Schemes the contract now carries and the builder does not stage yet.  Each
# is refused by name, with what it still needs; staging one is a builder row
# plus ``staged=True`` here.
# ---------------------------------------------------------------------------
def _unstaged(keyword, variable, dtype, needs, kind="cell"):
    return SurfaceInput(keyword, variable, kind, dtype, False, "not staged", needs)


def _landuse_row(context, column: int, reads: str) -> np.ndarray:
    """One LANDUSE.TBL column at each cell's own category, as WRF's
    landuse_init reads it (module_physics_init.F; woof.core.landuse): the season
    from the start's julian day (winter before day 105 or after 288), reversed
    south of the equator.  WRF reverses by the domain's CEN_LAT; a mesh, which
    can span both hemispheres, takes each cell's own latitude."""
    from woof.core.landuse import load_landuse_table

    if not context.get("mminlu"):
        raise ValueError(
            f"{reads} is LANDUSE.TBL's row for the init's own land-use "
            "inventory (MMINLU), and the run named none; ivgtyp's categories "
            "mean nothing without it")
    table = load_landuse_table(str(context["mminlu"]), None)
    ivgtyp = np.asarray(context["ivgtyp"], dtype=np.int64).reshape(-1)
    latitude = np.asarray(context["latitude_deg"], dtype=np.float64).reshape(-1)
    julday = int(context["start_time"].timetuple().tm_yday)
    north = 2 if julday < 105 or julday > 288 else 1
    season = np.where(latitude < 0.0, 3 - north, north)
    if table.luseas == 1:
        season[:] = 1
    if np.any(ivgtyp < 1) or np.any(ivgtyp > table.lucats):
        raise ValueError("an ivgtyp category lies outside LANDUSE.TBL")
    return np.asarray(table.values[season - 1, ivgtyp - 1, column], np.float32)


def _derive_thermal_inertia(cfg, context):
    """THC = LANDUSE.TBL THERIN/100."""
    therin = _landuse_row(context, 4, "the slab's THC")
    return (therin / np.float32(100.0)).astype(np.float32)


def _derive_mavail(cfg, context):
    """MAVAIL = LANDUSE.TBL SLMO."""
    return _landuse_row(context, 1, "MAVAIL")


_THERMAL_INERTIA = SurfaceInput(
    "thermal_inertia", "THC", "derived", "float32", True,
    "LANDUSE.TBL THERIN/100 of each cell's own category and season, derived at "
    "forecast time as WRF's landuse_init sets it", bounds=(0.0, 1.0e3),
    derive=_derive_thermal_inertia)
#: Hex's own setting (``--physics landuse_mavail=``), never an engine one: whether
#: the slab and Pleim-Xiu read this row, as WRF's do.  Unset is true.  False, in
#: correct mode only, leaves initialize_physics' 1.0, a wet surface.
MAVAIL_KEY = "landuse_mavail"
#: The slab's evaporation is FLQC (which carries MAVAIL) times the saturation
#: deficit, and Pleim-Xiu's first step sets both soil moistures from MAVAIL
#: (pxlsm_smois_init).
_MAVAIL = SurfaceInput(
    "mavail", "MAVAIL", "derived", "float32", True,
    "LANDUSE.TBL SLMO (moisture availability) of each cell's own category and "
    "season, derived at forecast time as WRF's landuse_init sets it",
    bounds=(0.0, 1.0), derive=_derive_mavail)
_LANDUSEF = _unstaged(
    "landusef", "LANDUSEF", "float32",
    "per-cell land-use category FRACTIONS from the static builder (the MPAS "
    "static carries the dominant category only) (plan 1.6)")
#: Noah mosaic's LANDUSEF: built.  The tile state is built from it by WOOF's
#: own door (woof.core.noah_mosaic_door, real.exe's edits included), which the
#: generic seam calls after initialize_physics.
_LANDUSEF_MOSAIC = SurfaceInput(
    "landusef", "LANDUSEF", "categories", "float32", True,
    "geogrid's LANDUSEF on the mesh: each Voronoi cell's pixel shares of the "
    "21-category with-lakes MODIS land use (woof hex surface-statics --fields "
    "landusef)", bounds=(0.0, 1.0))
#: geogrid's SOILCTOP on the mesh, which RUC's mosaic_soil reads.
_SOILCTOP_STAGED = SurfaceInput(
    "soilctop", "SOILCTOP", "categories", "float32", True,
    "geogrid's SOILCTOP on the mesh: each Voronoi cell's pixel shares of the "
    "16-category top-layer soil (WPS soiltype_top_30s) (woof hex "
    "surface-statics --fields soilctop)", bounds=(0.0, 1.0))
#: geogrid's SOILCBOT on the mesh, which Pleim-Xiu's SOILPROP reads.
_SOILCBOT_STAGED = SurfaceInput(
    "soilcbot", "SOILCBOT", "categories", "float32", True,
    "geogrid's SOILCBOT on the mesh: each Voronoi cell's pixel shares of the "
    "16-category bottom-layer soil (WPS soiltype_bot_30s) (woof hex "
    "surface-statics --fields soilcbot)", bounds=(0.0, 1.0))
_FRC_URB2D = SurfaceInput(
    "frc_urb2d", "FRC_URB2D", "cell", "float32", True,
    "SLUCM's urban fraction as WOOF's WRF preparation estimates it: the cell's "
    "MODIS land-use category fractions (pixel shares per Voronoi cell) times "
    "URBPARM.TBL FRC_URB, on dominant-urban land cells (woof hex "
    "surface-statics --fields urban)", bounds=(0.0, 1.0))
#: WRF's MODIS-with-LCZ land-use inventory: categories 1-21 and the Local
#: Climate Zones 51-61 (num_land_cat = 61).
LCZ_CATEGORIES = tuple(range(51, 62))
_LCZ_INDEX = SurfaceInput(
    "ivgtyp", "LU_INDEX", "cell", "int32", True,
    "the init's own land-use category with each urban (ISURBAN 13) cell given "
    "its dominant CGLC-MODIS-LCZ Local Climate Zone class 51-61 (the area mode "
    "of the 100 m raster's LCZ pixels in the Voronoi cell; a cell holding none "
    "keeps ISURBAN, which urban_var_init types 5), so urban_var_init derives "
    "UTYPE 1-11 from it as from geogrid's LU_INDEX (woof hex surface-statics "
    "--fields lcz)", bounds=(1.0, 61.0))
_FRC_URB2D_LCZ = SurfaceInput(
    "frc_urb2d", "FRC_URB2D_LCZ", "cell", "float32", True,
    "SLUCM's urban fraction with the LCZ table, as WOOF's WRF preparation "
    "estimates it from CGLC-MODIS-LCZ: each cell's LCZ area shares times "
    "URBPARM_LCZ.TBL FRC_URB, on dominant-urban land cells (woof hex "
    "surface-statics --fields lcz)", bounds=(0.0, 1.0))


def _urban_inputs(cfg) -> tuple[SurfaceInput, ...]:
    if int(_value(cfg, "use_wudapt_lcz")) == 1:
        # BEP and BEP+BEM read the LCZ classes only: URBPARM_LCZ.TBL's own
        # fractions, as WOOF's WRF preparation hands them.
        return (_LCZ_INDEX,) + ((_FRC_URB2D_LCZ,)
                                if int(_value(cfg, "sf_urban_physics")) == 1 else ())
    if int(_value(cfg, "sf_urban_physics")) == 1:
        return (_FRC_URB2D,)
    # BEP and BEP+BEM run on URBPARM.TBL's own fractions, exactly as WOOF's
    # WRF preparation hands them (woof.static.highres: only SLUCM takes the
    # land-cover estimate), so they read no per-cell input beyond the init's.
    return ()


def _aerosol_derive(which):
    def derive(cfg, context):
        from .aerosol_inputs import stage_user_aerosol

        if not context.get("aerosol"):
            raise ValueError("aer_opt = 2's auxinput15 records are staged from the run's "
                             "mesh and length, and bind was given neither")
        return stage_user_aerosol(cfg, context["start_time"], **context["aerosol"])[which]
    return derive


_AEROSOL_FRAMES = SurfaceInput(
    "aerosol_frames", "AUXINPUT15", "derived", "float32", True,
    "the auxinput15 records the run's radiation calls read, conservatively "
    "remapped from the WRF grid to each mesh cell (woof.hex.aerosol_inputs)",
    derive=_aerosol_derive(0), frames=1)
_AEROSOL_OFFSETS = SurfaceInput(
    "aerosol_frame_offsets", "AUXINPUT15_OFFSETS", "derived", "float64", True,
    "the offsets (s from the start) of those records", derive=_aerosol_derive(1), frames=2)


def _aerosol_inputs(cfg) -> tuple[SurfaceInput, ...]:
    from woof.core.aer_opt2 import required_fields

    return (_AEROSOL_FRAMES, _AEROSOL_OFFSETS) if required_fields(cfg) else ()


_IRRIGATION = SurfaceInput(
    "irrigation", "IRRIGATION", "cell", "float32", True,
    "geogrid's IRRIGATION on the mesh: the FAO irrigated-land percentage "
    "(WPS irrigation/fao), average_gcell(0.0)+average_4pt+nearest_neighbor over "
    "each Voronoi cell, water masked to 0 (woof hex surface-statics --fields "
    "irrigation)", bounds=(0.0, 100.0))
#: irr_ph = 0 never reads the phase field (module_irrigation.F irr_calc_phase:
#: phase 0 everywhere), so the run hands the zeros WRF's Noah init leaves it at
#: when irr_ph = 0; irr_ph = 1/2 phase cells by grid i/j and are refused by
#: name (mpas-physics-suites refused_settings.irr_ph).
_IRR_PH_UNREAD = SurfaceInput(
    "irr_ph_field", "IRR_RAND_FIELD", "derived", "int32", True,
    "zeros: irr_ph = 0 puts every cell in phase and never reads the field "
    "(module_irrigation.F irr_calc_phase)", allowed=(0,))
_IRR_PH = _unstaged(
    "irr_ph_field", "IRR_RAND_FIELD", "int32",
    "a per-cell irrigation phase; irr_ph = 1/2 phase by grid i/j, which a "
    "Voronoi mesh does not have (use irr_ph = 0)")
_LIGHTNING = _unstaged(
    "lightning_inputs", "lightning_inputs", "object",
    "the run's own reflectivity/updraft columns and cell geometry for the "
    "flash-rate parameterisation (plan 2.3)", kind="object")
_CROP = _unstaged(
    "noahmp_crop_inputs", "CROPCAT/CROPTYPE", "float32",
    "Noah-MP crop statics (CROPTYPE, PLANTING, HARVEST, SEASON_GDD)")
_GROUNDWATER = _unstaged(
    "noahmp_groundwater_inputs", "EQZWT/RIVERBED/RECHCLIM", "float32",
    "Noah-MP MMF groundwater statics on the mesh (opt_run = 5)")


def _slope_derive(which: int):
    def derive(cfg, context):
        from .slope_statics import derive as slope_derive
        return slope_derive(cfg, context, which)
    return derive


_TOPO_SLOPE = SurfaceInput(
    "topo_slope", "SLOPE", "derived", "float32", True,
    "slope_rad's SLOPE (radians) from the least-squares terrain plane through each cell's "
    "cellsOnCell neighbours (woof.hex.slope_statics), in place of WRF's grid stencil",
    bounds=(0.0, float(np.nextafter(np.float32(np.pi / 2), np.float32(0)))),
    derive=_slope_derive(0))
_TOPO_SLOPE_AZIMUTH = SurfaceInput(
    "topo_slope_azimuth", "SLP_AZI", "derived", "float32", True,
    "slope_rad's SLP_AZI (radians clockwise from north, the downslope-facing direction) from the "
    "same plane (woof.hex.slope_statics)", bounds=(0.0, 6.2831855), derive=_slope_derive(1))


def _shadow_derive(which: int):
    def derive(cfg, context):
        from .topo_shading import derive as shadow_derive
        return shadow_derive(cfg, context, which)
    return derive


_TOPO_SHADOW_CELLS = SurfaceInput(
    "topo_shadow_cells", "CELLSONCELL", "derived", "int32", True,
    "topo_shading's march over the mesh: each cell's zero-based cellsOnCell in MPAS's counter-clockwise "
    "order, -1 past nEdgesOnCell, -2 outside a limited-area mesh (woof.hex.topo_shading), in place of "
    "WRF's grid rows", derive=_shadow_derive(0), frames=1)
_TOPO_SHADOW_GEOMETRY = SurfaceInput(
    "topo_shadow_geometry", "CELL_POSITION", "derived", "float32", True,
    "topo_shading's march over the mesh: each cell centre in metres as float32 high and low words, then "
    "its mean neighbour distance, WRF's dx (woof.hex.topo_shading)", derive=_shadow_derive(1), frames=1)


def _slope_rad_inputs(cfg) -> tuple[SurfaceInput, ...]:
    inputs = (_TOPO_SLOPE, _TOPO_SLOPE_AZIMUTH)
    if int(_value(cfg, "topo_shading")) == 1:
        inputs += (_TOPO_SHADOW_CELLS, _TOPO_SHADOW_GEOMETRY)
    return inputs


def _slope_rad_active(cfg) -> bool:
    from woof.core.topo_radiation import topo_shortwave_active

    return int(_value(cfg, "slope_rad")) == 1 and topo_shortwave_active(cfg)


#: Every WRF column scheme that reads per-cell inputs beyond the dozen the hex
#: forecast always passes.  Order is the receipt's.
CONTRACT: tuple[SchemeInputs, ...] = (
    SchemeInputs("clm_lake", "sf_lake_physics=1",
                 lambda cfg: int(_value(cfg, "sf_lake_physics")) == 1,
                 _lake_inputs),
    SchemeInputs("slab", "sf_surface_physics=1",
                 lambda cfg: int(_value(cfg, "sf_surface_physics")) == 1,
                 lambda cfg: (_THERMAL_INERTIA, _MAVAIL)),
    SchemeInputs("pleim_xiu_lsm", "sf_surface_physics=7",
                 lambda cfg: int(_value(cfg, "sf_surface_physics")) == 7,
                 lambda cfg: (_LANDUSEF_MOSAIC, _SOILCBOT_STAGED, _MAVAIL)),
    SchemeInputs("ruc_mosaic", "sf_surface_physics=3 with mosaic_lu/mosaic_soil",
                 lambda cfg: int(_value(cfg, "sf_surface_physics")) == 3
                 and (int(_value(cfg, "mosaic_lu")) or int(_value(cfg, "mosaic_soil"))),
                 lambda cfg: tuple(
                     row for switch, row in (("mosaic_lu", _LANDUSEF_MOSAIC),
                                             ("mosaic_soil", _SOILCTOP_STAGED))
                     if int(_value(cfg, switch)))),
    SchemeInputs("noah_mosaic", "sf_surface_physics=2 with sf_surface_mosaic=1",
                 lambda cfg: int(_value(cfg, "sf_surface_physics")) == 2
                 and int(_value(cfg, "sf_surface_mosaic")) == 1,
                 lambda cfg: (_LANDUSEF_MOSAIC,)),
    SchemeInputs("urban", "sf_urban_physics=1/2/3",
                 lambda cfg: int(_value(cfg, "sf_urban_physics")) > 0,
                 _urban_inputs),
    SchemeInputs("irrigation", "sf_surf_irr_scheme>0",
                 lambda cfg: int(_value(cfg, "sf_surf_irr_scheme")) > 0,
                 lambda cfg: (_IRRIGATION, _IRR_PH_UNREAD
                              if int(_value(cfg, "irr_ph")) == 0 else _IRR_PH)),
    SchemeInputs("user_aerosol", "aer_opt=2 with a gridded aer_*_opt=2",
                 lambda cfg: int(_value(cfg, "aer_opt")) == 2,
                 _aerosol_inputs),
    SchemeInputs("lightning", "lightning_option>0",
                 lambda cfg: int(_value(cfg, "lightning_option")) > 0,
                 lambda cfg: (_LIGHTNING,)),
    SchemeInputs("noahmp_crop", "sf_surface_physics=4 with opt_crop>0",
                 lambda cfg: int(_value(cfg, "sf_surface_physics")) == 4
                 and int(_value(cfg, "opt_crop")) > 0,
                 lambda cfg: (_CROP,)),
    SchemeInputs("slope_rad", "slope_rad=1",
                 _slope_rad_active,
                 _slope_rad_inputs),
    SchemeInputs("noahmp_groundwater", "sf_surface_physics=4 with opt_run=5",
                 lambda cfg: int(_value(cfg, "sf_surface_physics")) == 4
                 and int(_value(cfg, "opt_run", 1)) == 5,
                 lambda cfg: (_GROUNDWATER,)),
)


@dataclass(frozen=True)
class RequiredInput:
    scheme: str
    selector: str
    input: SurfaceInput


def takes_table_mavail(physics: Mapping[str, Any], correct: bool) -> bool:
    """:data:`MAVAIL_KEY` as ``physics`` sets it, else true; false is refused in exact mode (``correct`` false)."""
    value = physics.get(MAVAIL_KEY)
    if value is None:
        return True
    if type(value) is not bool:
        raise ValueError(f"{MAVAIL_KEY} must be true or false, got {value!r}")
    if not value and not correct:
        raise ValueError(
            f"{MAVAIL_KEY} = false in exact mode: WRF gives the slab and Pleim-Xiu each land type's moisture "
            "availability from LANDUSE.TBL, and false puts 1 (a wet surface) in every cell. Leave it out, or run "
            "with --physics-mode correct")
    return value


def engine_physics(physics: Mapping[str, Any]) -> dict[str, Any]:
    """``physics`` without the setting only hex reads."""
    return {key: value for key, value in physics.items() if key != MAVAIL_KEY}


def required_inputs(cfg, *, table_mavail: bool = True) -> tuple[RequiredInput, ...]:
    """The per-cell inputs the resolved selection ``cfg`` reads, in order."""

    out: list[RequiredInput] = []
    seen: set[str] = set()
    for row in CONTRACT:
        if not row.active(cfg):
            continue
        for item in row.inputs(cfg):
            if item.keyword in seen or (item is _MAVAIL and not table_mavail):
                continue
            seen.add(item.keyword)
            out.append(RequiredInput(row.scheme, row.selector, item))
    return tuple(out)


def unstaged_problems(cfg) -> list[str]:
    """One sentence per required input hex does not stage yet."""

    return [
        f"{need.selector} ({need.scheme}) reads {need.input.keyword} "
        f"({need.input.variable}) per cell, which the hex static builder does "
        f"not stage yet: it needs {need.input.needs}"
        for need in required_inputs(cfg) if not need.input.staged
    ]


def plan_config(physics: Mapping[str, Any]):
    """The resolved ``RunConfig`` of a generic selection (pure host)."""

    from woof.core.mpas_column_suite import column_physics_plan
    from .physics_suites import probe_cumulus

    # The selection carries no cumulus (the bind decides it); a setting
    # only one cumulus reads is probed with that scheme.
    return column_physics_plan(probe_cumulus(engine_physics(physics))).config


def reads_surface_statics(physics: Mapping[str, Any] | None) -> bool:
    """Whether a generic selection reads anything from the sidecar file."""

    if not physics:
        return False
    return any(need.input.kind != "derived"
               for need in required_inputs(plan_config(physics)))


def default_path(grid: str | Path, mesh: str) -> Path:
    return Path(grid).expanduser().absolute().parent / f"{mesh}{FILE_SUFFIX}"


def builder_default_path(static: str | Path) -> Path:
    """Where ``woof hex surface-statics`` writes without ``-o``: beside the
    static, named from it with a trailing ``.static`` dropped."""

    static = Path(static).expanduser().absolute()
    stem = static.name[:-3] if static.name.endswith(".nc") else static.name
    stem = stem[:-7] if stem.endswith(".static") else stem
    return static.with_name(f"{stem}{FILE_SUFFIX}")


def default_candidates(grid: str | Path, static: str | Path | None,
                       mesh: str) -> tuple[Path, ...]:
    """The places a forecast looks for the sidecar when none is named, in
    order: ``<mesh>.surface_statics.nc`` beside --grid, the same name beside
    --static, and the builder's own default beside --static."""

    places = [default_path(grid, mesh)]
    if static is not None:
        places += [default_path(static, mesh), builder_default_path(static)]
    return tuple(dict.fromkeys(places))


#: Largest centre difference (radians, about 6 mm on the Earth) at which a
#: sidecar's cells are this run's cells.  Longitudes are compared modulo 2 pi:
#: a static stores them in [0, 2 pi) and the loaded mesh in (-pi, pi].
CELL_CENTRE_TOLERANCE_RAD = 1.0e-9


def _single_precision_ulp(values: np.ndarray) -> np.ndarray:
    """One float32 unit in the last place at each value (at most 4.8e-7 rad,
    about 3 m on the Earth, at 2 pi)."""

    return np.spacing(np.abs(values).astype(np.float32)).astype(np.float64)


def same_cells(lat_a, lon_a, lat_b, lon_b) -> bool:
    """Whether two centre lists name the same cells in the same order.

    Centres agree to CELL_CENTRE_TOLERANCE_RAD, or to one float32 ulp: the
    NCAR-published statics (x1.40962 and the rest) store their centres in
    single precision while the run's grid holds them in double, so a sidecar
    built from such a static carries the static's rounding of the grid's
    centres (up to 6e-8 rad on x1.40962).  A float32 ulp is metres; any two
    distinct cells are at least hundreds of metres apart."""

    lat_a, lat_b = (np.asarray(v, dtype=np.float64).reshape(-1) for v in (lat_a, lat_b))
    lon_a, lon_b = (np.asarray(v, dtype=np.float64).reshape(-1) for v in (lon_a, lon_b))
    if lat_a.shape != lat_b.shape or lon_a.shape != lon_b.shape:
        return False
    dlon = np.abs(np.mod(lon_a - lon_b + np.pi, 2.0 * np.pi) - np.pi)
    lat_tol = np.maximum(CELL_CENTRE_TOLERANCE_RAD,
                         np.maximum(_single_precision_ulp(lat_a), _single_precision_ulp(lat_b)))
    lon_tol = np.maximum(CELL_CENTRE_TOLERANCE_RAD,
                         _single_precision_ulp(np.full(lon_a.shape, 2.0 * np.pi)))
    return bool(np.all(np.abs(lat_a - lat_b) <= lat_tol) and np.all(dlon <= lon_tol))


def _array_identity(values: np.ndarray) -> dict[str, Any]:
    contiguous = np.ascontiguousarray(values)
    return {"dtype": contiguous.dtype.str, "shape": list(contiguous.shape),
            "sha256": sha256(contiguous.tobytes()).hexdigest()}


def urban_table_sha256(cfg) -> str:
    """SHA-256 of the urban table a run's urban model reads, chosen exactly as
    woof.core.physics._attach_urban chooses it: URBPARM.TBL, or URBPARM_LCZ.TBL
    with use_wudapt_lcz = 1, from urban_table_dir, else the
    urban_ucm_generation's vendored table."""

    from woof.core.urban_tables import URBAN_TABLE_DIR, urban_table_path
    from woof.tables import table_path

    lcz = int(_value(cfg, "use_wudapt_lcz"))
    generation = str(_value(cfg, "urban_ucm_generation", "wrf_471"))
    custom = str(_value(cfg, "urban_table_dir", "") or "")
    if custom:
        path = urban_table_path(lcz, Path(custom))
    else:
        directory = URBAN_TABLE_DIR / "wrf480" if generation == "wrf_480" else None
        family = ("urban-lcz" if lcz else "urban") + (
            "-480" if generation == "wrf_480" else "")
        path = table_path(family, urban_table_path(lcz, directory))
    return sha256(Path(path).read_bytes()).hexdigest()


def _check_allowed(item: SurfaceInput, values, where: str) -> None:
    if item.bounds is not None:
        low, high = item.bounds
        array = np.asarray(values, dtype=np.float64)
        if np.any(array < low) or np.any(array > high):
            raise ValueError(
                f"{where}: {item.variable} holds values outside [{low:g}, {high:g}] "
                f"(min {float(array.min()):g}, max {float(array.max()):g}), "
                f"which {item.keyword} cannot be")
    if item.allowed is None:
        return
    bad = np.setdiff1d(np.unique(np.asarray(values)), np.asarray(item.allowed))
    if bad.size:
        raise ValueError(
            f"{where}: {item.variable} holds {bad.tolist()[:5]}, and "
            f"{item.keyword} admits only {list(item.allowed)}")


def _derived(item: SurfaceInput, cfg, context, n_cells: int):
    """A ``derived`` input's value and receipt (zeros without ``derive``)."""
    if item.derive is None:
        values = np.zeros(n_cells, dtype=np.dtype(item.dtype))
    else:
        if context is None:
            raise ValueError(
                f"{item.keyword} is derived from the run's own cells, and bind "
                "was given no context (ivgtyp, latitude_deg, start_time)")
        values = np.ascontiguousarray(item.derive(cfg, context), dtype=np.dtype(item.dtype))
        if item.frames == 1:
            if values.ndim != 3 or values.shape[-1] != n_cells:
                raise ValueError(f"derived {item.keyword} has {values.shape}, "
                                 f"not [records, fields, {n_cells}]")
        elif item.frames == 2:
            if values.ndim != 1:
                raise ValueError(f"derived {item.keyword} must be one-dimensional")
        elif values.shape != (n_cells,):
            raise ValueError(f"derived {item.keyword} has {values.shape} cells, "
                             f"the mesh {n_cells}")
    _check_allowed(item, values, "the derived surface input")
    values.setflags(write=False)
    return values, {"variable": item.variable, "derived": item.source,
                    **_array_identity(values)}


def bind(physics: Mapping[str, Any] | None, path: str | Path | None, *,
         latitude_rad, longitude_rad,
         static_path: str | Path | None = None,
         context: Mapping[str, Any] | None = None,
         correct: bool = False) -> tuple[dict[str, Any], dict[str, Any]]:
    """The surface keywords a generic selection reads, from the sidecar
    (``correct``: the run is in correct mode, the only one that takes ``landuse_mavail = false``).

    Returns ``(inputs, receipt)``.  ``inputs`` is empty, and ``receipt`` says
    so, for a selection that reads none; ``path`` is then refused if given.
    Every refusal names the input and the remedy.
    """

    if not physics:
        if path is not None:
            raise ConfigurationRefusal(
                "surface_statics", str(path),
                "this run's physics row is not the generic column seam, which "
                "is the only seam that reads the surface statics file; it would "
                "be accepted and never read", "no --surface-statics")
        return {}, {"required": []}
    cfg = plan_config(physics)
    required = required_inputs(cfg, table_mavail=takes_table_mavail(physics, correct))
    if not required:
        if path is not None:
            raise ConfigurationRefusal(
                "surface_statics", str(path),
                "this selection reads no per-cell surface input beyond the "
                "init's own fields; the file would be accepted and never read",
                "no --surface-statics")
        return {}, {"required": []}
    problems = unstaged_problems(cfg)
    if problems:
        raise ConfigurationRefusal(
            "physics", ", ".join(sorted({need.selector for need in required
                                         if not need.input.staged})),
            "missing surface input: " + "; ".join(problems),
            "a selection whose per-cell inputs hex stages (woof.hex."
            "surface_inputs.CONTRACT), or stage them first")
    names = [need.input.keyword for need in required]
    from_file = [need for need in required if need.input.kind != "derived"]
    if not from_file:
        # Every input is the contract's own (the slab's THC): nothing is read
        # from a sidecar, so one given would be accepted and never read.
        if path is not None:
            raise ConfigurationRefusal(
                "surface_statics", str(path),
                f"this selection's per-cell inputs {names} are derived from the "
                "run's own cells; the file would be accepted and never read",
                "no --surface-statics")
        inputs, receipt_inputs = {}, {}
        lat = np.asarray(latitude_rad, dtype=np.float64).reshape(-1)
        for need in required:
            inputs[need.input.keyword], receipt_inputs[need.input.keyword] = _derived(
                need.input, cfg, context, lat.size)
        return inputs, {
            "path": None, "schema": SCHEMA,
            "required": [
                {"scheme": need.scheme, "selector": need.selector,
                 "keyword": need.input.keyword, "variable": need.input.variable,
                 "source": need.input.source}
                for need in required],
            "inputs": receipt_inputs, "provenance": None}
    if path is None:
        raise ConfigurationRefusal(
            "surface_statics", None,
            f"this selection reads {names} per cell "
            f"({', '.join(sorted({need.selector for need in required}))}) and no "
            "surface statics file was given; a missing input is never defaulted",
            "--surface-statics <mesh>.surface_statics.nc, built by `woof hex "
            "surface-statics`")
    source = Path(path).expanduser().resolve(strict=True)
    import netCDF4

    lat = np.asarray(latitude_rad, dtype=np.float64).reshape(-1)
    lon = np.asarray(longitude_rad, dtype=np.float64).reshape(-1)
    n_cells = lat.size
    inputs: dict[str, Any] = {}
    receipt_inputs: dict[str, Any] = {}
    with netCDF4.Dataset(source, "r") as dataset:
        provenance = _verify_open(dataset, source, lat, lon, static_path)
        if any(need.input.keyword == "frc_urb2d" for need in required):
            # The fraction weighs each urban category by URBPARM.TBL's FRC_URB;
            # the run's urban model must read the same table bytes.
            group = "lcz" if int(_value(cfg, "use_wudapt_lcz")) == 1 else "urban"
            built = (provenance.get(group) or {}).get("urbparm_sha256")
            run_table = urban_table_sha256(cfg)
            if built != run_table:
                raise ConfigurationRefusal(
                    "surface_statics", str(source),
                    f"FRC_URB2D was estimated with the urban table of sha256 "
                    f"{built}, and this run's urban model reads {run_table} "
                    "(urban_table_dir / urban_ucm_generation), so the staged "
                    "fractions would weigh the categories by another table",
                    "the default urban table, or a surface statics file built "
                    "with the run's table")
        for need in required:
            item = need.input
            if item.kind == "derived":
                # Not read from the file: the contract's own value (see the
                # input's source), recorded as such in the receipt.
                inputs[item.keyword], receipt_inputs[item.keyword] = _derived(
                    item, cfg, context, n_cells)
                continue
            if item.kind == "flag":
                if item.variable not in dataset.ncattrs():
                    raise ConfigurationRefusal(
                        "surface_statics", str(source),
                        f"{need.selector} reads {item.keyword} and the file "
                        f"records no {item.variable}",
                        f"a surface statics file built with {need.scheme}'s inputs")
                value = int(dataset.getncattr(item.variable))
                if item.allowed is not None and value not in item.allowed:
                    raise ConfigurationRefusal(
                        "surface_statics", str(source),
                        f"{item.variable} is {value}, not {list(item.allowed)}: "
                        f"{item.source}", "a file whose inputs the builder staged")
                inputs[item.keyword] = value
                receipt_inputs[item.keyword] = {"variable": item.variable,
                                                "value": value}
                continue
            if item.variable not in dataset.variables:
                raise ConfigurationRefusal(
                    "surface_statics", str(source),
                    f"{need.selector} reads {item.keyword} per cell and the "
                    f"file carries no {item.variable}",
                    f"`woof hex surface-statics` with the {need.scheme} fields")
            variable = dataset.variables[item.variable]
            dims = tuple(variable.dimensions)
            ok = (len(dims) == 2 and dims[1] == "nCells" if item.kind == "categories"
                  else dims == ("nCells",))
            want = "(<categories>, nCells)" if item.kind == "categories" else "(nCells,)"
            if not ok:
                raise ValueError(
                    f"{item.variable} dimensions {variable.dimensions} != {want}")
            values = np.ascontiguousarray(
                np.asarray(variable[:]), dtype=np.dtype(item.dtype))
            if values.shape[-1:] != (n_cells,):
                raise ValueError(
                    f"{item.variable} has {values.shape} cells, the mesh {n_cells}")
            if not np.all(np.isfinite(values)):
                raise FloatingPointError(f"{item.variable} carries non-finite values")
            try:
                _check_allowed(item, values, str(source))
            except ValueError as error:
                raise ConfigurationRefusal(
                    "surface_statics", str(source), str(error),
                    "a file whose inputs the builder staged") from None
            values.setflags(write=False)
            inputs[item.keyword] = values
            receipt_inputs[item.keyword] = {
                "variable": item.variable, **_array_identity(values),
                **({"cells_set": int(np.count_nonzero(values))}
                   if item.keyword == "lakemask" else {}),
            }
    receipt = {
        "path": str(source),
        "file_sha256": sha256(source.read_bytes()).hexdigest(),
        "schema": SCHEMA,
        "required": [
            {"scheme": need.scheme, "selector": need.selector,
             "keyword": need.input.keyword, "variable": need.input.variable,
             "source": need.input.source}
            for need in required],
        "inputs": receipt_inputs,
        "provenance": provenance,
    }
    return inputs, receipt


def _verify_open(dataset, source, lat, lon, static_path) -> dict[str, Any]:
    """The sidecar's own checks (schema, cells, parent static); returns its
    provenance."""

    schema = getattr(dataset, "schema", None)
    if schema != SCHEMA:
        raise ConfigurationRefusal(
            "surface_statics", str(source),
            f"the file's schema is {schema!r}, not {SCHEMA!r}",
            "a file written by `woof hex surface-statics`")
    if not ("latCell" in dataset.variables and "lonCell" in dataset.variables
            and same_cells(dataset.variables["latCell"][:],
                           dataset.variables["lonCell"][:], lat, lon)):
        raise ConfigurationRefusal(
            "surface_statics", str(source),
            "the file was built on other cells than this run's mesh (its "
            "latCell/lonCell are not the mesh's, in the mesh's order), so "
            "each value would land on another cell",
            "the surface statics file of this run's mesh")
    provenance = json.loads(getattr(dataset, "provenance_json", "{}"))
    if static_path is not None:
        # Two statics can share every cell centre and still differ in the
        # land use the mask and fractions were built from.
        run_static = sha256(Path(static_path).expanduser().resolve(
            strict=True).read_bytes()).hexdigest()
        if provenance.get("parent_static_sha256") != run_static:
            raise ConfigurationRefusal(
                "surface_statics", str(source),
                "the file was built from another static file than this "
                f"run's ({provenance.get('parent_static', 'unrecorded')}, "
                f"sha256 {provenance.get('parent_static_sha256')}, against "
                f"{run_static}), so its per-cell values describe another "
                "land use", "the surface statics file built from this run's --static")
    return provenance


def verify_sidecar(path: str | Path, *, latitude_rad, longitude_rad,
                   static_path: str | Path | None = None) -> dict[str, Any]:
    """Hold a surface statics file to this run's cells and static (schema,
    ``latCell``/``lonCell`` in the mesh's order, the static it was built
    from); returns its provenance."""

    import netCDF4

    source = Path(path).expanduser().resolve(strict=True)
    lat = np.asarray(latitude_rad, dtype=np.float64).reshape(-1)
    lon = np.asarray(longitude_rad, dtype=np.float64).reshape(-1)
    with netCDF4.Dataset(source, "r") as dataset:
        return _verify_open(dataset, source, lat, lon, static_path)


def seal(cfg, given: Mapping[str, Any] | None, *, n_columns: int,
         table_mavail: bool = True) -> dict[str, Any]:
    """Hold a constructor's surface inputs to exactly the selection's set.

    The sealed constructor's half of the contract: what ``cfg`` reads must be
    present (never defaulted) and nothing else may ride along.  Arrays come
    back as read-only host copies of the contract's dtype and ``(n_columns,)``
    shape; flags as ints.
    """

    given = {} if given is None else dict(given)
    required = required_inputs(cfg, table_mavail=table_mavail)
    names = [need.input.keyword for need in required]
    missing = [name for name in names if name not in given]
    extra = sorted(name for name in given if name not in names)
    if missing or extra:
        raise ValueError(
            f"surface inputs must be exactly {names} for this selection "
            f"(missing {missing}, extra {extra}); a scheme's per-cell input is "
            "never defaulted, and one no scheme reads is never accepted")
    sealed: dict[str, Any] = {}
    for need in required:
        item = need.input
        value = given[item.keyword]
        if item.kind == "flag":
            if isinstance(value, (bool, np.bool_)) or int(value) != value:
                raise ValueError(f"{item.keyword} must be an integer flag")
            if item.allowed is not None and int(value) not in item.allowed:
                raise ValueError(
                    f"{item.keyword}={int(value)} is not one of {list(item.allowed)}: "
                    f"{item.source}")
            sealed[item.keyword] = int(value)
            continue
        array = np.asarray(value)
        if item.kind == "derived" and item.frames:
            ok = (array.ndim == 3 and array.shape[-1] == int(n_columns)
                  if item.frames == 1 else array.ndim == 1)
            if array.dtype != np.dtype(item.dtype) or not ok:
                raise ValueError(f"{item.keyword} must be {item.dtype} "
                                 f"{'[records, fields, columns]' if item.frames == 1 else 'one-dimensional'}, "
                                 f"got {array.dtype}{list(array.shape)}")
            if not np.all(np.isfinite(array)):
                raise ValueError(f"{item.keyword} must be finite")
            array = np.array(array, copy=True, order="C")
            array.setflags(write=False)
            sealed[item.keyword] = array
            continue
        shape_ok = (array.ndim == 2 and array.shape[0] >= 1
                    and array.shape[1] == int(n_columns)
                    if item.kind == "categories" else array.shape == (int(n_columns),))
        if array.dtype != np.dtype(item.dtype) or not shape_ok:
            raise ValueError(
                f"{item.keyword} must be {item.dtype}"
                f"[{'nLandCat, ' if item.kind == 'categories' else ''}{int(n_columns)}], "
                f"got {array.dtype}{list(array.shape)}")
        if item.kind == "categories" and (
                np.any(array < 0) or np.any(array > np.float32(1.0 + 1e-6))):
            raise ValueError(f"{item.keyword} fractions must lie in [0, 1]")
        if not np.all(np.isfinite(array)):
            raise ValueError(f"{item.keyword} must be finite")
        _check_allowed(item, array, "the sealed surface inputs")
        array = np.array(array, copy=True, order="C")
        array.setflags(write=False)
        sealed[item.keyword] = array
    return sealed


def contract_table() -> list[dict[str, Any]]:
    """The contract as rows (docs, ``woof hex physics`` listings and tests)."""

    rows = []
    for row in CONTRACT:
        for cfg in _probe_configs(row):
            for item in row.inputs(cfg):
                rows.append({"scheme": row.scheme, "selector": row.selector,
                             "keyword": item.keyword, "variable": item.variable,
                             "staged": item.staged,
                             "source": item.source if item.staged else item.needs})
    unique = []
    for entry in rows:
        if entry not in unique:
            unique.append(entry)
    return unique


def _probe_configs(row: SchemeInputs):
    # The inputs of a row at its widest (every switch of the scheme on).
    from types import SimpleNamespace

    yield SimpleNamespace(use_lakedepth=1, mosaic_lu=1, mosaic_soil=1,
                          sf_urban_physics=1, use_wudapt_lcz=0, aer_opt=2,
                          aer_aod550_opt=2, aer_angexp_opt=2, aer_ssa_opt=2,
                          aer_asy_opt=2, topo_shading=1)
    if row.scheme == "urban":
        yield SimpleNamespace(sf_urban_physics=1, use_wudapt_lcz=1)


# ---------------------------------------------------------------------------
# orographic statics: superset matching
# ---------------------------------------------------------------------------
def match_statics_source(fields: Sequence[str],
                         sources: Sequence[Mapping[str, Any]]
                         ) -> Mapping[str, Any] | None:
    """The mesh file source that carries every one of ``fields``.

    An exact match wins; otherwise the first source whose variables are a
    SUPERSET serves, with its ``variables`` cut to exactly ``fields`` so the
    reader reads (and the seam receives) only the statics the selection names.
    ``None`` when no single source carries them all.
    """

    wanted = set(fields)
    for source in sources:
        if wanted == set(source["variables"]):
            return source
    for source in sources:
        variables = dict(source["variables"])
        if wanted <= set(variables):
            cut = dict(source)
            cut["variables"] = {name: variables[name] for name in variables
                                if name in wanted}
            return cut
    return None
