"""E3SM v3.2.0 MPAS-Ocean's vertical Lagrangian remap (config_vert_advection_method = 'remap').

E3SM steps the layers as Lagrangian ones (no vertical transport), then
regrids them to z-star and remaps the normal velocity and the tracers
(``ocn_remap_vert_state``). The grids are here (vertical_remap.cu); the column
remap is an external library in E3SM, PPR (Darren Engwirda,
https://github.com/dengwirda/PPR). PPR's licence allows no compensation
through use of the software, and distribution as part of a commercial system
only by arrangement with its author, so no part of it, or of a port of it, is
in this repository, its wheels or its sdists.

The remap therefore needs an add-on the user fetches: this module loads it
from ``WOOF_PPR_DIR`` when ``WOOF_ENABLE_PPR=1`` is set and its interface
version and digest are the ones pinned below, and otherwise refuses
``config_vert_advection_method`` by name.

The add-on is a directory holding the package ``woof_ppr``, which offers
``INTERFACE`` (an int) and ``remap(fields, depth_now, depth_new, top, bottom, *,
order, limiter)``: for each column c, the cell means of every field in levels
``top[c]..bottom[c]`` (1-based) moved in place from the layers bounded by
``depth_now[c]`` to those bounded by ``depth_new[c]``. Fields are binary64
device arrays (columns, levels[, values]) and the depths (columns, levels+1).

The state also holds ``layerThicknessLag`` at both time levels (E3SM's
verticalRemapPKG), which a driver shifts with the other fields.
"""
from __future__ import annotations

import hashlib
import importlib.util
import os
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

from woof.hex.errors import ConfigurationRefusal

KNOB = "config_vert_advection_method"
ENABLE, DIRECTORY = "WOOF_ENABLE_PPR", "WOOF_PPR_DIR"
#: the add-on this version is tested with: its interface and the digest of its code
INTERFACE = 1
DIGEST = "c4a804c21a991f8415300586d7bcd60bddf28bca45a9dd963304275d8de3d311"
SOURCE = ("the optional/ppr directory of https://github.com/jacobbieker/woof, branch addon/ppr, commit "
          "076c3ff465b182af6ee3a68f0e1e9d04fc7c4d1d")
TERMS = ("PPR's licence: free for private, research and institutional use, no compensation may be received through "
         "use of the software, and distribution as part of a commercial system only by direct arrangement with its "
         "author")
ORDERS = (1, 2, 3, 5)
LIMITERS = ("monotonic", "weno", "none")


def on(configs: dict) -> bool:
    return str(configs.get(KNOB, "flux-form")).strip() == "remap"


def digest(root: Path) -> str:
    """SHA-256 over the add-on's code: each file's name and SHA-256, by name."""
    package = root / "woof_ppr"
    files = sorted(p for p in package.rglob("*") if p.suffix in (".py", ".cu"))
    lines = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(root).as_posix()}\n" for p in files]
    return hashlib.sha256("".join(lines).encode()).hexdigest()


def unavailable_reason() -> str | None:
    """Why the add-on would not load, or None."""
    where = f"get it from {SOURCE}, read its terms, then set {ENABLE}=1 and {DIRECTORY} to that directory"
    if os.environ.get(ENABLE) != "1":
        return (f"vertical remapping needs the PPR add-on, which is not part of WOOF ({TERMS}). To use it, {where}")
    named = os.environ.get(DIRECTORY)
    if not named:
        return f"{ENABLE}=1 but {DIRECTORY} is not set; {where}"
    root = Path(named)
    if not (root / "woof_ppr" / "__init__.py").is_file():
        return f"{DIRECTORY}={named} holds no woof_ppr package; {where}"
    found = digest(root)
    if found != DIGEST:
        return (f"the PPR add-on in {named} is not the one this version is tested with (digest {found[:16]}, "
                f"expected {DIGEST[:16]}); {where}")
    return None


def addon():
    """The add-on's package, or a refusal naming the option. The directory is
    read and checked once per process."""
    if os.environ.get(ENABLE) == "1" and os.environ.get(DIRECTORY):
        return _load(os.environ[DIRECTORY])
    raise _refusal(unavailable_reason(), f"{KNOB} = 'flux-form'")


def _refusal(reason: str, declaration: str) -> ConfigurationRefusal:
    return ConfigurationRefusal(knob=KNOB, value="remap", reason=reason, declaration=declaration)


@lru_cache(maxsize=None)
def _load(named: str):
    reason = unavailable_reason()
    if reason is not None:
        raise _refusal(reason, f"{KNOB} = 'flux-form'")
    package = Path(named).resolve() / "woof_ppr"
    held = sys.modules.get("woof_ppr")
    if held is None:
        # by its path, so nothing else in the directory becomes importable
        spec = importlib.util.spec_from_file_location("woof_ppr", package / "__init__.py",
                                                      submodule_search_locations=[str(package)])
        held = importlib.util.module_from_spec(spec)
        sys.modules["woof_ppr"] = held
        try:
            spec.loader.exec_module(held)
        except BaseException:
            del sys.modules["woof_ppr"]
            raise
    if Path(held.__file__).resolve().parent != package:
        raise _refusal(f"woof_ppr was already imported from {held.__file__}, not {package.parent}",
                       f"one {DIRECTORY} per process")
    if held.INTERFACE != INTERFACE:
        raise _refusal(f"the PPR add-on has interface {held.INTERFACE}, not {INTERFACE}", f"the add-on from {SOURCE}")
    return held


def check_config(configs: dict) -> None:
    """Refuse, by name, a remap option the lane does not run."""
    method = str(configs.get(KNOB, "flux-form")).strip()
    if method == "flux-form":
        return

    def refuse(knob, value, reason, declaration):
        raise ConfigurationRefusal(knob=knob, value=value, reason=reason, declaration=declaration)

    if method != "remap":
        refuse(KNOB, method, "E3SM stops: not a vertical advection method", f"{KNOB} = 'flux-form' | 'remap'")
    if str(configs.get("config_time_integrator", "split_explicit_ab2")).strip() == "RK4":
        refuse(KNOB, method, "E3SM stops: vertical remap is not supported for RK4", f"{KNOB} = 'flux-form'")
    order = int(configs.get("config_vert_remap_order", 3))
    if order not in ORDERS:
        refuse("config_vert_remap_order", order, "E3SM stops: not a remap order", "config_vert_remap_order = 1|2|3|5")
    limiter = str(configs.get("config_remap_limiter", "monotonic")).strip()
    if limiter not in LIMITERS:
        refuse("config_remap_limiter", limiter, "E3SM stops: not a remap limiter",
               "config_remap_limiter = " + " | ".join(repr(x) for x in LIMITERS))
    interval = int(configs.get("config_vert_remap_interval", 0))
    if interval > 1:
        refuse("config_vert_remap_interval", interval, "E3SM counts the steps since the last remap in a module "
               "variable no restart file holds; the lane remaps every step", "config_vert_remap_interval = 0")
    if configs.get("config_use_freq_filtered_thickness", False):
        refuse("config_use_freq_filtered_thickness", True, "E3SM remaps the cell fields highFreqThickness and "
               "lowFreqDivergence in its loop over edges, past the end of both arrays",
               f"{KNOB} = 'flux-form', or config_use_freq_filtered_thickness = .false.")
    addon()


def remap_state(*, mesh: dict, state: dict, tracers, vertical_mesh: dict, diagnostics: dict, configs: dict,
                launch) -> None:
    """``ocn_remap_vert_state`` on time level 2, after ``layerThicknessLag@2``
    has taken the Lagrangian thickness (the caller's stage)."""
    import cupy as cp
    remap = addon().remap  # before anything moves
    m, st, i32 = mesh, state, np.int32
    nc, ne, nl = int(m["nCells"]), int(m["nEdges"]), int(m["nVertLevels"])
    st["layerThicknessLag@2"][...] = st["layerThickness@2"]
    c_now, c_new = (cp.empty((nc, nl + 1)) for _ in range(2))
    e_now, e_new = (cp.empty((ne, nl + 1)) for _ in range(2))
    launch("ocn_remap_cells_e3sm", nc + 1, (
        st["layerThickness@2"], c_now, c_new, vertical_mesh["restingThickness"], m["bottomDepth"], m["minLevelCell"],
        m["maxLevelCell"], i32(nc), i32(nl)))
    launch("ocn_remap_edges_e3sm", ne, (
        e_now, e_new, c_now, c_new, st["layerThickness@2"], diagnostics["layerThicknessEdgeMean"], m["cellsOnEdge"],
        m["minLevelEdgeBot"], m["maxLevelEdgeTop"], m["maxLevelCell"], i32(ne), i32(nc), i32(nl)))
    how = {"order": int(configs.get("config_vert_remap_order", 3)),
           "limiter": str(configs.get("config_remap_limiter", "monotonic")).strip()}
    remap([st["normalVelocity@2"][:ne]], e_now, e_new, m["minLevelEdgeBot"][:ne], m["maxLevelEdgeTop"][:ne], **how)
    remap([tracers[:nc]], c_now, c_new, m["minLevelCell"][:nc], m["maxLevelCell"][:nc], **how)


def vertical_velocity(*, dt: float, mesh: dict, thickness, thickness_lag, diagnostics: dict, launch) -> None:
    """``ocn_diagnostic_solve_vertVel_remap``: vertVelocityTop from the interfaces' move."""
    m = mesh
    nc = int(m["nCells"])
    launch("ocn_remap_vertical_velocity_e3sm", nc, (
        diagnostics["vertVelocityTop"], thickness, thickness_lag, m["bottomDepth"], m["minLevelCell"],
        m["maxLevelCell"], np.int32(nc), np.int32(m["nVertLevels"]), np.float64(dt)))
