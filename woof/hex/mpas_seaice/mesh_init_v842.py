"""MPAS-Seaice v8.4.2's ``seaice_init_mesh`` (``src/core_seaice/shared/mpas_seaice_mesh.F:53-615``) on the device.

What the sea ice's init does to the mesh it reads, before anything else (:func:`initialize`):

- ``rescale_mesh`` (cold start, a sphere): every cell, vertex and edge position put on the sea ice's
  ``earthRadius`` (6371229 m) as ``(x / sqrt(x**2 + y**2 + z**2)) * newRadius``; ``areaCell`` and the kite
  areas as ``(a / oldRadius**2) * newRadius**2``, ``areaTriangle`` re-summed from the kites in
  ``vertexDegree`` order, ``dvEdge`` and ``dcEdge`` as ``(d / oldRadius) * newRadius``; the mesh's
  ``sphere_radius`` becomes ``earthRadius``. Run even when the mesh is on that radius already (v8.4.2 does:
  the words may move by rounding). A restart instead refuses a sphere on another radius (v8.4.2 stops);
- ``coriolis_parameter`` (``config_calculate_coriolis``): ``fVertex = 2 omega sin(latVertex)``, the kernel
  in ``mesh_init_v842.cu``; RKIND 8's binary64 ``sin`` is glibc 2.39's under the opt-in
  (``WOOF_GLIBC239_LIBM64=1``, the oracle's words; exact mode needs it) and the correctly rounded one in
  corrected mode without it (within an ulp of glibc's);
- ``init_boundary``: ``interiorVertex`` (every one of a solve vertex's ``vertexDegree`` cells is a real
  cell, ``1 <= iCell <= nCells``), ``interiorCell`` (no neighbour past ``nCells``) and ``interiorEdge``
  (neither cell past ``nCells``) on the solve elements, and ``blockIDout`` (the block's id, 0 here: one
  block).

The pools hold MPAS's layout: C-order of the Fortran arrays with the missing element last, the connectivity
1-based with a missing neighbour as ``nCells + 1`` (as the framework reads a 0). Each step is IEEE-rounded
elementwise arithmetic in the Fortran's order (a square, the sums left to right, a quotient, a product), so
CUDA, Metal and the host give the same words. RKIND 8 only (the column package's precision).
"""
from __future__ import annotations

from functools import lru_cache
from importlib.resources import files
from pathlib import Path

import numpy as np

from woof import quirk_corrections
from woof.hex.errors import ConfigurationRefusal

#: mpas_seaice_constants.F's earthRadius and omega
EARTH_RADIUS = 6371229.0
OMEGA = 7.29212e-5
COMPILE_OPTIONS = ("--std=c++17", "--fmad=false", "--ftz=false", "--prec-div=true", "--prec-sqrt=true")
MODULE_OPTIONS = COMPILE_OPTIONS
SOURCE_FILES = ("src/core_seaice/shared/mpas_seaice_mesh.F:53-615",)
_BLOCK = 128


def _refuse(knob: str, value, reason: str, declaration: str):
    raise ConfigurationRefusal(knob=knob, value=value, reason=reason, declaration=declaration)


def trig(configs: dict) -> str:
    """The binary64 ``sin`` the Coriolis parameter calls: ``'glibc'`` (the opt-in) or ``'cr'`` (corrected
    mode without it); exact mode without the opt-in is refused by name."""
    from woof.hex.mpas_ice import rkind
    if rkind.trig64():
        return "glibc"
    if quirk_corrections.all_on(configs):
        return "cr"
    _refuse(quirk_corrections.MODE_KEY, "exact",
            rkind.trig_refusal("the sea ice's coriolis_parameter calls glibc's double sin"),
            "config_physics_mode = 'correct' (the correctly rounded sin), WOOF_GLIBC239_LIBM64=1 for word-exact "
            "parity, or config_calculate_coriolis = .false.")


def module_source(trig_kind: str = "cr") -> str:
    import woof.core.kernels as kernels
    root = Path(kernels.__file__).parent
    body = files("woof.hex.mpas_seaice").joinpath("mesh_init_v842.cu").read_text(encoding="utf-8")
    prelude = "#define MPAS_RKIND8 1\n"
    if trig_kind == "glibc":
        from woof.core import glibc239_gpu
        prelude += "#define SI_TRIG_GLIBC 1\n" + glibc239_gpu.header_text()
    return prelude + (root / "f64cr.cuh").read_text(encoding="utf-8") + "\n" + body


def _route() -> str | None:
    """The process's glibc-named trig (glibc239_gpu.route): a cache key, so glibc and exact-cr kernels never mix."""
    from woof.core import glibc239_gpu
    return glibc239_gpu.route()


@lru_cache(maxsize=None)
def _module_on(device: int, options: tuple[str, ...], trig_kind: str, route: str | None = None):
    import cupy as cp
    from woof.nvrtc_ptx_cache import compile_using_nvrtc

    image, _ = compile_using_nvrtc(module_source(trig_kind), options, None, f"seaice_mesh_init_v842_{trig_kind}.cu")
    with cp.cuda.Device(device):
        module = cp.cuda.function.Module()
        module.load(image.encode() if isinstance(image, str) else image)
    return module


def _unit(r, x, y, z, n: int, radius: float) -> None:
    """``(old / sqrt(oldX**2 + oldY**2 + oldZ**2)) * newRadius`` on elements ``0..n-1``, in place."""
    ox, oy, oz = x[:n].copy(), y[:n].copy(), z[:n].copy()
    norm = r.sqrt(ox * ox + oy * oy + oz * oz)
    x[:n] = (ox / norm) * radius
    y[:n] = (oy / norm) * radius
    z[:n] = (oz / norm) * radius


def rescale_mesh(mesh: dict, configs: dict, *, restart: bool = False) -> None:
    """``rescale_mesh`` on the ``mesh`` pool (device float64 arrays); ``configs['mesh:sphere_radius']`` is
    the file's ``sphere_radius`` and becomes ``earthRadius``."""
    import cupy as cp
    if not configs.get("mesh:on_a_sphere", False):
        return
    old = float(configs["mesh:sphere_radius"])
    if restart:
        if old != EARTH_RADIUS:
            _refuse("sphere_radius", old, "rescale_mesh: inconsistent radii (v8.4.2 stops on a restart whose "
                    f"sphere is not earthRadius {EARTH_RADIUS})", "a restart on the sea ice's own sphere")
        return
    new = EARTH_RADIUS
    n_cells, n_edges, n_vertices = int(mesh["nCells"]), int(mesh["nEdges"]), int(mesh["nVertices"])
    old2, new2 = old ** 2, new ** 2
    _unit(cp, mesh["xCell"], mesh["yCell"], mesh["zCell"], n_cells, new)
    mesh["areaCell"][:n_cells] = (mesh["areaCell"][:n_cells] / old2) * new2
    _unit(cp, mesh["xVertex"], mesh["yVertex"], mesh["zVertex"], n_vertices, new)
    kites = mesh["kiteAreasOnVertex"]
    kites[:n_vertices] = (kites[:n_vertices] / old2) * new2
    total = cp.zeros(n_vertices, dtype=np.float64)
    for k in range(int(mesh["vertexDegree"])):
        total = total + kites[:n_vertices, k]
    mesh["areaTriangle"][:n_vertices] = total
    _unit(cp, mesh["xEdge"], mesh["yEdge"], mesh["zEdge"], n_edges, new)
    mesh["dvEdge"][:n_edges] = (mesh["dvEdge"][:n_edges] / old) * new
    mesh["dcEdge"][:n_edges] = (mesh["dcEdge"][:n_edges] / old) * new
    configs["mesh:sphere_radius"] = new


def coriolis_parameter(mesh: dict, configs: dict) -> None:
    """``coriolis_parameter``: ``fVertex`` on ``1..nVertices`` when ``config_calculate_coriolis``."""
    import cupy as cp
    if not configs.get("config_calculate_coriolis", True):
        return
    from woof.hex.mpas_ocean.tend_v842 import launch_options
    n = int(mesh["nVertices"])
    if n <= 0:
        return
    kind = trig(configs)
    f = _module_on(cp.cuda.Device().id, launch_options(), kind,
                   _route() if kind == "glibc" else None).get_function("seaice_coriolis_parameter_v842")
    f(((n + _BLOCK - 1) // _BLOCK,), (_BLOCK,), (mesh["fVertex"], mesh["latVertex"], np.float64(OMEGA),
                                                 np.int32(n)))


def init_boundary(mesh: dict, boundary: dict) -> None:
    """``init_boundary``: ``interiorVertex``, ``interiorCell``, ``interiorEdge`` and ``blockIDout``."""
    import cupy as cp
    n_cells = int(mesh["nCells"])
    nv, nc, ne = int(mesh["nVerticesSolve"]), int(mesh["nCellsSolve"]), int(mesh["nEdgesSolve"])
    cov = mesh["cellsOnVertex"][:nv]
    real = (cov >= 1) & (cov <= n_cells)
    boundary["interiorVertex"][:nv] = (real.sum(axis=1) == int(mesh["vertexDegree"])).astype(np.int32)
    coc = mesh["cellsOnCell"][:nc]
    on = cp.arange(coc.shape[1])[None, :] < mesh["nEdgesOnCell"][:nc, None]
    boundary["interiorCell"][:nc] = (~cp.any(on & (coc > n_cells), axis=1)).astype(np.int32)
    coe = mesh["cellsOnEdge"][:ne]
    boundary["interiorEdge"][:ne] = (~cp.any(coe > n_cells, axis=1)).astype(np.int32)
    if boundary.get("blockIDout") is not None:
        boundary["blockIDout"][...] = 0


def initialize(pools: dict, configs: dict, *, restart: bool = False) -> None:
    """``seaice_init_mesh``: :func:`rescale_mesh`, :func:`coriolis_parameter`, :func:`init_boundary`."""
    mesh = pools["mesh"]
    if mesh["xCell"].dtype != np.float64:
        _refuse("precision", str(mesh["xCell"].dtype), "the sea ice's mesh init is ported at RKIND 8 (the column "
                "package's precision)", "float64 pools")
    rescale_mesh(mesh, configs, restart=restart)
    coriolis_parameter(mesh, configs)
    init_boundary(mesh, pools["boundary"])


__all__ = ["EARTH_RADIUS", "OMEGA", "coriolis_parameter", "init_boundary", "initialize", "rescale_mesh", "trig"]
