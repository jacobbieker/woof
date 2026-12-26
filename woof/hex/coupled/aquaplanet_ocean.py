"""An all-ocean MPAS-Ocean v8.4.2 init file on an MPAS mesh, for ``--ocean-mode mpas-ocean`` (X1), opt-in.

The X1 coupling (:mod:`.hex_atmosphere`) is built and gated first on an
aquaplanet: every cell of the atmosphere's mesh is ocean, so the copy mapper
is the identity and no culler is needed. :func:`build` writes the ocean's
start for that case from any MPAS mesh file (an atmosphere grid or static
file serves; its own vertical levels are ignored):

- a flat bottom at ``depth`` metres, every column ``nVertLevels`` deep
  (``maxLevelCell = nVertLevels``), the levels from v8.4.2's
  ``ocn_generate_vertical_grid`` (:func:`woof.hex.mpas_ocean.init_v842.vertical_grid`,
  ``uniform`` or one of its fixed grids) times the depth, as the idealised
  init cases lay out their reference column
  (``ocn_init_reference_columns``) and their layers
  (``ocn_compute_layerThickness_zMid_from_bottomDepth``);
- a horizontally uniform temperature and salinity column:
  ``T(z) = t_bottom + (t_surface - t_bottom) * exp(z / e_folding)`` at each
  layer's middle (``z`` negative down), salinity ``salinity``; at rest;
- ``fCell`` as ``2 * Omega * sin(latCell)`` where the mesh file has none
  (an atmosphere grid carries ``fEdge`` and ``fVertex`` only).

It is written with :func:`woof.hex.mpas_ocean.stream_io_v842.write_output`
(the ``input`` stream's members) and read back by the run as any init file.
Nothing on a default path calls this.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

#: MPAS's rotation rate (mpas_constants' omega)
OMEGA = 7.29212e-5
#: the aquaplanet column's defaults
DEFAULTS = {"n_levels": 10, "depth": 1000.0, "vertical_grid": "uniform", "t_surface": 26.0, "t_bottom": 4.0,
            "e_folding": 300.0, "salinity": 35.0, "start_time": "2022-09-26_00:00:00"}


def build(mesh_path, out_path, *, n_levels: int = DEFAULTS["n_levels"], depth: float = DEFAULTS["depth"],
          vertical_grid: str = DEFAULTS["vertical_grid"], t_surface: float = DEFAULTS["t_surface"],
          t_bottom: float = DEFAULTS["t_bottom"], e_folding: float = DEFAULTS["e_folding"],
          salinity: float = DEFAULTS["salinity"], start_time: str = DEFAULTS["start_time"]) -> Path:
    """Write the aquaplanet ocean's init file for ``mesh_path`` to ``out_path``; returns it."""
    import cupy as cp

    from woof.hex.mpas_ocean import init_v842, stream_io_v842
    from woof.verify.mpas_ocean_tend_oracle import PRECISIONS
    if int(n_levels) < 1 or not depth > 0.0 or not e_folding > 0.0:
        raise ValueError("an aquaplanet column needs n_levels >= 1, depth > 0 and e_folding > 0")
    real = PRECISIONS["r8"]
    config = {**stream_io_v842.default_config(), "config_start_time": start_time}
    host, geometry = stream_io_v842.read_input(mesh_path, config=config, precision="r8", n_vert_levels=int(n_levels))
    if not geometry["mesh:on_a_sphere"]:
        raise ValueError(f"{mesh_path} is not a mesh on a sphere: the aquaplanet is a global ocean")
    m, vm, st, tr = host["mesh"], host["verticalMesh"], host["state"], host["tracers"]
    nc, nl = int(m["nCells"]), int(n_levels)
    if np.all(m["fCell"][:nc] == 0):
        m["fCell"][:nc] = 2.0 * OMEGA * np.sin(m["latCell"][:nc])
    pools = stream_io_v842.device_pools(host)
    dm, dvm, dst, dtr = pools["mesh"], pools["verticalMesh"], pools["state"], pools["tracers"]
    il = cp.empty(nl + 1, real)
    init_v842.vertical_grid(vertical_grid, il)
    init_v842._launch("r8", "ocn_init_reference_columns_v842", 1, (
        dm["refBottomDepth"], dvm["refZMid"], None, il, real(depth), np.int32(nl)))
    dm["bottomDepth"][:nc] = real(depth)
    dm["maxLevelCell"][:nc] = nl
    if dm.get("vertCoordMovementWeights") is not None:
        dm["vertCoordMovementWeights"][...] = real(1.0)
    z_mid = cp.zeros_like(dst["layerThickness"])
    init_v842.thickness_from_bottom_depth(
        layer_thickness=dst["layerThickness"], z_mid=z_mid, ref_bottom_depth=dm["refBottomDepth"],
        bottom_depth=dm["bottomDepth"], max_level_cell=dm["maxLevelCell"], n=nc)
    dvm["restingThickness"][...] = dst["layerThickness"]
    # the column, horizontally uniform (host arithmetic: one column, broadcast)
    z = cp.asnumpy(dvm["refZMid"])[:nl].astype(np.float64)
    temperature = real(t_bottom) + (real(t_surface) - real(t_bottom)) * np.exp(z / real(e_folding))
    active = dtr["activeTracers"]
    it, isal = int(dtr["index_temperature"]) - 1, int(dtr["index_salinity"]) - 1
    active[:nc, :nl, it] = cp.asarray(np.broadcast_to(temperature, (nc, nl)))
    active[:nc, :nl, isal] = real(salinity)
    dst["normalVelocity"][...] = real(0.0)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    attributes = {"model_name": "woof hex ocean", "core_name": "ocean", "version": "8.4.2",
                  "on_a_sphere": "YES", "sphere_radius": geometry["mesh:sphere_radius"], "is_periodic": "NO",
                  "x_period": 0.0, "y_period": 0.0,
                  "woof_aquaplanet": (f"flat {depth:g} m, {nl} {vertical_grid} levels, T {t_surface:g}->{t_bottom:g} "
                                      f"degC (e-folding {e_folding:g} m), S {salinity:g}, at rest; from "
                                      f"{Path(mesh_path).name}")}
    stream_io_v842.write_output(out_path, pools=pools, members=[("stream", "input")], attributes=attributes,
                                config=config)
    return out_path


__all__ = ["DEFAULTS", "OMEGA", "build"]
