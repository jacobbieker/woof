"""One building map at every scale: who carries a column's buildings.

``urban_scale_opt`` (woof's own option, default off) makes one domain's
buildings the business of exactly one scheme per column:

* ``1``, the per-domain rule.  A domain coarser than ``urban_scale_dx_m``
  hands its product to the urban canopy scheme (``urban_param_file``), and
  :func:`woof.config._validate_urban_scale` refuses obstacles there.  A
  finer one hands it to the resolved obstacles (``obstacle_file``): the
  canopy scheme that ``sf_urban_physics`` still runs on its urban land-use
  columns gets ``FRC_URB2D = 0`` wherever the obstacle product has a
  building, so the same buildings are not counted twice.
* ``2``, the grey-zone split (``woof buildings --split-resolved``): the
  resolved half in ``obstacle_file``, the sub-grid half in
  ``urban_param_file``, checked to be one pair.  The canopy scheme keeps
  the sub-grid buildings.  A column whose buildings are all resolved has
  ``HGT_URB2D = 0``, where ``urban_var_init`` would fall back to the
  URBPARM table: it gets ``FRC_URB2D = 0`` instead.

The masks are built once, on the host, from the products at urban
initialisation (CUDA and Metal alike).  The canopy scheme's own kernels are
unchanged: they already run nothing on a column with no urban fraction.
With everything sub-grid, option 2 clears nothing, so it runs as the canopy
scheme alone on the unsplit product.  With everything resolved, it clears
what option 1 clears on the same domain.
"""
from __future__ import annotations

import json

import numpy as np


def _product(path, what):
    from woof.static.buildings import read_product
    try:
        return read_product(path)
    except (OSError, ValueError) as exc:
        raise ValueError(
            f"urban_scale_opt: {what} {str(path)!r} is not a readable "
            f"woof-buildings.v1 product ({exc})") from exc


def canopy_clear_mask(cfg, shape) -> np.ndarray | None:
    """The (ny, nx) columns where the canopy scheme gets no urban fraction,
    or None where ``urban_scale_opt`` leaves the canopy scheme as it is."""
    option = int(getattr(cfg, "urban_scale_opt", 0) or 0)
    if not option:
        return None
    spacing = max(float(cfg.dx), float(cfg.dy))
    if option == 1 and spacing > float(cfg.urban_scale_dx_m):
        return None                         # the canopy scheme carries all
    resolved = _product(cfg.obstacle_file, "obstacle_file")
    if tuple(resolved.shape) != tuple(shape):
        raise ValueError(
            f"urban_scale_opt: obstacle_file is {resolved.shape}, the "
            f"domain {tuple(shape)}")
    built = np.asarray(resolved.lambda_p) > 0
    if option == 1:
        return built
    subgrid = _product(cfg.urban_param_file, "urban_param_file")
    a = resolved.receipt.get("urban_split") or {}
    b = subgrid.receipt.get("urban_split") or {}
    if (a.get("role"), b.get("role")) != ("resolved", "subgrid") \
            or not a.get("pair") or a.get("pair") != b.get("pair"):
        raise ValueError(
            "urban_scale_opt = 2 needs the two halves of one split (woof "
            "buildings --split-resolved): obstacle_file must be its resolved "
            "product and urban_param_file its sub-grid product, with one "
            f"pair id; got roles {a.get('role')!r}/{b.get('role')!r}, pairs "
            f"{a.get('pair')!r}/{b.get('pair')!r}")
    if tuple(subgrid.shape) != tuple(shape):
        raise ValueError(
            f"urban_scale_opt: urban_param_file is {subgrid.shape}, the "
            f"domain {tuple(shape)}")
    return built & ~(np.asarray(subgrid.lambda_p) > 0)


def clear_canopy(urban, cfg) -> dict | None:
    """Set ``FRC_URB2D = 0`` on :func:`canopy_clear_mask`'s columns of the
    built ``UrbanState`` (in place) and print the receipt."""
    import cupy as cp

    field = urban.fields["frc_urb2d"]
    mask = canopy_clear_mask(cfg, tuple(field.shape))
    if mask is None:
        return None
    frc = np.asarray(cp.asnumpy(field), np.float32)
    cleared = mask & (frc > 0)
    if cleared.any():
        frc = np.where(cleared, np.float32(0.0), frc).astype(np.float32)
        field[...] = cp.asarray(frc)
    receipt = dict(grid_id=getattr(cfg, "grid_id", None),
                   urban_scale_opt=int(cfg.urban_scale_opt),
                   columns_with_resolved_buildings=int(mask.sum()),
                   canopy_columns_cleared=int(cleared.sum()),
                   canopy_columns_kept=int((frc > 0).sum()))
    print("[urban_scale] " + json.dumps(receipt), flush=True)
    return receipt
