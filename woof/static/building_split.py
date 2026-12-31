"""One building map at every scale: the grey-zone per-building split.

Between the urban canopy schemes' scale (buildings much smaller than a
cell, ``sf_urban_physics`` reading ``URB_PARAM``) and the resolved-obstacle
scale (``obstacle_opt``), a grid of 50 to 500 m sees some buildings whole
and others as sub-grid texture.  :func:`split_rasters` cuts one set of
building-height rasters in two, building by building:

* a *building* is a 4-connected block of building pixels (height > 0): two
  pixels sharing an edge belong to one building, so terraces and courtyard
  blocks go together and every wall face lies inside exactly one building;
* a building is *resolved* when the square root of its plan area is at
  least ``min_cells`` grid spacings (``sqrt(dx dy)``); the others are
  *sub-grid*.

The resolved buildings become an obstacle product (``obstacle_file``); the
sub-grid ones a product whose ``URB_PARAM`` the urban scheme reads
(``urban_param_file``).  Each pixel of building goes to exactly one of the
two, open ground stays open in both and unknown pixels stay unknown, so
every sum :func:`woof.static.buildings.aggregate` takes (plan area, wall
area, frontal area per direction, building volume per height bin) adds up:
resolved plus sub-grid is the whole.  :func:`budget` checks that and
reports the split; nothing is counted twice and nothing is lost.

The two limits are the single schemes: with nothing resolved the sub-grid
rasters are the input rasters themselves (and the obstacle product holds
no building); with everything resolved the resolved rasters are.
"""
from __future__ import annotations

import hashlib
import json
import math
from typing import Sequence

import numpy as np

from woof.static.buildings import (BuildingMorphology, HeightRaster,
                                   _grid_key, _mosaic)

#: Relative tolerance of the budget's closure (float32 planes, float64 sums).
BUDGET_RTOL = 1.0e-5

#: The budget's terms: name -> what it sums (m2 or m3 over the domain).
BUDGET_TERMS = ("plan_area_m2", "wall_area_m2", "frontal_x_m2",
                "frontal_y_m2", "frontal_d45_m2", "frontal_d135_m2",
                "volume_m3")


def _labels(height: np.ndarray):
    from scipy import ndimage
    building = np.isfinite(height) & (height > 0)
    # The default structure is the 4-connected cross: an edge-sharing pair
    # is one building, a corner-sharing pair (no shared wall) is two.
    labels, count = ndimage.label(building)
    return labels, count


def split_raster(raster: HeightRaster, *, min_length_m: float):
    """``(resolved, subgrid, counts)`` of one raster: buildings whose
    ``sqrt(plan area) >= min_length_m`` go to ``resolved``, the rest to
    ``subgrid``; each pixel of the other kind becomes open ground (0) and
    unknown pixels stay unknown (NaN) in both."""
    h = raster.height
    labels, count = _labels(h)
    if count:
        pixels = np.bincount(labels.ravel(), minlength=count + 1)
        length = np.sqrt(pixels * (raster.px * raster.py))
        big = length >= min_length_m
        big[0] = False
        mask = big[labels]
    else:
        big = np.zeros(1, bool)
        mask = np.zeros(h.shape, bool)
    finite = np.isfinite(h)
    resolved = np.where(mask, h, np.where(finite, np.float32(0.0), h))
    subgrid = np.where(mask, np.float32(0.0), h)
    n_resolved = int(big.sum())

    def like(values):
        return HeightRaster(values.astype(np.float32), raster.x0, raster.y0,
                            raster.px, raster.py, raster.crs, raster.sources)
    return like(resolved), like(subgrid), dict(
        buildings=int(count), resolved=n_resolved,
        subgrid=int(count) - n_resolved)


def split_rasters(rasters: Sequence[HeightRaster], grid, *,
                  min_cells: float):
    """Split building rasters for ``grid`` (any grid :func:`aggregate`
    takes, with ``dx``/``dy``) into resolved and sub-grid rasters.

    Rasters on one pixel lattice are mosaicked first, as :func:`aggregate`
    does, so a building that crosses two tiles is one building.  Returns
    ``(resolved, subgrid, receipt)``.
    """
    min_cells = float(min_cells)
    if not (math.isfinite(min_cells) and min_cells >= 0):
        raise ValueError(f"min_cells must be a number >= 0, got {min_cells!r}")
    spacing = math.sqrt(float(grid.dx) * float(grid.dy))
    min_length = min_cells * spacing
    groups: dict = {}
    for raster in rasters:
        groups.setdefault(_grid_key(raster), []).append(raster)
    resolved, subgrid = [], []
    counts = dict(buildings=0, resolved=0, subgrid=0)
    for members in groups.values():
        r, s, c = split_raster(_mosaic(members), min_length_m=min_length)
        resolved.append(r)
        subgrid.append(s)
        for key in counts:
            counts[key] += c[key]
    receipt = dict(min_cells=min_cells, grid_spacing_m=spacing,
                   min_length_m=min_length, **counts)
    return resolved, subgrid, receipt


def _totals(morph: BuildingMorphology) -> dict:
    area = np.asarray(morph.sampled_area, np.float64)
    plan = np.asarray(morph.lambda_p, np.float64) * area
    wall = (np.asarray(morph.lambda_b, np.float64)
            - np.asarray(morph.lambda_p, np.float64)) * area
    volume = (np.asarray(morph.bldg_hist, np.float64)
              * np.asarray(morph.bldg_hbin, np.float64)).sum(axis=0) * area
    out = {"plan_area_m2": plan, "wall_area_m2": wall, "volume_m3": volume}
    for name in ("frontal_x", "frontal_y", "frontal_d45", "frontal_d135"):
        out[name + "_m2"] = np.asarray(getattr(morph, name), np.float64) * area
    return out


def budget(full: BuildingMorphology, resolved: BuildingMorphology,
           subgrid: BuildingMorphology, *, rtol: float = BUDGET_RTOL) -> dict:
    """The drag and heat budget of a split: each term summed over the
    domain for the whole, resolved and sub-grid morphologies, the resolved
    share, and the closure ``|whole - resolved - subgrid|`` (domain total
    and worst cell, relative to the whole).  Frontal area is the drag term
    both schemes read (form drag ``Cd`` times frontal area); plan, wall and
    volume are the heat-exchanging surfaces and the heat-storing mass.
    ``closed`` is False when any term misses ``rtol``, or when the three
    disagree on the sampled ground."""
    if not (full.shape == resolved.shape == subgrid.shape):
        raise ValueError("budget needs three morphologies on one grid")
    ground = np.asarray(full.sampled_area, np.float64)
    same_ground = bool(np.array_equal(full.sampled_area, resolved.sampled_area)
                       and np.array_equal(full.sampled_area,
                                          subgrid.sampled_area))
    t_full, t_res, t_sub = (_totals(m) for m in (full, resolved, subgrid))
    terms, closed = {}, same_ground
    for name in BUDGET_TERMS:
        whole = float(t_full[name].sum())
        res = float(t_res[name].sum())
        sub = float(t_sub[name].sum())
        cell = np.abs(t_full[name] - t_res[name] - t_sub[name])
        scale = max(abs(whole), 1e-12)
        total_err = abs(whole - res - sub) / scale
        cell_err = float(cell.max() / max(float(np.abs(t_full[name]).max()),
                                         1e-12)) if cell.size else 0.0
        ok = total_err <= rtol and cell_err <= rtol
        closed = closed and ok
        terms[name] = dict(whole=whole, resolved=res, subgrid=sub,
                           resolved_share=(res / whole if whole else 0.0),
                           closure=total_err, worst_cell=cell_err)
    return dict(closed=bool(closed), rtol=rtol, sampled_ground=same_ground,
                ground_m2=float(ground.sum()), terms=terms)


def split_identity(receipt: dict) -> str:
    """The id both products of one split carry (``urban_split.pair``)."""
    blob = json.dumps(receipt, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:16]
