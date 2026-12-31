"""Build a ``woof-buildings.v1`` product for one WRF domain (``woof buildings``).

The door from real data to the resolved obstacles (``obstacle_opt = 1``)
and to the gridded urban morphology: it takes one domain of a WPS namelist,
range-reads the GEM-15 ``dsm``/``dtm`` blocks under it (cached per user, the
same cache the terrain uses), reads any footprint files the caller names,
and aggregates them onto the domain's own mass cells
(:func:`woof.static.buildings.aggregate` through
:class:`woof.static.buildings.ProjectionGrid`).

Building heights come from the height chain ``heights`` names
(:mod:`woof.static.building_heights`; ``"auto"``, the default, is national
lidar where published, then GEM-15, then GHSL, all non-ODbL), and are used
in one of two ways, chosen by what the caller gives:

* heights only: the chain's nDSM (``dsm - dtm``) filtered by
  :func:`woof.static.buildings.ndsm_heights` (height window, minimum object
  area), on the chain's own lattice (a GEM-15 alone: its 15 m UTM lattice);
* footprints (with or without heights): the footprint polygons are burned on
  one UTM lattice over the domain (``resolution_m``) with their own height,
  else the chain's nDSM median over their own pixels, else storeys x storey
  height, else ``default_height_m``.  Trees and other non-buildings in the
  nDSM never become obstacles on this route: only footprints are burned.

ODbL footprints (Overture, Microsoft, OpenStreetMap) are read only with
``allow_odbl`` (``--allow-odbl``).

Nothing here knows a place: the domain comes from the namelist and the
footprints from files the caller names or from the Overture fetch.  Every contributing source's
licence and attribution go into the product (``BUILDING_SOURCES``).
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Sequence

import numpy as np

from woof.static import building_heights as bh
from woof.static.buildings import (BUILDING_SOURCES, HeightRaster,
                                   LES_BIN_EDGES, ProjectionGrid,
                                   TALL_BIN_EDGES, _mosaic,
                                   aggregate, gem15_building_rasters,
                                   rasterize_footprints, read_footprints,
                                   utm_raster, write_product)

#: Default footprint lattice: a quarter of the grid spacing, but never
#: coarser than this, so a house-sized footprint still covers pixels and
#: the wall and frontal areas are not lost to the pixel size.
MAX_DEFAULT_RESOLUTION_M = 5.0
#: Largest footprint lattice built in one piece (pixels); a bigger domain
#: names a coarser ``resolution_m`` (``--resolution``).
MAX_LATTICE_PIXELS = 150_000_000

def domain_bbox(grid, *, halo_cells: float = 2.0, samples: int = 64):
    """Lon/lat box around a domain's mass cells plus ``halo_cells``.

    The perimeter of the cell-edge rectangle (WRF's 1-based mass points sit
    at x = i + 1, so the cells span x in [0.5, nx + 0.5]) is sampled
    densely and mapped through the domain's own ``ij_to_latlon``, so a
    curved projected edge is enclosed.
    """
    from woof.static.highres_fetch import FootprintBBox

    nx, ny = int(grid.e_we) - 1, int(grid.e_sn) - 1
    lo, hx, hy = 0.5 - halo_cells, nx + 0.5 + halo_cells, ny + 0.5 + halo_cells
    t = np.linspace(0.0, 1.0, samples)
    xs = np.concatenate([lo + (hx - lo) * t, np.full(samples, hx),
                         hx - (hx - lo) * t, np.full(samples, lo)])
    ys = np.concatenate([np.full(samples, lo), lo + (hy - lo) * t,
                         np.full(samples, hy), hy - (hy - lo) * t])
    lat, lon = grid.ij_to_latlon(xs, ys)
    lat, lon = np.asarray(lat, np.float64), np.asarray(lon, np.float64)
    if float(np.ptp(lon)) > 180.0:
        raise ValueError("the domain crosses the antimeridian or contains "
                         "a pole; build its buildings product in pieces "
                         "that do neither")
    return FootprintBBox(float(lat.min()), float(lat.max()),
                         float(lon.min()), float(lon.max()))


def parse_footprint_spec(spec: str) -> tuple[Path, str]:
    """``PATH`` or ``PATH:SOURCE`` (a :data:`BUILDING_SOURCES` key)."""
    path, sep, source = str(spec).rpartition(":")
    if sep and source in BUILDING_SOURCES:
        return Path(path), source
    if sep and source and "/" not in source and "\\" not in source:
        raise ValueError(f"unknown footprint source {source!r} in {spec!r}; "
                         f"choose one of {sorted(BUILDING_SOURCES)}")
    return Path(spec), "user"


def parse_ndsm_spec(spec: str) -> tuple[Path, Path, str]:
    """``DSM,DTM`` or ``DSM,DTM:SOURCE`` (a :data:`BUILDING_SOURCES` key)."""
    body, source = str(spec), "lidar-ndsm"
    head, sep, tail = body.rpartition(":")
    if sep and tail in BUILDING_SOURCES:
        body, source = head, tail
    parts = body.split(",")
    if len(parts) != 2 or not all(parts):
        raise ValueError(f"--ndsm {spec!r} is not DSM,DTM[:SOURCE]")
    return Path(parts[0]), Path(parts[1]), source


def _lonlat_crs(crs) -> bool:
    if crs in ("OGC:CRS84", "EPSG:4326"):
        return True
    from pyproj import CRS
    return bool(CRS.from_user_input(crs).is_geographic)


def _read_in_box(path: Path, source: str, bbox):
    """A footprint file's footprints that touch ``bbox`` (lon/lat)."""
    from woof.static.buildings import _bbox_hit

    footprints, crs = read_footprints(path, source=source)
    if _lonlat_crs(crs):
        box = (bbox.lon_min, bbox.lat_min, bbox.lon_max, bbox.lat_max)
    else:
        from pyproj import Transformer
        tr = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
        # Densified edges: projected parallels curve, so the corners alone
        # can miss part of the box.
        box = tuple(float(v) for v in tr.transform_bounds(
            bbox.lon_min, bbox.lat_min, bbox.lon_max, bbox.lat_max,
            densify_pts=64))
    return [fp for fp in footprints if _bbox_hit(fp, box)], crs


def _sub_window(window: HeightRaster, bounds, pad: int = 1):
    """The part of ``window`` under ``bounds`` (x0, y0, x1, y1 in its
    CRS) plus ``pad`` pixels, or None when they do not meet."""
    rows, cols = window.shape
    minx, miny, maxx, maxy = bounds
    c0 = max(0, int(math.floor((minx - window.x0) / window.px)) - pad)
    c1 = min(cols, int(math.ceil((maxx - window.x0) / window.px)) + pad)
    r0 = max(0, int(math.floor((window.y0 - maxy) / window.py)) - pad)
    r1 = min(rows, int(math.ceil((window.y0 - miny) / window.py)) + pad)
    if c1 <= c0 or r1 <= r0:
        return None
    return HeightRaster(window.height[r0:r1, c0:c1],
                        window.x0 + c0 * window.px,
                        window.y0 - r0 * window.py, window.px, window.py,
                        window.crs, window.sources)


def _ndsm_medians_for(footprints, crs, windows, resolution_m):
    """GEM-15 nDSM median over each height-less footprint's own pixels,
    from the first window that has one (NaN elsewhere).

    The median is read around each footprint on the window's lattice split
    by up to 4 (nearest, so no height is invented), so a footprint smaller
    than a 15 m pixel still finds its pixels; only the few pixels under
    the footprint are split, never the whole window.
    """
    from woof.static.buildings import (_footprint_median,
                                       _transform_footprints)

    medians = np.full(len(footprints), np.nan)
    need = [n for n, fp in enumerate(footprints) if math.isnan(fp.height)]
    for window in windows:
        todo = [n for n in need if math.isnan(medians[n])]
        if not todo:
            break
        factor = min(4, max(1, int(math.ceil(window.px / resolution_m))))
        moved = _transform_footprints([footprints[n] for n in todo], crs,
                                      window.crs)
        for n, fp in zip(todo, moved):
            sub = _sub_window(window, fp.bounds())
            if sub is None:
                continue
            fine = sub.supersampled(factor)
            medians[n] = _footprint_median(
                fp, np.asarray(fine.height, np.float64), fine)
    return medians


def _one_lattice(windows: Sequence[HeightRaster], bbox):
    """GEM-15 windows as rasters :func:`aggregate` can mosaic.

    GEM-15 cells share one 15 m lattice within a UTM zone, but cells either
    side of a zone edge are on different lattices and overlap; such windows
    are resampled (nearest, the taller value where they overlap) onto one
    15 m UTM lattice over the domain.  Windows of one zone pass unchanged.
    """
    from woof.static.buildings import _same_crs
    if all(_same_crs(w.crs, windows[0].crs) for w in windows[1:]):
        return list(windows)
    from rasterio.enums import Resampling
    from rasterio.transform import from_origin
    from rasterio.warp import reproject

    like = utm_raster(bbox.lon_min, bbox.lat_min, bbox.lon_max,
                      bbox.lat_max, windows[0].px)
    out = np.full(like.shape, np.nan, np.float32)
    for w in windows:
        part = np.full(like.shape, np.nan, np.float32)
        reproject(np.asarray(w.height, np.float32), part,
                  src_transform=from_origin(w.x0, w.y0, w.px, w.py),
                  src_crs=w.crs, src_nodata=np.nan,
                  dst_transform=from_origin(like.x0, like.y0, like.px,
                                            like.py),
                  dst_crs=like.crs, dst_nodata=np.nan,
                  resampling=Resampling.nearest)
        out = np.fmax(out, part)
    sources = tuple(sorted({s for w in windows for s in w.sources}))
    return [HeightRaster(out, like.x0, like.y0, like.px, like.py, like.crs,
                         sources)]


def _default_resolution(dx: float, dy: float) -> float:
    return max(1.0, min(min(dx, dy) / 4.0, MAX_DEFAULT_RESOLUTION_M))


def build_domain_buildings(grid, output, *, footprints: Sequence = (),
                           gem15: bool = True, cache_root=None,
                           offline: bool = False,
                           resolution_m: float | None = None,
                           storey_height_m: float = 3.0,
                           default_height_m: float | None = None,
                           min_area_m2: float = 200.0,
                           grid_note: str = "", urlopen=None, index=None,
                           overture: str | None = None,
                           overture_filesystem=None,
                           overture_parts: bool | None = None,
                           tall_bins: bool = False,
                           heights: str | None = None,
                           allow_odbl: bool = False, ndsm: Sequence = (),
                           split_min_cells: float | None = None,
                           subgrid_output=None) -> tuple[Path, dict]:
    """Write the buildings product of one WRF domain (``grid``, a
    :class:`woof.static.projection.ProjectedGrid`) to ``output``.

    ``footprints`` holds ``(path, source)`` pairs.  ``resolution_m`` is
    the footprint lattice spacing (default a quarter of the smaller grid
    spacing, between 1 m and :data:`MAX_DEFAULT_RESOLUTION_M`); a lattice
    over :data:`MAX_LATTICE_PIXELS` refuses and asks for a coarser one.  Returns ``(path, receipt)``; the receipt
    (also stored in the product) names the box, the GEM-15 windows, the
    footprint counts and where each building's height came from.
    ``overture`` (a release id or ``"latest"``) first fetches the Overture
    Maps buildings under the domain plus a halo into ``cache_root`` (see
    :mod:`woof.static.overture`) and adds them as an ``overture`` file;
    its provenance sidecar goes into the receipt.  ``overture_parts`` also
    fetches the ``building_part`` rows and burns them as a layer that
    replaces the buildings beneath it (see :func:`rasterize_footprints`), so
    towers keep their setbacks, crowns and spires.  ``None`` (the default)
    follows ``overture``: on whenever Overture is fetched; ``False`` keeps
    the buildings-only product of earlier releases; ``True`` needs
    ``overture``.  ``tall_bins``
    keeps 20 m height bins from 300 to 600 m (:data:`TALL_BIN_EDGES`) so a
    crown or mast above 300 m is not averaged into one 300-400 m bin; off
    by default (the product keeps the default 47 bins).

    ``heights`` names the height chain (:data:`woof.static.building_heights.
    HEIGHT_CHOICES`; default ``"auto"``, or ``"none"`` when ``gem15`` is
    False, which is kept as the older spelling of ``"none"``).  ``ndsm``
    holds ``(dsm_path, dtm_path, source)`` user surface and terrain models
    that come first in the chain.  ``allow_odbl`` must be True for any ODbL
    footprints (``overture``, or ``footprints`` tagged ``overture``,
    ``microsoft`` or ``osm``).

    ``split_min_cells`` (opt-in) splits the buildings for the grey zone
    (:mod:`woof.static.building_split`): ``output`` then holds only the
    buildings at least that many grid spacings across (for
    ``obstacle_file``) and ``subgrid_output`` the rest (for
    ``urban_param_file``); both receipts carry the split's drag and heat
    budget, which must close.
    """
    model = ProjectionGrid(grid)
    receipt = {"grid": dict(nx=model.nx, ny=model.ny, dx=model.dx, dy=model.dy)}
    bbox = domain_bbox(grid)
    return _build(model, bbox, domain_bbox(grid, halo_cells=4.0).padded(0.001),
                  receipt, output, footprints=footprints, gem15=gem15,
                  cache_root=cache_root, offline=offline,
                  resolution_m=resolution_m, storey_height_m=storey_height_m,
                  default_height_m=default_height_m, min_area_m2=min_area_m2,
                  grid_note=grid_note, urlopen=urlopen, index=index,
                  overture=overture, overture_filesystem=overture_filesystem,
                  overture_parts=overture_parts, tall_bins=tall_bins,
                  heights=heights, allow_odbl=allow_odbl, ndsm=ndsm,
                  split_min_cells=split_min_cells,
                  subgrid_output=subgrid_output)


def _resolve_heights(heights, gem15: bool) -> str:
    if heights is None:
        return "auto" if gem15 else "none"
    if heights not in bh.HEIGHT_CHOICES:
        raise ValueError(f"unknown heights {heights!r}; choose one of "
                         f"{', '.join(bh.HEIGHT_CHOICES)}")
    if not gem15 and heights != "none":
        raise ValueError(f"gem15=False (--no-gem15) means heights='none'; "
                         f"it conflicts with heights={heights!r}")
    return heights


def _warn(receipt, tier, exc) -> None:
    receipt.setdefault("height_chain_skipped", {})[tier] = str(exc)
    print(f"[static.buildings] {tier} not used: {exc}", file=sys.stderr,
          flush=True)


def _fill(base, extra, receipt, tier):
    if extra is None:
        return base
    if base is None:
        receipt.setdefault("height_chain", []).append(
            dict(tier=tier, pixels=int(np.isfinite(extra.height).sum())))
        return extra
    merged, n = bh.fill_holes(base, extra)
    receipt.setdefault("height_chain", []).append(dict(tier=tier, pixels=n))
    return merged


def _holes(raster) -> bool:
    return raster is None or not bool(np.isfinite(raster.height).all())


def _build(model, bbox, fetch_box, receipt, output, *, footprints, gem15,
           cache_root, offline, resolution_m, storey_height_m,
           default_height_m, min_area_m2, grid_note, urlopen, index,
           overture, overture_filesystem, overture_parts=None,
           tall_bins=False, post=None, heights=None, allow_odbl=False,
           ndsm=(), split_min_cells=None, subgrid_output=None):
    """The model-independent part of a product build: heights from GEM-15
    and footprints over ``bbox`` (lon/lat), aggregated onto ``model``.
    ``fetch_box`` is the Overture request box (``bbox`` plus a halo);
    ``post`` may rewrite the aggregated morphology before it is written."""
    footprints = list(footprints)
    if (split_min_cells is None) != (subgrid_output is None):
        raise ValueError("the grey-zone split needs both split_min_cells "
                         "and subgrid_output (--split-resolved with "
                         "--subgrid-output)")
    if split_min_cells is not None and post is not None:
        raise ValueError("the grey-zone split runs on WRF-route domains "
                         "only, not on a hex mesh")
    heights = _resolve_heights(heights, gem15)
    asked = {source for _, source in footprints}
    if overture is not None:
        asked.add("overture")
    odbl = bh.require_odbl_opt_in(asked, allow_odbl)
    if odbl:
        receipt["odbl_attribution"] = odbl
    receipt["heights"] = heights
    if overture_parts is None:
        overture_parts = overture is not None
    if overture_parts and overture is None:
        raise ValueError("overture_parts needs overture (a release id or "
                         "'latest')")
    if heights == "none" and not footprints and overture is None \
            and not ndsm:
        raise ValueError("nothing to build from: give footprint files "
                         "(--footprints, --overture --allow-odbl), surface "
                         "and terrain models (--ndsm), or a height source "
                         "(--heights)")
    for name, value in (("storey_height_m", storey_height_m),
                        ("default_height_m", default_height_m)):
        if value is not None and not (math.isfinite(value) and value > 0):
            raise ValueError(f"{name} must be > 0, got {value!r}")
    if resolution_m is None:
        resolution_m = _default_resolution(model.dx, model.dy)
    if not (math.isfinite(resolution_m) and resolution_m > 0):
        raise ValueError(f"resolution_m must be > 0, got {resolution_m!r}")
    receipt.update(bbox=dict(lat_min=bbox.lat_min, lat_max=bbox.lat_max,
                             lon_min=bbox.lon_min, lon_max=bbox.lon_max),
                   footprint_resolution_m=float(resolution_m))
    from woof.static.highres_production import default_highres_cache_root
    root = Path(cache_root) if cache_root else default_highres_cache_root()
    if overture is not None:
        from woof.static.overture import fetch_overture_buildings
        got, sidecar = fetch_overture_buildings(
            fetch_box, root / "overture", release=overture, offline=offline,
            filesystem=overture_filesystem)
        footprints.append((got, "overture"))
        receipt["overture"] = sidecar
        if overture_parts:
            # The same release as the buildings just fetched (or cached).
            part_path, part_side = fetch_overture_buildings(
                fetch_box, root / "overture", release=sidecar["release"],
                offline=offline, filesystem=overture_filesystem, parts=True)
            receipt["overture_parts"] = part_side
    if heights == "3dbag":
        got, side = bh.fetch_3dbag(fetch_box, root, offline=offline)
        footprints.append((got, "3dbag"))
        receipt["3dbag"] = side
    # Alone, the nDSM drops objects under min_area_m2; with footprints
    # (which decide what is a building) it only supplies heights.
    min_area = 0.0 if (footprints or overture is not None) else min_area_m2
    if ndsm and heights == "gem15":
        raise ValueError("--ndsm goes with the height chain (--heights "
                         "auto, a single non-GEM-15 source, or none), not "
                         "with --heights gem15")
    base: HeightRaster | None = None
    user: HeightRaster | None = None
    for dsm_path, dtm_path, source in ndsm:
        if source not in BUILDING_SOURCES:
            raise KeyError(f"unknown building source {source!r}")
        if source in bh.ODBL_SOURCES:
            raise ValueError(f"{source} is a footprint source, not a "
                             "surface and terrain model")
        rasters_u, recs = gem15_building_rasters(
            [dsm_path], [dtm_path], source=source, min_area_m2=min_area)
        receipt.setdefault("ndsm_files", []).extend(recs)
        user = (rasters_u[0] if user is None
                else bh.fill_holes(user, rasters_u[0])[0])
    auto = heights == "auto"
    if heights in ("auto", "scotland-lidar", "ea-lidar") and _holes(base):
        which = (("scotland-lidar", "ea-lidar") if auto else (heights,))
        try:
            lidar, rec = bh.national_lidar(
                bbox, resolution_m, root, which=which, offline=offline,
                min_area_m2=min_area, max_pixels=MAX_LATTICE_PIXELS)
            if rec:
                receipt["national_lidar"] = rec
            base = _fill(base, lidar, receipt, "national-lidar")
        except (OSError, bh.HeightSourceRefusal) as exc:
            if not auto:
                raise
            _warn(receipt, "national-lidar", exc)
        if not auto and base is None:
            raise ValueError(f"{heights} publishes no data under this domain")
    gem15_alone = heights == "gem15"
    use_gem15 = gem15_alone or (auto and _holes(base))
    if auto and use_gem15:
        from woof.static.gem15 import fallback_reason
        reason = fallback_reason(bbox, "gem15-dsm")
        if reason:
            _warn(receipt, "gem15", reason)
            use_gem15 = False
    windows: list[HeightRaster] = []
    if use_gem15:
        from woof.static import gem15 as g15
        fetched, gem = {}, {}
        for source_id in ("gem15-dsm", "gem15-dtm"):
            files, manifest = g15.fetch_gem15_windows(
                bbox, root, source_id, urlopen=urlopen, offline=offline,
                index=index)
            fetched[source_id] = [item.path for item in files]
            gem[source_id] = dict(
                windows=[item.receipt() for item in files],
                unpublished_squares=[
                    f"{lat}/{lon}" for lat, lon
                    in manifest.get("gem15_unpublished_squares", ())])
        windows, gem["ndsm"] = gem15_building_rasters(
            fetched["gem15-dsm"], fetched["gem15-dtm"],
            min_area_m2=0.0 if footprints else min_area_m2)
        receipt["gem15"] = gem
    if not gem15_alone:
        if windows:
            base = _fill(base, _mosaic(_one_lattice(windows, bbox)), receipt,
                         "gem15")
        if heights == "ghsl" or (auto and _holes(base)):
            try:
                ghsl, rec = bh.fetch_ghsl(bbox, root, offline=offline,
                                          max_pixels=MAX_LATTICE_PIXELS)
                receipt["ghsl"] = rec
                base = _fill(base, ghsl, receipt, "ghsl")
            except (OSError, bh.HeightSourceRefusal) as exc:
                if not auto or base is None:
                    raise
                _warn(receipt, "ghsl", exc)
        if user is not None:
            # The user's own models come first: laid over the chain, on the
            # chain's lattice, so the chain still covers the rest of the box.
            if base is None:
                base = _fill(None, user, receipt, "ndsm")
            else:
                base, n = bh.fill_holes(base, user, over=True)
                receipt.setdefault("height_chain", []).insert(
                    0, dict(tier="ndsm", pixels=n))
        windows = [base] if base is not None else []
    if not footprints:
        if not windows:
            raise ValueError("no height source publishes data under this "
                             "domain and no footprints were given")
        rasters = (_one_lattice(windows, bbox) if gem15_alone
                   else list(windows))
    else:
        like = utm_raster(bbox.lon_min, bbox.lat_min, bbox.lon_max,
                          bbox.lat_max, resolution_m)
        if like.height.size > MAX_LATTICE_PIXELS:
            raise ValueError(
                f"a {resolution_m:g} m footprint lattice over this domain "
                f"has {like.height.size:,} pixels (most "
                f"{MAX_LATTICE_PIXELS:,}); pass a coarser --resolution "
                "(footprints much smaller than it are lost or grown to a "
                "pixel) or build the product for a smaller domain")
        rasters, files = [], []
        part_fps, part_crs = [], None
        if overture_parts:
            part_fps, part_crs = _read_in_box(Path(part_path), "overture",
                                              bbox)
        for path, source in footprints:
            fps, crs = _read_in_box(Path(path), source, bbox)
            medians = (_ndsm_medians_for(fps, crs, windows, resolution_m)
                       if windows else None)
            ndsm_sources = tuple(sorted({s for w in windows
                                         for s in w.sources})) or \
                ("gem15-ndsm",)
            # The nDSM source joins only when a building whose height it
            # gave shows on the lattice (rasterize_footprints decides).
            burnt, burn = rasterize_footprints(
                fps, crs, like, storey_height_m=storey_height_m,
                default_height_m=default_height_m, ndsm_medians=medians,
                ndsm_sources=ndsm_sources, parts=part_fps,
                parts_crs=part_crs)
            rasters.append(burnt)
            files.append(dict(burn, file=Path(path).name, source=source,
                              crs=str(crs)))
        receipt["footprint_files"] = files
    if split_min_cells is not None:
        return _write_split(rasters, model, receipt, output, subgrid_output,
                            min_cells=split_min_cells, tall_bins=tall_bins,
                            grid_note=grid_note)
    morph = (aggregate(rasters, model, bin_edges=TALL_BIN_EDGES) if tall_bins
             else aggregate(rasters, model))
    if post is not None:
        morph = post(morph, receipt)
    path = write_product(output, morph, grid_note=grid_note,
                         extra_receipt=receipt)
    return path, receipt


def _write_split(rasters, model, receipt, output, subgrid_output, *,
                 min_cells, tall_bins, grid_note):
    """Write the resolved (``output``) and sub-grid (``subgrid_output``)
    products of the grey-zone split; refuse a budget that does not close."""
    import json

    from woof.static import building_split as bs

    if Path(output).resolve() == Path(subgrid_output).resolve():
        raise ValueError("--subgrid-output must differ from --output")
    edges = TALL_BIN_EDGES if tall_bins else LES_BIN_EDGES
    full = aggregate(rasters, model, bin_edges=edges)
    res_r, sub_r, split = bs.split_rasters(rasters, model,
                                           min_cells=min_cells)
    resolved = aggregate(res_r, model, bin_edges=edges)
    subgrid = aggregate(sub_r, model, bin_edges=edges)
    split["budget"] = report = bs.budget(full, resolved, subgrid)
    if not report["closed"]:
        raise ValueError(
            "the grey-zone split's budget does not close (resolved plus "
            "sub-grid is not the whole): " + json.dumps(report["terms"]))
    pair = bs.split_identity(split)
    receipt["urban_split"] = dict(split, pair=pair, role="resolved",
                                  subgrid_output=str(subgrid_output))
    path = write_product(output, resolved, grid_note=grid_note,
                         extra_receipt=receipt)
    sub_receipt = dict(receipt, urban_split=dict(
        split, pair=pair, role="subgrid", resolved_output=str(output)))
    write_product(subgrid_output, subgrid, grid_note=grid_note,
                  extra_receipt=sub_receipt)
    return path, receipt


# --------------------------------------------------------------------------
# Hex (MPAS) meshes: ``woof buildings --hex-mesh``
# --------------------------------------------------------------------------

#: Latitude beyond which a hex product is refused (the footprint lattice is
#: lon/lat bounded UTM, as for a projected domain).
HEX_MAX_ABS_LAT_DEG = 84.0


def _wrap_lon_deg(lon_rad):
    return (np.degrees(np.asarray(lon_rad, np.float64)) + 180.0) % 360.0 - 180.0


def hex_obstacle_free_cells(arrays) -> np.ndarray:
    """Cells an obstacle may not stand on: ``bdyMaskCell > 0`` on a
    limited-area mesh, and every cell beside one of those or beside the
    mesh's open edge (a missing neighbour), the rule
    :func:`woof.hex.obstacles.host_mesh_from_driver` applies to the run.
    Nothing on a global mesh."""
    mask = arrays.get("bdyMaskCell")
    n = int(np.asarray(arrays["areaCell"]).size)
    if mask is None or not (np.asarray(mask) > 0).any():
        return np.zeros(n, bool)
    free = np.asarray(mask).reshape(-1)[:n] > 0
    coc = np.asarray(arrays["cellsOnCell"], np.int64)
    neoc = np.asarray(arrays["nEdgesOnCell"], np.int64)
    used = np.arange(coc.shape[1])[None, :] < neoc[:, None]
    outside = used & ((coc < 0) | (coc >= n))
    beside = used & ~outside & free[np.clip(coc, 0, n - 1)]
    return free | outside.any(axis=1) | beside.any(axis=1)


def build_hex_buildings(mesh, output, *, bbox=None, halo_cells: float = 2.0,
                        footprints: Sequence = (), gem15: bool = True,
                        cache_root=None, offline: bool = False,
                        resolution_m: float | None = None,
                        storey_height_m: float = 3.0,
                        default_height_m: float | None = None,
                        min_area_m2: float = 200.0, grid_note: str = "",
                        urlopen=None, index=None,
                        overture: str | None = None,
                        overture_filesystem=None,
                        overture_parts: bool | None = None,
                        tall_bins: bool = False,
                        heights: str | None = None,
                        allow_odbl: bool = False,
                        ndsm: Sequence = ()) -> tuple[Path, dict]:
    """Write the ``(1, nCells)`` buildings product of a hex mesh to ``output``.

    ``mesh`` is a :class:`woof.hex.mesh.Mesh` (MPAS names in ``arrays``,
    ``sphere_radius`` in ``attrs``, the Earth-scaled static overlaid on the
    grid as the forecast reads it).  The same GEM-15 and footprint pipeline
    as :func:`build_domain_buildings` runs over the lon/lat box of the cells
    that may hold obstacles (a limited-area mesh: ``bdyMaskCell == 0``;
    ``bbox`` restricts them further and a global mesh needs it) plus
    ``halo_cells`` mean spacings; only the cells in that box take part in the
    aggregation, the rest of a big mesh is not touched.  On a limited-area
    mesh the cells :func:`hex_obstacle_free_cells` names are cleared, so the
    product itself keeps the boundary rings, the cells beside them and the
    mesh's open edge free of obstacles (the run's own mask would ignore them
    anyway).  The product records the mesh's identity, so another mesh of the
    same size is refused at attach time.

    ``overture_parts``, ``tall_bins``, ``heights``, ``allow_odbl`` and
    ``ndsm`` are those of :func:`build_domain_buildings` (parts follow
    ``overture`` by default).

    ``bbox`` is a :class:`woof.static.highres_fetch.FootprintBBox`.
    """
    from woof.static.buildings import (VoronoiGrid, clear_cells, mesh_identity,
                                       scatter_cells)
    from woof.static.highres_fetch import FootprintBBox

    a = mesh.arrays
    radius = float(mesh.attrs.get("sphere_radius", 0.0))
    if not radius > 1000.0:
        raise ValueError(
            f"the mesh's sphere_radius is {radius:g}: a unit-sphere grid file "
            "carries no metres; pass the run's Earth-scaled static with the grid")
    lat = np.asarray(a["latCell"], np.float64)
    lon = np.asarray(a["lonCell"], np.float64)
    area = np.asarray(a["areaCell"], np.float64)
    n_cells = int(lat.size)
    lat_deg, lon_deg = np.degrees(lat), _wrap_lon_deg(lon)
    free = hex_obstacle_free_cells(a)
    regional = bool(free.any())
    live = ~free
    if bbox is not None:
        live &= ((lat_deg >= bbox.lat_min) & (lat_deg <= bbox.lat_max)
                 & (lon_deg >= bbox.lon_min) & (lon_deg <= bbox.lon_max))
    elif not regional:
        raise ValueError("a global mesh needs a lon/lat box to build over "
                         "(--bbox LON_MIN LAT_MIN LON_MAX LAT_MAX): the "
                         "footprint lattice over the whole globe is not built")
    if not live.any():
        raise ValueError("no cell of the mesh may hold obstacles inside the "
                         "box (a limited-area mesh keeps its boundary rings "
                         "and the cells beside them free)")
    spacing = float(np.sqrt(np.mean(area[live])))
    halo_deg = math.degrees(float(halo_cells) * spacing / radius)
    if float(np.ptp(lon_deg[live])) > 180.0:
        raise ValueError("the cells cross the antimeridian; build the product "
                         "for a box that does not")
    box = FootprintBBox(float(lat_deg[live].min()), float(lat_deg[live].max()),
                        float(lon_deg[live].min()),
                        float(lon_deg[live].max())).padded(halo_deg)
    if max(abs(box.lat_min), abs(box.lat_max)) > HEX_MAX_ABS_LAT_DEG:
        raise ValueError(f"the box reaches latitude beyond +/-{HEX_MAX_ABS_LAT_DEG:g} "
                         "degrees, where the UTM footprint lattice is not built")
    # The cells under the box plus a ring of margin: all that aggregation sees.
    near = ((lat_deg >= box.lat_min - halo_deg) & (lat_deg <= box.lat_max + halo_deg)
            & (lon_deg >= box.lon_min - halo_deg) & (lon_deg <= box.lon_max + halo_deg))
    sub = np.flatnonzero(near)
    local = np.full(n_cells, -1, np.int64)
    local[sub] = np.arange(sub.size)
    kwargs = {}
    if "cellsOnCell" in a and "nEdgesOnCell" in a:
        coc = np.asarray(a["cellsOnCell"], np.int64)[sub]
        coc = np.where((coc >= 0) & (coc < n_cells), local[np.clip(coc, 0, n_cells - 1)], -1)
        kwargs = dict(cells_on_cell=coc, n_edges_on_cell=np.asarray(a["nEdgesOnCell"])[sub])
    model = VoronoiGrid(lat[sub], lon[sub], area[sub], radius=radius, **kwargs)
    identity = mesh_identity(lat, lon, area)
    receipt: dict = {"grid": dict(cells=n_cells, cells_in_box=int(sub.size),
                                  cells_buildable=int(live.sum()),
                                  regional=regional, spacing_m=spacing,
                                  mesh_identity=identity)}

    def place(morph, receipt):
        full = scatter_cells(morph, sub, n_cells,
                             receipt=dict(mesh_identity=identity))
        keep_clear = free | ~live
        receipt["grid"]["cells_cleared"] = int(keep_clear.sum())
        receipt["grid"]["cells_with_buildings_cleared"] = int(
            (np.asarray(full.lambda_p[0]) > 0)[keep_clear].sum())
        return clear_cells(full, keep_clear)

    return _build(model, box, box.padded(halo_deg).padded(0.001), receipt,
                  output, footprints=footprints, gem15=gem15,
                  cache_root=cache_root, offline=offline,
                  resolution_m=resolution_m, storey_height_m=storey_height_m,
                  default_height_m=default_height_m, min_area_m2=min_area_m2,
                  grid_note=grid_note, urlopen=urlopen, index=index,
                  overture=overture, overture_filesystem=overture_filesystem,
                  overture_parts=overture_parts, tall_bins=tall_bins,
                  post=place, heights=heights, allow_odbl=allow_odbl,
                  ndsm=ndsm)


def _arguments(parser) -> None:
    parser.add_argument("--namelist", type=Path, default=None,
                        metavar="NAMELIST_WPS",
                        help="WPS namelist whose domain gets the product "
                             "(one of --namelist and --hex-mesh)")
    parser.add_argument("--domain", type=int, default=None, metavar="N",
                        help="1-based domain number (default: the "
                             "innermost, the last one in the namelist)")
    parser.add_argument("--hex-mesh", type=Path, default=None, metavar="GRID",
                        help="build the (1, nCells) product of a hex (MPAS) "
                             "mesh instead: the grid file the forecast reads; "
                             "pass the Earth-scaled static with --hex-static. "
                             "A limited-area mesh (bdyMaskCell > 0 rings) "
                             "builds over its interior and keeps the "
                             "boundary rings free; a global mesh needs --bbox. "
                             "Name the product in --obstacle-file")
    parser.add_argument("--hex-static", type=Path, default=None,
                        metavar="STATIC",
                        help="the mesh's static file, overlaid on --hex-mesh "
                             "as the forecast does (its Earth-scaled metrics)")
    parser.add_argument("--bbox", default=None,
                        metavar="LON_MIN,LAT_MIN,LON_MAX,LAT_MAX",
                        help="--hex-mesh: only cells inside this lon/lat box "
                             "get buildings (required on a global mesh)")
    parser.add_argument("--output", type=Path, required=True, metavar="NC",
                        help="buildings product to write (NetCDF); name "
                             "it in [[domain]] obstacle_file")
    parser.add_argument("--footprints", action="append", default=[],
                        metavar="PATH[:SOURCE]",
                        help="footprint file (GeoJSON or GeoParquet) and "
                             "its source, one of "
                             + ", ".join(sorted(BUILDING_SOURCES))
                             + " (default user); repeat for more files")
    parser.add_argument("--overture", nargs="?", const="latest", default=None,
                        metavar="RELEASE",
                        help="fetch the Overture Maps buildings under the "
                             "domain plus a halo (anonymous S3, ODbL 1.0; "
                             "needs --allow-odbl) into --cache; RELEASE is "
                             "a release id or latest (the default when "
                             "given bare); combines with --footprints")
    parser.add_argument("--allow-odbl", action="store_true",
                        help="opt in to ODbL 1.0 footprints (--overture, or "
                             "--footprints tagged overture, microsoft or "
                             "osm): the product then carries their "
                             "attribution, and a database derived from it "
                             "that is shared publicly must itself be ODbL "
                             "(default: refused)")
    parser.add_argument("--heights", choices=bh.HEIGHT_CHOICES,
                        default=None,
                        help="building height source: auto (the default) "
                             "is national lidar where published (Scotland, "
                             "England; Open Government Licence), then "
                             "GEM-15 (CC BY 4.0), then GHSL BUILT-H (CC BY "
                             "4.0), each filling what the one before left "
                             "unknown; or one of them alone; 3dbag reads "
                             "the 3DBAG footprints with heights (the "
                             "Netherlands, CC BY 4.0); none reads no "
                             "heights")
    parser.add_argument("--ndsm", action="append", default=[],
                        metavar="DSM,DTM[:SOURCE]",
                        help="your own surface and terrain model GeoTIFFs "
                             "(one grid; e.g. from USGS 3DEP lidar), first "
                             "in the height chain; SOURCE is a source key "
                             "(default lidar-ndsm); repeat for more pairs")
    parser.add_argument("--overture-parts",
                        action=argparse.BooleanOptionalAction, default=None,
                        help="with --overture, also fetch Overture's "
                             "building_part rows and let them replace the "
                             "building rows beneath them, so towers keep "
                             "setbacks, crowns and spires (default: on "
                             "with --overture; --no-overture-parts keeps "
                             "the buildings-only product)")
    parser.add_argument("--tall-bins", action="store_true",
                        help="20 m height bins from 300 to 600 m (and 800, "
                             "1000 m) instead of one 300-400 m bin, so "
                             "tower crowns and masts keep their own "
                             "heights (default off)")
    parser.add_argument("--no-gem15", action="store_true",
                        help="the older spelling of --heights none: "
                             "heights then come from the footprints' own "
                             "attributes or storeys only")
    parser.add_argument("--cache", type=Path, default=None, metavar="DIR",
                        help="height source and Overture cache root "
                             "(default: "
                             "the high-resolution terrain cache)")
    parser.add_argument("--offline", action="store_true",
                        help="read height sources and Overture from the "
                             "cache only")
    parser.add_argument("--resolution", type=float, default=None,
                        metavar="M",
                        help="footprint lattice spacing in metres "
                             "(default: a quarter of the grid spacing, "
                             "at most 5)")
    parser.add_argument("--storey-height", type=float, default=3.0,
                        metavar="M",
                        help="metres per storey for footprints with only a "
                             "storey count (default 3)")
    parser.add_argument("--default-height", type=float, default=None,
                        metavar="M",
                        help="height of footprints with no height, storeys "
                             "or GEM-15 value (default: such footprints "
                             "are left out)")
    parser.add_argument("--split-resolved", type=float, default=None,
                        metavar="N",
                        help="grey-zone split (opt-in): buildings at least "
                             "N grid spacings across (square root of the "
                             "plan area) go to --output, for obstacle_file; "
                             "the rest to --subgrid-output, for "
                             "urban_param_file; the receipt carries the "
                             "drag and heat budget (default: no split)")
    parser.add_argument("--subgrid-output", type=Path, default=None,
                        metavar="NC",
                        help="with --split-resolved: the sub-grid buildings' "
                             "product")
    parser.add_argument("--min-area", type=float, default=200.0,
                        metavar="M2",
                        help="GEM-15 alone: drop nDSM objects smaller than "
                             "this (default 200)")


def _run(args) -> int:
    import json
    import sys

    from woof.static.highres_refusal import HighresRefusal
    from woof.static.projection import grids_from_wps_namelist

    if (args.namelist is None) == (args.hex_mesh is None):
        print("woof buildings: give exactly one of --namelist (a WRF "
              "domain) and --hex-mesh (a hex mesh)", file=sys.stderr)
        return 2
    if args.hex_mesh is None and (args.hex_static is not None
                                  or args.bbox is not None):
        print("woof buildings: --hex-static and --bbox apply to --hex-mesh "
              "only", file=sys.stderr)
        return 2
    if args.hex_mesh is not None and (args.split_resolved is not None
                                      or args.subgrid_output is not None):
        print("woof buildings: --split-resolved and --subgrid-output apply "
              "to --namelist only (the urban schemes run on WRF-route "
              "domains)", file=sys.stderr)
        return 2
    if args.hex_mesh is not None and args.domain is not None:
        print("woof buildings: --domain applies to --namelist only",
              file=sys.stderr)
        return 2
    if args.hex_mesh is not None:
        return _run_hex(args)
    try:
        grids = grids_from_wps_namelist(args.namelist)
    except (OSError, ValueError, KeyError) as exc:
        print(f"woof buildings: cannot read {args.namelist}: {exc}",
              file=sys.stderr)
        return 2
    number = len(grids) if args.domain is None else int(args.domain)
    if not 1 <= number <= len(grids):
        print(f"woof buildings: --domain {number} is not in "
              f"{args.namelist} ({len(grids)} domains)", file=sys.stderr)
        return 2
    if (args.no_gem15 and args.overture is None
            and (args.offline or args.cache is not None)):
        print("woof buildings: --cache and --offline only apply to height "
              "sources and Overture, and are ignored with --no-gem15 alone",
              file=sys.stderr)
    try:
        footprints = [parse_footprint_spec(s) for s in args.footprints]
        for path, _ in footprints:
            if not path.is_file():
                raise FileNotFoundError(f"footprint file {path} not found")
        ndsm = [parse_ndsm_spec(s) for s in args.ndsm]
        for dsm, dtm, _ in ndsm:
            for path in (dsm, dtm):
                if not path.is_file():
                    raise FileNotFoundError(f"model file {path} not found")
        path, receipt = build_domain_buildings(
            grids[number - 1], args.output, footprints=footprints,
            gem15=not args.no_gem15, cache_root=args.cache,
            offline=args.offline, resolution_m=args.resolution,
            storey_height_m=args.storey_height,
            default_height_m=args.default_height,
            min_area_m2=args.min_area, overture=args.overture,
            overture_parts=args.overture_parts, tall_bins=args.tall_bins,
            heights=args.heights, allow_odbl=args.allow_odbl, ndsm=ndsm,
            split_min_cells=args.split_resolved,
            subgrid_output=args.subgrid_output,
            grid_note=f"{args.namelist.name} d{number:02d}")
    except (ValueError, KeyError, OSError, HighresRefusal) as exc:
        # PreparationRefusal (a ValueError) carries its own remedy line.
        print(f"woof buildings: {exc}", file=sys.stderr)
        remedy = getattr(exc, "remedy", None)
        if remedy:
            print(remedy, file=sys.stderr)
        return 2
    print(f"woof buildings: wrote {path} for d{number:02d}")
    print(json.dumps(receipt, indent=1, sort_keys=True, default=str))
    return 0


def _run_hex(args) -> int:
    import json
    import sys

    from woof.static.highres_fetch import FootprintBBox
    from woof.static.highres_refusal import HighresRefusal

    try:
        from woof.hex.mesh import Mesh
        mesh = Mesh.from_netcdf(args.hex_mesh, args.hex_static, validate=False)
        box = None
        if args.bbox is not None:
            try:
                lon0, lat0, lon1, lat1 = (float(v) for v in args.bbox.split(","))
            except ValueError:
                raise ValueError(f"--bbox {args.bbox!r} is not "
                                 "LON_MIN,LAT_MIN,LON_MAX,LAT_MAX") from None
            box = FootprintBBox(lat0, lat1, lon0, lon1)
        footprints = [parse_footprint_spec(s) for s in args.footprints]
        for path, _ in footprints:
            if not path.is_file():
                raise FileNotFoundError(f"footprint file {path} not found")
        ndsm = [parse_ndsm_spec(s) for s in args.ndsm]
        for dsm, dtm, _ in ndsm:
            for path in (dsm, dtm):
                if not path.is_file():
                    raise FileNotFoundError(f"model file {path} not found")
        path, receipt = build_hex_buildings(
            mesh, args.output, bbox=box, footprints=footprints,
            gem15=not args.no_gem15, cache_root=args.cache,
            offline=args.offline, resolution_m=args.resolution,
            storey_height_m=args.storey_height,
            default_height_m=args.default_height,
            min_area_m2=args.min_area, overture=args.overture,
            overture_parts=args.overture_parts, tall_bins=args.tall_bins,
            heights=args.heights, allow_odbl=args.allow_odbl, ndsm=ndsm,
            grid_note=f"hex mesh {args.hex_mesh.name}")
    except (ValueError, KeyError, OSError, HighresRefusal) as exc:
        print(f"woof buildings: {exc}", file=sys.stderr)
        remedy = getattr(exc, "remedy", None)
        if remedy:
            print(remedy, file=sys.stderr)
        return 2
    print(f"woof buildings: wrote {path} for hex mesh {args.hex_mesh.name}")
    print(json.dumps(receipt, indent=1, sort_keys=True, default=str))
    return 0


def register_cli(subparsers) -> None:
    parser = subparsers.add_parser(
        "buildings", help="build the buildings product (resolved "
                          "obstacles, urban morphology) for one WRF domain "
                          "or a hex mesh from open height sources and "
                          "footprint files")
    _arguments(parser)
    parser.set_defaults(func=_run)


__all__ = ["build_domain_buildings", "build_hex_buildings", "domain_bbox",
           "hex_obstacle_free_cells", "parse_footprint_spec",
           "parse_ndsm_spec", "register_cli"]
