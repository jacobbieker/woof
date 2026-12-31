"""urban_scale_opt (woof.core.urban_scale): one building map at every scale.

Host: the per-domain rule's refusals and the canopy masks.  Device (CUDA
and Metal): both limits of the grey-zone split are the single-scheme runs
word for word, and in between the canopy scheme keeps only the columns
that still have a sub-grid building.
"""
from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
import pytest

from conftest import requires_gpu
from woof.config import (ConfigurationRefused, URBAN_SCALE_RUN_DEFAULTS,
                         _validate_urban_scale)

NX, NY, DX = 6, 2, 100.0


def _cfg(**kw):
    values = dict(urban_scale_opt=0, urban_scale_dx_m=500.0,
                  sf_urban_physics=1, dx=DX, dy=DX, obstacle_opt=0,
                  obstacle_file="", urban_param_file="", grid_id=1)
    values.update(kw)
    return types.SimpleNamespace(**values)


def test_defaults_are_off():
    from woof.config import RunConfig
    fields = RunConfig.__dataclass_fields__
    for name, value in URBAN_SCALE_RUN_DEFAULTS.items():
        assert fields[name].default == value and fields[name].kw_only
    _validate_urban_scale(_cfg())


@pytest.mark.parametrize("kw, match", [
    (dict(urban_scale_opt=3), "must be 0"),
    (dict(urban_scale_opt=1, urban_scale_dx_m=600.0), r"\(0, 500\]"),
    (dict(urban_scale_dx_m=200.0), "silently ignored"),
    (dict(urban_scale_opt=1, sf_urban_physics=0, obstacle_opt=1,
          obstacle_file="b.nc"), "sf_urban_physics = 0"),
    # Above the threshold: the canopy scheme alone, from the map.
    (dict(urban_scale_opt=1, urban_scale_dx_m=50.0, obstacle_opt=1,
          obstacle_file="b.nc", urban_param_file="b.nc"), "canopy scheme alone"),
    (dict(urban_scale_opt=1, urban_scale_dx_m=50.0), "canopy scheme alone"),
    # At or below it: the obstacles alone.
    (dict(urban_scale_opt=1, urban_param_file="b.nc"), "obstacles alone"),
    (dict(urban_scale_opt=1, obstacle_opt=1, obstacle_file="b.nc",
          urban_param_file="b.nc"), "obstacles alone"),
    (dict(urban_scale_opt=2, obstacle_opt=1, obstacle_file="r.nc"),
     "two halves"),
])
def test_refusals(kw, match):
    with pytest.raises(ConfigurationRefused, match=match):
        _validate_urban_scale(_cfg(**kw))


def test_admitted():
    _validate_urban_scale(_cfg(urban_scale_opt=1, urban_scale_dx_m=50.0,
                               urban_param_file="b.nc"))
    _validate_urban_scale(_cfg(urban_scale_opt=1, obstacle_opt=1,
                               obstacle_file="b.nc"))
    _validate_urban_scale(_cfg(urban_scale_opt=2, obstacle_opt=1,
                               obstacle_file="r.nc", urban_param_file="s.nc"))


def _city():
    from woof.static.buildings import block_raster
    # Column 0 (x 0-100 m): one 80 m block; column 1: four 10 m houses;
    # column 2 (rural land use): one house.
    blocks = [(10, 90, 10, 90, 20.0)]
    blocks += [(110 + 25 * k, 120 + 25 * k, 40, 50, 8.0) for k in range(4)]
    blocks += [(240, 250, 40, 50, 6.0)]
    return block_raster(NX, NY, DX, DX, blocks, resolution=1.0)


def _products(tmp_path, min_cells):
    from woof.static.buildings import CartesianGrid, aggregate, write_product
    from woof.static.buildings_domain import _write_split
    grid = CartesianGrid(NX, NY, DX, DX)
    full = write_product(tmp_path / "full.nc", aggregate([_city()], grid))
    tag = str(min_cells).replace(".", "p")
    res, sub = tmp_path / f"res{tag}.nc", tmp_path / f"sub{tag}.nc"
    _write_split([_city()], grid, {}, res, sub, min_cells=min_cells,
                 tall_bins=False, grid_note="test")
    return str(full), str(res), str(sub)


def test_canopy_masks(tmp_path):
    from woof.core.urban_scale import canopy_clear_mask
    full, res, sub = _products(tmp_path, 0.5)
    built = np.zeros((NY, NX), bool)
    built[:, :3] = True
    built[1, :] = False          # the blocks sit in the southern row (y < 100)
    one = canopy_clear_mask(_cfg(urban_scale_opt=1, obstacle_opt=1,
                                 obstacle_file=full), (NY, NX))
    np.testing.assert_array_equal(one, built)
    assert canopy_clear_mask(_cfg(urban_scale_opt=1, urban_scale_dx_m=50.0,
                                  urban_param_file=full), (NY, NX)) is None
    two = canopy_clear_mask(_cfg(urban_scale_opt=2, obstacle_opt=1,
                                 obstacle_file=res, urban_param_file=sub),
                            (NY, NX))
    expect = np.zeros((NY, NX), bool)
    expect[0, 0] = True          # only the 80 m block is resolved
    np.testing.assert_array_equal(two, expect)
    # The limits: nothing resolved clears nothing, everything resolved
    # clears what option 1 clears.
    _, res0, sub0 = _products(tmp_path, 1e9)
    _, res1, sub1 = _products(tmp_path, 0.0)
    cfg = lambda r, s: _cfg(urban_scale_opt=2, obstacle_opt=1,
                            obstacle_file=r, urban_param_file=s)
    assert not canopy_clear_mask(cfg(res0, sub0), (NY, NX)).any()
    np.testing.assert_array_equal(canopy_clear_mask(cfg(res1, sub1), (NY, NX)),
                                  one)
    # Halves of different splits, or the halves swapped, are refused.
    with pytest.raises(ValueError, match="one split"):
        canopy_clear_mask(cfg(res0, sub1), (NY, NX))
    with pytest.raises(ValueError, match="one split"):
        canopy_clear_mask(cfg(sub0, res0), (NY, NX))
    with pytest.raises(ValueError, match="one split"):
        canopy_clear_mask(cfg(full, sub0), (NY, NX))
    with pytest.raises(ValueError, match="domain"):
        canopy_clear_mask(cfg(res0, sub0), (NY + 1, NX))


# ---------------------------------------------------------------------------
# Device: the physics driver (CUDA and Metal)
# ---------------------------------------------------------------------------

def _run(steps=3, **kw):
    import cupy as cp
    sys.path.insert(0, str(Path(__file__).parent))
    from test_urban_default_off_identity import _small_driver
    state, cfg, driver = _small_driver(sf_urban_physics=1, mp_physics=8,
                                       dx=DX, dy=DX, **kw)
    for _ in range(steps):
        driver.compute(state, cfg)
    out = {}
    for name in sorted(driver.fields):
        value = driver.fields[name]
        if hasattr(value, "__cuda_array_interface__") or isinstance(
                value, np.ndarray) or hasattr(value, "shape"):
            try:
                out[name] = cp.asnumpy(cp.asarray(value))
            except Exception:
                continue
    for name in ("u", "v", "w", "theta", "qv"):
        value = getattr(state, name, None)
        if value is not None:
            out[f"state.{name}"] = cp.asnumpy(value)
    return out


def _same(a, b):
    assert set(a) == set(b)
    differ = sorted(k for k in a if not np.array_equal(
        np.ascontiguousarray(a[k]).view(np.uint8),
        np.ascontiguousarray(b[k]).view(np.uint8)))
    assert not differ, differ


@pytest.mark.gpu
@requires_gpu
def test_both_limits_are_the_single_scheme_words(tmp_path):
    full, res0, sub0 = _products(tmp_path, 1e9)
    _, res1, sub1 = _products(tmp_path, 0.0)
    # Nothing resolved: the canopy scheme alone on the unsplit product.
    canopy = _run(urban_param_file=full)
    _same(_run(urban_scale_opt=2, obstacle_opt=1, obstacle_file=res0,
               urban_param_file=sub0), canopy)
    # Option 1 above its threshold is that same run.
    _same(_run(urban_scale_opt=1, urban_scale_dx_m=50.0,
               urban_param_file=full), canopy)
    # Everything resolved: the obstacles alone (option 1 below its
    # threshold, the canopy scheme off on every built column).
    obstacles = _run(urban_scale_opt=1, obstacle_opt=1, obstacle_file=full)
    _same(_run(urban_scale_opt=2, obstacle_opt=1, obstacle_file=res1,
               urban_param_file=sub1), obstacles)
    frc = obstacles["frc_urb2d"]
    assert np.all(frc[0, :2] == 0) and np.all(frc[1, :2] > 0)


@pytest.mark.gpu
@requires_gpu
def test_the_grey_zone_keeps_only_sub_grid_columns(tmp_path):
    full, res, sub = _products(tmp_path, 0.5)
    canopy = _run(urban_param_file=full)
    split = _run(urban_scale_opt=2, obstacle_opt=1, obstacle_file=res,
                 urban_param_file=sub)
    frc = split["frc_urb2d"]
    assert frc[0, 0] == 0                     # the resolved 80 m block
    assert frc[0, 1] == canopy["frc_urb2d"][0, 1] > 0   # the houses stay
    for name, value in split.items():
        if np.issubdtype(value.dtype, np.floating):
            assert np.isfinite(value).all(), name
    moved = split["tsk"].view(np.uint32) != canopy["tsk"].view(np.uint32)
    assert moved[0, 0] and not moved[:, 2:].any()
