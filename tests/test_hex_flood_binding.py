"""The opt-in flood and river routing bound to the hex land surface (woof.flood_route, woof.hex.flood_hex).

Checked here, on a synthetic spherical Voronoi mesh and a made-up routing domain (no site data):

* the door: the ``[flood_routing]`` table is checked and refused by name, the launch scope sets and restores
  the environment, and an ensemble is refused;
* the default: without ``--flood-routing`` nothing attaches and the column driver carries no seam;
* each bound scheme: the runoff the seam hands over is the cells' covered runoff volume (to binary64
  rounding), the scheme's state stays finite, the output files and the receipt are written.
"""
from __future__ import annotations

import os
from datetime import datetime
from types import SimpleNamespace

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

RADIUS = 6371229.0
NY, NX, D, LAT0, LON0 = 4, 5, 0.25, 10.0, 20.0


def _mesh(n=3000, seed=4):
    from scipy.spatial import SphericalVoronoi
    rng = np.random.default_rng(seed)
    points = rng.standard_normal((n, 3))
    lat, lon = np.radians(rng.uniform(9.5, 11.5, 1500)), np.radians(rng.uniform(19.5, 21.8, 1500))
    points = np.vstack([points, np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], 1)])
    points /= np.linalg.norm(points, axis=1, keepdims=True)
    sv = SphericalVoronoi(points)
    sv.sort_vertices_of_regions()
    counts = np.array([len(r) for r in sv.regions])
    on_cell = np.full((len(points), counts.max()), -1, np.int64)
    for i, region in enumerate(sv.regions):
        on_cell[i, :len(region)] = region
    la = lambda xyz: np.arcsin(np.clip(xyz[:, 2], -1, 1))  # noqa: E731
    lo = lambda xyz: np.arctan2(xyz[:, 1], xyz[:, 0])  # noqa: E731
    arrays = {"latCell": la(points), "lonCell": lo(points), "latVertex": la(sv.vertices),
              "lonVertex": lo(sv.vertices), "nEdgesOnCell": counts, "verticesOnCell": on_cell}
    return SimpleNamespace(arrays=arrays, n_cells=len(points), attrs={"sphere_radius_m": RADIUS})


def _corners(ny=NY, nx=NX, d=D):
    return np.meshgrid(LAT0 + d * np.arange(ny + 1), LON0 + d * np.arange(nx + 1), indexing="ij")


def _write_domain(path, variables, *, ny=NY, nx=NX, d=D, attrs=None):
    from netCDF4 import Dataset
    NY, NX = ny, nx  # noqa: N806
    lat, lon = _corners(ny, nx, d)
    with Dataset(path, "w") as ds:
        for name, value in (attrs or {}).items():
            ds.setncattr(name, value)
        ds.createDimension("ny1", NY + 1)
        ds.createDimension("nx1", NX + 1)
        ds.createDimension("ny", NY)
        ds.createDimension("nx", NX)
        for name, value in (("lat_corner", lat), ("lon_corner", lon)):
            ds.createVariable(name, "f8", ("ny1", "nx1"))[...] = value
        for name, value in variables.items():
            value = np.asarray(value)
            if value.shape == (NY, NX):
                dims = ("ny", "nx")
            else:
                ds.createDimension(f"n_{name}", value.size)
                dims = (f"n_{name}",)
            ds.createVariable(name, value.dtype, dims)[...] = value
    return path


def _diffusive_domain(tmp_path):
    from tools.flood_oracle.diffusive_wave.gen_cases import network
    net = network([5, 4, 6], [2, 2, -1], seed=3)
    offsets = net["reach_node_offsets"]
    upper = [n for r in range(3) for n in range(offsets[r], offsets[r + 1] - 1)]   # never a bottom node
    node = np.array([upper[k % len(upper)] for k in range(NY * NX)], np.int32).reshape(NY, NX)
    node[0, 0] = -1                                                                  # a cell draining nowhere
    variables = {f"network_{k}": v for k, v in net.items()}
    variables["node_of_cell"] = node
    return _write_domain(tmp_path / "domain.nc", variables), node


def _config(tmp_path, scheme, domain, **extra):
    lines = ["[flood_routing]", f'scheme = "{scheme}"', f'domain = "{domain}"',
             *(f"{k} = {v!r}".replace("'", '"').replace("True", "true").replace("False", "false")
               for k, v in extra.items())]
    path = tmp_path / "flood.toml"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_the_table_is_checked_and_refused_by_name(tmp_path):
    from woof.flood_route import read_config
    domain = tmp_path / "d.nc"
    ok = read_config(_config(tmp_path, "crest", "d.nc", hand=True, output_interval_minutes=30))
    assert ok == {"scheme": "crest", "mode": "correct", "hand": True, "output_interval_minutes": 30.0,
                  "domain": str(domain.resolve())}
    for extra, match in (({"scheme": "kinematic"}, "scheme"), ({"mode": "fast"}, "mode"),
                         ({"hand": "yes"}, "hand"), ({"output_interval_minutes": 0}, "output_interval"),
                         ({"gauges": "x"}, "unknown")):
        scheme = extra.pop("scheme", "crest")
        with pytest.raises(ValueError, match=match):
            read_config(_config(tmp_path, scheme, "d.nc", **extra))
    with pytest.raises(ValueError, match="local_inertial"):
        read_config(_config(tmp_path, "local_inertial", "d.nc", hand=True))


def test_the_launch_scope_sets_and_restores_the_environment(tmp_path):
    from woof.flood_route import ENV_CONFIG, ENV_OUTPUT, configured, launch_scope
    path = _config(tmp_path, "diffusive_wave", "d.nc")
    assert configured() is None
    with launch_scope(path, tmp_path / "out"):
        assert os.environ[ENV_CONFIG] == str(path.resolve())
        assert os.environ[ENV_OUTPUT] == str((tmp_path / "out").resolve())
        assert configured()["scheme"] == "diffusive_wave"
    assert ENV_CONFIG not in os.environ and ENV_OUTPUT not in os.environ
    with pytest.raises(NotImplementedError, match="ensemble"), launch_scope(path, members=3):
        pass
    with pytest.raises(ValueError, match="without --flood-routing"), launch_scope(None, tmp_path):
        pass


def test_nothing_attaches_by_default():
    from woof.hex.flood_hex import attach, attach_host, refuse_unwired
    assert attach_host(SimpleNamespace(), {}, start_time=datetime(2026, 1, 1)) is None
    driver = SimpleNamespace(fields={})
    assert attach(driver, None, config=None, start_time=None, output_dir=None) is None
    assert getattr(driver, "flood_routing", None) is None
    refuse_unwired("a test path")   # quiet without the option


def _seam(tmp_path, config):
    from woof.hex.flood_hex import attach
    from woof.hex.hydro_remap import mesh_cells
    cells = mesh_cells(_mesh())
    columns = len(cells.area) + 1                    # a regional run's trailing column
    fields = {name: cp.zeros((1, columns), cp.float32) for name in ("sfcrunoff", "udrunoff")}
    driver = SimpleNamespace(fields=fields, bldt_seconds=300.0)
    seam = attach(driver, cells, config=config, start_time=datetime(2026, 1, 1),
                  output_dir=tmp_path / "out")
    assert driver.flood_routing is seam
    from woof import backend
    from woof.hex.flood_hex import DEVICE_BACKENDS
    # on a GPU backend the exchange runs on the device, as WRF-Hydro's on hex does
    assert (seam.device is not None) == (backend.active() in DEVICE_BACKENDS)
    return seam, fields, cells


def _drive(seam, fields, cells, steps, seed=5, most_mm=2.0):
    """Accumulate made-up runoff for ``steps`` LSM calls; the host's covered volume per grid cell (m3)."""
    rng = np.random.default_rng(seed)
    ex = seam.remap
    handed = np.zeros(ex.shape[0] * ex.shape[1])
    for _ in range(steps):
        rate = {name: rng.uniform(0.0, most_mm, fields[name].shape).astype(np.float32) for name in fields}
        for name in fields:
            before = cp.asnumpy(fields[name])
            fields[name] += cp.asarray(rate[name])
            step = (cp.asnumpy(fields[name]) - before)[0, :len(cells.area)].astype(np.float64)
            handed += ex.to_grid(step).reshape(-1) * ex.grid_area * 1e-3
        seam.exchange(fields)
    return handed


def test_diffusive_wave_takes_the_cells_runoff_volume(tmp_path):
    domain, node = _diffusive_domain(tmp_path)
    from woof.flood_route import read_config
    from woof.hex.flood_hex import finish
    config = read_config(_config(tmp_path, "diffusive_wave", domain.name, output_interval_minutes=10))
    seam, fields, cells = _seam(tmp_path, config)
    handed = _drive(seam, fields, cells, steps=4)
    # every cell's runoff enters the node it drains to; the cell draining nowhere keeps its runoff out
    want = float(handed[node.reshape(-1) >= 0].sum())
    taken = float(cp.asnumpy(seam.scheme.inflow_m3))
    assert want > 0 and abs(taken - want) <= 1e-6 * want
    out = seam.scheme.output_fields()
    assert all(bool(cp.all(cp.isfinite(v))) for v in out.values())
    finish(seam)
    files = sorted((tmp_path / "out").glob("flood_routing_*.nc"))
    assert len(files) >= 2 and (tmp_path / "out" / "flood_routing_receipt.json").exists()


def _crest_domain(tmp_path, routing):
    from tools.flood_oracle.crest.crest_cases import _accumulation, _plane16
    case = _plane16()
    ddm, dem, valid = case["ddm"], case["dem"], case["valid"]
    fam = _accumulation(ddm, valid, self_inclusive=False)
    south = lambda a: np.ascontiguousarray(a[::-1])  # noqa: E731 -- the routing grid's rows run south first
    rng = np.random.default_rng(2)
    shape = ddm.shape
    if routing == "kinematic":
        params = {"under": rng.uniform(1, 12, shape), "leaki": rng.uniform(0.02, 0.4, shape), "th": 10.0,
                  "isu": 0.0, "alpha": rng.uniform(0.5, 3, shape), "beta": rng.uniform(0.4, 0.8, shape),
                  "alpha0": rng.uniform(0.5, 3, shape)}
    else:
        params = {"coem": rng.uniform(100, 1500, shape), "river": rng.uniform(50, 600, shape),
                  "under": rng.uniform(1, 30, shape), "leako": rng.uniform(0.05, 0.5, shape),
                  "leaki": rng.uniform(0.01, 0.2, shape), "th": 10.0, "iso": 0.0, "isu": 0.0}
    variables = {"flow_direction": south(ddm).astype(np.int32), "flow_accumulation": south(fam).astype(np.int32),
                 "dem": south(dem).astype(np.float32), "outlet_x": np.array([8], np.int32),
                 "outlet_y": np.array([14], np.int32)}
    for name, value in params.items():
        value = np.asarray(value, np.float32)
        variables[f"crest_{name}"] = south(value) if value.ndim == 2 else value.reshape(1)
    return _write_domain(tmp_path / "domain.nc", variables, ny=16, nx=16, d=0.1,
                         attrs={"crest_routing": routing}), case


@pytest.mark.parametrize("routing", ["kinematic", "linear"])
def test_crest_routes_the_cells_runoff(tmp_path, routing):
    from woof.flood_route import read_config
    from woof.hex.flood_hex import finish
    domain, case = _crest_domain(tmp_path, routing)
    config = read_config(_config(tmp_path, "crest", domain.name, output_interval_minutes=15))
    seam, fields, cells = _seam(tmp_path, config)
    handed = _drive(seam, fields, cells, steps=6)
    scheme = seam.scheme
    # CREST routes the covered runoff volume of its network's cells
    on_network = np.zeros(16 * 16, bool)
    on_network[(16 - 1 - scheme.grid.y) * 16 + scheme.grid.x] = True
    want = float(handed[on_network].sum())
    taken = float(cp.asnumpy(scheme.inflow_m3))
    assert want > 0 and abs(taken - want) <= 1e-5 * want
    q = cp.asnumpy(scheme.output_fields()["discharge_m3s"])
    on = np.isfinite(q)
    assert on.sum() == scheme.grid.n and (q[on] >= 0).all() and q[on].max() > 0
    # the outlet (column 8, row 14 from the north) is a network cell
    assert on.reshape(-1)[(16 - 1 - 14) * 16 + 8]
    finish(seam)
    assert (tmp_path / "out" / "flood_routing_receipt.json").exists()


def test_local_inertial_floods_from_the_cells_runoff(tmp_path):
    from woof.flood_route import read_config
    from woof.hex.flood_hex import finish
    ny, nx = 6, 8
    y, x = np.mgrid[0:ny, 0:nx]
    dem = (5.0 + 0.002 * x + 0.3 * np.abs(y - ny // 2)).astype(np.float32)   # a valley draining west
    domain = _write_domain(tmp_path / "domain.nc", {"dem": dem, "manning_n": np.array([0.05], np.float32)},
                           ny=ny, nx=nx, d=0.05,
                           attrs={"dx_m": 500.0, "dy_m": 500.0, "free_outflow_west": 0.002})
    config = read_config(_config(tmp_path, "local_inertial", domain.name, output_interval_minutes=30))
    seam, fields, cells = _seam(tmp_path, config)
    handed = _drive(seam, fields, cells, steps=6)
    # only the surface runoff reaches the floodplain: recount it alone
    receipt = seam.scheme.receipt()
    assert receipt["source_m3"] > 0
    assert abs(receipt["volume_m3"] + receipt["outflow_m3"] - receipt["source_m3"]) <= 1e-4 * receipt["source_m3"]
    assert receipt["source_m3"] < float(handed.sum())
    depth = cp.asnumpy(seam.scheme.output_fields()["depth_m"])
    assert np.isfinite(depth).all() and (depth >= 0).all() and depth.max() > 0
    finish(seam)


def _west_d8(ny=NY, nx=NX):
    """Every cell drains west to an outlet in column 0 (rows south first), a channel in columns 0 and 1."""
    y, x = np.mgrid[0:ny, 0:nx]
    return {"flow_direction": np.full((ny, nx), 5, np.int32),
            "flow_accumulation": (nx - 1 - x).astype(np.int32),
            "dem": (2.0 + 0.4 * x + 0.05 * y).astype(np.float32),
            "outlet_x": np.zeros(ny, np.int32), "outlet_y": np.arange(ny, dtype=np.int32),
            "hand_channel_threshold": np.array([nx - 3.0], np.float32)}


def _curves(ncat):
    stage = np.tile([0.0, 1.0, 2.0, np.nan], (ncat, 1))
    discharge = np.tile([0.0, 1e-3, 1e6, np.nan], (ncat, 1))
    return {"hand_stage_table": stage, "hand_discharge_table": discharge}


def _write_tables(path, tables):
    from netCDF4 import Dataset
    with Dataset(path, "a") as ds:
        for name, value in tables.items():
            dims = []
            for k, size in enumerate(value.shape):
                dim = f"n_{name}_{k}"
                ds.createDimension(dim, size)
                dims.append(dim)
            ds.createVariable(name, "f8", tuple(dims))[...] = value


@pytest.mark.parametrize("method", ["power_law", "rating_curve"])
def test_hand_maps_crest_discharge_to_inundation(tmp_path, method):
    from netCDF4 import Dataset
    from woof.flood_route import read_config
    from woof.hex.flood.hand import Hand
    from woof.hex.flood_hex import finish
    from woof.hex.flood_schemes import HandLayer
    domain, case = _crest_domain(tmp_path, "kinematic")
    with Dataset(domain, "a") as ds:
        ds.setncattr("hand_method", method)
        if method == "power_law":
            for name, value in (("hand_alpha", 0.8), ("hand_beta", 0.4)):
                ds.createDimension(f"n_{name}", 1)
                ds.createVariable(name, "f4", (f"n_{name}",))[...] = value
        else:
            ds.createVariable("hand_catchment_of_cell", "i4", ("ny", "nx"))[...] = np.zeros((16, 16), np.int32)
            for name, value in (("hand_catchment_x", 8), ("hand_catchment_y", 14)):
                ds.createDimension(f"n_{name}", 1)
                ds.createVariable(name, "i4", (f"n_{name}",))[...] = value
    if method == "rating_curve":
        _write_tables(domain, _curves(1))
    config = read_config(_config(tmp_path, "crest", domain.name, hand=True, output_interval_minutes=15))
    seam, fields, cells = _seam(tmp_path, config)
    # a light rain routes channel flow: CREST-C4 solves the kinematic cell equation to convergence (EF5's solve
    # stops at an absolute residual of 0.01 and loses it)
    _drive(seam, fields, cells, steps=6)
    layer = seam.scheme
    assert isinstance(layer, HandLayer) and layer.method == method
    depth = cp.asnumpy(layer.output_fields()["inundation_depth_m"])
    assert depth.shape == (16, 16) and np.isfinite(depth).all() and (depth >= 0).all() and depth.max() > 0
    # the same words as HAND called on the routed discharge directly, on crest's own threshold
    hand = Hand(layer.inner.grid, channel_threshold=10.0, mode="correct")
    q = layer.inner.discharge
    if method == "power_law":
        want = hand.depth_power_law(q, 0.8, 0.4)
    else:
        outlet = int(np.flatnonzero(layer.inner.grid.cell == 14 * 16 + 8)[0])
        want = hand.depth_rating_curve(q[outlet:outlet + 1], *_curves(1).values(),
                                      catchment_of_cell=np.zeros((16, 16), int))
    assert np.array_equal(depth.view(np.uint32), cp.asnumpy(hand.on_raster(want))[::-1].view(np.uint32))
    finish(seam)
    assert "hand" in seam.receipt()["scheme"]


def test_hand_maps_diffusive_reach_discharge_to_inundation(tmp_path):
    from netCDF4 import Dataset
    from woof.flood_route import read_config
    from woof.hex.flood_hex import finish
    domain, node = _diffusive_domain(tmp_path)
    with Dataset(domain, "a") as ds:
        for name, value in _west_d8().items():
            if value.shape == (NY, NX):
                ds.createVariable(name, value.dtype, ("ny", "nx"))[...] = value
            else:
                ds.createDimension(f"n_{name}", value.size)
                ds.createVariable(name, value.dtype, (f"n_{name}",))[...] = value
        ds.createVariable("hand_catchment_of_cell", "i4", ("ny", "nx"))[...] = np.repeat(
            np.arange(NY, dtype=np.int32)[:, None], NX, 1)
        ds.createDimension("n_hand_catchment_node", NY)
        ds.createVariable("hand_catchment_node", "i4", ("n_hand_catchment_node",))[...] = np.array([3, 4, 8, 13])
    _write_tables(domain, _curves(NY))
    config = read_config(_config(tmp_path, "diffusive_wave", domain.name, hand=True, output_interval_minutes=10))
    seam, fields, cells = _seam(tmp_path, config)
    _drive(seam, fields, cells, steps=4)
    layer = seam.scheme
    depth = cp.asnumpy(layer.output_fields()["inundation_depth_m"])
    assert depth.shape == (NY, NX) and np.isfinite(depth).all() and (depth >= 0).all()
    # each row is a catchment read at its network node: the same words as HAND on those discharges
    q = layer.inner.discharge[layer.point]
    want = layer.hand.depth_rating_curve(q, *_curves(NY).values(),
                                         catchment_of_cell=np.repeat(np.arange(NY)[::-1, None], NX, 1))
    assert np.array_equal(depth.view(np.uint32), cp.asnumpy(layer.hand.on_raster(want))[::-1].view(np.uint32))
    # a catchment with flow floods its channel (columns 0 and 1) to its stage, less as HAND rises east of it
    wet = cp.asnumpy(q) > 0
    assert wet.any() and (depth[wet, :2] > 0).all() and (depth[wet, -1] < depth[wet, 0]).all()
    assert (depth[~wet] == 0).all()
    finish(seam)
    assert seam.receipt()["scheme"]["hand"]["method"] == "rating_curve"


def test_hand_refuses_power_law_on_the_diffusive_network(tmp_path):
    from netCDF4 import Dataset
    from woof.flood_route import read_config
    domain, _ = _diffusive_domain(tmp_path)
    with Dataset(domain, "a") as ds:
        ds.setncattr("hand_method", "power_law")
        for name, value in _west_d8().items():
            if value.shape == (NY, NX):
                ds.createVariable(name, value.dtype, ("ny", "nx"))[...] = value
            else:
                ds.createDimension(f"n_{name}", value.size)
                ds.createVariable(name, value.dtype, (f"n_{name}",))[...] = value
    config = read_config(_config(tmp_path, "diffusive_wave", domain.name, hand=True))
    with pytest.raises(ValueError, match="power_law"):
        _seam(tmp_path, config)


def test_the_segment_sum_matches_a_host_loop_with_empty_targets():
    from woof.hex.flood_schemes import _SegmentSum
    rng = np.random.default_rng(9)
    target = rng.integers(1, 7, 40)                  # targets 0 and 7 receive nothing
    target[::9] = -1
    weight = rng.uniform(0.5, 2.0, 40)
    a, b = rng.uniform(0, 3, 40), rng.uniform(0, 3, 40)
    got = cp.asnumpy(_SegmentSum(target, 8, weight)(cp.asarray(a, cp.float32), cp.asarray(b, cp.float32)))
    want = np.zeros(8)
    for k in range(40):
        if target[k] >= 0:
            want[target[k]] += (np.float64(np.float32(a[k])) * weight[k] + np.float64(np.float32(b[k])) * weight[k])
    assert got[0] == 0 and got[7] == 0
    np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-12)
