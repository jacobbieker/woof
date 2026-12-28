"""[hex_nests] dycore sources (w, cape, updraft helicity) on every physics route.

THE BREAKAGE (WOOF owner a trial run, 2026-10-29): a 'wmax >= -1000' table was accepted and
quoted, then refused at arm time on the box: "[hex_nests] field(s) [wmax] read [w], which this physics route
does not form on the card (it forms [refl10cm])".  Both routes now form w, cape and updraft_helicity_max from
the dycore.  The CPU tier runs with numpy standing in for CuPy; host CAPE is held against the kernel's own source.
"""

from __future__ import annotations

import ctypes
import re
import shutil
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex import nest_look_dycore, nest_triggers
from woof.hex.most_unstable_cape import most_unstable_cape


def _mesh():
    # Two owned cells, three vertices; one-based connectivity as an MPAS file stores it.
    return SimpleNamespace(
        verticesOnCell=np.array([[1, 2, 3], [2, 3, 1]]),
        nEdgesOnCell=np.array([3, 2]),
        cellsOnVertex=np.array([[1, 2, 3], [1, 2, 3], [2, 1, 3]]),
        kiteAreasOnVertex=np.array([[1.0, 2.0, 0.5], [3.0, 1.5, 0.5], [0.25, 0.75, 0.5]]),
        areaCell=np.array([2.0, 4.0, 1.0]),
        latCell=np.radians([40.0, 41.0, 42.0]),
    )


def test_helicity_weights_pick_each_vertex_kite_of_the_cell_over_its_area():
    vertex, weight = nest_look_dycore.helicity_weights(_mesh(), np.array([0, 1]), owned_cells=2)
    assert vertex.tolist() == [[0, 1, 2], [1, 2, 0]]
    # cell 0: v0 slot 0 (1.0), v1 slot 0 (3.0), v2 slot 1 (0.75); over area 2
    assert np.allclose(weight[0], [0.5, 1.5, 0.375])
    # cell 1: v1 slot 1 (1.5), v2 slot 0 (0.25); third slot past nEdgesOnCell: 0; over area 4
    assert np.allclose(weight[1], [0.375, 0.0625, 0.0])


def _driver(nl=4, cells=2, vertices=3):
    rng = np.random.default_rng(7)
    w = rng.normal(0.0, 5.0, (nl + 1, cells)).astype(np.float32)
    zgrid = np.array([[100.0, 0.0], [1500.0, 1400.0], [3000.0, 2900.0], [4500.0, 4400.0], [7000.0, 6900.0]],
                     np.float32)
    vort = rng.normal(0.0, 0.01, (nl, vertices)).astype(np.float32)
    atmosphere = SimpleNamespace(
        saved=SimpleNamespace(vertical_velocity=w, normal_velocity=None),
        state=SimpleNamespace(rho=None, rho_u=None),
        vertical=SimpleNamespace(zgrid=zgrid))
    horizontal = SimpleNamespace(solve_vorticity=lambda rho, rho_u, normal_velocity=None: vort)
    return SimpleNamespace(atmosphere=atmosphere, horizontal=horizontal), w, zgrid, vort


def test_w_is_the_resident_array_and_uh_is_mpas_formula():
    driver, w, zgrid, vort = _driver()
    sources = nest_look_dycore.DycoreLookSources(np, needed=["w", "updraft_helicity_max"],
                                                 cells=np.array([0, 1]), owned_cells=2, qv_index=None,
                                                 mesh=_mesh())
    got = sources.form(driver)
    assert np.shares_memory(got["w"], w) and got["w"].shape == (5, 2)
    vertex, weight = nest_look_dycore.helicity_weights(_mesh(), np.array([0, 1]), owned_cells=2)
    for c in range(2):
        expected = 0.0
        for k in range(4):
            zeta = sum(weight[c, j] * vort[k, vertex[c, j]] for j in range(3))
            h = max(0.5 * (w[k, c] + w[k + 1, c]), 0.0) * max(zeta, 0.0)
            zb = max(zgrid[k, c] - zgrid[0, c], 2000.0)
            zt = min(zgrid[k + 1, c] - zgrid[0, c], 5000.0)
            expected += h * max(0.0, zt - zb)
        assert got["updraft_helicity_max"][c] == pytest.approx(expected, rel=1e-5, abs=1e-6)


@pytest.fixture(scope="module")
def kernel_cape(tmp_path_factory):
    """``compute_diag``'s own source with its own log, exp and pow, compiled for the host: arrays in, (cape, cin) out."""
    if shutil.which("g++") is None:
        pytest.skip("no g++ to compile the kernel's source for the host")
    from mpas_convective_reference import DEVICE_HOST_INTRINSICS, FLAGS, HOST_BRIDGE, HOST_PRELUDE
    from woof.hex.mpasdiag.convective_v842 import device_source
    folder = tmp_path_factory.mktemp("cape")
    (folder / "port.cpp").write_text(re.sub(r"inline float gfk_.*?\n", "", HOST_PRELUDE) + DEVICE_HOST_INTRINSICS
                                       + device_source() + HOST_BRIDGE)
    subprocess.run(["g++", *FLAGS.split(), "-fPIC", "-shared", "-std=c++17", "port.cpp", "-o", "port.so"],
                   cwd=folder, check=True, capture_output=True)
    run = ctypes.CDLL(str(folder / "port.so")).host_run
    run.argtypes, run.restype = [ctypes.c_int] * 8 + [ctypes.c_void_p] * 14, None

    def cape(arrays):
        nc, nl = arrays["theta_m"].shape
        out = np.zeros((17, nc), np.float32)
        spare = np.zeros((nc * (nl + 1)), np.float32)
        args = [arrays["zgrid"], spare, spare, spare, *(arrays[n] for n in (
            "theta_m", "qv", "exner", "pressure_base", "pressure_p")), spare, spare, spare, spare, out]
        run(nc, nc, nl, 1, 1, 0, 3, 1, *(a.ctypes.data for a in args))
        return out[:2]

    return cape


def _soundings(nl, cells=400):
    """Columns from stable to strongly unstable, some with an inversion, a dry layer aloft, a surface above 500 hPa
    or cold layers above 100 hPa."""
    rng = np.random.default_rng(nl)
    z = np.linspace(0, 1, nl + 1)[None, :] ** 1.5 * 20000.0 + rng.uniform(0, 2500, (cells, 1))
    z[::10] += 5000.0
    mid = 0.5 * (z[:, 1:] + z[:, :-1])
    height = mid - z[:, :1]
    surface = rng.uniform(268, 308, (cells, 1))
    lapse = rng.uniform(4.5e-3, 8.5e-3, (cells, 1))
    cap = rng.uniform(-2, 4, (cells, 1)) * np.exp(-((height - 1500.0) / 400.0) ** 2)
    temperature = np.maximum(surface - lapse * height, 205.0) + cap
    layers = np.diff(z, axis=1) / temperature
    pressure = 101325.0 * np.exp(-z[:, :1] / 8000.0) * np.exp(-9.81 / 287.0 * (np.cumsum(layers, axis=1) - layers / 2))
    es = 611.2 * np.exp(17.67 * (temperature - 273.15) / (temperature - 29.65))
    humidity = np.clip(rng.uniform(0.3, 1.0, (cells, 1)) * np.exp(-height / rng.uniform(2e3, 2e4, (cells, 1))), 0.01, 1)
    qv = 0.622 * humidity * es / (pressure - es)
    temperature[1::3] -= np.where(pressure[1::3] < 9.5e3, 25.0, 0.0)   # buoyant again above the early stop
    exner = (pressure / 1.0e5) ** (287.0 / 1004.5)
    base = pressure * rng.uniform(0.98, 1.02, pressure.shape)
    out = dict(zgrid=z, theta_m=temperature / exner * (1 + 461.6 / 287.0 * qv), qv=qv, exner=exner,
               pressure_base=base, pressure_p=pressure - base)
    return {name: np.ascontiguousarray(a, np.float32) for name, a in out.items()}


@pytest.mark.parametrize("nl", [26, 55, 90])
def test_host_cape_is_the_kernels(kernel_cape, nl):
    a = _soundings(nl, 1000)
    cape, cin = kernel_cape(a)
    got = most_unstable_cape(a["theta_m"].T, a["qv"].T, a["exner"].T, (a["pressure_base"] + a["pressure_p"]).T)
    assert (cape > 1000).sum() > 20 and (cape == 0).sum() > 20 and (cin > 5).sum() > 20
    assert (got[0] == cape).mean() > 0.9 and (got[1] == cin).mean() > 0.9
    # a column whose iteration one ulp keeps from settling loses its CAPE in the kernel too: at most 1 in 500 here
    for ours, kernels in zip(got, (cape, cin)):
        assert (np.abs(ours - kernels) > np.maximum(1.0, 2e-3 * np.abs(kernels))).sum() <= 2


def _look(xp, soundings, cells):
    """The class's CAPE and helicity sources over ``cells``, from arrays of ``xp``, back on the host."""
    a = {name: xp.asarray(array.T) for name, array in soundings.items()}
    nl, n = a["theta_m"].shape
    rng = np.random.default_rng(3)
    rho = xp.full_like(a["theta_m"], 0.9)
    atmosphere = SimpleNamespace(
        state=SimpleNamespace(rho=rho, rho_theta=rho * a["theta_m"], rho_u=None, scalars=a["qv"][None]),
        saved=SimpleNamespace(exner=a["exner"], pressure_perturbation=a["pressure_p"], normal_velocity=None,
                              vertical_velocity=xp.asarray(rng.normal(0, 5, (nl + 1, n)).astype(np.float32))),
        reference=SimpleNamespace(pressure_base=a["pressure_base"]), vertical=SimpleNamespace(zgrid=a["zgrid"]))
    vorticity = xp.asarray(rng.normal(0, 0.01, (nl, 3)).astype(np.float32))
    horizontal = SimpleNamespace(solve_vorticity=lambda rho, rho_u, normal_velocity=None: vorticity)
    sources = nest_look_dycore.DycoreLookSources(xp, needed=["cape"], cells=np.asarray(cells), owned_cells=n, qv_index=0)
    # the two-cell mesh's vertices and weights, repeated over the columns
    vertex, weight = nest_look_dycore.helicity_weights(_mesh(), np.asarray(cells) % 2, owned_cells=2)
    sources.needed, sources._helicity = ("cape", "updraft_helicity_max"), (xp.asarray(vertex), xp.asarray(weight))
    sources._cyclonic = xp.ones(len(cells), xp.float32)      # northern cells
    formed = sources.form(SimpleNamespace(atmosphere=atmosphere, horizontal=horizontal))
    return {name: getattr(array, "get", lambda: array)() for name, array in formed.items()}


def test_the_class_forms_cape_from_host_arrays(kernel_cape):
    soundings = _soundings(40, 60)
    expected = kernel_cape(soundings)[0]
    cells = np.argsort(expected)[[-1, -4, -8]]
    assert (expected[cells] > 200).all()
    got = _look(np, soundings, cells)["cape"]
    np.testing.assert_allclose(got[cells], expected[cells], rtol=2e-3, atol=1.0)
    assert not np.delete(got, cells).any()


def test_a_level_without_a_value_is_not_the_parcel(kernel_cape):
    soundings = _soundings(40, 200)
    soundings["qv"][:, 3] = np.nan
    a = {name: array.T for name, array in soundings.items()}
    got, _ = most_unstable_cape(a["theta_m"], a["qv"], a["exner"], a["pressure_base"] + a["pressure_p"])
    expected = kernel_cape(soundings)[0]
    assert 20 < np.isfinite(expected).sum() < 200
    np.testing.assert_array_equal(np.isfinite(got), np.isfinite(expected))


def test_host_arrays_and_the_card_give_the_same_sources():
    cp = pytest.importorskip("cupy")
    try:
        cp.cuda.Device().compute_capability
    except Exception:
        pytest.skip("no CUDA device")
    soundings, cells = _soundings(55, 1000), np.arange(0, 1000, 2)
    host, card = _look(np, soundings, cells), _look(cp, soundings, cells)
    np.testing.assert_allclose(host["updraft_helicity_max"], card["updraft_helicity_max"], rtol=1e-5, atol=1e-4)
    assert (card["cape"] > 1000).sum() > 20
    apart = np.abs(host["cape"] - card["cape"])
    assert (apart > np.maximum(1.0, 2e-3 * card["cape"])).sum() <= 1


def test_cape_without_water_vapour_is_refused_at_arm():
    with pytest.raises(ValueError, match="qv"):
        nest_look_dycore.DycoreLookSources(np, needed=["cape"], cells=np.array([0]), owned_cells=1,
                                           qv_index=None)


def _table(field):
    return {"hex_nests": {"area": {"circle": {"lat": 0.0, "lon": 0.0, "radius_km": 3000}},
                          "nest": {"dx_km": 3, "size_km": 400, "hours": 3},
                          "when": [{"all": [{"field": field, "op": ">=", "value": -1000}]}]}}


@pytest.mark.parametrize("field", ["wmax", "mucape", "uh25"])
def test_every_table_row_arms_on_the_sources_both_routes_now_form(field, tmp_path):
    from woof.hex.mpasphys.nest_look_v842 import route_sources

    table = nest_triggers.resolve(_table(field)["hex_nests"])
    geometry = nest_triggers.area_geometry(
        table["area"], lat_rad=np.zeros(2), lon_rad=np.array([0.0, 0.01]), area_cell=np.ones(2),
        cells_on_cell=np.array([[2], [1]]), n_edges_on_cell=np.array([1, 1]))
    mpas_sources = route_sources(SimpleNamespace(selectors={"microphysics": "mp_wsm6"}, backends={}),
                                 ported_framework=True)
    arwen_sources = ["refl10cm", *nest_look_dycore.SOURCES]
    for sources in (mpas_sources, arwen_sources):
        trigger = nest_triggers.LoopTrigger(table, run_dir=tmp_path, run_start="2025-05-19_12:00:00", dt_s=20.0,
                                            geometry=geometry, xp=np, available_sources=sources)
        assert set(trigger.needed_sources()) <= set(sources)


def test_a_southern_storm_fires_the_helicity_trigger():
    """The mirrored storm (vorticity and latitude with the other sign) reads the same helicity; it read 0 south of the equator."""
    driver, w, _zgrid, vort = _driver()
    w[...], vort[...] = np.abs(w), np.abs(vort)          # rising, counterclockwise air
    south = _mesh()
    south.latCell = -south.latCell
    made = {}
    for name, mesh in (("north", _mesh()), ("south", south)):
        if name == "south":
            vort *= -1.0
        sources = nest_look_dycore.DycoreLookSources(np, needed=["updraft_helicity_max"], cells=np.array([0, 1]),
                                                     owned_cells=2, qv_index=None, mesh=mesh)
        made[name] = np.array(sources.form(driver)["updraft_helicity_max"])
    assert made["north"].max() > 0.0
    np.testing.assert_array_equal(made["north"], made["south"])
