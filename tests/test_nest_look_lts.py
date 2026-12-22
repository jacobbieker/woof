"""[hex_nests] looks under active full-step LTS (woof.hex.nest_look_lts, gap matrix A1).

Every class scatters its owned area cells into one global buffer per source on the card; the unchanged
evaluator then runs on those buffers.  The record of a look over classes must be the record of the same look
over the whole mesh, word for word.  Runs on the host (NumPy) everywhere and on CUDA when CuPy is the backend;
the Metal facade has its own test (tests/test_nest_look_lts_metal.py)."""

from __future__ import annotations

import importlib.util
from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex import nest_triggers as nt
from woof.hex.nest_look_lts import LtsLook, cadence_refusal, column_reduction_refusal

START = "2025-05-19_12:00:00"
DT = 60.0


def grid():
    lat = np.arange(30.0, 40.0, 0.1)
    lon = np.arange(-104.0, -92.0, 0.1)
    la, lo = np.meshgrid(lat, lon, indexing="ij")
    ny, nx = la.shape
    idx = np.arange(la.size).reshape(ny, nx)
    coc = -np.ones((la.size, 6), int)
    for k, (dy, dx) in enumerate([(0, 1), (0, -1), (1, 0), (-1, 0)]):
        coc[:, k] = np.roll(idx, (-dy, -dx), axis=(0, 1)).ravel()
    area = np.full(la.size, (11.1e3) ** 2) * np.cos(np.radians(la.ravel()))
    return la.ravel(), lo.ravel(), coc, np.full(la.size, 4), area


def table(cadence_s=900.0):
    return nt.resolve({"max_firings": 2, "sustain_looks": 1, "cadence_s": cadence_s,
                       "area": {"box": {"south": 31, "north": 39, "west": -103, "east": -93}},
                       "nest": {"dx_km": 3, "size_km": 400, "hours": 6},
                       "when": [{"all": [{"field": "storm_object", "op": ">=", "value": 45, "object_km2": 500}]},
                                {"all": [{"field": "wmax", "op": ">=", "value": 12.0, "cover_km2": 200}]}]})


def trigger(xp, run_dir, cadence_s=900.0):
    la, lo, coc, ne, area = grid()
    resolved = table(cadence_s)
    geometry = nt.area_geometry(resolved["area"], lat_rad=np.radians(la), lon_rad=np.radians(lo),
                                area_cell=area, cells_on_cell=coc, n_edges_on_cell=ne)
    return nt.LoopTrigger(resolved, run_dir=run_dir, run_start=START, dt_s=DT, geometry=geometry, xp=xp,
                          available_sources=["refl10cm", "w"])


def fields(n):
    la, lo, *_ = grid()
    rng = np.random.default_rng(20261220)
    refl = rng.uniform(-30.0, 20.0, (4, n)).astype(np.float32)
    storm = (np.abs(la - 35.5) < 0.3) & (np.abs(lo + 97.5) < 0.3)
    refl[2, storm] = 52.5
    second = (np.abs(la - 33.0) < 0.15) & (np.abs(lo + 95.0) < 0.15)
    refl[1, second] = 47.0
    w = rng.uniform(-2.0, 4.0, (5, n)).astype(np.float32)
    w[3, (np.abs(la - 37.0) < 0.2) & (np.abs(lo + 100.0) < 0.2)] = 15.0
    return refl, w


def classes(n, n_classes=3, halo=40):
    """Owned cells of each class (shuffled, like a class plan's local order) and a halo past them."""
    rng = np.random.default_rng(7)
    owner = rng.integers(0, n_classes, n)
    out = []
    for index in range(n_classes):
        owned = rng.permutation(np.nonzero(owner == index)[0])
        others = np.nonzero(owner != index)[0]
        out.append(np.concatenate([owned, rng.choice(others, halo, replace=False)]).astype(np.int64))
    return [(l2g, int((owner == index).sum())) for index, l2g in enumerate(out)]


def look_over_classes(xp, run_dir, refl, w, parts, *, top=5):
    trig = trigger(xp, run_dir)
    look = LtsLook(trig, xp, n_cells=refl.shape[1], top=top, classes=len(parts))
    drivers, refls = {}, {}
    for index, (l2g, owned) in enumerate(parts):
        look.add_class(index, cell_l2g=l2g, n_owned=owned, mesh=None, qv_index=None)
        local_refl = refl[:, l2g].copy()
        local_w = w[:, l2g].copy()
        local_refl[:, owned:] = 99.0      # halo words are not this class's to give
        local_w[:, owned:] = 99.0
        refls[index] = xp.asarray(local_refl)
        drivers[index] = SimpleNamespace(atmosphere=SimpleNamespace(saved=SimpleNamespace(
            vertical_velocity=xp.asarray(local_w))))
    assert look.due(15) and not look.due(10) and not look.due(5)
    look.look(15, refl=refls, drivers=drivers)
    return trig.evaluator.drain()[0], look


def look_over_mesh(xp, run_dir, refl, w):
    trig = trigger(xp, run_dir)
    trig.look(15, {"refl10cm": xp.asarray(refl), "w": xp.asarray(w)})
    return trig.evaluator.drain()[0]


def backends():
    yield pytest.param("numpy", id="host")
    yield pytest.param("cupy", id="cuda", marks=[pytest.mark.gpu, pytest.mark.skipif(
        importlib.util.find_spec("cupy") is None or not _cuda(), reason="needs CUDA CuPy")])


def _cuda():
    try:
        from woof import backend
        return backend.active() == "cuda"
    except Exception:
        return False


@pytest.mark.parametrize("name", backends())
def test_a_look_over_classes_is_the_look_over_the_whole_mesh(name, tmp_path):
    xp = np if name == "numpy" else importlib.import_module("cupy")
    la, *_ = grid()
    refl, w = fields(la.size)
    parts = classes(la.size)
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    record, look = look_over_classes(xp, tmp_path / "a", refl, w, parts)
    reference = look_over_mesh(xp, tmp_path / "b", refl, w)
    if name == "numpy":
        assert np.array_equal(record, reference)
    else:
        # The evaluator's device area sums (bincount and sum reductions: object and cover areas, centroids)
        # are not reproducible in the last ulp on CUDA, the fast default: two whole-mesh looks over the same
        # buffers already differ there.  The held flags, the maxima and the counted cells are exact; the
        # areas (columns 2 and 4) and the object slots agree to 1e-12.
        assert np.array_equal(record[:, [0, 1, 3]], reference[:, [0, 1, 3]])
        np.testing.assert_allclose(record, reference, rtol=1e-12, atol=0.0)
    assert record[0, 0] == 1.0 and record[1, 0] == 1.0, "both blocks hold"
    assert sum(look.classes[i].size for i in look.classes) == look.trigger.evaluator.geometry.size


def test_cadence_off_the_macro_boundary_is_refused_by_name(tmp_path):
    assert cadence_refusal(15, 5) is None
    message = cadence_refusal(15, 4)
    assert "cadence_s" in message and "macro" in message
    with pytest.raises(nt.NestTriggerRefusal, match="whole number of macro steps"):
        LtsLook(trigger(np, tmp_path), np, n_cells=10, top=4, classes=1)


def test_a_column_source_reduced_another_way_is_refused():
    fields_table = {"wmin": {"source": "w", "reduce": "column_min"}, "mucape": {"source": "cape", "reduce": "cell"}}
    assert "column_min" in column_reduction_refusal(fields_table, ["w"])
    assert column_reduction_refusal(fields_table, ["cape"]) is None


def test_a_class_that_never_joined_stops_the_look(tmp_path):
    look = LtsLook(trigger(np, tmp_path), np, n_cells=10, top=5, classes=2)
    with pytest.raises(RuntimeError, match="never joined"):
        look.look(15, refl={}, drivers={})


def test_the_mpas_class_seat_holds_reflectivity_for_the_coordinator(tmp_path):
    from woof.hex.mpasphys.nest_look_v842 import ClassNestLook

    shared = LtsLook(trigger(np, tmp_path), np, n_cells=10, top=5, classes=1)
    seat = ClassNestLook(shared, 0, 5, np)
    seat.begin(2)                         # class step 2 at rate 5 ends at base step 10: no look
    assert not seat.due and not seat.look_due
    seat.begin(3)                         # base step 15: a look boundary on the cadence
    assert seat.due and seat.look_due
    fields_ = {"qv": np.zeros((4, 6), np.float32)}
    seat.form(fields_, {}, diagnostics_formed=False,
              launch_radar=lambda f, out, device_math_source: out["refl10cm"].fill(7.0), device_math_source="")
    seat.after_step(3)                    # the class moves on; the held reflectivity stays for the coordinator
    held = seat.take()
    assert held is not None and float(held.max()) == 7.0 and seat.take() is None


def test_mpas_admission_refuses_moving_and_several_cards_only(monkeypatch):
    from woof.hex.mpasphys import lts_v842

    monkeypatch.delenv(nt.NEST_TRIGGERS_ENV, raising=False)
    layout = SimpleNamespace(configs={"config_IAU_option": "off"}, dimensions={"nCells": 10, "nCellsSolve": 10})
    config = SimpleNamespace(table_key="mpasphys_v842")
    several = SimpleNamespace(nest_triggers="/t.toml", samehost_devices="0,1")
    assert "one card" in lts_v842.admission_refusal(several, layout, config, None)
    one = SimpleNamespace(nest_triggers="/t.toml", samehost_devices=None)
    assert lts_v842.admission_refusal(one, layout, config, object()) == nt.MOVING_REFUSAL
    message = lts_v842.admission_refusal(one, layout, config, None)
    assert message is None or "nest" not in message, message


def _device_cupy():
    try:
        from woof import backend
        if backend.active() not in ("cuda", "mlx"):
            return None
        return importlib.import_module("cupy")
    except Exception:
        return None


TABLE_TOML = """[hex_nests]
max_firings = 2
sustain_looks = 1
cadence_s = 900
area = { box = { south = 31, north = 39, west = -103, east = -93 } }
nest = { dx_km = 3, size_km = 400, hours = 6 }

[[hex_nests.when]]
all = [ { field = "storm_object", op = ">=", value = 45, object_km2 = 500 } ]

[[hex_nests.when]]
all = [ { field = "wmax", op = ">=", value = 12.0, cover_km2 = 200 } ]
"""


def test_the_arwen_class_executor_arms_and_looks_on_the_device(tmp_path):
    """The ArWen route's arming (fullstep_lts_forecast_v841._arm_class_look) on the card: CUDA, or Metal."""
    cp = _device_cupy()
    if cp is None:
        pytest.skip("needs the CUDA or Metal backend")
    from woof.hex.drivers.fullstep_lts_forecast_v841 import _arm_class_look

    la, lo, coc, ne, area = grid()
    mesh = SimpleNamespace(latCell=np.radians(la), lonCell=np.radians(lo), areaCell=area, cellsOnCell=coc,
                           nEdgesOnCell=ne, n_cells=int(la.size))
    path = tmp_path / "table.toml"
    path.write_text(TABLE_TOML)
    parts = classes(la.size)
    run = tmp_path / "run"
    run.mkdir()
    look = _arm_class_look(str(path), host={"prepared": SimpleNamespace(mesh=mesh), "scalar_names": ["qv"]},
                           schedule={"steps": 60, "start_time": START, "forecast_hours": 12.0}, output_root=run, start_step=0, base_dt=DT,
                           top=5, stacks=[{"backend": SimpleNamespace(computes_reflectivity=lambda: True)}] * 3,
                           layouts=[SimpleNamespace(cell_l2g=l2g, n_owned_cells=owned) for l2g, owned in parts],
                           class_meshes=[None] * 3, n_global_cells=int(la.size), cp=cp)
    assert look.due(15) and not look.due(10)
    refl, w = fields(la.size)
    refls, drivers = {}, {}
    for index, (l2g, owned) in enumerate(parts):
        refls[index] = cp.asarray(refl[:, l2g])
        drivers[index] = SimpleNamespace(atmosphere=SimpleNamespace(saved=SimpleNamespace(
            vertical_velocity=cp.asarray(w[:, l2g]))))
    look.look(15, refl=refls, drivers=drivers)
    receipt = look.finish(run)
    assert receipt["looks"] == 1 and receipt["local_time_stepping"]["classes"] == 3
    import json
    row = [json.loads(line) for line in (run / nt.LOOKS_NAME).read_text().splitlines()][-1]
    assert [block["held"] for block in row["blocks"]] == [True, True], row
    # The firing itself waits on the measured nest budget (woof.hex.nest_budget), as on the fixed step.
    assert "card fit" in row["decision"], row["decision"]
    assert (run / "nest-trigger-receipt.json").is_file()
