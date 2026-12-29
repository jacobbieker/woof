"""Boundary values for chemistry rows on a limited-area hex run (woof.hex.chem_boundary), and MICM's use of them.

The rows go through the regional runtime's own scalar kernels, on the synthetic seven-ring strip of
tests/test_hex_chem_lbc_runs.py: they must get the words the kernels give the same rows driven alone, and leave
every other species as it was.  The MICM part runs the MPAS suite route's SuiteChemistry on a stand-in limited-area
mesh whose arrays carry MPAS's garbage cell: the solve is the closed mesh's, and only the boundary differs.
"""
from __future__ import annotations

from datetime import datetime, timedelta
import json
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

import test_hex_chem_lbc_runs as strip
from woof.hex import chem_boundary, chem_transport
from woof.hex.cuda_regional_forecast_v841 import driven_scalar_segments
from woof.hex.regional_v841 import N_RELAX_ZONE

T0 = datetime(2021, 6, 21, 10, 0)


def test_a_block_continues_the_driven_run_or_starts_its_own():
    assert chem_boundary.with_rows(((0, 0, 6),), first=6, pool_first=6, count=4) == ((0, 0, 10),)
    assert chem_boundary.with_rows(((0, 0, 3),), first=6, pool_first=3, count=4) == ((0, 0, 3), (6, 3, 4))
    with pytest.raises(ValueError, match="overlap"):
        chem_boundary.with_rows(((0, 0, 6),), first=5, pool_first=6, count=1)


def test_frames_are_linear_in_time_and_hold_the_garbage_cell_at_zero():
    a, b, c = (np.full((2, 3, 4), v, np.float32) for v in (1.0, 3.0, 11.0))
    reads = []

    def reader(tag, value):
        return lambda: reads.append(tag) or value

    rows = chem_boundary.FrameRows([(T0 + timedelta(hours=2), reader("c", c)), (T0, reader("a", a)),
                                    (T0 + timedelta(hours=1), reader("b", b))])
    cells = np.array([1, 3, 4])                    # 4 is the garbage cell past the mesh's four
    at = lambda s, d: rows.values(np, (2, 3, 3), cells, T0 + timedelta(seconds=s), np.float32(d))
    assert np.all(at(0, 0)[:, :, :2] == 1.0) and np.all(at(0, 0)[:, :, 2] == 0.0)
    np.testing.assert_allclose(at(900, 900)[:, :, :2], 2.0, rtol=1e-6)
    assert np.all(at(3600 - 60, 60)[:, :, :2] == 3.0)   # a step's end on the frame time is the frame
    np.testing.assert_allclose(at(3600, 1800)[:, :, :2], 7.0, rtol=1e-6)
    assert reads == ["a", "b", "c"], "each frame is read once, when its interval is entered"
    with pytest.raises(ValueError, match="cover"):
        at(7200 - 30, 60)
    with pytest.raises(ValueError, match="at least two"):
        chem_boundary.FrameRows([(T0, reader("a", a))])


# -- the regional runtime's scalar kernels -----------------------------------------------------------------------

def _driver(cp, model, pool):
    rt = strip._runtime(cp, cp.asarray(pool), driven_scalar_segments(pool.shape[0]))
    rt.clock = T0
    rt.atmosphere.state = NS(scalars=cp.asarray(model))
    return NS(regional_v841=rt, atmosphere=rt.atmosphere)


@pytest.mark.parametrize("ring", [False, True])
@pytest.mark.parametrize("fast", [False, True])
@pytest.mark.parametrize("first", [3, 6])
def test_the_rows_take_the_kernels_words_and_nothing_else_moves(ring, fast, first, monkeypatch):
    cp = pytest.importorskip("cupy")
    from woof.hex import cuda_regional_forecast_fast_v841 as quick
    import types
    nlev, values = 4, [1.0e-6, 0.0, 3.0e-9]
    model, pool = strip._fields(first + 3, nlev, 1), strip._fields(3, nlev, 2)
    driver = _driver(cp, model, pool)
    chem_boundary.drive_rows(driver, first=first, count=3, source=chem_boundary.ConstantRows(values))
    rt = driver.regional_v841
    assert rt.driven_scalars == 6 and hasattr(rt.driving, "state_at_support")
    if fast:                                       # what install_fast_regional_methods binds
        rt._bdy_adjust_scalars_ring = types.MethodType(quick._bdy_adjust_scalars_ring_fast, rt)
        rt.bdy_adjust_scalars = types.MethodType(quick._bdy_adjust_scalars_fast, rt)
    got = cp.asnumpy(strip._step(rt, cp.asarray(model), ring=ring, monkeypatch=monkeypatch))
    alone = np.broadcast_to(np.asarray(values, np.float32)[:, None, None], (3, nlev, model.shape[-1])).copy()
    # each block alone: without the added rows, and the rows as the leading run of their own pool
    plain = cp.asnumpy(strip._step(strip._runtime(cp, cp.asarray(pool), driven_scalar_segments(3)),
                                   cp.asarray(model[:first]), ring=ring, monkeypatch=monkeypatch))
    alone = cp.asnumpy(strip._step(strip._runtime(cp, cp.asarray(alone), driven_scalar_segments(3)),
                                   cp.asarray(model[first:]), ring=ring, monkeypatch=monkeypatch))
    assert got[:first].tobytes() == plain.tobytes()
    assert got[first:].tobytes() == alone.tobytes()
    spec = np.flatnonzero(strip._RINGS > N_RELAX_ZONE)
    assert np.all(got[first:][:, :, spec] == np.asarray(values, np.float32)[:, None, None])
    relax = np.flatnonzero((strip._RINGS > 1) & (strip._RINGS <= N_RELAX_ZONE))
    assert np.all(got[first:][:, :, relax] != model[first:][:, :, relax]), "the relaxation zone is pulled"


def test_clean_air_inflow_reaches_the_boundary_cells(monkeypatch, capsys):
    """FQ49: ``mark_zero_inflow`` widened ``driven_scalars`` and the kernels launch per ``scalar_segments``."""
    cp = pytest.importorskip("cupy")
    model, pool = strip._fields(8, 3, 5), strip._fields(3, 3, 6)      # stream 3, undriven 3, two tracers
    spec = np.flatnonzero(strip._RINGS > N_RELAX_ZONE)
    out = {}
    for key in ("1", "0"):
        monkeypatch.setenv(chem_boundary.ROWS_ENV, key)
        driver = _driver(cp, model, pool)
        chem_transport.mark_zero_inflow(driver, count=2)
        chem_transport.mark_zero_inflow(driver, count=2)            # twice is once
        out[key] = cp.asnumpy(strip._step(driver.regional_v841, cp.asarray(model), ring=True,
                                          monkeypatch=monkeypatch))
    assert "rows 7 to 8" in capsys.readouterr().out
    assert np.all(out["1"][6:][:, :, spec] == 0.0)
    assert np.array_equal(out["1"][3:6], model[3:6]), "species the stream lacks stay the scheme's"
    assert np.array_equal(out["0"][6:], model[6:]), "the go-back key keeps the rows as they were: untouched"
    assert np.array_equal(out["0"][:6], out["1"][:6])


# -- MICM's boundary block ---------------------------------------------------------------------------------------

MECHANISM = Path(__file__).resolve().parent / "data" / "micm_oracle" / "chempas_a_chapman_nox.yaml"
INITIAL = {"O2": 0.231, "O3": 1e-6, "NO": 2e-9, "NO2": 5e-9}
SPECIES = ("O1D", "O2", "O", "O3", "NO", "NO2")


def _raw(**block):
    return {"schema": "gpuwm-hex.chemistry/v1", "micm": {
        "micm_file": str(MECHANISM), "initial_mass_mixing_ratio": INITIAL,
        "photolysis": {"jO2": {"j_max": 1e-11}, "jO3_O": {"j_max": 4e-4}, "jO3_O1D": {"j_max": 3e-5},
                       "jNO2": {"j_max": 8e-3}}, **block}}


def _write(tmp_path, **block):
    path = tmp_path / "chemistry.json"
    path.write_text(json.dumps(_raw(**block)))
    return path


def test_the_boundary_block_is_read_and_checked_by_name(tmp_path):
    from woof.hex import chem_micm_hex
    load = lambda **block: chem_micm_hex.load(_write(tmp_path, **block), _raw(**block))[2]
    assert load()["boundary"] is None
    assert load(boundary="initial")["boundary"]["constants"] == {**dict.fromkeys(SPECIES, 0.0), **INITIAL}
    assert set(load(boundary="zero")["boundary"]["constants"].values()) == {0.0}
    two = [{"path": "b.nc", "valid_time": "2021-06-21T11:00:00Z"}, {"path": "a.nc", "valid_time": "2021-06-21T10:00:00Z"}]
    found = load(boundary={"frames": two, "mass_mixing_ratio": {"O1D": 0.0}})["boundary"]
    assert [Path(p).name for _, p in found["frames"]] == ["a.nc", "b.nc"]
    for block, match in (("inflow", "initial"), ({}, "initial"), ({"mass_mixing_ratio": {"O3": 1e-6}}, "no value for"),
                         ({"mass_mixing_ratio": {"XX": 1.0}}, "does not transport"),
                         ({"mass_mixing_ratio": {"O3": -1.0}}, "nonnegative"),
                         ({"frames": two[:1]}, "two or more"), ({"frames": [two[0], two[0]]}, "two or more"),
                         ({"frames": [{"path": "a.nc"}] * 2}, "needs exactly"),
                         ({"frames": two, "mass_mixing_ratio": dict.fromkeys(SPECIES, 0.0)}, "would not be read")):
        with pytest.raises(ValueError, match=match):
            load(boundary=block)


NZ, NCELLS = 5, strip._RINGS.size - 1
LAT, LON = np.radians(np.linspace(20.0, 34.0, NCELLS)), np.radians(np.linspace(-10.0, 5.0, NCELLS))
REGISTRY = ("qv", "qc", "qr", "qi")
DT = 60.0


def _prepared(cp, width):
    """MPAS-to-physics columns; the garbage column holds words no chemistry may read."""
    z = np.linspace(0.0, 12000.0, NZ + 1)[:, None] * np.ones(width)
    p = 101325.0 * np.exp(-0.5 * (z[1:] + z[:-1]) / 8000.0) * (1 + 1e-3 * np.arange(width))
    t = 290.0 - 6.5e-3 * 0.5 * (z[1:] + z[:-1])
    fields = {"pres_p": p, "t_p": t, "rho_dry": p / (287.0 * t), "z_p": z}
    if width > NCELLS:
        for value in fields.values():
            value[..., NCELLS:] = np.nan
    return NS(**{name: cp.asarray(value, dtype=cp.float32) for name, value in fields.items()})


def _suite(cp, tmp_path, *, regional, restart=None, scalars=None, **block):
    from woof.hex.mpasphys.chemistry_v842 import SuiteChemistry
    path = _write(tmp_path, **block)
    arrays = {"areaCell": np.full(NCELLS, 2.25e8), "latCell": LAT, "lonCell": LON}
    if regional:
        arrays["bdyMaskCell"] = strip._RINGS[:NCELLS]
    mesh = NS(n_cells=NCELLS, attrs={}, arrays=arrays)
    grid = tmp_path / "grid.nc"
    grid.write_bytes(b"grid")
    chem = SuiteChemistry(path, registry_names=REGISTRY, mesh=mesh, nlev=NZ, grid_path=grid,
                          start_text=T0.strftime("%Y-%m-%d_%H:%M:%S"), configs={}, dt=DT)
    width = NCELLS + int(regional)
    if scalars is None:
        host = NS(scalars=strip._fields(4, NZ, 9)[:, :, :width])
        chem.extend_state(host)
        scalars = host.scalars
    chem.restart = restart
    if regional:
        dycore = _driver(cp, scalars, strip._fields(3, NZ, 2))
    else:
        dycore = NS(atmosphere=NS(state=NS(scalars=cp.asarray(scalars))))
    chem._columns = lambda atmosphere: _prepared(cp, width)
    chem.bind(dycore=dycore, cache=None, coupling=NS(session=NS(field=_no_field)))
    return chem, dycore


def _no_field(pool, name):
    raise KeyError("this stand-in session holds no field")


def test_micm_on_a_limited_area_suite_run(tmp_path, monkeypatch):
    cp = pytest.importorskip("cupy")
    with pytest.raises(ValueError, match="what flows in"):
        _suite(cp, tmp_path, regional=True)
    with pytest.raises(ValueError, match="no lateral boundary"):
        _suite(cp, tmp_path, regional=False, boundary="initial")
    inflow = {**dict.fromkeys(SPECIES, 0.0), "O2": 0.231, "O3": 4e-6}
    closed, plain = _suite(cp, tmp_path, regional=False)
    chem, dycore = _suite(cp, tmp_path, regional=True, boundary={"mass_mixing_ratio": inflow})
    nreg = len(REGISTRY)
    before = cp.asnumpy(dycore.atmosphere.state.scalars)
    for _ in range(3):
        closed.step(session=None, dt=DT)
        chem.step(session=None, dt=DT)
    got, want = (cp.asnumpy(d.atmosphere.state.scalars) for d in (dycore, plain))
    assert got[nreg:, :, :NCELLS].tobytes() == want[nreg:].tobytes(), "the solve is the closed mesh's, word for word"
    assert got[..., NCELLS:].tobytes() == before[..., NCELLS:].tobytes(), "the garbage cell takes no chemistry"
    assert got[:nreg].tobytes() == before[:nreg].tobytes()
    assert chem.history_fields()["o3_column_mass"][0].shape == (NCELLS,)
    receipt = chem.write_ledger(tmp_path)
    assert receipt["inputs"]["boundary"]["constants"]["O3"] == 4e-6
    # the regional runtime then drives the six rows, and not qi, which the stream lacks
    driven = cp.asnumpy(strip._step(dycore.regional_v841, dycore.atmosphere.state.scalars, ring=True,
                                    monkeypatch=monkeypatch))
    spec = np.flatnonzero(strip._RINGS > N_RELAX_ZONE)
    want_spec = np.array([inflow[s] for s in SPECIES], np.float32)[:, None, None]
    assert np.all(driven[nreg:][:, :, spec] == want_spec)
    assert driven[3].tobytes() == before[3].tobytes()


def _frame_file(path, names, values, when, grid):
    netCDF4 = pytest.importorskip("netCDF4")
    from woof.hex.chem_emissions import SCHEMA, digest
    from datetime import timezone
    with netCDF4.Dataset(str(path), "w", format="NETCDF3_64BIT_OFFSET") as out:
        out.setncatts({"schema": SCHEMA, "basis": "dry_air", "mesh_sha256": digest(grid),
                       "valid_time_unix": np.int32(when.replace(tzinfo=timezone.utc).timestamp())})
        out.createDimension("nVertLevels", NZ)
        out.createDimension("nCells", NCELLS)
        for name, value in zip(names, values):
            var = out.createVariable(name, "f4", ("nVertLevels", "nCells"))
            var.units = "kg kg-1"
            var[:] = value


def test_dated_frames_start_and_drive_the_rows_and_a_resume_checks_them(tmp_path, monkeypatch):
    cp = pytest.importorskip("cupy")
    grid = tmp_path / "grid.nc"
    grid.write_bytes(b"grid")
    names = ("o2", "o3", "no", "no2")
    a, b = np.full((4, NZ, NCELLS), 2e-6, np.float32), np.full((4, NZ, NCELLS), 4e-6, np.float32)
    a *= 1 + np.arange(NCELLS, dtype=np.float32) / 10
    _frame_file(tmp_path / "a.nc", names, a, T0, grid)
    _frame_file(tmp_path / "b.nc", names, b, T0 + timedelta(hours=1), grid)
    frames = [{"path": "a.nc", "valid_time": "2021-06-21T10:00:00Z"},
              {"path": "b.nc", "valid_time": "2021-06-21T11:00:00Z"}]
    block = dict(initial_mass_mixing_ratio={"O": 1e-20}, initial_frame={"path": "a.nc"},
                 boundary={"frames": frames, "mass_mixing_ratio": {"O1D": 0.0, "O": 0.0}})
    chem, dycore = _suite(cp, tmp_path, regional=True, **block)
    scalars = dycore.atmosphere.state.scalars
    got = cp.asnumpy(scalars)[len(REGISTRY):]
    assert np.array_equal(got[[1, 3, 4, 5]][:, :, :NCELLS], a) and np.all(got[2] == np.float32(1e-20))
    rt = dycore.regional_v841
    rt.clock = T0 + timedelta(minutes=30) - timedelta(seconds=rt.outer_dt)
    driven = cp.asnumpy(strip._step(rt, scalars, ring=True, monkeypatch=monkeypatch))[len(REGISTRY):]
    spec = np.flatnonzero(strip._RINGS[:NCELLS] > N_RELAX_ZONE)
    np.testing.assert_allclose(driven[3][:, spec], 0.5 * (a + b)[1][:, spec], rtol=1e-6)
    assert np.all(driven[0][:, spec] == 0.0)
    chem.step(session=None, dt=DT)
    payload = chem.restart_state()
    kept = cp.asnumpy(dycore.atmosphere.state.scalars)
    _suite(cp, tmp_path, regional=True, restart=payload, scalars=kept, **block)
    _frame_file(tmp_path / "b.nc", names, b * 2, T0 + timedelta(hours=1), grid)
    late = [{**f, "valid_time": f["valid_time"].replace("T1", "T2")} for f in frames]
    with pytest.raises(ValueError, match="the run starts at"):
        _suite(cp, tmp_path, regional=True, **{**block, "boundary": {**block["boundary"], "frames": late}})
    with pytest.raises(ValueError, match="source-file identity"):
        _suite(cp, tmp_path, regional=True, restart=payload, scalars=kept, **block)


def test_one_boundary_frame_is_refused_on_a_limited_area_suite_run(monkeypatch):
    from types import SimpleNamespace
    from woof.hex import chem_emissions
    from woof.hex.mpasphys.chemistry_v842 import SuiteChemistry
    monkeypatch.setattr(chem_emissions, "digest", lambda path: "0" * 64)
    chem = object.__new__(SuiteChemistry)
    inputs = {"valid_time": "2021-06-21T10:00:00Z", "mesh_sha256": "0" * 64, "boundary": [{}]}
    chem.__dict__.update(transport=SimpleNamespace(raw={"inputs": inputs}), release=None, config=object(), restart=None,
                         grid_path=None, start_text="2021-06-21_10:00:00", dycore=SimpleNamespace(regional_v841=object()))
    with pytest.raises(ValueError, match="at least two boundary frames"):
        chem._attach_inputs()
    # the go-back key takes such a run as before: it goes on to bind the frames
    monkeypatch.setenv(chem_boundary.ROWS_ENV, "0")
    monkeypatch.setattr(chem_emissions, "attach", lambda *a: (_ for _ in ()).throw(LookupError("bound")))
    with pytest.raises(LookupError, match="bound"):
        chem._attach_inputs()


def test_frames_that_start_after_the_run_stop_a_suite_tracer_run_at_attach(monkeypatch):
    from types import SimpleNamespace
    from woof.hex import chem_transport as transport
    from woof.hex.mpasphys.chemistry_v842 import SuiteChemistry
    monkeypatch.setattr(transport, "mark_zero_inflow", lambda *a, **k: None)
    source = chem_boundary.FrameRows([(T0 + timedelta(hours=h), lambda: None) for h in (1, 2)])
    driving = chem_boundary.RowBoundaryDriving(object(), pool_rows=1, count=1, source=chem_boundary.ZeroRows())
    dycore = SimpleNamespace(regional_v841=SimpleNamespace(driving=driving), atmosphere=SimpleNamespace(
        state=SimpleNamespace(time_seconds=0.0)))
    chem = object.__new__(SuiteChemistry)
    chem.__dict__.update(names=("a",), dycore=dycore, start_text=T0.strftime("%Y-%m-%d_%H:%M:%S"))
    runtime = SimpleNamespace(boundary_source=source, restart_provider_receipt=LookupError, provider_receipt=None)
    with pytest.raises(ValueError, match="the run starts at"):
        chem._open_ledger(runtime)
    dycore.atmosphere.state.time_seconds = 3600.0
    with pytest.raises(ValueError, match="source-file identity"):
        chem._open_ledger(runtime)
    assert driving.row_source is source
