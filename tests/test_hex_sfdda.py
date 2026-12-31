"""Hex surface analysis nudging (grid_sfdda = 1): woof.hex.sfdda against WRF's SFDDAGD operator."""
from types import SimpleNamespace

import numpy as np
import pytest

from woof import backend  # noqa: F401  (installs the cupy facade on host and Metal)
from woof.hex import sfdda
from woof.spectral_nudging import surface_gpu
from woof.spectral_nudging.config import NudgingConfig

NZ, NC = 6, 5


def _config(**over):
    row = dict(enabled=True, convention="wrf", mode="grid", grid_sfdda=1, gfdda_interval_m=60.0, guv=0.0, gt=0.0,
               gq=0.0, sgfdda_interval_m=60.0, sgfdda_end_h=2.0, guv_sfc=3e-4, gt_sfc=2e-4, gq_sfc=1e-4,
               rinblw=250.0)
    row.update(over)
    return NudgingConfig(**row)


def _bits(a):
    return np.ascontiguousarray(a, dtype=np.float32).view(np.uint32)


def test_cell_source_edits_only_the_tendency_kernel():
    source, _ = sfdda.surface_source(False)
    cells = sfdda.cell_source(source)
    head = source.partition('extern "C" __global__ void sfc_tendencies(')[0]
    assert cells.startswith(head)
    assert "c-nx" not in cells.partition('void sfc_tendencies(')[2].partition("// PXLSM")[0]
    with pytest.raises(RuntimeError, match="update woof.hex.sfdda"):
        sfdda.cell_source(source.replace("if(j>0)", "if(j>=1)"))


def test_pbl_weights_are_sf_pack_s_rule():
    cp = pytest.importorskip("cupy")
    height = cp.asarray(np.arange(NZ + 1, dtype=np.float32)[:, None] * np.float32(100.) * np.ones((1, 3), np.float32))
    got = cp.asnumpy(sfdda.pbl_weights(height, cp.asarray(np.array([50., 250., 5000.], np.float32))))
    np.testing.assert_array_equal(got[:, 0], np.float32([0, .1, 1, 1, 1, 1]))
    np.testing.assert_array_equal(got[:, 1], np.float32([0, 0, 0, .1, 1, 1]))
    np.testing.assert_array_equal(got[:, 2], np.float32([0, .1, 1, 1, 1, 1]))  # above the top: kpbl = 1


def test_cell_kernel_words_are_wrf_words_on_a_uniform_grid():
    """A horizontally uniform WRF grid has the same neighbour in every direction, so its interior C-grid
    point is the hex cell: the WRF operator and the cell operator must give the same words."""
    cp = pytest.importorskip("cupy")
    rng = np.random.default_rng(124)
    f = np.float32
    nz, ny, nx = NZ, 5, 5
    profile = dict(u=rng.normal(4, 2, nz), v=rng.normal(-1, 2, nz), theta=290 + 3 * np.arange(nz),
                   temperature=288 - 4 * np.arange(nz), qv=.01 * np.exp(-np.arange(nz) / 3.),
                   pressure=1.0e5 - 6000. * np.arange(nz), z=130 + 80. * np.arange(nz))
    plane = dict(ht=100., regime=4., znt=.1)
    analysis = np.float32([[5.5, -2.0, 291.0, .011], [6.5, -1.0, 292.5, .012]])
    density = np.float32([.9, .7])
    wpbl = np.float32([0, 0, .1, 1, 1, 1])
    wzfac = f(1.0)
    factors = cp.asarray(f([.25, .8]))
    coeffs = (f(3e-4), f(2e-4), f(1e-4))

    def run(module, gy, gx, ny_arg, nx_arg):
        def full(value):
            return cp.asarray(np.ascontiguousarray(
                np.broadcast_to(np.asarray(value, f)[:, None, None], (nz, gy, gx))))
        fields = [full(profile[n]) for n in ("u", "v", "theta", "temperature", "qv", "pressure", "z")]
        fields += [cp.full((gy, gx), f(plane[n]), cp.float32) for n in ("ht", "regime", "znt")]
        old, new = (cp.asarray(np.ascontiguousarray(np.broadcast_to(row[:, None, None], (4, gy, gx))))
                    for row in analysis)
        dens = cp.asarray(np.ascontiguousarray(np.broadcast_to(density[:, None, None], (2, gy, gx))))
        weights = cp.asarray(np.ascontiguousarray(np.broadcast_to(wpbl[None, :, None, None], (4, nz, gy, gx))))
        out = cp.zeros((4, nz, gy, gx), cp.float32)
        spare = cp.zeros((gy, gx), cp.float32)
        module.get_function("sfc_tendencies")(((gx * gy + 127) // 128,), (128,), (
            *fields, old, new, dens, weights, cp.full((4, nz), wzfac, cp.float32), out, spare, spare,
            np.int32(nx_arg), np.int32(ny_arg), np.int32(nz), np.int32(0), factors, *coeffs))
        return cp.asnumpy(out)

    source, options = sfdda.surface_source(surface_gpu._strict(None))
    wrf = run(cp.RawModule(code=source, options=options), ny, nx, ny, nx)
    cells = run(cp.RawModule(code=sfdda.cell_source(source), options=options), 1, 3, 1, 3)
    assert np.count_nonzero(cells) > 0
    for column in range(3):
        np.testing.assert_array_equal(_bits(cells[:, :, 0, column]), _bits(wrf[:, :, 2, 2]))


def _frames(tmp_path, n_frames=3, odis=False):
    netCDF4 = pytest.importorskip("netCDF4")
    paths = []
    for i in range(n_frames):
        path = tmp_path / f"sfc{i}.nc"
        with netCDF4.Dataset(path, "w") as d:
            d.createDimension("Time", None)
            d.createDimension("nCells", NC)
            d.createDimension("StrLen", 64)
            stamp = f"2026-01-01_{i:02d}:00:00".ljust(64)
            d.createVariable("xtime", "S1", ("Time", "StrLen"))[0] = np.array(list(stamp), "S1")
            for name, value in (("u10", 6.0 + i), ("v10", -2.0), ("th2m", 292.0), ("q2", .009)):
                d.createVariable(name, "f4", ("Time", "nCells"))[0] = np.full(NC, value, np.float32)
            if odis:
                d.createVariable("odis", "f4", ("Time", "nCells"))[0] = np.linspace(0., 500., NC)
        paths.append(path)
    return paths


def _surface(tmp_path, config, **kwargs):
    cp = pytest.importorskip("cupy")
    frames = sfdda.surface_frames(_frames(tmp_path, **kwargs), start_time="2026-01-01_00:00:00")
    mesh = SimpleNamespace(n_cells=NC, arrays={})
    z = (np.arange(NZ + 1, dtype=np.float32)[:, None] * np.float32(120.) * np.ones((1, NC + 1), np.float32))
    return sfdda.HexSurfaceNudging(config, frames=frames, mesh=mesh, zgrid=z, dt=60.0, run_seconds=7200.0,
                                   mask=cp.asarray(np.float32([1, 1, 1, 1, 0, 0])[None]))


def test_tendencies_pull_the_pbl_toward_the_surface_analysis(tmp_path):
    cp = pytest.importorskip("cupy")
    nudge = _surface(tmp_path, _config())
    shape = (NZ, NC + 1)                                           # one padding column
    full = lambda v: cp.full(shape, np.float32(v), cp.float32)     # noqa: E731
    plane = lambda v: cp.full(NC + 1, np.float32(v), cp.float32)   # noqa: E731
    out = cp.asnumpy(nudge.tendencies(
        time_seconds=1800.0, theta=full(290), qv=full(.008), u=full(3), v=full(0), pressure=full(95000),
        pblh=plane(200), znt=plane(.1), regime=plane(2)))
    u, v, theta, qv = out
    assert u.shape == (NZ, NC)
    # Halfway between the first two records: u10 = 6.5 m/s; PBL weight 1, 1, 0.9 then 0.
    np.testing.assert_allclose(u[:2, 0], 3e-4 * (6.5 - 3), rtol=1e-6)
    np.testing.assert_allclose(u[2, 0], 3e-4 * 0.9 * (6.5 - 3), rtol=1e-5)
    np.testing.assert_allclose(v[:2, 0], 3e-4 * -2.0, rtol=1e-6)
    np.testing.assert_allclose(theta[0, 0], 2e-4 * 2.0, rtol=1e-6)
    np.testing.assert_allclose(qv[0, 0], 1e-4 * 0.001, rtol=1e-4)
    assert np.all(out[:, 3:] == 0) and np.all(out[..., 4] == 0)   # above the PBL; specified zone


def test_window_end_and_observation_distance(tmp_path):
    cp = pytest.importorskip("cupy")
    nudge = _surface(tmp_path, _config(sgfdda_end_h=1.0, rinblw=250.0), odis=True)
    density = cp.asnumpy(nudge.densities[0])
    assert density[0] == 1.0 and np.isclose(density[-1], 0.2, atol=1e-6)    # 1.8 - 1.6 min(odis/rinblw, 1)
    shape = (NZ, NC)
    args = dict(theta=cp.full(shape, 290, cp.float32), qv=cp.full(shape, .008, cp.float32),
                u=cp.zeros(shape, cp.float32), v=cp.zeros(shape, cp.float32),
                pressure=cp.full(shape, 95000, cp.float32), pblh=cp.full(NC, 200, cp.float32),
                znt=cp.full(NC, .1, cp.float32), regime=cp.full(NC, 2, cp.float32))
    assert np.count_nonzero(cp.asnumpy(nudge.tendencies(time_seconds=0.0, **args))) > 0
    assert np.count_nonzero(cp.asnumpy(nudge.tendencies(time_seconds=3660.0, **args))) == 0


def test_refusals_by_name(tmp_path):
    from woof.hex import fdda_nudging as nudging

    codes = [r.code for r in nudging.refusals(_config(), limited_area=False)]
    assert codes == ["HEX_NUDGING_SFDDA"]
    assert nudging.refusals(_config(), limited_area=False, surface=True) == []
    fasdas = nudging.refusals(_config(grid_sfdda=2), limited_area=False, surface=True)
    assert [r.code for r in fasdas] == ["HEX_NUDGING_FASDAS"]
    with pytest.raises(nudging.HexNudgingRefusal, match="HEX_SFDDA_ANALYSIS_CLOCK"):
        _surface(tmp_path, _config(), n_frames=2)


def test_add_takes_the_suite_seat_s_arguments(tmp_path, monkeypatch):
    """The MPAS suite calls ``HexNudging.add`` with the dycore as ``driver``: its pressure reaches SFDDAGD."""
    import ast
    from pathlib import Path

    from woof.hex import fdda_nudging as nudging

    cp = pytest.importorskip("cupy")
    frames = sfdda.surface_frames(_frames(tmp_path), start_time="2026-01-01_00:00:00")
    mesh = SimpleNamespace(n_cells=NC, n_edges=7, attrs={}, arrays={"latCell": np.zeros(NC), "lonCell": np.zeros(NC)})
    z = np.arange(NZ + 1, dtype=np.float32)[:, None] * np.float32(120.) * np.ones((1, NC), np.float32)
    plane = lambda v: cp.full(NC, np.float32(v), cp.float32)       # noqa: E731
    full = lambda v: cp.full((NZ, NC), np.float32(v), cp.float32)  # noqa: E731
    forcing = nudging.HexNudging(
        _config(), frames=[], mesh=mesh, prep_geometry=SimpleNamespace(n_cells=NC, n_edges=7),
        physics_geometry=None, zgrid=z, scalar_names=("qv",), dt=60.0, kernel_cache=None, run_seconds=3600.0,
        pbl_height=lambda: plane(200), surface_frames=frames, surface_state=lambda: (plane(.1), plane(2)))
    monkeypatch.setattr(forcing, "_reconstruct", lambda normal: {"u": full(3), "v": full(0)})
    coupled = {}
    monkeypatch.setattr(forcing, "couple", lambda tend, **kwargs: coupled.update(tend))
    driver = SimpleNamespace(cache=None, atmosphere=SimpleNamespace(
        reference=SimpleNamespace(pressure_base=full(95000)),
        saved=SimpleNamespace(pressure_perturbation=full(0))))
    state = SimpleNamespace(scalars=cp.asarray(np.full((1, NZ, NC), .008, np.float32)), rho=full(1))
    forcing.add(0, None, 0.0, 60.0, driver=driver, rho_edge=None, normal_velocity=None, state=state,
                theta_m=full(290))
    assert np.count_nonzero(cp.asnumpy(coupled["u"])) > 0 and forcing.forced_steps == 1

    runtime = Path(nudging.__file__).parent / "mpasphys" / "runtime_v842.py"
    calls = [node for node in ast.walk(ast.parse(runtime.read_text())) if isinstance(node, ast.Call)
             and ast.unparse(node.func) == "self.fdda.add"]
    assert calls and all("driver" in {k.arg for k in call.keywords} for call in calls)
