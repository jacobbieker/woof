"""Hex observation nudging (woof.hex.obs_nudging): controls, refusals, the cell KD-tree and the reader.

Device-free.  The kernels are checked against WRF's in tests/test_hex_obs_nudging_gpu.py.
Every observation here is synthetic (tests/hex_obs_synthetic.py).
"""
from datetime import datetime
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex import obs_nudging as obs

import hex_obs_synthetic as synthetic

TOML = """[fdda]
obs_nudge_opt = 1
max_obs = 500
fdda_start = 0.0
fdda_end = 120.0
obs_nudge_wind = 1
obs_coef_wind = 6.0e-4
obs_nudge_temp = 1
obs_coef_temp = 6.0e-4
obs_rinxy = 40.0
obs_twindo = 0.6666667
obs_ionf = 2
"""


def _toml(tmp_path, text=TOML):
    path = tmp_path / "obs.toml"
    path.write_text(text)
    return path


def test_toml_fdda_table_reads_wrf_keys_and_defaults(tmp_path):
    cfg = obs.load_config(_toml(tmp_path))
    assert cfg.obs_nudge_opt == 1 and cfg.obs_rinxy == 40.0 and cfg.obs_ionf == 2
    assert cfg.obs_nudge_mois == 0 and cfg.obs_sfcfacr == 1.0 and cfg.obs_dpsmx == 7.5  # RunConfig defaults
    assert cfg.obs_inputfile == str((tmp_path / "OBS_DOMAIN101").resolve())
    assert obs.refusals(cfg) == []


def test_toml_run_table_and_input_override(tmp_path):
    cfg = obs.load_config(_toml(tmp_path, TOML.replace("[fdda]", "[run]")), input_file=tmp_path / "x" / "OBS")
    assert cfg.obs_coef_temp == 6.0e-4
    assert cfg.obs_inputfile == str(tmp_path / "x" / "OBS")


def test_unknown_key_is_refused_by_name(tmp_path):
    with pytest.raises(obs.HexObsNudgingRefusal, match="HEX_OBS_NUDGING_KEYS"):
        obs.load_config(_toml(tmp_path, TOML + "obs_rinxyy = 3.0\n"))


def test_namelist_fdda_group(tmp_path):
    path = tmp_path / "namelist.input"
    path.write_text("&fdda\n obs_nudge_opt = 1, 0\n max_obs = 300, 300\n fdda_start = 0., 0.\n"
                    " fdda_end = 60., 60.\n obs_nudge_wind = 1, 1\n obs_coef_wind = 6.E-4, 6.E-4\n"
                    " obs_rinxy = 50., 50.\n obs_twindo = 0.5, 0.5\n obs_ionf = 1, 1\n"
                    " obs_inputfile = 'OBS_A'\n/\n")
    cfg = obs.load_config(path)
    assert (cfg.obs_nudge_opt, cfg.max_obs, cfg.obs_rinxy, cfg.obs_twindo) == (1, 300, 50.0, 0.5)
    assert cfg.obs_inputfile == str((tmp_path / "OBS_A").resolve())
    path.write_text(path.read_text().replace("obs_nudge_opt = 1, 0", "obs_nudge_opt = 1, 1"))
    with pytest.raises(obs.HexObsNudgingRefusal, match="HEX_OBS_NUDGING_DOMAIN"):
        obs.load_config(path)


@pytest.mark.parametrize("extra, code", [
    ("obs_scl_neg_qv_innov = 1\n", "HEX_OBS_NUDGING_NEG_QV"),
    ("obs_rinxy = 0.0\n", "HEX_OBS_NUDGING_CONFIG"),
    ("obs_idynin = 1\n", "HEX_OBS_NUDGING_CONFIG"),
])
def test_refusals_by_name(tmp_path, extra, code):
    text = TOML.replace("obs_rinxy = 40.0\n", "") if "rinxy" in extra else TOML
    cfg = obs.load_config(_toml(tmp_path, text + extra))
    assert code in [problem.code for problem in obs.refusals(cfg)]


def test_nothing_nudged_is_refused(tmp_path):
    text = TOML.replace("obs_nudge_wind = 1", "obs_nudge_wind = 0").replace("obs_nudge_temp = 1", "obs_nudge_temp = 0")
    assert [p.code for p in obs.refusals(obs.load_config(_toml(tmp_path, text)))] == ["HEX_OBS_NUDGING_NO_FIELD"]


# ----------------------------------------------------------------------------
# geometry on a small synthetic Delaunay mesh
# ----------------------------------------------------------------------------

def _mesh(center=(40.0, -100.0), half=1.5, step=0.25, bdy=False):
    """Cells on a lat/lon lattice, triangulated (scipy Delaunay), MPAS-style zero-based connectivity."""
    from scipy.spatial import Delaunay

    lat = np.arange(center[0] - half, center[0] + half + 1e-9, step)
    lon = np.arange(center[1] - half, center[1] + half + 1e-9, step)
    la, lo = np.meshgrid(lat, lon, indexing="ij")
    la, lo = la.ravel(), lo.ravel()
    jitter = np.random.default_rng(0).uniform(-0.03, 0.03, (2, la.size))
    la, lo = la + jitter[0], lo + jitter[1]
    triangles = Delaunay(np.stack([lo, la], axis=1)).simplices
    n = la.size
    vertices: list[list[int]] = [[] for _ in range(n)]
    for v, tri in enumerate(triangles):
        for c in tri:
            vertices[c].append(v)
    width = max(len(v) for v in vertices)
    voc = np.full((n, width), -1, dtype=np.int64)
    for c, row in enumerate(vertices):
        voc[c, :len(row)] = row
    arrays = {"latCell": np.radians(la), "lonCell": np.radians(lo), "verticesOnCell": voc,
              "nEdgesOnCell": np.array([len(v) for v in vertices]), "cellsOnVertex": triangles.astype(np.int64)}
    if bdy:
        edge = (np.abs(la - center[0]) > half - 0.3) | (np.abs(lo - center[1]) > half - 0.3)
        arrays["bdyMaskCell"] = np.where(edge, 7, 0)
    return SimpleNamespace(n_cells=n, arrays=arrays, attrs={"sphere_radius": 6371229.0})


def test_barycentric_weights_reproduce_a_linear_field_and_place_the_report():
    mesh = _mesh()
    locator = obs.MeshLocator(mesh)
    rng = np.random.default_rng(1)
    lat = 40.0 + rng.uniform(-1.0, 1.0, 50)
    lon = -100.0 + rng.uniform(-1.0, 1.0, 50)
    near, corners, weights, admitted = locator.locate(lat, lon)
    assert admitted.all()
    assert np.allclose(weights.sum(axis=1), 1.0, atol=1e-6) and (weights >= 0).all()
    # The containing cell is the nearest centre (WRF's nearest grid point for kpbl).
    xyz = obs._unit(np.radians(lat), np.radians(lon))
    assert np.array_equal(near, np.argmax(xyz @ locator.xyz.T, axis=1))
    # A field linear in (x, y, z) is reproduced at the report's gnomonic projection onto the triangle's
    # plane, which is the report itself to O(edge^2) (about 1e-5 here).
    field = locator.xyz @ np.array([0.3, -1.1, 2.0])
    target = xyz @ np.array([0.3, -1.1, 2.0])
    interpolated = (weights * field[corners]).sum(axis=1)
    assert np.allclose(interpolated, target, atol=1e-4)
    # At a cell centre the weight is one on that cell: WRF's bilinear weights at a grid point.
    c_lat, c_lon = np.degrees(mesh.arrays["latCell"][77]), np.degrees(mesh.arrays["lonCell"][77])
    near, corners, weights, _ = locator.locate(np.array([c_lat]), np.array([c_lon]))
    assert near[0] == 77
    assert weights[0][list(corners[0]).index(77)] == pytest.approx(1.0, abs=1e-6)


def test_specified_zone_reports_are_not_admitted():
    mesh = _mesh(bdy=True)
    locator = obs.MeshLocator(mesh)
    _, _, _, admitted = locator.locate(np.array([40.0, 41.45]), np.array([-100.0, -100.0]))
    assert admitted.tolist() == [True, False]


def test_reach_lists_are_great_circle_distances_within_the_radius():
    mesh = _mesh()
    locator = obs.MeshLocator(mesh)
    lat, lon = np.array([40.1, 39.6]), np.array([-100.2, -99.5])
    radius = 60e3
    start, report, rsq = locator.reach(lat, lon, radius)
    assert start[0] == 0 and start[-1] == report.size and np.all(np.diff(start) >= 0)
    cells = np.repeat(np.arange(mesh.n_cells), np.diff(start))
    d = obs.great_circle_m(locator.radius, np.radians(lat[report]), np.radians(lon[report]),
                           mesh.arrays["latCell"][cells], mesh.arrays["lonCell"][cells])
    assert np.allclose(np.sqrt(rsq.astype(np.float64)) * obs.DISTANCE_UNIT_M, d, rtol=1e-6)
    assert d.max() <= radius * (1 + 1e-5)
    # Every cell inside the radius is listed, ascending report order within a cell (WRF's order).
    all_d = obs.great_circle_m(locator.radius, np.radians(lat)[:, None], np.radians(lon)[:, None],
                               mesh.arrays["latCell"][None, :], mesh.arrays["lonCell"][None, :])
    listed = set(zip(report.tolist(), cells.tolist()))
    inside = set(zip(*np.nonzero(all_d < radius * (1 - 1e-6))))
    assert inside <= listed and len(inside) > 20
    for c in range(mesh.n_cells):
        assert np.all(np.diff(report[start[c]:start[c + 1]]) > 0)


def test_planar_limit_of_the_spherical_distance():
    """On a small patch at the equator the great-circle distance is the grid distance WRF uses."""
    radius = 6371229.0
    dx = 3000.0
    dlon = dx / radius
    for i, j in ((0, 0), (3, 4), (-7, 2), (12, -5)):
        d = obs.great_circle_m(radius, 0.0, 0.0, j * dlon, i * dlon)
        assert d / dx == pytest.approx(math.hypot(i, j), rel=2e-5)


# ----------------------------------------------------------------------------
# the WRF route's Rust reader in geographic mode
# ----------------------------------------------------------------------------

def _reader():
    from woof import bridges

    binary = bridges.find_artifact("GPUWM_RW_FDDAOBS", bridges.executable_name("rw_fddaobs"),
                                   crate_relative=bridges.RUSTWX_CRATE_RELATIVE)
    if binary is None:
        pytest.skip("rw_fddaobs is not built")
    return binary


def test_reader_geographic_mode_carries_longitude_latitude(tmp_path):
    _reader()
    path = synthetic.write(tmp_path / "OBS_DOMAIN101", [
        synthetic.Surface("20240101000000", 40.25, -99.75, 300.0, temperature=290.0, u=3.0, v=-1.0, rh=50.0,
                          psfc=97000.0),
        synthetic.Sounding("20240101003000", 39.5, 260.5, 300.0,
                           [(85000., 1500., 285., 10., 1., 40.), (50000., 5500., 260., 20., 2., 30.)]),
    ])
    cfg = obs.load_config(_toml(tmp_path), input_file=path)
    try:
        rows = obs.read_observations(cfg, original_start=datetime(2024, 1, 1), dt=30.0)
    except obs.HexObsNudgingRefusal as error:
        if "predates the geographic mode" in str(error):
            pytest.skip(str(error))
        raise
    assert rows["rko"].tolist() == [1.0, -99.0, -99.0]
    assert rows["latitude"].tolist() == [40.25, 39.5, 39.5]
    assert rows["longitude"].tolist() == [-99.75, -99.5, -99.5]
    assert rows["time"].tolist() == [0.0, 0.5, 0.5]
    assert rows["nlev"].tolist() == [1.0, 2.0, 2.0] and rows["lev"].tolist() == [1.0, 1.0, 2.0]
    # Earth-relative winds stay as reported; pressures in kPa (WRF's carrier units).
    assert rows["varobs"][0, :2].tolist() == [3.0, -1.0]
    assert rows["varobs"][0, 4] == pytest.approx(97.0)
    assert rows["varobs"][1, 4] == pytest.approx(85.0)


# ----------------------------------------------------------------------------
# door refusals
# ----------------------------------------------------------------------------

def test_adaptive_step_refuses_obs_nudging_by_name():
    from woof.hex import adaptive_dt

    names = [row[1] for row in adaptive_dt.INCOMPATIBLE]
    assert "--obs-nudging" in names


def test_door_flags_and_partitioned_refusal():
    import argparse

    from woof.hex import forecast_door

    parser = argparse.ArgumentParser()
    forecast_door.add_forecast_arguments(parser)
    args = parser.parse_known_args(["--obs-nudging", "a.toml", "--obs-nudging-input", "OBS"])[0]
    assert args.obs_nudging == Path("a.toml") and args.obs_nudging_input == Path("OBS")
    request = SimpleNamespace(nudging=None, obs_nudging=Path("a.toml"), tc_climate=None, w_damping=None,
                              inflow_perturbation=None)
    assert forecast_door._partitioned_samehost_refusal(request).startswith("HEX_OBS_NUDGING_PARTITIONED")


def test_checkpoint_identity_binds_the_numerical_controls(tmp_path):
    """A restart under another coefficient is refused; paths and print switches do not matter."""
    cfg = obs.load_config(_toml(tmp_path))
    base = obs.controls_identity(cfg)
    assert "obs_coef_temp" in base and "obs_inputfile" not in base
    moved = SimpleNamespace(**{**vars(cfg), "obs_inputfile": "/elsewhere/OBS_DOMAIN101", "obs_prt_freq": 7})
    assert obs.controls_identity(moved) == base
    other = SimpleNamespace(**{**vars(cfg), "obs_coef_temp": cfg.obs_coef_temp * 2})
    assert obs.controls_identity(other) != base
    forcing = object.__new__(obs.HexObsNudging)
    forcing.identity = "written-under-other-controls"
    with pytest.raises(obs.HexObsNudgingRefusal, match="HEX_OBS_NUDGING_RESTART"):
        forcing.restore({"schema": obs.SCHEMA, "identity": "another"})


def test_admission_prices_observation_nudging_storage(tmp_path):
    """The door's workspace sum carries the cell-level arrays (savwt alone is NVAR words per cell level)."""
    from woof.hex import forecast_door

    path = _toml(tmp_path)
    cells, levels = 655362, 55
    expected = obs.device_bytes(cells, levels, max_obs=500)
    assert expected > 4 * cells * levels * obs.NVAR + 4 * 500 * obs.REPORT_WORDS
    request = SimpleNamespace(obs_nudging=path, obs_nudging_input=tmp_path / "OBS", tc_climate=None, cells=cells)
    assert forecast_door.obs_nudging_bytes(request, levels=levels) == expected
    assert forecast_door.diagnostic_workspace_bytes(request, levels=levels) == expected
    assert forecast_door.obs_nudging_bytes(SimpleNamespace(obs_nudging=None), levels=levels) == 0


# ----------------------------------------------------------------------------
# the MPAS v8.4.2 suite route (R2)
# ----------------------------------------------------------------------------

def test_suite_route_door_admits_one_card_runs_and_refuses_the_rest(tmp_path, monkeypatch):
    from argparse import Namespace

    from woof.hex.forecast_door import suite_route_obs_nudging_refusal as refusal

    monkeypatch.setattr(obs, "_reader", lambda: tmp_path / "rw_fddaobs")
    config = _toml(tmp_path)
    reports = tmp_path / "OBS_DOMAIN101"
    assert refusal(Namespace(), environ={}) is None
    # WRF's default observation file beside the configuration, checked before any preparation
    assert "HEX_OBS_NUDGING_INPUT" in refusal(Namespace(obs_nudging=str(config)), environ={})
    reports.write_text("")
    assert "give the configuration" in refusal(Namespace(obs_nudging_input=str(reports)), environ={})
    assert "does not exist" in refusal(Namespace(obs_nudging=str(tmp_path / "none.toml")), environ={})
    bad = tmp_path / "bad.toml"
    bad.write_text(TOML + "obs_rinxyy = 3.0\n")
    assert "HEX_OBS_NUDGING_KEYS" in refusal(Namespace(obs_nudging=str(bad)), environ={})
    for extra, word in (({"samehost_devices": "0,1"}, "--samehost-devices"), ({"hosts": "a,b"}, "--hosts"),
                        ({"local_timestep": True}, "local time step")):
        message = refusal(Namespace(obs_nudging=str(config), **extra), environ={})
        assert message.startswith("HEX_OBS_NUDGING_ROUTE") and word in message
    # checkpoints carry the report book, so writing and resuming them is admitted
    for extra in ({"checkpoint_hours": 1.0}, {"restart_from": str(tmp_path / "c.pkl")}):
        assert refusal(Namespace(obs_nudging=str(config), obs_nudging_input=str(reports), **extra), environ={}) is None
    arguments = Namespace(obs_nudging=str(config), obs_nudging_input=str(reports))
    assert refusal(arguments, environ={}) is None
    assert arguments.obs_nudging == config.resolve() and arguments.obs_nudging_input == reports.resolve()
    monkeypatch.setattr(obs, "_reader", lambda: None)
    assert "HEX_OBS_NUDGING_READER" in refusal(Namespace(obs_nudging=str(config)), environ={})


def test_suite_surface_reads_wrf_inputs_from_diag_physics():
    cp = pytest.importorskip("cupy")
    try:
        cp.zeros(1)
    except Exception as error:  # no device on this host
        pytest.skip(f"cupy has no device: {error}")

    nc = 5
    words = {"hpbl": np.array([300., 800., 50., 1200.], np.float32), "kpbl": np.array([3, 6, 1, 9], np.int32),
             "regime": np.array([1., 4., 2., 3.], np.float32), "u10": np.full(4, 2., np.float32),
             "v10": np.full(4, -1., np.float32), "th2m": np.full(4, 291., np.float32)}
    session = SimpleNamespace(field=lambda pool, name: words[name] if pool == "diag_physics" else None)
    active = {"pbl": True, "surface_layer": True}
    config = SimpleNamespace(active=lambda slot: active[slot])
    dz1 = cp.full(nc, 60., dtype=cp.float32)
    out = obs.suite_surface(session, config, nc, dz1=dz1, stepbl=3)()
    assert out["stepbl"] == 3 and out["sfclay"] == 1
    assert cp.asnumpy(out["kpbl"]).tolist() == [3, 6, 1, 9, 0]
    # the padding column past the suite's cells reads the no-surface-layer regime (1 at zero PBL height), not 0
    assert cp.asnumpy(out["regime"]).tolist() == [1., 4., 2., 3., 1.]
    assert cp.asnumpy(out["th2"]).tolist()[:4] == [291.] * 4
    for slot in ("surface_layer", "pbl"):
        active[slot] = False
        with pytest.raises(obs.HexObsNudgingRefusal, match="HEX_OBS_NUDGING_PBL"):
            obs.suite_surface(session, config, nc, dz1=dz1)
        active[slot] = True


def test_suite_stepbl_follows_the_pbl_cadence_the_suite_runs():
    def config(interval, corrected):
        return SimpleNamespace(execution_options={"config_pbl_interval": interval},
                               correct=lambda finding: corrected and finding == "RP6")
    assert obs.suite_stepbl(config("none", True), 30.0) == 1
    # native and exact modes call the PBL every step whatever the interval (RP6)
    assert obs.suite_stepbl(config("00:03:00", False), 30.0) == 1
    assert obs.suite_stepbl(config("00:03:00", True), 30.0) == 6
    with pytest.raises(obs.HexObsNudgingRefusal, match="whole number"):
        obs.suite_stepbl(config("00:00:45", True), 30.0)


def test_suite_route_attach_refuses_partitioned_and_resumed_runs(tmp_path):
    from argparse import Namespace

    arguments = Namespace(obs_nudging=str(_toml(tmp_path)), obs_nudging_input=None)
    common = dict(session=None, config=None, mesh=None, prep_geometry=None, geometry_mesh=None, zgrid=None,
                  names=("qv",), dt=30.0, cache=None, start_time="2024-01-01_00:00:00")
    with pytest.raises(obs.HexObsNudgingRefusal, match="HEX_OBS_NUDGING_PARTITIONED"):
        obs.attach_v842(arguments, partitioned=True, resumed=False, **common)
    with pytest.raises(obs.HexObsNudgingRefusal, match="HEX_OBS_NUDGING_RESTART"):
        obs.attach_v842(arguments, partitioned=False, resumed=True, **common)
    no_pbl = SimpleNamespace(execution_options={"config_pbl_interval": "none"}, correct=lambda finding: False,
                             active=lambda slot: slot != "surface_layer")
    with pytest.raises(obs.HexObsNudgingRefusal, match="HEX_OBS_NUDGING_PBL"):
        obs.attach_v842(arguments, partitioned=False, resumed=False, **{**common, "config": no_pbl})


def test_the_suite_regime_over_thick_sea_ice_and_padding_is_wrfs_fallback():
    """MPAS's surface layers leave a cold start's regime at 0 over sea ice of half a cell or more; WRF stops on 0."""
    pblh = np.array([500.0, 500.0, 20.0, 500.0, 0.0], np.float32)
    regime = np.array([2.0, 0.0, 0.0, 4.0], np.float32)          # four suite cells, one padding column
    got = obs.suite_regime(np, regime, pblh, np.full(5, 50.0, np.float32))
    assert got.dtype == np.float32 and got.tolist() == [2.0, 4.0, 1.0, 4.0, 1.0]


def test_suite_route_resume_continues_the_checkpoints_report_book(tmp_path, monkeypatch):
    """The reports are read from the original start, the clock starts at the checkpoint and the carrier is restored."""
    from argparse import Namespace
    from datetime import datetime

    seen = {}

    class Forcing:
        nc, dz1 = 5, None

        def __init__(self, cfg, **kwargs):
            seen["restart_seconds"] = kwargs["restart_seconds"]

        def restore(self, carried):
            seen["carried"] = carried

    def read(cfg, *, original_start, dt):
        seen["start"] = original_start
        return {}

    monkeypatch.setattr(obs, "HexObsNudging", Forcing)
    monkeypatch.setattr(obs, "read_observations", read)
    monkeypatch.setattr(obs, "suite_surface", lambda *a, **k: None)
    config = SimpleNamespace(execution_options={"config_pbl_interval": "none"}, correct=lambda finding: False,
                             active=lambda slot: True)
    arguments = Namespace(obs_nudging=str(_toml(tmp_path)), obs_nudging_input=None)
    common = dict(session=None, config=config, mesh=None, prep_geometry=None, geometry_mesh=None, zgrid=None,
                  names=("qv",), dt=30.0, cache=None, start_time="2024-01-01_00:00:00", partitioned=False,
                  physics_geometry=object())
    book = {"schema": obs.SCHEMA}
    obs.attach_v842(arguments, resumed=True, carried=book, restart_seconds=3600.0, **common)
    assert seen == {"restart_seconds": 3600.0, "carried": book, "start": datetime(2024, 1, 1)}
    with pytest.raises(obs.HexObsNudgingRefusal, match="HEX_OBS_NUDGING_RESTART"):
        obs.attach_v842(arguments, resumed=True, **common)      # a native restart, or a checkpoint without the option
    seen.clear()
    obs.attach_v842(arguments, resumed=False, **common)
    assert seen == {"restart_seconds": 0.0, "start": datetime(2024, 1, 1)}


class _Array:
    """A device array's host face: what snapshot and restore use."""

    def __init__(self, value):
        self.value = np.asarray(value, np.float32)
        self.shape, self.dtype = self.value.shape, self.value.dtype

    def set(self, value):
        self.value = np.array(value)


def _book(fill, *, dt=30.0, identity="a"):
    book = object.__new__(obs.HexObsNudging)
    book.cp = SimpleNamespace(asnumpy=lambda a: a.value)
    book.dt, book.identity = dt, identity
    for index, name in enumerate(obs.HexObsNudging._CARRIER):
        setattr(book, name, _Array(np.full(3, fill + index)))
    return book


def test_the_report_book_survives_a_checkpoint_and_refuses_another_step_or_mesh():
    carried = dict(_book(1.0).snapshot(), dt=30.0)
    resumed = _book(0.0)
    resumed.restore(carried)
    for index, name in enumerate(obs.HexObsNudging._CARRIER):
        assert getattr(resumed, name).value.tolist() == [1.0 + index] * 3
    for other in (_book(0.0, dt=60.0), _book(0.0, identity="b")):
        with pytest.raises(obs.HexObsNudgingRefusal, match="HEX_OBS_NUDGING_RESTART"):
            other.restore(carried)
    _book(0.0, dt=60.0).restore(_book(1.0).snapshot())      # the column route's carrier names no step


def test_ranks_learn_that_a_checkpoint_was_nudged():
    """So a resume on ranks that drops --obs-nudging is refused by runtime_v842, not run unforced."""
    from woof.hex.mpasphys.moving_mpi_v842 import rank_carrier

    carrier = {"physics": {"fields": ()}, "obs_nudging": _book(1.0).snapshot()}
    assert rank_carrier(carrier)["obs_nudging"] is True
    assert "obs_nudging" not in rank_carrier({"physics": {"fields": ()}})


def test_a_resume_that_drops_the_option_is_refused():
    from woof.hex.mpasphys.runtime_v842 import carried_obs_nudging

    on, off = SimpleNamespace(obs_nudging="fdda.toml"), SimpleNamespace(obs_nudging=None)
    nudged, plain = SimpleNamespace(carrier={"obs_nudging": {"dt": 30.0}}), SimpleNamespace(carrier={})
    assert carried_obs_nudging(on, nudged, resumed=True) == {"dt": 30.0}
    assert carried_obs_nudging(on, plain, resumed=True) is None
    assert carried_obs_nudging(off, plain, resumed=True) is None
    assert carried_obs_nudging(off, None, resumed=False) is None
    for carrier in ({"obs_nudging": {"dt": 30.0}}, {"obs_nudging": True}):      # one card; a rank's marker
        with pytest.raises(obs.HexObsNudgingRefusal, match="HEX_OBS_NUDGING_RESTART"):
            carried_obs_nudging(off, SimpleNamespace(carrier=carrier), resumed=True)


def test_the_suite_runtime_hands_the_book_to_the_checkpoint_and_the_original_clock_to_the_forcing():
    import inspect

    from woof.hex.mpasphys import moving_v842, runtime_v842

    run = inspect.getsource(runtime_v842)
    assert "obs_start, obs_seconds = nudging_clock(layout, moving, resumed=resumed, steps=0, dt=dt)" in run
    assert "start_time=obs_start," in run and "restart_seconds=obs_seconds)" in run
    assert "obs_nudging_carried = carried_obs_nudging(arguments, moving, resumed=resumed)" in run
    attach = run.split("coupling.obs_nudging = attach_obs_nudging(")[1].split("receipt['obs_nudging']")[0]
    assert "resumed=bool(resumed) or bool(layout.configs.get('config_do_restart', False))" in attach
    assert "carried=obs_nudging_carried" in run and "dycore.obs_nudging = coupling.obs_nudging" in run
    carrier = inspect.getsource(moving_v842.MovingRoute.carrier_payload)
    assert "payload['obs_nudging'] = dict(dycore.obs_nudging.snapshot(), dt=dycore.obs_nudging.dt)" in carrier
