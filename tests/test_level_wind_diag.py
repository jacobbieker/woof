"""Per-level interval-mean wind (``[output] level_wind_mean``), CPU tier.

The NumPy reference (destaggering, speed, the time-weighted running mean),
the window (reset, cold frames, restart), the ``[output]`` parsing and
refusals, the presets and vocabulary, the writer's ``bottom_top`` layout,
disk pricing, the writer set's hooks and the Icechunk export round trip.

The GPU tier (the inline kernel against this reference, real dycore
steps) is tests/test_level_wind_diag_gpu.py.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from woof.core import interval_diagnostics
from woof.core import level_wind_diag as lw
from woof.io.history_selection import (HISTORY_PRESETS, HISTORY_VOCABULARY,
                                       HistorySelection, LevelWindConfigError)
from woof.io.wrf_output_schema import LEVEL_WIND_MEAN_OUTPUT_FIELDS

REPO = Path(__file__).resolve().parents[1]
VOLUMES = LEVEL_WIND_MEAN_OUTPUT_FIELDS[1:]

#: The inline kernel's bytes.  Changing them is a decision: re-run the GPU
#: tier and re-pin.
KERNEL_SOURCE_SHA256 = (
    "c992bdeed1e3ccb6454f0cc7055df417989f05eab1563ac460eb88827a3fd05d")


def _state(nz=5, ny=4, nx=6, *, seed=0):
    rng = np.random.default_rng(seed)
    return SimpleNamespace(
        u=rng.normal(5.0, 3.0, (nz, ny, nx + 1)).astype(np.float32),
        v=rng.normal(-2.0, 3.0, (nz, ny + 1, nx)).astype(np.float32),
        w=rng.normal(0.0, 0.5, (nz + 1, ny, nx)).astype(np.float32),
        ht=np.zeros((ny, nx), np.float32))


def _diag(state):
    nz, ny, nx = state.w.shape[0] - 1, state.w.shape[1], state.w.shape[2]
    return lw.LevelWindMeanDiagnostic(nz=nz, ny=ny, nx=nx)


def _refill(state, rng):
    state.u[...] = rng.normal(5.0, 3.0, state.u.shape)
    state.v[...] = rng.normal(-2.0, 3.0, state.v.shape)
    state.w[...] = rng.normal(0.0, 0.5, state.w.shape)


# ---------------------------------------------------------------------------
# the reference arithmetic
# ---------------------------------------------------------------------------

def test_destaggering_and_speed_at_the_mass_point():
    state = _state()
    u, v, w, s = lw.level_wind_np(state.u, state.v, state.w)
    np.testing.assert_array_equal(u, np.float32(0.5) * (state.u[:, :, :-1]
                                                        + state.u[:, :, 1:]))
    np.testing.assert_array_equal(v, np.float32(0.5) * (state.v[:, :-1]
                                                        + state.v[:, 1:]))
    np.testing.assert_array_equal(w, np.float32(0.5) * (state.w[:-1]
                                                        + state.w[1:]))
    np.testing.assert_array_equal(s, np.sqrt(u * u + v * v))
    assert all(a.dtype == np.float32 and a.shape == (5, 4, 6)
               for a in (u, v, w, s))


def test_the_window_is_a_time_weighted_mean_and_restarts_after_each_frame():
    """Adaptive dt, 2000 steps: the float32 running mean against a float64
    sum(x dt)/sum(dt); a frame reads it without moving it; the window
    restarts at close_interval."""
    rng = np.random.default_rng(3)
    state = _state(seed=3)
    diag = _diag(state)
    sums = [np.zeros((5, 4, 6)) for _ in range(4)]
    total = 0.0
    for n in range(2000):
        _refill(state, rng)
        dt = (2.0, 1.5, 2.5, 3.0)[n % 4]
        diag.on_step(state, dt)
        for acc, value in zip(sums, lw.level_wind_np(state.u, state.v,
                                                     state.w)):
            acc += value.astype(np.float64) * dt
        total += dt
    fields = diag.history_fields(state)
    again = diag.history_fields(state)       # a second reader moves nothing
    assert float(fields["LEVMEAN_WINDOW_S"]) == total == 4500.0
    for name, acc in zip(VOLUMES, sums):
        want = acc / total
        np.testing.assert_allclose(fields[name], want, rtol=0, atol=2e-5 * max(
            1.0, float(np.abs(want).max())), err_msg=name)
        np.testing.assert_array_equal(again[name], fields[name])
    # Mean of the speed, never the speed of the mean.
    vector = np.hypot(fields["U_LEVMEAN"], fields["V_LEVMEAN"])
    assert (fields["WSPD_LEVMEAN"] >= vector).all()
    assert (fields["WSPD_LEVMEAN"] > vector + 0.3).all()
    interval_diagnostics.attach(state, diag)
    interval_diagnostics.close_interval(state, valid_time=None,
                                        output_dir=None, grid_id=1)
    assert diag.window_steps == 0 and diag.window_s == 0.0
    _refill(state, rng)
    diag.on_step(state, 7.0)
    one = diag.history_fields(state)
    assert float(one["LEVMEAN_WINDOW_S"]) == 7.0
    # A one-step window IS that step's instantaneous field, bit for bit.
    for name, value in zip(VOLUMES, lw.level_wind_np(state.u, state.v,
                                                     state.w)):
        np.testing.assert_array_equal(one[name], value, err_msg=name)


def test_the_fold_matches_the_mirror_word_for_word():
    """The diagnostic's NumPy road IS the mirror (what the GPU tier grades
    the kernel against): START, then FOLD with a = dt / T."""
    rng = np.random.default_rng(9)
    state = _state(seed=9)
    diag = _diag(state)
    means = [np.zeros((5, 4, 6), np.float32) for _ in range(4)]
    window = 0.0
    for n, dt in enumerate((10.0, 7.5, 12.5, 10.0, 3.0)):
        _refill(state, rng)
        diag.on_step(state, dt)
        window += dt
        values = lw.level_wind_np(state.u, state.v, state.w)
        if n == 0:
            lw.fold_mean_np(values, means, 1.0, lw.MODE_START)
        else:
            lw.fold_mean_np(values, means, lw.fold_weight(dt, window),
                            lw.MODE_FOLD)
    fields = diag.history_fields(state)
    for name, mean in zip(VOLUMES, means):
        np.testing.assert_array_equal(fields[name], mean, err_msg=name)


def test_a_frame_with_no_step_reports_the_instant():
    state = _state()
    diag = _diag(state)
    fields = diag.history_fields(state)
    assert float(fields["LEVMEAN_WINDOW_S"]) == 0.0
    for name, value in zip(VOLUMES, lw.level_wind_np(state.u, state.v,
                                                     state.w)):
        np.testing.assert_array_equal(fields[name], value)
    # The first step after it starts a fresh window (no blend with the
    # instant).
    state.u[...] += 3.0
    diag.on_step(state, 5.0)
    np.testing.assert_array_equal(
        diag.history_fields(state)["U_LEVMEAN"],
        lw.level_wind_np(state.u, state.v, state.w)[0])


def test_the_window_reads_state_and_writes_nothing_of_it():
    state = _state()
    before = {k: v.copy() for k, v in vars(state).items()}
    diag = _diag(state)
    for _ in range(3):
        diag.on_step(state, 4.0)
    diag.history_fields(state)
    for name, value in before.items():
        np.testing.assert_array_equal(getattr(state, name), value)


def test_restart_semantics_follow_the_hub_window():
    """A resumed run attaches a fresh window: the first frame covers
    (T_restart, T_frame] and says so; with restart on a frame boundary
    every window equals the uninterrupted run's."""
    rng = np.random.default_rng(5)
    states = []
    for _ in range(12):
        _refill(s := _state(), rng)
        states.append(s)
    straight = _diag(states[0])
    for s in states[:6]:
        straight.on_step(s, 10.0)
    straight.close_interval(None, valid_time=None, output_dir=None, grid_id=1)
    for s in states[6:]:
        straight.on_step(s, 10.0)
    resumed = _diag(states[0])        # a resume at the frame instant
    for s in states[6:]:
        resumed.on_step(s, 10.0)
    a, b = straight.history_fields(states[-1]), resumed.history_fields(
        states[-1])
    for name in LEVEL_WIND_MEAN_OUTPUT_FIELDS:
        np.testing.assert_array_equal(a[name], b[name], err_msg=name)
    # Nothing of it is restart payload.
    from woof.io import restart
    assert interval_diagnostics.STATE_ATTRIBUTE in Path(
        restart.__file__).read_text()


# ---------------------------------------------------------------------------
# registry, attachment, hooks, kernel pin
# ---------------------------------------------------------------------------

def test_attach_is_off_unless_asked_and_refuses_a_streamed_domain():
    state = _state()
    assert lw.attach_level_wind_mean(state, HistorySelection(), nx=6, ny=4,
                                     grid_id=1) is None
    assert interval_diagnostics.attached(state) == ()
    on = HistorySelection.from_mapping({"level_wind_mean": True})
    with pytest.raises(lw.LevelWindUnsupportedRoad, match="streamed"):
        lw.attach_level_wind_mean(state, on, nx=6, ny=4, grid_id=1,
                                  streamed=True)
    diag = lw.attach_level_wind_mean(state, on, nx=6, ny=4, grid_id=1)
    assert interval_diagnostics.attached(state) == (diag,)
    assert lw.attach_level_wind_mean(state, on, nx=6, ny=4,
                                     grid_id=1) is diag
    interval_diagnostics.step(state, SimpleNamespace(dt=12.0))
    fields = interval_diagnostics.history_fields(state)
    assert tuple(fields) == LEVEL_WIND_MEAN_OUTPUT_FIELDS
    assert float(fields["LEVMEAN_WINDOW_S"]) == 12.0
    with pytest.raises(lw.LevelWindUnsupportedRoad, match="captures"):
        interval_diagnostics.refuse_unsupported_publisher(
            state, "this run captures ensemble members")


def test_every_hook_is_wired_where_the_window_needs_it():
    wrfout = (REPO / "woof/io/wrfout.py").read_text()
    assert "_attach_level_wind_mean(node, case" in wrfout
    assert "self._ensure_level_wind_mean(node)" in wrfout
    assert "LevelWindUnsupportedRoad" in wrfout
    for path in ("woof/runtime.py", "woof/offline_child_run.py"):
        assert "attach_level_wind_mean(" in (REPO / path).read_text(), path
    assert "level_wind_history_shapes" in (
        REPO / "woof/io/history_layout.py").read_text()
    assert "level_wind_mean" in (
        REPO / "woof/ensemble/prepared_batch.py").read_text()


def test_the_inline_kernel_source_is_pinned():
    assert hashlib.sha256(lw.KERNEL_SOURCE.encode()).hexdigest() == \
        KERNEL_SOURCE_SHA256 == lw.KERNEL_SOURCE_SHA256
    assert lw.KERNEL_OPTIONS == ("--fmad=false",)


# ---------------------------------------------------------------------------
# [output] parsing, presets, vocabulary
# ---------------------------------------------------------------------------

def test_off_by_default_and_full_stays_full():
    for selection in (HistorySelection(), HistorySelection.from_mapping(None),
                      HistorySelection.from_mapping({"preset": "full"}),
                      HistorySelection.from_mapping({"level_wind_mean": False})):
        assert selection.level_wind_mean is False
        assert "level_wind_mean" not in selection.spelling()


def test_true_turns_it_on_and_every_keeping_preset_keeps_the_fields():
    selection = HistorySelection.from_mapping({"level_wind_mean": True})
    assert selection.level_wind_mean and all(selection.keeps(n) for n in LEVEL_WIND_MEAN_OUTPUT_FIELDS)
    assert HistorySelection.from_mapping({"preset": "full", "level_wind_mean": True}).writes_everything
    assert "level_wind_mean" in selection.spelling()
    assert set(LEVEL_WIND_MEAN_OUTPUT_FIELDS) <= HISTORY_VOCABULARY
    for preset in ("energy", "severe"):
        assert set(LEVEL_WIND_MEAN_OUTPUT_FIELDS) <= HISTORY_PRESETS[preset]
        on = HistorySelection.from_mapping({"preset": preset,
                                            "level_wind_mean": True})
        assert all(on.keeps(n) for n in LEVEL_WIND_MEAN_OUTPUT_FIELDS)
    for preset in ("minimal", "windfarm", "balloon"):
        assert not set(LEVEL_WIND_MEAN_OUTPUT_FIELDS) & HISTORY_PRESETS[preset]
    explicit = HistorySelection.from_mapping(
        {"history_vars": ["WSPD_LEVMEAN", "LEVMEAN_WINDOW_S"],
         "level_wind_mean": True})
    assert explicit.keeps("WSPD_LEVMEAN") and not explicit.keeps("U_LEVMEAN")
    trimmed = HistorySelection.from_mapping(
        {"preset": "energy", "level_wind_mean": True,
         "history_drop": ["W_LEVMEAN"]})
    assert trimmed.keeps("U_LEVMEAN") and not trimmed.keeps("W_LEVMEAN")


def test_the_names_do_not_clash_with_existing_history_names():
    # W_MEAN (nwp_diagnostics), the AVGFLX family and CLWRF's means are
    # other fields; ours must be new rows.
    from woof.io.wrf_output_schema import REGISTRY_VAR_META
    for name in LEVEL_WIND_MEAN_OUTPUT_FIELDS:
        assert name.endswith("_LEVMEAN") or name == "LEVMEAN_WINDOW_S"
        assert REGISTRY_VAR_META[name][1] in ("m s-1", "s")
    assert "W_MEAN" not in LEVEL_WIND_MEAN_OUTPUT_FIELDS


@pytest.mark.parametrize("table, match", [
    ({"level_wind_mean": "yes"}, "true or false"),
    ({"level_wind_mean": 1}, "true or false"),
    ({"level_wind_mean": True, "preset": "minimal"}, "keeps none"),
    ({"level_wind_mean": True, "preset": "balloon"}, "keeps none"),
    ({"level_wind_mean": True, "preset": "windfarm", "hub_wind": True},
     "keeps none"),
    ({"level_wind_mean": True, "history_vars": ["T2"]}, "keeps none"),
    ({"level_wind_mean": True, "history_drop": list(VOLUMES)}, "keeps none"),
    ({"level_wind_mean": True, "full_history_interval_s": 3600},
     "between-hours"),
])
def test_contradictions_are_refused_by_name(table, match):
    with pytest.raises(LevelWindConfigError, match=match):
        HistorySelection.from_mapping(table, source="probe.toml")


def test_a_subhourly_tape_that_keeps_them_between_is_accepted():
    selection = HistorySelection.from_mapping({
        "level_wind_mean": True, "full_history_interval_s": 3600,
        "between_history_add": list(LEVEL_WIND_MEAN_OUTPUT_FIELDS)})
    assert selection.for_lead(900).keeps("WSPD_LEVMEAN")


def test_the_experiment_door_and_the_domain_door_accept_the_key(tmp_path):
    from woof.config import load_history_selection
    from woof.io.history_selection import DOMAIN_OUTPUT_KEYS, OUTPUT_KEYS

    assert "level_wind_mean" in OUTPUT_KEYS and \
        "level_wind_mean" in DOMAIN_OUTPUT_KEYS
    path = tmp_path / "case.toml"
    path.write_text('[output]\npreset = "energy"\nlevel_wind_mean = true\n')
    assert load_history_selection(path).level_wind_mean is True
    domain = HistorySelection.from_mapping({"level_wind_mean": True},
                                           tree_wide=False)
    assert domain.level_wind_mean is True


def test_an_output_block_that_does_not_ask_keeps_its_public_bytes():
    from woof.experiment import _public_config_value

    assert "level_wind_mean" not in _public_config_value(HistorySelection())
    on = _public_config_value(HistorySelection.from_mapping(
        {"level_wind_mean": True}))
    assert on["level_wind_mean"] is True


def test_the_native_batch_reports_it_as_not_eligible():
    source = (REPO / "woof/ensemble/prepared_batch.py").read_text()
    assert "[output] level_wind_mean folds in the original dycore " \
        "epilogue" in source


# ---------------------------------------------------------------------------
# the writer, disk pricing, the writer set
# ---------------------------------------------------------------------------

def _frame_through_writer(tmp_path, nz=4, ny=5, nx=6, steps=3):
    import netCDF4
    from woof.io.wrfout import WrfoutWriter

    rng = np.random.default_rng(1)
    state = _state(nz=nz, ny=ny, nx=nx, seed=1)
    diag = _diag(state)
    for _ in range(steps):
        _refill(state, rng)
        diag.on_step(state, 10.0)
    frame = {"T": np.zeros((nz, ny, nx), np.float32),
             **diag.history_fields(state)}
    path = tmp_path / "wrfout_d01_2025-01-01_00:00:30"
    with WrfoutWriter(path, nx=nx, ny=ny, nz=nz, dx=100.0, dy=100.0,
                      field_schema=frame, engine="python") as writer:
        writer.write_frame("2025-01-01_00:00:30", frame)
    return path, frame, netCDF4


def test_the_writer_puts_the_means_on_bottom_top(tmp_path):
    path, frame, netCDF4 = _frame_through_writer(tmp_path)
    with netCDF4.Dataset(path) as ds:
        for name in VOLUMES:
            var = ds.variables[name]
            assert var.dimensions == ("Time", "bottom_top", "south_north",
                                      "west_east"), name
            assert var.dtype == np.float32 and var.units == "m s-1"
            assert var.stagger == "" and var.MemoryOrder == "XYZ"
            np.testing.assert_array_equal(var[0], frame[name])
        assert ds.variables["LEVMEAN_WINDOW_S"].dimensions == ("Time",)
        assert float(ds.variables["LEVMEAN_WINDOW_S"][0]) == 30.0


def test_disk_pricing_counts_the_volumes():
    from woof.config import RunConfig
    from woof.io.history_layout import history_frame_bytes

    cfg = RunConfig(nx=20, ny=10, nz=8, dx=1000.0, dy=1000.0, ztop=10000.0,
                    dt=6.0, run_seconds=60.0)
    plain = history_frame_bytes(cfg, HistorySelection())
    on = history_frame_bytes(
        cfg, HistorySelection.from_mapping({"level_wind_mean": True}))
    assert on - plain == 4 * (4 * 8 * 10 * 20 + 1) + 256 * 5


def _writer_set(selection, state):
    from woof.io.wrfout import PerDomainWrfoutWriters

    ny, nx = state.ht.shape
    writers = PerDomainWrfoutWriters.__new__(PerDomainWrfoutWriters)
    writers.history_selection = selection
    writers._auxiliary = SimpleNamespace(drain=lambda *gid: None)
    node = SimpleNamespace(
        state=state, grid=SimpleNamespace(latlon_mass=None),
        cfg=SimpleNamespace(grid_id=2, output=None,
                            run=SimpleNamespace(nx=nx, ny=ny, dx=100.0,
                                                dy=100.0)))
    writers.model = SimpleNamespace(_prepared_by_grid_id={2: SimpleNamespace()},
                                    node=lambda gid: node)
    return writers, node


def test_a_replaced_state_is_reattached_only_when_nothing_was_folded():
    selection = HistorySelection.from_mapping({"level_wind_mean": True})
    writers, node = _writer_set(selection, _state())
    writers._ensure_level_wind_mean(node)
    first = interval_diagnostics.get(node.state, lw.DIAGNOSTIC_NAME)
    assert first is not None
    node.state = _state()
    writers._ensure_level_wind_mean(node)
    second = interval_diagnostics.get(node.state, lw.DIAGNOSTIC_NAME)
    assert second is not None and second is not first
    second.on_step(node.state, 10.0)
    node.state = _state()
    with pytest.raises(lw.LevelWindError, match="replaced"):
        writers._ensure_level_wind_mean(node)
    off, bare = _writer_set(HistorySelection(), _state())
    off._ensure_level_wind_mean(bare)
    assert interval_diagnostics.attached(bare.state) == ()


def test_relocation_is_refused_from_the_selection():
    selection = HistorySelection.from_mapping({"level_wind_mean": True})
    writers, _ = _writer_set(selection, _state())
    with pytest.raises(lw.LevelWindUnsupportedRoad, match="relocated"):
        writers.refresh_domain(2, grid=None, static_fields=None)


# ---------------------------------------------------------------------------
# Icechunk export
# ---------------------------------------------------------------------------

def test_the_icechunk_names_table_names_the_fields():
    from woof.io import icechunk_names

    route = icechunk_names.table()["routes"]["wrf"]
    for name in LEVEL_WIND_MEAN_OUTPUT_FIELDS:
        assert name in route["variables"] or name in route["kept"], name


def test_the_icechunk_export_round_trips_the_volumes(tmp_path):
    """A real wrfout frame carrying the means, through the live exporter's
    writer (woof.energy.icechunk_store, add_variables as the export runs
    it): every value back bit for bit on (time, bottom_top, y, x)."""
    pytest.importorskip("icechunk")
    zarr = pytest.importorskip("zarr")
    from woof.energy import icechunk_store as st

    path, frame, _ = _frame_through_writer(tmp_path)
    url = "file://" + str(tmp_path / "store")
    valid = datetime(2025, 1, 1, 0, 0, 30, tzinfo=timezone.utc)
    st.write_gridded_segment(
        url, [path], group="d01", axis=st.TimeAxis(valid, valid, 900),
        segment_id=path.name, extend_axis=True, add_variables=True,
        on_existing="newer")
    repo = st.open_repository(url, create=False)
    group = zarr.open_group(repo.readonly_session("main").store, path="d01",
                            mode="r")
    for name in VOLUMES:
        array = group[name]
        assert tuple(array.metadata.dimension_names)[1] == "bottom_top"
        np.testing.assert_array_equal(np.asarray(array[0]), frame[name],
                                      err_msg=name)
    assert float(np.asarray(group["LEVMEAN_WINDOW_S"][0])) == 30.0
