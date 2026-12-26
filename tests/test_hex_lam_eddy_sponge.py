"""The limited-area eddy sponge toward the driving boundary wind (opt-in; no upstream oracle, property gates)."""
from datetime import datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pytest

from woof import backend  # noqa: F401  (installs the cupy facade on host and Metal)
from woof.hex import eddy_boundary_form as damping
from woof.hex import lbc
from woof.hex.errors import ConfigurationRefusal

NE, NL, LEVELS = 8, 6, 3
T0, T1 = datetime(2026, 1, 1, 0), datetime(2026, 1, 1, 1)
#: cells 0,1 are boundary zone; edges 0..4 are interior, 5..7 touch the zone.
COE = np.array([[2, 3], [3, 4], [4, 5], [2, 5], [2, 4], [0, 2], [1, 3], [0, 1]])
MASK = np.array([7, 3, 0, 0, 0, 0])


def _wind(seed):
    return np.random.default_rng(seed).normal(3.0, 5.0, (NE, NL)).astype(np.float32)


class _Driving:
    def __init__(self):
        inventory = SimpleNamespace(latest_before=lambda when: when)
        self._pool = SimpleNamespace(interval_start=T0, interval_end=T1, inventory=inventory, scalar_names=())

    def remaining_seconds(self, step_start, delta_t):
        return np.float32(np.float32((T1 - step_start).total_seconds()) - np.float32(delta_t))


def _reference(monkeypatch, files, *, clock=T0):
    cp = pytest.importorskip("cupy")
    monkeypatch.setattr(lbc, "read_lbc_file_shared",
                        lambda when, extra_scalars=(): SimpleNamespace(path=str(when), fields={"lbc_u": files[when]}))
    regional = SimpleNamespace(driving=_Driving(), clock=clock)
    return damping.BoundaryEddyReference(regional, cells_on_edge=COE, bdy_mask_cell=MASK, levels=LEVELS, cp=cp)


def _apply(u, ref, *, rho=1.0, days=1.0, solved=NE):
    cp = pytest.importorskip("cupy")
    tendency = cp.zeros((NL, NE), cp.float32)
    damping.apply_rayleigh_boundary_cuda(tendency, cp.full((NL, NE), np.float32(rho), cp.float32), cp.asarray(u),
                                         ref, levels=LEVELS, days=days, solved=solved)
    return cp.asnumpy(tendency)


def test_reference_is_the_boundary_state_s_time_interpolation(monkeypatch):
    cp = pytest.importorskip("cupy")
    files = {T0: _wind(1), T1: _wind(2)}
    ref = _reference(monkeypatch, files, clock=T0 + timedelta(minutes=30))
    got = cp.asnumpy(ref.at(np.float32(900.0)))
    end, start = files[T1][:, -LEVELS:].T, files[T0][:, -LEVELS:].T
    want = end - np.float32(900.0) * ((end - start) * np.float32(np.float32(1) / np.float32(3600)))
    np.testing.assert_array_equal(got.view(np.uint32), want.view(np.uint32))


def test_no_tendency_at_the_driving_state_and_the_ramped_decay_toward_it(monkeypatch):
    cp = pytest.importorskip("cupy")
    files = {T0: _wind(1), T1: _wind(2)}
    ref = _reference(monkeypatch, files).at(np.float32(600.0))
    u = np.zeros((NL, NE), np.float32)
    u[-LEVELS:] = cp.asnumpy(ref)
    assert not _apply(u, ref).any()
    u[-LEVELS:] += np.float32(2.0)
    tendency = _apply(u, ref, rho=1.2, days=0.5, solved=NE - 1)
    rate = np.arange(1, LEVELS + 1) / (LEVELS * 0.5 * 86400.0)
    np.testing.assert_allclose(tendency[-LEVELS:, :-1], -1.2 * 2.0 * rate[:, None] * np.ones((1, NE - 1)), rtol=1e-5)
    assert not tendency[:-LEVELS].any()          # nothing below the sponge
    assert not tendency[:, -1].any()             # nothing outside the solved edges


def test_a_restart_rebuilds_the_same_words(monkeypatch):
    cp = pytest.importorskip("cupy")
    files = {T0: _wind(1), T1: _wind(2)}
    running = _reference(monkeypatch, files, clock=T0)
    running.at(np.float32(60.0))
    running.regional.clock = T0 + timedelta(minutes=40)
    resumed = _reference(monkeypatch, files, clock=T0 + timedelta(minutes=40))
    a, b = cp.asnumpy(running.at(np.float32(60.0))), cp.asnumpy(resumed.at(np.float32(60.0)))
    np.testing.assert_array_equal(a.view(np.uint32), b.view(np.uint32))


@pytest.mark.parametrize("fill", [0.0, np.nan, 9.96921e36])
def test_boundary_only_files_are_refused_by_name(monkeypatch, fill):
    hollow = _wind(1)
    hollow[:5] = fill                            # the interior edges
    ref = _reference(monkeypatch, {T0: hollow, T1: hollow})
    with pytest.raises(ConfigurationRefusal, match="config_rayleigh_damp_eddy_reference"):
        ref.at(np.float32(0.0))


def test_config_admits_only_the_two_references():
    from woof.hex.config_v841 import V841UpperDampingDryConfig

    base = V841UpperDampingDryConfig()
    assert base.config_rayleigh_damp_eddy_reference == "zonal_mean"
    from dataclasses import replace

    with pytest.raises(Exception, match="config_rayleigh_damp_eddy_reference"):
        replace(base, config_rayleigh_damp_eddy_reference="climatology").validate()


def test_driver_routes_a_limited_area_run_to_the_boundary_wind(monkeypatch):
    cp = pytest.importorskip("cupy")
    from woof.hex import cuda_upper_damping_v841
    from woof.hex.cuda_driver import CudaDryDycoreDriver

    damping.install()
    files = {T0: _wind(1), T1: _wind(2)}
    monkeypatch.setattr(lbc, "read_lbc_file_shared",
                        lambda when, extra_scalars=(): SimpleNamespace(path=str(when), fields={"lbc_u": files[when]}))
    stages = []
    regional = SimpleNamespace(driving=_Driving(), clock=T0, n_edges_solve=NE,
                               masks_host=SimpleNamespace(bdy_mask_cell=MASK),
                               _stage_offset=lambda k: stages.append(k) or np.float32(900))
    driver = SimpleNamespace(
        cp=cp, regional_v841=regional, halo_exchanger_v841=None,
        atmosphere=SimpleNamespace(mesh=SimpleNamespace(cells_on_edge=cp.asarray(COE.astype(np.int32)))),
        config=SimpleNamespace(config_rayleigh_damp_eddy_reference="boundary"))
    tendency = cp.zeros((NL, NE), cp.float32)
    stage = SimpleNamespace(stage=2)             # the step paths' loop variable
    cuda_upper_damping_v841.apply_rayleigh_eddy_cuda(
        tendency, cp.ones((NL, NE), cp.float32), cp.zeros((NL, NE), cp.float32), None,
        bands=CudaDryDycoreDriver._eddy_sponge_bands_v841(driver), levels=LEVELS, days=1.0)
    assert stages == [stage.stage]
    got = cp.asnumpy(tendency)
    reference = cp.asnumpy(driver._eddy_reference_v841.at(np.float32(900)))
    rate = (np.arange(1, LEVELS + 1) / (LEVELS * 86400.0)).astype(np.float32)
    np.testing.assert_allclose(got[-LEVELS:], reference * rate[:, None], rtol=1e-6)
    assert not got[:-LEVELS].any()


def test_both_step_paths_name_their_stage_where_they_call_the_sponge():
    """The boundary form reads ``stage`` from the calling frame."""
    import inspect

    from woof.hex import cuda_driver, cuda_driver_fast_v841

    for module in (cuda_driver, cuda_driver_fast_v841):
        source = inspect.getsource(module)
        call = source.index("apply_rayleigh_eddy_cuda(tend_ru")
        assert "for stage in schedule.stages:" in source[:call]


def test_a_configuration_that_asks_for_it_installs_the_option():
    from dataclasses import replace

    from woof.hex.config_v841 import V841UpperDampingDryConfig
    from woof.hex.cuda_driver import CudaDryDycoreDriver

    replace(V841UpperDampingDryConfig(), config_rayleigh_damp_eddy_reference="boundary")
    assert getattr(CudaDryDycoreDriver._eddy_sponge_bands_v841, "_hex_eddy_boundary_form", False)


def test_an_unpickled_configuration_runs_its_constructor():
    """A rank that receives the configuration pickled must install the option too."""
    import pickle
    from dataclasses import replace

    from woof.hex.config_v841 import V841UpperDampingDryConfig

    config = replace(V841UpperDampingDryConfig(), config_rayleigh_damp_eddy_reference="boundary")
    function, args = config.__reduce__()
    assert function.func is V841UpperDampingDryConfig and not args
    assert pickle.loads(pickle.dumps(config)) == config


def test_subcycle_graphs_run_eager_so_the_driving_wind_advances():
    pytest.importorskip("cupy")
    from woof.hex.cuda_subcycle_graphs import SubcycleGraphs

    stream = SimpleNamespace(is_capturing=lambda: False)
    seen = []
    graphs = SimpleNamespace(
        subcycle=0, schedule=None, last_launch=None,
        cp=SimpleNamespace(cuda=SimpleNamespace(get_current_stream=lambda: stream)),
        driver=SimpleNamespace(
            halo_exchanger_v841=None,
            regional_v841=SimpleNamespace(discipline=SimpleNamespace(measure=False, audit=None)),
            config=SimpleNamespace(config_rayleigh_damp_eddy_levels=3,
                                   config_rayleigh_damp_eddy_reference="boundary")),
        _eager=lambda eager, state, kwargs, why: seen.append(why))
    SubcycleGraphs.advance(graphs, None, None)
    assert seen == ["boundary_eddy_reference"]


def test_the_default_reference_leaves_an_earlier_checkpoint_s_identity():
    from dataclasses import make_dataclass

    from woof.hex.drivers import samehost_restart_v841 as restart

    old = make_dataclass("Config", [("config_dt", float)])(60.0)
    new = make_dataclass("Config", [("config_dt", float), ("config_rayleigh_damp_eddy_reference", str)])

    def digest(config):
        return restart.identity(host={"config": config, "scalar_names": ()}, grid_sha256="g",
                                layouts_sha256="l", part_sha256="p")["configuration_sha256"]

    assert digest(new(60.0, "zonal_mean")) == digest(old) != digest(new(60.0, "boundary"))


def test_an_upper_case_key_selects_the_damping_configuration():
    from woof.hex import config

    text = "&damping\n CONFIG_RAYLEIGH_DAMP_EDDY_REFERENCE = 'zonal_mean'\n/\n"
    built = config.dry_dycore_config_from_namelist(text, source_release="v8.4.1")
    assert built.config_rayleigh_damp_eddy_reference == "zonal_mean"
