"""The dycore's uncached diffusion compile runs during the input read.

The defect (NV recipe dry run, D5): on a warm kernel cache the first step of
NCAR's CONUS 12 km restart leg still took 22 to 37 s; a sampler put 32 s of
a 33.5 s step 1 inside ``compile_diffusion_source`` (smag2d and diff_opt1
through CuPy's direct, uncached NVRTC route).  The WRF door's worker now
starts those same loader calls on a background thread before the read.

CPU only: the loader and CuPy's device are stood in for.
"""

from __future__ import annotations

import sys
import types
from types import SimpleNamespace

import pytest

from woof import kernel_prewarm


def _experiment(**run):
    defaults = {"diff_opt": 1, "km_opt": 4, "diff_6th_opt": 0}
    defaults.update(run)
    return SimpleNamespace(domains=(SimpleNamespace(run=SimpleNamespace(**defaults)),))


def test_ncar_conus_namelist_warms_smag2d_and_diff_opt1():
    # NCAR's v4.4 CONUS benchmark: diff_opt = 1, km_opt = 4, no sixth order.
    assert kernel_prewarm.modules_for(_experiment()) == ("smag2d", "diff_opt1")


def test_diff_opt2_and_sixth_order(monkeypatch):
    monkeypatch.delenv("GPUWM_SMAG_W_STRESS_CACHE", raising=False)
    assert kernel_prewarm.modules_for(_experiment(diff_opt=2, diff_6th_opt=2)) == (
        "smag2d", "smag2d_wfaces", "diff6")
    monkeypatch.setenv("GPUWM_SMAG_W_STRESS_CACHE", "0")
    assert kernel_prewarm.modules_for(_experiment(diff_opt=2, diff_6th_opt=2)) == (
        "smag2d", "diff6")


def test_no_domain_no_module():
    assert kernel_prewarm.modules_for(SimpleNamespace(domains=())) == ()
    assert kernel_prewarm.modules_for(object()) == ()


def test_env_turns_it_off(monkeypatch):
    monkeypatch.setenv(kernel_prewarm.ENV, "0")
    assert kernel_prewarm.start_for(_experiment()) is None


def _fake_cupy(monkeypatch):
    devices = []

    class Device:
        def __init__(self, index):
            self.index = index

        def __enter__(self):
            devices.append(self.index)
            return self

        def __exit__(self, *exc):
            return False

    cupy = types.ModuleType("cupy")
    cupy.cuda = SimpleNamespace(Device=Device,
                                runtime=SimpleNamespace(getDeviceCount=lambda: 1))
    monkeypatch.setitem(sys.modules, "cupy", cupy)
    return devices


def test_prewarm_calls_the_runs_own_loader_on_device_0(monkeypatch):
    devices = _fake_cupy(monkeypatch)
    from woof.core import kernels

    loaded = []
    monkeypatch.setattr(kernels, "_load_diffusion_module", lambda name: loaded.append(name))
    receipt = kernel_prewarm.Prewarm(("smag2d", "diff_opt1")).start().join(30)
    assert loaded == ["smag2d", "diff_opt1"]
    assert devices == [0]
    assert receipt["errors"] == {} and set(receipt["seconds"]) == {"smag2d", "diff_opt1"}


def test_prewarm_never_builds_a_physics_parameter_module(monkeypatch):
    _fake_cupy(monkeypatch)
    from woof import physics_params
    from woof.core import kernels

    loaded = []
    monkeypatch.setattr(kernels, "_load_diffusion_module", lambda name: loaded.append(name))
    affected = sorted(physics_params._affected_modules())
    assert affected, "the registry names modules with parameter literals"
    monkeypatch.setattr(kernels, "_DIFFUSION_MODULES",
                        frozenset(kernels._DIFFUSION_MODULES | {affected[0]}))
    receipt = kernel_prewarm.Prewarm((affected[0], "smag2d")).start().join(30)
    assert loaded == ["smag2d"]
    assert "physics-parameter" in receipt["errors"][affected[0]]


def test_prewarm_refuses_a_unit_off_the_diffusion_route(monkeypatch):
    _fake_cupy(monkeypatch)
    from woof.core import kernels

    loaded = []
    monkeypatch.setattr(kernels, "_load_diffusion_module", lambda name: loaded.append(name))
    receipt = kernel_prewarm.Prewarm(("thompson", "smag2d")).start().join(30)
    assert loaded == []
    assert "not diffusion-route units" in receipt["errors"]["*"]


def test_every_warmed_unit_is_a_diffusion_route_unit():
    from woof.core import kernels

    assert set(kernel_prewarm.DIFFUSION_ROUTE_MODULES) <= set(kernels._DIFFUSION_MODULES)


def test_a_failed_compile_is_recorded_and_printed_not_raised(monkeypatch, capsys):
    from woof import kernel_plan

    monkeypatch.setattr(kernel_plan, "_reported", set())
    _fake_cupy(monkeypatch)
    from woof.core import kernels

    class CompileException(Exception):
        pass

    def boom(name):
        raise CompileException("nvrtc said no")

    monkeypatch.setattr(kernels, "_load_diffusion_module", boom)
    receipt = kernel_prewarm.Prewarm(("smag2d",)).start().join(30)
    assert receipt["errors"]["smag2d"] == "CompileException: nvrtc said no"
    said = capsys.readouterr().err
    assert said.startswith(kernel_plan.WARM_UP_FAILURE + " smag2d: CompileException: nvrtc said no"), said


def test_a_static_warm_up_names_the_kernel_it_could_not_build(monkeypatch, capsys):
    """Breakage it prevents: a kernel the card's compiler refuses failed quietly in the warm-up and
    ended the run at step 1; a loader that only lacks its table says nothing."""
    from woof import kernel_plan

    class CompileError(RuntimeError):
        pass

    def thompson(name):
        raise CompileError("[woof.backend.metal] cannot build the pipeline of ice_256:\nXPC_ERROR")

    def rcon(name):
        raise FileNotFoundError("no table")

    monkeypatch.setattr(kernel_plan, "_reported", set())
    monkeypatch.setitem(kernel_plan._state, "installed", True)
    for call in (thompson, thompson, rcon):
        assert kernel_plan.ahead(call, "unit") == "failed"
    said = capsys.readouterr().err.splitlines()
    assert len(said) == 1 and "could not build thompson unit: CompileError: " in said[0]
    assert "ice_256: | XPC_ERROR" in said[0]


def test_go_repeats_the_kernels_its_pre_warm_child_could_not_build(tmp_path, capsys):
    from woof import go_cli, kernel_plan

    line = f"{kernel_plan.WARM_UP_FAILURE} thompson: CompileError: refused."
    (tmp_path / "kernel-prewarm.log").write_text(f"kernel-prewarm: noah 1.0 s\n{line}\n", encoding="utf-8")
    go_cli._repeat_kernel_failures({"root": tmp_path})
    said = capsys.readouterr().out
    assert said == line + "\n"
    from woof.command_output import AdvisoryLines
    assert AdvisoryLines().shown(line) == line, "the launch output keeps the line off the terminal"
    go_cli._repeat_kernel_failures({"root": tmp_path / "absent"})


@pytest.mark.parametrize("ending", [0, 1, "timeout"])
def test_go_repeats_them_however_the_child_ended(monkeypatch, tmp_path, capsys, ending):
    import subprocess
    import time
    from woof import go_cli, kernel_plan

    class Child:
        def wait(self, timeout=None):
            if ending == "timeout":
                raise subprocess.TimeoutExpired("prewarm", timeout)
            return ending

    line = f"{kernel_plan.WARM_UP_FAILURE} thompson: CompileError: refused."
    (tmp_path / "kernel-prewarm.log").write_text(line + "\n", encoding="utf-8")
    monkeypatch.setattr(go_cli, "_stop_kernel_prewarm", lambda process: None)
    monkeypatch.setattr(go_cli, "_kernel_prewarm_status", lambda *args, **kwargs: None)
    with open(tmp_path / "log", "w") as log:
        monkeypatch.setitem(go_cli._KERNEL_PREWARM, str(tmp_path), (Child(), log, time.monotonic()))
        go_cli._join_kernel_prewarm({"root": tmp_path})
    assert capsys.readouterr().out.count(line) == 1


def test_a_closed_pool_says_nothing_and_one_failure_prints_once(monkeypatch, capsys):
    import concurrent.futures
    from woof import kernel_plan
    from woof.backend.translate import TranslationError

    monkeypatch.setattr(kernel_plan, "_reported", set())
    for error in (concurrent.futures.CancelledError(),
                  RuntimeError("cannot schedule new futures after shutdown")):
        kernel_plan.report_warm_up_failure("a", error, compiling=True)
    assert capsys.readouterr().err == ""
    # The compile request names the kernel; the loader's own retry adds nothing.
    kernel_plan.report_warm_up_failure("ice_col", ValueError("/tmp/x1/k.cu(3): error: no"), compiling=True)
    kernel_plan.report_warm_up_failure("static thompson", type("CompileException", (Exception,), {})(
        "/tmp/x2/k.cu(3): error: no"))
    kernel_plan.report_warm_up_failure("noah unit", TranslationError("no such construct"))
    said = capsys.readouterr().err.splitlines()
    assert ["ice_col" in said[0], "noah unit" in said[1], len(said)] == [True, True, 2]


def test_the_metal_prefetch_names_a_unit_it_could_not_build(monkeypatch, tmp_path, capsys):
    import queue
    from woof import kernel_plan
    from woof.backend.metal import loader, prefetch

    def refuse(name, *args, **kwargs):
        if name == "setting":
            raise ValueError("this setting is refused in exact mode")
        raise loader.CompileError("[woof.backend.metal] refused")

    monkeypatch.setattr(kernel_plan, "_reported", set())
    monkeypatch.setattr(loader, "translate_unit", refuse)
    monkeypatch.setitem(prefetch._state, "failed", 0)
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / f"{prefetch._digest('x')}.cu").write_text("x", encoding="utf-8")
    rows = [{"name": "thompson", "source": prefetch._digest("x"), "options": [], "kernels": []},
            {"name": "noah", "source": "absent", "options": [], "kernels": []},
            {"name": "setting", "source": prefetch._digest("x"), "options": [], "kernels": []}]
    prefetch._translate(rows, tmp_path, queue.Queue(), 1)
    said = capsys.readouterr().err
    assert prefetch.status()["failed"] == 3 and "could not build thompson" in said
    assert "noah" not in said and "setting" not in said


def test_a_pool_compile_that_fails_is_named_and_a_broken_pool_is_not(monkeypatch, capsys):
    import concurrent.futures.process
    from woof import kernel_plan

    monkeypatch.setattr(kernel_plan, "_reported", set())
    source = 'extern "C" __global__ void ice_col(int n) {}'
    for error in (concurrent.futures.process.BrokenProcessPool("gone"), RuntimeError("refused")):
        record = {"pool_failed": 0, "last_done": 0.0}
        done = concurrent.futures.Future()
        proxy = kernel_plan._ProcessCompileFuture(done, record, source=source)
        done.set_exception(error)
        proxy.completed(done)
        assert proxy.exception() is error and record["pool_failed"] == 1
    said = capsys.readouterr().err.splitlines()
    assert len(said) == 1 and "could not build ice_col: RuntimeError: refused" in said[0]


def test_a_failure_line_that_cannot_be_written_raises_nothing(monkeypatch):
    from woof import kernel_plan

    monkeypatch.setattr(kernel_plan, "_reported", set())
    monkeypatch.setattr(sys, "stderr", None)
    kernel_plan.report_warm_up_failure("ice_col", RuntimeError("refused"), compiling=True)


def test_a_generated_unit_is_named_by_its_kernels():
    from woof.kernel_plan import kernel_names

    assert kernel_names('extern "C" __global__ void a_col(int n) {} extern "C" __global__  void b(') == "a_col, b"
    assert kernel_names("int x;") == "a generated kernel"
    assert kernel_names("__global__ __launch_bounds__(64, 8) void c( __global__ M471_LAUNCH void d(") == "c, d"


def test_a_second_kernel_that_fails_differently_is_not_dropped(monkeypatch, capsys):
    from woof import kernel_plan

    monkeypatch.setattr(kernel_plan, "_reported", set())
    for error in ("k.cu(3): error: no", "k.cu(9): error: too deep", "k.cu(3): error: no"):
        kernel_plan.report_warm_up_failure("ice_col", RuntimeError(error), compiling=True)
    kernel_plan.report_warm_up_failure("ice_col", type("CompileException", (Exception,), {})("again"))
    said = capsys.readouterr().err.splitlines()
    assert len(said) == 2 and "error: no" in said[0] and "too deep" in said[1]


def test_more_than_one_visible_card_is_not_warmed(monkeypatch):
    _fake_cupy(monkeypatch)
    sys.modules["cupy"].cuda.runtime.getDeviceCount = lambda: 2
    monkeypatch.setattr("woof.local_gpu.no_local_gpu", lambda: False)
    assert kernel_prewarm.start_for(_experiment()) is None


def test_the_worker_starts_it_before_the_read():
    from pathlib import Path

    text = (Path(__file__).resolve().parents[1] / "woof" / "wrfinput_forecast.py"
            ).read_text(encoding="utf-8")
    start = text.index("kernel_prewarm.start_for(getattr(run, 'experiment', None))")
    read = text.index("inputs = prepare_wrf_run(run, worker_output/'input'")
    assert start < read


def test_the_diffusion_compile_keeps_its_image_in_the_persistent_cache():
    """compile_diffusion_source compiles through woof.nvrtc_ptx_cache.

    CuPy's direct NVRTC entry point has no disk cache, so before this every
    run recompiled smag2d on step 1 even on a warm kernel cache.  The alias
    keeps the call text (and with it the FTZ route inventory row) as it was.
    """
    import ast
    from pathlib import Path

    from woof.core import kernels

    tree = ast.parse(Path(kernels.__file__).read_text(encoding="utf-8"))
    function = next(node for node in ast.walk(tree)
                    if isinstance(node, ast.FunctionDef)
                    and node.name == "compile_diffusion_source")
    bound = {alias.asname or alias.name: f"{node.module}.{alias.name}"
             for node in ast.walk(function) if isinstance(node, ast.ImportFrom)
             for alias in node.names}
    assert bound["compiler"] == "woof.nvrtc_ptx_cache"


def test_composed_inventory_uses_runtime_factory_not_nonexistent_file(monkeypatch):
    selected = tuple(kernel_prewarm._COMPOSED_LOADERS)
    monkeypatch.setattr(kernel_prewarm, 'static_modules', lambda experiment: selected)
    monkeypatch.setattr(kernel_prewarm, '_inline_jobs', lambda modules: [])
    jobs = kernel_prewarm.static_jobs(_experiment())
    assert {name for name, factory, args in jobs} == set(selected)
    assert all(factory is kernel_prewarm._warm_composed and args == (name,)
               for name, factory, args in jobs)
    # Execute every dispatcher against a substituted factory at the real
    # module/function address; SW must receive its actual table object.
    import importlib
    calls = []
    tables = object()
    for name, (module, function) in kernel_prewarm._COMPOSED_LOADERS.items():
        target = importlib.import_module('woof.core.' + module)
        monkeypatch.setattr(target, function, lambda *args, n=name: calls.append((n,args)))
        if name == 'rrtmg_sw_legacy':
            monkeypatch.setattr(target, '_sw_tables', lambda: tables)
        kernel_prewarm._warm_composed(name)
    assert calls == [(n, (tables,) if n == 'rrtmg_sw_legacy' else ()) for n in selected]


@pytest.mark.parametrize("aerosol_options, expected", [
    ((0,), {(("GPUWM_MSKF_NO_AEROSOL", 1),)}),
    ((1,), {()}),
    ((0, 1), {(), (("GPUWM_MSKF_NO_AEROSOL", 1),)}),
])
def test_mskf_warms_only_selected_runtime_specializations(monkeypatch, aerosol_options, expected):
    from woof.core.kernels.no_ftz import load_module_no_ftz

    experiment = SimpleNamespace(domains=tuple(
        SimpleNamespace(run=SimpleNamespace(cu_physics=11, aercu_opt=value))
        for value in aerosol_options))
    monkeypatch.setattr(kernel_prewarm, "static_modules", lambda experiment: ("mskf",))
    jobs = [(factory, args) for label, factory, args in kernel_prewarm.static_jobs(experiment)
            if label.split("[")[0] == "mskf"]
    assert {args[1] for _, args in jobs} == expected
    assert len(jobs) == len(expected)
    assert all(factory is load_module_no_ftz.__wrapped__ and args[0] == "mskf"
               for factory, args in jobs)


def test_the_forecast_column_is_open_so_the_helicity_diagnostic_runs(monkeypatch):
    # Breakage it prevents (2.9.4 landing, test host 2026-10-20): the synthetic forecast column was periodic, the run's
    # nwp_diagnostics=1 helicity refused it ("WRF's cal_helicity periodic branch is not transcribed"), and the HRRR
    # forecast's step 1 compiled 51 s cold.
    import dataclasses

    import woof.config as config
    from woof import warm_kernels
    from woof.core.uh_diag import _supported_boundary_geometry

    @dataclasses.dataclass
    class Run:
        dt: float = 15.0
        nx: int = 500
        ny: int = 400
        terrain_opt: int = 1
        run_seconds: float = 21600.0
        clock_dt: float = 15.0
        output_interval_s: float = 3600.0
        open_x: bool = False
        open_y: bool = False
        specified: bool = True
        nested: bool = False
        nwp_diagnostics: int = 1
        spec_bdy_width: int = 10
        zadvect_implicit: int = 1

    monkeypatch.setattr(config, "validate_run_config", lambda cfg: cfg)
    # A specified run (the HRRR recipe) warms on a specified column wide enough for its boundary width: the
    # helicity diagnostic accepts it, and so does zadvect_implicit = 1, which refused the open column ("with
    # radiative open boundaries is not wired", hrrr_v4_gsd41, 2026-10-21).
    cfg = warm_kernels.forecast_column_config(Run())
    assert cfg.nwp_diagnostics == 1 and _supported_boundary_geometry(cfg)
    assert cfg.output_interval_s == Run.output_interval_s
    assert cfg.specified and not cfg.nested and not (cfg.open_x or cfg.open_y)
    assert cfg.nx == cfg.ny == 2 * Run.spec_bdy_width + 4
    # A run with no lateral forcing keeps the open column.
    cfg = warm_kernels.forecast_column_config(Run(specified=False, zadvect_implicit=0))
    assert cfg.nwp_diagnostics == 1 and _supported_boundary_geometry(cfg)
    assert not cfg.specified and cfg.open_x and cfg.open_y
    assert (cfg.nx, cfg.ny) == (warm_kernels._NX, warm_kernels._NY)


@pytest.mark.parametrize("selector,window", [(1, dict(dfi_fwdstop_seconds=450)),
                                             (2, dict(dfi_bckstop_seconds=-1200, dfi_fwdstop_seconds=1200)),
                                             (3, dict(dfi_bckstop_seconds=-1200, dfi_fwdstop_seconds=600))])
def test_forecast_column_of_a_filtered_run_runs_no_filter(selector, window):
    """The pre-warm of every dfi_opt run stopped here: the two-step column's
    end came before the filter's window ("DFI forward window extends beyond
    the configured model end time")."""
    from woof.config import RunConfig, validate_run_config
    from woof.warm_kernels import forecast_column_config

    run = validate_run_config(RunConfig(
        nx=40, ny=32, nz=49, dx=3000., dy=3000., ztop=20000.,
        dt=15., run_seconds=10800., dfi_opt=selector, **window))
    column = forecast_column_config(run)
    assert column.dfi_opt == 0 and column.run_seconds == 30.
    assert run.dfi_opt == selector


def test_forecast_column_keeps_the_native_nwp_averaging_window():
    from woof.config import RunConfig, validate_run_config
    from woof.warm_kernels import forecast_column_config

    run = validate_run_config(RunConfig(
        nx=40, ny=32, nz=49, dx=3000., dy=3000., ztop=20000.,
        dt=12., run_seconds=120., output_interval_s=60., nwp_diagnostics=1))
    column = forecast_column_config(run)
    assert column.run_seconds == 24.
    assert column.output_interval_s == 60.
    assert column.nwp_diagnostics == 1


def test_forecast_column_of_an_inflow_perturbation_nest_validates():
    # A nest child with inflow perturbation (LES nest) or a mixed-scheme
    # microphysics transition: the column drops both nest-only mechanisms,
    # which the validator refuses off a nest, instead of skipping the
    # pre-warm ("requires nested=true", Manhattan 25 m nest, 2026-11-17).
    from dataclasses import replace

    from woof.config import RunConfig, validate_run_config
    from woof.warm_kernels import forecast_column_config

    run = validate_run_config(RunConfig(
        nx=40, ny=32, nz=49, dx=50., dy=50., ztop=20000.,
        dt=0.25, run_seconds=60., output_interval_s=60., nested=True,
        specified=True, inflow_perturbation=True, inflow_perturbation_seed=3))
    column = forecast_column_config(run)
    assert column.specified and not column.nested
    assert column.inflow_perturbation is False
    assert column.inflow_perturbation_seed == 3
    # A mixed-scheme nest microphysics transition is nest-only as well.
    mixed = validate_run_config(replace(
        run, inflow_perturbation=False, mp_physics=8, moist=True,
        nest_microphysics_transition="mp-edge-mass-diagnosed-v1"))
    column = forecast_column_config(mixed)
    assert column.nest_microphysics_transition == "same-scheme-only"
    assert column.mp_physics == 8
    # A run without either keeps them untouched (no new replace keys).
    plain = replace(run, inflow_perturbation=False)
    assert forecast_column_config(plain).inflow_perturbation is False


def _column_layer_temperatures(nz, ztop):
    import numpy as np

    from woof.core import constants as c
    from woof.core.grid import make_base_state, make_vertical_coord
    from woof.warm_kernels import _theta

    base = make_base_state(make_vertical_coord(nz), _theta, p_surf=1.0e5, ztop=ztop)
    return np.asarray(base.thb) * (np.asarray(base.pb) / c.P0) ** c.RCP


def test_fcn3_nest_column_stays_inside_the_radiation_tables():
    # The Earth-2 FCN3 nest (test host 2026-10-20, repro-e2 g.toml): nz 49, ztop
    # 20 km, p_top 50 hPa.  The constant-N column's top layer was 159.2 K,
    # below RRTMG's 160 K floor, and the pre-warm child exited 1.
    temperature = _column_layer_temperatures(49, 20000.0)
    assert temperature.min() >= 160.0
    assert temperature.max() <= 355.0


def test_column_is_valid_for_any_model_top():
    for nz, ztop in ((40, 16000.0), (60, 30000.0), (80, 45000.0)):
        temperature = _column_layer_temperatures(nz, ztop)
        assert 160.0 <= temperature.min() and temperature.max() <= 355.0, (nz, ztop)


def _hrrr_recipe_experiment():
    from importlib.resources import files

    from woof.experiment import load_experiment

    return load_experiment(str(files("woof") / "data" / "recipes" / "hrrr_v4_gsd41.toml"))


def _loader_route_exists(factory, args) -> bool:
    import importlib

    from woof.core import kernels

    if factory is kernel_prewarm._warm_composed:
        module, function = kernel_prewarm._COMPOSED_LOADERS[args[0]]
    elif factory is kernel_prewarm._warm_device_loader:
        module, function = kernel_prewarm._DEVICE_LOADERS[args[0]]
    elif factory is kernel_prewarm._warm_kf:
        module, function = "kf", "_kf_module"
    elif factory is kernels.load_module.__wrapped__:
        source = "mynn_pbl" if args[0] == "mynn_dmp_sibling" else args[0]
        return (kernels._KDIR / f"{source}.cu").exists()
    else:
        return True
    return callable(getattr(importlib.import_module("woof.core." + module), function, None))


def test_every_static_job_of_the_hrrr_recipe_has_a_loader_route():
    # test host 8x5090, 2026-10-21: the hrrr_v4_gsd41 plan named terrain_drag_composed (gwd_opt = 3), load_module looked
    # for terrain_drag_composed.cu, and the pre-warm child exited 1 with FileNotFoundError.
    from woof.core import kernels
    from woof.core.preflight import CHAINED_TRANSLATION_UNIT_FRAMES

    jobs = kernel_prewarm.static_jobs(_hrrr_recipe_experiment())
    assert "terrain_drag_composed" in {label for label, _factory, _args in jobs}
    for label, factory, args in jobs:
        assert _loader_route_exists(factory, args), label
    # Every chained unit uses its production factory. Eta has a source file,
    # but its factory also supplies the required composed math header.
    for name in CHAINED_TRANSLATION_UNIT_FRAMES:
        if name in kernel_prewarm._KF_TRIGGERS:
            assert _loader_route_exists(
                kernel_prewarm._warm_kf, (kernel_prewarm._KF_TRIGGERS[name],)), name
            continue
        assert name in kernel_prewarm._COMPOSED_LOADERS or name in kernel_prewarm._DEVICE_LOADERS, name
        factory = (kernel_prewarm._warm_composed
                   if name in kernel_prewarm._COMPOSED_LOADERS
                   else kernel_prewarm._warm_device_loader)
        assert _loader_route_exists(factory, (name,)), name


@pytest.mark.parametrize("mode,fast_libm,mp,option", [
    ("fast", "1", 50, "-DP3_FAST_F32=1"), ("fast", "1", 52, "-DP3_FAST_F32=1"), ("fast", "0", 50, None),
    ("fast", "0", 52, "-DP3_FAST_2CAT=1"), ("strict", "1", 50, None), ("strict", "1", 53, "-DP3_NATIVE_GNU239=1")])
def test_p3_is_compiled_ahead_with_the_options_its_step_uses(monkeypatch, mode, fast_libm, mp, option):
    """THE BREAKAGE THIS PREVENTS (3.0.20): the plain image was compiled ahead and never used; the image of the run,
    the largest single compile of a P3 forecast, was made inside the first step."""
    from woof import numerics
    from woof.config import P3_VARIANTS
    from woof.core import p3_device, regional_speed

    monkeypatch.setattr(numerics, "is_strict", lambda: mode == "strict")
    monkeypatch.setattr(regional_speed, "fast_libm_enabled", lambda: fast_libm == "1")
    monkeypatch.setattr(kernel_prewarm, "static_modules", lambda _experiment: ("p3_composed",))
    monkeypatch.setattr(kernel_prewarm, "_inline_jobs", lambda _modules: [])
    monkeypatch.setattr(kernel_prewarm, "_variant_jobs", lambda *_args: [])
    compiled = []
    monkeypatch.setattr(p3_device, "p3_module", lambda options=p3_device.DEFAULT_OPTIONS: compiled.append(options))
    experiment = SimpleNamespace(domains=[SimpleNamespace(run=SimpleNamespace(mp_physics=mp))] * 2)
    for _label, factory, args in kernel_prewarm.static_jobs(experiment):
        factory(*args)
    package = P3_VARIANTS[mp]
    assert compiled == [p3_device.forecast_options(package.n_cat, package.three_moment_ice)]
    extra = [o for o in compiled[0] if o not in p3_device.DEFAULT_OPTIONS]
    assert (option in extra) if option else extra == []


@pytest.mark.parametrize("name,trigger", [("kf", 1), ("kf_trigger2", 2), ("kf_trigger3", 3)])
def test_kf_prewarm_uses_the_production_trigger_variant(monkeypatch, name, trigger):
    from woof.core import kf

    monkeypatch.setattr(kernel_prewarm, "static_modules", lambda _experiment: (name,))
    monkeypatch.setattr(kernel_prewarm, "_inline_jobs", lambda _modules: [])
    monkeypatch.setattr(kernel_prewarm, "_variant_jobs", lambda *_args: [])
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(
        cuda=SimpleNamespace(runtime=SimpleNamespace(getDevice=lambda: 7))))
    calls = []
    monkeypatch.setattr(kf, "_kf_module", lambda *args: calls.append(args))
    jobs = kernel_prewarm.static_jobs(_experiment())
    assert len(jobs) == 1
    _label, factory, args = jobs[0]
    factory(*args)
    assert calls == [(7, trigger, False)]


def test_parallel_plan_covers_selected_physics_and_code_dependent_shapes():
    from woof.core.mynn_pbl_gpu import mynn_pbl_defines
    experiment, mynn = _hrrr_recipe_experiment(), mynn_pbl_defines("gsd_41")       # fast numerics have a text of their own
    jobs = kernel_prewarm.static_jobs(experiment)
    tiers = {(args[0], args[1]) for _, _, args in jobs
             if len(args) == 2 and isinstance(args[1], tuple)}
    assert ("thompson_aerosol_sed", (("THOMPSON_AA_WRF39", 1),)) in tiers
    assert ("mynn_pbl", mynn) in tiers
    for cfg in [experiment.domains[0].run, *kernel_prewarm.forecast_columns(experiment)]:
        dims = (("GPUWM_SHAPE_NZ", cfg.nz), ("GPUWM_SHAPE_NY", cfg.ny),
                ("GPUWM_SHAPE_NX", cfg.nx))
        assert ("acoustic", dims) in tiers
        columns = (("GPUWM_SHAPE_NZ", cfg.nz), ("GPUWM_SHAPE_NY", 1),
                   ("GPUWM_SHAPE_NX", cfg.ny * cfg.nx))
        shaped = ("mynn_pbl", mynn + columns)
        # A column count whose 80 x (nz + 1) plume offsets pass int32 keeps
        # the generic MYNN tier asserted above: NVRTC 12.9 segfaults on the
        # shaped one (kernel_shape._COLUMN_VECTORS; full CONUS is 1.9 M
        # columns, the crash starts at 536,871 at nz = 49).
        if 80 * (cfg.nz + 1) * cfg.ny * cfg.nx > 2147483647:
            assert shaped not in tiers
        else:
            assert shaped in tiers


def test_hrrr_recipe_prewarm_receipt_says_first_step_ready(monkeypatch):
    # The whole warm_static pass on the hrrr_v4_gsd41 recipe with the compiler stubbed: every static loader route
    # is resolved and called, the preparation and forecast-column groups run, and the receipt says
    # first_step_ready.  A job without a loader route fails the way test host's did (FileNotFoundError).
    from woof import kernel_plan
    from woof.ingest import preparation_prewarm

    compiled = []
    real_jobs = kernel_prewarm.static_jobs

    def stubbed(label, ok):
        def factory(*args):
            if not ok:
                raise FileNotFoundError(f"{label}.cu")
            compiled.append(label)
        return factory

    def stubbed_jobs(experiment, **kwargs):
        return [(label, stubbed(label, _loader_route_exists(factory, args)), args)
                for label, factory, args in real_jobs(experiment, **kwargs)]

    monkeypatch.setattr(kernel_prewarm, "static_jobs", stubbed_jobs)
    monkeypatch.setattr(kernel_prewarm, "submit_static",
                        lambda experiment, **kwargs: len(stubbed_jobs(experiment, **kwargs)))
    monkeypatch.setattr(kernel_plan, "install", lambda **kwargs: True)
    monkeypatch.setattr(kernel_plan, "start", lambda: {})
    monkeypatch.setattr(kernel_plan, "close", lambda **kwargs: None)
    monkeypatch.setattr(kernel_plan, "receipt", lambda: {"stub": True})
    monkeypatch.setattr(preparation_prewarm, "warm_preparation_job", lambda options: None)
    monkeypatch.setattr(kernel_prewarm, "warm_forecast_columns", lambda experiment, **kwargs: 1)
    monkeypatch.setattr(kernel_prewarm, "warm_column_reductions", lambda experiment: 1)

    receipt = kernel_prewarm.warm_static(_hrrr_recipe_experiment(), preparation=True, forecast=True)
    assert receipt["errors"] == {}
    assert "terrain_drag_composed" in compiled
    assert receipt["loaded"] == receipt["static_jobs"] == len(compiled)
    assert receipt["preparation"] == {"groups": 4, "loaded": 4}
    assert receipt["forecast_columns"] == 1
    assert receipt["first_step_ready"] is True
    assert kernel_prewarm.first_step_ready({**receipt, "errors": {"x": "y"}}) is False
    assert kernel_prewarm.first_step_ready({**receipt, "forecast_columns": 0}, forecast=True) is False


def test_synthetic_column_does_not_construct_inherited_forecast_hydro(monkeypatch):
    from woof import warm_kernels
    from woof.core import physics
    from woof.hydro.runtime import current_settings, settings_scope

    settings = {"enabled": True, "fabric_manifest": "actual-parent-grid/manifest.json"}
    seen = []

    def initialize(*args, **kwargs):
        seen.append((args, kwargs, current_settings()))
        return "column driver"

    monkeypatch.setattr(physics, "initialize_physics", initialize)
    monkeypatch.setenv("WOOF_NEXTGEN_ENABLED", "1")
    with settings_scope(settings):
        assert warm_kernels._initialize_column_physics("state", cfg="column") == "column driver"
        assert current_settings() is settings
        def fail(*args, **kwargs):
            raise ValueError("column failed")
        monkeypatch.setattr(physics, "initialize_physics", fail)
        import pytest
        with pytest.raises(ValueError, match="column failed"):
            warm_kernels._initialize_column_physics("state")
        assert current_settings() is settings
    assert seen == [(("state",), {"cfg": "column"},
                     {"enabled": False, "activation_reason": "synthetic_kernel_probe"})]


def test_hrrr_recipe_column_carries_mosaic_fractions_and_orographic_statics():
    # 2026-10-21, hrrr_v4_gsd41 (mosaic_lu = mosaic_soil = 1, gwd_opt = 3): the forecast column refused
    # "RUC mosaic needs LANDUSEF category fractions", then "this initialization route hands the physics no static
    # field set", so the run's own variants compiled in step 1.
    import numpy as np

    from woof import warm_kernels
    from woof.core.ruc import load_ruc_parameters
    from woof.static.orographic import required_static_fields

    run = _hrrr_recipe_experiment().domains[0].run
    cfg = warm_kernels.forecast_column_config(run)
    grid = (cfg.ny, cfg.nx)
    fractions = warm_kernels._synthetic_mosaic_fractions(cfg, grid)
    bundle = load_ruc_parameters()
    assert fractions["landusef"].shape == (len(bundle.vegetation_for("MODIFIED_IGBP_MODIS_NOAH").rows), *grid)
    assert fractions["soilctop"].shape == (len(bundle.soil.rows), *grid)
    for value in fractions.values():
        assert np.allclose(value.sum(axis=0), 1.0)
    static = warm_kernels._synthetic_orographic_static(cfg, grid)["terrain_drag_static"]
    assert static["HGT_M"].shape == grid
    for name in required_static_fields(int(cfg.topo_wind), int(cfg.gwd_opt)):
        assert static[name].shape == grid and np.isfinite(static[name]).all()
    # Suites without a mosaic or a drag get nothing extra.
    import dataclasses

    plain = dataclasses.replace(cfg, mosaic_lu=0, mosaic_soil=0, gwd_opt=0, topo_wind=0)
    assert warm_kernels._synthetic_mosaic_fractions(plain, grid) == {}
    assert warm_kernels._synthetic_orographic_static(plain, grid) == {}


def test_the_columns_own_radiation_layer_count_is_in_the_static_plan(monkeypatch):
    # 2.9.4 R11 (2026-10-22): the synthetic column takes its top from its own sounding at ztop, so its
    # RTE compiled for 63 layers against the run's 62 (p_top 50 hPa, nz 49): that one variant compiled
    # alone inside the column, 5.7 s on one core on sm_120 (7 s on the 5090), the pre-warm's single-core tail.
    from woof import warm_kernels
    from woof.core.rrtmgp import rrtmgp_above_model_layer_counts

    experiment = _hrrr_recipe_experiment()
    real_modules = kernel_prewarm.static_modules
    monkeypatch.setattr(kernel_prewarm, "static_modules", lambda e: (*real_modules(e), "rrtmgp_rte"))

    def tiers(columns):
        return {args[1][0][1] for label, _factory, args in kernel_prewarm.static_jobs(experiment, columns=columns)
                if label.startswith("rrtmgp_rte[RRTMGP_MAX_LAYERS=")}

    column = {int(cfg.nz) + extra for cfg in kernel_prewarm.forecast_columns(experiment)
              for extra in rrtmgp_above_model_layer_counts(warm_kernels.column_p_top(cfg))}
    assert column <= tiers(True)
    assert tiers(False) <= tiers(True)
    # The column's top is its sounding's at ztop (float32 on the state), not the run's declared p_top.
    cfg = kernel_prewarm.forecast_columns(experiment)[0]
    assert 0.0 < warm_kernels.column_p_top(cfg) < 20000.0


def test_the_forecast_column_runs_beside_the_static_compile_not_after_it(monkeypatch):
    # 2.9.4 R11: the column ran only after every static module had loaded, so its chain of first-use
    # compiles (one kernel at a time) ran on one core after the parallel pool drained (14 s at 1.09 cores).
    import threading

    from woof import kernel_plan

    events = []
    lock = threading.Lock()

    def note(event):
        with lock:
            events.append(event)

    def job(label):
        return (label, lambda *args: note("load " + label), ())

    monkeypatch.setattr(kernel_plan, "install", lambda **kwargs: True)
    monkeypatch.setattr(kernel_plan, "start", lambda: {})
    monkeypatch.setattr(kernel_plan, "close", lambda **kwargs: None)
    monkeypatch.setattr(kernel_plan, "save", lambda: None)
    monkeypatch.setattr(kernel_plan, "receipt", lambda: {"stub": True})
    monkeypatch.setattr(kernel_prewarm, "plan_tag", lambda experiment: "tag")
    monkeypatch.setattr(kernel_prewarm, "static_jobs", lambda experiment, **kwargs: [job("a"), job("b")])
    monkeypatch.setattr(kernel_prewarm, "submit_static",
                        lambda experiment, **kwargs: note(f"submit columns={kwargs.get('columns')}") or 2)
    monkeypatch.setattr(kernel_prewarm, "warm_column_reductions", lambda experiment: note("reductions") or 1)
    tables = {"staged": True}

    def column(experiment, *, wait_s=kernel_prewarm.FORECAST_TABLE_WAIT_S, reductions=True):
        assert reductions is False
        note(f"column wait={wait_s}")
        if not tables["staged"]:
            tables["staged"] = True
            raise FileNotFoundError("THOMPSON tables not staged yet")
        return 1
    monkeypatch.setattr(kernel_prewarm, "warm_forecast_columns", column)

    receipt = kernel_prewarm.warm_static(SimpleNamespace(domains=()), forecast=True)
    assert receipt["errors"] == {} and receipt["forecast_columns"] == 1 and receipt["first_step_ready"]
    assert events.index("submit columns=True") < events.index("column wait=0.0") < events.index("load a")
    assert "reductions" in events

    # A physics table go has not staged yet sends the column behind the static loads, full wait.
    events.clear()
    tables["staged"] = False
    receipt = kernel_prewarm.warm_static(SimpleNamespace(domains=()), forecast=True)
    assert receipt["errors"] == {} and receipt["forecast_columns"] == 1
    order = [e for e in events if e != "reductions"]
    assert order == ["submit columns=True", "column wait=0.0", "load a", "load b",
                     f"column wait={kernel_prewarm.FORECAST_TABLE_WAIT_S}"]


@pytest.mark.gpu
def test_the_real_domains_staggered_relaxations_and_joined_substep_are_in_the_static_plan():
    # fix/hydro-attach-replay (2026-10-22, cold ERA5 go 3 km 60x48 on a 5070 Ti): step 1 compiled four
    # state-relaxation shapes (u, v, w/phi, mu: 0.5 s each) and the domain's joined acoustic unit (0.4 s)
    # one after another on one core; the plan named only the mass shape and the column has no specified frame.
    from woof.kernel_prewarm import joined_prewarm_units
    from woof.ingest.lateral_bc import relaxation_shapes

    experiment = _hrrr_recipe_experiment()
    jobs = kernel_prewarm.static_jobs(experiment)
    labels = {label for label, _factory, _args in jobs}
    run = experiment.domains[0].run
    for nz, ny, nx in relaxation_shapes(run.nz, run.ny, run.nx):
        assert f"lbc_state[GPUWM_SHAPE_NZ={nz},GPUWM_SHAPE_NY={ny},GPUWM_SHAPE_NX={nx}]" in labels
    units = joined_prewarm_units(run)
    assert units
    joined = {args[0] for label, _factory, args in jobs if label.startswith("acoustic+joined[")}
    assert set(units) <= joined


def test_hydro_routing_units_are_in_the_static_plan_unless_hydro_is_off(monkeypatch):
    # fix/hydro-attach-replay (2026-10-22): hydro attach compiled its routing units on the forecast's one
    # thread after the hydro wait.
    __import__("pytest").importorskip("cupy")
    hydro = {"hydro:troute-mc", "hydro:routed-replay", "hydro:reservoirs", "hydro:runoff-routing",
             "hydro:catchment-exchange"}
    monkeypatch.setattr(kernel_prewarm, "static_modules", lambda experiment: ())
    monkeypatch.setattr(kernel_prewarm, "_inline_jobs", lambda modules: [])
    labels = lambda **kw: {label for label, _f, _a in kernel_prewarm.static_jobs(_experiment(), **kw)}
    assert hydro <= labels(hydro=True)
    assert not hydro & labels()
    monkeypatch.delenv("WOOF_NEXTGEN_ENABLED", raising=False)
    assert kernel_prewarm.hydro_wanted()
    monkeypatch.setenv("WOOF_NEXTGEN_ENABLED", "0")
    assert not kernel_prewarm.hydro_wanted()


def test_les_nest_column_drops_inflow_perturbation():
    # WOOF 2026-11-10, the recorded run: a five-domain 9 km -> 40 m ladder
    # whose 120 m and 40 m LES nests carry inflow_perturbation failed the
    # whole pre-warm ("inflow_perturbation is a nest-boundary mechanism ...
    # requires nested=true"), so no domain's kernels were warmed.  The column
    # is no nest child; the mechanism is dropped there and nothing else.
    from dataclasses import replace

    from woof.config import RunConfig, validate_run_config
    from woof.warm_kernels import forecast_column_config

    base = validate_run_config(RunConfig(
        nx=40, ny=32, nz=49, dx=120., dy=120., ztop=20000.,
        dt=0.5, run_seconds=10., output_interval_s=5.))
    run = replace(base, nested=True, inflow_perturbation=True)
    column = forecast_column_config(run)
    assert column.inflow_perturbation is False
    assert column.nested is False and column.specified is True
    assert column.dx == run.dx and column.nz == run.nz


@pytest.mark.parametrize("mode", ["correct", "exact"])
def test_the_booking_variants_the_run_launches_are_warmed(mode):
    """FQ1 (GF) and FQ4 (Noah UA) compile their own units where they are on."""
    from woof import correct_mode
    from woof.core.gf import wrf_publication
    from woof.config import RunConfig, validate_run_config
    run = validate_run_config(RunConfig(
        nx=8, ny=8, nz=12, dx=3000.0, dy=3000.0, ztop=12000.0, dt=10.0, run_seconds=60.0, moist=True,
        cu_physics=3, cudt_minutes=0.0, sf_surface_physics=2, sf_sfclay_physics=1, bl_pbl_physics=1,
        **correct_mode.resolve(mode).settings))
    experiment = SimpleNamespace(domains=(SimpleNamespace(run=run),))
    labels = {job[0] for job in kernel_prewarm._variant_jobs(experiment, ("gf", "noah_ua"))}
    on = mode == "correct"
    # GF1's closed column books the evaporated rain itself, so FQ1's tier is not launched beside it
    from woof.core.gf_closed_column import closes_column
    assert closes_column(run) is (on and not wrf_publication())
    assert any("GF_CLOSED_BUDGET=1" in label for label in labels) is closes_column(run)
    assert not any("GF_DEEP_EVAP_BOOKING=1" in label for label in labels)
    # FQ4, FQ8 and FQ9 compose in one unit (woof.core.noah.noah_define_tier)
    assert ("noah_ua[NOAH_SMC_FLOOR_BOOKING=1,NOAH_LAND_ICE_RAIN_RUNOFF=1,"
            "NOAH_SNOW_SERIES_CONDUCTIVITY=1]" in labels) is on


@pytest.mark.parametrize("floor,rain,snow", [
    (True, False, False), (False, True, False), (True, True, False), (False, False, False),
    (False, False, True), (True, True, True)])
def test_the_noah_corrections_compose_in_the_warmed_tier(floor, rain, snow):
    """FQ4, FQ8 and FQ9 each alone, together, and none: the tier launch_noah compiles."""
    from woof import correct_mode
    from woof.config import RunConfig, validate_run_config
    settings = dict(correct_mode.resolve("exact").settings)
    settings.update(noah_smc_floor_booking=floor, noah_land_ice_rain_runoff=rain,
                    noah_snow_series_conductivity=snow)
    run = validate_run_config(RunConfig(
        nx=8, ny=8, nz=12, dx=3000.0, dy=3000.0, ztop=12000.0, dt=10.0, run_seconds=60.0, moist=True,
        sf_surface_physics=2, sf_sfclay_physics=1, bl_pbl_physics=1, **settings))
    experiment = SimpleNamespace(domains=(SimpleNamespace(run=run),))
    labels = {job[0] for job in kernel_prewarm._variant_jobs(experiment, ("noah", "noah_ua"))}
    want = ",".join(([] if not floor else ["NOAH_SMC_FLOOR_BOOKING=1"])
                    + ([] if not rain else ["NOAH_LAND_ICE_RAIN_RUNOFF=1"])
                    + ([] if not snow else ["NOAH_SNOW_SERIES_CONDUCTIVITY=1"]))
    for name in ("noah", "noah_ua"):
        tiered = {label for label in labels
                  if label.startswith(name + "[") and "NOAH_" in label}
        assert tiered == ({f"{name}[{want}]"} if want else set()), (name, tiered)


@pytest.mark.parametrize("mode", ["correct", "exact"])
def test_the_thompson_closure_variants_the_run_launches_are_warmed(monkeypatch, mode):
    """FQ5 compiles the Thompson units with the rain-snow closure define
    where it is on (mp_physics = 8 here)."""
    monkeypatch.setenv("WOOF_THOMPSON_CLOSED", "0")     # a fast forecast's closed limiter stands in for the closure
    from woof import correct_mode
    from woof.config import RunConfig, validate_run_config
    run = validate_run_config(RunConfig(
        nx=8, ny=8, nz=12, dx=3000.0, dy=3000.0, ztop=12000.0, dt=10.0, run_seconds=60.0, moist=True,
        mp_physics=8, **correct_mode.resolve(mode).settings))
    experiment = SimpleNamespace(domains=(SimpleNamespace(run=run),))
    labels = {job[0] for job in kernel_prewarm._variant_jobs(
        experiment, ("thompson", "thompson_aerosol_warm"))}
    on = mode == "correct"
    assert ("thompson[THOMPSON_RAIN_SNOW_CLOSURE=1]" in labels) is on
    # FQ26: thompson.cu's warm network composes the warm-rime define, and the
    # aerosol warm unit launches only that composed image.
    assert ("thompson[THOMPSON_RAIN_SNOW_CLOSURE=1,THOMPSON_WARM_RIME_TO_RAIN=1]"
            in labels) is on
    assert ("thompson_aerosol_warm[THOMPSON_RAIN_SNOW_CLOSURE=1,THOMPSON_WARM_RIME_TO_RAIN=1]"
            in labels) is on
    assert "thompson_aerosol_warm[THOMPSON_RAIN_SNOW_CLOSURE=1]" not in labels
    # mp_physics = 8 never reads FQ7: no lamc tier
    assert not any("THOMPSON_LAMC_UPDATED_RC" in label for label in labels)


def test_a_fast_forecast_warms_no_closure_variant_it_never_launches(monkeypatch):
    """The closed limiter (on by default in a fast forecast) stands in for the rain-snow closure and the warm rime."""
    from woof.core import thompson_closed
    monkeypatch.setattr(thompson_closed, "enabled", lambda: True)
    for mp in (8, 28):
        experiment = SimpleNamespace(domains=(SimpleNamespace(run=_thompson_run(mp, "correct")),))
        labels = {job[0] for job in kernel_prewarm._variant_jobs(
            experiment, ("thompson", "thompson_aerosol_warm", "thompson_aerosol_cold"))}
        assert not any("CLOSURE" in label or "WARM_RIME" in label for label in labels), labels
        assert ("thompson_aerosol_warm[THOMPSON_LAMC_UPDATED_RC=1]" in labels) is (mp == 28)


def _thompson_run(mp, mode, **extra):
    from woof import correct_mode
    from woof.config import RunConfig, validate_run_config
    return validate_run_config(RunConfig(
        nx=8, ny=8, nz=12, dx=3000.0, dy=3000.0, ztop=12000.0, dt=10.0, run_seconds=60.0, moist=True,
        mp_physics=mp, **extra, **correct_mode.resolve(mode).settings))


@pytest.mark.parametrize("mode", ["correct", "exact"])
def test_the_thompson_lamc_variant_the_run_launches_is_warmed(monkeypatch, mode):
    """FQ7 compiles the aerosol warm unit with the lamc define, composed with
    the FQ5 closure define, where it is on (mp_physics = 28 here); the
    closure-only warm unit is then never launched, so it is not warmed."""
    monkeypatch.setenv("WOOF_THOMPSON_CLOSED", "0")     # a fast forecast's closed limiter stands in for the closure
    experiment = SimpleNamespace(domains=(SimpleNamespace(run=_thompson_run(28, mode)),))
    labels = {job[0] for job in kernel_prewarm._variant_jobs(
        experiment, ("thompson_aerosol_warm", "thompson_aerosol_cold"))}
    on = mode == "correct"
    assert ("thompson_aerosol_warm[THOMPSON_RAIN_SNOW_CLOSURE=1,THOMPSON_LAMC_UPDATED_RC=1,"
            "THOMPSON_WARM_RIME_TO_RAIN=1]" in labels) is on
    assert "thompson_aerosol_warm[THOMPSON_RAIN_SNOW_CLOSURE=1]" not in labels
    assert ("thompson_aerosol_warm[THOMPSON_RAIN_SNOW_CLOSURE=1,THOMPSON_LAMC_UPDATED_RC=1]"
            not in labels)
    # the cold unit takes the closure alone
    assert ("thompson_aerosol_cold[THOMPSON_RAIN_SNOW_CLOSURE=1]" in labels) is on


@pytest.mark.parametrize("mode", ["correct", "exact"])
def test_the_hail_aware_thompson_warms_the_hail_images_the_run_launches(monkeypatch, mode):
    """mp_physics = 38 launches thompson_aerosol_launch._hail_module's image,
    so that is what the pre-warm compiles, never the plain unit."""
    monkeypatch.setenv("WOOF_THOMPSON_CLOSED", "0")     # a fast forecast's closed limiter stands in for the closure
    from woof.core.thompson_aerosol_launch import _hail_module
    experiment = SimpleNamespace(domains=(SimpleNamespace(run=_thompson_run(38, mode)),))
    jobs = kernel_prewarm._variant_jobs(
        experiment, ("thompson_aerosol_warm", "thompson_aerosol_cold", "thompson_aerosol_sed"))
    on = mode == "correct"
    got = {label: (factory, args) for label, factory, args in jobs}
    for name, closure, lamc in (("thompson_aerosol_warm", on, on),
                                ("thompson_aerosol_cold", on, False),
                                ("thompson_aerosol_sed", False, False)):
        # FQ26 rides on the warm unit only, as a fifth argument when on.
        rime = lamc
        label = (name + "[THOMPSON_AA_HAIL=1" + ",THOMPSON_RAIN_SNOW_CLOSURE=1" * closure
                 + ",THOMPSON_LAMC_UPDATED_RC=1" * lamc
                 + ",THOMPSON_WARM_RIME_TO_RAIN=1" * rime + "]")
        args = (name, closure, lamc) + (((), True) if rime else ())
        assert got[label] == (_hail_module.__wrapped__, args), label
    assert not any("HAIL" not in label and "[" in label for label in got)


@pytest.mark.parametrize("mode", ["correct", "exact"])
def test_the_thompson_fork_column_variants_the_run_launches_are_warmed(monkeypatch, mode):
    monkeypatch.setattr(kernel_prewarm, "static_modules", lambda experiment: ("thompson_fork_unit",))
    monkeypatch.setattr(kernel_prewarm, "_inline_jobs", lambda modules: [])
    run = _thompson_run(28, mode, thompson_version="wrf_39_noaa")
    # a wrf_461 domain never launches the fork column: it adds no variant
    other = _thompson_run(28, mode)
    experiment = SimpleNamespace(domains=(SimpleNamespace(run=run), SimpleNamespace(run=other)))
    jobs = [job for job in kernel_prewarm.static_jobs(experiment)
            if job[0].startswith("thompson_fork_unit")]
    on = mode == "correct"
    assert {(job[0], job[2]) for job in jobs} == (
        {("thompson_fork_unit", ("thompson_fork_unit", False, False)),
         ("thompson_fork_unit[closure=1,lamc=1,rime=1]",
          ("thompson_fork_unit", True, True, True))}
        if on else {("thompson_fork_unit", ("thompson_fork_unit", False, False))})


@pytest.mark.parametrize("mode", ["correct", "exact"])
def test_the_mynn_surface_q2_land_cap_variant_the_run_launches_is_warmed(mode):
    """FQ10 compiles the MYNN surface unit with the Q2 land cap define (with
    FQ3's, both on in correct mode) where it is on (sf_sfclay_physics = 5)."""
    from woof import correct_mode
    from woof.config import RunConfig, validate_run_config
    run = validate_run_config(RunConfig(
        nx=8, ny=8, nz=12, dx=3000.0, dy=3000.0, ztop=12000.0, dt=10.0, run_seconds=60.0, moist=True,
        sf_sfclay_physics=5, bl_pbl_physics=5, **correct_mode.resolve(mode).settings))
    experiment = SimpleNamespace(domains=(SimpleNamespace(run=run),))
    labels = {job[0] for job in kernel_prewarm._variant_jobs(experiment, ("mynn_surface",))}
    on = mode == "correct"
    assert any("MYNN_SL_Q2_LAND_CAP=1" in label for label in labels) is on


@pytest.mark.parametrize("mode", ["correct", "exact"])
@pytest.mark.parametrize("cu, name, label", [
    (1, "kf", "kf[KF_CAPPED_DOWNDRAFT_RAIN_FLOOR=1]"),
    (11, "mskf", "mskf[GPUWM_MSKF_NO_AEROSOL=1,KF_CAPPED_DOWNDRAFT_RAIN_FLOOR=1,KF_CLOSED_HEAT=1]"),
])
def test_the_kf_rain_floor_variants_the_run_launches_are_warmed(monkeypatch, mode, cu, name, label):
    """FQ11 compiles kf.cu and mskf.cu with the capped-downdraft rain floor
    define where it is on, and only the unit the run launches."""
    from woof import correct_mode
    from woof.config import RunConfig, validate_run_config
    run = validate_run_config(RunConfig(
        nx=8, ny=8, nz=12, dx=3000.0, dy=3000.0, ztop=12000.0, dt=10.0, run_seconds=60.0, moist=True,
        cu_physics=cu, **correct_mode.resolve(mode).settings))
    monkeypatch.setattr(kernel_prewarm, "static_modules", lambda _experiment: (name,))
    monkeypatch.setattr(kernel_prewarm, "_inline_jobs", lambda _modules: [])
    monkeypatch.setattr(kernel_prewarm, "_variant_jobs", lambda *_args: [])
    labels = {job[0] for job in kernel_prewarm.static_jobs(
        SimpleNamespace(domains=(SimpleNamespace(run=run),)))}
    on = mode == "correct"
    assert labels == ({label} if on else {label.replace(",KF_CAPPED_DOWNDRAFT_RAIN_FLOOR=1", "")
                                          .replace(",KF_CLOSED_HEAT=1", "")
                                          .replace("[KF_CAPPED_DOWNDRAFT_RAIN_FLOOR=1]", "")})


def test_the_kf_rain_floor_tier_follows_each_trigger_units_domains(monkeypatch):
    """Every KF-eta domain advances W0AVG in the trigger-1 unit, so kf is
    warmed in each domain's tier; kf_trigger2 only in its own domains'."""
    from woof import correct_mode
    from woof.config import RunConfig, validate_run_config

    def run(trigger, mode):
        return validate_run_config(RunConfig(
            nx=8, ny=8, nz=12, dx=3000.0, dy=3000.0, ztop=12000.0, dt=10.0, run_seconds=60.0,
            moist=True, cu_physics=1, kfeta_trigger=trigger, **correct_mode.resolve(mode).settings))
    monkeypatch.setattr(kernel_prewarm, "static_modules", lambda _experiment: ("kf", "kf_trigger2"))
    monkeypatch.setattr(kernel_prewarm, "_inline_jobs", lambda _modules: [])
    monkeypatch.setattr(kernel_prewarm, "_variant_jobs", lambda *_args: [])
    experiment = SimpleNamespace(domains=(SimpleNamespace(run=run(1, "correct")),
                                          SimpleNamespace(run=run(2, "exact"))))
    jobs = {job[0]: job[2] for job in kernel_prewarm.static_jobs(experiment)}
    assert jobs == {"kf": (1, False), "kf[KF_CAPPED_DOWNDRAFT_RAIN_FLOOR=1]": (1, True, True),
                    "kf_trigger2": (2, False)}


@pytest.mark.parametrize("mode", ["correct", "exact"])
def test_the_kfcup_rain_floor_variant_the_run_launches_is_warmed(mode):
    """FQ11 compiles KF-CuP's column with the capped-downdraft rain floor
    define where it is on (cu_physics = 10)."""
    from woof import correct_mode
    from woof.config import RunConfig, validate_run_config
    run = validate_run_config(RunConfig(
        nx=8, ny=8, nz=12, dx=3000.0, dy=3000.0, ztop=12000.0, dt=10.0, run_seconds=60.0, moist=True,
        cu_physics=10, bl_pbl_physics=1, sf_sfclay_physics=1, **correct_mode.resolve(mode).settings))
    experiment = SimpleNamespace(domains=(SimpleNamespace(run=run),))
    labels = {job[0] for job in kernel_prewarm._variant_jobs(experiment, ("kfcup",))}
    assert ("kfcup[KF_CAPPED_DOWNDRAFT_RAIN_FLOOR=1]" in labels) is (mode == "correct")


def test_forecast_column_of_a_fire_run_drops_the_real_static_bundle():
    # A fire run's static bundle describes its real fine grid; the 16 x 16
    # column cannot match it, so FireCoupler refused the column ("SFIRE static
    # bundle grid/refinement differs from the atmospheric domain") and no
    # column kernel was warmed.  The column carries a synthetic bundle instead.
    from woof.config import RunConfig, validate_run_config
    from woof.warm_kernels import _synthetic_fire_static, forecast_column_config

    run = validate_run_config(RunConfig(
        nx=40, ny=32, nz=20, dx=100., dy=100., ztop=3000.,
        dt=0.5, run_seconds=10., output_interval_s=10., moist=True, ifire=2, sr_x=3, sr_y=3,
        fire_fuel_read=-1, fire_fuel_cat=3, fire_static="/not/staged/bundle.bin",
        fire_ignition_start_lon1=-120.5, fire_ignition_start_lat1=35.5,
        fire_ignition_radius1=30.))
    column = forecast_column_config(run)
    assert column.fire_static == "" and not column.fire_is_real_perim
    assert column.fire_num_ignitions == 0
    assert (column.sr_x, column.sr_y) == (3, 3) and column.ifire == 2
    assert column.fire_ignition_start_lon1 == column.fire_ignition_start_lat1 == 0.0
    assert _synthetic_fire_static(column)["fire_static_data"]["NFUEL_CAT"] == 3.0
    assert _synthetic_fire_static(replace_ifire(column)) == {}


def replace_ifire(cfg):
    from dataclasses import replace
    return replace(cfg, ifire=0)


def test_prewarm_column_steps_a_synthetic_fire_run(monkeypatch):
    # End to end: the run's staged bundle describes its own 40 x 32 fine grid.
    # Before, the column loaded it and FireCoupler raised on the grid mismatch.
    import numpy as np

    from woof.config import RunConfig, validate_run_config
    from woof.static import sfire as static_sfire
    from woof.warm_kernels import forecast_column_config, run_column

    run = validate_run_config(RunConfig(
        nx=40, ny=32, nz=12, dx=100., dy=100., ztop=3000.,
        dt=0.5, run_seconds=10., output_interval_s=10., moist=True, ifire=2,
        sr_x=3, sr_y=3, fire_fuel_read=-1, fire_fuel_cat=3,
        fire_static="/not/staged/bundle.bin",
        fire_ignition_radius1=30., fire_ignition_start_time1=0.))

    def bundle(*args, **kwargs):
        shape = (32 * 3, 40 * 3)
        return {"_METADATA": dict(sr_x=3, sr_y=3, fine_shape=list(shape),
                                  fine_dx_m=100. / 3, fine_dy_m=100. / 3,
                                  grid_spec={}),
                "NFUEL_CAT": np.full(shape, 3., np.float32),
                "ZSF": np.zeros(shape, np.float32)}

    monkeypatch.setattr(static_sfire, "load_fire_static", bundle)
    run_column(forecast_column_config(run))


@pytest.mark.parametrize("settings, unit, tier", [
    ({"h_mom_adv_order": 3}, "advection", (("GPUWM_HORDER", 3),)),
    ({"h_mom_adv_order": 0}, "advection", (("GPUWM_NO_HADV", 1),)),
    ({"scalar_adv_opt": 4}, "advection", (("GPUWM_WENO_SCALAR", 1),)),
    ({"scalar_adv_opt": 4}, "pd_advection", (("GPUWM_WENO_SCALAR", 1),)),
    ({"chem_sets": "tracer_test", "chem_adv_opt": 3}, "advection", (("GPUWM_WENO_SCALAR", 1),)),
    ({"chem_sets": "tracer_test", "chem_adv_opt": 4}, "pd_advection", (("GPUWM_WENO_SCALAR", 1),)),
    ({"tracer_opt": 2, "tracer_adv_opt": 3}, "advection", (("GPUWM_WENO_SCALAR", 1),)),
    ({"tracer_opt": 2, "tracer_adv_opt": 4}, "pd_advection", (("GPUWM_WENO_SCALAR", 1),)),
    ({"km_opt": 2, "tke_adv_opt": 3}, "advection", (("GPUWM_WENO_SCALAR", 1),)),
    ({"km_opt": 5, "tke_adv_opt": 4}, "pd_advection", (("GPUWM_WENO_SCALAR", 1),)),
])
def test_the_transport_kernels_of_a_chosen_order_are_in_the_static_plan(settings, unit, tier):
    """A plan that names another transport kernel than the run's leaves the first step to compile it."""
    run = SimpleNamespace(h_sca_adv_order=5, **settings)
    jobs = kernel_prewarm._variant_jobs(SimpleNamespace(domains=[SimpleNamespace(run=run)]), {"advection", "pd_advection"})
    assert (unit, tier) in {args[:2] for _label, _factory, args in jobs}


@pytest.mark.parametrize("settings", [
    {}, {"chem_adv_opt": 4}, {"tracer_adv_opt": 4}, {"km_opt": 4, "tke_adv_opt": 4}])
def test_an_array_the_run_does_not_carry_adds_no_transport_kernel(settings):
    """The option of an absent array launches nothing, so its kernel would be compiled for no step."""
    run = SimpleNamespace(h_sca_adv_order=5, **settings)
    jobs = kernel_prewarm._variant_jobs(SimpleNamespace(domains=[SimpleNamespace(run=run)]), {"advection", "pd_advection"})
    assert (("GPUWM_WENO_SCALAR", 1),) not in {args[1] for _label, _factory, args in jobs}


def test_the_child_compiles_what_the_forecast_of_its_configuration_loads(monkeypatch, tmp_path):
    """THE BREAKAGE THIS PREVENTS (Iowa at 3 km, HRRR recipe, 3.0.20, no ready-made kernels): the process ``woof go``
    starts beside its fetch compiled the ordinary MYNN and RUC units under a plan of another name; the forecast, which
    takes WOOF-ArWen+ at its door, compiled its own texts again in its first step."""
    from test_arwen_plus import CASE

    from woof import kernel_plan, numerics
    from woof.core import arwen_plus
    from woof.experiment import load_experiment

    config = tmp_path / "case.toml"
    config.write_text(CASE, encoding="utf-8")
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.setattr(numerics, "_mode", "fast")
    monkeypatch.setattr("woof.forecast_gpu.kernel_device_gap", lambda: None)
    monkeypatch.setattr(kernel_prewarm, "_report_pack", lambda: None)
    monkeypatch.setattr(kernel_plan, "default_tag_text", lambda argv=None: " ".join(arwen_plus.plan_words()))

    def seen(experiment):
        return (kernel_prewarm.plan_tag(experiment), arwen_plus.on("ARWEN_PLUS_LAND"),
                {args for _label, _factory, args in kernel_prewarm.static_jobs(experiment, columns=True)
                 if args[0] == "mynn_pbl"})

    # The forecast at its door ...
    monkeypatch.setenv("WOOF_FAST_DEFAULTS", "1")
    monkeypatch.setenv("WOOF_REGIONAL_FAST_LIBM", "1")          # off by default on Metal
    monkeypatch.delenv(arwen_plus.ENV, raising=False)
    experiment = load_experiment(config)
    with arwen_plus.environment_scope():
        arwen_plus.validate_experiment(experiment)
        forecast = seen(experiment)
    assert forecast[1] and any(("ARWEN_PLUS_MYNN", 1) in args[1] for args in forecast[2] if len(args) == 2)
    # ... and the process that compiles ahead of it.
    child = []
    monkeypatch.setattr(kernel_prewarm, "warm_static",
                        lambda exp, **_: child.append(seen(exp)) or {"errors": {}})
    with arwen_plus.environment_scope():
        assert arwen_plus.ENV not in __import__("os").environ
        assert kernel_prewarm.main([str(config)]) == 0
    assert child == [forecast]


def test_the_static_plan_names_the_texts_the_mynn_launcher_loads(monkeypatch):
    """In fast numerics the launcher compiles with MYNN_FAST_MATH (and ARWEN_PLUS_MYNN); the static plan named the units
    without either, so a cold first run compiled them for nothing and its own inside the first step."""
    from woof import numerics
    from woof.core import mynn_pbl_gpu

    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.setattr(numerics, "_mode", "fast")
    monkeypatch.setenv("WOOF_FAST_DEFAULTS", "1")
    monkeypatch.setenv("WOOF_REGIONAL_FAST_LIBM", "1")          # off by default on Metal
    loaded = []
    monkeypatch.setattr(mynn_pbl_gpu, "get_kernel_int_defines",
                        lambda module, func, defines, shape=None: loaded.append((module, tuple(defines))))
    mynn_pbl_gpu.mynn_pbl_kernel("mym_level2_columns", bl_mynn_version="gsd_41")
    assert ("MYNN_FAST_MATH", 1) in loaded[0][1]
    planned = {args for _label, _factory, args in kernel_prewarm.static_jobs(_hrrr_recipe_experiment())}
    assert loaded[0] in planned
