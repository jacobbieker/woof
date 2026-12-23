"""woof's forecast as WRFDA 4D-Var's nonlinear model (woof.da.var.nlmodel4d; 4D.6.A4).

Breakage this prevents:

- WRFDA's ``namelist.input`` reaching woof's importer with its DA groups or
  the real.exe keys it refuses, or an adiabatic lane (``diff_opt 0``,
  ``mp_physics 0``) imported as the forecast door refuses it rather than
  imported one way and run as WRF's;
- an outer loop's boundary increment (``FirstGuess.lbc_increment``, the
  window's table names) not reaching the forecast's first interval, added to
  the wrong table or side, or silently dropped;
- a slot first guess stamped at the wrong time;
- woof's forecast asked to run ``diff_opt 0``, or the window's own model
  asked for without the window.

The runs themselves are the CLI gates (tests/test_var_4dvar_cli.py,
``test_cli_l1_against_wrfda`` / ``test_cli_l0_against_wrfda``, pb).
"""

from __future__ import annotations

import dataclasses
import types

import numpy as np
import pytest

from woof.da.var import nlmodel4d as N

LANE = """&time_control
 run_hours = 6,
 history_interval = 360,
 io_form_auxhist7 = 2,
/
&wrfvar1
 var4d = .true.,
/
&wrfvar6
 max_ext_its = 2,
/
&domains
 time_step = 360,
/
&physics
 mp_physics = {mp},
 ra_lw_physics = {ra},
 mp_physics_ad = 99,
/
&dynamics
 diff_opt = {diff},
 km_opt = 4,
/
&radar_da
 radar_non_precip_opt = 1,
/
&perturbation
 trajectory_io = .true.,
/
"""


def test_namelist_drops_the_da_groups_and_keys():
    text = LANE.format(mp=3, ra=1, diff=1)
    assert N.lane_overrides(text) == {"diff_opt0": False, "mp_physics0": False}
    out = N.woof_namelist(text, N.lane_overrides(text))
    assert "wrfvar" not in out and "radar" not in out and "perturbation" not in out and "trajectory_io" not in out
    assert "mp_physics_ad" not in out and "io_form_auxhist7" not in out
    assert "history_interval=60," in out and "history_interval = 360" not in out
    assert "mp_physics = 3" in out and "diff_opt = 1" in out and "km_opt = 4" in out


def test_adiabatic_lane_imports_one_way_and_runs_as_wrf():
    text = LANE.format(mp=0, ra=0, diff=0)
    ov = N.lane_overrides(text)
    assert ov == {"diff_opt0": True, "mp_physics0": True}
    out = N.woof_namelist(text, ov)
    assert "diff_opt=1," in out and "km_opt=4," in out and "mp_physics=1," in out
    assert "diff_opt = 0" not in out and "mp_physics = 0" not in out

    @dataclasses.dataclass
    class Cfg:
        diff_opt: int = 1
        km_opt: int = 4
        khdif: float = 1.0
        kvdif: float = 1.0
        mp_physics: int = 1

    run = N.run_config(Cfg(), ov)
    assert (run.diff_opt, run.km_opt, run.khdif, run.kvdif, run.mp_physics) == (0, 1, 0.0, 0.0, 0)
    assert N.run_config(Cfg(), {"diff_opt0": False, "mp_physics0": False}) == Cfg()
    # radiation alone is physics: not the adiabatic lane
    assert N.lane_overrides(LANE.format(mp=0, ra=1, diff=1))["mp_physics0"] is False


def _bounds(nz=3, ny=4, nx=5, w=2):
    from woof.ingest.lateral_bc import BoundaryInterval, FieldBoundary, LateralBoundaries, SideBoundary

    def side(shape, v):
        return SideBoundary(np.full(shape, v), np.full(shape, -v))

    def field(v):
        return FieldBoundary(west=side((nz, ny, w), v), east=side((nz, ny, w), v + 1),
                             south=side((nz, w, nx), v + 2), north=side((nz, w, nx), v + 3))

    ivs = (BoundaryInterval(0.0, 3600.0, {"theta": field(10.0), "mu": field(20.0)}),
           BoundaryInterval(3600.0, 7200.0, {"theta": field(30.0), "mu": field(40.0)}))
    return LateralBoundaries(ivs, spec_bdy_width=w)


def test_boundary_increment_reaches_the_first_interval_only():
    b = _bounds()
    inc = {"lbc_theta_east": np.full((3, 4, 2), 0.5), "lbc_theta_east_t": np.full((3, 4, 2), -0.25),
           "lbc_mu_north": np.ones((3, 2, 5))}
    out = N.add_tables(b, inc)
    f = out.intervals[0].fields
    assert np.all(f["theta"].east.value == 11.5) and np.all(f["theta"].east.tendency == -11.25)
    assert np.all(f["theta"].west.value == 10.0) and np.all(f["mu"].north.value == 24.0)
    assert np.all(f["mu"].north.tendency == -23.0)
    assert out.intervals[1] is b.intervals[1]
    assert np.all(b.intervals[0].fields["theta"].east.value == 11.0)   # the input is not changed
    assert N.add_tables(b, {}) is b
    with pytest.raises(ValueError, match="tables the forecast does not have"):
        N.add_tables(b, {"lbc_qv_west": np.zeros((3, 4, 2))})
    with pytest.raises(ValueError, match=r"is \(3, 4, 3\), the forecast's table"):
        N.add_tables(b, {"lbc_theta_west": np.zeros((3, 4, 3))})


def test_boundary_increment_of_a_later_interval():
    """``<table>@<j>`` (a window over several intervals) goes to interval ``j``, in one call with the first's."""
    b = _bounds()
    out = N.add_tables(b, {"lbc_theta_east": np.full((3, 4, 2), 0.5), "lbc_mu_west_t@1": np.full((3, 4, 2), 2.0)})
    first, second = (iv.fields for iv in out.intervals)
    assert np.all(first["theta"].east.value == 11.5) and np.all(first["mu"].west.tendency == -20.0)
    assert np.all(second["mu"].west.tendency == -38.0) and np.all(second["mu"].west.value == 40.0)
    assert np.all(second["theta"].east.value == 31.0) and np.all(second["theta"].east.tendency == -31.0)
    with pytest.raises(ValueError, match="interval 2; the forecast has 2"):
        N.add_tables(b, {"lbc_mu_west_t@2": np.zeros((3, 4, 2))})


def test_window_intervals():
    b = _bounds()
    assert [N._window_intervals(b, s) for s in (1800.0, 3600.0, 3660.0, 7200.0)] == [1, 1, 2, 2]


def test_forecast_model_window_past_the_first_interval(tmp_path):
    """A 2 h window on two 1 h records: refused unless ``multi_interval``; past the last record, always."""
    def model(hours, **kw):
        return N.ForecastModel("fg", "bdy", LANE.format(mp=3, ra=1, diff=1), tmp_path, nslots=hours + 1,
                               steps_per_slot=10, time_step=360, **kw)
    b = _bounds()
    model(1)._check_intervals(b)
    with pytest.raises(NotImplementedError, match="--var4d-multi-interval"):
        model(2)._check_intervals(b)
    model(2, multi_interval=True)._check_intervals(b)
    with pytest.raises(ValueError, match="past the boundary file's last interval"):
        model(3, multi_interval=True)._check_intervals(b)


def test_slot_first_guess_is_stamped_and_transposed():
    from woof.da.var.analysis import FirstGuess

    nz, ny, nx = 2, 3, 4
    base = FirstGuess(path="fg", fields={"T": np.zeros((nx, ny, nz)), "MU": np.zeros((nx, ny)),
                                         "HGT": np.ones((nx, ny))}, attrs={}, times="2008-02-05_12:00:00")
    arrays = {w: np.zeros(1) for w in N.SLOT_FIELDS.values()}
    arrays["thp"] = np.arange(nz * ny * nx, dtype=np.float32).reshape(nz, ny, nx)
    arrays["mup"] = np.arange(ny * nx, dtype=np.float32).reshape(ny, nx)
    s = N._slot_firstguess(base, arrays, 3, 3 * 3600)
    assert s.times == "2008-02-05_15:00:00"
    assert s.fields["T"].dtype == np.float64 and s.fields["T"][1, 2, 1] == arrays["thp"][1, 2, 1]
    assert s.fields["MU"][3, 2] == arrays["mup"][2, 3] and s.fields["HGT"] is base.fields["HGT"]
    assert "U" not in s.fields   # only the first guess's own fields
    base.fields["QCLOUD"] = np.ones((nx, ny, nz))   # cloud_cv_options: the start's hydrometeors are slot 1's alone
    assert N._slot_firstguess(base, arrays, 0, 0).fields["QCLOUD"] is base.fields["QCLOUD"]
    assert "QCLOUD" not in N._slot_firstguess(base, arrays, 3, 3 * 3600).fields


def test_radar_slots_carry_the_models_own_rain():
    """Radar's slots: the start's own hydrometeors at slot 1, then the model's; none anywhere without rain."""
    from woof.da.var.analysis import FirstGuess

    shape = (4, 3, 2)
    base = FirstGuess(path="fg", fields={"QRAIN": np.ones(shape), "QICE": np.ones(shape), "T2": np.ones(shape[:2])},
                      attrs={}, times="2008-02-05_12:00:00")
    state = types.SimpleNamespace(qc=np.zeros(shape[::-1]), qr=np.arange(24.0, dtype=np.float32).reshape(shape[::-1]),
                                  physics=types.SimpleNamespace(fields={"t2": np.full(shape[1::-1], 280.0)}))
    arrays = {**{w: np.zeros(1) for w in N.SLOT_FIELDS.values()}, **N._slot_hydro(state)}
    first, later = (N._slot_firstguess(base, arrays, n, n * 3600, hydrometeors=True).fields for n in (0, 2))
    assert first["QRAIN"] is base.fields["QRAIN"] and first["T2"] is base.fields["T2"]
    assert later["QRAIN"][1, 2, 1] == state.qr[1, 2, 1] and later["T2"][0, 0] == 280.0 and "QICE" not in later
    dry = {k: v for k, v in arrays.items() if k != "qr"}
    assert not any("QRAIN" in N._slot_firstguess(base, dry, n, 0, hydrometeors=True).fields for n in (0, 2))


@pytest.mark.parametrize("mp_physics", [6, 0])
def test_window_rerun_starts_from_the_analysed_hydrometeors(monkeypatch, mp_physics):
    """Loop 2 puts the analysed cloud water in the window's start when the window has microphysics, and
    leaves the start's own where it has none."""
    import sys

    from woof.da.var.analysis import FirstGuess
    from woof.da.var.window4d import to_window

    nz, ny, nx = 2, 3, 4
    q = np.random.default_rng(1).random((nx, ny, nz))
    base = FirstGuess(path="fg", fields={"QCLOUD": q}, attrs={}, times="2008-02-05_12:00:00")
    shape = to_window(q).shape
    start = {"qc": np.zeros(shape), "mup": np.zeros(shape[1:]), "muts": np.zeros(shape[1:]),
             "mub2d": np.ones(shape[1:])}
    seen = {}

    class Stop(Exception):
        pass

    def forward(x0):
        seen.update(x0)
        raise Stop
    window = types.SimpleNamespace(_start=start, inputs=("qc", "mup", "muts"), mp_physics=mp_physics, forward=forward)
    me = types.SimpleNamespace(window=window, write=lambda text: None, nsteps=1, time_step=360, physics="wrfplus")
    monkeypatch.setitem(sys.modules, "cupy", np)
    with pytest.raises(Stop):
        N.ForecastModel._window_run(me, 2, base)
    np.testing.assert_array_equal(seen["qc"], to_window(q) if mp_physics else 0.0)
    assert not start["qc"].any()


def test_forecast_model_refusals(tmp_path):
    kw = dict(nslots=7, steps_per_slot=10, time_step=360)
    with pytest.raises(NotImplementedError, match="diff_opt = 0"):
        N.ForecastModel("fg", "bdy", LANE.format(mp=0, ra=0, diff=0), tmp_path, **kw)
    with pytest.raises(ValueError, match="needs window=True"):
        N.ForecastModel("fg", "bdy", LANE.format(mp=3, ra=1, diff=1), tmp_path, window=False,
                        nonlinear="window", **kw)
    with pytest.raises(ValueError, match="nonlinear must be"):
        N.ForecastModel("fg", "bdy", LANE.format(mp=3, ra=1, diff=1), tmp_path, nonlinear="wrf", **kw)
    with pytest.raises(ValueError, match="at least two slots"):
        N.ForecastModel("fg", "bdy", LANE.format(mp=3, ra=1, diff=1), tmp_path, nslots=1, steps_per_slot=10,
                        time_step=360)
    with pytest.raises(NotImplementedError, match="the window's own run does not measure"):
        N.ForecastModel("fg", "bdy", LANE.format(mp=3, ra=1, diff=1), tmp_path, nonlinear="window",
                        adaptive_step=True, **kw)
    m = N.ForecastModel("fg", "bdy", LANE.format(mp=0, ra=0, diff=0), tmp_path, nonlinear="window", **kw)
    assert m.nsteps == 60
    with pytest.raises(RuntimeError, match="before first"):
        m.window_model()


def test_the_clock_asked_for_is_the_namelists(tmp_path):
    def model(**kw):
        return N.ForecastModel("fg", "bdy", LANE.format(mp=3, ra=1, diff=1), tmp_path, nslots=7,
                               steps_per_slot=10, time_step=360, **kw)
    fixed, uneven = (types.SimpleNamespace(dt=360.0, use_adaptive_time_step=a) for a in (False, True))
    model()._check_clock(fixed)
    model(adaptive_step=True)._check_clock(uneven)
    with pytest.raises(ValueError, match="--var4d-adaptive-step"):
        model()._check_clock(uneven)
    with pytest.raises(ValueError, match="use_adaptive_time_step = .true."):
        model(adaptive_step=True)._check_clock(fixed)
    with pytest.raises(ValueError, match="time_step is 360.0 s, the window's 180 s"):
        N.ForecastModel("fg", "bdy", LANE.format(mp=3, ra=1, diff=1), tmp_path, nslots=7, steps_per_slot=20,
                        time_step=180)._check_clock(fixed)


def test_uneven_slots_must_be_the_observations():
    """``analyse`` with a model on its own steps: its slots' times are every ``var4d_bin``, and no digital filter."""
    from woof.da.var import analysis as A, fourd as f4
    from woof.da.var.jcdfi import JcDFI

    fg = [A.FirstGuess(path="fg", fields={"DN": np.ones(3)}, attrs={}, times=f"2008-02-05_{12 + n}:00:00") for n in range(3)]

    def check(seconds, **kw):
        model = types.SimpleNamespace(slot_steps=(0, 5, 9), slot_seconds=seconds, sps=1, tl=None, ad=None,
                                      tl_jcdfi=lambda *a: None)
        A._fgat_refusals(["o"] * 3, fg, fg[0], window_minutes=180, time_window=(fg[0].times, fg[2].times),
                         max_ext_its=1, radiances=(), xb_override=None, ensemble=None, hybrid=None,
                         var4d=f4.Var4D(model=model, var4d_bin=3600, time_step=360, **kw))
    check((0.0, 3600.0, 7200.0))
    with pytest.raises(ValueError, match="not every var4d_bin = 3600 s"):
        check((0.0, 1800.0, 3600.0))
    with pytest.raises(NotImplementedError, match="equal steps"):
        check((0.0, 3600.0, 7200.0), jcdfi=JcDFI(use=True))


def test_adaptive_steps_land_on_the_slots_and_repeat(monkeypatch):
    """:class:`AdaptiveSteps` on ``woof run``'s adaptive clock: the CFL chooses
    the steps, every slot is a step's end, and a rerun repeats the steps
    whatever its own CFL."""
    import dataclasses
    import types

    from woof.config import RunConfig
    from woof.core import dycore
    from woof.core.clock import DomainClock, DomainTicks

    cfg = RunConfig(nx=12, ny=12, nz=8, dx=1.0e4, dy=1.0e4, ztop=1.5e4, dt=40.0, run_seconds=600.0,
                    use_adaptive_time_step=True, starting_time_step=40, max_time_step=80, min_time_step=20,
                    radt=0.0, cudt_minutes=0.0)

    @dataclasses.dataclass
    class Domain:
        run: object
        grid_id: int = 1
        parent_time_step_ratio: int = 1

    monkeypatch.setattr(dycore, "enable_wrf_cfl_recording", lambda: None)
    box = {}

    def go(steps, cfl):
        clock = DomainClock(DomainTicks(1, 0, 1, 4000, np.float32(40), 360000, None, None, None, None, None, None,
                                        None, lbc_interval_ticks=2160000), 100, 60000)
        # a CFL that grows with the step it is measured on
        monkeypatch.setattr(dycore, "take_wrf_cfl", lambda gid: (0.0, cfl * box.get("dt", 0.0) / 40.0))
        steps.driver(Domain(cfg), cfg, types.SimpleNamespace(msfu=None, msfv=None, physics=None), clock)
        k, ends = 0, [0]
        while not steps.finished:
            run = steps.next(k)
            box["dt"] = float(run.dt)
            clock.prepare_step()
            clock.advance()
            k += 1
            steps.done(k)
            ends.append(clock.ticks)
        return ends

    steps = N.AdaptiveSteps(200, 4)
    first = go(steps, 0.7)
    dts = [float(c.dt) for c in steps.configs]
    assert first[-1] == 60000 and sum(dts) == pytest.approx(600.0) and len(set(dts)) > 1
    assert [first[k] for k in steps.slot_steps] == [0, 20000, 40000, 60000] and len(steps.cfls) == len(dts)
    assert all(c.time_step_sound >= 4 and c.time_step_sound % 2 == 0 for c in steps.configs)
    kept = (list(steps.configs), list(steps.slot_steps))
    steps.replay()
    assert go(steps, 5.0) == first and (steps.configs, steps.slot_steps) == kept
    other = N.AdaptiveSteps(200, 4)
    assert go(other, 5.0) != first       # what that CFL chooses on its own
