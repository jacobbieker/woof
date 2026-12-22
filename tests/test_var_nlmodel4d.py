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
&perturbation
 trajectory_io = .true.,
/
"""


def test_namelist_drops_the_da_groups_and_keys():
    text = LANE.format(mp=3, ra=1, diff=1)
    assert N.lane_overrides(text) == {"diff_opt0": False, "mp_physics0": False}
    out = N.woof_namelist(text, N.lane_overrides(text))
    assert "wrfvar" not in out and "perturbation" not in out and "trajectory_io" not in out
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
    m = N.ForecastModel("fg", "bdy", LANE.format(mp=0, ra=0, diff=0), tmp_path, nonlinear="window", **kw)
    assert m.nsteps == 60
    with pytest.raises(RuntimeError, match="before first"):
        m.window_model()
