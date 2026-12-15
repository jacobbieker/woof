"""Fire suppression (woof.core.sfire_suppression): plan contract, breach rules and idealised gates.

The gates drive the coupled model's own fire grid (``FireState``) with a uniform 5 m/s wind over tall grass
(Anderson 3) from a north-south ignition line: a control line across the head fire holds or breaches as its
rule says, a diagonal line holds, a fuel treatment stops or slows the fire, a burnout fires the fire side,
and a plan that has not started leaves every word of the WRF path unchanged.
"""
import json
import math

import numpy as np
import pytest

from conftest import requires_gpu
from woof.core import sfire_suppression as S

NX, NY, DX = 120, 60, 30.0
LINE_X = 1515.0                       # metres; node i = 53 (x = (i - 3 + 0.5) dx, halo 3)
STEPS, DT = 360, 5.0


def _plan(**line):
    return S.parse_plan({"line": [dict(line)]})


# ---------------------------------------------------------------------------------------- host contract

def test_wilson_probability_matches_published_coefficients():
    # logit = 1.36 + 0.00036 I - 0.99 w (0.38 with trees within 20 m).
    assert S.wilson_breach_probability(0.0, 0.0) == pytest.approx(1 / (1 + math.exp(-1.36)))
    assert S.wilson_breach_probability(1000.0, 2.0) == pytest.approx(1 / (1 + math.exp(-(1.36 + 0.36 - 1.98))))
    assert S.wilson_breach_probability(1000.0, 2.0, trees_within_20m=True) == pytest.approx(
        1 / (1 + math.exp(-(1.36 + 0.36 - 0.76))))


def test_wilson_threshold_is_the_intensity_where_probability_crosses():
    for width, trees, p in ((2.0, False, 0.5), (6.0, False, 0.3), (10.0, True, 0.7)):
        line = S.ControlLine("l", "road", ((0, 0), (1, 0)), width, breach_probability=p, trees_within_20m=trees)
        threshold = line.intensity_threshold()
        assert S.wilson_breach_probability(threshold, width, trees_within_20m=trees) == pytest.approx(p)


def test_kind_defaults_follow_suppression_interpretations():
    hand = _plan(kind="handline", points=[[0, 0], [0, 10]]).lines[0]
    dozer = _plan(kind="dozer", points=[[0, 0], [0, 10]]).lines[0]
    assert (hand.width_m, hand.breach, hand.intensity_threshold()) == (0.6, "intensity", 346.0)
    assert (dozer.width_m, dozer.breach, dozer.intensity_threshold()) == (4.0, "intensity", 1730.0)
    assert _plan(kind="road", points=[[0, 0], [0, 10]], breach="never").lines[0].intensity_threshold() == math.inf


@pytest.mark.parametrize("document, message", [
    ({"line": [{"points": [[0, 0]]}]}, "at least 2 points"),
    ({"line": [{"kind": "fuelbreak", "points": [[0, 0], [1, 1]]}]}, "needs width_m"),
    ({"line": [{"kind": "canal", "points": [[0, 0], [1, 1]]}]}, "kind must be"),
    ({"line": [{"points": [[0, 0], [1, 1]], "breach": "maybe"}]}, "breach must be"),
    ({"line": [{"points": [[0, 0], [1, 1]], "breach_probability": 1.0}]}, "strictly between"),
    ({"line": [{"points": [[0, 0], [1, 1]], "colour": "red"}]}, "unknown keys"),
    ({"treatment": [{"polygon": [[0, 0], [1, 0], [1, 1]], "fuel_cat": 0}]}, "fuel_cat"),
    ({"coordinates": "utm"}, "coordinates"),
    ({"schema": "other"}, "schema"),
    ({"drops": []}, "unknown keys"),
])
def test_plan_refusals_name_the_problem(document, message):
    with pytest.raises(ValueError, match=message):
        S.parse_plan(document)


def test_burnout_lines_sit_on_the_fire_side_and_are_timed_along_the_path():
    line = _plan(points=[[100, 0], [100, 300], [100, 600]], burnout=True, burnout_side="left",
                 burnout_offset_m=40, burnout_start_time=10, burnout_end_time=70).lines[0]
    lines = S.burnout_ignitions(line, min_radius_m=22.5)
    # Travelling north, left is west.
    assert [(l.start_x, l.end_x) for l in lines] == [(60.0, 60.0), (60.0, 60.0)]
    assert [(l.start_time, l.end_time) for l in lines] == [(10.0, 40.0), (40.0, 70.0)]
    assert all(l.radius == 22.5 for l in lines)


def test_exact_mode_refuses_a_plan():
    from types import SimpleNamespace
    with pytest.raises(ValueError, match="exact"):
        S.refuse_exact_mode(SimpleNamespace())          # no correction key on: exact
    from woof.config import RunConfig
    S.refuse_exact_mode(RunConfig(nx=10, ny=10, nz=10, dx=1000.0, dy=1000.0, ztop=20000.0, dt=6.0,
                                  run_seconds=60.0))    # the default correct mode admits it


def test_plan_file_loads_and_records_its_hash(tmp_path):
    path = tmp_path / "plan.toml"
    path.write_text('schema = "woof-fire-suppression-v1"\n[[line]]\nkind = "road"\npoints = [[0, 0], [0, 100]]\n')
    plan = S.load_plan(path)
    assert plan.lines[0].width_m == 6.0 and len(plan.source_sha256) == 64


def test_hex_go_refuses_suppression_like_every_fire_key():
    from woof.config import FIRE_RUN_FIELDS
    from woof.go_hex import _chem_reason
    assert "fire_suppression" in FIRE_RUN_FIELDS
    assert "SFIRE on hex" in _chem_reason("fire_suppression")


# ---------------------------------------------------------------------------------------- device gates

def _fire(plan=None, *, cat=3.0, ignite_x=450.0):
    import cupy as cp
    from dataclasses import replace
    from woof.core.sfire import FireOptions, FireState, registry_core_options
    from woof.core.sfire_core import IgnitionLine
    fuel = np.full((NY, NX), cat, np.float32)
    flat = np.zeros_like(fuel)
    # The registry options, without the boundary guard: the baseline head fire runs off the east edge.
    options = FireOptions(core=replace(registry_core_options(), boundary_guard=-1))
    state = FireState.from_static(fuel, flat, flat, flat, DX, DX, options=options,
                                  ignitions=[IgnitionLine(ignite_x, 450.0, ignite_x, 1350.0, 0., 0., 60., 1.0)])
    if plan is not None:
        state.attach_suppression(plan)
    wind = (cp.full(state.shape, 5.0, cp.float32), cp.zeros(state.shape, cp.float32))
    return state, wind


def _run(plan=None, steps=STEPS, **kw):
    import cupy as cp
    state, wind = _fire(plan, **kw)
    heat = 0.0
    for _ in range(steps):
        state.advance(DT, *wind)
        heat += float(state.data["fgrnhfx"].sum().item())
    return state, cp.asnumpy(state.data["lfn"]), heat


def _x():
    return (np.arange(NX) - 3 + 0.5) * DX


@pytest.fixture(scope="module")
def baseline():
    return _run()


@requires_gpu
def test_baseline_head_fire_crosses_the_line_position(baseline):
    _, lfn, _ = baseline
    assert (lfn < 0)[:, _x() > LINE_X + 300].any()


@requires_gpu
def test_line_across_head_fire_holds_and_cuts_heat_release(baseline):
    state, lfn, heat = _run(_plan(kind="road", points=[[LINE_X, 0], [LINE_X, 1800]], width_m=1.0, breach="never"))
    burnt = lfn < 0
    assert burnt[:, (_x() > LINE_X - 60) & (_x() < LINE_X)].any()     # the fire reached the line
    assert not burnt[:, _x() > LINE_X + 30].any()                      # and nothing beyond it burnt
    assert heat < 0.8 * baseline[2]
    assert state.suppression.summary(state.data)["breached_nodes"] == 0


@requires_gpu
def test_oblique_line_is_a_closed_wall():
    a, b = (1200.0, 0.0), (2100.0, 1800.0)
    _, lfn, _ = _run(_plan(kind="road", points=[list(a), list(b)], width_m=1.0, breach="never"))
    x, y = np.meshgrid(_x(), (np.arange(NY) - 3 + 0.5) * DX)
    side = (b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0])   # > 0 west of the line
    distance = np.abs(side) / math.hypot(b[0] - a[0], b[1] - a[1])
    burnt = lfn < 0
    assert burnt[(side > 0) & (distance < 60)].any()
    assert not burnt[(side < 0) & (distance > 30)].any()


@requires_gpu
@pytest.mark.parametrize("width, breaches", [(1.0, True), (2.0, False)])
def test_wilson_rule_breaches_a_narrow_break_and_holds_a_wider_one(baseline, width, breaches):
    # Tall grass at 5 m/s reaches ~346 kW/m; Wilson's 50 % width for that is 1.5 m.
    state, lfn, _ = _run(_plan(kind="road", points=[[LINE_X, 0], [LINE_X, 1800]], width_m=width))
    beyond = (lfn < 0)[:, _x() > LINE_X + 300].any()
    breached = state.suppression.summary(state.data)["breached_nodes"]
    assert beyond == breaches and (breached > 0) == breaches


@requires_gpu
@pytest.mark.parametrize("hold, breaches", [(250.0, True), (500.0, False)])
def test_intensity_rule_holds_below_its_limit(hold, breaches):
    state, lfn, _ = _run(_plan(kind="handline", points=[[LINE_X, 0], [LINE_X, 1800]], hold_intensity_kw_m=hold))
    assert (lfn < 0)[:, _x() > LINE_X + 300].any() == breaches


@requires_gpu
def test_line_built_after_the_fire_passed_changes_nothing_before_it(baseline):
    late = _plan(kind="road", points=[[LINE_X, 0], [LINE_X, 1800]], breach="never", start_time=STEPS * DT + 1)
    state, lfn, heat = _run(late)
    assert np.array_equal(lfn.view(np.uint32), baseline[1].view(np.uint32)) and heat == baseline[2]


@requires_gpu
def test_no_fuel_treatment_stops_and_fuel_swap_slows(baseline):
    strip = [[LINE_X, 0], [LINE_X + 300, 0], [LINE_X + 300, 1800], [LINE_X, 1800]]
    _, stopped, _ = _run(S.parse_plan({"treatment": [{"polygon": strip, "fuel_cat": 14}]}))
    assert not (stopped < 0)[:, _x() > LINE_X + 330].any()
    timber = [[LINE_X, 0], [4000, 0], [4000, 1800], [LINE_X, 1800]]
    _, slowed, _ = _run(S.parse_plan({"treatment": [{"polygon": timber, "fuel_cat": 8}]}))
    assert (slowed < 0).sum() < (baseline[1] < 0).sum()


@requires_gpu
def test_burnout_fires_the_fire_side_before_the_head_arrives():
    plan = _plan(kind="dozer", points=[[LINE_X, 0], [LINE_X, 1800]], breach="never", burnout=True,
                 burnout_side="left", burnout_offset_m=60, burnout_start_time=0, burnout_end_time=60)
    state, lfn, _ = _run(plan, steps=20)
    near = (_x() > LINE_X - 120) & (_x() < LINE_X)
    assert (lfn < 0)[:, near].any()
    assert not (lfn < 0)[:, _x() > LINE_X + 30].any()


@requires_gpu
def test_restart_continues_suppression_exactly():
    from woof.core.sfire import FireState
    plan = _plan(kind="road", points=[[LINE_X, 0], [LINE_X, 1800]], width_m=1.0)
    whole, wind = _fire(plan)
    half, _ = _fire(plan)
    for _ in range(STEPS // 2):
        whole.advance(DT, *wind)
        half.advance(DT, *wind)
    meta = half.metadata()
    assert meta["suppression"]["lines_active"] == [True]
    resumed = FireState.from_restart(half.arrays(), meta)
    resumed.attach_suppression(plan)
    resumed.suppression.restore(meta["suppression"])
    for _ in range(STEPS // 2):
        whole.advance(DT, *wind)
        resumed.advance(DT, *wind)
    for name in ("lfn", "tign", "supp_breach_t", "fgrnhfx"):
        a, b = (np.asarray(s.data[name].get() if hasattr(s.data[name], "get") else s.data[name])
                for s in (whole, resumed))
        assert np.array_equal(a.view(np.uint32), b.view(np.uint32)), name


@requires_gpu
def test_restart_refuses_a_different_plan_before_touching_state():
    from woof.core.sfire import FireState
    state, wind = _fire(_plan(kind="road", points=[[LINE_X, 0], [LINE_X, 1800]], width_m=1.0))
    state.advance(DT, *wind)
    meta = state.metadata()
    resumed = FireState.from_restart(state.arrays(), meta)
    resumed.attach_suppression(_plan(kind="road", points=[[LINE_X, 0], [LINE_X, 1800]], width_m=2.0))
    before = list(resumed.suppression.lines_active)
    with pytest.raises(ValueError, match="plan differs"):
        resumed.suppression.restore(meta["suppression"])
    assert resumed.suppression.lines_active == before
    # Reformatting the plan file does not change its identity.
    assert _plan(kind="road", points=[[0, 0], [0, 1]]).identity() == S.parse_plan(
        {"line": [{"kind": "road", "points": [[0, 0], [0, 1]]}]}, source_sha256="x" * 64).identity()


# ---------------------------------------------------------------------------------------- aerial drops

STRIP = [[LINE_X, 0], [LINE_X + 90, 0], [LINE_X + 90, 1800], [LINE_X, 1800]]


def _drop(**drop):
    return S.parse_plan({"drop": [{"polygon": STRIP, "time": 0.0, **drop}]})


def test_drop_coverage_from_gallons_over_the_footprint():
    # 1000 US gal over a 100 m x 20 m line footprint (plus round ends): gpc = gal / (area / 100 ft^2).
    drop = S.parse_plan({"drop": [{"agent": "retardant", "points": [[0, 0], [100, 0]], "width_m": 20.0,
                                   "gallons": 1000.0, "time": 0}]}).drops[0]
    area = 100 * 20 + math.pi * 100
    assert drop.footprint_m2() == pytest.approx(area)
    assert drop.coverage() == pytest.approx(1000.0 / (area / 9.290304))
    square = S.parse_plan({"drop": [{"agent": "water", "polygon": [[0, 0], [10, 0], [10, 10], [0, 10]],
                                     "coverage_gpc": 2.0, "time": 0}]}).drops[0]
    assert square.footprint_m2() == pytest.approx(100.0) and square.coverage() == 2.0
    assert (square.lifetime_s, square.interception) == (3600.0, 1.0)
    # 1 gpc of water is 0.4074 kg/m^2.
    assert S.KG_M2_PER_GPC == pytest.approx(0.40746, rel=1e-4)


def test_required_coverage_follows_the_drop_guide_table():
    import cupy as cp
    cats = cp.asarray(np.array([[1, 2, 4, 11, 14, 102, 165]], np.float32))
    assert cp.asnumpy(S.required_coverage(cats)).tolist() == [[1.0, 3.0, 6.0, 3.0, 0.0, 1.0, 4.0]]


@pytest.mark.parametrize("drop, message", [
    ({"agent": "slurry", "polygon": STRIP, "time": 0, "gallons": 1}, "agent must be"),
    ({"agent": "water", "time": 0, "gallons": 1}, "either points"),
    ({"agent": "water", "polygon": STRIP, "points": STRIP, "time": 0, "gallons": 1}, "either points"),
    ({"agent": "water", "polygon": STRIP, "time": 0}, "either gallons"),
    ({"agent": "water", "polygon": STRIP, "time": 0, "gallons": 1, "coverage_gpc": 1}, "either gallons"),
    ({"agent": "water", "points": [[0, 0], [1, 0]], "time": 0, "gallons": 1}, "width_m"),
    ({"agent": "retardant", "polygon": STRIP, "time": 0, "gallons": 1, "lifetime_s": 60}, "does not wear off"),
])
def test_drop_refusals_name_the_problem(drop, message):
    with pytest.raises(ValueError, match=message):
        S.parse_plan({"drop": [drop]})


@requires_gpu
def test_full_coverage_retardant_holds_a_grass_head_fire(baseline):
    # Tall grass needs 3 gpc; 4 gpc is full coverage, a barrier to 1730 kW/m (the head fire is ~346 kW/m).
    state, lfn, heat = _run(_drop(agent="retardant", coverage_gpc=4.0))
    burnt = lfn < 0
    assert burnt[:, (_x() > LINE_X - 60) & (_x() < LINE_X)].any()
    assert not burnt[:, _x() > LINE_X + 120].any()
    assert heat < 0.8 * baseline[2]


@requires_gpu
def test_breached_full_retardant_lets_the_fire_through(baseline):
    # A 100 kW/m hold limit is under the ~346 kW/m head fire: the barrier breaches and spread resumes.
    state, lfn, _ = _run(_drop(agent="retardant", coverage_gpc=4.0, hold_intensity_kw_m=100.0))
    assert state.suppression.summary(state.data)["breached_nodes"] > 0
    assert (lfn < 0)[:, _x() > LINE_X + 300].any()


@requires_gpu
def test_partial_retardant_slows_but_does_not_stop(baseline):
    # 1.5 of 3 gpc halves the spread rate inside the drop.
    _, lfn, _ = _run(_drop(agent="retardant", coverage_gpc=1.5))
    beyond = _x() > LINE_X + 300
    assert (lfn < 0)[:, beyond].any()
    assert (lfn < 0)[:, beyond].sum() < (baseline[1] < 0)[:, beyond].sum()


@requires_gpu
def test_water_drop_stops_the_head_while_wet_and_slows_it_as_it_dries(baseline):
    _, wet, _ = _run(_drop(agent="water", coverage_gpc=2.0))
    assert not (wet < 0)[:, _x() > LINE_X + 120].any()
    _, drying, _ = _run(_drop(agent="water", coverage_gpc=1.0, lifetime_s=120.0))
    beyond = _x() > LINE_X + 300
    assert (drying < 0)[:, beyond].any()
    assert (drying < 0)[:, beyond].sum() < (baseline[1] < 0)[:, beyond].sum()


@requires_gpu
def test_drop_after_the_run_changes_nothing(baseline):
    _, lfn, heat = _run(_drop(agent="water", coverage_gpc=2.0, time=STEPS * DT + 1))
    assert np.array_equal(lfn.view(np.uint32), baseline[1].view(np.uint32)) and heat == baseline[2]


@requires_gpu
def test_restart_continues_a_drying_drop_exactly():
    from woof.core.sfire import FireState
    plan = _drop(agent="water", coverage_gpc=1.0, lifetime_s=600.0)
    whole, wind = _fire(plan)
    half, _ = _fire(plan)
    split = 181                                   # mid refresh interval (5 s steps, 60 s refresh)
    for _ in range(split):
        whole.advance(DT, *wind)
        half.advance(DT, *wind)
    meta = half.metadata()
    resumed = FireState.from_restart(half.arrays(), meta)
    resumed.attach_suppression(plan)
    resumed.suppression.restore(meta["suppression"])
    for _ in range(STEPS - split):
        whole.advance(DT, *wind)
        resumed.advance(DT, *wind)
    for name in ("lfn", "tign", "supp_dfmc", "fgrnhfx", "fgrnqfx"):
        a, b = (np.asarray(s.data[name].get()) for s in (whole, resumed))
        assert np.array_equal(a.view(np.uint32), b.view(np.uint32)), name


# ---------------------------------------------------------------------------------------- line-building resources

FAR_X = 2415.0                        # a second line position the head reaches about 20 min in


def _resource(**row):
    return S.parse_plan({"resource": [dict(row)]})


def test_production_rates_follow_the_nwcg_tables():
    ch = S.production_rate_ch_h
    assert ch("crew_type1", 1) == 17.0 and ch("crew_type1", 3, method="indirect") == 9.5
    assert ch("crew_type2", 4) == 7.0 and ch("crew_type1", 12) == 7.0 and ch("crew_type2", 7) == 2.0
    assert ch("crew_type1", 102) == 17.0 and ch("crew_type1", 165) == 10.5    # Scott & Burgan by family
    assert ch("engine", 1, persons=3) == 24 and ch("engine", 8, persons=9) == 24
    # Dozers: middle of the range, by slope class and direction; nothing above 74 %.
    assert ch("dozer_type1", 3) == 92.5 and ch("dozer_type1", 3, slope_pct=30, uphill=False) == 120.0
    assert ch("dozer_type3", 4, slope_pct=60) == 0.0 and ch("dozer_type2", 1, slope_pct=80) == 0.0
    r = _resource(type="dozer_type1", points=[[0, 0], [100, 0]], count=2).resources[0]
    assert r.rate_m_s(3) == pytest.approx(2 * 92.5 * 20.1168 / 3600)
    assert (r.width_m, r.line().intensity_threshold(), r.pause_flame_m) == (4.0, 1730.0, 2.4)
    crew = _resource(type="crew_type2", points=[[0, 0], [1, 0]]).resources[0]
    assert (crew.width_m, crew.line().intensity_threshold(), crew.pause_flame_m) == (0.6, 346.0, 1.2)


def test_path_helpers_walk_the_line_in_metres():
    pts = ((0.0, 0.0), (100.0, 0.0), (100.0, 50.0))
    assert S.path_length_m(pts) == 150.0
    assert S.path_at(pts, 120.0) == ((100.0, 20.0), (0.0, 1.0))
    assert S.sub_path(pts, 50.0, 130.0) == ((50.0, 0.0), (100.0, 0.0), (100.0, 30.0))
    assert S.path_at(pts, 1e9)[0] == (100.0, 50.0)


@pytest.mark.parametrize("row, message", [
    ({"type": "airtanker", "points": [[0, 0], [1, 0]]}, "type must be"),
    ({"type": "engine", "points": [[0, 0], [1, 0]], "persons": 0}, "whole number"),
    ({"type": "crew_type1", "points": [[0, 0], [1, 0]], "method": "parallel"}, "direct or indirect"),
    ({"type": "crew_type1", "points": [[0, 0]]}, "at least 2 points"),
])
def test_resource_refusals_name_the_problem(row, message):
    with pytest.raises(ValueError, match=message):
        S.parse_plan({"resource": [row]})


@requires_gpu
def test_resource_pauses_under_long_flames_and_stops_when_overrun():
    import cupy as cp
    state, _ = _fire(_resource(type="crew_type1", points=[[FAR_X, 0], [FAR_X, 1800]]))
    supp, d = state.suppression, state.data
    d["flame_length"][...] = cp.float32(2.0)                  # above a crew's 1.2 m
    for t in (0.0, 60.0, 120.0):
        supp.activate(state, t)
    assert supp.resources_state[0]["status"] == "paused" and supp.resources_state[0]["built_m"] == 0.0
    d["flame_length"][...] = cp.float32(0.0)
    supp.activate(state, 180.0)
    st = supp.resources_state[0]
    assert st["status"] == "building" and st["built_m"] == pytest.approx(17.0 * 20.1168 / 60)
    d["lfn"][...] = cp.float32(-1.0)                          # the fire burnt over the head
    supp.activate(state, 240.0)
    assert supp.resources_state[0]["status"] == "overrun"


@requires_gpu
def test_dozer_stalls_on_a_slope_it_cannot_work_and_arrival_time_is_credited():
    import cupy as cp
    state, _ = _fire(_resource(type="dozer_type1", arrive=30.0, points=[[FAR_X, 0], [FAR_X, 1800]]))
    supp, d = state.suppression, state.data
    supp.activate(state, 45.0)                                # 15 s after arrival
    st = supp.resources_state[0]
    assert st["status"] == "building" and st["built_m"] == pytest.approx(15.0 * 92.5 * 20.1168 / 3600)
    d["dzdyf"][...] = cp.float32(0.8)                         # an 80 % grade along the path
    supp.activate(state, 105.0)
    assert supp.resources_state[0]["status"] == "stalled" and supp.resources_state[0]["end_time"] == 105.0
    built = supp.resources_state[0]["built_m"]
    supp.activate(state, 400.0)
    assert supp.resources_state[0]["built_m"] == built


@requires_gpu
def test_progressive_line_finished_in_time_holds_the_head(baseline):
    state, lfn, _ = _run(_resource(type="dozer_type1", count=4, points=[[FAR_X, 0], [FAR_X, 1800]]))
    assert state.suppression.resources_state[0]["status"] == "done"
    assert (baseline[1] < 0)[:, _x() > FAR_X + 30].any()
    assert not (lfn < 0)[:, _x() > FAR_X + 30].any()


@requires_gpu
def test_late_progressive_line_contains_the_flank_it_reached():
    # One dozer arriving at 5 min builds north from y = 0 and is overrun by the head: the fire is held where
    # the line was built and runs past its open end.
    state, lfn, _ = _run(_resource(type="dozer_type1", arrive=300.0, points=[[FAR_X, 0], [FAR_X, 1800]]))
    st = state.suppression.resources_state[0]
    assert st["status"] == "overrun" and 200.0 < st["built_m"] < 1500.0
    y = (np.arange(NY) - 3 + 0.5) * DX
    beyond = (lfn < 0)[:, _x() > FAR_X + 30]
    assert not beyond[y < st["built_m"] - 60].any()          # fire wraps round the open end by a cell or two
    assert beyond[y > st["built_m"] + 30].any()


@requires_gpu
def test_resource_arriving_after_the_run_changes_nothing(baseline):
    _, lfn, heat = _run(_resource(type="dozer_type1", arrive=STEPS * DT + 1, points=[[FAR_X, 0], [FAR_X, 1800]]))
    assert np.array_equal(lfn.view(np.uint32), baseline[1].view(np.uint32)) and heat == baseline[2]


@requires_gpu
def test_restart_continues_line_building_exactly():
    from woof.core.sfire import FireState
    plan = _resource(type="dozer_type1", arrive=300.0, points=[[FAR_X, 0], [FAR_X, 1800]])
    whole, wind = _fire(plan)
    half, _ = _fire(plan)
    split = 181
    for _ in range(split):
        whole.advance(DT, *wind)
        half.advance(DT, *wind)
    meta = half.metadata()
    assert meta["suppression"]["resources"][0]["status"] == "building"
    resumed = FireState.from_restart(half.arrays(), meta)
    resumed.attach_suppression(plan)
    resumed.suppression.restore(meta["suppression"])
    for _ in range(STEPS - split):
        whole.advance(DT, *wind)
        resumed.advance(DT, *wind)
    assert whole.suppression.resources_state == resumed.suppression.resources_state
    for name in ("lfn", "tign", "supp_barrier", "fgrnhfx"):
        a, b = (np.asarray(s.data[name].get()) for s in (whole, resumed))
        assert np.array_equal(a.view(np.uint32), b.view(np.uint32)), name


@requires_gpu
def test_restart_matches_when_the_model_refreshes_its_parameters_on_the_first_step():
    # The model's own fuel parameters change (new fmc_g) on the first step after the restart, inside the
    # 60 s overlay interval: both runs must refresh the wetted parameters at that step.
    import cupy as cp
    from woof.core.sfire import FireState
    plan = _drop(agent="water", coverage_gpc=1.0, lifetime_s=600.0)
    whole, wind = _fire(plan)
    half, _ = _fire(plan)
    split = 181
    for _ in range(split):
        whole.advance(DT, *wind)
        half.advance(DT, *wind)
    meta = half.metadata()
    resumed = FireState.from_restart(half.arrays(), meta)
    resumed.attach_suppression(plan)
    resumed.suppression.restore(meta["suppression"], resumed.data)
    drier = cp.full(whole.shape, 0.04, cp.float32)
    whole.advance(DT, *wind, fmc_g=drier)
    resumed.advance(DT, *wind, fmc_g=drier)
    for _ in range(STEPS - split - 1):
        whole.advance(DT, *wind)
        resumed.advance(DT, *wind)
    for name in ("lfn", "tign", "supp_fmc_ref", "fgrnhfx"):
        a, b = (np.asarray(s.data[name].get()) for s in (whole, resumed))
        assert np.array_equal(a.view(np.uint32), b.view(np.uint32)), name


def test_a_retardant_plan_identity_is_strict_json():
    plan = _drop(agent="retardant", coverage_gpc=4.0)
    json.dumps(plan.identity(), allow_nan=False)
    assert plan.identity()["drops"][0]["lifetime_s"] == "inf"
