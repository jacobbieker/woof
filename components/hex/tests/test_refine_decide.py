"""The in-run refinement policy (hex AMR C6): where it refines, releases, follows and merges, and what it records."""

import json
import math

import numpy as np
import pytest

from woof.hex import nest_triggers as nt
from woof.hex import refine_amr, refine_live
from woof.hex.refine_amr import AmrRefusal
from woof.hex.refine_decide import AmrPolicy, release_threshold

LOOK = 900.0


def table(**changes):
    raw = dict(dx_min_km=3.0, max_cells=1000, patch=dict(dx_km=3.0, size_km=1000.0), margin_km=100.0, follow_km=150.0,
               cadence_s=LOOK, sustain_looks=2, release_sustain_looks=2, min_dwell_s=1800.0, cooldown_s=3600.0,
               area=dict(box=dict(south=-60, north=60, west=-179, east=179)), when=[dict(all=[dict(field="refl", op=">=", value=40.0, object_km2=400.0)])])
    return refine_amr.resolve(dict(raw, **changes))


def record(*objects, value=None, least=400.0):
    """One block's look row holding ``objects`` (lat, lon, km2), biggest first."""

    row = np.zeros(nt.RECORD_WIDTH)
    objects = sorted(objects, key=lambda o: -o[2])
    biggest = objects[0][2] if objects else 0.0
    row[:3] = float(biggest >= least), 0.0 if value is None else value, biggest
    for k, (lat, lon, km2) in enumerate(objects):
        a, b = math.radians(lat), math.radians(lon)
        row[nt.RECORD_HEAD + 4 * k: nt.RECORD_HEAD + 4 * k + 4] = [
            math.cos(a) * math.cos(b), math.cos(a) * math.sin(b), math.sin(a), km2]
    return row[None]


class Run:
    def __init__(self, cells=lambda live: 100 * len(live), zone_km=200.0, **changes):
        self.policy = AmrPolicy(table(**changes), zone_km=zone_km, cells=cells)
        self.t = 0.0

    def look(self, *objects, inside=None):
        self.t += LOOK
        live = [p["shape"] for p in self.policy.state["patches"]]

        def covered(o, p):
            return nt._great_circle_km(o[0], o[1], p["centre_lat"], p["centre_lon"]) < 0.5 * p["size_km"]

        self.policy = AmrPolicy(self.policy.table, zone_km=self.policy.zone_km, cells=self.policy.cells,
                                state=json.loads(json.dumps(self.policy.state)))   # as a resumed run would
        return self.policy.consider(
            outside=record(*[o for o in objects if not any(covered(o, p) for p in live)]), everywhere=record(*objects),
            inside={p["id"]: record(*[o for o in objects if covered(o, p)]) for p in live}, t_s=self.t)


def test_a_storm_gets_a_patch_once_it_has_lasted_and_loses_it_once_it_is_gone():
    run = Run()
    assert run.look((35.0, -98.0, 900.0))[0] is None
    change, look = run.look((35.0, -98.0, 900.0))
    assert (change["kind"], change["remove"], change["add"][0]["id"]) == ("refine", [], "p1")
    assert (change["add"][0]["centre_lat"], change["add"][0]["size_km"]) == (pytest.approx(35.0, abs=1e-3), 1000.0)
    assert look["policy"] == dict(decision="refine", why=[], live=["p1"])
    # 300 km2 is under the refine threshold and over 0.6 of it: the patch stays, whatever the time
    for _ in range(5):
        assert run.look((35.0, -98.0, 300.0))[0] is None
    assert run.look()[0] is None
    change, look = run.look()
    assert (change["kind"], change["remove"], change["add"]) == ("release", ["p1"], [])
    # cooling down: the same place is refused, another is not
    both = (35.0, -98.0, 900.0), (-20.0, 40.0, 500.0)
    run.look((35.0, -98.0, 900.0))
    change, look = run.look(*both)   # the second storm has not lasted yet
    assert change is None and look["policy"]["why"] == ["cooldown_s"]
    assert run.look(*both)[0]["add"][0]["centre_lat"] == pytest.approx(-20, abs=1e-3)


def test_a_new_patch_outlives_a_quiet_spell_shorter_than_its_dwell():
    run = Run(min_dwell_s=4 * LOOK)
    run.look((35.0, -98.0, 900.0)), run.look((35.0, -98.0, 900.0))
    looks = [run.look() for _ in range(4)]
    assert [None if c is None else c["kind"] for c, _ in looks] == [None, None, None, "release"]
    assert looks[1][1]["candidates"][-1]["verdict"] == "min_dwell_s"


def test_a_moving_storm_takes_its_patch_along_ahead_of_it():
    run = Run()
    lon = -98.0
    run.look((35.0, lon, 900.0)), run.look((35.0, lon, 900.0))
    for _ in range(12):
        lon += 0.25   # 23 km a look, 25 m/s
        change, _ = run.look((35.0, lon, 900.0))
        if change is not None:
            break
    assert (change["kind"], change["remove"], change["add"][0]["id"]) == ("follow_move", ["p1"], "p2")
    assert nt._great_circle_km(35, -98, 35, lon) > 150 and change["add"][0]["centre_lon"] > lon + 0.1
    assert run.policy.state["patches"][0]["born_s"] == 2 * LOOK
    still = Run(follow=False)
    still.look((35.0, -98.0, 900.0)), still.look((35.0, -98.0, 900.0))
    assert all(still.look((35.0, -98.0 + 0.25 * k, 900.0))[0] is None for k in range(1, 10))


def test_patches_whose_zones_touch_become_one_that_holds_both():
    run = Run()
    run.look((0.0, 0.0, 900.0)), run.look((0.0, 0.0, 900.0))
    run.look((0.0, 0.0, 900.0), (0.0, 10.0, 800.0))
    change, _ = run.look((0.0, 0.0, 900.0), (0.0, 10.0, 800.0))
    assert (change["kind"], change["remove"]) == ("split_merge", ["p1"])
    one, apart = change["add"][0], float(nt._great_circle_km(0, 0, 0, 10))
    assert one["size_km"] == pytest.approx(1000 + apart) and one["centre_lon"] == pytest.approx(5.0, abs=1e-3)
    run = Run()
    for _ in range(4):   # far north, where a flat map would leave part of one outside
        change, _ = run.look((58.0, 0.0, 900.0), *([(58.0, 18.0, 800.0)] if run.policy.state["patches"] else []))
    one = change["add"][0]
    assert all(float(nt._great_circle_km(58, lon, one["centre_lat"], one["centre_lon"])) + 500 <= 0.5 * one["size_km"] + 0.1
               for lon in (0, 18))
    far = Run()
    far.look((0.0, 0.0, 900.0)), far.look((0.0, 0.0, 900.0))
    far.look((0.0, 0.0, 900.0), (0.0, 12.0, 800.0))
    assert far.look((0.0, 0.0, 900.0), (0.0, 12.0, 800.0))[0]["kind"] == "refine"


@pytest.mark.parametrize("words, why", [(dict(max_patches=1), "max_patches 1"), (dict(cells=lambda live: 600 * len(live)),
                                                                               "max_cells: 1200 of 1000")])
def test_a_patch_past_the_budget_is_not_made_and_the_look_says_why(words, why):
    run = Run(**words)
    run.look((0.0, 0.0, 900.0)), run.look((0.0, 0.0, 900.0))
    for _ in range(3):
        change, look = run.look((0.0, 0.0, 900.0), (0.0, 90.0, 800.0))
    assert change is None and look["policy"]["why"] == [why] and look["policy"]["live"] == ["p1"]


def test_the_record_holds_both_sides_of_the_crossing_and_the_near_misses():
    run = Run(sustain_looks=1)
    _, miss = run.look((35.0, -98.0, 380.0))
    assert [(r["rule"], r["value"], r["threshold"]) for r in miss["near_miss"]] == [("refine", 380.0, 400.0)]
    assert miss["near_miss"][0]["margin"] == pytest.approx(-0.05)
    change, look = run.look((35.0, -98.0, 900.0))
    before, after = change["crossing"]["before"], change["crossing"]["after"]
    assert (before["t_s"], before["indicators"][0]["value"]) == (LOOK, 380.0)
    assert (after["t_s"], after["indicators"][0]["value"]) == (2 * LOOK, 900.0) and look["near_miss"] == []
    json.dumps([change, look], allow_nan=False)


def test_a_patch_over_two_storms_chases_neither_and_splits_when_they_part():
    run, west, east = Run(), (0.0, 0.0, 900.0), (0.0, 8.0, 800.0)
    kinds = [None if c is None else c["kind"] for c in (run.look(west, east)[0] for _ in range(20))]
    assert [k for k in kinds if k] == ["refine", "split_merge"]
    (one,), lon = run.policy.state["patches"], 8.0
    assert sorted(p["object"]["lon"] for p in one["parts"]) == [pytest.approx(0.0, abs=1e-6), pytest.approx(8.0)]
    changes = []
    for _ in range(30):   # the eastern storm leaves at 25 m/s
        lon += 0.2
        changes += [run.look(west, (0.0, lon, 800.0))[0]]
    changes = [c for c in changes if c is not None]
    assert changes[0]["remove"] == [one["id"]] and changes[0]["add"][0]["size_km"] > one["shape"]["size_km"]
    split = next(c for c in changes if len(c["add"]) == 2)
    assert split["kind"] == "split_merge" and [p["size_km"] for p in split["add"]] == [1000.0, 1000.0]
    assert sorted(len(p["parts"]) for p in run.policy.state["patches"]) == [1, 1]
    # what is left over the western storm no longer moves
    assert next(p for p in run.policy.state["patches"] if p["parts"][0]["object"]["lon"] < 1)["shape"]["centre_lon"] == \
        pytest.approx(0.0, abs=1e-3)


def test_a_part_whose_storm_is_gone_is_dropped_when_the_patch_next_moves():
    run, lon = Run(min_dwell_s=0.0), 10.0
    for _ in range(4):
        run.look((0.0, 0.0, 900.0), (0.0, lon, 800.0))
    assert len(run.policy.state["patches"][0]["parts"]) == 2
    for _ in range(12):
        lon += 0.25
        change, _ = run.look((0.0, lon, 800.0))
        if change is not None:
            break
    assert change["kind"] == "follow_move" and change["add"][0]["size_km"] == 1000.0
    assert change["add"][0]["centre_lon"] == pytest.approx(lon, abs=0.5)


def test_a_change_that_does_not_fit_does_not_hold_up_one_that_does():
    # over 1500 km a patch costs too much: the first storm's own size asks for one
    cost = lambda live: 2000 if any(p["size_km"] > 1500 for p in live) else 100
    run = Run(cells=cost)
    for _ in range(2):
        change, look = run.look((0.0, 0.0, 2.0e6), (0.0, 90.0, 800.0))
    assert change["kind"] == "refine" and change["decision"]["object"]["lon"] == pytest.approx(90.0)
    # a follow that the generator refused, or that is over the budget, leaves a new storm its patch
    for refused in (True, False):
        run, lon = Run(cells=lambda live: 100 * len(live)), 0.0
        run.look((0.0, lon, 900.0)), run.look((0.0, lon, 900.0))
        if refused:
            run.policy.state["cooled"].append(dict(lat=0.0, lon=0.0, radius_km=2000.0, until_s=1e9, refused=True))
        else:
            run.policy.table["follow_km"], at = 150.0, run.policy
            at.cells = lambda live: 2000 if any(1 < p["centre_lon"] < 80 for p in live) else 100
        changes = []
        for _ in range(12):
            lon += 0.25
            changes.append(run.look((0.0, lon, 900.0), (0.0, 90.0, 800.0))[0])
        kinds = [c["kind"] for c in changes if c is not None]
        assert kinds == ["refine"] and run.policy.state["patches"][0]["id"] == "p1"


class Field:
    """The policy on a real look at a 0.25 degree map, each change live one look after it was decided."""

    def __init__(self, **changes):
        self.lat, self.lon = (x.ravel() for x in np.meshgrid(np.arange(20, 50, 0.25), np.arange(-120, -70, 0.25),
                                                             indexing="ij"))
        a, b = np.radians(self.lat), np.radians(self.lon)
        ids = np.arange(a.size).reshape(120, 200)
        near = -np.ones((a.size, 4), int)
        near[ids[1:], 0], near[ids[:-1], 1] = ids[:-1], ids[1:]
        near[ids[:, 1:], 2], near[ids[:, :-1], 3] = ids[:, :-1], ids[:, 1:]
        self.geometry = nt.AreaGeometry(cells=np.arange(a.size), area_km2=(0.25 * 111.2) ** 2 * np.cos(a), neighbours=near,
                                        xyz=np.stack([np.cos(a) * np.cos(b), np.cos(a) * np.sin(b), np.sin(a)], 1))
        self.table = table(patch=dict(dx_km=3.0, size_km=600.0), max_cells=10 ** 9, **changes)
        self.policy = AmrPolicy(self.table, zone_km=120.0, cells=len)
        self.look = refine_live.PatchEvaluator(self.table, self.geometry, nt.load_field_table())
        self.k = 0

    def run(self, looks, *storms):
        """``storms``: (lat, lon, east-west km, north-south km, m/s east)."""

        kinds = []
        for _ in range(looks):
            self.k += 1
            if kinds and kinds[-1]:
                kinds.append(None)   # the adapt's own frame
                continue
            t_s, values = 900.0 * self.k, np.zeros(self.lat.size)
            for lat, lon, wide, tall, speed in storms:
                x = (self.lon - lon) * 111.2 * math.cos(math.radians(lat)) - speed * t_s / 1000.0
                values[(2 * x / wide) ** 2 + (2 * 111.2 * (self.lat - lat) / tall) ** 2 <= 1] = 50.0
            arrays = {source: values[None] for source in self.look.needed_sources()}
            live = [p["shape"] for p in self.policy.state["patches"]]
            marks = refine_live.footprints(live)
            everywhere = self.look._record(arrays)
            inside = {}
            for shape, mark in zip(live, marks):
                within = np.where(self.look.covered([mark]), values, 0.0)
                inside[shape["id"]] = self.look._record({source: within[None] for source in arrays})
            change, self.row = self.policy.consider(outside=self.look._record(arrays, marks), everywhere=everywhere,
                                                    inside=inside, t_s=t_s)
            kinds.append(change and change["kind"])
        self.values = values
        return [k for k in kinds if k]

    def bare(self):
        return self.values[~self.look.covered(refine_live.footprints([p["shape"] for p in self.policy.state["patches"]]))]


@pytest.mark.parametrize("wide", [800, 1200, 1500, 2000])
def test_a_line_longer_than_its_patch_is_covered_once_and_then_left_alone(wide):
    case = Field()
    first = case.run(40, (35.0, -95.0, wide, 60, 0.0))
    assert first[0] == "refine" and len(first) <= 6 and case.bare().max() == 0.0
    assert case.run(80, (35.0, -95.0, wide, 60, 0.0)) == []


def test_a_long_line_that_moves_takes_all_of_its_patch_along():
    case, line = Field(), (35.0, -105.0, 800, 60, 10.0)
    case.run(20, line)
    size = max(p["shape"]["size_km"] for p in case.policy.state["patches"])
    kinds = case.run(60, line)   # 540 km on
    assert 1 <= len(kinds) <= 5 and set(kinds) <= {"follow_move", "split_merge"} and case.bare().max() == 0.0
    assert max(p["shape"]["size_km"] for p in case.policy.state["patches"]) <= 1.2 * size


def test_a_look_outside_the_patches_reports_the_field_there():
    case = Field()
    case.run(6, (35.0, -95.0, 200, 200, 0.0))
    values = np.where(np.abs(case.lat - 35.0) < 1, 50.0, 0.0) * (np.abs(case.lon + 95.0) < 1) + 7.0
    arrays = {source: values[None] for source in case.look.needed_sources()}
    marks = refine_live.footprints([p["shape"] for p in case.policy.state["patches"]])
    whole, outside = case.look._record(arrays)[0], case.look._record(arrays, marks)[0]
    assert (whole[1], outside[1], outside[nt.RECORD_MIN], outside[0]) == (57.0, 7.0, 7.0, 0.0)


def test_each_storm_has_to_last_and_gets_its_own_crossing():
    run = Run(sustain_looks=3, cells=lambda live: 2000 if any(p["size_km"] > 1500 for p in live) else 100)
    big, new = (0.0, 0.0, 2.0e6), (0.0, 90.0, 800.0)   # the big one's patch never fits
    for _ in range(5):
        assert run.look(big)[0] is None
    assert run.look(big, new)[0] is None and run.look(big, new)[0] is None
    change, _ = run.look(big, new)
    assert change["decision"]["object"]["lon"] == pytest.approx(90.0)
    assert [change["crossing"][side]["look_index"] for side in ("before", "after")] == [4, 5]
    assert change["crossing"]["after"]["object"]["lon"] == pytest.approx(90.0)
    before, after = (change["crossing"][side]["indicators"][0] for side in ("before", "after"))
    assert (before["value"], before["held"], before["block_value"]) == (None, False, 2.0e6)
    assert (after["value"], after["margin"]) == (pytest.approx(800.0), pytest.approx(1.0))


def test_a_change_taken_back_leaves_the_look_that_decided_it():
    run, a, b = Run(max_patches=4), (0.0, 0.0, 900.0), (0.0, 90.0, 800.0)
    run.look(a)
    assert run.look(a, b)[0]["add"][0]["id"] == "p1"
    run.policy.undo()
    assert run.policy.state["patches"] == [] and run.policy.state["looks"] == 2
    run.policy.state["cooled"].append(dict(lat=0.0, lon=0.0, radius_km=500.0, until_s=1e9, refused=True))
    change, _ = run.look(a, b)
    assert change["add"][0]["id"] == "p2" and change["decision"]["object"]["lon"] == pytest.approx(90.0)
    assert [change["crossing"][side]["look_index"] for side in ("before", "after")] == [0, 1]


def test_a_storm_past_the_looks_list_is_a_whole_one():
    case = Field()
    many = [(42.0 + 3 * (k // 4), -118.0 + 10.0 * (k % 4), 170, 170, 0.0) for k in range(8)]
    case.run(40, *many, (23.0, -90.0, 110, 110, 0.0))
    parts = [q for p in case.policy.state["patches"] for q in p["parts"]]
    (small,) = [q for q in parts if q["shape"]["centre_lat"] < 30]
    assert small["anchor"] is None and small["object"]["lat"] == pytest.approx(23.0, abs=0.2)


def test_the_crossing_brackets_the_threshold_not_the_look_that_decided():
    run = Run(sustain_looks=3)
    run.look((35.0, -98.0, 380.0))
    for _ in range(3):
        change, _ = run.look((35.0, -98.0, 900.0))
    values = [change["crossing"][side]["indicators"][0]["value"] for side in ("before", "after")]
    assert values == [380.0, 900.0] and change["crossing"]["after"]["look_index"] == 1
    assert change["decision"]["look_index"] == 3
    release = [run.look(*((35.0, -98.0, 900.0),) * storm)[0] for storm in (1, 0, 0)][-1]
    assert [release["crossing"][side]["look_index"] for side in ("before", "after")] == [4, 5]
    lon, run = -98.0, Run()
    run.look((35.0, lon, 900.0)), run.look((35.0, lon, 900.0))
    change = None
    while change is None:
        lon += 0.25
        change, _ = run.look((35.0, lon, 900.0))
    before, after = (change["crossing"][side]["indicators"][0] for side in ("before", "after"))
    assert before["rule"] == "follow" and before["value"] <= 150.0 < after["value"]


def test_two_patches_that_nearly_touch_are_a_near_miss_of_a_merge():
    run = Run(near_miss_margin=0.2)
    for _ in range(6):
        _, look = run.look((0.0, 0.0, 900.0), (0.0, 12.0, 800.0))
    (miss,) = [r for r in look["near_miss"] if r["rule"] == "merge"]
    assert (miss["patch_id"], miss["other_id"], miss["threshold"], miss["held"]) == ("p1", "p2", 1200.0, False)
    assert -0.2 < miss["margin"] < 0


@pytest.mark.parametrize("test, limit", [
    (dict(field="f", op=">=", value=40.0), 24.0), (dict(field="f", op=">=", value=-30.0), -50.0),
    (dict(field="f", op="<=", value=-40.0), -24.0), (dict(field="f", op="<=", value=30.0), 50.0),
    (dict(field="f", op=">=", value=40.0, cover_km2=500.0), 300.0)])
def test_the_release_threshold_is_on_the_quiet_side(test, limit):
    assert release_threshold(test, 0.6) == pytest.approx(limit)


def test_quiet_areas_are_refused_by_name():
    with pytest.raises(AmrRefusal, match="quiet"):
        AmrPolicy(dict(table(), quiet=dict(dx_km=60.0)), zone_km=1.0, cells=len)
