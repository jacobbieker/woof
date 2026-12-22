"""The in-run refinement policy (hex AMR C6): where it refines, releases, follows and merges, and what it records."""

import json
import math

import numpy as np
import pytest

from woof.hex import nest_triggers as nt
from woof.hex import refine_amr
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
    run.look((35.0, -98.0, 900.0))
    change, look = run.look((35.0, -98.0, 900.0))
    assert change is None and look["policy"]["why"] == ["cooldown_s"]
    assert run.look((35.0, -98.0, 900.0), (-20.0, 40.0, 500.0))[0]["add"][0]["centre_lat"] == pytest.approx(-20, abs=1e-3)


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


@pytest.mark.parametrize("test, limit", [
    (dict(field="f", op=">=", value=40.0), 24.0), (dict(field="f", op=">=", value=-30.0), -50.0),
    (dict(field="f", op="<=", value=-40.0), -24.0), (dict(field="f", op="<=", value=30.0), 50.0),
    (dict(field="f", op=">=", value=40.0, cover_km2=500.0), 300.0)])
def test_the_release_threshold_is_on_the_quiet_side(test, limit):
    assert release_threshold(test, 0.6) == pytest.approx(limit)


def test_quiet_areas_are_refused_by_name():
    with pytest.raises(AmrRefusal, match="quiet"):
        AmrPolicy(dict(table(), quiet=dict(dx_km=60.0)), zone_km=1.0, cells=len)
