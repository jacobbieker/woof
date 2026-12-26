"""[hex_refine]: the moving fine region refocuses on a storm when a condition holds (decision only, host)."""

import json
import math

import numpy as np
import pytest

from woof.hex import nest_triggers as nt
from woof.hex import refine_policy as rp

AUTHORED = (35.0, -98.0)


def _table(**over):
    raw = {"sustain_looks": 2, "min_dwell_s": 3600, "cadence_s": 900,
           "area": {"box": {"south": 30, "north": 40, "west": -104, "east": -92}},
           "when": [{"all": [{"field": "refl", "op": ">=", "value": 40, "object_km2": 400}]}]}
    raw.update(over)
    return rp.resolve(raw)


def _row(objects, held=True):
    row = np.zeros(nt.RECORD_WIDTH)
    row[0] = 1.0 if held else 0.0
    row[1] = 55.0 if held else 10.0
    for k, (lat, lon, km2) in enumerate(objects):
        la, lo = math.radians(lat), math.radians(lon)
        row[nt.RECORD_HEAD + 4 * k: nt.RECORD_HEAD + 4 * k + 4] = [
            km2 * math.cos(la) * math.cos(lo), km2 * math.cos(la) * math.sin(lo), km2 * math.sin(la), km2]
    return row


def _record(objects, held=True):
    return np.stack([_row(objects, held)])


def _policy(**over):
    return rp.RefinePolicy(table=_table(**over), authored=AUTHORED, radius_km=300.0)


def test_moves_onto_a_far_storm_after_sustain():
    policy = _policy()
    storm = [(38.0, -94.0, 900.0)]
    decision, look = policy.consider(_record(storm), model_seconds=900.0)
    assert decision is None and look["decision"] == "held, not sustained"
    decision, look = policy.consider(_record(storm), model_seconds=1800.0)
    assert decision is not None and decision.reason == "condition"
    assert abs(decision.lat - 38.0) < 0.05 and abs(decision.lon + 94.0) < 0.05
    assert policy.centre == (decision.lat, decision.lon)
    assert decision.to_dict()["schema"] == rp.DECISION_SCHEMA


def test_storm_inside_the_region_keeps_it_put():
    policy = _policy()
    near = [(35.5, -98.2, 2000.0)]  # about 57 km from the centre, merge_km = 150
    for t in (900.0, 1800.0, 2700.0):
        decision, look = policy.consider(_record(near), model_seconds=t)
        assert decision is None
    assert "region's own storm" in look["decision"]
    assert policy.centre == AUTHORED


def test_dwell_cooldown_and_max_firings_hold_a_second_move():
    policy = _policy(max_firings=1)
    a, b = [(38.0, -94.0, 900.0)], [(31.0, -102.0, 5000.0)]
    policy.consider(_record(a), model_seconds=900.0)
    first, _ = policy.consider(_record(a), model_seconds=1800.0)
    assert first is not None
    policy.consider(_record(b), model_seconds=2700.0)
    second, look = policy.consider(_record(b), model_seconds=3600.0)
    assert second is None and "dwell" in look["decision"] and "max_firings 1 used" in look["decision"]


def test_dwell_expires_then_moves_again():
    policy = _policy(max_firings=2, min_dwell_s=1800)
    a, b = [(38.0, -94.0, 900.0)], [(31.0, -102.0, 5000.0)]
    policy.consider(_record(a), model_seconds=900.0)
    assert policy.consider(_record(a), model_seconds=1800.0)[0] is not None
    policy.consider(_record(b), model_seconds=2700.0)
    second, _ = policy.consider(_record(b), model_seconds=3600.0)
    assert second is not None and abs(second.lat - 31.0) < 0.05


def test_priority_biggest_and_nearest():
    objects = [(31.0, -102.0, 5000.0), (37.5, -96.0, 600.0)]
    biggest, nearest = _policy(), _policy(priority="nearest")
    for policy in (biggest, nearest):
        policy.consider(_record(objects), model_seconds=900.0)
    d_big, _ = biggest.consider(_record(objects), model_seconds=1800.0)
    d_near, _ = nearest.consider(_record(objects), model_seconds=1800.0)
    assert abs(d_big.lat - 31.0) < 0.05
    assert abs(d_near.lat - 37.5) < 0.05


def test_release_stay_is_the_default_and_return_goes_home():
    stay, back = _policy(), _policy(release="return", release_looks=2)
    a = [(38.0, -94.0, 900.0)]
    for policy in (stay, back):
        policy.consider(_record(a), model_seconds=900.0)
        assert policy.consider(_record(a), model_seconds=1800.0)[0] is not None
    assert stay.table["release"] == "stay"
    quiet = _record([], held=False)
    # Still inside the dwell: the release waits.
    back.consider(quiet, model_seconds=2700.0)
    held, look = back.consider(quiet, model_seconds=3600.0)
    assert held is None and "release held" in look["decision"]
    released, _ = back.consider(quiet, model_seconds=5400.0)
    assert released is not None and released.reason == "release" and back.centre == AUTHORED
    for t in (2700.0, 3600.0, 5400.0, 7200.0):
        assert stay.consider(quiet, model_seconds=t)[0] is None
    assert stay.centre != AUTHORED
    # A release is not a condition move.
    assert len(back.moves) == 1 and len(back.releases) == 1


def test_window_earliest_latest():
    policy = _policy(earliest="+2h", latest="+3h")
    a = [(38.0, -94.0, 900.0)]
    policy.consider(_record(a), model_seconds=900.0)
    decision, look = policy.consider(_record(a), model_seconds=1800.0)
    assert decision is None and "before earliest" in look["decision"]
    assert policy.consider(_record(a), model_seconds=7200.0)[0] is not None
    late = _policy(latest="+1h", max_firings=2)
    late.consider(_record(a), model_seconds=3700.0)
    decision, look = late.consider(_record(a), model_seconds=4600.0)
    assert decision is None and "after latest" in look["decision"]


def test_state_round_trips_through_the_checkpoint_dict():
    policy = _policy(max_firings=3, min_dwell_s=1800)
    a, b = [(38.0, -94.0, 900.0)], [(31.0, -102.0, 5000.0)]
    policy.consider(_record(a), model_seconds=900.0)
    assert policy.consider(_record(a), model_seconds=1800.0)[0] is not None
    policy.consider(_record(b), model_seconds=2700.0)
    again = rp.RefinePolicy.from_dict(json.loads(json.dumps(policy.to_dict())))
    assert again.last_move_s == 1800.0 and again.sustain == policy.sustain and again.track == policy.track
    d1, _ = policy.consider(_record(b), model_seconds=3600.0)
    d2, _ = again.consider(_record(b), model_seconds=3600.0)
    assert d1 is not None and d1 == d2
    with pytest.raises(rp.RefineRefusal, match="saved state"):
        rp.RefinePolicy.from_dict({**policy.to_dict(), "schema": "other"})


def test_own_storm_does_not_hide_a_far_storm_under_either_priority():
    own_and_far = [(35.2, -98.1, 9000.0), (38.0, -94.0, 900.0)]  # the region's own storm is nearest AND biggest
    for priority in ("biggest", "nearest"):
        policy = _policy(priority=priority)
        policy.consider(_record(own_and_far), model_seconds=900.0)
        decision, _ = policy.consider(_record(own_and_far), model_seconds=1800.0)
        assert decision is not None and abs(decision.lat - 38.0) < 0.05, priority


def test_a_later_block_moves_the_region_when_the_first_holds_only_on_its_own_storm():
    when = [{"all": [{"field": "refl", "op": ">=", "value": 40, "object_km2": 400}]},
            {"all": [{"field": "uh25", "op": ">=", "value": 75, "object_km2": 100}]}]
    policy = _policy(when=when)
    record = np.stack([_row([(35.2, -98.1, 3000.0)]), _row([(31.0, -102.0, 200.0)])])
    policy.consider(record, model_seconds=900.0)
    decision, _ = policy.consider(record, model_seconds=1800.0)
    assert decision is not None and decision.detail["block"] == 1


def test_cooldown_longer_than_dwell_holds_the_next_move():
    policy = _policy(max_firings=3, min_dwell_s=900, cooldown_s=7200)
    a, b = [(38.0, -94.0, 900.0)], [(31.0, -102.0, 5000.0)]
    policy.consider(_record(a), model_seconds=900.0)
    assert policy.consider(_record(a), model_seconds=1800.0)[0] is not None
    policy.consider(_record(b), model_seconds=2700.0)
    held, look = policy.consider(_record(b), model_seconds=3600.0)
    assert held is None and "dwell" in look["decision"]
    assert policy.consider(_record(b), model_seconds=9000.0)[0] is not None


def test_a_record_with_the_wrong_block_count_is_refused():
    with pytest.raises(ValueError, match="block rows"):
        _policy().consider(np.stack([_row([]), _row([])]), model_seconds=900.0)


@pytest.mark.parametrize("raw, words", [
    ({"nest": {"dx_km": 3}}, "does not take ['nest']"),
    ({"max_live": 2}, "does not take ['max_live']"),
    ({"bogus": 1}, "does not have key(s) ['bogus']"),
    ({"release": "home"}, "release must be one of"),
    ({"priority": "loudest"}, "priority must be one of"),
    ({"min_dwell_s": -1}, "min_dwell_s must be >= 0"),
    ({"when": [{"all": [{"field": "hail", "op": ">=", "value": 1}]}]}, "[hex_refine] when[0].all[0] field 'hail'"),
    ({"area": {"triangle": {}}}, "[hex_refine] area"),
    ({"earliest": "+3h", "latest": "+2h"}, "latest must come after earliest"),
])
def test_refusals_name_the_table_and_the_key(raw, words):
    with pytest.raises(rp.RefineRefusal) as error:
        _table(**raw)
    assert words in str(error.value)


def test_exact_mode_is_refused_by_name():
    raw = {"when": [{"all": [{"field": "refl", "op": ">=", "value": 40}]}]}
    with pytest.raises(rp.RefineRefusal, match="physics-mode exact"):
        rp.resolve(raw, physics_mode="exact")
    assert rp.resolve(raw, physics_mode="correct")["release"] == "stay"


def test_nest_table_messages_unchanged_by_the_shared_grammar():
    with pytest.raises(nt.NestTriggerRefusal, match=r"^\[hex_nests\] needs at least one \[\[hex_nests.when\]\] block"):
        nt.resolve({"when": []})
    with pytest.raises(nt.NestTriggerRefusal, match=r"^\[hex_nests\] when\[0\]\.all\[0\] field 'hail'"):
        nt.resolve({"when": [{"all": [{"field": "hail", "value": 1}]}]})


def test_load_table_file(tmp_path):
    path = tmp_path / "refine.toml"
    path.write_text('[hex_refine]\nrelease = "return"\n[[hex_refine.when]]\n'
                    'all = [ { field = "uh25", op = ">=", value = 75, object_km2 = 100 } ]\n')
    table = rp.load_table_file(path)
    assert table["release"] == "return" and table["when"][0][0]["field"] == "uh25"
    with pytest.raises(rp.RefineRefusal, match="exact"):
        rp.load_table_file(path, physics_mode="exact")
