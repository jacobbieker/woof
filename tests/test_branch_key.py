import pytest

from woof.ensemble.lineage import branch_lineage, validate_record
from woof.ensemble.seeds import branch_key, branch_time_text, replay_branch_key
from woof.ensemble.lineage import build_lineage
from test_ensemble_lineage import base, batch


def test_pinned_example():
    key = branch_key("root0", 3600.0, 2, "branch")
    assert key["label"] == "7217b2af7c82c7e8"
    assert key["seed"] == 8221236111566096360
    assert key["branch_time"] == "3600"
    assert branch_key("root0", "3600", 2, "branch") == key


def test_time_text():
    assert branch_time_text("1h") == "1h"
    assert branch_time_text(0.1) == "0.10000000000000001"
    with pytest.raises(TypeError):
        branch_time_text(None)


def test_collision_retries_with_suffix():
    first = branch_key("root0", 3600.0, 2, "branch")
    second = branch_key("root0", 3600.0, 2, "branch", taken={first["label"]})
    assert second["child_index"] == "2#1" and second["label"] != first["label"]
    third = branch_key("root0", 3600.0, 2, "branch", taken={first["label"], second["label"]})
    assert third["child_index"] == "2#2"


def test_replay_refuses_edits():
    key = branch_key("root0", 3600.0, 0, "reseed")
    assert replay_branch_key(key) == key
    with pytest.raises(ValueError):
        replay_branch_key({**key, "seed": key["seed"] + 1})
    with pytest.raises(ValueError):
        replay_branch_key({**key, "kind": "random-field"})


def test_lineage_records_key():
    row = build_lineage(base("earth2-fcn3", source_member="n000"), receipt=batch())
    key = branch_key(row["label"], 3600.0, 1, "reseed")
    child = branch_lineage(row, {"kind": "reseed"}, key=key)
    assert child["seed"] == key["seed"]
    assert child["branch"]["key"] == key
    validate_record(child)
    plain = branch_lineage(row, {"kind": "reseed"})
    assert "key" not in plain["branch"]
