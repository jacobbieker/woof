"""``woof.hex.refine_schedule`` (amr_schedule/1) and the continuous indicator ``nest_triggers.indicator_value``."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from woof.hex import nest_triggers as nt  # noqa: E402
from woof.hex import refine_schedule as rs  # noqa: E402


def _adapt(**over):
    args = dict(
        adapt_index=0, patch_id="p0", parent_patch_id=None, kind="refine", t_adapt_s=3600.0, macro_index=4,
        macro_step_s=900.0, look_cadence_s=900.0, look_phase_s=0.0, epoch_before="a" * 64, epoch_after="b" * 64,
        base_epoch="a" * 64, patch_artefact="c" * 64,
        operator_hashes={"W": "1", "Wt": "2", "dual": "3", "trisk": "4"},
        lineage={"fresh": True, "popped": False, "seeding": "midpoint", "doublings": 2, "lloyd_iters": 5,
                 "frozen_ring": "f"},
        footprint={"centre_lat": 35.0, "centre_lon": -98.0, "size_km": 400.0, "margin_km": 0.0, "dx_km": 3.0,
                   "dx_from_km": 12.0, "transition_cells": 32, "ramp_km": 500.0,
                   "band_cells": {"hash": "h", "count": 3}, "area_cells": {"hash": "g", "count": 9}},
        density={"kind": "ramp", "params": {"a": 1.0}, "band_values": "d"}, source_look=3,
        numerics={"determinism": False, "physics_mode": "exact", "woof_commit": "x", "config_hash": "y"})
    args.update(over)
    return rs.adapt_row(**args)


def test_adapt_row_keys_order_and_nulls():
    row = _adapt()
    assert list(row) == list(rs.ADAPT_KEYS)
    for key, phase in rs.ADAPT_KEYS.items():
        if phase != "C2":
            assert row[key] is None, key
    assert row["schema"] == "woof.hex.amr_schedule/1" and row["row"] == "adapt"


def test_kinds_and_missing_keys_refused_by_name():
    for kind in rs.KINDS:
        assert _adapt(kind=kind)["kind"] == kind
    with pytest.raises(rs.ScheduleError, match="kind"):
        _adapt(kind="bogus")
    with pytest.raises(rs.ScheduleError, match="ramp_km"):
        foot = _adapt()["footprint"]
        foot.pop("ramp_km")
        _adapt(footprint=foot)
    with pytest.raises(rs.ScheduleError, match="seeding"):
        _adapt(lineage={"fresh": True, "popped": False, "seeding": "x", "doublings": 0, "lloyd_iters": 0,
                        "frozen_ring": None})
    row = _adapt()
    del row["decision"]
    with pytest.raises(rs.ScheduleError, match="decision"):
        rs.validate(row)
    with pytest.raises(rs.ScheduleError, match="surprise"):
        rs.validate({**_adapt(), "surprise": 1})


def test_look_row_keys():
    row = rs.look_row(near_miss_margin=0.1)
    assert list(row) == list(rs.LOOK_KEYS)
    assert row["candidates"] == [] and row["near_miss"] == [] and row["state_hash"] is None and row["policy"] is None


def test_writer_round_trip_and_deterministic_bytes(tmp_path):
    rows = [_adapt(), rs.look_row(look_index=1, t_s=900.0, macro_index=1, near_miss_margin=0.1), _adapt(adapt_index=1)]
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    for path in (a, b):
        for r in rows:
            rs.append(path, r)
    assert a.read_bytes() == b.read_bytes()
    assert rs.read(a) == rows
    assert a.read_text().count("\n") == 3
    with pytest.raises(rs.ScheduleError):
        rs.dumps({**_adapt(), "t_adapt_s": float("nan")})


def test_config_hash_canonical():
    assert rs.config_hash({"a": 1, "b": [1, 2]}) == rs.config_hash({"b": [1, 2], "a": 1})
    assert rs.config_hash({"a": 1}) != rs.config_hash({"a": 2})
    assert len(rs.config_hash({})) == 64


def _rec(held=1.0, mx=50.0, km2=700.0, mn=-3.0):
    rec = np.zeros(nt.RECORD_WIDTH)
    rec[:3] = [held, mx, km2]
    rec[nt.RECORD_MIN] = mn
    return rec


@pytest.mark.parametrize("test,I,T,sign", [
    ({"field": "f", "op": ">=", "value": 45.0}, 50.0, 45.0, 1),
    ({"field": "f", "op": ">", "value": 45.0}, 50.0, 45.0, 1),
    ({"field": "f", "op": "<=", "value": 0.0}, -3.0, 0.0, -1),
    ({"field": "f", "op": "<", "value": 0.0}, -3.0, 0.0, -1),
    ({"field": "f", "op": ">=", "value": 45.0, "cover_km2": 500.0}, 700.0, 500.0, 1),
    ({"field": "f", "op": "<", "value": 45.0, "object_km2": 400.0}, 700.0, 400.0, 1),
])
def test_indicator_value_per_test_type(test, I, T, sign):
    rec = _rec()
    assert float(nt.indicator_value(rec, test)) == I
    assert nt.indicator_threshold(test) == T and nt.indicator_sign(test) == sign
    stack = np.stack([rec, rec])
    assert nt.indicator_value(stack, test).shape == (2,)
    assert nt.indicator_value(rec, test, xp=np) == nt.indicator_value(rec, test)


def test_indicator_value_refuses_wrong_width():
    with pytest.raises(ValueError, match="wide"):
        nt.indicator_value(np.zeros(5), {"field": "f", "op": ">=", "value": 1.0})


def test_look_record_carries_min_at_the_end():
    assert nt.RECORD_WIDTH == nt.RECORD_HEAD + 4 * nt.OBJECT_SLOTS + 1 and nt.RECORD_MIN == nt.RECORD_WIDTH - 1


def _patch_record():
    h = "0" * 64
    return {"schema": "woof.hex.amr_patch/1", "patch_id": "p0", "parent_patch_id": None, "kind": "refine",
            "epoch_before": h, "epoch_after": "1" * 64, "base_epoch": h, "patch_artefact": "2" * 64,
            "operator_hashes": {"W": h, "Wt": h, "dual": h, "trisk": h},
            "lineage": {"fresh": True, "popped": False, "seeding": "midpoint", "doublings": 2, "lloyd_iters": 40,
                        "frozen_ring": h, "band_before": h, "band_before_count": 10, "seeding_passes": 2,
                        "inserted": 30, "deleted": 0},
            "footprint": {"centre_lat": 10.0, "centre_lon": 20.0, "size_km": 3000.0, "margin_km": 0.0, "dx_km": 15.0,
                          "dx_from_km": 60.0, "transition_cells": 32, "ramp_km": 2055.0,
                          "band_cells": {"hash": h, "count": 40}, "area_cells": {"hash": h, "count": 50}},
            "density": {"kind": "amr_cone/1", "params": {"transition_cells": 32}, "band_values": h},
            "source_look": 7, "numerics": {"determinism": "deterministic"}, "quality": {"band_min_dv_over_dc": 0.3},
            "state_hash_pre": None, "state_hash_post": None}


def test_adapt_row_from_a_generator_record():
    row = rs.adapt_row_from_patch(_patch_record(), adapt_index=0, t_adapt_s=3600.0, macro_index=6, macro_step_s=600.0,
                                  look_cadence_s=900.0, look_phase_s=0.0, determinism="fast", physics_mode="corrected",
                                  woof_commit="abc", config_hash="3" * 64)
    assert list(row) == list(rs.ADAPT_KEYS)
    assert list(row["lineage"]) == list(rs.LINEAGE_KEYS) and row["source_look"] == 7
    assert row["numerics"] == {"determinism": "fast", "physics_mode": "corrected", "woof_commit": "abc",
                               "config_hash": "3" * 64}
    assert row["state_hash_pre"] is None and row["decision"] is None
    with pytest.raises(rs.ScheduleError, match="amr_patch/1"):
        rs.adapt_row_from_patch({**_patch_record(), "schema": "x"}, adapt_index=0, t_adapt_s=0.0, macro_index=0,
                                macro_step_s=1.0, look_cadence_s=1.0, look_phase_s=0.0, determinism="fast",
                                physics_mode="corrected", woof_commit="abc", config_hash="3" * 64)


def test_adapt_row_needs_a_base_epoch():
    kw = dict(adapt_index=1, t_adapt_s=0.0, macro_index=0, macro_step_s=1.0, look_cadence_s=1.0, look_phase_s=0.0,
              determinism="fast", physics_mode="corrected", woof_commit="abc", config_hash="3" * 64)
    rec = {**_patch_record(), "base_epoch": None, "kind": "release"}
    with pytest.raises(rs.ScheduleError, match="base_epoch"):
        rs.adapt_row_from_patch(rec, **kw)
    assert rs.adapt_row_from_patch(rec, base_epoch="4" * 64, **kw)["base_epoch"] == "4" * 64
