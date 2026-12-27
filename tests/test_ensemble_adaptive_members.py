"""Opt-in adaptive member count ([ensemble.adaptive]), without CUDA."""
from contextlib import nullcontext
from datetime import datetime
import json
import re
from types import SimpleNamespace

import numpy as np
import pytest

from woof.ensemble import adaptive
from woof.ensemble.admission import EnsembleMemoryModel, MemoryComponent
from woof.ensemble.batch_product_output import NativeDiagnosticSpool
from woof.ensemble.batch_products import FieldProducts
from woof.ensemble.packing import CardBudget, pack_member_waves, pack_members
from woof.ensemble.production import PreparedEnsembleSession
from woof.ensemble.request import EnsembleRequest
from woof.ensemble.runtime_context import current_capture

COPIES = "engine mechanics test: members write their diagnostics from the member index"
REQUESTS = (FieldProducts("temperature2", "K", (293.15,)), FieldProducts("rain_total", "mm", (1.0,)))
SHAPE = (3, 4)
TIMES = ("2024-01-01_00:30:00", "2024-01-01_01:00:00")


def _memory():
    return EnsembleMemoryModel((MemoryComponent("ordinary", "ordinary", fixed_bytes=100),))


def _inputs():
    cfg = SimpleNamespace(dt=3, use_adaptive_time_step=True, mp_physics=16)
    exp = SimpleNamespace(run_seconds=3600, start_time=datetime(2024, 1, 1), root=SimpleNamespace(run=cfg))
    return SimpleNamespace(experiment=exp, boundary_interval_seconds=3600)


class SpoolCollector:
    """The session's collector contract over one real host spool."""

    def __init__(self, root, members):
        coords = np.zeros(SHAPE, np.float32)
        self.spool = NativeDiagnosticSpool(root, members=members, requests=REQUESTS,
            latitude=coords, longitude=coords, renderer="rw_wrfbatch")
        self.spools = {("d01", "geometry"): self.spool}
        self.adopted = None

    def submit(self, **row):
        raise AssertionError("the test runner writes packs directly")

    def write(self, member, temperature, rain):
        for valid in TIMES:
            self.spool.submit({"temperature2": np.full((1,) + SHAPE, temperature, np.float32),
                               "rain_total": np.full((1,) + SHAPE, rain, np.float32)},
                              member_ids=(member,), valid_time=valid, array_module=np)

    def adopt_member_prefix(self, order):
        self.adopted = tuple(order)
        return self.spool.adopt_member_prefix(order)

    def finish_run(self):
        self.spool.flush_manifest()                            # as the session's own collector does
        return {"members": self.spool.members}

    def require_complete(self):
        return {}


def _session(tmp_path, request, collector):
    return PreparedEnsembleSession(request, output_directory=tmp_path, collector=collector,
        cards=(CardBudget(0, 1000),), memory_model=_memory(), device_scope=lambda _: nullcontext(),
        identical_members=COPIES)


def _run(tmp_path, request, values, *, members):
    collector = SpoolCollector(tmp_path / "products", members)
    seen = []

    def runner(member_inputs, **kwargs):
        member = current_capture().member_id
        seen.append(member)
        collector.write(member, *values(member))
        return {"status": "PASS"}
    manifest = _session(tmp_path / "run", request, collector).run_prepared(runner, _inputs())
    return manifest, collector, seen


# --- the request -----------------------------------------------------------

def test_rule_is_normalized_and_recorded_only_when_requested():
    plain = EnsembleRequest.from_mapping({"members": 6, "base_seed": 3})
    assert plain.adaptive is None and "adaptive" not in plain.receipt()
    request = EnsembleRequest.from_mapping({"members": 6, "base_seed": 3, "adaptive": {
        "min_members": 2, "exceedance": {"field": "rain_total", "threshold": 1, "se_max": 0.1},
        "mean_change_max": {"temperature2": 0.2}}})
    assert request.adaptive == {"min_members": 2, "check_every": 2, "combine": "all",
        "exceedance": {"field": "rain_total", "threshold": 1.0, "comparison": "ge", "se_max": 0.1, "reduce": "max"},
        "mean_change_max": {"temperature2": 0.2}}
    assert EnsembleRequest(**request.receipt()) == request
    assert adaptive.wave_sizes(7, request.adaptive) == (2, 2, 2, 1)


@pytest.mark.parametrize("table, words", [
    ({"exceedance": {"field": "rain_total", "threshold": 1, "se_max": 0.1}}, "min_members"),
    ({"min_members": 1, "mean_change_max": {"temperature2": 1}}, "at least 2"),
    ({"min_members": 9, "mean_change_max": {"temperature2": 1}}, "exceeds members"),
    ({"min_members": 2}, "needs a stop rule"),
    ({"min_members": 2, "mean_change_max": {"t2": 1}}, "unknown product fields"),
    ({"min_members": 2, "mean_change_max": {"temperature2": 1}, "tolerance": 1}, "unknown"),
    ({"min_members": 2, "exceedance": {"field": "rain_total", "threshold": 1}}, "se_max"),
    ({"min_members": 2, "combine": "most", "mean_change_max": {"temperature2": 1}}, "combine"),
])
def test_rule_refusals_name_the_key(table, words):
    with pytest.raises(ValueError, match=words):
        EnsembleRequest.from_mapping({"members": 6, "adaptive": table})


def test_rosters_that_are_not_seeded_draws_are_refused():
    rule = {"min_members": 2, "mean_change_max": {"temperature2": 1}}
    with pytest.raises(ValueError, match="biased subset"):
        EnsembleRequest.from_mapping({"members": 2, "recipe": "multi-model", "adaptive": rule,
            "trajectories": [{"source": "gfs", "cycle": "2024-01-01T00"},
                             {"source": "hrrr", "cycle": "2024-01-01T00"}]})
    surface = EnsembleRequest.from_mapping({"members": 4, "recipe": "surface-state", "base_seed": 73,
        "perturbation": {"kind": "surface-state", "soil_moisture_scale": [0.8, 1.2]}, "adaptive": rule})
    assert surface.adaptive["min_members"] == 2


def test_the_doors_own_lineage_keeps_a_seeded_roster_adaptive():
    """The recipe door binds one lineage row per member after its fetches."""
    from dataclasses import replace
    from woof.ensemble.lineage import trajectory_records
    rule = {"min_members": 2, "mean_change_max": {"temperature2": 1}}
    request = EnsembleRequest.from_mapping({"members": 4, "recipe": "surface-state", "base_seed": 73,
        "perturbation": {"kind": "surface-state", "soil_moisture_scale": [0.8, 1.2]}, "adaptive": rule})
    same = [{"source": "gfs", "cycle": "2024-01-01T00:00:00"}] * 4
    records, weights = trajectory_records(same, base_seed=73, weights=request.family_weights)
    bound = replace(request, provenance=records, family_weights=weights)
    assert len(bound.provenance) == 4 and bound.adaptive == request.adaptive
    mixed = same[:2] + [{"source": "gfs", "cycle": "2024-01-01T06:00:00"}] * 2
    records, weights = trajectory_records(mixed, base_seed=73, weights=request.family_weights)
    with pytest.raises(ValueError, match="provenance names different sources"):
        replace(request, provenance=records, family_weights=weights)


# --- packing ---------------------------------------------------------------

def test_adaptive_packing_keeps_each_wave_inside_one_group():
    cards = (CardBudget(0, 1000), CardBudget(1, 1000))
    options = dict(batched=False, concurrent_ordinary=True, max_ordinary_members_per_device=8)
    plan, checkpoints = pack_member_waves((3, 2, 2), cards, _memory(), **options)
    assert checkpoints == ((1, 3), (2, 5), (3, 7))
    assert [(b.wave, b.device_id, b.member_indices) for b in plan.batches] == [
        (0, 0, (0, 1, 2)), (1, 0, (3, 4)), (2, 0, (5, 6))]
    single, _ = pack_member_waves((7,), cards, _memory(), **options)
    assert single.receipt() == pack_members(7, cards, _memory(), **options).receipt()


# --- the statistics ----------------------------------------------------------

def test_statistics_read_the_spool_words_in_roster_order(tmp_path):
    collector = SpoolCollector(tmp_path, 6)
    for member in range(4):
        collector.write(member, 290.0 + member, 2.0 if member < 1 else 0.0)
    rule = adaptive.validate({"min_members": 2, "exceedance": {"field": "rain_total", "threshold": 1, "se_max": 0.3},
        "mean_change_max": {"temperature2": 0.6}, "spread_change_max": {"temperature2": 1.0}}, members=6)
    row = adaptive.evaluate(collector, tuple(range(6)), 4, rule)
    values = {c["criterion"]: c["value"] for c in row["criteria"]}
    assert values["exceedance_standard_error"] == pytest.approx(np.sqrt(0.25 * 0.75 / 4))
    assert values["ensemble_mean_change"] == pytest.approx(291.5 - 290.5)
    spread4, spread2 = np.std([290, 291, 292, 293], ddof=1), np.std([290, 291], ddof=1)
    assert values["ensemble_spread_change"] == pytest.approx(spread4 - spread2)
    assert [c["holds"] for c in row["criteria"]] == [True, False, True]
    assert row["rule_holds"] is False and row["compared_with_members"] == 2
    assert all(c["frames"] == 2 for c in row["criteria"])


# --- the session -----------------------------------------------------------

RULE = {"min_members": 2, "check_every": 2, "mean_change_max": {"temperature2": 0.01},
        "spread_change_max": {"temperature2": 0.2}}


def test_quiet_case_stops_early_and_records_every_check(tmp_path):
    manifest, collector, seen = _run(tmp_path, {"members": 8, "adaptive": RULE},
                                     lambda member: (290.0 + member % 2, 0.0), members=8)
    assert manifest["status"] == "PASS"
    # N=2: nothing to compare with yet; N=4: [290,291,290,291] keeps N=2's mean, and its
    # spread moves by 0.707 - 0.577 = 0.13 K, inside 0.2.
    assert seen == [0, 1, 2, 3] and collector.adopted == (0, 1, 2, 3)
    record = manifest["adaptive_members"]
    assert (record["n_max"], record["n_used"], record["stopped_early"]) == (8, 4, True)
    assert record["members_not_dispatched"] == [4, 5, 6, 7]
    assert [check["decision"] for check in record["checks"]] == ["continue", "stop"]
    assert record["checks"][0]["criteria"][0]["value"] is None
    assert manifest["members_completed"] == [0, 1, 2, 3]
    spool = json.loads((tmp_path / "products" / "d01" / "ensemble-manifest.json").read_text())
    assert spool["members_requested"] == 4 and spool["member_order"] == [0, 1, 2, 3]
    assert all(frame["members_expected"] == 4 for frame in spool["frames"])
    on_disk = json.loads((tmp_path / "run" / "ensemble-run.json").read_text())
    assert on_disk["adaptive_members"] == record


def test_active_case_runs_the_whole_budget(tmp_path):
    manifest, collector, seen = _run(tmp_path, {"members": 6, "adaptive": RULE},
                                     lambda member: (290.0 + member * member, 0.0), members=6)
    assert seen == list(range(6)) and collector.adopted is None
    record = manifest["adaptive_members"]
    assert (record["n_used"], record["stopped_early"]) == (6, False)
    assert [check["decision"] for check in record["checks"]] == ["continue", "continue", "budget_exhausted"]
    # The full roster's frames are reduced as they complete: no pack is read.
    assert record["checks"][-1]["criteria"] == [] and record["checks"][-1]["rule_holds"] is None
    assert all(len(frame["members_received"]) == 6 for frame in collector.spool.frames.values())


def test_exceedance_rule_stops_a_dry_case_at_min_members(tmp_path):
    rule = {"min_members": 3, "exceedance": {"field": "rain_total", "threshold": 1.0, "se_max": 0.05}}
    manifest, _, seen = _run(tmp_path, {"members": 7, "adaptive": rule},
                             lambda member: (290.0 + member, 0.0), members=7)
    assert seen == [0, 1, 2]
    assert manifest["adaptive_members"]["checks"][0]["criteria"][0]["value"] == 0.0


def test_default_session_is_unchanged(tmp_path):
    manifest, collector, seen = _run(tmp_path, {"members": 4},
                                     lambda member: (290.0 + member, 0.0), members=4)
    assert seen == [0, 1, 2, 3] and collector.adopted is None
    assert "adaptive_members" not in manifest
    assert "adaptive" not in manifest["request"]
    assert manifest["packing"] == pack_members(4, (CardBudget(0, 1000),), _memory(), batched=False,
        reason="ordinary runner preserves this configuration and each member clock").receipt()


def test_restart_roster_continuation_is_refused(tmp_path):
    run = PreparedEnsembleSession({"members": 4, "adaptive": RULE}, output_directory=tmp_path,
        collector=SpoolCollector(tmp_path / "p", 4), cards=(CardBudget(0, 1000),), memory_model=_memory(),
        device_scope=lambda _: nullcontext(), identical_members=COPIES, restart_roster=tmp_path / "r.json")
    with pytest.raises(ValueError, match="restart roster"):
        run.run_prepared(lambda *a, **k: {"status": "PASS"}, _inputs())


# --- the prefix is the plain smaller ensemble --------------------------------

def _roster_spool(root, members, written):
    coords = np.linspace(30, 31, 12, dtype=np.float32).reshape(SHAPE)
    spool = NativeDiagnosticSpool(root, members=members, requests=REQUESTS,
        latitude=coords, longitude=coords - 100, renderer=_renderer())
    rng = np.random.default_rng(5)
    words = rng.normal(290, 2, size=(written,) + SHAPE).astype(np.float32)
    rain = np.abs(rng.normal(0, 2, size=(written,) + SHAPE)).astype(np.float32)
    for member in range(written):
        spool.submit({"temperature2": words[member:member + 1], "rain_total": rain[member:member + 1]},
                     member_ids=(member,), valid_time=TIMES[0], array_module=np)
    return spool


def _renderer():
    from woof import rustwx
    found = rustwx.find_renderer()
    if found is None:
        pytest.skip("needs the rw_wrfbatch renderer")
    try:
        rustwx.require_ensemble_diagnostic_reducer(found)
    except Exception as error:  # an older renderer without the reducer
        pytest.skip(f"renderer has no ensemble reducer: {error}")
    return found


def test_adopted_prefix_publishes_the_plain_ensembles_bytes(tmp_path):
    planned = _roster_spool(tmp_path / "adaptive", 7, 4)
    assert planned.adopt_member_prefix((0, 1, 2, 3)) == [TIMES[0]]
    plain = _roster_spool(tmp_path / "plain", 4, 4)
    planned.finish(TIMES[0], available_bytes=1 << 30, array_module=np)
    plain.finish(TIMES[0], available_bytes=1 << 30, array_module=np)
    planned.flush_manifest()                                   # a thread writes the manifests
    plain.flush_manifest()
    product = "d01/ensemble/products/ensemble_2024-01-01_00-30-00.nc"
    assert (tmp_path / "adaptive" / product).read_bytes() == (tmp_path / "plain" / product).read_bytes()
    # What a plain run itself varies between runs is left out: stage timings, the renderer's
    # transcript (absolute paths), its parallel render order and the reducer's temporary directory.
    def stable(root):
        record = json.loads((root / "d01" / "ensemble-manifest.json").read_text())
        for frame in record["frames"]:
            for key in [key for key in frame if key.endswith("_seconds") or key == "renderer_transcript"]:
                del frame[key]
            frame["maps"] = sorted(frame["maps"])
        record["deleted_scratch"] = sorted(re.sub(r"cpu-reduce-[^/]+", "cpu-reduce-*", row["path"])
                                           for row in record["deleted_scratch"])
        return record
    planned_record, plain_record = stable(tmp_path / "adaptive"), stable(tmp_path / "plain")
    assert planned_record == plain_record and planned_record["members_requested"] == 4
    for path in plain_record["frames"][0]["maps"]:
        assert (tmp_path / "adaptive" / path).read_bytes() == (tmp_path / "plain" / path).read_bytes()


def test_prefix_adoption_refuses_members_that_wrote(tmp_path):
    collector = SpoolCollector(tmp_path, 6)
    for member in range(4):
        collector.write(member, 290.0, 0.0)
    with pytest.raises(ValueError, match="wrote no diagnostics"):
        collector.spool.adopt_member_prefix((0, 1, 2))
    with pytest.raises(ValueError, match="prefix"):
        collector.spool.adopt_member_prefix((1, 2, 3, 4))


def test_headline_collector_adopts_the_prefix_everywhere(tmp_path):
    from woof.ensemble.batch_product_output import HeadlineDiagnosticCollector
    metadata = [{"member_id": member, "seed": 100 + member} for member in range(6)]
    collector = HeadlineDiagnosticCollector(tmp_path, members=6, renderer="rw_wrfbatch",
        start_time=datetime(2024, 1, 1), array_module=np, defer_replay=True,
        retain_member_diagnostics=True, member_metadata=metadata, requests=REQUESTS)
    coords = np.zeros(SHAPE, np.float32)
    spool = NativeDiagnosticSpool(tmp_path, members=6, requests=REQUESTS, latitude=coords, longitude=coords,
        renderer="rw_wrfbatch", member_order=range(6), member_metadata=metadata)
    collector.spools[("d01", "geometry")] = spool
    for member in range(4):
        spool.submit({"temperature2": np.full((1,) + SHAPE, 290, np.float32),
                      "rain_total": np.zeros((1,) + SHAPE, np.float32)},
                     member_ids=(member,), valid_time=TIMES[0], array_module=np)
    receipt = collector.adopt_member_prefix((0, 1, 2, 3))
    assert receipt["members_requested"] == 4 and receipt["member_order"] == [0, 1, 2, 3]
    assert receipt["member_metadata"] == metadata[:4]
    assert collector.member_archive.receipt()["member_order"] == [0, 1, 2, 3]
    assert collector.history_ledger.member_order == (0, 1, 2, 3)
    assert spool.members == 4 and spool.member_metadata == tuple(metadata[:4])
    # Deferred replay: the complete prefix roster is no longer reported missing.
    assert collector.require_complete()["members_requested"] == 4
    with pytest.raises(ValueError, match="prefix"):
        collector.adopt_member_prefix((1, 2))
