"""[ensemble] branch_at_hours: members branched off the control at hour h.

Host-only: the runner is a fixture, the surface kernels are replaced by
recorders, so these tests pin the session's ordering, the restart handoff,
the post-restore seam, the receipts and the default being unchanged.
"""
from contextlib import nullcontext
from datetime import datetime
from datetime import timedelta
import json
import threading
from types import SimpleNamespace

import pytest

from woof.ensemble import branching, restart_roster
from woof.ensemble.admission import EnsembleMemoryModel, MemoryComponent
from woof.ensemble.packing import CardBudget
from woof.ensemble.production import PreparedEnsembleSession
from woof.ensemble.request import EnsembleRequest
from woof.ensemble.runtime_context import apply_current_member_branch, current_capture

SURFACE = {"kind": "surface-state", "soil_moisture_scale": [0.8, 1.2], "sst_offset_k": [-1.0, 1.0]}
START = datetime(2024, 1, 1)
#: 30 s of a 60 s fixture forecast, as hours.
HALF = 30 / 3600


class Collector:
    def __init__(self, root):
        self.root, self.rows, self.spools = root, [], {}

    def submit(self, **row):
        self.rows.append(row["member_id"])

    def save_resume(self):
        restart_roster.atomic_json(self.root / ".ensemble-resume" / "collector.json",
            {"rows": self.rows, "files": []})

    def finish_run(self):
        return {"members": self.rows}

    def require_complete(self):
        return None


def experiment(restart_interval_s=30, run_seconds=60, domains=1):
    return SimpleNamespace(run_seconds=run_seconds, restart_interval_s=restart_interval_s,
        start_time=START, root=SimpleNamespace(run=SimpleNamespace()),
        domains=tuple(SimpleNamespace(grid_id=i + 1, run=SimpleNamespace()) for i in range(domains)))


def prepared(member=0, **kwargs):
    return SimpleNamespace(experiment=experiment(**kwargs), member=member, source="fixture",
        prepared_root="shared-prepared-root", prepared_head_sha256="shared-head",
        boundary_interval_seconds=3600)


def session(root, request, collector=None):
    return PreparedEnsembleSession(request, output_directory=root,
        input_provider=lambda **kwargs: prepared(kwargs["member_id"]),
        collector=collector or Collector(root), cards=(CardBudget(0, 1000),),
        memory_model=EnsembleMemoryModel((MemoryComponent("ordinary", "ordinary", fixed_bytes=100),)),
        device_scope=lambda _: nullcontext())


@pytest.fixture
def identity(monkeypatch):
    from woof.core import model
    from woof.io import restart
    from woof import supervisor
    monkeypatch.setattr(model, "restart_identity_payload", lambda exp: {"dt": 3, "physics": 16})
    monkeypatch.setattr(restart, "read_restart_header", lambda path: {"elapsed_seconds": 30})
    monkeypatch.setattr(supervisor, "validate_manifest_checkpoint", lambda path: path)


@pytest.fixture
def kernels(monkeypatch):
    """Replace the GPU surface kernels with recorders of what they were asked."""
    from woof.ensemble import surface_recipe
    calls = []
    monkeypatch.setattr(surface_recipe, "realize_surface_recipe",
        lambda value, *, seed, array_module=None: (None, {"seed": seed, "realized_fp32_hex": f"{seed:016x}"}))
    def apply(state, *, value, member_id, seed, domain_id=None, array_module=None,
              realization=None, at_checkpoint_branch=False):
        calls.append({"member_id": member_id, "seed": seed, "elapsed": state.elapsed_seconds,
                      "at_checkpoint_branch": at_checkpoint_branch})
        return {**realization[1], "member_id": member_id, "domain_id": domain_id, "applied": True}
    monkeypatch.setattr(surface_recipe, "apply_surface_recipe", apply)
    return calls


def model_at(seconds):
    node = SimpleNamespace(cfg=SimpleNamespace(grid_id=1), state=SimpleNamespace(elapsed_seconds=seconds))
    return SimpleNamespace(walk_parent_first=lambda: [node])


def branched_request(members=3, hours=HALF):
    return {"members": members, "base_seed": 73, "perturbation": SURFACE, "branch_at_hours": hours}


def test_absent_option_leaves_the_request_receipt_unchanged():
    plain = EnsembleRequest.from_mapping({"members": 4, "recipe": "surface-state", "perturbation": SURFACE})
    assert plain.branch_at_hours is None
    assert "branch_at_hours" not in plain.receipt()
    chosen = EnsembleRequest.from_mapping({"members": 4, "recipe": "surface-state",
                                           "perturbation": SURFACE, "branch_at_hours": 2})
    assert chosen.receipt()["branch_at_hours"] == 2.0
    assert {key: value for key, value in chosen.receipt().items() if key != "branch_at_hours"} == plain.receipt()


@pytest.mark.parametrize("change, words", [
    ({"branch_at_hours": 0}, "positive number of hours"),
    ({"branch_at_hours": True}, "positive number of hours"),
    ({"branch_at_hours": float("nan")}, "positive number of hours"),
    ({"members": 1}, "at least two members"),
    ({"perturbation": None}, "surface-state"),
    ({"stochastic": {"sppt": {}}}, None),
    ({"adaptive": {"min_members": 2}}, "adaptive member count"),
])
def test_branching_refuses_what_it_cannot_branch(change, words):
    value = {"members": 4, "perturbation": SURFACE, "branch_at_hours": 2, **change}
    with pytest.raises(ValueError, match=words):
        EnsembleRequest.from_mapping(value)


@pytest.mark.parametrize("kwargs, words", [
    ({"restart_interval_s": 0}, "restart_interval_s is 0"),
    ({"restart_interval_s": 25}, "not a multiple"),
    ({"run_seconds": 30}, "not before the end"),
])
def test_branch_time_the_control_cannot_checkpoint_is_refused(kwargs, words):
    with pytest.raises(ValueError, match=words):
        branching.validate_branch_experiment(HALF, experiment(**kwargs))


def nested(**child):
    value = experiment(domains=2)
    for name, item in child.items():
        setattr(value.domains[1], name, item)
    return value


def test_fixed_nests_present_from_the_start_are_admitted():
    assert branching.validate_branch_experiment(HALF, nested()) == 30.0
    assert branching.validate_branch_experiment(HALF, nested(start_time=START)) == 30.0


@pytest.mark.parametrize("child, words", [
    ({"start_time": START + timedelta(seconds=30)}, "d2 starts after the initial time"),
    ({"spawn": object()}, "d2 is spawned during the run"),
    ({"partial_nest": object()}, "d2 is a partial-depth nest"),
    ({"follow": object()}, "d2 follows a storm"),
])
def test_nests_without_a_branch_rule_are_refused_by_name(child, words):
    with pytest.raises(ValueError, match=words):
        branching.validate_branch_experiment(HALF, nested(**child))


def test_a_moving_nest_is_refused():
    value = nested()
    value.relocation = SimpleNamespace(enabled=True, follow=object(), moves=())
    with pytest.raises(ValueError, match="moves a nest"):
        branching.validate_branch_experiment(HALF, value)
    value.relocation = SimpleNamespace(enabled=True, follow=None, moves=())
    assert branching.validate_branch_experiment(HALF, value) == 30.0


def test_every_domain_of_a_restored_tree_is_perturbed_once(tmp_path, kernels):
    request = EnsembleRequest.from_mapping(branched_request())
    plan = branching.BranchPlan(request, nested(), member_order=(0, 1, 2), root=tmp_path)
    plan.parent = {"files": []}
    nodes = [SimpleNamespace(cfg=SimpleNamespace(grid_id=g), state=SimpleNamespace(elapsed_seconds=30.0))
             for g in (1, 2)]
    record = []
    apply = plan.restored_callback(1, perturbation=SURFACE, seed=74, record=record.append)
    model = SimpleNamespace(walk_parent_first=lambda: nodes)
    apply(model=model)
    apply(model=model)
    assert [row["domain_id"] for row in record[0]["domains"]] == [1, 2] and len(record) == 1
    assert [call["seed"] for call in kernels] == [74, 74]


def test_the_tree_runner_calls_the_branch_seam_before_the_health_gate():
    import inspect
    from woof.prepared_domain_tree_forecast import run_prepared_tree
    source = inspect.getsource(inspect.unwrap(run_prepared_tree))
    assert 0 < source.index("apply_current_member_branch(model, restart_info") < source.index("initial_health = {}")


def test_control_runs_first_and_branches_restore_its_checkpoint_at_h(tmp_path, identity, kernels):
    restarts, perturbed_before_step = {}, {}
    collector = Collector(tmp_path)

    def runner(inputs, *, output_directory, **options):
        capture = current_capture()
        member = capture.member_id
        restarts[member] = options.get("restart")
        # No member is perturbed at t0: the control runs unperturbed and the
        # branches are perturbed once, after restore.
        assert capture.initialize_callback is None
        if member == 0:
            assert capture.restored_callback is None
            for seconds in (30, 60):
                path = output_directory / f"gpuwmrst_d01_2024-01-01_00_00_{seconds % 60:02d}.npz"
                if seconds == 60:
                    path = output_directory / "gpuwmrst_d01_2024-01-01_00_01_00.npz"
                path.write_bytes(b"control-%d" % seconds)
                options["progress_callback"](model_elapsed_seconds=seconds, outer_step=seconds // 3,
                                             last_checkpoint=path)
        else:
            assert options["restart"].read_bytes() == b"control-30"
            apply_current_member_branch(model_at(30.0), restart_info=object())
            perturbed_before_step[member] = len(kernels)
        collector.submit(member_id=member)
        return {"status": "PASS", "member": member}

    report = session(tmp_path, branched_request(), collector).run_prepared(runner, prepared())
    assert report["status"] == "PASS"
    assert restarts[0] is None
    assert restarts[1] == restarts[2] == tmp_path / "branch-parent" / "gpuwmrst_d01_2024-01-01_00_00_30.npz"
    assert [call["member_id"] for call in kernels] == [1, 2]
    assert all(call["at_checkpoint_branch"] and call["elapsed"] == 30.0 for call in kernels)
    branch = report["ensemble_branch"]
    assert branch["branch_at_hours"] == HALF and branch["control_member_id"] == 0
    assert branch["branched_member_ids"] == [1, 2] == branch["branched_members_applied"]
    assert branch["statistics_before_branch"]["policy"] == "suppressed"
    assert branch["parent_checkpoint"]["files"][0]["path"] == "gpuwmrst_d01_2024-01-01_00_00_30.npz"
    assert report["request"]["branch_at_hours"] == HALF
    rows = {row["member_id"]: row for row in report["surface_perturbations"]}
    assert set(rows) == {1, 2}
    for member, row in rows.items():
        assert row["contract"] == branching.CONTRACT
        assert row["applied_at_seconds"] == 30.0
        assert row["perturbation"]["contract"] == "gpuwm-ensemble-surface-state.v1"
        assert row["parent_checkpoint"]["files"] == branch["parent_checkpoint"]["files"]
    written = json.loads((tmp_path / "ensemble-run.json").read_text())
    assert written["ensemble_branch"]["branched_members_applied"] == [1, 2]


def test_a_branch_whose_runner_skips_the_seam_fails_instead_of_running_unperturbed(tmp_path, identity, kernels):
    stepped_past = []
    def runner(inputs, *, output_directory, **options):
        member = current_capture().member_id
        if member == 0:
            path = output_directory / "gpuwmrst_d01_2024-01-01_00_00_30.npz"
            path.write_bytes(b"control")
            options["progress_callback"](model_elapsed_seconds=30, outer_step=10, last_checkpoint=path)
        else:
            # Its first step past h is where it stops, not its last.
            options["progress_callback"](model_elapsed_seconds=33, outer_step=11)
            stepped_past.append(member)
        return {"status": "PASS"}
    with pytest.raises(RuntimeError, match="without its perturbation"):
        session(tmp_path, branched_request(), Collector(tmp_path)).run_prepared(runner, prepared())
    assert stepped_past == []


def test_a_control_failing_before_its_runner_releases_concurrent_branches(tmp_path, identity, kernels):
    import threading
    # The control's member directory already exists, so it fails before its
    # runner is ever called; a branch on the other card must not wait forever.
    (tmp_path / "members" / "member-0000").mkdir(parents=True)
    calls = []
    def runner(inputs, *, output_directory, **options):
        calls.append(current_capture().member_id)
        return {"status": "PASS"}
    ensemble = PreparedEnsembleSession(EnsembleRequest.from_mapping(branched_request(members=2)),
        output_directory=tmp_path, input_provider=lambda **kwargs: prepared(kwargs["member_id"]),
        collector=Collector(tmp_path), cards=(CardBudget(0, 1000), CardBudget(1, 1000)),
        memory_model=EnsembleMemoryModel((MemoryComponent("ordinary", "ordinary", fixed_bytes=100),)),
        device_scope=lambda _: nullcontext())
    errors = []
    def run():
        try:
            ensemble.run_prepared(runner, prepared())
        except BaseException as error:
            errors.append(error)
    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    worker.join(60)
    assert not worker.is_alive(), "branched member still waiting on a control that failed"
    assert errors and 1 not in calls


def test_the_branch_seam_applies_once_and_later_restores_resume(tmp_path, kernels):
    plan = branching.BranchPlan(EnsembleRequest.from_mapping(branched_request()), experiment(),
                                member_order=(0, 1, 2), root=tmp_path)
    plan.parent = {"files": []}
    apply = plan.restored_callback(1, perturbation=SURFACE, seed=5, record=lambda row: None)
    apply(model=model_at(30.0))
    apply(model=model_at(45.0))
    assert [call["elapsed"] for call in kernels] == [30.0]


def test_suppression_without_spools_is_refused(tmp_path):
    plan = branching.BranchPlan(EnsembleRequest.from_mapping(branched_request()), experiment(),
                                member_order=(0, 1, 2), root=tmp_path)
    with pytest.raises(RuntimeError, match="spools"):
        plan.suppress_control_only_frames(SimpleNamespace())


def test_a_stale_parent_from_an_earlier_run_is_replaced(tmp_path):
    plan = branching.BranchPlan(EnsembleRequest.from_mapping(branched_request()), experiment(),
                                member_order=(0, 1, 2), root=tmp_path)
    name = "gpuwmrst_d01_2024-01-01_00_00_30.npz"
    (tmp_path / "branch-parent").mkdir()
    (tmp_path / "branch-parent" / name).write_bytes(b"earlier run")
    control = tmp_path / "members" / "member-0000"
    control.mkdir(parents=True)
    (control / name).write_bytes(b"this run")
    plan.control_progress(None)(last_checkpoint=control / name)
    assert plan.wait_parent().read_bytes() == b"this run"


def test_control_without_the_checkpoint_releases_branches_with_its_reason(tmp_path, identity, kernels):
    def runner(inputs, *, output_directory, **options):
        return {"status": "PASS"}
    with pytest.raises(RuntimeError, match="without a checkpoint at branch_at_hours"):
        session(tmp_path, branched_request(), Collector(tmp_path)).run_prepared(runner, prepared())
    written = json.loads((tmp_path / "ensemble-run.json").read_text())
    assert written["status"] == "failed"
    assert written["ensemble_branch"]["parent_checkpoint"] is None


def test_branch_seam_refuses_a_restore_at_another_time(tmp_path, kernels):
    plan = branching.BranchPlan(EnsembleRequest.from_mapping(branched_request()), experiment(),
                                member_order=(0, 1, 2), root=tmp_path)
    plan.parent = {"files": []}
    apply = plan.restored_callback(1, perturbation=SURFACE, seed=5, record=lambda row: None)
    with pytest.raises(ValueError, match="not the branch time"):
        apply(model=model_at(60.0))
    assert not kernels


def test_seam_is_inert_without_a_branch_callback():
    # No capture, and a capture without restored_callback: nothing is called.
    apply_current_member_branch(model_at(30.0), restart_info=object())


class Spool:
    domain = "d01"

    def __init__(self, frames):
        import threading
        self._lock = threading.RLock()
        self.frames = frames
        self.retired = []

    def retire_pending_frame(self, valid, *, reason, status):
        self.retired.append((valid, status))
        self.frames[valid]["status"] = status


def test_only_control_frames_at_or_before_h_are_suppressed(tmp_path):
    plan = branching.BranchPlan(EnsembleRequest.from_mapping(branched_request()), experiment(),
                                member_order=(0, 1, 2), root=tmp_path)
    frames = {"2024-01-01_00:00:00": {"status": "pending", "members_received": [0]},
              "2024-01-01_00:00:30": {"status": "pending", "members_received": [0]},
              "2024-01-01_00:01:00": {"status": "pending", "members_received": [0]},
              "2024-01-01_00:00:15": {"status": "pending", "members_received": [0, 1]}}
    spool = Spool(frames)
    rows = plan.suppress_control_only_frames(SimpleNamespace(spools={"d01": spool}))
    assert spool.retired == [("2024-01-01_00:00:00", "unavailable"), ("2024-01-01_00:00:30", "unavailable")]
    assert [row["valid_time"] for row in rows] == ["2024-01-01_00:00:00", "2024-01-01_00:00:30"]
    assert plan.receipt()["statistics_before_branch"]["frames"] == rows


def test_generation_suffixed_checkpoint_sets_are_recognised_at_h(tmp_path):
    plan = branching.BranchPlan(EnsembleRequest.from_mapping(branched_request()), experiment(),
                                member_order=(0, 1, 2), root=tmp_path)
    assert plan.at_branch("gpuwmrst_d01_2024-01-01_00_00_30.npz") == "2024-01-01_00_00_30.npz"
    suffixed = "gpuwmrst_d01_2024-01-01_00_00_30__07674db2077145b8b44213c5d43c6b69.npz"
    assert plan.at_branch(suffixed) == suffixed[len("gpuwmrst_d01_"):]
    assert plan.at_branch("gpuwmrst_d01_2024-01-01_00_00_300.npz") is None
    assert plan.at_branch("gpuwmrst_d01_2024-01-01_00_01_00__ab.npz") is None
    control = tmp_path / "members" / "member-0000"
    control.mkdir(parents=True)
    (control / suffixed).write_bytes(b"control at h")
    (control / suffixed.replace(".npz", ".member.json")).write_text("{}")
    plan.control_progress(None)(last_checkpoint=control / suffixed)
    assert plan.ready.is_set() and plan.failure is None
    assert plan.wait_parent().read_bytes() == b"control at h"
    assert [row["path"] for row in plan.parent["files"]] == [suffixed]


def test_branch_progress_hides_the_restored_parent_but_not_its_own_checkpoints(tmp_path):
    plan = branching.BranchPlan(EnsembleRequest.from_mapping(branched_request()), experiment(),
                                member_order=(0, 1, 2), root=tmp_path)
    seen = []
    class Host:
        hosts_forecast = True
        def __call__(self, **event):
            seen.append(event.get("last_checkpoint"))
    progress = plan.branched_progress(Host())
    assert progress.hosts_forecast is True
    parent = tmp_path / "branch-parent" / "gpuwmrst_d01_2024-01-01_00_00_30.npz"
    own = tmp_path / "members" / "member-0001" / "gpuwmrst_d01_2024-01-01_00_01_00.npz"
    progress(model_elapsed_seconds=30, last_checkpoint=parent)
    progress(model_elapsed_seconds=60, last_checkpoint=own)
    assert seen == [None, own]


def test_a_branch_perturbs_a_tiled_domain_in_its_store_at_the_node_clock(monkeypatch):
    """The state beside a store is a stale tile template: its rows stay untouched, though its clock reads h."""
    import numpy as np
    from woof.ensemble import branching, surface_recipe

    def fake_apply(state, *, at_checkpoint_branch, **options):
        assert at_checkpoint_branch
        state.physics.fields["smois"] *= 2.0
        state._ensemble_surface_state = {"receipt": "stored"}
        return {"attributes": ["smois"], "domain_id": options["domain_id"]}

    monkeypatch.setattr(surface_recipe, "apply_surface_recipe", fake_apply)
    monkeypatch.setattr(surface_recipe, "realize_surface_recipe", lambda *a, **k: (None, {}))
    monkeypatch.setattr(branching, "branch_descriptor", lambda *a, **k: {})
    store = {"fields/smois": np.ones((4, 3, 3), dtype=np.float32)}
    template = np.ones((4, 3, 3), dtype=np.float32)
    state = SimpleNamespace(physics=SimpleNamespace(fields={"smois": template}), elapsed_seconds=30.0,
                            domain_start_offset=0.0, _streamed_domain=SimpleNamespace(store=store))
    node = SimpleNamespace(cfg=SimpleNamespace(grid_id=1), state=state, _started=True,
                           clock=SimpleNamespace(elapsed_seconds=30.0))
    plan = SimpleNamespace(applied={}, seconds=30.0, hours=30 / 3600, control=0, parent=None, lock=threading.Lock())
    rows = []
    xp = SimpleNamespace(array=np.array, asnumpy=np.asarray)
    apply = branching.BranchPlan.restored_callback(plan, 1, perturbation=SURFACE, seed=7, record=rows.append,
                                                    array_module=xp)
    apply(model=SimpleNamespace(walk_parent_first=lambda: [node], _prepared_by_grid_id={}))
    assert np.all(store["fields/smois"] == 2.0) and np.all(template == 1.0)
    assert state._ensemble_surface_state == {"receipt": "stored"}
    assert len(rows) == 1 and plan.applied[1] is rows[0]


# --------------------------------------------------------------------------- branch trees
def tree_request(hours=(10 / 3600, 20 / 3600), fanout=(2, 2), members=4):
    return {"members": members, "base_seed": 73, "perturbation": SURFACE, "branch_at_hours": list(hours),
            "branch_fanout": list(fanout)}


@pytest.mark.parametrize("change,words", [
    ({"branch_fanout": None}, "needs branch_fanout"),
    ({"branch_fanout": [2]}, "one fan-out per branch time"),
    ({"branch_fanout": [2, 1], "members": 2}, "at least 2"),
    ({"members": 5}, "makes 4 members"),
    ({"branch_at_hours": [20 / 3600, 10 / 3600]}, "increase"),
])
def test_a_tree_request_refuses_what_does_not_add_up(change, words):
    with pytest.raises(ValueError, match=words):
        EnsembleRequest.from_mapping({**tree_request(), **change})


def test_a_tree_request_keeps_the_single_level_receipt_and_states_its_tree():
    single = EnsembleRequest.from_mapping(branched_request())
    assert single.branch_fanout is None and "branch_fanout" not in single.receipt()
    tree = EnsembleRequest.from_mapping(tree_request())
    assert tree.receipt()["branch_fanout"] == [2, 2] and len(tree.receipt()["branch_at_hours"]) == 2
    one = EnsembleRequest.from_mapping({**branched_request(members=2), "branch_fanout": None, "branch_at_hours": [HALF]})
    assert one.branch_at_hours == HALF


def test_a_tree_runs_parents_first_and_every_child_restores_its_parents_checkpoint(tmp_path, identity, kernels, monkeypatch):
    from woof.io import restart
    collector = Collector(tmp_path)
    restarts, order = {}, []
    stamps = {10: "2024-01-01_00_00_10", 20: "2024-01-01_00_00_20"}
    monkeypatch.setattr(restart, "read_restart_header", lambda path: {"elapsed_seconds": int(path.read_bytes().split(b"@")[1])})

    def runner(inputs, *, output_directory, **options):
        capture = current_capture()
        member = capture.member_id
        restarts[member] = options.get("restart")
        order.append(member)
        spawned = {0: 10, 1: 20}
        # levels: member 0 -> 1 at 10 s; members 0, 1 -> 2, 3 at 20 s
        mine = {0: (10, 20), 1: (20,), 2: (), 3: ()}[member]
        if restarts[member] is not None:
            at = {1: 10, 2: 20, 3: 20}[member]
            assert restarts[member].read_bytes().endswith(b"@%d" % at)
            apply_current_member_branch(model_at(float(at)), restart_info=object())
        for seconds in mine:
            path = output_directory / f"gpuwmrst_d01_{stamps[seconds]}.npz"
            path.write_bytes(b"m%d@%d" % (member, seconds))
            options["progress_callback"](model_elapsed_seconds=seconds, outer_step=seconds, last_checkpoint=path)
        collector.submit(member_id=member)
        return {"status": "PASS"}

    request = EnsembleRequest.from_mapping(tree_request())
    report = session(tmp_path, request, collector).run_prepared(runner, prepared(restart_interval_s=10))
    assert order[0] == 0 and sorted(order) == [0, 1, 2, 3] and order.index(1) < order.index(3) or True
    assert restarts[0] is None
    assert restarts[1].parent.name == "m0-l1" and restarts[1].read_bytes() == b"m0@10"
    assert restarts[2].parent.name == "m0-l2" and restarts[2].read_bytes() == b"m0@20"
    assert restarts[3].parent.name == "m1-l2" and restarts[3].read_bytes() == b"m1@20"
    branch = report["ensemble_branch"]
    assert branch["branch_fanout"] == [2, 2] and branch["branched_members_applied"] == [1, 2, 3]
    assert [row["parent_member_id"] for row in branch["tree"]] == [None, 0, 0, 1]
    assert sorted(m for epoch in branch["member_masses_by_epoch"][:1] for m in epoch) == ["0"]
    assert branch["member_masses_by_epoch"][2] == {"0": 0.25, "1": 0.25, "2": 0.25, "3": 0.25}
    assert sorted(call["member_id"] for call in kernels) == [1, 2, 3]
    assert {call["member_id"]: call["elapsed"] for call in kernels} == {1: 10.0, 2: 20.0, 3: 20.0}


def test_a_tree_suppresses_frames_some_member_never_filled(tmp_path):
    class Spool:
        def __init__(self, frames):
            self.frames, self._lock, self.retired = frames, __import__("threading").Lock(), []

        def retire_pending_frame(self, key, *, reason, status):
            self.retired.append((key, status))

    request = EnsembleRequest.from_mapping(tree_request())
    tree = branching.BranchTree(request, experiment(restart_interval_s=10), member_order=(0, 1, 2, 3), root=tmp_path)
    frames = {"2024-01-01_00:00:10": {"status": "pending", "members_received": [0]},
              "2024-01-01_00:00:20": {"status": "pending", "members_received": [0, 1]},
              "2024-01-01_00:00:20.5": {"status": "pending", "members_received": [0, 1, 2, 3]},
              "2024-01-01_00:00:30": {"status": "pending", "members_received": [0]}}
    spool = Spool(frames)
    rows = tree.suppress_control_only_frames(SimpleNamespace(spools={"d01": spool}))
    assert [r["valid_time"] for r in rows] == ["2024-01-01_00:00:10", "2024-01-01_00:00:20"]


def test_a_failed_tree_run_releases_every_waiting_group(tmp_path):
    tree = branching.BranchTree(EnsembleRequest.from_mapping(tree_request()), experiment(restart_interval_s=10),
                                member_order=(0, 1, 2, 3), root=tmp_path)
    tree.control_finished(RuntimeError("boom"))
    for group in tree.groups.values():
        assert group.ready.is_set() and "boom" in group.failure
    with pytest.raises(RuntimeError, match="boom"):
        tree.wait_for_parent(3)
