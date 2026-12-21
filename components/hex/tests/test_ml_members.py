"""ML global ensemble members (Earth-2 generated rows) driving hex regional members (B9 ML-1).

``woof hex regional --source earth2-fcn3 --members n0333-n0334,earth2-aifs-ens:n0333,gfs``: members of several
generated rows and physics rows in one regional ensemble, named by the noise ids the WRF side uses, every generated
model and cycle made in one card job, and a roster with ML members labelled (family, weights, attribution).
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from woof.hex import init_sources as src
from woof.hex import regional_ensemble as re_
from woof.hex.member_spec import (ALL_LIMIT, MemberSpecRefusal, member_tag, parse_member_spec, parse_one_member,
                                  published_words)

CASE = ("--point=41.5,-75.0", "--radius-km", "220", "--fine-dx-m", "12000", "--background-km", "96",
        "--cycle", "2025-06-15T00", "--hours", "12", "--forecast-arg=--physics-suite=convection_permitting")


def _row(name):
    return src.resolve_source(src.load_table(), name)


def _args(*words):
    parser = re_.regional_parser()
    from woof.hex.cli import _fold_stochastic_switches
    args = parser.parse_args(list(words))
    _fold_stochastic_switches(args)
    return args


# ---------------------------------------------------------------------------
# member words: noise ids shared with WRF
# ---------------------------------------------------------------------------
def test_a_generated_member_is_named_by_the_noise_id_wrf_uses():
    from woof.earth2_members import ensemble_members

    fcn3 = _row("earth2-fcn3")
    # member k of the row is seed first_seed + k on both engines: hex member 0 is WRF's n0333
    wrf = ensemble_members(provider="fcn3", members=3)
    assert [member_tag(fcn3, k) for k in range(3)] == list(wrf) == ["n0333", "n0334", "n0335"]
    assert parse_one_member("n0334", fcn3) == parse_one_member("1", fcn3) == parse_one_member("m1", fcn3) == 1
    assert published_words(fcn3) == "generated: noise ids n0333..n1332"
    with pytest.raises(MemberSpecRefusal, match="generated: noise ids n0333..n1332"):
        parse_one_member("n0100", fcn3)                    # below the first seed
    with pytest.raises(MemberSpecRefusal):
        parse_one_member("n1333", fcn3)                    # past the population


def test_a_spec_mixes_generated_models_and_physics_rows_with_distinct_keys():
    table = src.load_table()
    refs = parse_member_spec("n0333-n0334, earth2-aifs-ens:n0333-n0334, gfs", _row("earth2-fcn3"), table)
    assert [r.key for r in refs] == ["fcn3-n0333", "fcn3-n0334", "aifs-ens-n0333", "aifs-ens-n0334", "gfs"]
    assert [(r.row, r.number, r.tag) for r in refs[1:3]] == [("earth2-fcn3", 1, "n0334"), ("earth2-aifs-ens", 0, "n0333")]
    # ROW:MEMBERS takes any ensemble row too, and the start row itself
    refs = parse_member_spec("gefs:1-2,earth2-fcn3:n0335", _row("earth2-fcn3"), table)
    assert [r.key for r in refs] == ["gep01", "gep02", "fcn3-n0335"]
    with pytest.raises(MemberSpecRefusal, match="names fcn3-n0333 twice"):
        parse_member_spec("n0333,earth2-fcn3:n0333", _row("earth2-fcn3"), table)
    with pytest.raises(MemberSpecRefusal, match="'gfs' names no ensemble or generated row"):
        parse_member_spec("gfs:1", _row("earth2-fcn3"), table)


def test_all_on_a_thousand_seed_population_is_refused_with_a_range_to_name():
    table = src.load_table()
    with pytest.raises(MemberSpecRefusal, match=r"'all' would be 1000 members of earth2-fcn3 .*name a range, e\.g\. "
                                                r"n0333-n0340"):
        parse_member_spec("all", _row("earth2-fcn3"), table)
    with pytest.raises(MemberSpecRefusal, match="would be 1000 members of earth2-aifs-ens"):
        parse_member_spec("gfs,earth2-aifs-ens:all", _row("earth2-fcn3"), table)
    assert ALL_LIMIT >= 31                              # GEFS's 31 members still expand
    assert len(parse_member_spec("all", _row("gefs"), table)) == 31


# ---------------------------------------------------------------------------
# the plan: ML block, family, generation folder
# ---------------------------------------------------------------------------
def test_ml_members_carry_their_model_seed_licence_and_one_generation_folder(tmp_path):
    args = _args(*CASE, "--source", "earth2-fcn3", "--work-dir", str(tmp_path),
                 "--members", "n0333-n0334,earth2-aifs-ens:n0333,gfs")
    _, requests = re_.member_requests(args, tmp_path)
    by = {r["key"]: r for r in requests}
    assert [r["parent_family"] for r in requests] == ["ai", "ai", "ai", "physics"]
    ml = by["fcn3-n0334"]["ml"]
    assert (ml["model"], ml["noise_id"], ml["seed"], ml["member_index"]) == ("fcn3", "n0334", 334, 1)
    # a 6 h spinup: the model starts one step before the hex start
    assert ml["inference_cycle"] == "2025-06-14T18" and ml["earth2_input"] == [str(tmp_path / "earth2" / "fcn3-20250614T18")]
    assert by["fcn3-n0333"]["ml"]["earth2_input"] == ml["earth2_input"]
    aifs = by["aifs-ens-n0333"]["ml"]
    assert aifs["licence"]["weights"] == "CC BY 4.0" and "ECMWF" in aifs["attribution"]
    # AIFS starts from the IFS analysis, as WRF's AIFS members do; FCN3 keeps the row's ERA5
    assert (aifs["ic_source"], ml["ic_source"]) == ("ifs", "era5")
    assert "ml" not in by["gfs"]
    parser = re_.regional_parser()
    argv = re_.member_argv(args, by["fcn3-n0334"], [], parser)
    assert "--member=1" in argv and f"--earth2-input={tmp_path / 'earth2' / 'fcn3-20250614T18'}" in argv
    assert not any("earth2-input" in word for word in re_.member_argv(args, by["gfs"], [], parser))
    # only a member whose start differs from its row's declared one carries the word
    assert not any("earth2-ic-source" in word for word in argv)
    assert "--earth2-ic-source=ifs" in re_.member_argv(args, by["aifs-ens-n0333"], [], parser)
    chosen = _args(*CASE, "--source", "earth2-aifs-ens", "--work-dir", str(tmp_path), "--members", "n0333",
                   "--earth2-ic-source", "era5")
    _, (request,) = re_.member_requests(chosen, tmp_path)
    assert request["ml"]["ic_source"] == "era5"
    assert not any("earth2-ic-source" in w for w in re_.member_argv(chosen, request, [], parser))


def test_a_supplied_batch_is_read_never_generated(tmp_path):
    batch = tmp_path / "from-pb"
    args = _args(*CASE, "--source", "earth2-fcn3", "--work-dir", str(tmp_path / "run"), "--members", "n0333",
                 "--earth2-input", str(batch))
    _, (request,) = re_.member_requests(args, tmp_path / "run")
    assert request["ml"]["supplied"] and request["ml"]["earth2_input"] == [str(batch)]
    assert "earth2_input" in re_.MEMBER_DESTS        # the ensemble hands each member its own folder


def test_a_physics_only_roster_is_recorded_exactly_as_before(tmp_path):
    args = _args(*CASE, "--source", "gefs", "--work-dir", str(tmp_path), "--members", "1-2,gfs")
    _, requests = re_.member_requests(args, tmp_path)
    assert not any("parent_family" in r or "ml" in r for r in requests)
    planned = {"start_row": "gefs", "members": [dict(r, plan=_plan()) for r in requests]}
    record = re_.Record(tmp_path, planned, args)
    assert "weights" not in record.data and "attribution" not in record.data
    assert not any("parent_family" in m or "ml" in m for m in record.data["members"])


def _plan():
    return {"start_time": "2025-06-15_00:00:00", "hours": 12, "point_deg": [41.5, -75.0], "radius_km": 220.0,
            "fine_dx_m": 12000.0, "background_km": 96.0, "forecast_args": ["--physics-suite=convection_permitting"],
            "lead_hours": 0, "boundary_interval_hours": 6}


def test_a_mixed_roster_is_weighed_by_member_count_and_labelled_uncalibrated(tmp_path):
    args = _args(*CASE, "--source", "earth2-fcn3", "--work-dir", str(tmp_path), "--members", "n0333,gfs")
    _, requests = re_.member_requests(args, tmp_path)
    record = re_.Record(tmp_path, {"start_row": "earth2-fcn3", "members": [dict(r, plan=_plan()) for r in requests]},
                        args)
    assert record.data["weights"]["rule"] == "member-count"
    assert record.data["weights"]["calibration"] == "uncalibrated"
    assert record.data["attribution"] and "FCN3" in record.data["attribution"][0]
    fcn3, gfs = record.data["members"]
    assert (fcn3["parent_family"], gfs["parent_family"]) == ("ai", "physics")
    assert fcn3["ml"]["noise_id"] == "n0333" and "supplied" not in fcn3["ml"]
    # the products door splits families by parent_family and weighs each by its share of the members
    from woof.hex.ensemble_products import build_member_metadata
    meta = build_member_metadata(record.data["members"], [{"key": m["key"]} for m in record.data["members"]],
                                 record.data)
    assert [(m["family"], m["family_weight"]) for m in meta] == [("ai", 0.5), ("physics", 0.5)]


def test_a_mixed_roster_naming_no_physics_runs_the_gfs_ensemble_physics_and_says_so(tmp_path, monkeypatch):
    from woof.hex import regional_door

    words = [w for w in CASE if not w.startswith("--forecast-arg")]
    seen = []

    def plan(namespace):
        seen.append(list(namespace.forecast_arg))
        return {**_plan(), "drawn_shape": None, "mesh_row": None, "mesh_generator_argv": None,
                "forecast_args": list(namespace.forecast_arg), "paths": {"vertical_spec": "v.json"}}

    monkeypatch.setattr(regional_door, "plan", plan)
    args = _args(*words, "--source", "earth2-fcn3", "--work-dir", str(tmp_path), "--members", "n0333,gfs")
    planned = re_.plan_members(args)
    assert not any(m.get("refused") for m in planned["members"])
    flags = ["--physics-suite=convection_permitting", "--physics-mode=correct",
             "--physics-profile=hrrr-like-aerosol"]
    assert seen == [flags, flags] and "GFS ensemble's physics" in planned["physics_note"]
    # a named suite is kept, and a physics-only roster is untouched
    seen.clear()
    named = re_.plan_members(_args(*CASE, "--source", "earth2-fcn3", "--work-dir", str(tmp_path),
                                   "--members", "n0333,gfs"))
    assert "physics_note" not in named and seen == [["--physics-suite=convection_permitting"]] * 2
    seen.clear()
    plain = re_.plan_members(_args(*words, "--source", "gefs", "--work-dir", str(tmp_path), "--members", "1-2"))
    assert "physics_note" not in plain and seen == [[], []]
    # an all-ML roster keeps its row's own physics, as before ML-1 (no default change)
    seen.clear()
    ml_only = re_.plan_members(_args(*words, "--source", "earth2-fcn3", "--work-dir", str(tmp_path),
                                     "--members", "n0333-n0334"))
    assert "physics_note" not in ml_only and seen == [[], []]


def test_a_mixed_roster_whose_members_still_differ_is_refused_naming_the_difference(tmp_path, monkeypatch):
    from woof.hex import regional_door

    def plan(namespace):
        flags = ["--physics-suite=convection_permitting"] + (
            ["--physics-profile=hrrr-like-aerosol"] if namespace.source == "gfs" else [])
        return {**_plan(), "drawn_shape": None, "mesh_row": None, "mesh_generator_argv": None,
                "forecast_args": flags, "paths": {"vertical_spec": "v.json"}}

    monkeypatch.setattr(regional_door, "plan", plan)
    planned = re_.plan_members(_args(*CASE, "--source", "earth2-fcn3", "--work-dir", str(tmp_path),
                                     "--members", "n0333,gfs"))
    gfs = next(m for m in planned["members"] if m["key"] == "gfs")
    assert "forecast_args" in gfs["refused"] and "--physics-suite" in gfs["refused"]


# ---------------------------------------------------------------------------
# one card job per generated model and cycle
# ---------------------------------------------------------------------------
class _Status:
    def note(self, *a, **k): pass


class _Rec:
    def __init__(self):
        self.lost = {}
    def lose(self, key, stage, reason): self.lost[key] = (stage, reason)
    def save(self): pass


def _ml_request(tmp_path, key, model, index):
    return {"key": key, "plan": {**_plan(), "hours": 12},
            "ml": {"model": model, "inference_cycle": "2025-06-14T18", "ic_source": "era5", "spinup_hours": 6,
                   "member_index": index, "supplied": False,
                   "earth2_input": [str(tmp_path / "earth2" / f"{model}-20250614T18")]}}


def test_each_generated_model_runs_once_for_all_its_members_and_leads(tmp_path, monkeypatch):
    import woof.earth2_run as er

    calls = []

    def run_model(**kw):
        calls.append(kw)
        return {"stages": []}

    monkeypatch.setattr(er, "run_model", run_model)
    todo = [_ml_request(tmp_path, "fcn3-n0333", "fcn3", 0), _ml_request(tmp_path, "fcn3-n0335", "fcn3", 2),
            _ml_request(tmp_path, "aifs-ens-n0333", "aifs-ens", 0), {"key": "gfs", "plan": _plan()}]
    results, lost = re_._stage_generation({}, todo, _Rec(), _Status())
    assert not lost and len(calls) == 2
    fcn3 = next(c for c in calls if c["model"] == "fcn3")
    # 6 h spinup + the last boundary lead of a 12 h run on a 6 h step
    assert (fcn3["member"], fcn3["hours"], fcn3["area"]) == ([0, 2], 18, None)
    assert fcn3["cycle"] == datetime(2025, 6, 14, 18, tzinfo=timezone.utc)
    assert fcn3["out"] == tmp_path / "earth2" / "fcn3-20250614T18"


def test_a_generation_already_made_is_reused_and_one_that_falls_short_loses_only_its_members(tmp_path, monkeypatch):
    import woof.earth2_run as er

    monkeypatch.setattr(er, "run_model", lambda **kw: pytest.fail("a covering generation ran again"))
    folder = tmp_path / "earth2" / "fcn3-20250614T18"
    folder.mkdir(parents=True)
    (folder / er.RECEIPT).write_text(json.dumps({"model": "fcn3", "members": [0, 1, 2], "hours": 18,
                                                 "initial_condition_source": "era5"}))
    results, lost = re_._stage_generation({}, [_ml_request(tmp_path, "fcn3-n0333", "fcn3", 0)], _Rec(), _Status())
    assert results[str(folder)]["reused"] and not lost
    record = _Rec()
    results, lost = re_._stage_generation({}, [_ml_request(tmp_path, "fcn3-n0336", "fcn3", 3)], record, _Status())
    assert lost == {"fcn3-n0336"} and "remove it" in record.lost["fcn3-n0336"][1]
    other = _ml_request(tmp_path, "fcn3-n0333", "fcn3", 0)
    other["ml"]["ic_source"] = "ifs"
    record = _Rec()
    _, lost = re_._stage_generation({}, [other], record, _Status())
    assert lost == {"fcn3-n0333"} and "from ifs" in record.lost["fcn3-n0333"][1]


def test_a_failed_generation_loses_its_members_and_the_others_run(tmp_path, monkeypatch):
    import woof.earth2_run as er

    def run_model(**kw):
        if kw["model"] == "aifs-ens":
            raise RuntimeError("Earth2 runtime exited 1")
        return {}

    monkeypatch.setattr(er, "run_model", run_model)
    record = _Rec()
    _, lost = re_._stage_generation({}, [_ml_request(tmp_path, "fcn3-n0333", "fcn3", 0),
                                         _ml_request(tmp_path, "aifs-ens-n0333", "aifs-ens", 0)], record, _Status())
    assert lost == {"aifs-ens-n0333"} and "exited 1" in record.lost["aifs-ens-n0333"][1]


# ---------------------------------------------------------------------------
# init-source: a member's lead taken from the batch
# ---------------------------------------------------------------------------
def test_init_source_takes_a_member_from_the_matching_generation(tmp_path):
    from woof.earth2_run import RECEIPT

    row = _row("earth2-fcn3")
    when = datetime(2025, 6, 14, 18, tzinfo=timezone.utc)
    other, good = tmp_path / "aifs", tmp_path / "fcn3"
    for folder, model, members in ((other, "aifs-ens", [0, 1]), (good, "fcn3", [0, 1])):
        folder.mkdir()
        (folder / RECEIPT).write_text(json.dumps({"model": model, "cycle": "2025-06-14T18:00:00+00:00",
                                                  "members": members, "hours": 18,
                                                  "initial_condition_source": "era5"}))
    assert src.generation_reuse(row, when, 1, [tmp_path / "missing", other, good]) == good.absolute()
    assert src.generation_reuse(row, when, 2, [other, good]) is None
    assert src.generation_reuse(row, when.replace(hour=12), 1, [good]) is None
    # a batch started from another analysis is not this member's
    assert src.generation_reuse(row, when, 1, [good], ic_source="ifs") is None
    with pytest.raises(src.InitSourceRefusal, match="no --earth2-input folder holds fcn3 member 2"):
        src.generate(row, src.Cycle.parse("2025-06-15T00"), 0, 2, tmp_path / "out", reuse=[good])


def test_the_table_road_hands_licences_and_batches_only_to_a_generated_row(tmp_path, monkeypatch):
    from woof.hex import regional_door

    seen = []

    def run(argv, stdout=None, stderr=None):
        seen.append(argv)
        out = Path(argv[argv.index("--out-dir") + 1])
        (out / "MET:2025-06-15_00").write_bytes(b"")
        return argparse.Namespace(returncode=0)

    monkeypatch.setattr(regional_door.subprocess, "run", run)

    class Status:
        def note(self, *a, **k): pass

    for source, member_rows in (("earth2-fcn3", ["earth2-fcn3"]), ("gfs", [])):
        seen.clear()
        value = {"paths": {"met": str(tmp_path / source)}, "lead_hours": 0, "boundary_interval_hours": 6, "hours": 6,
                 "source": {"id": source}, "cycle": "2025-06-15T00", "member_rows": member_rows, "member": 1,
                 # the plan stage writes --earth2-input here (upstream 1.2.10: one forecast every hour reads)
                 **({"earth2_input": str(tmp_path / "batch")} if member_rows else {})}
        args = argparse.Namespace(workers=1, accept_licence=["CC BY 4.0"], earth2_input=tmp_path / "batch",
                                  earth2_ic_source="ifs")
        regional_door._stage_intermediate_from_table(args, value, Status())
        assert all(argv.count("--accept-licence") == 1 for argv in seen)
        assert all(("--earth2-input" in argv) == (source == "earth2-fcn3") for argv in seen)
        assert all(("--earth2-ic-source" in argv) == (source == "earth2-fcn3") for argv in seen)
        # a run that names neither writes the command it always wrote
        seen.clear()
        (tmp_path / source / "intermediate-receipt.json").unlink()
        value.pop("earth2_input", None)       # nor a plan made without --earth2-input
        regional_door._stage_intermediate_from_table(argparse.Namespace(workers=1), value, Status())
        assert not any("--accept-licence" in argv or "--earth2-ic-source" in argv for argv in seen)
        # upstream 1.2.10: a generated row's leads read the one forecast this stage made, and nothing else
        shared = str(tmp_path / source / "forecast")
        assert all(argv[argv.index("--earth2-input") + 1].startswith(shared)
                   for argv in seen if "--earth2-input" in argv)
        assert any("--earth2-input" in argv for argv in seen) == bool(member_rows)


def test_a_supplied_batch_that_falls_short_is_refused_before_any_member_runs(tmp_path, monkeypatch):
    import woof.earth2_run as er

    monkeypatch.setattr(er, "run_model", lambda **kw: pytest.fail("a supplied batch is never generated"))
    batch = tmp_path / "from-pb"
    batch.mkdir()
    (batch / er.RECEIPT).write_text(json.dumps({"model": "fcn3", "cycle": "2025-06-14T18:00:00+00:00",
                                                "members": [0, 1], "hours": 12, "forecast_start_hour": 0,
                                                "initial_condition_source": "era5"}))
    request = _ml_request(tmp_path, "fcn3-n0333", "fcn3", 0)
    request.update(row="earth2-fcn3")
    request["ml"].update(supplied=True, earth2_input=[str(batch)], noise_id="n0333")
    record = _Rec()
    _, lost = re_._stage_generation({}, [request], record, _Status())
    assert lost == {"fcn3-n0333"} and "to 18 h" in record.lost["fcn3-n0333"][1]   # 12 h held, 18 h needed
    (batch / er.RECEIPT).write_text(json.dumps({"model": "fcn3", "cycle": "2025-06-14T18:00:00+00:00",
                                                "members": [0, 1], "hours": 18, "forecast_start_hour": 0,
                                                "initial_condition_source": "era5"}))
    assert re_._stage_generation({}, [request], _Rec(), _Status())[1] == set()
    # a cropped batch cannot start a hex member (its start reads the whole globe)
    when = datetime(2025, 6, 14, 18, tzinfo=timezone.utc)
    (batch / er.RECEIPT).write_text(json.dumps({"model": "fcn3", "cycle": "2025-06-14T18:00:00+00:00",
                                                "members": [0], "hours": 18, "area": [20, 250, 50, 300],
                                                "initial_condition_source": "era5"}))
    assert src.generation_reuse(_row("earth2-fcn3"), when, 0, [batch]) is None


# ---------------------------------------------------------------------------
# licences and the starting analysis on the WRF side
# ---------------------------------------------------------------------------
def test_gencast_and_weathernext_run_by_default_with_their_credit():
    for name in ("earth2-gencast-mini", "earth2-weathernext2", "earth2-weathernext2-mini"):
        row = _row(name)
        assert row["license"]["default_enabled"] and "Google DeepMind" in row["license"]["attribution"]
        src.require_source_licences(row)                      # no --accept-licence needed
    from woof.earth2_licensing import attribution, model_row
    assert "CC BY 4.0" in attribution(*model_row("gencast-mini"))
    assert attribution(*model_row("fcn3")) is None           # Apache-2.0 asks for no credit line


def test_the_wrf_door_starts_aifs_rows_from_ifs_unless_told_otherwise():
    from woof.earth2_door import build_spec

    assert build_spec(model="aifs-ens", cycle="2025-06-15T00", hours=6)["ic_source"] == "ifs"
    assert build_spec(model="fcn3", cycle="2025-06-15T00", hours=6)["ic_source"] == "era5"
    assert build_spec(model="aifs-ens", cycle="2025-06-15T00", hours=6, ic_source="era5")["ic_source"] == "era5"


def test_a_rerun_from_another_start_analysis_does_not_keep_the_members_made_before(tmp_path):
    def record(*extra):
        args = _args(*CASE, "--source", "earth2-aifs-ens", "--work-dir", str(tmp_path), "--members", "n0333,gfs",
                     *extra)
        _, requests = re_.member_requests(args, tmp_path)
        rec = re_.Record(tmp_path, {"start_row": "earth2-aifs-ens",
                                    "members": [dict(r, plan=_plan()) for r in requests]}, args)
        return rec, {m["key"]: m for m in rec.data["members"]}

    rec, members = record()
    for member in members.values():
        member.update(init="init.nc", outcome="done")
    rec.save()
    _, again = record()
    assert again["aifs-ens-n0333"]["init"] == "init.nc" and again["gfs"]["init"] == "init.nc"
    _, other = record("--earth2-ic-source", "era5")
    assert other["aifs-ens-n0333"]["init"] is None and other["gfs"]["init"] == "init.nc"


def test_the_table_road_takes_a_composed_lead_with_its_receipt_beside_it(tmp_path, monkeypatch):
    from woof.hex import regional_door

    def run(argv, stdout=None, stderr=None):
        out = Path(argv[argv.index("--out-dir") + 1])
        met = out / "MET:2025-06-15_00"
        assert not met.exists()                                          # a composition refuses to overwrite
        met.write_bytes(b"")
        (out / "MET:2025-06-15_00.receipt.json").write_text("{}")      # what source-intermediate writes
        return argparse.Namespace(returncode=0)

    monkeypatch.setattr(regional_door.subprocess, "run", run)

    class Status:
        def note(self, *a, **k): pass

    value = {"paths": {"met": str(tmp_path / "met")}, "lead_hours": 0, "boundary_interval_hours": 6, "hours": 0,
             "source": {"id": "earth2-fcn3"}, "cycle": "2025-06-15T00", "member_rows": ["earth2-fcn3"], "member": 0}
    lead = tmp_path / "met" / "leads" / "f000"
    lead.mkdir(parents=True)
    (lead / "MET:2025-06-15_00").write_bytes(b"from an earlier attempt")
    regional_door._stage_intermediate_from_table(argparse.Namespace(workers=1), value, Status())
    assert (tmp_path / "met" / "MET:2025-06-15_00").is_symlink()
    assert (lead / "MET:2025-06-15_00").read_bytes() == b""          # the attempt rewrote the lead


def test_the_background_decode_carries_the_door_s_licences_and_earth2_batch(tmp_path, monkeypatch):
    # B9 gate (pb, 2026-12-14): the background half dropped --earth2-input, so each lead ran its own FCN3 job
    from woof.hex import regional_door

    args = argparse.Namespace(accept_licence=["cc-by-4.0"], earth2_input=tmp_path / "batch", earth2_ic_source="era5")
    words = regional_door._generation_words(args)
    plan = tmp_path / "regional-plan.json"
    plan.write_text(json.dumps({"hours": 3}))
    seen = []
    monkeypatch.setattr(regional_door, "_stage_intermediate_from_table", lambda a, value, status: seen.append(a))
    assert regional_door._decode_table_source([str(plan), "6", *words]) == 0
    assert seen[0].workers == 6 and seen[0].accept_licence == ["cc-by-4.0"]
    assert seen[0].earth2_input == str((tmp_path / "batch").absolute()) and seen[0].earth2_ic_source == "era5"
    assert regional_door._generation_words(argparse.Namespace()) == []


def test_a_batch_made_on_another_host_is_read_where_it_was_copied(tmp_path):
    # B9 ML-1 Metal gate (2026-12-15): a pb batch copied to the Mac kept pb's absolute paths in its receipt
    from woof.earth2_run import _rebased

    made = "/mnt/elsewhere/earth2/fcn3-20250614T18"
    saved = {"runner": {"output": f"{made}/earth2-fcn3.nc", "files": [{"path": f"{made}/m0000-f0000.nc"}],
                        "weight_cache": "/mnt/elsewhere/weights"},
             "donor": {"analysis": f"{made}/analysis/era5-combined.nc"}, "sibling": f"{made}-other/x.nc"}
    moved = _rebased(saved, tmp_path)
    assert moved["runner"]["files"][0]["path"] == f"{tmp_path}/m0000-f0000.nc"
    assert moved["donor"]["analysis"] == f"{tmp_path}/analysis/era5-combined.nc"
    assert moved["runner"]["weight_cache"] == "/mnt/elsewhere/weights"       # outside the batch: as written
    assert moved["sibling"] == f"{made}-other/x.nc"
    assert _rebased(saved, Path(made)) is saved                               # read where it was made: unchanged
