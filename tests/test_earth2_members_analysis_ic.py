"""Noise-member batches started from an Earth-2 analysis, at a whole hour or a minute; no GPU or network."""
from datetime import datetime
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from woof import earth2_members as members
from woof import earth2_run

CYCLE = datetime(2026, 11, 5, 7, 40)
IDS = ["n0333", "n0334"]


def _batch(tmp_path, monkeypatch, *, analyses):
    """acquire_batch with the runner, donor, staging and analyses replaced; returns (kwargs, calls)."""
    from woof import era5_arco
    calls = {"runner": [], "donor": [], "analysis": []}
    # upstream 1.2.10's model_python(row) calls earth2_python(row) or earth2_python(extras=...)
    monkeypatch.setattr(earth2_run, "earth2_python", lambda *a, **k: "isolated-python")
    monkeypatch.delenv("WOOF_EARTH2_STAGE_PREFIX", raising=False)

    def analysis(**kwargs):
        calls["analysis"].append(kwargs)
        frame = Path(kwargs["out"]) / "ic-analysis" / f"{kwargs['cycle']:%Y%m%dT%H%M}" / "frame.nc"
        frame.parent.mkdir(parents=True, exist_ok=True)
        frame.write_bytes(analyses)
        valid = f"{kwargs['cycle']:%Y-%m-%dT%H:%M:%S}"
        return ({"frames": {valid: str(frame)}, "analysis": "healda-v2", "model": kwargs["model_id"]},
                {"model": "healda-v2", "source": "earth2-healda-v2", "cycle": kwargs["cycle"].isoformat(),
                 "analyses": [{"valid": kwargs["cycle"].isoformat(), "frame": str(frame),
                               "sha256": members.sha256(frame), "lead_hours": 0}]})

    def run(argv, *, stdout, stderr):
        request = json.loads(Path(argv[-1]).read_text())
        calls["runner"].append(request)
        for path, seed in zip(request["member_outputs"], request["seeds"]):
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            Path(path).write_bytes(str(seed).encode())
        stdout.write(json.dumps({"weights": {"revision": "abc"}, "batch_size": 2,
                                 "batch_memory": {"sub_batches": 1}, "inference_seconds": 1.,
                                 "peak_gpu_gib": 1.}) + "\n")
        return SimpleNamespace(returncode=0)

    def donor(**kwargs):
        calls["donor"].append(kwargs["cycle"])
        path = Path(kwargs["out"]) / "era5-combined.nc"
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(b"shared")
        return path

    class Pool:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def map(self, operation, jobs):
            return map(operation, jobs)

    def stage(job):
        root, member, *_ = job
        path = Path(root) / member / members.FORECAST
        return {"id": member, "forecast": str(path), "forecast_sha256": members.sha256(path)}

    monkeypatch.setattr(earth2_run, "analysis_initial_conditions", analysis)
    monkeypatch.setattr(members.subprocess, "run", run)
    monkeypatch.setattr(era5_arco, "retrieve_era5_arco", donor)
    monkeypatch.setattr(members, "ProcessPoolExecutor", Pool)
    monkeypatch.setattr(members, "_stage_member", stage)
    return dict(model="fcn3", cycle=CYCLE, hours=6, area=[20, 120, 30, 140], out=tmp_path,
                members=IDS, workers=2, ic_source="earth2-healda-v2"), calls


def test_minute_batch_starts_every_member_from_the_analysis(tmp_path, monkeypatch):
    kwargs, calls = _batch(tmp_path, monkeypatch, analyses=b"healda 07:40")
    receipt = members.acquire_batch(**kwargs)
    request, = calls["runner"]
    assert request["ic_class"] == "WoofAnalysis"
    assert request["init"] == "2026-11-05T07:40:00"
    assert list(request["ic_kwargs"]["frames"]) == ["2026-11-05T07:40:00"]
    assert request["seeds"] == [333, 334]
    assert calls["donor"] == [datetime(2026, 11, 5, 7)]  # the hourly donor at or before the minute
    assert receipt["ic_analysis"]["source"] == "earth2-healda-v2"
    assert receipt["identity"]["ic_analysis"]["source"] == "earth2-healda-v2"
    # The second member fetch reuses the batch (its analyses reuse too); other analyses do not.
    assert members.acquire_batch(**kwargs) == receipt
    assert len(calls["runner"]) == 1
    _batch(tmp_path, monkeypatch, analyses=b"other analysis")
    with pytest.raises(ValueError, match="different Earth-2 batch identity"):
        members.acquire_batch(**kwargs)


def test_whole_hour_batch_from_an_hourly_source_keeps_its_identity(tmp_path, monkeypatch):
    kwargs, calls = _batch(tmp_path, monkeypatch, analyses=b"unused")
    receipt = members.acquire_batch(**dict(kwargs, cycle=datetime(2026, 11, 5, 6), ic_source=None))
    assert calls["analysis"] == [] and "ic_analysis" not in receipt
    assert "ic_analysis" not in receipt["identity"]
    assert receipt["identity"]["ic_class"] == calls["runner"][0]["ic_class"] != "WoofAnalysis"


def test_minute_batch_from_an_hourly_source_is_refused_by_name(tmp_path, monkeypatch):
    kwargs, calls = _batch(tmp_path, monkeypatch, analyses=b"unused")
    with pytest.raises(ValueError, match="hourly analysis and cannot start a forecast off the hour"):
        members.acquire_batch(**dict(kwargs, ic_source=None))
    with pytest.raises(ValueError, match="--earth2-ic-analysis gives an analysis"):
        members.acquire_batch(**dict(kwargs, cycle=datetime(2026, 11, 5, 6), ic_source="era5",
                                     ic_analysis=[str(tmp_path)]))
    assert calls["runner"] == [] and calls["analysis"] == []


def test_a_row_the_analysis_cannot_feed_is_refused_before_any_run(tmp_path, monkeypatch):
    kwargs, calls = _batch(tmp_path, monkeypatch, analyses=b"unused")
    monkeypatch.setattr(earth2_run, "analysis_ic_refusal", lambda *a: "grid mismatch (test)")
    with pytest.raises(ValueError, match="grid mismatch"):
        members.acquire_batch(**kwargs)
    assert calls["analysis"] == [] and calls["runner"] == []


def _verified_setup(tmp_path, *, ic_analysis):
    netcdf = pytest.importorskip("netCDF4")
    path = tmp_path / "earth2-f0000.nc"
    with netcdf.Dataset(path, "w") as data:
        data.setncattr("earth2_member", 0)
        data.setncattr("earth2_generation_seed", 333)
    forecasts = [{"path": str(path), "sha256": members.sha256(path)}]
    donor = tmp_path / "donor.nc"
    donor.write_bytes(b"shared donor")
    receipt = {"schema": members.SCHEMA, "model": "fcn3", "weights": {"revision": "abc"},
               "identity": {"cycle": CYCLE.isoformat(), "members": ["n0333"]},
               "members": [{"id": "n0333", "seed": 333, "forecasts": forecasts}],
               "donor": {"path": str(donor), "sha256": members.sha256(donor)}}
    if ic_analysis:
        receipt["ic_analysis"] = {"source": ic_analysis}
    batch = tmp_path / members.RECEIPT
    batch.write_text(json.dumps(receipt))
    handoff = members.publish_handoff(tmp_path / "handoff", [path], donor, source="earth2-fcn3",
                                      cycle=CYCLE, member="n0333", batch_receipt=batch)
    return handoff


def test_minute_member_handoff_keeps_the_minute_and_checks_the_analysis(tmp_path):
    from woof.member_grammar import MemberIdentityRefusal
    handoff = _verified_setup(tmp_path, ic_analysis="earth2-healda-v2")
    assert handoff["cycle"] == "2026-11-05T07:40"
    hints = {"source": "earth2-fcn3", "cycle": "2026-11-05T07:40", "member": "n0333",
             "earth2_batch_root": str(tmp_path), "earth2_ic_source": "healda-v2"}
    verified = earth2_run.verify_handoff(hints, handoff, out=tmp_path / "verified")
    assert verified["seed"] == 333
    with pytest.raises(MemberIdentityRefusal, match="not \\[fetch\\].earth2_ic_source = earth2-aida"):
        earth2_run.verify_handoff(dict(hints, earth2_ic_source="earth2-aida"), handoff, out=tmp_path / "r1")
    with pytest.raises(ValueError, match="hourly analysis and cannot start"):
        earth2_run.verify_handoff(dict(hints, earth2_ic_source=None), handoff, out=tmp_path / "r2")


def test_minute_handoff_from_a_batch_without_an_analysis_is_refused(tmp_path):
    from woof.member_grammar import MemberIdentityRefusal
    handoff = _verified_setup(tmp_path, ic_analysis=None)
    hints = {"source": "earth2-fcn3", "cycle": "2026-11-05T07:40", "member": "n0333",
             "earth2_batch_root": str(tmp_path), "earth2_ic_source": "earth2-healda-v2"}
    with pytest.raises(MemberIdentityRefusal, match="started from its hourly analysis"):
        earth2_run.verify_handoff(hints, handoff, out=tmp_path / "r")


def test_fetch_door_hands_the_analysis_to_the_noise_batch(monkeypatch, tmp_path):
    seen = {}

    def fetch_member(args, **kwargs):
        seen.update(kwargs)

    monkeypatch.setattr(members, "fetch_member", fetch_member)
    args = SimpleNamespace(source="earth2-fcn3", model=None, cycle="2026-11-05T07:40", hours=6,
                           out=str(tmp_path / "m"), member="n0333", earth2_members="n0333,n0334",
                           earth2_ic_source="earth2-healda-v2", earth2_ic_analysis=None,
                           area="20,120,30,140", point=None, radius_km=None, preset=None)
    assert earth2_run.fetch(args) == 0
    assert seen["cycle"] == CYCLE and seen["ic_source"] == "earth2-healda-v2"
    assert seen["obs_source"] == "nnja" and seen["ic_analysis"] == []
    with pytest.raises(ValueError, match="hourly analysis and cannot start"):
        earth2_run.fetch(SimpleNamespace(**dict(vars(args), earth2_ic_source=None)))


def test_analysis_settings_reach_the_analyses_and_the_identity(tmp_path, monkeypatch):
    kwargs, calls = _batch(tmp_path, monkeypatch, analyses=b"healda 07:40")
    receipt = members.acquire_batch(**dict(kwargs, obs_source="wis2", amv_direct=("goes",),
                                           da_options={"half_width": 1.0, "background": None}))
    seen, = calls["analysis"]
    assert seen["obs_source"] == "wis2" and seen["amv_direct"] == ("goes",)
    assert seen["da_options"]["half_width"] == 1.0
    assert receipt["identity"]["ic_analysis"]["da_options"] == {"half_width": 1.0}
    with pytest.raises(ValueError, match="analysis settings .* apply only to a batch started"):
        members.acquire_batch(**dict(kwargs, cycle=datetime(2026, 11, 5, 6), ic_source=None, obs_source="wis2"))


def test_fetch_door_refuses_analysis_ensemble_words_on_a_noise_batch(monkeypatch, tmp_path):
    monkeypatch.setattr(members, "fetch_member", lambda *a, **k: None)
    args = SimpleNamespace(source="earth2-fcn3", model=None, cycle="2026-11-05T06", hours=6,
                           out=str(tmp_path / "m"), member="n0333", earth2_members="n0333,n0334",
                           earth2_ic_source=None, earth2_ic_analysis=None, area="20,120,30,140",
                           point=None, radius_km=None, preset=None)
    with pytest.raises(ValueError, match="noise-member batch starts every member from one analysis"):
        earth2_run.fetch(SimpleNamespace(**dict(vars(args), da_obs_thin=0.8)))
    with pytest.raises(ValueError, match="name it with --earth2-ic-source"):
        earth2_run.fetch(SimpleNamespace(**dict(vars(args), earth2_obs="wis2")))
    assert earth2_run.fetch(args) == 0


def _recipe_config(tmp_path, cycle, start):
    import tomllib
    from woof.toml_document import emit_experiment_toml
    repo = Path(__file__).resolve().parents[1]
    raw = tomllib.loads((repo / "configs/gfs_12km_quickstart.toml").read_text())
    raw["ensemble"] = {"sources": [{"source": "earth2-fcn3", "members": 2}]}
    raw["fetch"] = dict(raw["fetch"], source="earth2-fcn3", cycle=cycle, earth2_ic_source="earth2-healda-v2")
    raw["experiment"]["start_time"] = start
    path = tmp_path / "experiment.toml"
    path.write_text(emit_experiment_toml(raw))
    path.with_suffix(".namelist.wps").write_bytes((repo / "configs/gfs_12km_quickstart.namelist.wps").read_bytes())
    return path


def test_wrf_recipe_binds_the_analysis_ic_into_every_noise_member_fetch(tmp_path):
    import tomllib
    from woof.ensemble.wofs_recipe import WofsOptions, expand_config
    path = _recipe_config(tmp_path, "2026-11-05T06", datetime(2026, 11, 5, 6))
    target, _ = expand_config(path, WofsOptions(members=2, base_seed=333))
    fetches = tomllib.loads(target.read_text())["ensemble"]["member_fetches"]
    assert [row["member"] for row in fetches] == IDS
    assert {row["earth2_ic_source"] for row in fetches} == {"earth2-healda-v2"}
    assert {row["earth2_members"] for row in fetches} == {"n0333,n0334"}


def test_wrf_recipe_at_a_minute_is_still_refused_by_name(tmp_path):
    # The recipe layer (time-lagged rungs, lead windows, member configurations) is whole-hour; a minute
    # start runs one member at a time (woof fetch --member n0333 --earth2-members ...) until it is not.
    from woof.ensemble.wofs_recipe import WofsOptions, expand_config
    path = _recipe_config(tmp_path, "2026-11-05T07:40", datetime(2026, 11, 5, 7, 40))
    with pytest.raises(ValueError, match="source recipes need whole-hour valid times"):
        expand_config(path, WofsOptions(members=2, base_seed=333))


def test_a_completed_fetch_cannot_seed_an_analysis_batch(tmp_path, monkeypatch):
    kwargs, calls = _batch(tmp_path, monkeypatch, analyses=b"unused")
    with pytest.raises(ValueError, match="cannot reuse one"):
        members.acquire_batch(**dict(kwargs, completed=tmp_path / "done"))
    assert calls["analysis"] == [] and calls["runner"] == []
