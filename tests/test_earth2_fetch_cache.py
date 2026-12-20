"""Cache integrity, clock and spatial provenance without model execution."""
import hashlib
import json
from pathlib import Path

import pytest

from woof import earth2_fetch_cache as cache, earth2_run
from woof.earth2_door import build_spec


def test_receipt_cache_checks_identity_coverage_and_bytes(tmp_path, monkeypatch):
    monkeypatch.setenv("WOOF_EARTH2_FETCH_CACHE", str(tmp_path / "index"))
    monkeypatch.delenv("WOOF_EARTH2_FETCH_RECEIPTS", raising=False)
    monkeypatch.setattr(earth2_run, "publish_handoffs", lambda receipt, out: None)
    spec = build_spec(model="fcn3", cycle="2024-09-24T12", hours=24, storm="auto", nest="2.5km")
    producer = tmp_path / "producer"
    producer.mkdir()
    files = []
    for lead in range(0, 49, 6):
        path = producer / f"frame-{lead}.nc"
        path.write_bytes(str(lead).encode())
        files.append(dict(path=str(path), member=0, lead_hours=lead,
                          sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    donor = producer / "donor.nc"
    donor.write_bytes(b"donor")
    parent = producer / "earth2-run.json"
    receipt = dict(schema="gpuwm-earth2-fetch-v2", model="fcn3", cycle=spec["cycle"],
                   model_row=earth2_run.resolve_model("fcn3")[1],
                   initial_condition_source="era5", members=[0], forecast_start_hour=0,
                   model_table_sha256="older-table-with-identical-model-row", hours=48,
                   runner=dict(files=files), donor=dict(supplements={"surface": str(donor)}))
    parent.write_text(json.dumps(receipt))
    request = producer / "earth2-request.json"
    request.write_text(json.dumps(dict(area=None)))
    assert cache.reuse(spec, tmp_path / "miss") is None
    monkeypatch.setenv("WOOF_EARTH2_FETCH_RECEIPTS", str(parent))
    reused = cache.reuse(spec, tmp_path / "shared")
    assert reused["model_table_sha256"] == "older-table-with-identical-model-row"
    assert reused["hours"] == 24
    assert len(reused["forecast"]) == 5
    assert reused["cache_reuse"]["parent_sha256"] == hashlib.sha256(parent.read_bytes()).hexdigest()
    cache.remember(spec, parent)
    donor.write_bytes(b"modified donor")
    monkeypatch.delenv("WOOF_EARTH2_FETCH_RECEIPTS")
    with pytest.raises(ValueError, match="donor or forecast hash differs"):
        cache.reuse(spec, tmp_path / "changed-donor")
    donor.write_bytes(b"donor")
    Path(files[0]["path"]).write_bytes(b"modified forecast")
    with pytest.raises(ValueError, match="forecast hash differs"):
        cache.reuse(spec, tmp_path / "changed-frame")
    Path(files[0]["path"]).write_bytes(b"0")
    request.write_text(json.dumps(dict(area=[10, 270, 30, 280])))
    with pytest.raises(ValueError, match="donor or forecast hash differs"):
        cache.reuse(spec, tmp_path / "cropped")
    donor.unlink()
    assert cache.reuse(spec, tmp_path / "retired") is None


def test_legacy_cache_checks_recorded_fields_and_native_clock_without_relabelling(tmp_path, monkeypatch):
    from woof import tc_tracks
    monkeypatch.setenv('WOOF_EARTH2_FETCH_CACHE', str(tmp_path / 'index'))
    spec = build_spec(model='fcn3', cycle='2024-09-24T12', hours=24, storm='auto', nest='2.5km')
    row = earth2_run.resolve_model('fcn3')[1]
    producer = tmp_path / 'legacy'
    producer.mkdir()
    forecast, analysis = producer / 'forecast.nc', producer / 'analysis.nc'
    forecast.write_bytes(b'forecast')
    analysis.write_bytes(b'analysis')
    old_row = {key: row[key] for key in ('earth2studio_class', 'profile', 'step_hours')}
    old_row['weights'] = {'host': 'huggingface', 'repository': 'nvidia/fourcastnet3'}
    receipt = dict(schema='gpuwm-earth2-fetch-v1', model='fcn3', model_row=old_row,
        initial_condition_source='era5', cycle=spec['cycle'], hours=72,
        forecast=str(forecast), analysis=str(analysis), profile=row['profile'],
        runner={'earth2studio': earth2_run.model_table()['runtime']['pinned_version']},
        wall_seconds=100.)
    parent = producer / 'earth2-run.json'
    parent.write_text(json.dumps(receipt))
    (producer / 'earth2-request.json').write_text(json.dumps(dict(area=None,
        model_class=row['earth2studio_class'], ic_class='ARCO', steps=12)))
    monkeypatch.setenv('WOOF_EARTH2_FETCH_RECEIPTS', str(parent))
    metadata = {'variables':{
        'time':{'values':[0], 'attrs':{'units':'hours since 2024-09-24T12:00:00+00:00'}},
        'lead_time':{'values':list(range(0,73,6)), 'attrs':{'units':'hours'}},
        'lat':{'values':[90,-90]}, 'lon':{'values':[0,359.75]}}}
    monkeypatch.setattr(tc_tracks, 'inventory', lambda *args: metadata)
    cache.remember(spec, parent)
    result = cache.reuse(spec, tmp_path / 'reused')
    assert result['schema'] == 'gpuwm-earth2-fetch-v1' and result['model_row'] == old_row
    assert result['legacy_compatibility']['checked_leads_hours'] == [0,6,12,18,24]
    compatibility = result['legacy_compatibility']
    assert compatibility['producer_weights'] == 'unknown'
    assert compatibility['producer_member_policy'] == 'unknown'
    assert 'runtime_defaults' not in compatibility
    # The earliest receipt may lack optional producer details and a request file.
    minimal = {key: receipt[key] for key in
               ('schema', 'model', 'cycle', 'hours', 'forecast', 'analysis')}
    minimal['area'] = None
    parent.write_text(json.dumps(minimal))
    request_path = producer / 'earth2-request.json'
    request_bytes = request_path.read_bytes()
    request_path.unlink()
    minimal_result = cache.reuse(spec, tmp_path / 'minimal', producer)
    assert minimal_result['legacy_compatibility']['checked_producer_fields'] == {}
    assert 'initial_condition_source' in minimal_result['legacy_compatibility']['unknown_producer_fields']
    assert minimal_result['cache_reuse']['verified_artifacts'][str(forecast)] == hashlib.sha256(b'forecast').hexdigest()
    minimal.pop('area')
    parent.write_text(json.dumps(minimal))
    with pytest.raises(ValueError, match='area is unknown'):
        cache.reuse(spec, tmp_path / 'unknown-area', producer)
    parent.write_text(json.dumps(dict(receipt, model_row=dict(old_row, step_hours=3))))
    request_path.write_bytes(request_bytes)
    with pytest.raises(ValueError, match='step_hours differs'):
        cache.reuse(spec, tmp_path / 'conflict', producer)
    parent.write_text(json.dumps(receipt))
    handoff = json.loads((tmp_path / 'reused/prep-arguments.json').read_text())
    assert handoff['argv'].count(str(forecast)) == 1 and handoff['unbound_supplement_roles'] == []
    analysis.write_bytes(b'changed')
    with pytest.raises(ValueError, match='donor or forecast hash differs'):
        cache.reuse(spec, tmp_path / 'changed')
    metadata['variables']['lead_time']['values'] = [0,12,24]
    with pytest.raises(ValueError, match='lead ladder differs'):
        cache.reuse(spec, tmp_path / 'missing')


def test_copied_receipt_rebases_only_retired_paths_and_preserves_hash_checks(tmp_path, monkeypatch):
    monkeypatch.setenv("WOOF_EARTH2_FETCH_CACHE", str(tmp_path / "index"))
    monkeypatch.setattr(earth2_run, "publish_handoffs", lambda receipt, out: None)
    spec = build_spec(model="fcn3", cycle="2024-09-24T12", hours=6, storm="auto", nest="2.5km")
    copied = tmp_path / "copied"
    copied.mkdir()
    old = tmp_path / "retired"
    entries = []
    for lead in (0, 6):
        data = str(lead).encode()
        (copied / f"frame-{lead}.nc").write_bytes(data)
        entries.append(dict(path=str(old / f"frame-{lead}.nc"), member=0, lead_hours=lead,
                            sha256=hashlib.sha256(data).hexdigest()))
    (copied / "analysis").mkdir()
    (copied / "analysis/donor.nc").write_bytes(b"analysis")
    parent = copied / "earth2-run.json"
    parent.write_text(json.dumps(dict(schema="gpuwm-earth2-fetch-v2", model="fcn3", cycle=spec["cycle"],
        model_row=earth2_run.resolve_model("fcn3")[1], initial_condition_source="era5", members=[0],
        forecast_start_hour=0, model_table_sha256=spec["table"]["sha256"], hours=6,
        runner=dict(files=entries), donor=dict(supplements={"surface":str(old / "analysis/donor.nc")}))))
    (copied / "earth2-request.json").write_text(json.dumps(dict(area=None, output=str(old / "forecast.nc"))))
    original = parent.read_bytes()
    monkeypatch.setenv("WOOF_EARTH2_FETCH_RECEIPTS", str(parent))
    reused = cache.reuse(spec, tmp_path / "job")
    assert reused["forecast"] == [str(copied / f"frame-{lead}.nc") for lead in (0, 6)]
    assert reused["artifact_relocation"]["paths"][str(old / "analysis/donor.nc")] == str(copied / "analysis/donor.nc")
    assert parent.read_bytes() == original
    (copied / "frame-6.nc").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="forecast hash differs"):
        cache.reuse(spec, tmp_path / "corrupt")


def test_explicit_input_checks_coverage_and_never_falls_back_to_inference(tmp_path, monkeypatch):
    from woof import earth2_job
    monkeypatch.setenv("WOOF_EARTH2_FETCH_CACHE", str(tmp_path / "index"))
    monkeypatch.setattr(earth2_run, "publish_handoffs", lambda receipt, out: None)
    spec = build_spec(model="fcn3", cycle="2024-09-24T12", hours=24, storm="auto", nest="2.5km")
    producer = tmp_path / "regional"
    producer.mkdir()
    files = []
    for lead in range(0, 73, 6):
        frame = producer / f"f{lead}.nc"
        frame.write_bytes(str(lead).encode())
        files.append(dict(path=str(frame), member=0, lead_hours=lead,
                          sha256=hashlib.sha256(frame.read_bytes()).hexdigest()))
    donor = producer / "analysis.nc"
    donor.write_bytes(b"donor")
    parent = producer / "earth2-run.json"
    receipt = dict(schema="gpuwm-earth2-fetch-v2", model="fcn3", cycle=spec["cycle"],
        model_row=earth2_run.resolve_model("fcn3")[1], initial_condition_source="era5",
        members=[0], forecast_start_hour=0, hours=72, runner=dict(files=files),
        donor=dict(supplements={"surface": str(donor)}))
    parent.write_text(json.dumps(receipt))
    original = parent.read_bytes()
    (producer / "earth2-request.json").write_text(json.dumps(dict(area=[0, 230, 55, 340])))
    # A regional superset covers the configured search in either cache form.
    monkeypatch.setenv("WOOF_EARTH2_FETCH_RECEIPTS", str(parent))
    implicit = cache.reuse(spec, tmp_path / "implicit")
    reused = cache.reuse(spec, tmp_path / "explicit", producer)
    coverage = reused["cache_reuse"]["coverage"]
    assert coverage["search_region"]["id"] == "forecast-area"
    assert coverage["search_region"]["area"] == [0, 230, 55, 340]
    assert implicit["cache_reuse"]["coverage"] == coverage
    assert coverage["search_region"]["basis"] == "receipt-checked regional forecast area"
    assert len(reused["forecast"]) == 5 and reused["hours"] == 24
    assert parent.read_bytes() == original
    config = tmp_path / "cyclone.toml"
    config.write_text('[fetch]\narea = "15,-92,30,-80"\n')
    cache.check_domain_coverage(reused, config)
    assert reused["cache_reuse"]["coverage"]["checked_domain_area"] == [15, -92, 30, -80]
    config.write_text('[fetch]\narea = "15,-140,30,-80"\n')
    with pytest.raises(ValueError, match="does not cover.*domain/corridor"):
        cache.check_domain_coverage(reused, config)
    assert cache.covers_area([0, 230, 55, 340], [15, -92, 30, -80])
    assert cache.covers_area([-90, 0, 90, 360], [-90, -180, 90, 180])
    assert cache.covers_area([0, 170, 55, 210], [5, 175, 30, -160])
    assert not cache.covers_area([0, 170, 55, 210], [5, -160, 30, 175])
    saved = tmp_path / "spec.json"
    saved.write_text(json.dumps(spec))
    def no_inference(**kwargs):
        pytest.fail("an incompatible explicit fetch must not start a model")
    monkeypatch.setattr(earth2_run, "run_model", no_inference)
    request = producer / "earth2-request.json"
    request.write_text(json.dumps(dict(area=[15, -90, 30, -80])))
    smaller = cache.reuse(spec, tmp_path / "smaller", producer)
    assert smaller["cache_reuse"]["coverage"]["search_region"]["area"] == [15, -90, 30, -80]
    with pytest.raises(ValueError, match="does not cover.*domain/corridor"):
        cache.check_domain_coverage(smaller, config)
    request.write_text(json.dumps(dict(area=[0, 230, 55, 340])))
    for key, invalid, message in (("model", "another-model", "model differs"),
                                  ("cycle", "2024-09-25T12:00:00Z", "cycle differs"),
                                  ("hours", 12, "shorter")):
        parent.write_text(json.dumps(dict(receipt, **{key: invalid})))
        with pytest.raises(ValueError, match=message):
            earth2_job._fetch(saved, tmp_path / key, producer)
    parent.write_bytes(original)


def test_search_policy_is_table_data_and_explicit_area_wins(tmp_path, monkeypatch):
    from woof import cyclone_search
    policy = tmp_path / "cyclone-search.v1.json"
    policy.write_text(json.dumps(dict(default_auto_region="another-basin", regions={
        "another-basin": dict(area=[-30, 170, 30, -150], description="wrapped search")})))
    monkeypatch.setattr(cyclone_search, "TABLE", policy)
    spec = build_spec(model="fcn3", cycle="2024-09-24T12", storm="auto", nest="2.5km")
    region = cache._identity(spec)["search_region"]
    assert region["area"] == [-30, 170, 30, -150]
    assert region["id"] == "another-basin"
    assert not bool(cyclone_search.window(region["area"]).outside(10, -175))
    explicit = cyclone_search.resolve_region([10, -90, 30, -70], automatic=True)
    assert explicit["id"] == "job-area" and "authority" not in explicit


def test_short_simulation_acquires_the_surrounding_model_boundaries(tmp_path, monkeypatch):
    from woof import earth2_job
    spec = build_spec(model="fcn3", cycle="2024-09-24T12", hours=1,
                      storm="auto", nest="2.5km")
    saved = tmp_path / "spec.json"
    saved.write_text(json.dumps(spec))
    calls = []
    monkeypatch.setattr(cache, "reuse", lambda job, out, input_dir: calls.append(job) or {})
    earth2_job._fetch(saved, tmp_path / "output", tmp_path / "completed")
    assert calls[0]["hours"] == earth2_run.resolve_model(spec["model"])[1]["step_hours"]
    assert json.loads(saved.read_text())["hours"] == 1


# A fresh nest fetch covers the job --area (plus run_model's half-degree halo); the storm-centred
# parent cyclone-setup writes afterwards can reach past it.  Field case: storm at 30.09N 141.55E.
FRESH_AREA = [19.5, 127.5, 40.5, 152.5]
PARENT_AREA = "18.80,125.71,40.83,157.39"


def test_fresh_fetch_refuses_a_parent_its_crop_does_not_cover(tmp_path):
    config = tmp_path / "cyclone.toml"
    config.write_text(f'[fetch]\narea = "{PARENT_AREA}"\n')
    fresh = dict(source="earth2-fcn3", area=FRESH_AREA)
    with pytest.raises(ValueError) as caught:
        cache.check_domain_coverage(fresh, config, job_area=[20, 128, 40, 152], fresh=True)
    message = str(caught.value)
    assert "does not cover the authored storm domain/corridor" in message
    assert "18.80,125.71,40.83,157.39" in message and "Rerun with --area 18.80,125.71,40.83,157.39" in message
    # A job area wider than the parent on one side keeps that side in the remedy.
    with pytest.raises(ValueError, match="Rerun with --area 10.00,120.00,40.83,157.39"):
        cache.check_domain_coverage(fresh, config, job_area=[10, 120, 40, 152], fresh=True)
    # Inside the crop: checked and recorded on the fetch receipt.
    config.write_text('[fetch]\narea = "21,130,39,150"\n')
    cache.check_domain_coverage(fresh, config, fresh=True)
    assert fresh["domain_coverage"] == dict(available_area=FRESH_AREA, checked_domain_area=[21, 130, 39, 150])
    # A global fetch, or a receipt that records no area, is not checked.
    config.write_text(f'[fetch]\narea = "{PARENT_AREA}"\n')
    cache.check_domain_coverage(dict(source="earth2-fcn3", area=None), config, fresh=True)
    cache.check_domain_coverage(dict(source="earth2-fcn3"), config, fresh=True)


def test_fresh_fetch_is_checked_for_nest_jobs_only(tmp_path):
    # Without fresh (a regional job) a fresh fetch is never checked, so a config without
    # [fetch].area can never be newly refused through the fetch_area_hint branch.
    config = tmp_path / "regional.toml"
    config.write_text("[fetch]\n")
    regional = dict(source="earth2-fcn3", area=FRESH_AREA)
    cache.check_domain_coverage(regional, config, job_area=[20, 128, 40, 152])
    config.write_text(f'[fetch]\narea = "{PARENT_AREA}"\n')
    cache.check_domain_coverage(regional, config)
    assert "domain_coverage" not in regional


def test_a_remedy_wider_than_180_degrees_is_not_offered_as_an_area(tmp_path):
    config = tmp_path / "cyclone.toml"
    config.write_text('[fetch]\narea = "10,100,30,-60"\n')  # 200 degrees of longitude
    with pytest.raises(ValueError) as caught:
        cache.check_domain_coverage(dict(source="earth2-fcn3", area=FRESH_AREA), config, fresh=True)
    message = str(caught.value)
    assert "wider than one --area can express" in message and "--earth2-input" in message
    assert "Rerun with --area" not in message


def test_a_remedy_crossing_0_degrees_is_not_offered_as_an_area(tmp_path):
    config = tmp_path / "cyclone.toml"
    config.write_text('[fetch]\narea = "40,-10,50,10"\n')
    with pytest.raises(ValueError) as caught:
        cache.check_domain_coverage(dict(source="earth2-fcn3", area=[39.5, 339.5, 50.5, 355.5]), config,
                                    job_area=[40, -20, 50, -5], fresh=True)
    message = str(caught.value)
    assert "40.00,-20.00,50.00,10.00 crosses 0 degrees longitude" in message
    assert "Rerun with --area" not in message
    # The halo alone can cross 0: run_model crops west - 0.5.
    config.write_text('[fetch]\narea = "40,0.2,50,10"\n')
    with pytest.raises(ValueError, match="crosses 0 degrees"):
        cache.check_domain_coverage(dict(source="earth2-fcn3", area=[39.5, 1, 50.5, 5]), config, fresh=True)
    assert cache._area_text([-90.004, 0, 90.004, 1], outward=True) == "-90.00,0.00,90.00,1.00"


def test_area_union_unwraps_the_antimeridian():
    assert cache._area_union([20, 128, 40, 152], [18.8, 125.71, 40.83, 157.39]) == pytest.approx(
        [18.8, 125.71, 40.83, 157.39])
    assert cache._area_union([10, 170, 20, -170], [5, 160, 15, 175]) == [5, 160, 20, -170]
    assert cache._area_union([10, 170, 20, -170], [5, -175, 15, -160]) == [5, 170, 20, -160]
    assert cache._area_union([0, -180, 10, 180], [5, 10, 15, 20]) == [0, -180, 15, 180]


def test_nest_job_refuses_after_setup_and_never_reaches_prep(tmp_path, monkeypatch):
    from woof import earth2_job
    spec = build_spec(model="fcn3", cycle="2026-11-05T06", hours=12, area=[20, 128, 40, 152],
                      storm="auto", nest="3km")
    stages = []

    def command(stage, argv, root, receipt):
        stages.append(stage)
        if stage == "fetch-model":
            assert Path(argv[4]).name == "job-spec.json"  # a nest job fetches the job --area
            (root / "source").mkdir(parents=True, exist_ok=True)
            (root / "source" / "earth2-run.json").write_text(json.dumps(dict(
                source="earth2-fcn3", area=FRESH_AREA, forecast=str(root / "source" / "f.nc"),
                runner={}, wall_seconds=1)))
        elif stage == "setup":
            (root / "cyclone.toml").write_text(f'[fetch]\narea = "{PARENT_AREA}"\n')
            (root / "cyclone.namelist.wps").write_text("")
        elif stage not in ("track",):
            pytest.fail(f"{stage} ran on a domain the fetch does not cover")

    monkeypatch.setattr(earth2_job, "_command", command)
    monkeypatch.setattr(earth2_job, "_preflight", lambda spec: None)
    with pytest.raises(RuntimeError, match="Rerun with --area 18.80,125.71,40.83,157.39"):
        earth2_job.run_job(spec, tmp_path / "job")
    assert stages == ["fetch-model", "track", "setup"]
    receipt = json.loads((tmp_path / "job" / "receipt.json").read_text())
    assert receipt["status"] == "failed" and "does not cover" in receipt["error"]


def test_regional_job_with_an_uncovered_hint_still_reaches_prep(tmp_path, monkeypatch):
    from woof import earth2_job
    spec = build_spec(model="fcn3", cycle="2026-11-05T06", hours=12, area=[20, 128, 40, 152])
    stages = []

    def command(stage, argv, root, receipt):
        stages.append(stage)
        if stage == "setup":
            (root / "regional.toml").write_text("[fetch]\n")  # no area: no acquisition hint
            (root / "regional.namelist.wps").write_text("")
        elif stage == "fetch-model":
            (root / "source").mkdir(parents=True, exist_ok=True)
            (root / "source" / "earth2-run.json").write_text(json.dumps(dict(
                source="earth2-fcn3", area=FRESH_AREA, forecast=str(root / "source" / "f.nc"),
                runner={}, wall_seconds=1)))
            (root / "source" / "prep-arguments.json").write_text(json.dumps(dict(argv=[])))
        elif stage == "prep":
            raise RuntimeError("reached prep")

    monkeypatch.setattr(earth2_job, "_command", command)
    monkeypatch.setattr(earth2_job, "_preflight", lambda spec: None)
    with pytest.raises(RuntimeError, match="reached prep"):
        earth2_job.run_job(spec, tmp_path / "job", geog_root=tmp_path)
    assert stages == ["setup", "fetch-model", "prep"]


def test_a_remedy_exactly_180_degrees_over_the_antimeridian_is_not_offered_as_an_area():
    # parse_area sorts the longitudes, so 10,90,30,-90 would come back as -90..90: the other hemisphere.
    message = cache._rerun_remedy([10.0, 90.0, 30.0, -90.0])
    assert "opposite hemisphere" in message and "--earth2-input" in message
    assert "Rerun with --area" not in message
    # Just under 180 degrees, outward rounding takes it past 180 and parse_area would swap it.
    message = cache._rerun_remedy([10.0, -90.0001, 30.0, 89.9999])
    assert "does not read back as the same box" in message and "Rerun with --area" not in message
    # A wrapped 180-degree box that does not cross the antimeridian crosses 0 instead.
    assert "crosses 0 degrees" in cache._rerun_remedy([10.0, -100.0, 30.0, 80.0])
    # The 0..360 form reads back as written and is offered.
    assert cache._rerun_remedy([10.0, 100.0, 30.0, 260.0]).startswith("Rerun with --area 10.00,100.00,30.00,260.00")


def test_a_narrow_remedy_over_the_antimeridian_is_still_offered_and_reads_back():
    from woof.fetch import parse_area

    message = cache._rerun_remedy([10.0, 170.0, 30.0, -170.0])
    assert message.startswith("Rerun with --area 10.00,170.00,30.00,-170.00")
    parsed = parse_area("10.00,170.00,30.00,-170.00")
    assert (parsed.lon_west, parsed.lon_east) == (170.0, -170.0)


def test_a_reused_fetch_is_checked_without_fresh(tmp_path):
    config = tmp_path / "cyclone.toml"
    config.write_text('[fetch]\narea = "18.8,125.71,40.83,157.39"\n')
    reused = dict(source="earth2-fcn3", area=None,
                  cache_reuse=dict(coverage=dict(available_area=[19.5, 127.5, 40.5, 152.5])))
    with pytest.raises(ValueError, match="does not cover"):
        cache.check_domain_coverage(reused, config)
