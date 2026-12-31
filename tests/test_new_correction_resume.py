"""A checkpoint from before a correction existed resumes without it (quirk_corrections.RESUME_KEPT_KEYS)."""
from dataclasses import replace

import pytest

from woof.checkpoint_corrections import keep_checkpoint_corrections, keep_run_checkpoint_corrections
from woof.correct_mode import KEY_ABSENT_ON
from woof.quirk_corrections import RESUME_KEPT_KEYS

#: The kept keys whose absence in a WRF-route record means off; the others ran on before their key (KEY_ABSENT_ON).
KEPT_OFF = tuple(key for key in RESUME_KEPT_KEYS if key not in KEY_ABSENT_ON)

#: What runs each correction's scheme.
_GRELL_FREITAS = "moist = true\nmp_physics = 8\ncu_physics = 3\ncudt_minutes = 0.0\nbl_pbl_physics = 1\nsf_sfclay_physics = 1\nsf_surface_physics = 2"
SCHEME = {"gf_thin_layer_downdraft": _GRELL_FREITAS,
          "temf_calm_exchange_floor": "moist = true\nmp_physics = 8\nbl_pbl_physics = 10\nsf_sfclay_physics = 10\nsf_surface_physics = 2",
          "morrison_aero_vapour_limit": "moist = true\nmp_physics = 40",
          "kf_convective_snow_ratio": _GRELL_FREITAS.replace("cu_physics = 3", "cu_physics = 1"),
          "shinhong_bep_rural_drag": "moist = true\nmp_physics = 8\nbl_pbl_physics = 11\nsf_sfclay_physics = 1\nsf_surface_physics = 2\nsf_urban_physics = 2"}


def _loaded(tmp_path, key, shared=""):
    from test_experiment import BASE, _write
    from woof.experiment import load_experiment
    path = _write(tmp_path, text=BASE.replace("nz = 8", "nz = 40").format(
        experiment="restart_interval_s = 0.0", shared=f"{SCHEME[key]}\n{shared}", d01="", d02=""))
    return path, load_experiment(path)


def _header(monkeypatch, experiment, door):
    from woof.core.model import restart_identity_payload
    from woof.io import restart
    from woof.prepared_domain_tree_forecast import sealed_extension_identity_components
    identity = restart_identity_payload(experiment)
    configs = {int(d["grid_id"]): d["run"] for d in identity["domains"]}
    if door == "unborn":                          # the same, before its nest is born
        del configs[2]
    if door in ("tree", "unborn"):                # a nested `woof run`: no components, one file per domain
        monkeypatch.setattr(restart, "tree_restart_members", lambda path: {gid: gid for gid in configs})
        monkeypatch.setattr(restart, "read_restart_header", lambda path: {
            "config": configs[path if path in configs else 1], "domain_ids": sorted(configs)})
        return
    header = {"prepared": {"experiment_fingerprint_components": {"experiment_identity": identity}},
              "sealed": {"experiment_fingerprint_components": sealed_extension_identity_components(experiment, {})},
              "single": {"config": identity["domains"][0]["run"]}}[door]
    monkeypatch.setattr(restart, "read_restart_header", lambda path: header)


def _echo(run):
    """The configuration a checkpoint of ``run`` carries."""
    from dataclasses import asdict
    return asdict(run)


def test_every_kept_key_is_an_on_by_default_correction():
    from woof.config import RunConfig
    assert set(SCHEME) == set(KEPT_OFF)
    assert all(getattr(RunConfig, key) is True for key in RESUME_KEPT_KEYS)


#: The corrections that came before checkpoints were made to resume without a newer one.  Do not add to it.
_FIRST = set("""afwa_ptype_cloud_top_intent bioemi_ket_added_once diff_6th_rate_per_second diff_metrics_seam_slope
    eps_deng_w_factor gf_deep_rain_evaporation_booking hydrometeor_handover_numbers kf_capped_downdraft_rain_floor
    mynn_boulac_down_sign mynn_column_mass mynn_fill_heat_once mynn_fixes_v61 mynn_sfclay_psih_zolzt
    mynn_sfclay_q2_land_cap nest_keeps_parent_ice noah_land_ice_rain_runoff noah_smc_floor_booking
    noah_snow_series_conductivity noahmp_dvic_capacity_base_floor noahmp_dvic_defined_start
    noahmp_dvic_i0_moisture_floor noahmp_melt_reset_esat ntiedtke_dry_mass_coupling pbl_boulac_down_sign
    pd_adv_west_courant rhs_ph_specified_x_fourth rrtm_lw_cold_cloud_ice rrtmg_lw_model_top
    thompson_cloud_surface_booking thompson_lamc_updated_rc thompson_rain_snow_closure thompson_warm_rime_to_rain
    wdm6_conservative_surface wdm7_rain_fall_conserves_water wsm3_conservative_surface wsm5_conservative_surface
    wsm6_conservative_surface wsm7_conservative_surface ysu_surface_heat_exner""".split())


def test_a_new_correction_is_added_to_the_kept_keys():
    """Without its key there, no older checkpoint resumes: append it to RESUME_KEPT_KEYS, last."""
    from woof.correct_mode import CORRECTIONS, KEYS_OF_1_2_13    # those of 1.2.13: keep_writer_settings, before_1_2_13
    keys = {key for c in CORRECTIONS for key in c.keys}
    assert _FIRST < keys and keys - _FIRST - set(KEYS_OF_1_2_13) == set(RESUME_KEPT_KEYS)


def _finding(key):
    from woof.correct_mode import CORRECTIONS
    return next(c.finding for c in CORRECTIONS if key in c.keys)


@pytest.mark.parametrize("sw,kept", [(3, True), (1, False)])
def test_a_record_without_a_key_its_scheme_already_carried_ran_it_on(tmp_path, monkeypatch, sw, kept):
    """FQ32 (KEY_ABSENT_ON): a WRF record without the key ran the eclipse dimming on where the shortwave scheme dims
    after the call, so a resume of a default run does not turn it off; where the scheme never read it, nothing to keep."""
    from woof.checkpoint_corrections import _without_newer_corrections
    monkeypatch.setitem(SCHEME, "eclipse_dims_every_shortwave", f"ra_lw_physics = {sw}\nra_sw_physics = {sw}\n"
                        "bl_pbl_physics = 1\nsf_sfclay_physics = 1")
    run = _loaded(tmp_path, "eclipse_dims_every_shortwave")[1].domains[0].run
    assert "eclipse_dims_every_shortwave" in RESUME_KEPT_KEYS and run.eclipse_dims_every_shortwave is True
    said = []
    kept_run = _without_newer_corrections(run, {"ra_sw_physics": sw}, set(), "x", said)
    assert kept_run is run and not said
    off = _without_newer_corrections(run, {"ra_sw_physics": sw, "eclipse_dims_every_shortwave": False}, set(), "x")
    assert off.eclipse_dims_every_shortwave is (not kept)


@pytest.mark.parametrize("door", ("prepared", "sealed", "single", "tree", "unborn"))
@pytest.mark.parametrize("key", KEPT_OFF)
def test_an_older_checkpoint_resumes_without_the_correction(tmp_path, monkeypatch, key, door):
    from woof import explain
    from woof.config import ConfigurationRefused
    from woof.core.model import restart_identity_payload
    said = []
    monkeypatch.setattr(explain, "warn", lambda text, **k: said.append(text))
    unset, off, on, umbrella = (_loaded(tmp_path, key, value)[1] for value in (
        "", f"{key} = false", f"{key} = true", 'woof_quirk_corrections = "all"'))
    if door == "single":                          # a header with no experiment identity is one domain's
        unset, off, on, umbrella = (replace(e, domains=e.domains[:1]) for e in (unset, off, on, umbrella))
    assert getattr(unset.domains[0].run, key) is True
    # Absent while off, as in every checkpoint from before the key.
    assert key not in restart_identity_payload(off)["domains"][0]["run"]
    assert restart_identity_payload(unset) == restart_identity_payload(on)
    assert keep_checkpoint_corrections(unset, None) is unset

    _header(monkeypatch, off, door)
    kept = keep_checkpoint_corrections(unset, tmp_path / "c.npz")
    assert not any(getattr(dc.run, key) for dc in kept.domains)
    assert restart_identity_payload(kept) == restart_identity_payload(off)
    assert len(said) == len(unset.domains) and key in said[0] and "stays without it" in said[0]
    with pytest.raises(ConfigurationRefused, match=f"{key} = false"):
        keep_checkpoint_corrections(on, tmp_path / "c.npz")
    # "all" does not name the key: the file the older run was started with still resumes it.
    kept = keep_checkpoint_corrections(umbrella, tmp_path / "c.npz")
    assert not any(getattr(dc.run, key) for dc in kept.domains)
    assert keep_checkpoint_corrections(off, tmp_path / "c.npz") is off

    _header(monkeypatch, on, door)
    said.clear()
    assert keep_checkpoint_corrections(unset, tmp_path / "c.npz") == unset and not said


@pytest.mark.parametrize("key", KEPT_OFF)
def test_a_nest_without_a_file_does_as_a_domain_that_runs_the_scheme(tmp_path, monkeypatch, key):
    from types import SimpleNamespace

    import woof.checkpoint_corrections as corrections
    from woof.io import restart
    monkeypatch.setattr(corrections, "keep_recorded_corrections", lambda experiment, stored, said: stored)
    monkeypatch.setattr(corrections, "run_scheme_active", lambda key, run: run.scheme)
    files = {}
    monkeypatch.setattr(restart, "tree_restart_members", lambda path: {gid: gid for gid in files})
    monkeypatch.setattr(restart, "read_restart_header", lambda path: {"config": files[path if path in files else 1]})

    def third(first, second, **stored):
        """What d03, a nest of d02 with no file, is held to; ``first`` and ``second``, its ancestors: (runs the scheme, has the key on)."""
        files.clear()
        files.update({int(name[-1]): config for name, config in stored.items()})
        domains = [SimpleNamespace(grid_id=gid, parent_id=gid - 1, run=SimpleNamespace(scheme=scheme, **dict.fromkeys(RESUME_KEPT_KEYS, on)))
                   for gid, (scheme, on) in enumerate((first, second, (True, True)), 1)]
        return keep_checkpoint_corrections(SimpleNamespace(domains=domains), "c.npz")[3][key]

    runs, other, off = (True, True), (False, True), (True, False)
    assert third(runs, other, d01={}, d02={}) is False            # past a parent without the scheme
    assert third(runs, other, d01={key: True}, d02={}) is True
    assert third(runs, runs, d01={key: True}, d02={}) is False    # the nearest first
    assert third(off, off, d01={}, d02={}) is True                # a key the user turned off there tells nothing
    assert third(other, other, d01={}, d02={}) is True            # nor does a run without the scheme


@pytest.mark.parametrize("key", [key for key in KEPT_OFF if key != "kf_convective_snow_ratio"])   # KF and Grell-Freitas are two cu_physics
def test_a_one_domain_resume_of_another_release_reports_the_correction_once(tmp_path, monkeypatch, capsys, key):
    """keep_writer_settings turns off every correction the checkpoint lacks: this one is off already."""
    from woof import explain, numerics
    from woof.config import ConfigurationRefused
    from woof.core.tempo import adopt_checkpoint_generation
    from woof.io import restart
    monkeypatch.setattr(numerics, "is_strict", lambda: False)
    if "cu_physics = 3" not in SCHEME[key]:            # gf_closed_column below acts on Grell-Freitas alone
        added = [line for line in _GRELL_FREITAS.splitlines() if line.split(" = ")[0] not in SCHEME[key]]
        monkeypatch.setitem(SCHEME, key, "\n".join([SCHEME[key], *added]))
    said = []
    monkeypatch.setattr(explain, "warn", lambda text, **k: said.append(text))
    unset, off, on = (replace(e, domains=e.domains[:1]) for e in (
        _loaded(tmp_path, key, value)[1] for value in ("", f"{key} = false", f"{key} = true")))
    stored = {k: v for k, v in _echo(off.domains[0].run).items() if k not in (key, "gf_closed_column")}
    header = {"config": stored, "domain_ids": [1], "producer": {"version": "1.2.10"}}
    monkeypatch.setattr(restart, "read_restart_header", lambda path: header)
    run = adopt_checkpoint_generation(unset, tmp_path / "c.npz").domains[0].run
    printed = capsys.readouterr().err
    assert (getattr(run, key), run.gf_closed_column) == (False, False)
    assert sum(text.count(key) for text in said) == 1 and key not in printed
    assert "gf_closed_column=False" in printed                 # the other one is that function's
    with pytest.raises(ConfigurationRefused, match=f"{key} = false"):
        adopt_checkpoint_generation(on, tmp_path / "c.npz")
    # A correction only keep_writer_settings keeps: a written true is refused, a written false goes on.
    for value in ("true", "false"):
        named = _loaded(tmp_path, key, f"gf_closed_column = {value}")[1]
        named = replace(named, domains=named.domains[:1])
        if value == "true":
            with pytest.raises(ConfigurationRefused, match="gf_closed_column = false"):
                adopt_checkpoint_generation(named, tmp_path / "c.npz")
        else:
            assert adopt_checkpoint_generation(named, tmp_path / "c.npz").domains[0].run.gf_closed_column is False


@pytest.mark.parametrize("key", KEPT_OFF)
def test_a_downscaled_child_resumes_without_the_correction(tmp_path, monkeypatch, key):
    """`woof downscale --restart` and `fire-ideal` run one RunConfig, held to the checkpoint's by the same comparison."""
    from woof import explain
    from woof.config import ConfigurationRefused
    from woof.io import restart
    run = _loaded(tmp_path, key)[1].domains[0].run
    stored = {k: v for k, v in _echo(run).items() if k != key}
    echo = {"config": stored}
    monkeypatch.setattr(restart, "read_restart_header", lambda path: echo)
    said = []
    monkeypatch.setattr(explain, "warn", lambda text, **k: said.append(text))
    config = tmp_path / "child.toml"
    config.write_text(f"[run]\n# {key} = true\n")
    with pytest.raises(restart.RestartMismatchError, match=key):
        restart._require_config_match(stored, run, "c.npz")
    kept = keep_run_checkpoint_corrections(run, "c.npz", config)
    assert getattr(kept, key) is False and len(said) == 1
    restart._require_config_match(stored, kept, "c.npz")
    for text in (f"[run]\n{key} = true\n", f'[run]\n"{key}" = true\n', f"run.{key} = true\n",
                 f"run = {{ {key} = true }}\n", f"&physics\n {key.upper()} = .true.,\n/\n",
                 f"&physics\n cu_physics = 3, {key} = .true.\n/\n",
                 f"&physics {key} = .true. /\n"):
        config.write_text(text)
        with pytest.raises(ConfigurationRefused, match=f"{key} = false"):
            keep_run_checkpoint_corrections(run, "c.npz", config)
    config.write_text(f"&physics\n cu_physics = 3 ! 0, {key} = .true.\n/\n")
    assert getattr(keep_run_checkpoint_corrections(run, "c.npz", config), key) is False
    assert keep_run_checkpoint_corrections(run, None, config) is run
    echo["config"] = dict(stored, **{key: True})
    assert keep_run_checkpoint_corrections(run, "c.npz", config) is run


@pytest.mark.parametrize("key", KEPT_OFF)
def test_an_older_ensemble_roster_resumes_every_member_without_the_correction(tmp_path, monkeypatch, key):
    """Also the members that had not started: the roster records what each one runs."""
    from dataclasses import dataclass

    import test_ensemble_restart_roster as fixture
    from woof import explain
    from woof.config import ConfigurationRefused
    from woof.ensemble import restart_roster
    from woof.ensemble.runtime_context import current_capture

    @dataclass(frozen=True)
    class Inputs:
        experiment: object
        source: str = "fixture"
        prepared_head_sha256: str = "head"
        boundary_interval_seconds: int = 3600

    said, objects = [], []
    monkeypatch.setattr(explain, "warn", lambda text, **k: said.append(text))
    unset, off, on = (Inputs(replace(_loaded(tmp_path, key, value)[1], restart_interval_s=1800.0))
                      for value in ("", f"{key} = false", f"{key} = true"))
    out = tmp_path / "run"

    def run(inputs, roster, stop=None):
        collector, seen = fixture.Collector(out), {}
        made = fixture.session(out, collector, roster)
        made.input_provider = lambda **k: inputs

        def member(got, **options):
            i = current_capture().member_id
            if i == stop:
                raise KeyboardInterrupt
            seen[i] = [getattr(dc.run, key) for dc in got.experiment.domains]
            objects.append(got.experiment)
            collector.submit(member_id=i)
            return {"status": "PASS"}
        if stop is None:
            made.run_prepared(member, inputs)
        else:
            with pytest.raises(KeyboardInterrupt):
                made.run_prepared(member, inputs)
        return seen

    run(off, None, stop=1)
    roster = out / restart_roster.ROSTER
    assert key not in roster.read_text()          # as every roster from before the key
    with pytest.raises(ConfigurationRefused, match=f"{key} = false"):
        run(on, roster)
    said.clear()
    objects.clear()
    assert run(unset, roster) == {1: [False, False], 2: [False, False]}
    assert len(said) == 2 and key in said[0] and "stays without it" in said[0]      # once per domain
    assert objects[0] is objects[1]                # admission counts variants by object


@pytest.mark.parametrize("key", KEPT_OFF)
def test_an_older_da_generation_resumes_without_the_correction(tmp_path, monkeypatch, key):
    """`--resume-ensemble`: the driver and each member worker load the same configuration file."""
    import inspect
    import json
    from dataclasses import dataclass

    from tools import da_cycle_prepared, da_ensemble_state as state, da_member_leg
    from woof import explain
    from woof.config import ConfigurationRefused
    monkeypatch.setattr(explain, "warn", lambda text, **k: None)
    unset, off, on = (replace(e, domains=e.domains[:1]) for e in (
        _loaded(tmp_path, key, value)[1] for value in ("", f"{key} = false", f"{key} = true")))
    run = _echo(off.domains[0].run)
    monkeypatch.setattr("woof.io.restart.read_restart_header", lambda path: {
        "config": {k: v for k, v in run.items() if k != key}, "domain_ids": [1],
        "experiment_fingerprint_components": {"schema": da_cycle_prepared.TRAJECTORY_IDENTITY_SCHEMA,
                                              "ensemble": {}, "trajectory": "control"}})
    state.manifest_path(tmp_path).write_text(json.dumps({"schema": state.SCHEMA, "trajectories": {
        "control": {"restart": "control", "restart_root": "d01.npz"}}}))

    @dataclass(frozen=True)
    class Inputs:
        experiment: object
    inputs = Inputs(unset)
    assert state.resumed_inputs(inputs, None) is inputs
    assert getattr(state.resumed_inputs(inputs, tmp_path).experiment.domains[0].run, key) is False
    with pytest.raises(ConfigurationRefused, match=f"{key} = false"):
        state.resumed_inputs(Inputs(on), tmp_path)
    for module in (da_cycle_prepared, da_member_leg):
        text = inspect.getsource(module)
        call = text.index("resumed_inputs(inputs, ")
        assert text.index("inputs = preflight_prepared_forecast(") < call < text.index("exp = inputs.experiment"), module


def test_both_single_domain_routes_keep_the_checkpoints_corrections():
    import inspect
    from woof import fire_ideal, offline_child_run
    for module, before in ((fire_ideal, "build_state("), (offline_child_run, "admit_child_checkpoint(")):
        text = inspect.getsource(module)
        call = text.index("cfg = keep_run_checkpoint_corrections(cfg,")
        assert text.index(before, call) > call, module.__name__


@pytest.mark.parametrize("key", KEPT_OFF)
def test_woof_go_does_not_call_the_newer_default_a_changed_setting(tmp_path, key):
    from woof.experiment import experiment_config_document
    from woof.go_cli import _setting_differences
    _, off = _loaded(tmp_path, key, f"{key} = false")
    recorded = experiment_config_document(off)
    for domain in recorded["domains"]:
        domain["run"].pop(key, None)
    config, _ = _loaded(tmp_path, key)
    assert _setting_differences(config, recorded) == []
    # `woof go --restart` then loads the run's own copy, so a key this file sets must be refused here.
    config, _ = _loaded(tmp_path, key, f"{key} = true")
    changed = _setting_differences(config, recorded)
    assert len(changed) == len(off.domains) and all(key in line for line in changed)


@pytest.mark.parametrize("key", KEPT_OFF)
def test_a_prepared_folder_from_before_the_correction_still_serves(tmp_path, key):
    from woof.ingest.prepared_cache import compare_prepared_domain_config, prepared_domain_config_identity
    _, unset = _loaded(tmp_path, key)
    older = prepared_domain_config_identity(unset.domains[0])
    older = dict(older, run={k: v for k, v in older["run"].items() if k != key})
    assert compare_prepared_domain_config(older, prepared_domain_config_identity(unset.domains[0])) == ([], [])


def test_what_the_user_set_is_in_no_document(tmp_path):
    from woof.experiment import experiment_config_document
    key = RESUME_KEPT_KEYS[0]
    _, on = _loaded(tmp_path, key, f"{key} = true")
    assert on.set_corrections == ((1, key), (2, key))
    assert "set_corrections" not in experiment_config_document(on)
    assert experiment_config_document(on) == experiment_config_document(replace(on, set_corrections=()))


@pytest.mark.parametrize("key", KEPT_OFF)
@pytest.mark.parametrize("names", ("findings", "keys"))
def test_an_older_hex_column_checkpoint_resumes_without_the_correction(tmp_path, key, names):
    """The hex column engines name their corrections in the checkpoint's identity, two ways."""
    from woof.checkpoint_corrections import seam_checkpoint_corrections
    cfg, finding = _loaded(tmp_path, key, f"{key} = true")[1].domains[0].run, _finding(key)

    def identity(on):
        return ({"physics_correct": ["FQ1", finding, "WB1"] if on else ["FQ1", "WB1"]} if names == "findings"
                else {"physics": {"cu_physics": 3, **({key: True} if on else {})}})
    mine = identity(True)
    kept, after, off = seam_checkpoint_corrections(cfg, mine, identity(False))
    assert after == identity(False) and off == (key,) and getattr(kept, key) is False
    assert mine == identity(True) and getattr(cfg, key) is True         # a refusal later leaves the engine as it was
    # a checkpoint that ran it, and one of another mode, are left to the identity comparison
    for stored in (identity(True), {}):
        assert seam_checkpoint_corrections(cfg, mine, stored) == (cfg, identity(True), ())


@pytest.mark.parametrize("key", KEPT_OFF)
def test_the_receipts_of_such_a_resume_do_not_name_the_correction(key):
    """The hex adapter's own receipt block, the engine's inside it, and the run record the forecast door writes."""
    from woof.checkpoint_corrections import findings_of, receipt_without
    from woof.hex import correct_mode
    finding = _finding(key)
    correct_mode.reset_run_record()
    try:
        block = correct_mode.engine_settings("correct")["receipt"]
        assert finding in block["applied"] and finding in block["engine"]["applied_findings"]
        assert block["engine"]["keys"][key] and finding in correct_mode.run_record("correct")["applied"]
        kept = receipt_without(block, (key,))
        assert set(block["applied"]) - set(kept["applied"]) == {finding}
        assert set(block["engine"]["applied_findings"]) - set(kept["engine"]["applied_findings"]) == {finding}
        assert set(block["engine"]["keys"]) - set(kept["engine"]["keys"]) == {key}
        assert receipt_without(block, ()) is block and finding in block["applied"]
        correct_mode.record_kept_off(findings_of((key,)))
        assert finding not in correct_mode.run_record("correct")["applied"]
        assert correct_mode.run_record("correct")["applied"] == kept["applied"]
    finally:
        correct_mode.reset_run_record()
