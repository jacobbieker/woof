"""A checkpoint from before a correction existed resumes without it (quirk_corrections.RESUME_KEPT_KEYS)."""
from dataclasses import replace

import pytest

from woof.quirk_corrections import (RESUME_KEPT_KEYS, keep_checkpoint_corrections,
                                    keep_run_checkpoint_corrections)

#: What runs each correction's scheme.
_GRELL_FREITAS = "moist = true\nmp_physics = 8\ncu_physics = 3\ncudt_minutes = 0.0\nbl_pbl_physics = 1\nsf_sfclay_physics = 1\nsf_surface_physics = 2"
SCHEME = {"gf_thin_layer_downdraft": _GRELL_FREITAS, "gf_grid_cloud": _GRELL_FREITAS}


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
    header = {"run": {"experiment_fingerprint_components": {"experiment_identity": identity}},
              "sealed": {"experiment_fingerprint_components": sealed_extension_identity_components(experiment, {})},
              "single": {"config": identity["domains"][0]["run"]}}[door]
    monkeypatch.setattr(restart, "read_restart_header", lambda path: header)


def _echo(run):
    """The configuration a checkpoint of ``run`` carries."""
    from dataclasses import asdict
    return asdict(run)


def test_every_kept_key_is_an_on_by_default_correction():
    from woof.config import RunConfig
    assert set(SCHEME) == set(RESUME_KEPT_KEYS)
    assert all(getattr(RunConfig, key) is True for key in RESUME_KEPT_KEYS)


@pytest.mark.parametrize("door", ("run", "sealed", "single"))
@pytest.mark.parametrize("key", RESUME_KEPT_KEYS)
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


@pytest.mark.parametrize("key", RESUME_KEPT_KEYS)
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
    config.write_text(f"[run]\n{key} = true\n")
    with pytest.raises(ConfigurationRefused, match=f"{key} = false"):
        keep_run_checkpoint_corrections(run, "c.npz", config)
    assert keep_run_checkpoint_corrections(run, None, config) is run
    echo["config"] = dict(stored, **{key: True})
    assert keep_run_checkpoint_corrections(run, "c.npz", config) is run


def test_both_single_domain_routes_keep_the_checkpoints_corrections():
    import inspect
    from woof import fire_ideal, offline_child_run
    for module, before in ((fire_ideal, "build_state("), (offline_child_run, "admit_child_checkpoint(")):
        text = inspect.getsource(module)
        call = text.index("cfg = keep_run_checkpoint_corrections(cfg,")
        assert text.index(before, call) > call, module.__name__


@pytest.mark.parametrize("key", RESUME_KEPT_KEYS)
def test_woof_go_does_not_call_the_newer_default_a_changed_setting(tmp_path, key):
    from woof.experiment import experiment_config_document
    from woof.go_cli import _setting_differences
    _, off = _loaded(tmp_path, key, f"{key} = false")
    recorded = experiment_config_document(off)
    for domain in recorded["domains"]:
        domain["run"].pop(key, None)
    config, _ = _loaded(tmp_path, key)
    assert _setting_differences(config, recorded) == []


@pytest.mark.parametrize("key", RESUME_KEPT_KEYS)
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


@pytest.mark.parametrize("key,finding", (("gf_thin_layer_downdraft", "FQ33"), ("gf_grid_cloud", "FQ39")))
@pytest.mark.parametrize("names", ("findings", "keys"))
def test_an_older_hex_column_checkpoint_resumes_without_the_correction(tmp_path, monkeypatch, key, finding, names):
    """The hex column engines name their corrections in the checkpoint's identity, two ways."""
    from types import SimpleNamespace
    from woof import explain
    from woof.quirk_corrections import keep_seam_checkpoint_corrections
    said = []
    monkeypatch.setattr(explain, "warn", lambda text, **k: said.append(text))
    cfg = _loaded(tmp_path, key, f"{key} = true")[1].domains[0].run

    def identity(on):
        return ({"physics_correct": ["FQ1", finding, "WB1"] if on else ["FQ1", "WB1"]} if names == "findings"
                else {"physics": {"cu_physics": 3, **({key: True} if on else {})}})
    seam = SimpleNamespace(_cfg=cfg, _identity=identity(True))
    keep_seam_checkpoint_corrections(seam, identity(False))
    assert seam._identity == identity(False) and getattr(seam._cfg, key) is False
    assert len(said) == 1 and f"written without {key}" in said[0]
    # a checkpoint that ran it, and one of another mode, are left to the identity comparison
    for stored in (identity(True), {}):
        seam = SimpleNamespace(_cfg=cfg, _identity=identity(True))
        keep_seam_checkpoint_corrections(seam, stored)
        assert seam._cfg is cfg and seam._identity == identity(True)
