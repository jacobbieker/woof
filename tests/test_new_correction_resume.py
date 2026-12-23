"""A checkpoint from before a correction existed resumes without it (quirk_corrections.RESUME_KEPT_KEYS)."""
from dataclasses import replace

import pytest

from woof.quirk_corrections import RESUME_KEPT_KEYS, keep_checkpoint_corrections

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
    unset, off, on = (_loaded(tmp_path, key, value)[1] for value in ("", f"{key} = false", f"{key} = true"))
    if door == "single":                          # a header with no experiment identity is one domain's
        unset, off, on = (replace(e, domains=e.domains[:1]) for e in (unset, off, on))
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
    assert keep_checkpoint_corrections(off, tmp_path / "c.npz") is off

    _header(monkeypatch, on, door)
    said.clear()
    assert keep_checkpoint_corrections(unset, tmp_path / "c.npz") == unset and not said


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


def test_a_hex_checkpoint_of_other_physics_is_refused_by_setting():
    """The hex column route resumes only under the physics it was written with, and now says which setting differs."""
    from types import SimpleNamespace
    from woof.hex.cuda_arwen_physics_v841 import PersistentTwoPhaseCudaPhysicsBackendV841 as Backend
    run = SimpleNamespace(_seam=SimpleNamespace(_identity={"physics": {"cu_physics": 3, "gf_grid_cloud": True}}))
    said = Backend._restart_differences(
        run, {"identity": {"a": 1, "b": 2}, "seam": {"identity": {"physics": {"cu_physics": 3}}}}, {"a": 1, "b": 3})
    assert said == " (b); physics settings that differ: gf_grid_cloud: not recorded in the checkpoint, True in this run"
    assert Backend._restart_differences(run, {"identity": None, "seam": None}, {"b": 3}) == " (b)"
