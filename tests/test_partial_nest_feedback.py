"""A two-way partial-depth band returns mu, u or v only with allow_unstable_feedback
(woof/core/partial_nest.py, refuse_unstable_feedback); a checkpoint of a run that already did goes on."""

from dataclasses import replace

import pytest
from test_partial_nest_fall import _loaded
from woof.core.partial_nest import (PartialNestRefused, keep_checkpoint_feedback,
                                    refuse_unstable_feedback)

WIND = 'k_top = 21, feedback_fields = ["t", "u", "v"]'
YES = ", allow_unstable_feedback = true"


@pytest.mark.parametrize("fields, refused", [
    ('["t"]', ""), ('["t", "w"]', ""), ('["t", "u"]', "u"), ('["t", "v"]', "v"),
    ('["t", "mu"]', "mu"), ('["mu", "u", "v", "t", "w"]', "mu, u, v")])
def test_wind_and_mass_need_the_key(tmp_path, fields, refused):
    table = f"k_top = 21, feedback_fields = {fields}"
    exp = replace(_loaded(tmp_path, table), feedback=1)
    if refused:
        with pytest.raises(PartialNestRefused, match=f"grid_id = 2: returning {refused} from") as said:
            refuse_unstable_feedback(exp)
        for part in ("grow from rest", "height of the band's top", "over an hour",
                     "allow_unstable_feedback = true"):
            assert part in str(said.value)
    else:
        refuse_unstable_feedback(exp)
    refuse_unstable_feedback(replace(exp, feedback=0))                  # the tree is one-way
    refuse_unstable_feedback(replace(_loaded(tmp_path, table + ", feedback = 0"), feedback=1))
    refuse_unstable_feedback(replace(_loaded(tmp_path, table + YES), feedback=1))


def test_the_tree_is_refused_before_anything_is_built(tmp_path):
    from woof.core.model import realize_partial_nests
    with pytest.raises(PartialNestRefused, match="allow_unstable_feedback"):
        realize_partial_nests(None, replace(_loaded(tmp_path, WIND), feedback=1), None)


def test_the_key_is_in_no_identity(tmp_path):
    from woof.core.model import restart_identity_payload
    from woof.experiment import experiment_config_document
    from woof.go_cli import _setting_differences
    from woof.ingest.prepared_cache import (compare_prepared_domain_config,
                                            prepared_domain_config_identity)
    without = _loaded(tmp_path, WIND)
    given = _loaded(tmp_path, WIND + YES)
    assert given.domain(2).partial_nest.allow_unstable_feedback is True
    assert restart_identity_payload(without) == restart_identity_payload(given)
    assert "allow_unstable" not in repr(restart_identity_payload(given))
    a, b = (prepared_domain_config_identity(e.domain(2)) for e in (without, given))
    assert a == b
    raw = dict(a, partial_nest=dict(a["partial_nest"], allow_unstable_feedback=True))
    assert compare_prepared_domain_config(raw, a)[1] == []
    (config,) = tmp_path.glob("*.toml")                                 # holds the key
    assert _setting_differences(config, experiment_config_document(without)) == []


def test_a_checkpoint_of_such_a_run_goes_on_with_a_warning(tmp_path, monkeypatch):
    from woof import explain
    from woof.core.model import restart_identity_payload
    from woof.io import restart
    said = []
    monkeypatch.setattr(explain, "warn", lambda text, **k: said.append(text))
    wind = replace(_loaded(tmp_path, WIND), feedback=1)
    default = replace(_loaded(tmp_path), feedback=1)

    def written(exp):
        parts = {"experiment_identity": restart_identity_payload(exp)}
        monkeypatch.setattr(restart, "read_restart_header",
                            lambda path: {"experiment_fingerprint_components": parts})

    written(wind)
    kept = keep_checkpoint_feedback(wind, tmp_path / "c.npz")
    refuse_unstable_feedback(kept)
    assert restart_identity_payload(kept) == restart_identity_payload(wind)
    assert len(said) == 1 and "resumed run keeps it" in said[0] and "over an hour" in said[0]
    said.clear()
    assert keep_checkpoint_feedback(wind, None) is wind                 # a new forecast
    assert keep_checkpoint_feedback(default, tmp_path / "c.npz") is default
    written(default)                                                    # the run did not do it
    with pytest.raises(PartialNestRefused):
        refuse_unstable_feedback(keep_checkpoint_feedback(wind, tmp_path / "c.npz"))
    monkeypatch.setattr(restart, "read_restart_header", lambda path: {})
    assert keep_checkpoint_feedback(wind, tmp_path / "c.npz") == wind   # the restart guard names the fault
    assert not said


def test_woof_go_refuses_it_before_the_fetch_but_not_on_a_resume(tmp_path):
    import tomllib
    from argparse import Namespace
    from woof import go_cli
    _loaded(tmp_path, WIND)
    (config,) = tmp_path.glob("*.toml")
    text = config.read_text()
    if "feedback = 1" not in text:
        config.write_text(text.replace("[experiment]", "[experiment]\nfeedback = 1", 1))
    payload = tomllib.loads(config.read_text())
    with pytest.raises(go_cli.GoRefusal, match="allow_unstable_feedback"):
        go_cli._refuse_unstable_feedback(Namespace(), config, payload)
    go_cli._refuse_unstable_feedback(Namespace(restart="c.npz"), config, payload)
    go_cli._refuse_unstable_feedback(Namespace(prepare_only=True), config, payload)


def test_a_late_source_run_continues_and_an_ensemble_asks_before_its_members():
    """The late-source launch resumes a checkpoint without --restart, so it is asked after that; the
    ensemble route leaves ``go_main`` before ``_go_launch``."""
    import ast
    import inspect
    import textwrap
    from woof import go_cli

    def calls(function):
        found = sorted((node.lineno, node.func.id) for node in ast.walk(
            ast.parse(textwrap.dedent(inspect.getsource(function))))
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name))
        return [name for _line, name in found]
    launch, whole = calls(go_cli._go_launch), inspect.getsource(go_cli)
    assert launch.index("_continue_late_source") < launch.index("_refuse_unstable_feedback")
    assert launch.index("_refuse_unstable_feedback") < launch.index("_checkpoint_run_bindings")
    assert whole.index("_refuse_unstable_feedback(args, Path(args.config)") < whole.index("code = _go_recipe(args")
