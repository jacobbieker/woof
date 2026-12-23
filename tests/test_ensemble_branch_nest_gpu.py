"""A nest tree branched off its control: the recipe reaches every domain, and nothing else changes a word.

Host memory: with 187x151 + 99x99 columns each case peaked near 3.7 GB; with a 277x229 nest it passed 6 GB.

Needs a card and a retained two-domain real WRF input (``WOOF_TEST_WRF_NEST_DIRECTORY``: namelist.input,
wrfinput_d01, wrfinput_d02, wrfbdy_d01 with nests fixed from the start)."""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import replace
import os
from pathlib import Path
import re

import numpy as np
import pytest

#: Branch time and run length [s]: whole minutes (the history rule) and whole parent steps of the retained case.
BRANCH_S, RUN_S = 60, 120
#: Zero-width intervals: the member takes its recipe at the branch time and no word of it changes.
SOMETHING = {"kind": "surface-state", "soil_moisture_scale": [0.8, 1.2]}
NOTHING = {"kind": "surface-state", "soil_moisture_scale": [1.0, 1.0], "sst_offset_k": [0.0, 0.0]}


class _Collector:
    spools: dict = {}

    def __init__(self, root):
        self.root = root

    def submit(self, **row):
        pass

    def add_member_file(self, path, **row):
        pass

    def save_resume(self):
        pass

    def finish_run(self):
        return {"members": []}

    def require_complete(self):
        pass


@pytest.fixture(scope="module")
def nest_inputs(tmp_path_factory):
    directory = os.environ.get("WOOF_TEST_WRF_NEST_DIRECTORY")
    if not directory:
        pytest.skip("set WOOF_TEST_WRF_NEST_DIRECTORY to retained two-domain real WRF inputs")
    from woof.prepared_domain_tree_forecast import _with_terrain_acoustics
    from woof.wrfinput_door import resolve_wrfinput_run
    from woof.wrfinput_forecast import prepare_wrf_run

    run = resolve_wrfinput_run(Path(directory))
    text = run.toml_text
    for key in ("history_interval_s", "restart_interval_s"):
        text, count = re.subn(rf"(?m)^(\s*{key})\s*=.*$", rf"\1 = {BRANCH_S}.0", text)
        assert count, f"the imported configuration must carry {key}"
    inputs = prepare_wrf_run(replace(run, toml_text=text), tmp_path_factory.mktemp("branch-nest-source"),
                             run_seconds=RUN_S)
    inputs = _with_terrain_acoustics(inputs)
    assert len(inputs.experiment.domains) == 2
    return inputs


def _words(root):
    """Every variable of every history file at or after the branch time, by file name."""
    netCDF4 = pytest.importorskip("netCDF4")
    out = {}
    for path in sorted(Path(root).rglob("wrfout_d0*")):
        if path.suffix == ".json" or not path.is_file():
            continue
        with netCDF4.Dataset(path) as data:
            data.set_auto_maskandscale(False)
            out[path.name] = {name: np.asarray(var[...]).tobytes() for name, var in data.variables.items()}
    assert out, f"no history under {root}"
    return out


def _frames(root, pattern):
    found = [p for p in Path(root).rglob("*") if p.is_dir() and re.fullmatch(pattern, p.name)]
    assert len(found) == 1, f"{pattern} under {root}: {found}"
    return _words(found[0])


@pytest.fixture(scope="module")
def straight_words(nest_inputs, tmp_path_factory):
    from woof.prepared_domain_tree_forecast import run_prepared_tree
    from woof.wrfinput_forecast import WrfInitialization

    straight = tmp_path_factory.mktemp("straight")
    run_prepared_tree(nest_inputs, output_directory=straight, io_mode="history",
                      initialization=WrfInitialization(nest_inputs))
    return _words(straight)


def _branched(nest_inputs, root, perturbation):
    import cupy as cp

    from woof.ensemble.admission import EnsembleMemoryModel, MemoryComponent
    from woof.ensemble.packing import CardBudget
    from woof.ensemble.production import PreparedEnsembleSession
    from woof.prepared_domain_tree_forecast import run_prepared_tree

    from woof.wrfinput_forecast import WrfInitialization

    free, _total = cp.cuda.runtime.memGetInfo()
    session = PreparedEnsembleSession(
        {"members": 2, "base_seed": 73, "perturbation": perturbation, "branch_at_hours": BRANCH_S / 3600,
         "keep_member_files": True},
        output_directory=root, input_provider=lambda **kwargs: nest_inputs,
        collector=_Collector(root), cards=(CardBudget(0, int(free)),),
        memory_model=EnsembleMemoryModel((MemoryComponent("ordinary", "ordinary", fixed_bytes=int(free) // 2),)),
        device_scope=lambda _: nullcontext())
    report = session.run_prepared(run_prepared_tree, nest_inputs, io_mode="history",
                                  initialization=WrfInitialization(nest_inputs))
    assert report["status"] == "PASS"
    assert report["ensemble_branch"]["branched_members_applied"] == [1]
    (row,) = report["surface_perturbations"]
    assert [domain["domain_id"] for domain in row["domains"]] == [1, 2]
    return row["domains"]


def _differing(got, want):
    """``{file name: variables whose words differ}`` over the frames the two runs both wrote."""
    out = {}
    for name, variables in got.items():
        assert name in want, f"{name} is not a frame of the other run"
        out[name] = [v for v in variables if variables[v] != want[name].get(v)]
    return out


def test_an_unperturbed_branched_nest_member_is_the_straight_run(nest_inputs, straight_words, tmp_path):
    root = tmp_path / "branched"
    domains = _branched(nest_inputs, root, NOTHING)
    assert [domain["changed_surface"] for domain in domains] == [False, False]
    member = _frames(root, r"m(ember)?[-_]?0*1")
    assert {name.split("_")[1] for name in member} == {"d01", "d02"}
    assert not {name: names for name, names in _differing(member, straight_words).items() if names}


def test_a_branch_perturbs_every_domain_and_leaves_the_control_alone(nest_inputs, straight_words, tmp_path):
    root = tmp_path / "branched"
    domains = _branched(nest_inputs, root, SOMETHING)
    assert all(domain["applied"] and domain["changed_surface"] for domain in domains)
    control, member = _frames(root, r"m(ember)?[-_]?0*0"), _frames(root, r"m(ember)?[-_]?0*1")
    assert not {name: names for name, names in _differing(control, straight_words).items() if names}
    changed = _differing(member, control)
    for domain in ("d01", "d02"):
        after = [names for name, names in changed.items() if name.split("_")[1] == domain and names]
        assert after and all("SMOIS" in names for names in after), f"{domain}: {changed}"
