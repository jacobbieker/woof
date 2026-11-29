"""WRF-Solar EPS ensembles: one seeded pattern set per member.

Member m runs nens = cfg.nens + m (woof.ensemble.wrfsolar_eps_members);
member 0 is the single-member run of the same config.  The session binds
the labels, keeps EPS members off the native packed driver, and
tools/wrfsolar_eps_ensemble writes the same members as TOMLs.
"""
from __future__ import annotations

import json
import tomllib
from contextlib import nullcontext
from dataclasses import dataclass, field
from datetime import datetime

import pytest

from woof.core import wrfsolar_eps as eps
from woof.ensemble import wrfsolar_eps_members as members


@dataclass(frozen=True)
class _Run:
    multi_perturb: int = 1
    nens: int = 1
    pert_thom: bool = True
    spp_conv: int = 0
    spp_pbl: int = 0
    spp_lsm: int = 0
    dt: float = 3.0


@dataclass(frozen=True)
class _Domain:
    grid_id: int
    run: _Run


@dataclass(frozen=True)
class _Experiment:
    domains: tuple
    run_seconds: float = 60.0
    start_time: datetime = datetime(2024, 1, 1)

    @property
    def root(self):
        return self.domains[0]


@dataclass(frozen=True)
class _Inputs:
    experiment: _Experiment
    boundary_interval_seconds: int = 3600
    tag: list = field(default_factory=list)


def _inputs(**run):
    return _Inputs(_Experiment((_Domain(1, _Run(**run)), _Domain(2, _Run(**run)))))


def test_member_zero_is_the_config_and_member_m_adds_m_on_every_domain():
    base = _inputs(nens=7)
    assert members.bind_member_inputs(base, 0) is base
    bound = members.bind_member_inputs(base, 3)
    assert [d.run.nens for d in bound.experiment.domains] == [10, 10]
    assert bound.tag is base.tag
    assert members.member_nens(1, 0) == 1 and members.member_nens(1, 4) == 5
    with pytest.raises(ValueError):
        members.member_nens(1, -1)


def test_eps_off_leaves_the_inputs_alone():
    base = _inputs(multi_perturb=0, pert_thom=False)
    assert members.bind_member_inputs(base, 5) is base
    assert not members.eps_active(base.experiment)


def test_each_member_label_keys_its_own_pattern_streams():
    """Different nens labels give different Philox keys for every field."""
    table = eps.load_stochpert_table("")
    for name, row in table.items():
        keys = {eps.field_seed(members.member_nens(1, m), row.seed, name) for m in range(8)}
        assert len(keys) == 8, name


def test_the_session_runs_each_member_on_its_own_label(tmp_path):
    from woof.ensemble.admission import EnsembleMemoryModel, MemoryComponent
    from woof.ensemble.packing import CardBudget
    from woof.ensemble.production import PreparedEnsembleSession

    class Collector:
        def submit(self, **row):
            pass

        def finish_run(self):
            return {"frames": 0}

        def require_complete(self):
            return {}

    run = PreparedEnsembleSession(
        {"members": 3}, output_directory=tmp_path / "run", collector=Collector(),
        cards=(CardBudget(0, 1000),), device_scope=lambda _: nullcontext(),
        memory_model=EnsembleMemoryModel((MemoryComponent("ordinary", "ordinary", fixed_bytes=100),)))
    seen = []
    receipt = run.run_prepared(
        lambda inputs, **k: seen.append(inputs.experiment.domains[0].run.nens) or {"status": "PASS"},
        _inputs(nens=1))
    assert receipt["status"] == "PASS"
    assert sorted(seen) == [1, 2, 3]


def test_eps_members_stay_off_the_native_packed_driver():
    from woof.ensemble.suite_capabilities import plan_suite
    reasons = plan_suite({"multi_perturb": 1, "pert_thom": True, "mp_physics": 8},
                         members=4).native_fallback_reasons
    assert any("WRF-Solar EPS" in r for r in reasons)
    assert not any("WRF-Solar EPS" in r for r in
                   plan_suite({"mp_physics": 8}, members=4).native_fallback_reasons)


# ---- the launcher --------------------------------------------------------------------

_CONFIG = """# an EPS experiment
[experiment]
name = "eps"

[shared]
mp_physics = 8
multi_perturb = 1
pert_thom = true
pert_thom_qv = 1.0
nens = 4
spdt = 15.0

[output]
variables = ["T2"]
"""


def test_the_launcher_writes_one_toml_per_member(tmp_path):
    from tools import wrfsolar_eps_ensemble as launcher
    config = tmp_path / "eps.toml"
    config.write_text(_CONFIG)
    rows = launcher.write_members(config, 3, tmp_path / "out")
    assert [r["nens"] for r in rows] == [4, 5, 6]
    base = tomllib.loads(_CONFIG)
    for row in rows:
        doc = tomllib.loads(open(row["config"]).read())
        assert doc["shared"]["nens"] == row["nens"]
        assert {k: v for k, v in doc.items() if k != "shared"} == \
            {k: v for k, v in base.items() if k != "shared"}
        assert {k: v for k, v in doc["shared"].items() if k != "nens"} == \
            {k: v for k, v in base["shared"].items() if k != "nens"}
    record = json.loads((tmp_path / "out" / "members.json").read_text())
    assert [r["member"] for r in record["members"]] == [0, 1, 2]


def test_the_launcher_adds_nens_when_the_config_has_none(tmp_path):
    from tools import wrfsolar_eps_ensemble as launcher
    config = tmp_path / "eps.toml"
    config.write_text(_CONFIG.replace("nens = 4\n", ""))
    rows = launcher.write_members(config, 2, tmp_path / "out")
    assert [r["nens"] for r in rows] == [1, 2]


@pytest.mark.parametrize("text, words", [
    (_CONFIG.replace("multi_perturb = 1", "multi_perturb = 0"), "copies of one forecast"),
    (_CONFIG + "\n[[domains]]\ngrid_id = 2\nnens = 3\n", "one value per run"),
    ("[experiment]\nname = 'x'\n", "has neither"),
])
def test_the_launcher_refuses_what_would_not_be_an_eps_ensemble(tmp_path, text, words):
    from tools import wrfsolar_eps_ensemble as launcher
    config = tmp_path / "eps.toml"
    config.write_text(text)
    with pytest.raises(SystemExit) as refused:
        launcher.write_members(config, 2, tmp_path / "out")
    assert words in str(refused.value)
