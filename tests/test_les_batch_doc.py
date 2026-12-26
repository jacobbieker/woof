# SPDX-License-Identifier: Apache-2.0
"""The plan and commands on docs/public/LES-BATCH.md run as written.

Breakage it prevents: the page's example asked for a member alone that its
own plan does not hold (``--alone 3`` beside a two-member plan), which the
door refuses by name, so a user copying the page got a refusal.
"""
import re
from pathlib import Path

from woof.ensemble import les_batch as lb

PAGE = Path(__file__).resolve().parents[1] / "docs" / "public" / "LES-BATCH.md"


def test_page_plan_loads_and_alone_ids_are_plan_members(tmp_path):
    text = PAGE.read_text(encoding="utf-8")
    blocks = re.findall(r"```toml\n(.*?)```", text, flags=re.S)
    plan_text = next(block for block in blocks if "[les]" in block)
    plan_path = tmp_path / "plan.toml"
    plan_path.write_text(plan_text, encoding="utf-8")
    plan = lb.load_plan(plan_path)
    ids = {member.member_id for member in plan.members}
    asked = [int(n) for n in re.findall(r"les-batch run \S+ --out \S+ --alone (\d+)", text)]
    assert asked, "the page names no --alone example"
    for member_id in asked:
        assert member_id in ids, f"--alone {member_id} is not a member of the page's plan {sorted(ids)}"


def test_the_pages_strict_radiation_sentence_matches_the_engine():
    """Upstream's strict long-wave route holds 128 layers; this fork's stand-alone Planck kernel has no such
    ceiling (tests/test_rrtmgp_layer_ceiling.py), so the page names the fork's bound instead of a refusal."""
    from woof.core import rrtmgp
    from woof.physics_vertical_contract import MAX_RRTMGP_MODEL_LEVELS
    text = " ".join(PAGE.read_text(encoding="utf-8").split())
    assert not hasattr(rrtmgp, "STANDALONE_PLANCK_MAX_LAYERS")
    assert MAX_RRTMGP_MODEL_LEVELS >= 128
    assert "keeps no such ceiling" in text and "`MAX_RRTMGP_MODEL_LEVELS`" in text
