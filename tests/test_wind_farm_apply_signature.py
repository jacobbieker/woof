"""Every wind-farm carrier takes the keywords the PBL slot passes it.

``PhysicsDriver`` calls ``wind_farm.apply_mynn(atmosphere, fields, rates,
step_seconds=..., cfg=cfg)`` (woof/core/physics.py) for whichever scheme is
attached.  MAV, the Fitch induction correction (and WRF 4.8.0's Fitch,
which inherits it) and the WRF V3.5 legacy scheme lacked ``cfg`` from
2026-11-01 (ac097ff27) and failed with a TypeError on their first coupled
step.  Read from the source, so the check needs no GPU.
"""
from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CARRIERS = ("woof/core/wind_farm.py", "woof/core/wind_mav.py",
            "woof/core/wind_induction.py", "woof/core/wind_legacy.py",
            "woof/core/windfarm_coupling.py")


def _apply_mynn_methods():
    for rel in CARRIERS:
        tree = ast.parse((ROOT / rel).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                for item in node.body:
                    if isinstance(item, ast.FunctionDef) and item.name == "apply_mynn":
                        yield f"{rel}:{node.name}", item


def test_every_carrier_accepts_the_slot_keywords():
    found = dict(_apply_mynn_methods())
    assert {"woof/core/wind_mav.py:MavFarm", "woof/core/wind_induction.py:InductionFarm",
            "woof/core/wind_legacy.py:LegacyFarm", "woof/core/wind_farm.py:WindFarm",
            "woof/core/windfarm_coupling.py:WrfFitchFarm"} <= set(found)
    for name, method in found.items():
        keywords = {a.arg for a in method.args.kwonlyargs}
        assert {"step_seconds", "cfg"} <= keywords or method.args.kwarg, name


def test_the_slot_still_passes_those_keywords():
    source = (ROOT / "woof/core/physics.py").read_text(encoding="utf-8")
    calls = [node for node in ast.walk(ast.parse(source))
             if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
             and node.func.attr == "apply_mynn"]
    assert calls
    for call in calls:
        assert {k.arg for k in call.keywords} <= {"step_seconds", "cfg"}
