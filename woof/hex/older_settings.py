"""The settings of a WOOF before 1.2.13, kept by a forecast that goes on from its column checkpoint.

THE BREAKAGE THIS PREVENTS: 1.2.13 gave the column routes more of the init's land fields, sunshine that follows the sun
between radiation calls (swint_opt = 1), and more corrections. These are in the sealed constructor's digest or the
seam's identity, so ``--restart-other-build`` refused every column checkpoint of an earlier build. The sealed constructors'
``before_1_2_13`` is the same run as that build sealed it.
"""
from __future__ import annotations

import ast
from collections.abc import Collection, Mapping
from functools import lru_cache
from types import MappingProxyType
from typing import Any

#: ``--physics`` keys the correct-mode hex route sets by itself since 1.2.13, beside the engine's corrections.
SUNSHINE_KEY = "swint_opt"
#: The sun's position and strength, whose default 1.2.13 changed; in no checkpoint's identity.
SUN_KEY = "solar_generation"
#: ``--physics`` keys a suite writes at the engine's own default since 1.2.13: the same run in another text.
WRITTEN_DEFAULTS = {"ishallow": 0}


def later_keys() -> tuple[str, ...]:
    from woof.correct_mode import KEYS_OF_1_2_13
    return KEYS_OF_1_2_13


def _later(physics: Mapping[str, Any], sunshine: bool, written: Collection[str]) -> set[str]:
    return {*later_keys(), *((SUNSHINE_KEY,) if sunshine else ()),
            *(key for key in written if physics.get(key) == WRITTEN_DEFAULTS[key])}


def without_later_keys(physics: Mapping[str, Any], *, sunshine: bool, written: Collection[str] = ()) -> dict[str, Any]:
    """``physics`` without the keys 1.2.13 added; ``sunshine``: the sealing set swint_opt, not the run; ``written``: the
    :data:`WRITTEN_DEFAULTS` to leave out too."""
    drop = _later(physics, sunshine, written)
    return {key: value for key, value in physics.items() if key not in drop}


def plan_without(plan: Any, drop: Collection[str]) -> Any:
    """A sealed ``plan_identity`` whose physics lacks the keys ``drop``. It holds the plan's read-only mapping as its
    text."""
    if isinstance(plan, str):
        inside = ast.literal_eval(plan.removeprefix("mappingproxy(").removesuffix(")"))
        return str(MappingProxyType(plan_without(inside, drop)))
    if "physics" not in plan:
        return plan
    return {**plan, "physics": {key: value for key, value in plan["physics"].items() if key not in drop}}


def plan_without_later_keys(plan: Any, physics: Mapping[str, Any], *, sunshine: bool, written: Collection[str] = ()) -> Any:
    """:func:`without_later_keys` on a sealed ``plan_identity``, whose run was given ``physics``."""
    return plan_without(plan, _later(physics, sunshine, written))


def runs_older(words: Mapping[str, Any], live: Mapping[str, Any]) -> bool:
    """Whether a seam identity (``words``) names none of the 1.2.13 corrections where this run's (``live``) does."""
    from woof.correct_mode import FINDINGS_OF_1_2_13
    for entry, later in (("physics_correct", FINDINGS_OF_1_2_13), ("physics", later_keys())):
        now, then = set(live.get(entry) or ()) & set(later), set(words.get(entry) or ()) & set(later)
        if now:
            return not then
    return False


def constructor_of(constructor: Any, payload: Any, live: Any) -> Any | None:
    """``constructor`` in the older form when an older build's settings wrote ``payload``, else None."""
    make = getattr(constructor, "before_1_2_13", None)
    seam = payload.get("seam") if isinstance(payload, Mapping) else None
    identity = payload.get("identity") if isinstance(payload, Mapping) else None
    words = seam.get("identity") if isinstance(seam, Mapping) else None
    if make is None or not all(isinstance(item, Mapping) for item in (identity, words, live)):
        return None
    written = tuple(key for key in WRITTEN_DEFAULTS if key not in (words.get("physics") or ()))
    if constructor.physics_mode != "exact":
        return make(written) if runs_older(words, live) else None
    digest = identity.get("constructor_identity_sha256")
    if digest == constructor.identity_sha256:
        return None
    older = make(written)       # exact mode has no corrections to tell by: only the land fields differ
    return older if older is not None and older.identity_sha256 == digest else None


def kept(before: Any, after: Any, land: bool) -> list[str]:
    """What the older settings change, from the two seams' configurations."""
    from woof.correct_mode import in_effect
    out = ["the land values it started with"] if land else []
    if getattr(before, SUNSHINE_KEY, 0) == 1 and getattr(after, SUNSHINE_KEY, 0) != 1:
        out.append("sunshine at the ground held between radiation calls (swint_opt = 0)")
    if getattr(before, SUN_KEY, None) != getattr(after, SUN_KEY, None):
        out.append(f"WRF's sun, a circular orbit and 1370 W/m2 ({SUN_KEY} = {getattr(after, SUN_KEY)})")
    off = [key for key in in_effect(before)["keys"] if key in later_keys() and getattr(after, key, False) is not True]
    if off:
        out.append("the corrections " + ", ".join(off) + " off")
    return out


@lru_cache(maxsize=None)
def say(settings: tuple[str, ...], changed: str = "") -> None:
    """``changed``: :func:`woof.physics_repairs.changed_line` of the run."""
    print("note: a WOOF before 1.2.13 wrote the start of this forecast, and it goes on with that build's settings: "
          f"{'; '.join(settings) or 'none that act here'}. A new forecast uses this build's."
          + (f" {changed}" if changed else ""), flush=True)


__all__ = ["SUNSHINE_KEY", "constructor_of", "kept", "later_keys", "plan_without", "plan_without_later_keys",
           "runs_older", "say", "without_later_keys"]
