"""A resumed hex forecast keeps the fast path, or the lack of one, of the run that wrote its checkpoint.

THE BREAKAGE THIS PREVENTS (1.2.13): the 32-bit fast path became the default of every suite, so a checkpoint of an older
release, or of a run with ``WOOF_HEX_FAST_DEFAULT=0``, went on in another arithmetic than it began, without a word.

A checkpoint carries the switches of its run (:func:`mark`). One without them says it by what else is there: the command
record beside it, or the ``any_count`` key that came with the new default. Neither: it is older, and only ``gfs_v17``
ran the fast path by default then. What the user sets for the resumed run always wins.
"""
from __future__ import annotations

import json
import mmap
import os
from pathlib import Path
import sys
from typing import Any

from .turbo_controls import (FAST_DEFAULT_MARK, FAST_FRONT_DOOR_MEMBERS, FAST_PART_SWITCHES, GFS_V17_FAST_DEFAULT_MARK,
                             WORDS_KEPT, _strict_in_environment, drop_engine_defaults_off, fast_default_held_off)

#: The checkpoint's key, the last of its dict; its text starts with :data:`_TEXT`, so it is found without unpickling.
KEY = "fast_path"
_TEXT = "woof-hex-fast-path:"
UMBRELLA = "GPUWM_FWD_SPEED"
WORDS = tuple(dict.fromkeys((UMBRELLA, *(row[0] for row in FAST_FRONT_DOOR_MEMBERS), *FAST_PART_SWITCHES)))
#: ``gfs_v17``'s own default from 0.7.6 to 0.7.13; the switches of today's default it did not have are off.
#: ``WOOF_FAST_DEFAULTS`` is not among them: it was unset, and ``0`` turns the engine's repairs on.
_GFS_V17_BEFORE = {UMBRELLA: "1", "WOOF_SATMEDMF_FAST_FLOAT": "1", "WOOF_SATMEDMF_SCALAR_PROMOTE": "1",
                   "WOOF_SAS_FAST_FLOAT": "1", "WOOF_BINARY32": "0",
                   **{name: "0" for name in FAST_PART_SWITCHES}}


def _set(env: Any, name: str) -> str:
    return str(env.get(name, "") or "").strip()


def mark(environ: Any = None) -> str:
    """The text a checkpoint keeps: every fast-path switch this process runs with."""
    env = os.environ if environ is None else environ
    return _TEXT + json.dumps({name: _set(env, name) for name in WORDS if _set(env, name)}, sort_keys=True)


def written_with(path: str | Path, suite: str | None) -> tuple[dict[str, str], str]:
    """The switches the run that wrote ``path`` had, and where that is read from."""
    path = Path(path)
    start = _TEXT.encode()
    if path.is_file() and path.stat().st_size:
        with path.open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as held:
            at = held.rfind(start)
            if at >= 0:
                at += len(start)
                return json.loads(held[at:held.find(b"}", at) + 1]), "the checkpoint"
    try:
        beside = json.loads((path.parent / "forecast-request.json").read_text(encoding="utf-8")).get("environment")
    except (OSError, ValueError, AttributeError):
        beside = None
    if isinstance(beside, dict) and any(name in beside for name in WORDS):
        return {name: str(beside[name]) for name in WORDS if beside.get(name)}, "the command record beside it"
    from .restart_ranks import any_count
    if path.is_file() and any_count(path):
        from .turbo_controls import FAST_DEFAULT
        return dict(FAST_DEFAULT), "its form (WOOF 1.2.13 or later)"
    return (dict(_GFS_V17_BEFORE) if suite == "gfs_v17" else {}), "its form (before WOOF 1.2.13)"


def follow(path: str | Path | None, suite: str | None, environ: Any = None, *, asked: str | None = None) -> bool:
    """Give this run the fast-path switches of the run that wrote ``path``; called before the default is applied.

    True when they differ from what a new run would take. Nothing is done without a checkpoint, under strict numerics,
    where the user chose (``asked``: the command's ``--fast``; :data:`UMBRELLA` or the default's own switch in the
    environment), or in a process a door started."""
    env = os.environ if environ is None else environ
    if not path or asked or _set(env, UMBRELLA) or _set(env, FAST_DEFAULT_MARK) or fast_default_held_off(suite, env):
        return False
    if _strict_in_environment(env) or _set(env, "GPUWM_WRF_EXACT") == "1":
        return False
    if environ is None:
        from . import numerics
        if numerics.is_strict():
            return False
    words, source = written_with(path, suite)
    from .turbo_controls import FAST_DEFAULT
    if all(words.get(name) == value for name, value in FAST_DEFAULT):
        for name, value in words.items():   # a part that run had switched off by name stays off
            if not _set(env, name) and name not in dict(FAST_DEFAULT):
                env[name] = value
        return False
    for name, value in words.items():
        if not _set(env, name):
            env[name] = value
    if "WOOF_FAST_DEFAULTS" not in words:
        drop_engine_defaults_off(env)
    if words.get(UMBRELLA) == "1":
        env[WORDS_KEPT] = "1"
        env[GFS_V17_FAST_DEFAULT_MARK if suite == "gfs_v17" else FAST_DEFAULT_MARK] = "1"
        what = "with the fast-path switches of that run, not today's defaults"
    else:
        env[FAST_DEFAULT_MARK] = "0"
        what = "without the 32-bit fast path, which a new run takes by default"
    print(f"resume: the run that wrote this checkpoint ran {what}, and so does this one (read from {source}). "
          f"--fast on runs today's fast path instead; results then differ from an uninterrupted run.",
          file=sys.stderr, flush=True)
    return True


__all__ = ["KEY", "UMBRELLA", "WORDS", "follow", "mark", "written_with"]
